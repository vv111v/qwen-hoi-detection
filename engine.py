"""
Utilities

Fred Zhang <frederic.zhang@anu.edu.au>

The Australian National University
Australian Centre for Robotic Vision
"""

import os
import torch
import numpy as np
import scipy.io as sio
import wandb
import torch.distributed as dist
from torchvision.ops import box_iou
from tqdm import tqdm
from collections import defaultdict

from utils.hico_text_label import hico_unseen_index
import utils.ddp as ddp
import pocket
from pocket.core import DistributedLearningEngine
from pocket.utils import DetectionAPMeter, BoxPairAssociation
import datetime


# def mem(msg=""):
#     print(f"{msg} | alloc={torch.cuda.memory_allocated()/1024**3:.2f}G, reserved={torch.cuda.memory_reserved()/1024**3:.2f}G")

class CacheTemplate(defaultdict):
    """A template for VCOCO cached results """
    def __init__(self, **kwargs):
        super().__init__()
        for k, v in kwargs.items():
            self[k] = v
    def __missing__(self, k):
        seg = k.split('_')
        # Assign zero score to missing actions
        if seg[-1] == 'agent':
            return 0.
        # Assign zero score and a tiny box to missing <action,role> pairs
        else:
            return [0., 0., .1, .1, 0.]

from torch.cuda import amp
from pocket.ops import relocate_to_cuda


class DebugStopTraining(RuntimeError):
    """Raised when a debug run reaches the requested max iteration count."""


class CustomisedDLE(DistributedLearningEngine):
    def __init__(self, net, dataloader, max_norm=0, num_classes=117,test_loader=None,args=None, **kwargs):
        super().__init__(net, None, dataloader, **kwargs)
        self.net = net
        self.max_norm = max_norm
        self.num_classes = num_classes
        self.train_loader = dataloader
        self.test_loader = test_loader
        self.best_unseen = -1
        self.best_seen = -1
        self.args = args
        self.amp_dtype = str(getattr(self.args, 'amp_dtype', 'fp16')).lower()
        self.use_grad_scaler = bool(self.args.amp and self.amp_dtype == 'fp16')
        if self.use_grad_scaler:
            self.scaler = amp.GradScaler(enabled=True)

    def _on_end_iteration(self):
        # Print stats in the master process
        if self._verbal and self._state.iteration % self._print_interval == 0:
            self._print_statistics()

    def _on_start_iteration(self):
        max_iters = int(getattr(self.args, 'debug_max_iters', 0) or 0)
        if max_iters > 0 and self._state.iteration >= max_iters:
            if self._rank == 0:
                print(f"[DEBUG MODE] Reached debug_max_iters={max_iters}; stopping training early.")
                self.save_checkpoint()
            raise DebugStopTraining(f"Reached debug_max_iters={max_iters}")

        self._state.iteration += 1
        self._state.inputs = relocate_to_cuda(self._state.inputs,ignore=True, non_blocking=True)
        self._state.targets = relocate_to_cuda(self._state.targets,ignore=True, non_blocking=True)

    def _print_statistics(self):
        running_loss = self._state.running_loss.mean()
        t_data = self._state.t_data.sum() / self._world_size
        t_iter = self._state.t_iteration.sum() / self._world_size

        t_iter_mean = self._state.t_iteration.mean()
        t_data_mean = self._state.t_data.mean()

        it_sec = t_iter_mean + t_data_mean

        # Print stats in the master process
        if self._rank == 0:
            num_iter = len(self._train_loader)
            n_d = len(str(num_iter))
            current_iter = self._state.iteration - num_iter * (self._state.epoch - 1)
            print(
                "Epoch [{}/{}], Iter. [{}/{}], "
                "Loss: {:.4f}, "
                "Time[Data/Iter./Remain.]: [{:.2f}s/{:.2f}s/{}]".format(
                self._state.epoch, self.epochs,
                str(current_iter).zfill(n_d),
                num_iter, running_loss, t_data, t_iter,  datetime.timedelta(seconds=(num_iter-current_iter)*it_sec)
            ))
        self._state.t_iteration.reset()
        self._state.t_data.reset()
        self._state.running_loss.reset()

    def _on_each_iteration(self):
        self._state.net.train()
        # Keep AMP enabled for speed by default.
        # If stage1 becomes numerically unstable, pass --stage1_disable_amp.
        # mem(f"step {self._state.iteration} start")
        stage1_disable_amp = bool(
            getattr(self.args, 'training_stage', 1) == 1
            and getattr(self.args, 'stage1_disable_amp', False)
        )
        use_amp = bool(self.args.amp and not stage1_disable_amp)
        autocast_dtype = torch.bfloat16 if self.amp_dtype == 'bf16' else torch.float16
        with amp.autocast(enabled=use_amp, dtype=autocast_dtype):
            loss_dict = self._state.net(
                *self._state.inputs, targets=self._state.targets)
        # mem("after forward")
        if loss_dict['interaction_loss'].isnan():
            raise ValueError(f"The HOI loss is NaN for rank {self._rank}")

        if (
            int(getattr(self.args, 'debug_max_iters', 0) or 0) > 0
            and self._rank == 0
            and not getattr(self, '_debug_grad_printed', False)
        ):
            debug_loss = loss_dict['interaction_loss']
            print(
                f"[DEBUG GRAD] interaction_loss.requires_grad={debug_loss.requires_grad}, "
                f"grad_fn={type(debug_loss.grad_fn).__name__ if debug_loss.grad_fn is not None else None}",
                flush=True,
            )
            self._debug_grad_printed = True

        if use_amp and self.use_grad_scaler:
            self._state.loss = sum(loss for loss in loss_dict.values())
            self._state.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(self._state.loss).backward()
            # mem("after backward")
            self.scaler.step(self._state.optimizer)
            self.scaler.update()
        else:
            self._state.loss = sum(loss for loss in loss_dict.values())
            self._state.optimizer.zero_grad(set_to_none=True)
            self._state.loss.backward()
            if self.max_norm > 0:
                torch.nn.utils.clip_grad_norm_(self._state.net.parameters(), self.max_norm)
            self._state.optimizer.step()
        # mem("after step")

        # 【修复3】backward() 完成后用 detach() 释放计算图，
        # pocket 框架在本函数返回后仍会调用 self._state.loss.item()，
        # 所以不能设为 None，detach() 既保留标量值又立刻断开计算图引用。
        self._state.loss = self._state.loss.detach()
        del loss_dict

    def _on_end_epoch(self):
        if bool(getattr(self.args, 'debug_skip_eval', False)) or bool(getattr(self.args, 'skip_eval_during_train', False)):
            self.net.object_class_to_target_class = self.train_loader.dataset.dataset.object_class_to_target_class
            self.net.tp = None
            if self._rank == 0:
                if bool(getattr(self.args, 'skip_eval_during_train', False)):
                    print(f"[INFO] Skip end-of-epoch evaluation at epoch {self._state.epoch}.")
                else:
                    print(f"[DEBUG MODE] Skip end-of-epoch evaluation at epoch {self._state.epoch}.")
                self.save_checkpoint()
            if self._state.lr_scheduler is not None:
                self._state.lr_scheduler.step()
            return

        # if self._rank == 0:
        #     self.save_checkpoint()
        if self._state.lr_scheduler is not None:
            self._state.lr_scheduler.step()
        self.net.object_class_to_target_class = self.test_loader.dataset.dataset.object_class_to_target_class

        # Stage-1 trains only interactiveness (binary relation existence).
        # Skip HOI mAP and report thresholded binary metrics instead.
        if getattr(self.args, 'training_stage', 1) == 1:
            eval_interval = int(getattr(self.args, 'stage1_eval_interval', 1))
            if eval_interval <= 0 or (self._state.epoch % eval_interval != 0):
                self.net.object_class_to_target_class = self.train_loader.dataset.dataset.object_class_to_target_class
                self.net.tp = None
                if self._rank == 0:
                    print(
                        f"Stage1 Binary Eval skipped at epoch {self._state.epoch} "
                        f"(interval={eval_interval})."
                    )
                    self.save_checkpoint()
                return

            binary_metrics = self.test_hico_stage1_binary(self.test_loader, self.args)
            self.net.object_class_to_target_class = self.train_loader.dataset.dataset.object_class_to_target_class
            self.net.tp = None

            if self._rank == 0:
                print(
                    f"Stage1 Binary Eval - "
                    f"acc: {binary_metrics['binary_acc'] * 100:.2f}, "
                    f"precision: {binary_metrics['precision'] * 100:.2f}, "
                    f"recall: {binary_metrics['recall'] * 100:.2f}, "
                    f"f1: {binary_metrics['f1'] * 100:.2f}, "
                    f"pred_pos: {binary_metrics['pred_pos_rate'] * 100:.2f}, "
                    f"gt_pos: {binary_metrics['gt_pos_rate'] * 100:.2f}, "
                    f"pairs: {binary_metrics['num_pairs']}, "
                    f"batches: {binary_metrics['num_batches']}"
                )
                self.save_checkpoint()
                wandb.log({
                    'binary_acc': binary_metrics['binary_acc'] * 100,
                    'binary_precision': binary_metrics['precision'] * 100,
                    'binary_recall': binary_metrics['recall'] * 100,
                    'binary_f1': binary_metrics['f1'] * 100,
                    'binary_pred_pos_rate': binary_metrics['pred_pos_rate'] * 100,
                    'binary_gt_pos_rate': binary_metrics['gt_pos_rate'] * 100,
                    'binary_num_pairs': float(binary_metrics['num_pairs']),
                    'binary_num_batches': float(binary_metrics['num_batches']),
                })
            return


        if self.args.dataset == 'vcoco':
            ret = self.cache_vcoco(self.test_loader)
            vsrl_annot_file = 'vcoco/data/vcoco/vcoco_test.json'
            coco_file = 'vcoco/data/instances_vcoco_all_2014.json'
            split_file = 'vcoco/data/splits/vcoco_test.ids'
            vcocoeval = eval_vcoco.VCOCOeval(vsrl_annot_file, coco_file, split_file)
            det_file = 'vcoco_cache/cache.pkl'
            b= vcocoeval._do_eval(ret, ovr_thresh=0.5)
            mAPs = {
                'sc2': b[1]
            }

            wandb.log(mAPs)
            return
            # raise NotImplementedError(f"Evaluation on V-COCO has not been implemented.")
        ap = self.test_hico(self.test_loader, self.args)

        self.net.object_class_to_target_class = self.train_loader.dataset.dataset.object_class_to_target_class
        self.net.tp = None

        # Fetch indices for rare and non-rare classes
        num_anno = torch.as_tensor(self.train_loader.dataset.dataset.anno_interaction)
        rare = torch.nonzero(num_anno < 10).squeeze(1)
        non_rare = torch.nonzero(num_anno >= 10).squeeze(1)
        if self._rank == 0:
            mAPs = {'mAP': ap.mean() * 100,
                    'rare': ap[rare].mean() * 100,
                    'non-rare': ap[non_rare].mean() * 100
                    }

            print(
                f"The mAP is {ap.mean() * 100:.2f},"
                f" rare: {ap[rare].mean() * 100:.2f},"
                f" none-rare: {ap[non_rare].mean() * 100:.2f},"
            )

            if self.args.zs:
                zs_hoi_idx = hico_unseen_index[self.args.zs_type]
                print(f'>>> zero-shot setting({self.args.zs_type}!!)')
                ap_unseen = []
                ap_seen = []
                for i, value in enumerate(ap):
                    if i in zs_hoi_idx:
                        ap_unseen.append(value)
                    else:
                        ap_seen.append(value)

                ap_unseen = torch.as_tensor(ap_unseen).mean()
                ap_seen = torch.as_tensor(ap_seen).mean()

                mAPs.update({"unseen": ap_unseen * 100, "seen": ap_seen * 100})
                print(
                    f"full mAP: {ap.mean() * 100:.2f}",
                    f"unseen: {ap_unseen * 100:.2f}",
                    f"seen: {ap_seen * 100:.2f}",
                )

            self.save_checkpoint()
            wandb.log(mAPs)

    @torch.no_grad()
    def test_hico_stage1_binary(self, dataloader, args=None):
        """Binary evaluation for stage-1 interactiveness.

        A predicted pair is positive if max score across all verb hypotheses > 0.5.
        A pair is considered GT-positive if it matches any GT human-object relation
        with IoU >= 0.5 on both human and object boxes.
        """
        net = self._state.net
        net.eval()
        if args is None:
            args = self.args

        thresh = float(getattr(args, 'stage1_binary_thresh', 0.5))
        max_batches = int(getattr(args, 'stage1_eval_max_batches', 0))

        total_tp = torch.tensor(0.0, device='cuda')
        total_tn = torch.tensor(0.0, device='cuda')
        total_fp = torch.tensor(0.0, device='cuda')
        total_fn = torch.tensor(0.0, device='cuda')
        total_pred_pos = torch.tensor(0.0, device='cuda')
        total_gt_pos = torch.tensor(0.0, device='cuda')
        num_batches = 0

        for batch_idx, batch in enumerate(tqdm(dataloader)):
            if max_batches > 0 and batch_idx >= max_batches:
                break

            inputs = pocket.ops.relocate_to_cuda(batch[0])
            outputs = net(inputs, batch[1])
            num_batches += 1

            if outputs is None or len(outputs) == 0:
                continue

            for output, target in zip(outputs, batch[-1]):
                output = pocket.ops.relocate_to_cuda(output, ignore=True)
                target = pocket.ops.relocate_to_cuda(target, ignore=True)

                boxes = output['boxes']
                pairing = output['pairing']
                scores = output['scores']

                if pairing.numel() == 0 or scores.numel() == 0:
                    continue

                # Group multi-verb detections into one score per pair.
                pair_ids = pairing[0].to(torch.long) * boxes.shape[0] + pairing[1].to(torch.long)
                unique_pair_ids, inverse = torch.unique(pair_ids, sorted=True, return_inverse=True)
                pair_scores = torch.full(
                    (unique_pair_ids.numel(),),
                    fill_value=-1.0,
                    dtype=scores.dtype,
                    device=scores.device,
                )
                pair_scores.scatter_reduce_(0, inverse, scores, reduce='amax', include_self=True)
                pred_pos = pair_scores > thresh

                h_idx = torch.div(unique_pair_ids, boxes.shape[0], rounding_mode='floor').long()
                o_idx = (unique_pair_ids % boxes.shape[0]).long()
                pred_bx_h = boxes[h_idx]
                pred_bx_o = boxes[o_idx]

                gt_bx_h = net.module.recover_boxes(target['boxes_h'], target['size'])
                gt_bx_o = net.module.recover_boxes(target['boxes_o'], target['size'])

                if gt_bx_h.numel() == 0:
                    gt_pos = torch.zeros_like(pred_pos)
                    pair_iou_max = pred_pos.new_zeros(pred_pos.shape, dtype=torch.float32)
                else:
                    iou_h = box_iou(pred_bx_h, gt_bx_h)
                    iou_o = box_iou(pred_bx_o, gt_bx_o)
                    pair_iou = torch.minimum(iou_h, iou_o)
                    pair_iou_max = pair_iou.max(dim=1).values
                    gt_pos = pair_iou_max >= 0.5

                if (
                    batch_idx == 0
                    and self._rank == 0
                    and not getattr(self, '_stage1_eval_debug_printed', False)
                ):
                    print(
                        "[STAGE1 EVAL DEBUG] "
                        f"pairs={int(unique_pair_ids.numel())}, "
                        f"pred_pos={int(pred_pos.sum().item())}, "
                        f"gt_pos={int(gt_pos.sum().item())}, "
                        f"score_min={float(pair_scores.min().item()):.4f}, "
                        f"score_max={float(pair_scores.max().item()):.4f}, "
                        f"score_mean={float(pair_scores.mean().item()):.4f}, "
                        f"pair_iou_max={float(pair_iou_max.max().item() if pair_iou_max.numel() > 0 else 0.0):.4f}, "
                        f"pair_iou_mean={float(pair_iou_max.mean().item() if pair_iou_max.numel() > 0 else 0.0):.4f}, "
                        f"thresh={thresh}"
                    )
                    self._stage1_eval_debug_printed = True

                total_tp += (pred_pos & gt_pos).sum()
                total_tn += ((~pred_pos) & (~gt_pos)).sum()
                total_fp += (pred_pos & (~gt_pos)).sum()
                total_fn += ((~pred_pos) & gt_pos).sum()
                total_pred_pos += pred_pos.sum()
                total_gt_pos += gt_pos.sum()

        # Aggregate metrics across ranks.
        if dist.is_initialized():
            stacked = torch.stack([
                total_tp, total_tn, total_fp, total_fn,
                total_pred_pos, total_gt_pos,
            ])
            dist.all_reduce(stacked)
            total_tp, total_tn, total_fp, total_fn, total_pred_pos, total_gt_pos = stacked.unbind(0)

            batches_tensor = torch.tensor(float(num_batches), device='cuda')
            dist.all_reduce(batches_tensor)
            num_batches = int(batches_tensor.item())

        eps = 1e-6
        total = total_tp + total_tn + total_fp + total_fn
        acc = (total_tp + total_tn) / (total + eps)
        precision = total_tp / (total_tp + total_fp + eps)
        recall = total_tp / (total_tp + total_fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        pred_pos_rate = total_pred_pos / (total + eps)
        gt_pos_rate = total_gt_pos / (total + eps)

        return {
            'binary_acc': float(acc.item()),
            'precision': float(precision.item()),
            'recall': float(recall.item()),
            'f1': float(f1.item()),
            'pred_pos_rate': float(pred_pos_rate.item()),
            'gt_pos_rate': float(gt_pos_rate.item()),
            'num_pairs': int(total.item()),
            'num_batches': int(num_batches),
        }

    @torch.no_grad()
    def test_hico(self, dataloader, args=None):
        net = self._state.net
        net.eval()
        dataset = dataloader.dataset.dataset
        interaction_to_verb = torch.as_tensor(dataset.interaction_to_verb)

        associate = BoxPairAssociation(min_iou=0.5)
        conversion = torch.from_numpy(np.asarray(
            dataset.object_n_verb_to_interaction, dtype=float
        ))
        tgt_num_classes = 600
        
        num_gt = dataset.anno_interaction if args.dataset == "hicodet" else None
        meter = DetectionAPMeter(
            tgt_num_classes, nproc=1,
            num_gt=num_gt,
            algorithm='11P'
        )

        gt_set = []
        pred_list = []

        for batch in tqdm(dataloader):
            inputs = pocket.ops.relocate_to_cuda(batch[0])
            outputs = net(inputs,batch[1])
            # Skip images without detections
            if outputs is None or len(outputs) == 0:
                continue
            # # Batch size is fixed as 1 for inference
            # assert len(output) == 1, f"Batch size is not 1 but {len(outputs)}."
            for output, target in zip(outputs, batch[-1]):
                output = pocket.ops.relocate_to_cpu(output, ignore=True)


                gt_set.append(target['hoi'])

                # Format detections
                boxes = output['boxes']
                boxes_h, boxes_o = boxes[output['pairing']].unbind(0)
                objects = output['objects']
                scores = output['scores']
                verbs = output['labels']

                if net.module.num_classes==117 or net.module.num_classes==407:
                    interactions = conversion[objects, verbs]
                else:
                    interactions = verbs

                # Recover target box scale
                gt_bx_h = net.module.recover_boxes(target['boxes_h'], target['size'])
                gt_bx_o = net.module.recover_boxes(target['boxes_o'], target['size'])
                # Associate detected pairs with ground truth pairs
                labels = torch.zeros_like(scores)
                unique_hoi = interactions.unique()
                
                for hoi_idx in unique_hoi:
                    gt_idx = torch.nonzero(target['hoi'] == hoi_idx).squeeze(1)
                    det_idx = torch.nonzero(interactions == hoi_idx).squeeze(1)
                    if len(gt_idx):
                        labels[det_idx] = associate(
                            (gt_bx_h[gt_idx].view(-1, 4),
                            gt_bx_o[gt_idx].view(-1, 4)),
                            (boxes_h[det_idx].view(-1, 4),
                            boxes_o[det_idx].view(-1, 4)),
                            scores[det_idx].view(-1)
                        )
                        # all_det_idxs.append(det_idx)
                # meter.append(scores, interactions, labels)   # scores human*object*verb, interaction（600), labels
                results = (scores, interactions, labels)
                pred_list.append(results)

        gathered_pred_list = []
        for preds in ddp.all_gather(pred_list):
            gathered_pred_list.extend(preds)
        for pred in gathered_pred_list:
            meter.append(*pred)


        ap = meter.eval()
        return ap

    @torch.no_grad()
    def cache_hico(self, dataloader, cache_dir='matlab'):
        net = self._state.net
        net.eval()

        dataset = dataloader.dataset.dataset
        conversion = torch.from_numpy(np.asarray(
            dataset.object_n_verb_to_interaction, dtype=float
        ))
        object2int = dataset.object_to_interaction

        # Include empty images when counting
        nimages = len(dataset.annotations)
        all_results = np.empty((600, nimages), dtype=object)

        for i, batch in enumerate(tqdm(dataloader)):
            inputs = pocket.ops.relocate_to_cuda(batch[0])
            output = net(inputs)

            # Skip images without detections
            if output is None or len(output) == 0:
                continue
            # Batch size is fixed as 1 for inference
            assert len(output) == 1, f"Batch size is not 1 but {len(output)}."
            output = pocket.ops.relocate_to_cpu(output[0], ignore=True)
            # NOTE Index i is the intra-index amongst images excluding those
            # without ground truth box pairs
            image_idx = dataset._idx[i]
            # Format detections
            boxes = output['boxes']
            boxes_h, boxes_o = boxes[output['pairing']].unbind(0)
            objects = output['objects']
            scores = output['scores']
            verbs = output['labels']
            interactions = conversion[objects, verbs]
            # Rescale the boxes to original image size
            ow, oh = dataset.image_size(i)
            h, w = output['size']
            scale_fct = torch.as_tensor([
                ow / w, oh / h, ow / w, oh / h
            ]).unsqueeze(0)
            boxes_h *= scale_fct
            boxes_o *= scale_fct

            # Convert box representation to pixel indices
            boxes_h[:, 2:] -= 1
            boxes_o[:, 2:] -= 1

            # Group box pairs with the same predicted class
            permutation = interactions.argsort()
            boxes_h = boxes_h[permutation]
            boxes_o = boxes_o[permutation]
            interactions = interactions[permutation]
            scores = scores[permutation]

            # Store results
            unique_class, counts = interactions.unique(return_counts=True)
            n = 0
            for cls_id, cls_num in zip(unique_class, counts):
                all_results[cls_id.long(), image_idx] = torch.cat([
                    boxes_h[n: n + cls_num],
                    boxes_o[n: n + cls_num],
                    scores[n: n + cls_num, None]
                ], dim=1).numpy()
                n += cls_num
        
        # Replace None with size (0,0) arrays
        for i in range(600):
            for j in range(nimages):
                if all_results[i, j] is None:
                    all_results[i, j] = np.zeros((0, 0))
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        # Cache results
        for object_idx in range(80):
            interaction_idx = object2int[object_idx]
            sio.savemat(
                os.path.join(cache_dir, f'detections_{(object_idx + 1):02d}.mat'),
                dict(all_boxes=all_results[interaction_idx])
            )

    @torch.no_grad()
    def cache_vcoco(self, dataloader, cache_dir='vcoco_cache'):
        net = self._state.net
        net.eval()

        dataset = dataloader.dataset.dataset
        all_results = []
        for i, batch in enumerate(tqdm(dataloader)):
            inputs = pocket.ops.relocate_to_cuda(batch[0])
            output = net(inputs)

            # Skip images without detections
            if output is None or len(output) == 0:
                continue
            # Batch size is fixed as 1 for inference
            assert len(output) == 1, f"Batch size is not 1 but {len(output)}."
            output = pocket.ops.relocate_to_cpu(output[0], ignore=True)
            # NOTE Index i is the intra-index amongst images excluding those
            # without ground truth box pairs
            image_id = dataset.image_id(i)
            # Format detections
            boxes = output['boxes']
            boxes_h, boxes_o = boxes[output['pairing']].unbind(0)
            scores = output['scores']
            actions = output['labels']
            # Rescale the boxes to original image size
            ow, oh = dataset.image_size(i)
            h, w = output['size']
            scale_fct = torch.as_tensor([
                ow / w, oh / h, ow / w, oh / h
            ]).unsqueeze(0)
            boxes_h *= scale_fct
            boxes_o *= scale_fct

            for bh, bo, s, a in zip(boxes_h, boxes_o, scores, actions):
                a_name = dataset.actions[a].split()
                result = CacheTemplate(image_id=image_id, person_box=bh.tolist())
                result[a_name[0] + '_agent'] = s.item()
                result['_'.join(a_name)] = bo.tolist() + [s.item()]
                all_results.append(result)

        return all_results