"""
Entry point for training / evaluating the Qwen-based HOI detector.

Architecture: frozen DETR-R50 → SpatialAwarePooling → Qwen2.5-VL (LoRA)
Two-stage training:
  Stage 1 — train SAP only (Qwen fully frozen)
  Stage 2 — freeze SAP, fine-tune Qwen LLM LoRA adapters

This file is intentionally kept as close to main.py as possible so that
all the battle-tested HOI training / evaluation logic in engine.py is
reused without modification.  The only differences from main.py are:
  1. build_qwen_detector() is called instead of build_detector().
  2. The parameter groups reflect the two-stage training schedule.
  3. No CLIP model path is required.
"""
import os
import json
import torch
import random
import warnings
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import wandb

from models.LAIN import build_qwen_detector
from utils.args import get_args

from engine import CustomisedDLE, DebugStopTraining
from datasets import DataFactory, custom_collate
from utils.hico_text_label import hico_unseen_index

warnings.filterwarnings("ignore")


def main(rank, args):
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=args.world_size,
        rank=rank,
    )

    # Fix seed — identical to main.py
    seed = args.seed + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.set_device(rank)

    # ── Datasets — identical to main.py except clip_model_name is not needed ──
    # DataFactory still accepts clip_model_name; pass a dummy value so the
    # existing dataset code doesn't break (it only uses it for CLIP transforms).
    args.clip_model_name = getattr(args, 'clip_model_name', 'ViT-B/16')

    trainset = DataFactory(
        name=args.dataset, partition=args.partitions[0],
        data_root=args.data_root,
        clip_model_name=args.clip_model_name,
        zero_shot=args.zs, zs_type=args.zs_type,
        num_classes=args.num_classes, args=args,
    )
    testset = DataFactory(
        name=args.dataset, partition=args.partitions[1],
        data_root=args.data_root,
        clip_model_name=args.clip_model_name,
        args=args,
    )

    train_loader = DataLoader(
        dataset=trainset,
        collate_fn=custom_collate, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=False, drop_last=True,
        sampler=DistributedSampler(
            trainset,
            num_replicas=args.world_size,
            rank=rank,
        ),
    )

    test_loader = DataLoader(
        dataset=testset,
        collate_fn=custom_collate, batch_size=1,
        num_workers=args.num_workers, pin_memory=False, drop_last=False,
        sampler=torch.utils.data.distributed.DistributedSampler(
            testset, shuffle=False, drop_last=False,
        ),
    )

    args.human_idx = 0
    object_n_verb_to_interaction = trainset.dataset.object_n_verb_to_interaction
    object_to_target = trainset.dataset.object_class_to_target_class

    print('[INFO]: num_classes', args.num_classes)

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_qwen_detector(
        args,
        object_to_target,
        object_n_verb_to_interaction=object_n_verb_to_interaction,
    )

    if args.dataset == 'hicodet' and args.eval:
        model.object_class_to_target_class = testset.dataset.object_class_to_target_class

    # ── Resume checkpoint ─────────────────────────────────────────────────────
    if os.path.exists(args.resume):
        print(f"===>>> Rank {rank}: continue from saved checkpoint {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        checkpoint_state = checkpoint['model_state_dict']

        if bool(getattr(args, 'use_qlora', False) and not args.eval and getattr(args, 'training_stage', 1) == 2):
            filtered_state = {
                k: v for k, v in checkpoint_state.items()
                if not k.startswith('zero_shot_detector.qwen_model.')
            }
            if rank == 0:
                skipped = len(checkpoint_state) - len(filtered_state)
                print(
                    f"[INFO] QLoRA stage-2 resume: skip {skipped} Qwen checkpoint tensors and load only non-Qwen weights from {args.resume}."
                )
            missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)
        else:
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint_state, strict=False)

        if rank == 0:
            if len(missing_keys) > 0:
                print(f"[INFO] load_state_dict missing keys: {len(missing_keys)}")
            if len(unexpected_keys) > 0:
                print(f"[INFO] load_state_dict unexpected keys: {len(unexpected_keys)}")
    else:
        print(f"=> Rank {rank}: start from a randomly initialised model")

    # ── Training stage: freeze / unfreeze parameters ──────────────────────────
    # This is done before wrapping with DDP so that DDP only sees the
    # parameters that actually need gradients.
    if not args.eval:
        model.set_training_stage(args.training_stage)

    # ── Engine — identical to main.py ─────────────────────────────────────────
    engine = CustomisedDLE(
        model, train_loader,
        max_norm=args.clip_max_norm,
        num_classes=args.num_classes,
        print_interval=args.print_interval,
        find_unused_parameters=bool((not args.eval) and getattr(args, 'training_stage', 1) == 2),
        cache_dir=args.output_dir,
        test_loader=test_loader,
        args=args,
    )

    # ── Cache / eval shortcuts — identical to main.py ─────────────────────────
    if args.cache:
        if args.dataset == 'hicodet':
            engine.cache_hico(test_loader, args.output_dir)
        elif args.dataset == 'vcoco':
            engine.cache_vcoco(test_loader, args.output_dir)
        return

    if args.eval:
        model.eval()
        if args.training_stage == 1:
            binary_metrics = engine.test_hico_stage1_binary(test_loader, args)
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
            return

        if args.dataset == 'vcoco':
            import eval_vcoco
            ret = engine.cache_vcoco(test_loader)
            vsrl_annot_file = 'vcoco/data/vcoco/vcoco_test.json'
            coco_file = 'vcoco/data/instances_vcoco_all_2014.json'
            split_file = 'vcoco/data/splits/vcoco_test.ids'
            vcocoeval = eval_vcoco.VCOCOeval(vsrl_annot_file, coco_file, split_file)
            ap = vcocoeval._do_eval(ret, ovr_thresh=0.5)
            print(ap)
            return
        ap = engine.test_hico(test_loader, args)
        num_anno = torch.as_tensor(trainset.dataset.anno_interaction)
        rare = torch.nonzero(num_anno < 10).squeeze(1)
        non_rare = torch.nonzero(num_anno >= 10).squeeze(1)
        print(
            f"The mAP is {ap.mean()*100:.2f},"
            f" rare: {ap[rare].mean()*100:.2f},"
            f" none-rare: {ap[non_rare].mean()*100:.2f},"
        )
        if args.zs:
            zs_hoi_idx = hico_unseen_index[args.zs_type]
            print(f'>>> zero-shot setting({args.zs_type}!!)')
            ap_unseen, ap_seen = [], []
            for i, value in enumerate(ap):
                if i in zs_hoi_idx:
                    ap_unseen.append(value)
                else:
                    ap_seen.append(value)
            ap_unseen = torch.as_tensor(ap_unseen).mean()
            ap_seen   = torch.as_tensor(ap_seen).mean()
            print(
                f"full mAP: {ap.mean()*100:.2f}",
                f"unseen: {ap_unseen*100:.2f}",
                f"seen: {ap_seen*100:.2f}",
            )
        return

    # ── Optimizer — two-stage parameter groups ────────────────────────────────
    # Stage 1: only SAP parameters are trainable.
    # Stage 2: only Qwen LoRA adapter parameters are trainable.
    # In both cases DETR is fully frozen (done inside build_qwen_detector).
    if args.training_stage == 1:
        param_dicts = [
            {
                "params": [
                    p for p in model.zero_shot_detector.spatial_aware_pooling.parameters()
                    if p.requires_grad
                ],
                "lr": args.lr_vit,
            },
            {
                # text_proj and any other trainable params outside SAP
                "params": [
                    p for n, p in model.zero_shot_detector.named_parameters()
                    if p.requires_grad and 'spatial_aware_pooling' not in n
                ],
                "lr": args.lr_head,
            },
        ]
    else:  # stage 2
        qwen_params = [
            p for p in model.zero_shot_detector.qwen_model.parameters()
            if p.requires_grad
        ]
        aux_params = [
            p for n, p in model.zero_shot_detector.named_parameters()
            if p.requires_grad and not n.startswith('qwen_model.')
        ]
        param_dicts = [
            {
                "params": qwen_params,
                "lr": args.lr_vit,
            },
        ]
        if len(aux_params) > 0:
            param_dicts.append({
                "params": aux_params,
                "lr": args.lr_vit,
            })

    optim = torch.optim.AdamW(
        param_dicts, lr=args.lr_vit,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optim, args.lr_drop)

    if os.path.exists(args.resume):
        # Stage-2 starts a new optimization run from stage-1 model weights.
        # Keep model resume, but reset visible training counters to start at 1/epochs.
        if (not args.eval) and getattr(args, 'training_stage', 1) == 2:
            if rank == 0:
                print("[INFO] Stage-2 run: reset epoch/iteration counters while loading model weights from resume checkpoint.")
            engine.update_state_key(
                optimizer=optim, lr_scheduler=lr_scheduler,
                epoch=0, iteration=0,
            )
        else:
            epoch = checkpoint['epoch']
            iteration = checkpoint['iteration']
            state_kwargs = dict(
                optimizer=optim, lr_scheduler=lr_scheduler,
                epoch=epoch, iteration=iteration,
            )
            if args.amp and str(getattr(args, 'amp_dtype', 'fp16')).lower() == 'fp16':
                scaler_state = checkpoint.get('scaler_state_dict')
                if scaler_state is not None:
                    scaler = torch.cuda.amp.GradScaler(enabled=True)
                    scaler.load_state_dict(scaler_state)
                    state_kwargs['scaler'] = scaler
            engine.update_state_key(**state_kwargs)
    else:
        engine.update_state_key(optimizer=optim, lr_scheduler=lr_scheduler)

    # Save args — identical to main.py
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'args.txt'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)

    try:
        engine(args.epochs)
    except DebugStopTraining:
        if rank == 0:
            print('[DEBUG MODE] Training stopped early as requested.')


if __name__ == '__main__':
    args = get_args()
    print(args)

    if args.debug:
        os.environ['WANDB_MODE'] = 'disabled'
        os.environ["MASTER_PORT"] = args.port

    os.environ["WANDB__SERVICE_WAIT"] = "300"
    os.environ["MASTER_ADDR"] = "localhost"

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    args.local_rank = local_rank
    if local_rank == 0:
        wandb.init(project='LAIN-Qwen', name=args.output_dir)

    args.world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    main(local_rank, args)
