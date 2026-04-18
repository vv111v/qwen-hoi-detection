"""
Unary-pairwise transformer for human-object interaction detection

Fred Zhang <frederic.zhang@anu.edu.au>

The Australian National University
Australian Centre for Robotic Vision
"""
import os
import sys
import math
import json
import random
import time

from typing import Any, Dict, Optional, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torchvision
from torch import Tensor
from torchvision.ops.boxes import batched_nms, box_iou
from torchvision.transforms import functional as TF

import numpy as np
import wandb

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from transformers.cache_utils import DynamicCache
except Exception:  # pragma: no cover - fallback for older transformer builds
    AutoProcessor = None
    BitsAndBytesConfig = None
    Qwen2_5_VLForConditionalGeneration = None
    DynamicCache = None

try:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
except Exception:  # pragma: no cover
    LoraConfig = None
    TaskType = None
    get_peft_model = None
    prepare_model_for_kbit_training = None

from utils.hico_list import hico_verbs_sentence
from utils.vcoco_list import vcoco_verbs_sentence
from utils.hico_utils import reserve_indices
from utils.postprocessor import PostProcess
from utils.ops import binary_focal_loss_with_logits
from utils import hico_text_label

sys.path.insert(0, 'detr')
from detr.models.backbone import build_backbone
from detr.models.transformer import build_transformer
from detr.models.detr import DETR
from detr.util import box_ops
from detr.util.misc import nested_tensor_from_tensor_list
sys.path.pop(0)


def _ensure_set_submodule_compat() -> None:
    if hasattr(nn.Module, "set_submodule"):
        return

    def _set_submodule(self: nn.Module, target: str, module: nn.Module) -> None:
        if not target:
            raise ValueError("target must be a non-empty module path")

        parent = self
        path = target.split('.')
        for name in path[:-1]:
            if not hasattr(parent, name):
                raise AttributeError(f"'{type(parent).__name__}' object has no attribute '{name}'")
            parent = getattr(parent, name)
            if not isinstance(parent, nn.Module):
                raise AttributeError(f"'{type(parent).__name__}' object has no submodule '{name}'")

        setattr(parent, path[-1], module)

    nn.Module.set_submodule = _set_submodule


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if x.dtype != layer.weight.dtype or x.device != layer.weight.device:
                x = x.to(dtype=layer.weight.dtype, device=layer.weight.device)
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class SpatialAwarePooling(nn.Module):
    """Spatial-aware pooling module used to build pair features from
    appearance cues, pairwise spatial cues, and global image context.

    The module follows the paper's Section 3.3 / Eq. (4) and Eq. (5):
    1) ROIAlign extracts human / object appearance features.
    2) A 7-D spatial vector U is constructed from box geometry.
    3) Appearance and spatial embeddings are fused.
    4) Cross-attention aggregates global image context.
    5) A linear head predicts interactiveness.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        roi_output_size: int = 7,
        roi_hidden_dim: int = 512,
        pair_hidden_dim: int = 512,
        spatial_hidden_dim: int = 128,
        attn_num_heads: int = 8,
        dropout: float = 0.1,
        spatial_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if embed_dim % attn_num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by attn_num_heads ({attn_num_heads})."
            )

        if isinstance(roi_output_size, int):
            roi_output_size = (roi_output_size, roi_output_size)

        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.roi_output_size = roi_output_size
        self.spatial_scale = spatial_scale

        # 先对空间位置做平均池化得到 [N, C]，再做人/物拼接 [N, 2C] 后降维。
        self.roi_pair_proj = MLP(in_channels * 2, roi_hidden_dim, embed_dim, 2)
        self.spatial_proj = MLP(7, spatial_hidden_dim, embed_dim, 2)
        # 外观特征与空间特征在 dim 上拼接后再降维，和论文中的融合思路一致。
        self.fusion_proj = MLP(embed_dim * 2, pair_hidden_dim, embed_dim, 2)
        self.image_proj = nn.Linear(in_channels, embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=attn_num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.interactiveness_head = nn.Linear(embed_dim, 1)
        prior_prob = 0.05
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.interactiveness_head.bias, bias_value)

    @staticmethod
    def _ensure_box_batch(boxes: Union[Tensor, List[Tensor]], device: torch.device) -> List[Tensor]:
        if isinstance(boxes, torch.Tensor):
            if boxes.dim() == 2:
                boxes = boxes.unsqueeze(0)  # shape: [1, N, 4]
            elif boxes.dim() != 3:
                raise ValueError(f"Expected boxes with shape [B, N, 4] or [N, 4], got {tuple(boxes.shape)}")
            return [boxes[b].to(device=device, dtype=torch.float32) for b in range(boxes.shape[0])]

        if isinstance(boxes, (list, tuple)):
            return [b.to(device=device, dtype=torch.float32) for b in boxes]

        raise TypeError(f"Unsupported box container type: {type(boxes)!r}")

    @staticmethod
    def _pad_sequence(features: List[Tensor], padding_value: float = 0.0):
        batch_size = len(features)
        if batch_size == 0:
            raise ValueError("features must contain at least one batch element")

        max_len = max(feat.shape[0] for feat in features)
        feature_shape = features[0].shape[1:]
        padded = features[0].new_full((batch_size, max_len, *feature_shape), padding_value)
        mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=features[0].device)

        for b_idx, feat in enumerate(features):
            length = feat.shape[0]
            if length == 0:
                continue
            padded[b_idx, :length] = feat
            mask[b_idx, :length] = False

        return padded, mask

    @staticmethod
    def _safe_iou(boxes_h: Tensor, boxes_o: Tensor, eps: float = 1e-6) -> Tensor:
        h_x1 = torch.minimum(boxes_h[:, 0], boxes_h[:, 2])
        h_y1 = torch.minimum(boxes_h[:, 1], boxes_h[:, 3])
        h_x2 = torch.maximum(boxes_h[:, 0], boxes_h[:, 2])
        h_y2 = torch.maximum(boxes_h[:, 1], boxes_h[:, 3])

        o_x1 = torch.minimum(boxes_o[:, 0], boxes_o[:, 2])
        o_y1 = torch.minimum(boxes_o[:, 1], boxes_o[:, 3])
        o_x2 = torch.maximum(boxes_o[:, 0], boxes_o[:, 2])
        o_y2 = torch.maximum(boxes_o[:, 1], boxes_o[:, 3])

        inter_x1 = torch.maximum(h_x1, o_x1)
        inter_y1 = torch.maximum(h_y1, o_y1)
        inter_x2 = torch.minimum(h_x2, o_x2)
        inter_y2 = torch.minimum(h_y2, o_y2)

        inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
        inter_area = inter_w * inter_h

        h_area = (h_x2 - h_x1).clamp(min=0.0) * (h_y2 - h_y1).clamp(min=0.0)
        o_area = (o_x2 - o_x1).clamp(min=0.0) * (o_y2 - o_y1).clamp(min=0.0)
        union = h_area + o_area - inter_area

        return inter_area / (union + eps)

    def _pairwise_spatial_vector(self, boxes_h: Tensor, boxes_o: Tensor, image_size: Tensor) -> Tensor:
        if boxes_h.numel() == 0:
            return boxes_h.new_zeros((0, 7))

        eps = 1e-6
        img_h, img_w = image_size[0].item(), image_size[1].item()

        # 【核心修复】将绝对坐标归一化到 0~1 之间
        boxes_h_norm = boxes_h.clone()
        boxes_o_norm = boxes_o.clone()
        boxes_h_norm[:, [0, 2]] /= img_w
        boxes_h_norm[:, [1, 3]] /= img_h
        boxes_o_norm[:, [0, 2]] /= img_w
        boxes_o_norm[:, [1, 3]] /= img_h

        h_x1 = torch.minimum(boxes_h_norm[:, 0], boxes_h_norm[:, 2])
        h_y1 = torch.minimum(boxes_h_norm[:, 1], boxes_h_norm[:, 3])
        h_x2 = torch.maximum(boxes_h_norm[:, 0], boxes_h_norm[:, 2])
        h_y2 = torch.maximum(boxes_h_norm[:, 1], boxes_h_norm[:, 3])

        o_x1 = torch.minimum(boxes_o_norm[:, 0], boxes_o_norm[:, 2])
        o_y1 = torch.minimum(boxes_o_norm[:, 1], boxes_o_norm[:, 3])
        o_x2 = torch.maximum(boxes_o_norm[:, 0], boxes_o_norm[:, 2])
        o_y2 = torch.maximum(boxes_o_norm[:, 1], boxes_o_norm[:, 3])

        h_w = (h_x2 - h_x1).clamp(min=0.0)
        h_h = (h_y2 - h_y1).clamp(min=0.0)
        o_w = (o_x2 - o_x1).clamp(min=0.0)
        o_h = (o_y2 - o_y1).clamp(min=0.0)

        h_cx = (h_x1 + h_x2) * 0.5
        h_cy = (h_y1 + h_y2) * 0.5
        o_cx = (o_x1 + o_x2) * 0.5
        o_cy = (o_y1 + o_y2) * 0.5

        spatial_u = torch.cat([
            (h_w * h_h).unsqueeze(-1),  
            (o_w * o_h).unsqueeze(-1),  
            (h_w / (h_h + eps)).unsqueeze(-1),  
            (o_w / (o_h + eps)).unsqueeze(-1),  
            self._safe_iou(boxes_h, boxes_o, eps=eps).unsqueeze(-1),  # IoU 本来就是 0-1
            ((h_cx - o_cx) / (h_w + eps)).unsqueeze(-1),  
            ((h_cy - o_cy) / (h_h + eps)).unsqueeze(-1),  
        ], dim=-1)

        return spatial_u

    def forward(
        self,
        f_img: Tensor,
        boxes_h: Union[Tensor, List[Tensor]],
        boxes_o: Union[Tensor, List[Tensor]],
        spatial_scale: Optional[float] = None,
        image_sizes: Optional[Tensor] = None,
        feature_sizes: Optional[Tensor] = None,
    ):
        if f_img.dim() != 4:
            raise ValueError(f"f_img must have shape [B, C, H, W], got {tuple(f_img.shape)}")

        # roi_align 需要 input 与内部计算 dtype 一致，避免 bf16/float32 混用报错。
        target_dtype = self.image_proj.weight.dtype
        if f_img.dtype != target_dtype:
            f_img = f_img.to(dtype=target_dtype)

        device = f_img.device
        spatial_scale = self.spatial_scale if spatial_scale is None else spatial_scale

        boxes_h_list = self._ensure_box_batch(boxes_h, device)
        boxes_o_list = self._ensure_box_batch(boxes_o, device)

        if len(boxes_h_list) != len(boxes_o_list):
            raise ValueError(
                f"boxes_h and boxes_o must contain the same number of images, got {len(boxes_h_list)} vs {len(boxes_o_list)}"
            )

        batch_size = f_img.shape[0]
        if len(boxes_h_list) != batch_size:
            raise ValueError(
                f"Batch size mismatch: f_img has {batch_size} images, but boxes contain {len(boxes_h_list)} entries."
            )

        # 当提供了原图尺寸与视觉特征图尺寸时，按每张图做坐标缩放，
        # 避免把 DETR 像素坐标直接用于 Qwen 网格特征导致 ROI 错位。
        if image_sizes is not None and feature_sizes is not None:
            if image_sizes.shape[0] != batch_size or feature_sizes.shape[0] != batch_size:
                raise ValueError("image_sizes / feature_sizes batch size does not match f_img.")

            scaled_boxes_h_list: List[Tensor] = []
            scaled_boxes_o_list: List[Tensor] = []
            for b_idx in range(batch_size):
                img_h = float(image_sizes[b_idx, 0].item())
                img_w = float(image_sizes[b_idx, 1].item())
                feat_h = float(feature_sizes[b_idx, 0].item())
                feat_w = float(feature_sizes[b_idx, 1].item())

                if img_h <= 0 or img_w <= 0:
                    raise ValueError("Invalid image size encountered while scaling boxes.")

                sx = feat_w / img_w
                sy = feat_h / img_h

                bh = boxes_h_list[b_idx].clone()
                bo = boxes_o_list[b_idx].clone()
                bh[:, [0, 2]] = bh[:, [0, 2]] * sx
                bh[:, [1, 3]] = bh[:, [1, 3]] * sy
                bo[:, [0, 2]] = bo[:, [0, 2]] * sx
                bo[:, [1, 3]] = bo[:, [1, 3]] * sy

                scaled_boxes_h_list.append(bh)
                scaled_boxes_o_list.append(bo)

            roi_boxes_h_list = scaled_boxes_h_list
            roi_boxes_o_list = scaled_boxes_o_list
            roi_spatial_scale = 1.0
        else:
            roi_boxes_h_list = boxes_h_list
            roi_boxes_o_list = boxes_o_list
            roi_spatial_scale = spatial_scale

        pair_counts = [boxes_h_list[b].shape[0] for b in range(batch_size)]
        if any(boxes_h_list[b].shape[0] != boxes_o_list[b].shape[0] for b in range(batch_size)):
            raise ValueError("Each image must provide the same number of human and object proposals.")

        total_pairs = sum(pair_counts)
        if total_pairs == 0:
            empty_feat = f_img.new_zeros((batch_size, 0, self.embed_dim))
            empty_score = f_img.new_zeros((batch_size, 0))
            empty_mask = torch.ones((batch_size, 0), dtype=torch.bool, device=device)
            return empty_feat, empty_score, empty_score, empty_mask

        # ---------------------------------------------------------
        # 【核弹级性能修复】：绕过 PyTorch bfloat16 Bug + 解决显存爆炸！
        # ---------------------------------------------------------
        f_img_fp32 = f_img.to(torch.float32)
        sample_ratio = self.roi_output_size[0] if isinstance(self.roi_output_size, tuple) else self.roi_output_size
        
        pooled_h = torchvision.ops.roi_align(
            f_img_fp32,
            roi_boxes_h_list,
            output_size=(1, 1),
            spatial_scale=roi_spatial_scale,
            sampling_ratio=sample_ratio,
            aligned=True,
        ).to(f_img.dtype)  # shape: [sum_pairs, C, 1, 1]

        pooled_o = torchvision.ops.roi_align(
            f_img_fp32,
            roi_boxes_o_list,
            output_size=(1, 1),
            spatial_scale=roi_spatial_scale,
            sampling_ratio=sample_ratio,
            aligned=True,
        ).to(f_img.dtype)  # shape: [sum_pairs, C, 1, 1]
        # ---------------------------------------------------------

        pooled_h = pooled_h.flatten(2).mean(dim=-1)  # shape: [sum_pairs, C]
        pooled_o = pooled_o.flatten(2).mean(dim=-1)  # shape: [sum_pairs, C]
        pair_roi = torch.cat([pooled_h, pooled_o], dim=-1)  # shape: [sum_pairs, 2 * C]
        pair_feat = self.roi_pair_proj(pair_roi)  # shape: [sum_pairs, embed_dim]

        # 计算空间特征
        spatial_u = torch.cat(
            [self._pairwise_spatial_vector(bh, bo, size) for bh, bo, size in zip(boxes_h_list, boxes_o_list, image_sizes)],
            dim=0,
        )
        spatial_feat = self.spatial_proj(spatial_u)  # shape: [sum_pairs, embed_dim]

        pair_feat = torch.cat([pair_feat, spatial_feat], dim=-1)  # shape: [sum_pairs, 2 * embed_dim]
        pair_feat = self.fusion_proj(pair_feat)  # shape: [sum_pairs, embed_dim]

        pair_feat, pair_mask = self._pad_sequence(torch.split(pair_feat, pair_counts, dim=0))  # shape: [B, max_pairs, C]
        pair_feat = pair_feat.masked_fill(pair_mask.unsqueeze(-1), 0.0)  # shape: [B, max_pairs, C]

        img_tokens = f_img.flatten(2).transpose(1, 2)  # shape: [B, H * W, C]
        img_tokens = self.image_proj(img_tokens)  # shape: [B, H * W, C]

        img_key_padding_mask = None
        if feature_sizes is not None:
            max_h, max_w = f_img.shape[-2], f_img.shape[-1]
            feat_h = feature_sizes[:, 0].to(device=device).floor().long().clamp(min=0, max=max_h)
            feat_w = feature_sizes[:, 1].to(device=device).floor().long().clamp(min=0, max=max_w)

            h_idx = torch.arange(max_h, device=device).view(1, max_h, 1)
            w_idx = torch.arange(max_w, device=device).view(1, 1, max_w)
            valid_hw = (h_idx < feat_h.view(-1, 1, 1)) & (w_idx < feat_w.view(-1, 1, 1))
            img_key_padding_mask = ~valid_hw.reshape(batch_size, max_h * max_w)

        attn_out, _ = self.cross_attn(
            query=pair_feat,
            key=img_tokens,
            value=img_tokens,
            key_padding_mask=img_key_padding_mask,
        )  # shape: [B, max_pairs, C]
        attn_out = attn_out.masked_fill(pair_mask.unsqueeze(-1), 0.0)
        pair_feat = self.attn_norm(pair_feat + attn_out)  # shape: [B, max_pairs, C]
        pair_feat = pair_feat.masked_fill(pair_mask.unsqueeze(-1), 0.0)

        interactiveness_logits = self.interactiveness_head(pair_feat).squeeze(-1) 
        interactiveness_logits = interactiveness_logits.masked_fill(pair_mask, -10000.0) # Mask
        
        interactiveness = torch.sigmoid(interactiveness_logits) 

        pair_feat = pair_feat.masked_fill(pair_mask.unsqueeze(-1), 0.0) 

        return pair_feat, interactiveness, interactiveness_logits, pair_mask


class ZeroShotHOIDetector(nn.Module):
    """Zero-shot HOI detector: SpatialAwarePooling + Qwen2.5-VL (LoRA) two-stage.

    Stage 1 — train SpatialAwarePooling only; Qwen fully frozen.
    Stage 2 — freeze SAP and Qwen vision encoder; enable Qwen LLM LoRA adapters.
    """

    def __init__(
        self,
        args=None,
        in_channels: int = 768,
        embed_dim: int = 768,
        num_heads: int = 8,
        roi_output_size: int = 7,
        default_candidate_prompts: Optional[List[str]] = None,
        spatial_scale: float = 1.0,
        qwen_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.args = args
        self.embed_dim = embed_dim
        self.qwen_model_name = qwen_model_name
        self.cache_dir = cache_dir

        self.spatial_aware_pooling = SpatialAwarePooling(
            in_channels=in_channels,
            embed_dim=embed_dim,
            roi_output_size=roi_output_size,
            attn_num_heads=num_heads,
            spatial_scale=spatial_scale,
        )

        # Vision feature adapter (lazy-init if Qwen vision dim ≠ SAP in_channels)
        self.vision_proj: Optional[nn.Linear] = None

        # 【核心优化】：读取命令行的梯度缓存参数
        use_gc = getattr(args, 'use_gradient_checkpointing', False) if args is not None else False
        use_qlora = getattr(args, 'use_qlora', False) if args is not None else False
        self.qwen_model, self.qwen_processor = self.build_mllm(
            model_name=qwen_model_name,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            cache_dir=cache_dir,
            use_gradient_checkpointing=use_gc,
            use_qlora=use_qlora,
            bnb_4bit_quant_type=getattr(args, 'bnb_4bit_quant_type', 'nf4') if args is not None else 'nf4',
            bnb_4bit_compute_dtype=getattr(args, 'bnb_4bit_compute_dtype', 'bf16') if args is not None else 'bf16',
            bnb_4bit_use_double_quant=getattr(args, 'bnb_4bit_use_double_quant', False) if args is not None else False,
        )
        self._freeze_qwen_vision_encoder()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # Project Qwen LLM hidden states → SAP embed_dim.
        # hidden_size is read dynamically so the code works for any Qwen variant (3B/7B/72B).
        _qwen_cfg = getattr(self.qwen_model, "config", None)
        if _qwen_cfg is None:
            # peft wraps the base model; try one level deeper
            _qwen_cfg = getattr(getattr(self.qwen_model, "model", None), "config", None)
        qwen_hidden_size: int = getattr(_qwen_cfg, "hidden_size", 2048)

        self.inter_token_proj = nn.Linear(embed_dim, qwen_hidden_size)
        self.learnable_x_token = nn.Parameter(torch.randn(qwen_hidden_size) * 0.02)

        default_num_candidates = getattr(args, "num_candidates", 1) if args is not None else 1
        if default_candidate_prompts is None:
            self.default_candidate_prompts = [
                f"candidate interaction {idx} <|hoi|>" for idx in range(default_num_candidates)
            ]
        else:
            self.default_candidate_prompts = default_candidate_prompts

    @staticmethod
    def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
        for param in module.parameters():
            param.requires_grad = requires_grad

    @staticmethod
    def _maybe_set_requires_grad_by_name(module: nn.Module, predicate, requires_grad: bool) -> None:
        for name, param in module.named_parameters():
            if predicate(name):
                param.requires_grad = requires_grad

    @staticmethod
    def _ensure_hf_mirror() -> None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    @staticmethod
    def _parse_dtype(dtype_name: str) -> torch.dtype:
        dtype_name = str(dtype_name).lower()
        if dtype_name == 'bf16':
            return torch.bfloat16
        if dtype_name == 'fp16':
            return torch.float16
        if dtype_name == 'fp32':
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    @classmethod
    def build_mllm(
        cls,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        cache_dir: Optional[str] = None,
        use_gradient_checkpointing: bool = False,
        use_qlora: bool = False,
        bnb_4bit_quant_type: str = 'nf4',
        bnb_4bit_compute_dtype: str = 'bf16',
        bnb_4bit_use_double_quant: bool = False,
    ):
        """Build the Qwen2.5-VL backbone and attach LoRA to the LLM block."""
        if AutoProcessor is None or Qwen2_5_VLForConditionalGeneration is None:
            raise ImportError("transformers does not provide Qwen2.5-VL support in this environment.")

        cls._ensure_hf_mirror()
        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        _ensure_set_submodule_compat()
        if use_qlora and use_gradient_checkpointing:
            raise ValueError("--use_qlora and --use_gradient_checkpointing must not be enabled together.")
        if use_qlora and BitsAndBytesConfig is None:
            raise ImportError("transformers BitsAndBytesConfig is required for --use_qlora.")
        if use_qlora and prepare_model_for_kbit_training is None:
            raise ImportError("peft.prepare_model_for_kbit_training is required for --use_qlora.")

        model_kwargs = dict(
            trust_remote_code=True,
            cache_dir=cache_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map={"": local_rank}, # 【关键】：卡死模型分配，防 OOM
            attn_implementation="sdpa",
        )
        if use_qlora:
            bnb_compute_dtype = cls._parse_dtype(bnb_4bit_compute_dtype)
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=bnb_compute_dtype,
                bnb_4bit_use_double_quant=bool(bnb_4bit_use_double_quant),
            )

        qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            **model_kwargs,
        )
        if use_qlora:
            qwen_model = prepare_model_for_kbit_training(
                qwen_model,
                use_gradient_checkpointing=False,
            )
            if local_rank == 0:
                print(
                    f"[INFO] QLoRA Enabled: 4-bit {bnb_4bit_quant_type}, "
                    f"compute_dtype={bnb_4bit_compute_dtype}, "
                    f"double_quant={bool(bnb_4bit_use_double_quant)}."
                )

        # ========================================================
        # 【核心控制】：基于开关来决定是否启用梯度检查点
        # ========================================================
        if use_gradient_checkpointing:
            if hasattr(qwen_model, "enable_input_require_grads"):
                qwen_model.enable_input_require_grads()
            if hasattr(qwen_model, "gradient_checkpointing_enable"):
                qwen_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if local_rank == 0:
                    print("[INFO] Gradient Checkpointing Enabled for Qwen (Memory saving mode).")
        else:
            if local_rank == 0:
                print("[INFO] Gradient Checkpointing Disabled (Fast mode).")

        # Freeze vision encoder parameters at load time.
        for name, param in qwen_model.named_parameters():
            lower_name = name.lower()
            if any(key in lower_name for key in ("vision", "visual", "vision_tower", "vit")):
                param.requires_grad = False

        if get_peft_model is None or LoraConfig is None or TaskType is None:
            return qwen_model, processor

        lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        llm_module = None
        llm_attr = None
        for candidate_attr in ("model", "language_model", "llm", "text_model"):
            candidate = getattr(qwen_model, candidate_attr, None)
            if isinstance(candidate, nn.Module):
                llm_module = candidate
                llm_attr = candidate_attr
                break
        if llm_module is None:
            llm_module = qwen_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=lora_targets,
        )
        llm_module = get_peft_model(llm_module, lora_cfg)

        if llm_attr is not None:
            setattr(qwen_model, llm_attr, llm_module)
        else:
            qwen_model = llm_module

        return qwen_model, processor

    def _freeze_qwen_vision_encoder(self) -> None:
        self._maybe_set_requires_grad_by_name(
            self.qwen_model,
            lambda n: any(key in n.lower() for key in ("vision", "visual", "vision_tower", "vit")),
            False,
        )

    def _set_qwen_lora_requires_grad(self, requires_grad: bool) -> None:
        # LoRA adapters are identifiable by the standard peft naming.
        for name, param in self.qwen_model.named_parameters():
            lower_name = name.lower()
            is_vision = any(key in lower_name for key in ("vision", "visual", "vision_tower", "vit"))
            is_lora = "lora_" in lower_name or ".lora" in lower_name or lower_name.endswith("lora_a.weight") or lower_name.endswith("lora_b.weight")
            param.requires_grad = bool(requires_grad and is_lora and not is_vision)

    def set_training_stage(self, stage: int):
        """Switch the two-stage optimization state."""
        if stage not in (1, 2):
            raise ValueError(f"Unsupported training stage: {stage}. Expected 1 or 2.")

        if stage == 1:
            self._set_requires_grad(self.spatial_aware_pooling, True)
            self._set_requires_grad(self.qwen_model, False)

            self.inter_token_proj.requires_grad_(False)
            self.learnable_x_token.requires_grad = False
            self.logit_scale.requires_grad = False
        else:
            self._set_requires_grad(self.spatial_aware_pooling, False)
            self._set_requires_grad(self.qwen_model, False)
            self._set_qwen_lora_requires_grad(True)
            self._freeze_qwen_vision_encoder()

            self.inter_token_proj.requires_grad_(True)
            self.learnable_x_token.requires_grad = True
            self.logit_scale.requires_grad = True

    def _prepare_vision_inputs(self, images: Union[Tensor, List[Tensor]], device: torch.device) -> Dict[str, Tensor]:
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def _to_unit_range(batch: Tensor) -> Tensor:
            bmin = float(batch.min().item())
            bmax = float(batch.max().item())
            if bmin >= 0.0 and bmax <= 1.0:
                return batch
            return (batch * std + mean).clamp(0.0, 1.0)

        if isinstance(images, torch.Tensor):
            imgs = _to_unit_range(images.to(device=device))
            pil_imgs = [TF.to_pil_image(im.cpu()) for im in imgs]
        else:
            pil_imgs = []
            for im in images:
                im4 = im.unsqueeze(0) if im.dim() == 3 else im
                im_unit = _to_unit_range(im4.to(device=device))
                pil_imgs.append(TF.to_pil_image(im_unit.squeeze(0).cpu()))

        vision_inputs = self.qwen_processor.image_processor(images=pil_imgs, return_tensors="pt")
        vision_inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in vision_inputs.items()}
        return vision_inputs

    def _encode_image_feature_map(self, images: Union[Tensor, List[Tensor]], device: torch.device) -> Tuple[Tensor, Tensor]:
        vision_inputs = self._prepare_vision_inputs(images, device)

        vision_tower = getattr(self.qwen_model, "visual", None)
        if vision_tower is None:
            inner_model = getattr(self.qwen_model, "model", None)
            vision_tower = getattr(inner_model, "visual", None)
            
        if vision_tower is None:
            raise RuntimeError("Qwen model does not expose visual tower; cannot extract vision features.")

        with torch.no_grad():
            pixel_values = vision_inputs["pixel_values"].to(
                device=device, 
                dtype=self.qwen_model.dtype
            )
            image_grid_thw = vision_inputs["image_grid_thw"].to(device)
            vision_outputs = vision_tower(
                hidden_states=pixel_values,
                grid_thw=image_grid_thw
            )

        if isinstance(vision_outputs, torch.Tensor):
            feat_seq = vision_outputs
        else:
            feat_seq = getattr(vision_outputs, "last_hidden_state", None)
            if feat_seq is None:
                feat_seq = vision_outputs[0]

        if feat_seq.dim() == 3:
            feat_seq = feat_seq.squeeze(0)

        # 【修复1（同fast版）】visual tower 永远冻结，detach() 斩断与其计算图的连接
        feat_seq = feat_seq.detach()

        C = feat_seq.shape[-1]
        B = len(images)

        merge_size = int(getattr(vision_tower, "spatial_merge_size", 2))
        if merge_size <= 0:
            merge_size = 2

        merged_hw = image_grid_thw[:, 1:] // merge_size

        f_img_list = []
        img_embeds_list = []
        start_idx = 0
        
        for b in range(B):
            h_feat = int(merged_hw[b, 0].item())
            w_feat = int(merged_hw[b, 1].item())
            seq_len = h_feat * w_feat

            curr_feat_seq = feat_seq[start_idx : start_idx + seq_len]
            start_idx += seq_len

            curr_f_img = curr_feat_seq.view(h_feat, w_feat, C).permute(2, 0, 1).contiguous()
            f_img_list.append(curr_f_img)
            # clone() 使每个元素独立存储，不再持有对 feat_seq 大张量底层 storage 的引用
            img_embeds_list.append(curr_feat_seq.contiguous().clone())

        max_h = max([f.shape[1] for f in f_img_list])
        max_w = max([f.shape[2] for f in f_img_list])
        
        f_img_padded = torch.zeros((B, C, max_h, max_w), dtype=feat_seq.dtype, device=device)
        for b in range(B):
            h, w = f_img_list[b].shape[1], f_img_list[b].shape[2]
            f_img_padded[b, :, :h, :w] = f_img_list[b]

        # 【修复4（同fast版）】释放原始大张量和临时列表
        feat_sizes = merged_hw.to(device=device, dtype=torch.float32)
        del feat_seq, f_img_list
        return f_img_padded, feat_sizes, img_embeds_list
    
    def _encode_image_feature_map_fast(self, vision_inputs: Dict[str, Tensor], device: torch.device) -> Tuple[Tensor, Tensor, List[Tensor]]:
        vision_tower = getattr(self.qwen_model, "visual", None)
        if vision_tower is None:
            inner_model = getattr(self.qwen_model, "model", None)
            vision_tower = getattr(inner_model, "visual", None)
            
        with torch.no_grad():
            pixel_values = vision_inputs["pixel_values"].to(device=device, dtype=self.qwen_model.dtype)
            image_grid_thw = vision_inputs["image_grid_thw"].to(device)

            vision_outputs = vision_tower(
                hidden_states=pixel_values,
                grid_thw=image_grid_thw
            )

        if isinstance(vision_outputs, torch.Tensor):
            feat_seq = vision_outputs
        else:
            feat_seq = getattr(vision_outputs, "last_hidden_state", None)
            if feat_seq is None:
                if isinstance(vision_outputs, (list, tuple)):
                    feat_seq = vision_outputs[0]
                else:
                    feat_seq = vision_outputs[0]

        if feat_seq.dim() == 3:
            feat_seq = feat_seq.squeeze(0)

        # 【修复1】visual tower 永远冻结，detach() 斩断与其计算图的连接，
        # 防止 img_embeds_list 的切片张量通过后续 chunk_embeds 赋值把视觉编码器
        # 的节点拉入反向图，导致每个 iter 的图节点不断累积、显存单调上涨。
        feat_seq = feat_seq.detach()

        C = feat_seq.shape[-1]
        merge_size = int(getattr(vision_tower, "spatial_merge_size", 2))
        merged_hw = image_grid_thw[:, 1:] // merge_size
        B = merged_hw.shape[0]

        f_img_list, img_embeds_list = [], []
        start_idx = 0
        for b in range(B):
            h_feat, w_feat = int(merged_hw[b, 0]), int(merged_hw[b, 1])
            seq_len = h_feat * w_feat
            curr_feat_seq = feat_seq[start_idx : start_idx + seq_len]
            start_idx += seq_len
            f_img_list.append(curr_feat_seq.view(h_feat, w_feat, C).permute(2, 0, 1).contiguous())
            # clone() 使每个元素独立存储，不再持有对 feat_seq 大张量底层 storage 的引用
            img_embeds_list.append(curr_feat_seq.contiguous().clone())

        max_h = max([f.shape[1] for f in f_img_list])
        max_w = max([f.shape[2] for f in f_img_list])
        f_img_padded = torch.zeros((B, C, max_h, max_w), dtype=feat_seq.dtype, device=device)
        for b in range(B):
            h, w = f_img_list[b].shape[1], f_img_list[b].shape[2]
            f_img_padded[b, :, :h, :w] = f_img_list[b]

        # 【修复4】释放原始大张量和临时列表，让 GC 尽早回收底层 storage
        del feat_seq, f_img_list

        return f_img_padded, merged_hw.to(device=device, dtype=torch.float32), img_embeds_list

    @staticmethod
    def _find_subsequence_positions(sequence: Sequence[int], pattern: Sequence[int]) -> List[int]:
        if len(pattern) == 0 or len(sequence) < len(pattern):
            return []
        starts: List[int] = []
        pat_len = len(pattern)
        for i in range(len(sequence) - pat_len + 1):
            if list(sequence[i:i + pat_len]) == list(pattern):
                starts.append(i)
        return starts



    @staticmethod
    def _clone_dynamic_cache(cache: Optional[DynamicCache]) -> Optional[DynamicCache]:
        if cache is None or DynamicCache is None:
            return cache
        legacy = cache.to_legacy_cache()
        cloned_legacy = tuple(
            (
                key.clone(),
                value.clone(),
            )
            for key, value in legacy
        )
        return DynamicCache.from_legacy_cache(cloned_legacy)

    def _run_chunk_without_prefix_cache(
        self,
        text_model: nn.Module,
        emb_layer: nn.Module,
        local_p_indices: List[int],
        prompts_list: List[List[str]],
        img_embeds_list: List[Tensor],
        b_idx: int,
        img_pad_id: int,
        inter_ids: List[int],
        hoi_ids: List[int],
        hoi_marker: str,
        inter_hidden_all: Tensor,
        x_hidden: Tensor,
        ans_logits_dict: Dict[int, Tensor],
        device: torch.device,
    ) -> None:
        L = img_embeds_list[b_idx].shape[0]
        img_placeholder = "<|vision_start|>" + "<|image_pad|>" * L + "<|vision_end|>\n"

        questions = []
        for p_idx in local_p_indices:
            prompts = prompts_list[p_idx]
            prompt_with_tag = []
            for p in prompts:
                base = str(p).strip()
                if base.endswith("<|hoi|>"):
                    base = base[:-7].rstrip()
                prompt_with_tag.append(f"{base}{hoi_marker}")

            q = (
                img_placeholder +
                f"Question: The interaction features are {' @'} . "
                f"Select the correct interaction from the list: "
                + " , ".join(prompt_with_tag)
            )
            questions.append(q)

        encoded = self.qwen_processor(
            text=questions, return_tensors="pt", padding=True, truncation=True
        )
        chunk_input_ids = encoded["input_ids"].to(device)
        chunk_mask = encoded["attention_mask"].to(device)
        chunk_embeds = emb_layer(chunk_input_ids).clone()

        for local_i, global_i in enumerate(local_p_indices):
            img_mask_local = (chunk_input_ids[local_i] == img_pad_id)
            if img_mask_local.sum() == L:
                chunk_embeds[local_i, img_mask_local] = img_embeds_list[b_idx].to(dtype=chunk_embeds.dtype)

            ids_list = chunk_input_ids[local_i].tolist()

            inter_starts = self._find_subsequence_positions(ids_list, inter_ids)
            if inter_starts:
                inter_s = inter_starts[0]
                chunk_embeds[local_i, inter_s:inter_s + len(inter_ids)] = inter_hidden_all[global_i].unsqueeze(0).expand(len(inter_ids), -1).to(dtype=chunk_embeds.dtype)

            hoi_starts = self._find_subsequence_positions(ids_list, hoi_ids)
            for s in hoi_starts:
                chunk_embeds[local_i, s:s + len(hoi_ids)] = x_hidden.unsqueeze(0).expand(len(hoi_ids), -1).to(dtype=chunk_embeds.dtype)

        chunk_outputs = text_model(
            inputs_embeds=chunk_embeds,
            attention_mask=chunk_mask,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        )
        chunk_last = getattr(chunk_outputs, "last_hidden_state", None)
        if chunk_last is None:
            chunk_last = chunk_outputs[0]

        for local_i, global_i in enumerate(local_p_indices):
            ids_list = chunk_input_ids[local_i].tolist()
            inter_starts = self._find_subsequence_positions(ids_list, inter_ids)
            hoi_starts = self._find_subsequence_positions(ids_list, hoi_ids)

            if len(hoi_starts) == 0 or len(inter_starts) == 0:
                ans_logits_dict[global_i] = x_hidden.new_zeros((0,))
            else:
                inter_pos = inter_starts[0] + len(inter_ids) - 1
                hoi_positions = [s + len(hoi_ids) - 1 for s in hoi_starts]

                f_inter_out = chunk_last[local_i, inter_pos]
                f_hoi_out = chunk_last[local_i, hoi_positions]

                f_inter_n = F.normalize(f_inter_out, dim=-1)
                f_hoi_n = F.normalize(f_hoi_out, dim=-1)

                logits = torch.matmul(f_hoi_n, f_inter_n) * self.logit_scale.exp()
                ans_logits_dict[global_i] = logits

    def _run_chunk_with_prefix_cache(
        self,
        text_model: nn.Module,
        emb_layer: nn.Module,
        local_p_indices: List[int],
        prompts_list: List[List[str]],
        img_embeds_list: List[Tensor],
        b_idx: int,
        img_pad_id: int,
        inter_ids: List[int],
        hoi_ids: List[int],
        hoi_marker: str,
        inter_marker: str,
        inter_hidden_all: Tensor,
        x_hidden: Tensor,
        ans_logits_dict: Dict[int, Tensor],
        device: torch.device,
    ) -> None:
        if DynamicCache is None:
            raise RuntimeError("DynamicCache is unavailable")

        L = img_embeds_list[b_idx].shape[0]
        img_placeholder = "<|vision_start|>" + "<|image_pad|>" * L + "<|vision_end|>\n"
        prefix_text = img_placeholder + "Question: The interaction features are "
        prefix_encoded = self.qwen_processor(
            text=[prefix_text], return_tensors="pt", padding=True, truncation=True
        )
        prefix_input_ids = prefix_encoded["input_ids"].to(device)
        prefix_mask = prefix_encoded["attention_mask"].to(device)
        prefix_embeds = emb_layer(prefix_input_ids).clone()
        prefix_img_mask = (prefix_input_ids[0] == img_pad_id)
        if prefix_img_mask.sum() == L:
            prefix_embeds[0, prefix_img_mask] = img_embeds_list[b_idx].to(dtype=prefix_embeds.dtype)

        prefix_len = int(prefix_mask[0].sum().item())
        if prefix_len <= 0:
            raise RuntimeError("Empty prefix in shared-prefix cache path")

        suffix_texts = []
        suffix_prompts = []
        for p_idx in local_p_indices:
            prompts = prompts_list[p_idx]
            prompt_with_tag = []
            for p in prompts:
                base = str(p).strip()
                if base.endswith("<|hoi|>"):
                    base = base[:-7].rstrip()
                prompt_with_tag.append(f"{base}{hoi_marker}")
            suffix_prompts.append(prompt_with_tag)
            suffix_texts.append(
                f"{inter_marker} . Select the correct interaction from the list: "
                + " , ".join(prompt_with_tag)
            )

        suffix_encoded = self.qwen_processor(
            text=suffix_texts, return_tensors="pt", padding=True, truncation=True
        )
        suffix_input_ids = suffix_encoded["input_ids"].to(device)
        suffix_mask = suffix_encoded["attention_mask"].to(device)
        suffix_embeds = emb_layer(suffix_input_ids).clone()

        for local_i, global_i in enumerate(local_p_indices):
            valid_len = int(suffix_mask[local_i].sum().item())
            ids_list = suffix_input_ids[local_i, :valid_len].tolist()
            inter_starts = self._find_subsequence_positions(ids_list, inter_ids)
            if inter_starts:
                inter_s = inter_starts[0]
                suffix_embeds[local_i, inter_s:inter_s + len(inter_ids)] = inter_hidden_all[global_i].unsqueeze(0).expand(len(inter_ids), -1).to(dtype=suffix_embeds.dtype)

            hoi_starts = self._find_subsequence_positions(ids_list, hoi_ids)
            for s in hoi_starts:
                suffix_embeds[local_i, s:s + len(hoi_ids)] = x_hidden.unsqueeze(0).expand(len(hoi_ids), -1).to(dtype=suffix_embeds.dtype)

        prefix_outputs = text_model(
            inputs_embeds=prefix_embeds,
            attention_mask=prefix_mask,
            output_hidden_states=False,
            use_cache=True,
            return_dict=True,
        )
        base_cache = self._clone_dynamic_cache(getattr(prefix_outputs, "past_key_values", None))
        if base_cache is None:
            raise RuntimeError("Prefix cache was not returned by text model")

        for local_i, global_i in enumerate(local_p_indices):
            valid_len = int(suffix_mask[local_i].sum().item())
            if valid_len <= 0:
                ans_logits_dict[global_i] = x_hidden.new_zeros((0,))
                continue

            single_cache = self._clone_dynamic_cache(base_cache)
            single_suffix_embeds = suffix_embeds[local_i:local_i + 1, :valid_len]
            single_cache_position = torch.arange(prefix_len, prefix_len + valid_len, device=device)
            single_full_mask = torch.ones(
                (1, prefix_len + valid_len),
                dtype=suffix_mask.dtype,
                device=device,
            )

            suffix_outputs = text_model(
                inputs_embeds=single_suffix_embeds,
                attention_mask=single_full_mask,
                output_hidden_states=False,
                use_cache=True,
                past_key_values=single_cache,
                cache_position=single_cache_position,
                return_dict=True,
            )
            suffix_last = getattr(suffix_outputs, "last_hidden_state", None)
            if suffix_last is None:
                suffix_last = suffix_outputs[0]

            ids_list = suffix_input_ids[local_i, :valid_len].tolist()
            inter_starts = self._find_subsequence_positions(ids_list, inter_ids)
            hoi_starts = self._find_subsequence_positions(ids_list, hoi_ids)
            if len(hoi_starts) == 0 or len(inter_starts) == 0:
                ans_logits_dict[global_i] = x_hidden.new_zeros((0,))
                continue

            inter_pos = inter_starts[0] + len(inter_ids) - 1
            hoi_positions = [s + len(hoi_ids) - 1 for s in hoi_starts]
            f_inter_out = suffix_last[0, inter_pos]
            f_hoi_out = suffix_last[0, hoi_positions]
            f_inter_n = F.normalize(f_inter_out, dim=-1)
            f_hoi_n = F.normalize(f_hoi_out, dim=-1)
            logits = torch.matmul(f_hoi_n, f_inter_n) * self.logit_scale.exp()
            ans_logits_dict[global_i] = logits

    def _maybe_run_eval_chunk_with_prefix_cache(
        self,
        text_model: nn.Module,
        emb_layer: nn.Module,
        local_p_indices: List[int],
        prompts_list: List[List[str]],
        img_embeds_list: List[Tensor],
        b_idx: int,
        img_pad_id: int,
        inter_ids: List[int],
        hoi_ids: List[int],
        hoi_marker: str,
        inter_marker: str,
        inter_hidden_all: Tensor,
        x_hidden: Tensor,
        ans_logits_dict: Dict[int, Tensor],
        device: torch.device,
    ) -> None:
        try:
            self._run_chunk_with_prefix_cache(
                text_model=text_model,
                emb_layer=emb_layer,
                local_p_indices=local_p_indices,
                prompts_list=prompts_list,
                img_embeds_list=img_embeds_list,
                b_idx=b_idx,
                img_pad_id=img_pad_id,
                inter_ids=inter_ids,
                hoi_ids=hoi_ids,
                hoi_marker=hoi_marker,
                inter_marker=inter_marker,
                inter_hidden_all=inter_hidden_all,
                x_hidden=x_hidden,
                ans_logits_dict=ans_logits_dict,
                device=device,
            )
        except Exception as exc:
            if getattr(self, "_shared_prefix_cache_warned", False) is False and getattr(self.args, 'local_rank', 0) == 0:
                print(f"[WARN] Shared-prefix cache fallback triggered: {exc}")
                self._shared_prefix_cache_warned = True
            self._run_chunk_without_prefix_cache(
                text_model=text_model,
                emb_layer=emb_layer,
                local_p_indices=local_p_indices,
                prompts_list=prompts_list,
                img_embeds_list=img_embeds_list,
                b_idx=b_idx,
                img_pad_id=img_pad_id,
                inter_ids=inter_ids,
                hoi_ids=hoi_ids,
                hoi_marker=hoi_marker,
                inter_hidden_all=inter_hidden_all,
                x_hidden=x_hidden,
                ans_logits_dict=ans_logits_dict,
                device=device,
            )

    def _one_pass_deterministic_match_batch_dynamic_global(
        self,
        pair_vecs: Tensor,             # [Global_Pairs, Embed_Dim]
        prompts_list: List[List[str]], # 全局 Pair 的 Prompt 列表
        img_embeds_list: List[Tensor], # 全局图的 f_img 列表
        img_embeds_idx: List[int],     # 标记每一行属于哪张图
        device: torch.device,
    ) -> List[Tensor]:
        num_pairs = pair_vecs.shape[0]
        if num_pairs == 0:
            return []

        hoi_marker = " *"
        inter_marker = " @"
        ans_logits_dict = {}

        text_model = getattr(self.qwen_model, "model", None)
        if not isinstance(text_model, nn.Module):
            text_model = self.qwen_model
        emb_layer = text_model.get_input_embeddings()

        img_pad_id = self.qwen_processor.tokenizer("<|image_pad|>", add_special_tokens=False)["input_ids"][0]
        inter_ids = self.qwen_processor.tokenizer(inter_marker, add_special_tokens=False)["input_ids"]
        hoi_ids = self.qwen_processor.tokenizer(hoi_marker, add_special_tokens=False)["input_ids"]

        inter_hidden_all = self.inter_token_proj(pair_vecs)
        x_hidden = self.learnable_x_token
        eval_pair_chunk_size = max(1, int(getattr(self.args, 'eval_pair_chunk_size', 4) or 4))

        with torch.set_grad_enabled(self.training):
            unique_b_indices = []
            for b in img_embeds_idx:
                if b not in unique_b_indices:
                    unique_b_indices.append(b)

            for b_idx in unique_b_indices:
                local_p_indices_all = [i for i, x in enumerate(img_embeds_idx) if x == b_idx]

                if self.training:
                    pair_chunks = [local_p_indices_all]
                else:
                    pair_chunks = [
                        local_p_indices_all[i:i + eval_pair_chunk_size]
                        for i in range(0, len(local_p_indices_all), eval_pair_chunk_size)
                    ]

                for local_p_indices in pair_chunks:
                    if self.training:
                        self._run_chunk_without_prefix_cache(
                            text_model=text_model,
                            emb_layer=emb_layer,
                            local_p_indices=local_p_indices,
                            prompts_list=prompts_list,
                            img_embeds_list=img_embeds_list,
                            b_idx=b_idx,
                            img_pad_id=img_pad_id,
                            inter_ids=inter_ids,
                            hoi_ids=hoi_ids,
                            hoi_marker=hoi_marker,
                            inter_hidden_all=inter_hidden_all,
                            x_hidden=x_hidden,
                            ans_logits_dict=ans_logits_dict,
                            device=device,
                        )
                    else:
                        if bool(getattr(self.args, 'eval_shared_prefix_cache', False)):
                            self._maybe_run_eval_chunk_with_prefix_cache(
                                text_model=text_model,
                                emb_layer=emb_layer,
                                local_p_indices=local_p_indices,
                                prompts_list=prompts_list,
                                img_embeds_list=img_embeds_list,
                                b_idx=b_idx,
                                img_pad_id=img_pad_id,
                                inter_ids=inter_ids,
                                hoi_ids=hoi_ids,
                                hoi_marker=hoi_marker,
                                inter_marker=inter_marker,
                                inter_hidden_all=inter_hidden_all,
                                x_hidden=x_hidden,
                                ans_logits_dict=ans_logits_dict,
                                device=device,
                            )
                        else:
                            self._run_chunk_without_prefix_cache(
                                text_model=text_model,
                                emb_layer=emb_layer,
                                local_p_indices=local_p_indices,
                                prompts_list=prompts_list,
                                img_embeds_list=img_embeds_list,
                                b_idx=b_idx,
                                img_pad_id=img_pad_id,
                                inter_ids=inter_ids,
                                hoi_ids=hoi_ids,
                                hoi_marker=hoi_marker,
                                inter_hidden_all=inter_hidden_all,
                                x_hidden=x_hidden,
                                ans_logits_dict=ans_logits_dict,
                                device=device,
                            )

        return [ans_logits_dict[i] for i in range(num_pairs)]


    def _zero_loss_with_grad_fallback(self, device: torch.device) -> Tensor:
        loss = None
        for param in self.parameters():
            if not param.requires_grad:
                continue
            term = param.sum() * 0.0
            loss = term if loss is None else (loss + term)
        if loss is None:
            loss = torch.zeros((), device=device, dtype=torch.float32)
        return loss

    def compute_interactiveness_loss(
        self,
        logits: Tensor,
        Y_interactiveness: Tensor,
        pair_mask: Tensor,
    ) -> Tensor:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)  
        if Y_interactiveness.dim() == 1:
            Y_interactiveness = Y_interactiveness.unsqueeze(0)  

        valid_mask = ~pair_mask  
        
        logits_valid = logits[valid_mask]
        Y_valid = Y_interactiveness[valid_mask]

        if len(logits_valid) == 0:
            return self._zero_loss_with_grad_fallback(logits.device)

        n_p = len(torch.nonzero(Y_valid))
        
        if dist.is_initialized():
            world_size = dist.get_world_size()
            n_p = torch.as_tensor([n_p], dtype=torch.float32, device=logits.device)
            dist.barrier()
            dist.all_reduce(n_p)
            n_p = (n_p / world_size).item()

        n_p = max(n_p, 1.0)

        loss = binary_focal_loss_with_logits(
            logits_valid, 
            Y_valid.float(), 
            reduction='sum',
            alpha=self.args.alpha if self.args is not None else 0.5,
            gamma=self.args.gamma if self.args is not None else 2.0,
        )

        return loss / n_p

    def compute_matching_loss(
        self,
        Sv_logits: Tensor,
        Y_v: Tensor,
        pair_mask: Tensor,
        text_mask: Tensor,
    ) -> Tensor:
        if Sv_logits.dim() == 2:
            Sv_logits = Sv_logits.unsqueeze(0)  
        if Y_v.dim() == 2:
            Y_v = Y_v.unsqueeze(0)  

        valid_mask = (~pair_mask).unsqueeze(-1) & (~text_mask).unsqueeze(1)  
        
        logits_valid = Sv_logits[valid_mask]
        Y_valid = Y_v[valid_mask]

        if len(logits_valid) == 0:
            return self._zero_loss_with_grad_fallback(Sv_logits.device)

        valid_pair_count = (~pair_mask).sum().float()

        if dist.is_initialized():
            world_size = dist.get_world_size()
            valid_pair_count = valid_pair_count.to(device=Sv_logits.device)
            dist.barrier()
            dist.all_reduce(valid_pair_count)
            valid_pair_count = (valid_pair_count / world_size).item()

        valid_pair_count = max(valid_pair_count, 1.0)

        loss = binary_focal_loss_with_logits(
            logits_valid, 
            Y_valid.float(), 
            reduction='sum',
            alpha=self.args.alpha if self.args is not None else 0.5,
            gamma=self.args.gamma if self.args is not None else 2.0,
        )  

        # Stage-2 GT-pair training should normalize by the number of valid
        # pairs in the batch, not by the number of positive verb labels.
        return loss / valid_pair_count

    @staticmethod
    def _ensure_score_batch(scores, batch_size: int, max_pairs: int, device: torch.device) -> Tensor:
        if isinstance(scores, torch.Tensor):
            if scores.dim() == 3 and scores.shape[-1] == 1:
                scores = scores.squeeze(-1)
            if scores.dim() == 1:
                scores = scores.unsqueeze(0)
            return scores.to(device=device, dtype=torch.float32)

        if not isinstance(scores, (list, tuple)):
            raise TypeError(f"Unsupported score container type: {type(scores)!r}")

        padded = torch.zeros((batch_size, max_pairs), device=device, dtype=torch.float32)
        for b_idx, score in enumerate(scores):
            score = score.to(device=device, dtype=torch.float32).view(-1)
            padded[b_idx, : score.shape[0]] = score
        return padded

    def _normalize_candidate_prompts(self, candidate_prompts, batch_size: int):
        if candidate_prompts is None:
            return [self.default_candidate_prompts for _ in range(batch_size)]

        if isinstance(candidate_prompts, (list, tuple)) and len(candidate_prompts) > 0:
            if isinstance(candidate_prompts[0], str):
                return [list(candidate_prompts) for _ in range(batch_size)]
            # list[list[str]]: image-level prompts
            if isinstance(candidate_prompts[0], (list, tuple)) and (
                len(candidate_prompts[0]) == 0 or isinstance(candidate_prompts[0][0], str)
            ):
                return candidate_prompts
            # list[list[list[str]]]: pair-level prompts
            if isinstance(candidate_prompts[0], (list, tuple)) and (
                len(candidate_prompts[0]) == 0 or isinstance(candidate_prompts[0][0], (list, tuple))
            ):
                return candidate_prompts
            return candidate_prompts

        raise TypeError("candidate_prompts must be None, a list[str], or a list[list[str]].")

    def forward(
        self,
        images: Union[Tensor, List[Tensor]],
        boxes_h,
        boxes_o,
        score_h,
        score_o,
        candidate_prompts=None,
        inference: Optional[bool] = None,
        image_sizes: Optional[Tensor] = None,
    ):
        """Forward pass for ZeroShotHOIDetector."""
        if isinstance(images, torch.Tensor):
            if images.dim() != 4:
                raise ValueError(f"images must have shape [B, 3, H, W], got {tuple(images.shape)}")
            device = images.device
            batch_size = images.shape[0]
        elif isinstance(images, dict):
            device = images['pixel_values'].device
            batch_size = images['image_grid_thw'].shape[0]
        else:
            if len(images) == 0:
                raise ValueError("images list is empty")
            device = images[0].device
            batch_size = len(images)
        if inference is None:
            inference = not self.training

        if isinstance(images, dict):
            f_img, f_img_sizes, img_embeds_list = self._encode_image_feature_map_fast(images, device)
        else:
            f_img, f_img_sizes, img_embeds_list = self._encode_image_feature_map(images, device)

        if image_sizes is not None:
            image_sizes = image_sizes.to(device=device, dtype=torch.float32)

        sap_outputs = self.spatial_aware_pooling(
            f_img,
            boxes_h,
            boxes_o,
            image_sizes=image_sizes,
            feature_sizes=f_img_sizes,
        )
        if isinstance(sap_outputs, (tuple, list)) and len(sap_outputs) == 4:
            pair_feat, interactiveness, inter_logits, pair_mask = sap_outputs
        elif isinstance(sap_outputs, (tuple, list)) and len(sap_outputs) == 3:
            pair_feat, interactiveness, pair_mask = sap_outputs
            inter_logits = self._to_float_logits(interactiveness)
        else:
            raise RuntimeError("SpatialAwarePooling returned unexpected outputs.")

        max_pairs = pair_mask.shape[1]
        score_h = self._ensure_score_batch(score_h, batch_size, max_pairs, device)  
        score_o = self._ensure_score_batch(score_o, batch_size, max_pairs, device)  
        score_h = score_h.masked_fill(pair_mask, 0.0)   
        score_o = score_o.masked_fill(pair_mask, 0.0)   

        is_stage1_mode = bool(getattr(self.args, 'training_stage', 1) == 1)
        if is_stage1_mode:
            dummy_text_feat = pair_feat.new_zeros((batch_size, 0, self.embed_dim))
            dummy_text_mask = torch.ones((batch_size, 0), dtype=torch.bool, device=device)
            dummy_sv = pair_feat.new_zeros((batch_size, max_pairs, 1))
            final_score = (
                interactiveness.unsqueeze(-1)
                * score_h.unsqueeze(-1)
                * score_o.unsqueeze(-1)
            )
            final_score = final_score.masked_fill(pair_mask.unsqueeze(-1), 0.0)

            return dict(
                pair_feat=pair_feat,
                text_feat=dummy_text_feat,
                Sv=dummy_sv,
                Sv_logits=dummy_sv,                  
                S_interactiveness=interactiveness,
                S_inter_logits=inter_logits,         
                S_h=score_h,
                S_o=score_o,
                final_score=dummy_sv if not inference else final_score,
                pair_mask=pair_mask,
                text_mask=dummy_text_mask,
            )

        prompt_batch = self._normalize_candidate_prompts(candidate_prompts, batch_size)
        is_pair_level_prompt = (
            isinstance(prompt_batch, (list, tuple))
            and len(prompt_batch) > 0
            and isinstance(prompt_batch[0], (list, tuple))
            and (len(prompt_batch[0]) == 0 or isinstance(prompt_batch[0][0], (list, tuple)))
        )

        num_classes = int(getattr(self.args, "num_classes", 117))
        max_pairs = pair_mask.shape[1]
        Sv_logits = pair_feat.new_full((batch_size, max_pairs, num_classes), -10000.0)

        global_pair_vecs = []
        global_prompts_list = []
        global_img_embeds_idx = []
        global_b_idx = []
        global_p_idx = []
        global_kept_verb_ids = []

        for b_idx in range(batch_size):
            n_valid = int((~pair_mask[b_idx]).sum().item())
            entries = prompt_batch[b_idx] if is_pair_level_prompt else None

            global_prompts: Optional[List[str]] = None
            global_verb_ids: Optional[List[int]] = None
            if not is_pair_level_prompt:
                global_prompts = [str(x) for x in prompt_batch[b_idx]]
                global_verb_ids = list(range(len(global_prompts)))

            for p_idx in range(n_valid):
                if is_pair_level_prompt:
                    entry = entries[p_idx]
                    if (
                        isinstance(entry, (list, tuple))
                        and len(entry) == 2
                        and isinstance(entry[0], (list, tuple))
                        and isinstance(entry[1], (list, tuple))
                    ):
                        verb_ids = [int(v) for v in entry[0]]
                        prompts = [str(t) for t in entry[1]]
                    else:
                        prompts = [str(x) for x in entry]
                        verb_ids = list(range(len(prompts)))
                else:
                    prompts = global_prompts
                    verb_ids = global_verb_ids

                if len(prompts) == 0 or len(verb_ids) == 0:
                    continue
                if len(prompts) != len(verb_ids):
                    raise ValueError(f"mismatch at image {b_idx}, pair {p_idx}")
                
                verb_ids_t = torch.as_tensor(verb_ids, device=device, dtype=torch.long)
                valid_idx = (verb_ids_t >= 0) & (verb_ids_t < num_classes)
                
                if valid_idx.any():
                    valid_pos = torch.nonzero(valid_idx, as_tuple=False).squeeze(-1)
                    kept_verb_ids = verb_ids_t[valid_pos].tolist()
                    kept_prompts = [prompts[int(i)] for i in valid_pos.tolist()]
                    
                    if len(kept_prompts) > 0:
                        global_pair_vecs.append(pair_feat[b_idx, p_idx])
                        global_prompts_list.append(kept_prompts)
                        global_img_embeds_idx.append(b_idx)  
                        global_b_idx.append(b_idx)           
                        global_p_idx.append(p_idx)           
                        global_kept_verb_ids.append(kept_verb_ids)

        if len(global_pair_vecs) > 0:
            batch_pair_vecs_tensor = torch.stack(global_pair_vecs, dim=0)
            
            cand_logits_list = self._one_pass_deterministic_match_batch_dynamic_global(
                pair_vecs=batch_pair_vecs_tensor,
                prompts_list=global_prompts_list,
                img_embeds_list=img_embeds_list,
                img_embeds_idx=global_img_embeds_idx,
                device=device,
            )
            
            for i in range(len(global_pair_vecs)):
                b = global_b_idx[i]
                p = global_p_idx[i]
                cand_logits = cand_logits_list[i]
                
                if cand_logits.numel() == 0:
                    continue
                    
                kept_verb_ids_t = torch.as_tensor(global_kept_verb_ids[i], device=device, dtype=torch.long)
                m = min(cand_logits.shape[0], kept_verb_ids_t.shape[0])
                if m > 0:
                    Sv_logits[b, p, kept_verb_ids_t[:m]] = cand_logits[:m].to(dtype=Sv_logits.dtype)

        Sv = torch.sigmoid(Sv_logits)
        Sv = Sv.masked_fill(pair_mask.unsqueeze(-1), 0.0)

        text_mask = torch.zeros((batch_size, num_classes), dtype=torch.bool, device=device)
        text_feat = pair_feat.new_zeros((batch_size, 0, self.embed_dim))

        final_score = (
            Sv
            * interactiveness.unsqueeze(-1)  
            * score_h.unsqueeze(-1)          
            * score_o.unsqueeze(-1)          
        )  
        final_score = final_score.masked_fill(pair_mask.unsqueeze(-1), 0.0)

        return dict(
            pair_feat=pair_feat,             
            text_feat=text_feat,             
            Sv=Sv,                           
            Sv_logits=Sv_logits,               
            S_interactiveness=interactiveness,  
            S_inter_logits=inter_logits,       
            S_h=score_h,                     
            S_o=score_o,                     
            final_score=final_score if inference else Sv,  
            pair_mask=pair_mask,             
            text_mask=text_mask,             
        )


class QwenHOIDetector(nn.Module):
    """Wrapper that gives ZeroShotHOIDetector the same forward(images, targets)
    interface as LAIN, so it can be dropped into CustomisedDLE / engine.py
    without any changes to the training engine.
    """

    def __init__(
        self,
        args,
        detector: nn.Module,          
        postprocessor: nn.Module,
        zero_shot_detector: ZeroShotHOIDetector,
        human_idx: int,
        num_classes: int,
        alpha: float = 0.5,
        gamma: float = 2.0,
        box_score_thresh: float = 0.2,
        fg_iou_thresh: float = 0.5,
        min_instances: int = 3,
        max_instances: int = 15,
        object_class_to_target_class: List[list] = None,
        object_n_verb_to_interaction: List[list] = None,
    ) -> None:
        super().__init__()
        self.detector = detector
        self.postprocessor = postprocessor
        self.zero_shot_detector = zero_shot_detector

        self.human_idx = human_idx
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.box_score_thresh = box_score_thresh
        self.fg_iou_thresh = fg_iou_thresh
        self.min_instances = min_instances
        self.max_instances = max_instances
        self.object_class_to_target_class = object_class_to_target_class
        self.object_n_verb_to_interaction = np.asarray(
            object_n_verb_to_interaction, dtype=float
        ) if object_n_verb_to_interaction is not None else None

        self.args = args
        self.dataset = args.dataset
        self.reserve_indices = reserve_indices

        if args.num_classes == 117:
            self._candidate_prompts = list(hico_verbs_sentence)
        elif args.num_classes == 24:
            self._candidate_prompts = list(vcoco_verbs_sentence)
        else:
            self._candidate_prompts = list(hico_verbs_sentence)

        self._hico_obj_name_by_id = {
            int(idx): str(text)
            for idx, text in getattr(hico_text_label, "hico_obj_text_label", [])
        }
        self._pair_candidate_cache = self._precompute_pair_candidate_cache()


    def _now_sync(self, device: torch.device) -> float:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _should_profile_single_eval_image(self) -> bool:
        return bool(
            not self.training
            and getattr(self.args, 'profile_eval_single_image', False)
            and getattr(self.args, 'local_rank', 0) == 0
            and not getattr(self, '_profile_eval_single_image_done', False)
        )

    def _maybe_print_single_eval_profile(self, stats: Dict[str, Any]) -> None:
        if not self._should_profile_single_eval_image():
            return
        self._profile_eval_single_image_done = True
        ordered = [
            ('detr_backbone_s', stats.get('detr_backbone_s', 0.0)),
            ('proposal_build_s', stats.get('proposal_build_s', 0.0)),
            ('candidate_build_s', stats.get('candidate_build_s', 0.0)),
            ('zero_shot_forward_s', stats.get('zero_shot_forward_s', 0.0)),
            ('postprocess_s', stats.get('postprocess_s', 0.0)),
            ('total_s', stats.get('total_s', 0.0)),
        ]
        extras = [
            f"pairs={stats.get('pairs', 0)}",
            f"humans={stats.get('humans', 0)}",
            f"objects={stats.get('objects', 0)}",
            f"human_human_pairs={stats.get('human_human_pairs', 0)}",
            f"avg_candidates_per_pair={stats.get('avg_candidates_per_pair', 0.0):.2f}",
            f"max_candidates_per_pair={stats.get('max_candidates_per_pair', 0)}",
        ]
        summary = ', '.join([f"{k}={v:.3f}" for k, v in ordered] + extras)
        print(f"[PROFILE EVAL SINGLE] {summary}", flush=True)

    def recover_boxes(self, boxes, size):
        boxes = box_ops.box_cxcywh_to_xyxy(boxes)
        h, w = size
        scale_fct = torch.stack([w, h, w, h])
        boxes = boxes * scale_fct
        return boxes

    def prepare_region_proposals(self, results):
        region_props = []
        for res in results:
            sc, lb, bx, feat = res.values()

            keep = batched_nms(bx, sc, lb, 0.5)
            sc = sc[keep].view(-1)
            lb = lb[keep].view(-1)
            bx = bx[keep].view(-1, 4)
            feat = feat[keep].view(-1, 256)

            keep = torch.nonzero(sc >= self.box_score_thresh).squeeze(1)

            is_human = lb == self.human_idx
            hum = torch.nonzero(is_human).squeeze(1)
            obj = torch.nonzero(is_human == 0).squeeze(1)
            n_human = is_human[keep].sum()
            n_object = len(keep) - n_human

            if n_human < self.min_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.min_instances]
                keep_h = hum[keep_h]
            elif n_human > self.max_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.max_instances]
                keep_h = hum[keep_h]
            else:
                keep_h = torch.nonzero(is_human[keep]).squeeze(1)
                keep_h = keep[keep_h]

            if n_object < self.min_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.min_instances]
                keep_o = obj[keep_o]
            elif n_object > self.max_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.max_instances]
                keep_o = obj[keep_o]
            else:
                keep_o = torch.nonzero(is_human[keep] == 0).squeeze(1)
                keep_o = keep[keep_o]

            keep = torch.cat([keep_h, keep_o])

            region_props.append(dict(
                boxes=bx[keep],
                scores=sc[keep],
                labels=lb[keep],
                feat=feat[keep],
            ))

        return region_props

    def _build_pair_boxes(self, region_props, device):
        boxes_h_list, boxes_o_list = [], []
        score_h_list, score_o_list = [], []
        prior_list = []
        obj_cls_list = []
        x_keep_list, y_keep_list = [], []

        for props in region_props:
            boxes  = props['boxes']
            scores = props['scores']
            labels = props['labels']

            is_human = labels == self.human_idx
            n_h = is_human.sum().item()
            n   = len(boxes)

            if n_h == 0 or n <= 1:
                empty4 = boxes.new_zeros((0, 4))
                empty1 = scores.new_zeros((0,))
                emptyl = labels.new_zeros((0,))
                emptyi = torch.zeros(0, dtype=torch.long, device=device)
                boxes_h_list.append(empty4);  boxes_o_list.append(empty4)
                score_h_list.append(empty1);  score_o_list.append(empty1)
                prior_list.append(torch.zeros(2, 0, self.num_classes, device=device))
                obj_cls_list.append(emptyl)
                x_keep_list.append(emptyi);   y_keep_list.append(emptyi)
                continue

            if not torch.all(labels[:n_h] == self.human_idx):
                h_idx = torch.nonzero(is_human).squeeze(1)
                o_idx = torch.nonzero(~is_human).squeeze(1)
                perm  = torch.cat([h_idx, o_idx])
                boxes  = boxes[perm]
                scores = scores[perm]
                labels = labels[perm]

            x, y = torch.meshgrid(
                torch.arange(n, device=device),
                torch.arange(n, device=device),
                indexing='ij',
            )
            x_keep, y_keep = torch.nonzero(
                torch.logical_and(x != y, x < n_h)
            ).unbind(1)  

            boxes_h_list.append(boxes[x_keep])    
            boxes_o_list.append(boxes[y_keep])    
            score_h_list.append(scores[x_keep])   
            score_o_list.append(scores[y_keep])   
            prior_list.append(self.compute_prior_scores(x_keep, y_keep, scores, labels))
            obj_cls_list.append(labels[y_keep])   
            x_keep_list.append(x_keep)
            y_keep_list.append(y_keep)

        return (boxes_h_list, boxes_o_list,
                score_h_list, score_o_list,
                prior_list,
                obj_cls_list, x_keep_list, y_keep_list)

    def _build_gt_pair_boxes(self, targets, device):
        boxes_h_list, boxes_o_list = [], []
        score_h_list, score_o_list = [], []
        prior_list = []
        obj_cls_list = []
        x_keep_list, y_keep_list = [], []

        # Preserve all GT relations by default. Optional sampling is only for
        # targeted debug/memory experiments so stage-2 training does not silently
        # discard supervision from crowded images.
        max_batch_pairs = int(getattr(self.args, 'stage2_max_gt_pairs_per_batch', 0) or 0)
        
        n_pairs_list = []
        for tgt in targets:
            if tgt is None or 'boxes_h' not in tgt or tgt['boxes_h'].numel() == 0:
                n_pairs_list.append(0)
            else:
                n_pairs_list.append(tgt['boxes_h'].shape[0])
                
        total_pairs = sum(n_pairs_list)
        keep_counts = [0] * len(n_pairs_list)

        if self.training and max_batch_pairs > 0 and total_pairs > max_batch_pairs:
            for i, n in enumerate(n_pairs_list):
                if n > 0:
                    keep_counts[i] = 1
            
            remaining_quota = max_batch_pairs - sum(keep_counts)
            if remaining_quota > 0:
                pool = []
                for i, n in enumerate(n_pairs_list):
                    pool.extend([i] * (n - keep_counts[i]))
                
                pool_tensor = torch.tensor(pool, dtype=torch.long, device=device)
                perm = torch.randperm(len(pool_tensor), device=device)[:remaining_quota]
                sampled_indices = pool_tensor[perm]
                for idx in sampled_indices:
                    keep_counts[idx.item()] += 1
        else:
            keep_counts = n_pairs_list

        for b_idx, tgt in enumerate(targets):
            k = keep_counts[b_idx]
            n = n_pairs_list[b_idx]

            if k == 0:
                empty4 = torch.zeros((0, 4), dtype=torch.float32, device=device)
                empty1 = torch.zeros((0,), dtype=torch.float32, device=device)
                emptyl = torch.zeros((0,), dtype=torch.long, device=device)
                emptyi = torch.zeros((0,), dtype=torch.long, device=device)
                boxes_h_list.append(empty4); boxes_o_list.append(empty4)
                score_h_list.append(empty1); score_o_list.append(empty1)
                
                # 0个匹配时，也生成标准 shape 的 0 张量
                prior_list.append(torch.zeros((2, 0, self.num_classes), dtype=torch.float32, device=device))
                obj_cls_list.append(emptyl); x_keep_list.append(emptyi); y_keep_list.append(emptyi)
                continue

            gt_bx_h = self.recover_boxes(tgt['boxes_h'], tgt['size']).to(device=device, dtype=torch.float32)
            gt_bx_o = self.recover_boxes(tgt['boxes_o'], tgt['size']).to(device=device, dtype=torch.float32)

            if 'object' in tgt and tgt['object'].numel() == n:
                obj_cls = tgt['object'].to(device=device, dtype=torch.long)
            else:
                obj_cls = torch.zeros((n,), dtype=torch.long, device=device)

            if k < n:
                perm = torch.randperm(n, device=device)[:k]
                gt_bx_h = gt_bx_h[perm]
                gt_bx_o = gt_bx_o[perm]
                obj_cls = obj_cls[perm]
                idx = perm
            else:
                idx = torch.arange(n, dtype=torch.long, device=device)

            ones = torch.ones((k,), dtype=torch.float32, device=device)

            boxes_h_list.append(gt_bx_h)
            boxes_o_list.append(gt_bx_o)
            score_h_list.append(ones)
            score_o_list.append(ones)
            
            # =========================================================
            # 🚀 核心修复：使用真实的类别字典来生成 prior！
            # 彻底屏蔽 "人骑苹果" 这种不合法的垃圾组合，解决评测越界崩溃
            # =========================================================
            valid_prior = self.compute_prior_scores(
                torch.arange(k, device=device), 
                torch.arange(k, device=device), 
                ones, 
                obj_cls
            )
            prior_list.append(valid_prior)
            # =========================================================

            obj_cls_list.append(obj_cls)
            x_keep_list.append(idx)
            y_keep_list.append(idx)

        return (
            boxes_h_list, boxes_o_list,
            score_h_list, score_o_list,
            prior_list,
            obj_cls_list, x_keep_list, y_keep_list,
        )
    def associate_with_ground_truth(self, boxes_h, boxes_o, targets):
        n = boxes_h.shape[0]
        labels = torch.zeros(n, self.num_classes, device=boxes_h.device)

        gt_bx_h = self.recover_boxes(targets['boxes_h'], targets['size'])
        gt_bx_o = self.recover_boxes(targets['boxes_o'], targets['size'])

        x, y = torch.nonzero(torch.min(
            box_iou(boxes_h, gt_bx_h),
            box_iou(boxes_o, gt_bx_o)
        ) >= self.fg_iou_thresh).unbind(1)

        if self.num_classes in (117, 24, 407):
            labels[x, targets['labels'][y]] = 1
        else:
            labels[x, targets['hoi'][y]] = 1
        return labels

    def compute_prior_scores(self, x, y, scores, object_class):
        prior_h = torch.zeros(len(x), self.num_classes, device=scores.device)
        prior_o = torch.zeros_like(prior_h)

        p = 1.0 if self.training else self.args.hyper_lambda
        s_h = scores[x].pow(p)
        s_o = scores[y].pow(p)

        target_cls_idx = [self.object_class_to_target_class[obj.item()]
                          for obj in object_class[y]]
        pair_idx = [i for i, tar in enumerate(target_cls_idx) for _ in tar]
        flat_target_idx = [t for tar in target_cls_idx for t in tar]

        prior_h[pair_idx, flat_target_idx] = s_h[pair_idx]
        prior_o[pair_idx, flat_target_idx] = s_o[pair_idx]

        return torch.stack([prior_h, prior_o])

    def set_training_stage(self, stage: int):
        self.zero_shot_detector.set_training_stage(stage)

    def _object_phrase_from_id(self, obj_id: int) -> str:
        raw = self._hico_obj_name_by_id.get(int(obj_id), "a photo of an object")
        prefix = "a photo of "
        text = raw.strip().lower()
        if text.startswith(prefix):
            return text[len(prefix):]
        return text

    @staticmethod
    def _specialize_prompt_with_object(prompt_template: str, obj_phrase: str) -> str:
        text = str(prompt_template)
        text = text.replace("the object", obj_phrase)
        text = text.replace("an object", obj_phrase)
        text = text.replace("a object", obj_phrase)
        text = text.strip()

        prefix = "a photo of a person is "
        if text.startswith(prefix):
            text = text[len(prefix):]
        return text

    def _build_pair_candidate_for_obj(self, obj_id: int) -> Tuple[List[int], List[str]]:
        if self.object_class_to_target_class is None:
            verb_ids = list(range(min(self.num_classes, len(self._candidate_prompts))))
            return verb_ids, [str(self._candidate_prompts[v]) for v in verb_ids]

        if obj_id < 0 or obj_id >= len(self.object_class_to_target_class):
            verb_ids = list(range(min(self.num_classes, len(self._candidate_prompts))))
        else:
            cand = self.object_class_to_target_class[obj_id]
            verb_ids = [int(v) for v in cand]

        max_prompt_len = len(self._candidate_prompts)
        verb_ids = [v for v in verb_ids if 0 <= v < self.num_classes and 0 <= v < max_prompt_len]
        if len(verb_ids) == 0:
            verb_ids = list(range(min(self.num_classes, max_prompt_len)))

        obj_phrase = self._object_phrase_from_id(obj_id)
        prompts = [
            self._specialize_prompt_with_object(self._candidate_prompts[v], obj_phrase)
            for v in verb_ids
        ]
        return verb_ids, prompts

    def _precompute_pair_candidate_cache(self) -> Dict[int, Tuple[List[int], List[str]]]:
        cache: Dict[int, Tuple[List[int], List[str]]] = {}
        if len(self._hico_obj_name_by_id) > 0:
            obj_ids = sorted(self._hico_obj_name_by_id.keys())
        elif self.object_class_to_target_class is not None:
            obj_ids = list(range(len(self.object_class_to_target_class)))
        else:
            obj_ids = []

        for obj_id in obj_ids:
            cache[int(obj_id)] = self._build_pair_candidate_for_obj(int(obj_id))
        return cache

    def _build_pair_level_candidates(self, obj_cls_list: List[Tensor]):
        if self.object_class_to_target_class is None and len(self._pair_candidate_cache) == 0:
            return None

        pair_candidates: List[List[Tuple[List[int], List[str]]]] = []

        for obj_cls in obj_cls_list:
            entries: List[Tuple[List[int], List[str]]] = []
            obj_cls_cpu = obj_cls.detach().to(dtype=torch.long, device='cpu')

            for obj_id_t in obj_cls_cpu:
                obj_id = int(obj_id_t.item())
                cand = self._pair_candidate_cache.get(obj_id)
                if cand is None:
                    cand = self._build_pair_candidate_for_obj(obj_id)
                    self._pair_candidate_cache[obj_id] = cand

                verb_ids, prompts = cand
                verb_ids = list(verb_ids)
                prompts = list(prompts)
                entries.append((verb_ids, prompts))

            pair_candidates.append(entries)

        return pair_candidates

    def _augment_stage2_pair_candidates(
        self,
        pair_candidates: Optional[List[List[Tuple[List[int], List[str]]]]],
        y_verb_list: Optional[List[Tensor]],
    ):
        if pair_candidates is None:
            return pair_candidates
        if not bool(self.training and getattr(self.args, 'training_stage', 1) == 2):
            return pair_candidates

        do_shuffle = bool(getattr(self.args, 'stage2_shuffle_candidates', False))
        dropout_prob = float(getattr(self.args, 'stage2_candidate_dropout_prob', 0.0) or 0.0)
        min_keep = int(getattr(self.args, 'stage2_candidate_dropout_min_keep', 1) or 1)
        min_keep = max(min_keep, 1)

        if not do_shuffle and dropout_prob <= 0.0:
            return pair_candidates

        augmented: List[List[Tuple[List[int], List[str]]]] = []

        for b_idx, entries in enumerate(pair_candidates):
            y_verb = None if y_verb_list is None or b_idx >= len(y_verb_list) else y_verb_list[b_idx]
            new_entries: List[Tuple[List[int], List[str]]] = []

            for p_idx, entry in enumerate(entries):
                verb_ids, prompts = entry
                verb_ids = list(verb_ids)
                prompts = list(prompts)
                if len(verb_ids) != len(prompts):
                    raise ValueError(f"candidate mismatch at image {b_idx}, pair {p_idx}")
                if len(verb_ids) == 0:
                    new_entries.append((verb_ids, prompts))
                    continue

                indices = list(range(len(verb_ids)))
                if do_shuffle and len(indices) > 1:
                    random.shuffle(indices)

                positive_verbs = set()
                if y_verb is not None and p_idx < y_verb.shape[0]:
                    positive_verbs = {
                        int(v.item())
                        for v in torch.nonzero(y_verb[p_idx] > 0, as_tuple=False).squeeze(-1)
                    }

                if dropout_prob > 0.0 and len(indices) > min_keep:
                    kept_indices = [
                        idx for idx in indices
                        if (verb_ids[idx] in positive_verbs) or (random.random() > dropout_prob)
                    ]
                    if len(kept_indices) < min_keep:
                        for idx in indices:
                            if idx not in kept_indices:
                                kept_indices.append(idx)
                            if len(kept_indices) >= min_keep:
                                break
                    indices = kept_indices[:max(min_keep, len(positive_verbs), len(kept_indices))]

                if len(indices) == 0:
                    indices = list(range(min(len(verb_ids), min_keep)))

                new_entries.append((
                    [verb_ids[idx] for idx in indices],
                    [prompts[idx] for idx in indices],
                ))

            augmented.append(new_entries)

        return augmented

    def forward(
        self,
        images: List[Tensor],
        targets: Optional[List[dict]] = None,
    ) -> List[dict]:
        profile_single = bool(
            not self.training
            and getattr(self.args, 'profile_eval_single_image', False)
            and getattr(self.args, 'local_rank', 0) == 0
            and not getattr(self, '_profile_eval_single_image_done', False)
        )

        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")

        if isinstance(images, (list, tuple)) and len(images) == 2:
            images_orig = [im.float() for im in images[0]]
            images_vis = images[1]
        else:
            images_orig = [im.float() for im in images]
            images_vis = images_orig

        device = images_orig[0].device
        image_sizes = torch.as_tensor([im.size()[-2:] for im in images_orig], device=device)
        batch_size = len(images_orig)

        timings: Dict[str, Any] = {}
        total_start = self._now_sync(device) if profile_single else None

        use_gt_pairs = bool(
            self.training
            and getattr(self.args, 'training_stage', 1) == 2
            and getattr(self.args, 'stage2_use_gt_pairs', False)
        )
        is_oracle_eval = bool(not self.training and getattr(self.args, 'oracle_eval', False))

        if not self.training and self.detector is None and not is_oracle_eval:
            raise RuntimeError(
                "Evaluation requires a detector. Pass --pretrained for DETR weights or enable oracle_eval explicitly."
            )

        if use_gt_pairs:
            region_props = None
            (boxes_h_list, boxes_o_list, score_h_list, score_o_list, prior_list,
             obj_cls_list, x_keep_list, y_keep_list) = self._build_gt_pair_boxes(targets, device)

        elif is_oracle_eval:
            if targets is None:
                raise ValueError("Oracle evaluation requires targets (GT boxes)!")
            region_props = None
            (boxes_h_list, boxes_o_list, score_h_list, score_o_list, prior_list,
             obj_cls_list, x_keep_list, y_keep_list) = self._build_gt_pair_boxes(targets, device)

        else:
            detr_start = self._now_sync(device) if profile_single else None
            with torch.no_grad():
                if isinstance(images_orig, (list, torch.Tensor)):
                    images_nested = nested_tensor_from_tensor_list(images_orig)
                features, pos = self.detector.backbone(images_nested)
                src, mask = features[-1].decompose()
                hs, _ = self.detector.transformer(
                    self.detector.input_proj(src), mask, self.detector.query_embed.weight, pos[-1]
                )
                outputs_class = self.detector.class_embed(hs)
                outputs_coord = self.detector.bbox_embed(hs).sigmoid()
                if self.dataset == 'vcoco' and outputs_class.shape[-1] == 92:
                    outputs_class = outputs_class[:, :, :, self.reserve_indices]

                results = {
                    'pred_logits': outputs_class[-1],
                    'pred_boxes': outputs_coord[-1],
                    'feats': hs[-1],
                }
                results = self.postprocessor(results, image_sizes)
            if profile_single:
                timings['detr_backbone_s'] = self._now_sync(device) - detr_start

            proposal_start = self._now_sync(device) if profile_single else None
            region_props = self.prepare_region_proposals(results)
            (boxes_h_list, boxes_o_list, score_h_list, score_o_list, prior_list,
             obj_cls_list, x_keep_list, y_keep_list) = self._build_pair_boxes(region_props, device)
            if profile_single:
                timings['proposal_build_s'] = self._now_sync(device) - proposal_start
                if len(region_props) > 0:
                    labels0 = region_props[0]['labels']
                    n_h = int((labels0 == self.human_idx).sum().item())
                    n_total = int(labels0.shape[0])
                    timings['humans'] = n_h
                    timings['objects'] = max(0, n_total - n_h)
                    x0 = x_keep_list[0]
                    y0 = y_keep_list[0]
                    timings['pairs'] = int(x0.shape[0])
                    timings['human_human_pairs'] = int((y0 < n_h).sum().item())

        is_stage1 = bool(self.training and getattr(self.args, 'training_stage', 1) == 1)
        precomputed_y_verb_list = None
        if self.training and not is_stage1:
            precomputed_y_verb_list = []
            for bh, bo, tgt in zip(boxes_h_list, boxes_o_list, targets):
                if tgt is None or bh.shape[0] == 0:
                    precomputed_y_verb_list.append(
                        bh.new_zeros((bh.shape[0], self.num_classes))
                    )
                else:
                    precomputed_y_verb_list.append(self.associate_with_ground_truth(bh, bo, tgt))

        candidate_start = self._now_sync(device) if profile_single else None
        pair_level_candidates_before_aug = None if is_stage1 else self._build_pair_level_candidates(obj_cls_list)
        pair_level_candidates = self._augment_stage2_pair_candidates(
            pair_level_candidates_before_aug,
            precomputed_y_verb_list,
        )
        if profile_single:
            timings['candidate_build_s'] = self._now_sync(device) - candidate_start
            if pair_level_candidates is not None and len(pair_level_candidates) > 0:
                counts = [len(entry[0]) for entry in pair_level_candidates[0]]
                timings['avg_candidates_per_pair'] = float(sum(counts) / len(counts)) if counts else 0.0
                timings['max_candidates_per_pair'] = int(max(counts)) if counts else 0

        if (
            self.training
            and not is_stage1
            and int(getattr(self.args, 'debug_max_iters', 0) or 0) > 0
            and getattr(self.args, 'local_rank', 0) == 0
            and not getattr(self, '_debug_stage2_path_printed', False)
        ):
            raw_counts = [len(entry[0]) for image_entries in (pair_level_candidates_before_aug or []) for entry in image_entries]
            aug_counts = [len(entry[0]) for image_entries in (pair_level_candidates or []) for entry in image_entries]
            pair_counts = [int(bh.shape[0]) for bh in boxes_h_list]
            print(
                "[DEBUG STAGE2] "
                f"use_gt_pairs={use_gt_pairs}, "
                f"oracle_eval={is_oracle_eval}, "
                f"pairs_per_image={pair_counts}, "
                f"candidate_count_before={raw_counts[:8]}, "
                f"candidate_count_after={aug_counts[:8]}",
                flush=True,
            )
            self._debug_stage2_path_printed = True

        zero_shot_start = self._now_sync(device) if profile_single else None
        outputs = self.zero_shot_detector(
            images=images_vis,
            boxes_h=boxes_h_list,
            boxes_o=boxes_o_list,
            score_h=score_h_list,
            score_o=score_o_list,
            candidate_prompts=pair_level_candidates if pair_level_candidates is not None else self._candidate_prompts,
            inference=not self.training,
            image_sizes=image_sizes,
        )
        if profile_single:
            timings['zero_shot_forward_s'] = self._now_sync(device) - zero_shot_start

        if not self.training:
            postprocess_start = self._now_sync(device) if profile_single else None
            if getattr(self.args, 'training_stage', 1) == 1:
                pair_scores = outputs['S_interactiveness']
                detections = []
                for b_idx in range(batch_size):
                    bh_boxes = boxes_h_list[b_idx]
                    bo_boxes = boxes_o_list[b_idx]
                    n_pairs = bh_boxes.shape[0]
                    if n_pairs == 0:
                        continue
                    scores_flat = pair_scores[b_idx, :n_pairs]
                    all_boxes = torch.cat([bh_boxes, bo_boxes], dim=0)
                    pair_ids = torch.arange(n_pairs, device=device, dtype=torch.long)
                    detections.append(dict(
                        boxes=all_boxes,
                        pairing=torch.stack([pair_ids, pair_ids + n_pairs]),
                        scores=scores_flat,
                        labels=torch.zeros((n_pairs,), device=device, dtype=torch.long),
                        objects=obj_cls_list[b_idx],
                        size=image_sizes[b_idx],
                    ))
                if profile_single:
                    timings['postprocess_s'] = self._now_sync(device) - postprocess_start
                    timings['total_s'] = self._now_sync(device) - total_start
                    self._maybe_print_single_eval_profile(timings)
                return detections

            final_score = outputs['final_score']
            if all(bh.shape[0] == 0 for bh in boxes_h_list):
                return None

            detections = []
            for b_idx in range(batch_size):
                bh_boxes = boxes_h_list[b_idx]
                bo_boxes = boxes_o_list[b_idx]
                obj_cls = obj_cls_list[b_idx]
                n_pairs = bh_boxes.shape[0]
                if n_pairs == 0:
                    continue

                scores_bm = final_score[b_idx, :n_pairs]
                prior = prior_list[b_idx].prod(0)
                x, y = torch.nonzero(prior).unbind(1)
                if self.num_classes in (117, 24):
                    scores_flat = scores_bm[x, y]
                    labels_flat = y.long()
                else:
                    scores_flat = scores_bm[x, y]
                    labels_flat = y

                if region_props is not None:
                    all_boxes = region_props[b_idx]['boxes']
                    h_idx_global = x_keep_list[b_idx][x]
                    o_idx_global = y_keep_list[b_idx][x]
                else:
                    all_boxes = torch.cat([bh_boxes, bo_boxes], dim=0)
                    h_idx_global = x
                    o_idx_global = x + n_pairs

                detections.append(dict(
                    boxes=all_boxes,
                    pairing=torch.stack([h_idx_global, o_idx_global]),
                    scores=scores_flat,
                    labels=labels_flat,
                    objects=obj_cls[x],
                    size=image_sizes[b_idx],
                ))
            if profile_single:
                timings['postprocess_s'] = self._now_sync(device) - postprocess_start
                timings['total_s'] = self._now_sync(device) - total_start
                self._maybe_print_single_eval_profile(timings)
            return detections

        pair_mask = outputs['pair_mask']
        max_pairs = pair_mask.shape[1]

        Y_inter_list = []
        Y_verb_list  = [] if not is_stage1 else None

        for b_idx, (bh, bo, tgt) in enumerate(zip(boxes_h_list, boxes_o_list, targets)):
            if tgt is None or bh.shape[0] == 0:
                Y_inter_list.append(bh.new_zeros((max_pairs,)))
                if not is_stage1:
                    Y_verb_list.append(bh.new_zeros((max_pairs, self.num_classes)))
                continue

            if precomputed_y_verb_list is not None:
                y_v = precomputed_y_verb_list[b_idx]
            else:
                y_v = self.associate_with_ground_truth(bh, bo, tgt)
            y_i = (y_v.sum(dim=-1) > 0).float()

            n_pairs = y_i.shape[0]
            pad_i = outputs['pair_feat'].new_zeros((max_pairs,))
            pad_v = outputs['pair_feat'].new_zeros((max_pairs, self.num_classes))
            if n_pairs > 0:
                pad_i[:n_pairs] = y_i
                if not is_stage1: pad_v[:n_pairs] = y_v
            Y_inter_list.append(pad_i)
            if not is_stage1: Y_verb_list.append(pad_v)

        Y_inter = torch.stack(Y_inter_list, dim=0)
        loss_inter = self.zero_shot_detector.compute_interactiveness_loss(
            outputs['S_inter_logits'], Y_inter, pair_mask
        )

        if is_stage1:
            loss_dict = dict(interaction_loss=self.args.interactiveness_loss_weight * loss_inter)
            if getattr(self.args, "local_rank", 0) == 0: wandb.log({k: v.item() for k, v in loss_dict.items()})
            return loss_dict

        # Stage 2 Loss
        Y_verb = torch.stack(Y_verb_list, dim=0) 
        text_mask = outputs['text_mask']  
        loss_match = self.zero_shot_detector.compute_matching_loss(
            outputs['Sv_logits'], Y_verb, pair_mask, text_mask,
        )

        interaction_loss = (
            self.args.interactiveness_loss_weight * loss_inter
            + self.args.matching_loss_weight * loss_match
        )
        
        loss_dict = dict(interaction_loss=interaction_loss)
        if getattr(self.args, "local_rank", 0) == 0: 
            wandb.log({k: (v.item() if isinstance(v, torch.Tensor) else v) for k, v in loss_dict.items()})

        return loss_dict


def build_qwen_detector(args, class_corr, object_n_verb_to_interaction):
    """Build QwenHOIDetector (frozen DETR-R50 + SAP + Qwen2.5-VL LoRA)."""
    is_eval = getattr(args, 'eval', False)
    use_gt_pairs = bool(getattr(args, 'training_stage', 1) == 2 and getattr(args, 'stage2_use_gt_pairs', False))

    if use_gt_pairs and not is_eval:
        if dist.get_rank() == 0:
            print("[INFO] Stage-2 training with GT pairs enabled. Bypassing DETR loading to save VRAM.")
        detr = None
    else:
        num_classes = 80
        if args.dataset == 'vcoco' and hasattr(args, 'pretrained') and 'e632da11' in args.pretrained:
            num_classes = 91

        backbone = build_backbone(args)
        transformer = build_transformer(args)

        detr = DETR(
            backbone, transformer, num_classes=num_classes,
            num_queries=args.num_queries, aux_loss=args.aux_loss,
        )

        if os.path.exists(args.pretrained):
            if dist.get_rank() == 0:
                print(f"[DETR] Loading weights from {args.pretrained}")
            if 'e632da11' in args.pretrained:
                detr.load_state_dict(torch.load(args.pretrained, map_location='cpu')['model'])
            else:
                detr.load_state_dict(torch.load(args.pretrained, map_location='cpu')['model_state_dict'])

        for p in detr.parameters():
            p.requires_grad = False

    postprocessor = PostProcess()

    def _to_hoi_phrase(prompt_text: str) -> str:
        text = prompt_text.strip().lower()
        prefix = "a photo of a person "
        if text.startswith(prefix):
            text = text[len(prefix):]
        if text.startswith("and "):
            text = f"no interaction with {text[4:]}"
        return f"{text}<|hoi|>"

    def _load_hico_hoi_prompts() -> List[str]:
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "hicodet", "prompts.json")
        prompt_path = os.path.abspath(prompt_path)

        raw_prompts: List[str]
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                raw_prompts = json.load(f)
        else:
            raw_prompts = list(hico_text_label.hico_text_label.values())

        seen = set()
        normalized = []
        for p in raw_prompts:
            phrase = _to_hoi_phrase(str(p))
            if phrase not in seen:
                seen.add(phrase)
                normalized.append(phrase)
        return normalized

    if args.num_classes == 600:
        candidate_prompts = _load_hico_hoi_prompts()
    elif args.num_classes == 117:
        candidate_prompts = list(hico_verbs_sentence)
    elif args.num_classes == 24:
        candidate_prompts = list(vcoco_verbs_sentence)
    else:
        candidate_prompts = list(hico_verbs_sentence)

    zero_shot_detector = ZeroShotHOIDetector(
        args=args,
        in_channels=args.sap_in_channels,
        embed_dim=args.sap_embed_dim,
        num_heads=args.sap_num_heads,
        roi_output_size=args.sap_roi_output_size,
        spatial_scale=args.sap_spatial_scale,
        default_candidate_prompts=candidate_prompts,
        qwen_model_name=args.qwen_model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cache_dir=args.qwen_cache_dir,
    )

    detector = QwenHOIDetector(
        args=args,
        detector=detr,
        postprocessor=postprocessor,
        zero_shot_detector=zero_shot_detector,
        human_idx=args.human_idx,
        num_classes=args.num_classes,
        alpha=args.alpha,
        gamma=args.gamma,
        box_score_thresh=args.box_score_thresh,
        fg_iou_thresh=args.fg_iou_thresh,
        min_instances=args.min_instances,
        max_instances=args.max_instances,
        object_class_to_target_class=class_corr,
        object_n_verb_to_interaction=object_n_verb_to_interaction,
    )

    return detector