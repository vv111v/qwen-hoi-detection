#!/bin/bash
# Stage 1 binary evaluation (interactiveness only).
# Usage:
#   bash scripts/eval/qwen_stage1_binary_eval.sh
# Optional env vars:
#   CKPT=checkpoints/qwen_stage1/ckpt_last.pth
#   GPU_NUM=1
#   HF_CACHE=/root/.cache/huggingface
#   STAGE1_BINARY_THRESH=0.15

set -e

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
#checkpoints/qwen_stage1/ckpt_04410_15.pt
GPU_NUM=${GPU_NUM:-1}
CKPT=${CKPT:-checkpoints/qwen_stage1/ckpt_04410_15.pt}
HF_CACHE=${HF_CACHE:-/root/.cache/huggingface}
STAGE1_BINARY_THRESH=${STAGE1_BINARY_THRESH:-0.15}

DETR_CKPT="checkpoints/pretrained_detr/detr-r50-hicodet.pth"
QWEN_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"

export WANDB_MODE=offline
export HF_HUB_OFFLINE=1

if [ ! -f "$CKPT" ]; then
  echo "[ERROR] Checkpoint not found: $CKPT"
  exit 1
fi

torchrun \
  --rdzv_id $id \
  --rdzv_backend=c10d \
  --nproc_per_node=$GPU_NUM \
  --rdzv_endpoint=127.0.0.1:$port \
  main_qwen.py \
  \
  --eval \
  --training_stage 1 \
  --resume "$CKPT" \
  --pretrained "$DETR_CKPT" \
  \
  --dataset hicodet \
  --data-root ./hicodet \
  --num_classes 117 \
  --partitions train2015 test2015 \
  \
  --qwen_model_name "$QWEN_MODEL" \
  --qwen_cache_dir "$HF_CACHE" \
  --qwen_dynamic_image \
  \
  --sap_in_channels 2048 \
  --sap_embed_dim 1280 \
  --sap_num_heads 8 \
  --sap_roi_output_size 7 \
  --sap_spatial_scale 0.03125 \
  \
  --stage1_binary_thresh "$STAGE1_BINARY_THRESH" \
  --stage1_eval_max_batches 80 \
  \
  --box-score-thresh 0.2 \
  --fg-iou-thresh 0.5 \
  --min-instances 3 \
  --max-instances 15 \
  \
  --batch-size 16 \
  --num-workers 4 \
  --amp \
  --amp_dtype bf16 \
  --seed 66
