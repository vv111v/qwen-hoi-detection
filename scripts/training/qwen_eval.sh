#!/bin/bash
# Evaluation: run DETR-R50 + SAP + Qwen2.5-VL-3B on HICO-DET test2015.
# Loads a checkpoint whose architecture must match the supervised train scripts.
# Hardware default: 8 × RTX 3090.
#
# Usage:
#   bash scripts/training/qwen_eval.sh
#
# Optional env vars:
#   EVAL_CKPT=checkpoints/qwen_stage2/ckpt_last.pth
#   GPU_NUM=8
#   CUDA_IDS=0,1,2,3,4,5,6,7

set -e

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
GPU_NUM=${GPU_NUM:-8}
CUDA_IDS=${CUDA_IDS:-0,1,2,3,4,5,6,7}
WANDB__SERVICE_WAIT=300

# ── Paths ──────────────────────────────────────────────────────────────────
DETR_CKPT="checkpoints/pretrained_detr/detr-r50-hicodet.pth"
EVAL_CKPT=${EVAL_CKPT:-checkpoints/qwen_stage2/ckpt_last.pth}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/qwen_eval}

QWEN_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_CACHE="/root/.cache/huggingface"

export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Run ────────────────────────────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=${CUDA_IDS} \
torchrun \
    --rdzv_id $id \
    --rdzv_backend=c10d \
    --nproc_per_node=$GPU_NUM \
    --rdzv_endpoint=127.0.0.1:$port \
    main_qwen.py \
    \
    --pretrained        $DETR_CKPT \
    --resume            $EVAL_CKPT \
    --output-dir        $OUTPUT_DIR \
    \
    --dataset           hicodet \
    --data-root         ./hicodet \
    --num_classes       117 \
    --partitions        train2015 test2015 \
    \
    --eval \
    --training_stage    2 \
    --qwen_model_name   $QWEN_MODEL \
    --qwen_cache_dir    $QWEN_CACHE \
    --qwen_dynamic_image \
    --lora_r            8 \
    --lora_alpha        16 \
    --lora_dropout      0.05 \
    \
    --sap_in_channels   2048 \
    --sap_embed_dim     1280 \
    --sap_num_heads     8 \
    --sap_roi_output_size 7 \
    --sap_spatial_scale 0.03125 \
    \
    --batch-size        1 \
    --num-workers       4 \
    \
    --box-score-thresh  0.2 \
    --fg-iou-thresh     0.5 \
    --min-instances     3 \
    --max-instances     15 \
    \
    --amp \
    --amp_dtype         bf16 \
    --print-interval    50 \
    --seed              66
