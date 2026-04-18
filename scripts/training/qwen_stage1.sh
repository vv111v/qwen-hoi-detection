#!/bin/bash
# Stage 1: Train SpatialAwarePooling only (Qwen fully frozen).
# DETR-R50 + SAP on the full HICO-DET training split.
#
# Usage:
#   bash scripts/training/qwen_stage1.sh
#
# Resume stage 2 from one of the checkpoints written into $OUTPUT_DIR.

set -e

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
GPU_NUM=${GPU_NUM:-8}
CUDA_IDS=${CUDA_IDS:-0,1,2,3,4,5,6,7}
WANDB__SERVICE_WAIT=300

# ── Paths ──────────────────────────────────────────────────────────────────
DETR_CKPT="checkpoints/pretrained_detr/detr-r50-hicodet.pth"
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/qwen_stage1}

QWEN_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_CACHE="/root/.cache/huggingface"
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1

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
    --output-dir        $OUTPUT_DIR \
    \
    --dataset           hicodet \
    --data-root         ./hicodet \
    --num_classes       117 \
    --partitions        train2015 test2015 \
    \
    --training_stage    1 \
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
    --epochs            40 \
    --batch-size        16 \
    --num-workers       4 \
    --lr-vit            1e-4 \
    --lr-head           3e-4 \
    --lr-drop           7 \
    --weight-decay      1e-4 \
    --clip-max-norm     0.1 \
    \
    --interactiveness_loss_weight 1.0 \
    --matching_loss_weight        0.0 \
    --stage1_binary_thresh        0.15 \
    --stage1_eval_interval        1 \
    --stage1_eval_max_batches     80 \
    \
    --box-score-thresh  0.2 \
    --fg-iou-thresh     0.5 \
    --min-instances     3 \
    --max-instances     15 \
    --alpha             0.80 \
    --gamma             2.0 \
    \
    --amp \
    --amp_dtype         bf16 \
    --print-interval    100 \
    --seed              66
