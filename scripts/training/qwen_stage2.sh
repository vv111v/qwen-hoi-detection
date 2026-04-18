#!/bin/bash
# Stage 2: Freeze SAP and fine-tune the Qwen2.5-VL LoRA adapters.
#
# Usage:
#   bash scripts/training/qwen_stage2.sh
#
# Update STAGE1_CKPT to the stage-1 checkpoint you want to continue from.

set -e

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
GPU_NUM=${GPU_NUM:-8}
CUDA_IDS=${CUDA_IDS:-0,1,2,3,4,5,6,7}
USE_QLORA=${USE_QLORA:-0}
WANDB__SERVICE_WAIT=300

# ── Paths ──────────────────────────────────────────────────────────────────
DETR_CKPT="checkpoints/pretrained_detr/detr-r50-hicodet.pth"
STAGE1_CKPT=${STAGE1_CKPT:-checkpoints/qwen_stage1/ckpt_11760_40.pt}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/qwen_stage2}

QWEN_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_CACHE="/root/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65535
export HF_HUB_OFFLINE=1

EXTRA_QWEN_ARGS=()
if [ "$USE_QLORA" = "1" ]; then
    EXTRA_QWEN_ARGS+=(--use_qlora --bnb_4bit_quant_type nf4 --bnb_4bit_compute_dtype bf16 --bnb_4bit_use_double_quant)
else
    EXTRA_QWEN_ARGS+=(--use_gradient_checkpointing)
fi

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
    --resume            $STAGE1_CKPT \
    --output-dir        $OUTPUT_DIR \
    \
    --dataset           hicodet \
    --data-root         ./hicodet \
    --num_classes       117 \
    --partitions        train2015 test2015 \
    \
    --training_stage    2 \
    --stage2_use_gt_pairs \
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
    "${EXTRA_QWEN_ARGS[@]}" \
    --epochs            16 \
    --batch-size        8 \
    --num-workers       16 \
    --lr-vit            5e-5 \
    --lr-drop           10 \
    --weight-decay      1e-4 \
    --clip-max-norm     0.1 \
    \
    --interactiveness_loss_weight 0.0 \
    --matching_loss_weight        1.0 \
    \
    --box-score-thresh  0.2 \
    --fg-iou-thresh     0.5 \
    --min-instances     3 \
    --max-instances     15 \
    --skip_eval_during_train \
    \
    --amp \
    --amp_dtype         bf16 \
    --print-interval    100 \
    --seed              66
