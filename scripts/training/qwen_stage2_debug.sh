#!/bin/bash
# Quick debug runner for Stage 2.
# Uses a tiny subset plus an iteration cap so we can inspect loss/data flow fast.

set -e

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000

GPU_NUM=${GPU_NUM:-1}
CUDA_IDS=${CUDA_IDS:-0}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-128}
TEST_SAMPLES=${TEST_SAMPLES:-16}
MAX_ITERS=${MAX_ITERS:-160}
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
LR=${LR:-1e-4}
PRINT_INTERVAL=${PRINT_INTERVAL:-10}
USE_GT_PAIRS=${USE_GT_PAIRS:-1}
USE_QLORA=${USE_QLORA:-0}
CANDIDATE_DROPOUT=${CANDIDATE_DROPOUT:-0.3}
CANDIDATE_MIN_KEEP=${CANDIDATE_MIN_KEEP:-4}

DETR_CKPT=${DETR_CKPT:-checkpoints/pretrained_detr/detr-r50-hicodet.pth}
STAGE1_CKPT=${STAGE1_CKPT:-checkpoints/qwen_stage1/ckpt_11760_40.pt}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/qwen_stage2_debug}
QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
QWEN_CACHE=${QWEN_CACHE:-/root/.cache/huggingface}

export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXTRA_STAGE2_ARGS=()
if [ "$USE_GT_PAIRS" = "1" ]; then
  EXTRA_STAGE2_ARGS+=(--stage2_use_gt_pairs)
fi
if [ "${CANDIDATE_DROPOUT}" != "0" ]; then
  EXTRA_STAGE2_ARGS+=(--stage2_shuffle_candidates --stage2_candidate_dropout_prob "$CANDIDATE_DROPOUT" --stage2_candidate_dropout_min_keep "$CANDIDATE_MIN_KEEP")
fi

EXTRA_QWEN_ARGS=()
if [ "$USE_QLORA" = "1" ]; then
  EXTRA_QWEN_ARGS+=(--use_qlora --bnb_4bit_quant_type nf4 --bnb_4bit_compute_dtype bf16 --bnb_4bit_use_double_quant)
else
  EXTRA_QWEN_ARGS+=(--use_gradient_checkpointing)
fi

CUDA_VISIBLE_DEVICES=${CUDA_IDS} \
torchrun \
  --rdzv_id $id \
  --rdzv_backend=c10d \
  --nproc_per_node=$GPU_NUM \
  --rdzv_endpoint=127.0.0.1:$port \
  main_qwen.py \
    --pretrained $DETR_CKPT \
    --resume $STAGE1_CKPT \
    --output-dir $OUTPUT_DIR \
    --dataset hicodet \
    --data-root ./hicodet \
    --num_classes 117 \
    --partitions train2015 test2015 \
    --training_stage 2 \
    "${EXTRA_STAGE2_ARGS[@]}" \
    --qwen_model_name $QWEN_MODEL \
    --qwen_cache_dir $QWEN_CACHE \
    --qwen_dynamic_image \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --sap_in_channels 2048 \
    --sap_embed_dim 1280 \
    --sap_num_heads 8 \
    --sap_roi_output_size 7 \
    --sap_spatial_scale 0.03125 \
    "${EXTRA_QWEN_ARGS[@]}" \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --num-workers $NUM_WORKERS \
    --lr-vit $LR \
    --lr-drop 9999 \
    --weight-decay 1e-4 \
    --clip-max-norm 0.1 \
    --interactiveness_loss_weight 0.0 \
    --matching_loss_weight 1.0 \
    --box-score-thresh 0.2 \
    --fg-iou-thresh 0.5 \
    --min-instances 3 \
    --max-instances 15 \
    --debug_train_samples $TRAIN_SAMPLES \
    --debug_test_samples $TEST_SAMPLES \
    --debug_max_iters $MAX_ITERS \
    --debug_skip_eval \
    --amp \
    --amp_dtype bf16 \
    --print-interval $PRINT_INTERVAL \
    --seed 66
