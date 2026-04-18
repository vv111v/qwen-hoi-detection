#!/bin/bash
# Sweep stage1 binary-eval threshold values and summarize metrics.
# Usage:
#   bash scripts/eval/qwen_stage1_binary_eval_sweep.sh
# Optional env vars:
#   THRESH_LIST="0.15 0.1 0.08 0.2"
#   CKPT=checkpoints/qwen_stage1/ckpt_04410_15.pt
#   GPU_NUM=1

set -e

THRESH_LIST=${THRESH_LIST:-"0.15 0.1 0.08 0.2"}
mkdir -p logs

for t in $THRESH_LIST; do
  log_file="logs/stage1_binary_eval_t${t}.log"
  echo "===== Stage1 binary eval: thresh=${t} ====="
  STAGE1_BINARY_THRESH="$t" bash scripts/eval/qwen_stage1_binary_eval.sh 2>&1 | tee "$log_file"
  summary_line=$(grep -E "Stage1 Binary Eval -" "$log_file" | tail -n 1 || true)
  if [ -n "$summary_line" ]; then
    echo "[thresh=${t}] $summary_line"
  else
    echo "[thresh=${t}] no summary line found"
  fi
  echo
 done

echo "===== Sweep finished ====="
echo "Logs written under logs/stage1_binary_eval_t*.log"
