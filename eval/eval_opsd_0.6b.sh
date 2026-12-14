#!/bin/bash
# Benchmark all OPSD (plain) Qwen3-0.6B checkpoints on GPU 2.
# Checkpoints are already converted to HF format.
set -e
cd "$(dirname "$0")/.."

RSI_ABS="$(cd "$(dirname "$0")/.." && pwd)"
RUN_DIR="$RSI_ABS/outputs/math12k/Qwen3-0.6B/opsd"
DATA_NAMES="math,aime,amc"
GPU="3"
OUTPUT_DIR="$RSI_ABS/outputs/eval/opsd_0.6b"

for step in 100 200 300 400 500 600 700 748; do
    hf_dir="$RUN_DIR/global_step_${step}/actor/huggingface"
    echo "[eval] step=$step  $hf_dir"
    bash eval/eval.sh "$hf_dir" "$DATA_NAMES" "$GPU" "bf16" "$OUTPUT_DIR" "0.75" "8"
    echo "[done] step=$step"
done

echo "All done. Results in $OUTPUT_DIR"
