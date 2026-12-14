#!/bin/bash
# Benchmark the plain-OPSD Qwen3-0.6B run trained in RSI (student prompt without the \boxed{} instruction,
# prompt-matched to the hient50/loent50 runs). The run may still be training: each checkpoint is evaluated
# once it has been fully saved (latest_checkpointed_iteration.txt >= step).
# Usage: bash eval/eval_opsd_rsi_0.6b.sh <GPU> <GPU_MEM> <step> [<step> ...]
#   e.g. bash eval/eval_opsd_rsi_0.6b.sh 0 0.2 100 300 500 700
set -e
cd "$(dirname "$0")/.."

GPU="$1"; GPU_MEM="$2"; shift 2
STEPS=("$@")

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
VERL_DIR="/data/home/cuong/RSI/third_party/verl"
RSI_ABS="$(pwd)"
RUN_DIR="$RSI_ABS/outputs/math12k/Qwen3-0.6B/opsd/20261211.163842"
DATA_NAMES="${DATA_NAMES:-math,aime,amc}"
OUTPUT_DIR="$RSI_ABS/outputs/eval/opsd_rsi_0.6b"

wait_for_ckpt() {
    local step="$1"
    until [ -f "$RUN_DIR/latest_checkpointed_iteration.txt" ] && \
          [ "$(cat "$RUN_DIR/latest_checkpointed_iteration.txt")" -ge "$step" ] && \
          [ -d "$RUN_DIR/global_step_${step}/actor" ]; do
        sleep 120
    done
}

convert() {
    local actor_dir="$1"
    local hf_dir="$actor_dir/huggingface"
    if ls "$hf_dir"/*.safetensors 2>/dev/null | grep -q .; then
        echo "[skip convert] $hf_dir"
        return
    fi
    echo "[convert] $actor_dir"
    (cd "$VERL_DIR" && "$VERL_PYTHON" -m verl.model_merger merge \
        --backend fsdp --local_dir "$actor_dir" --target_dir "$hf_dir")
    echo "[done convert] $hf_dir"
}

for step in "${STEPS[@]}"; do
    wait_for_ckpt "$step"
    actor_dir="$RUN_DIR/global_step_${step}/actor"
    convert "$actor_dir"
    echo "[eval] step=$step gpu=$GPU"
    bash eval/eval.sh "$actor_dir/huggingface" "$DATA_NAMES" "$GPU" "bf16" "$OUTPUT_DIR" "$GPU_MEM" "8"
    echo "[done eval] step=$step gpu=$GPU"
done

echo "GPU $GPU finished steps: ${STEPS[*]}. Results in $OUTPUT_DIR"
