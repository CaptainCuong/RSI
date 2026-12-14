#!/bin/bash
# Benchmark all hient50 reverse-KL OPSD Qwen3-0.6B checkpoints on GPU 2.
# Converts FSDP -> HF first (skips if already done), then evals.
set -e
cd "$(dirname "$0")/.."

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
VERL_DIR="/data/home/cuong/RSI/third_party/verl"
RSI_ABS="$(cd "$(dirname "$0")/.." && pwd)"
RUN_DIR="$RSI_ABS/outputs/math12k/Qwen3-0.6B/opsd_hient50_rkl/20261213.231317"
DATA_NAMES="${DATA_NAMES:-math,aime,amc}"
GPU="${GPU:-2}"
OUTPUT_DIR="$RSI_ABS/outputs/eval/opsd_hient50_rkl_0.6b"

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

eval_ckpt() {
    local hf_dir="$1"
    local step="$2"
    echo "[eval] step=$step  $hf_dir"
    bash eval/eval.sh "$hf_dir" "$DATA_NAMES" "$GPU" "bf16" "$OUTPUT_DIR" "${GPU_MEM:-0.95}" "8"
    echo "[done eval] step=$step"
}

for step in ${STEPS:-100 200 300 400 500 600 700 748}; do
    actor_dir="$RUN_DIR/global_step_${step}/actor"
    hf_dir="$actor_dir/huggingface"
    convert "$actor_dir"
    eval_ckpt "$hf_dir" "$step"
done

echo "All checkpoints benchmarked. Results in $OUTPUT_DIR"
