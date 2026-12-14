#!/bin/bash
# Convert intermediate FSDP checkpoints to HuggingFace format for entropy analysis.
# Skips steps that already have safetensors weights.
set -e
cd "$(dirname "$0")/.."

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
VERL_DIR="/data/home/cuong/RLCSD/third_party/verl"

convert() {
    local actor_dir="$1"
    local hf_dir="$actor_dir/huggingface"
    if ls "$hf_dir"/*.safetensors 2>/dev/null | grep -q .; then
        echo "[skip] $hf_dir (already converted)"
        return
    fi
    echo "[convert] $hf_dir"
    (cd "$VERL_DIR" && "$VERL_PYTHON" -m verl.model_merger merge \
        --backend fsdp --local_dir "$actor_dir" --target_dir "$hf_dir")
    echo "[done] $hf_dir"
}

# 8B — steps 100–600 (700 already done)
BASE8=/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038
for step in 100 200 300 400 500 600; do
    convert "$BASE8/global_step_${step}/actor"
done

# 4B — steps 100–700 (748 already done)
BASE4=/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718
for step in 100 200 300 400 500 600 700; do
    convert "$BASE4/global_step_${step}/actor"
done

# 0.6B — steps 100–700 (748 already done)
BASE06=/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742
for step in 100 200 300 400 500 600 700; do
    convert "$BASE06/global_step_${step}/actor"
done

echo "All conversions done."
