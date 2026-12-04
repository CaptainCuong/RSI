#!/bin/bash
# Evaluate Qwen3-4B OPSD (global_step_748) on GPU 0.
# Steps:
#   1. Convert FSDP actor checkpoint to HF format (uses verl venv).
#   2. Run eval on GPU 0 in bf16.
set -e
cd "$(dirname "$0")/.."

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
VERL_DIR="/data/home/cuong/RLCSD/third_party/verl"
FSDP_DIR="/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718/global_step_748/actor"
HF_DIR="$FSDP_DIR/huggingface"
DATA_NAMES=${1:-"math,aime,amc,minerva,gpqa"}
GPU=${2:-"0"}

# Step 1: FSDP → HF
if ls "$HF_DIR"/*.safetensors 2>/dev/null | grep -q .; then
    echo "[step 1] HF weights already exist — skipping conversion."
else
    echo "[step 1] Converting FSDP checkpoint to HF..."
    (cd "$VERL_DIR" && "$VERL_PYTHON" -m verl.model_merger merge \
        --backend fsdp --local_dir "$FSDP_DIR" --target_dir "$HF_DIR")
    echo "[step 1] Done."
fi

# Step 2: Evaluate
echo "[step 2] Evaluating $HF_DIR on GPU $GPU..."
bash eval/eval.sh "$HF_DIR" "$DATA_NAMES" "$GPU" "bf16"
