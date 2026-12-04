#!/bin/bash
# Evaluate the OPSD global_step_748 checkpoint and its interpolations/extrapolations with Qwen/Qwen3-0.6B.
# Steps:
#   1. Convert the FSDP actor checkpoint to HF format (CPU, verl venv).
#   2. Interpolate (alphas 0.2, 0.4, 0.6, 0.8) and extrapolate (alphas > 1) on the base↔ckpt line (CPU, llama311).
#   3. Queue: checkpoint (1.0) first, then interpolated (0.2→0.8), then extrapolated (>1), each on 1 free GPU.
# Free GPU = memory used < FREE_MEM_THRESH MiB (default 20000); lockfiles prevent double-assignment.
# Usage: bash eval/eval_opsd_748.sh [DATA_NAMES] [FREE_MEM_THRESH]
set -e
cd "$(dirname "$0")/.."

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
EVAL_PYTHON="/home/cuong/miniconda3/envs/llama311/bin/python"
VERL_DIR="/data/home/cuong/RLCSD/third_party/verl"
FSDP_DIR="/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742/global_step_748/actor"
HF_DIR="$FSDP_DIR/huggingface"
LMC_DIR="$FSDP_DIR/huggingface_lmc"
BASE_MODEL="Qwen/Qwen3-0.6B"
INTERP_ALPHAS="0.2,0.4,0.6,0.8"
EXTRAP_ALPHAS="1.1,1.2,1.3,1.4,1.5,1.7,2.0"
DATA_NAMES=${1:-"math,aime,amc,minerva,gpqa"}
FREE_MEM_THRESH=${2:-20000}   # MiB; GPU is free when memory.used < this
LOG_DIR="outputs/eval/logs"
mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------------------
# Step 1: Convert FSDP checkpoint to HF format
# ---------------------------------------------------------------------------
if ls "$HF_DIR"/*.safetensors 2>/dev/null | grep -q .; then
    echo "[step 1] HF weights already in $HF_DIR — skipping conversion."
else
    echo "[step 1] Converting FSDP checkpoint to HF format..."
    (cd "$VERL_DIR" && "$VERL_PYTHON" -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "$FSDP_DIR" \
        --target_dir "$HF_DIR")
    echo "[step 1] Done: $HF_DIR"
fi

# ---------------------------------------------------------------------------
# Step 2: Interpolate (0.2, 0.4) and extrapolate (>1) along the base↔ckpt line
# ---------------------------------------------------------------------------
run_missing_alphas() {
    local alphas_csv="$1"
    local missing=""
    IFS=',' read -ra alphas_arr <<< "$alphas_csv"
    for a in "${alphas_arr[@]}"; do
        [ -f "$LMC_DIR/alpha-${a}/model.safetensors" ] || missing="${missing:+$missing,}$a"
    done
    if [ -z "$missing" ]; then
        echo "[step 2] All alphas ($alphas_csv) already in $LMC_DIR — skipping."
        return
    fi
    echo "[step 2] Running alphas: $missing ..."
    "$EVAL_PYTHON" lmc/interpolate.py \
        --start_model "$BASE_MODEL" \
        --end_model "$HF_DIR" \
        --output_dir "$LMC_DIR" \
        --alphas="$missing"
}

# Copy pre-existing extrapolated models from huggingface_extrap into LMC_DIR
OLD_EXTRAP="$FSDP_DIR/huggingface_extrap"
if [ -d "$OLD_EXTRAP" ] && [ ! -d "$LMC_DIR" ]; then
    echo "[step 2] Moving $OLD_EXTRAP → $LMC_DIR ..."
    mv "$OLD_EXTRAP" "$LMC_DIR"
fi

run_missing_alphas "$INTERP_ALPHAS"
run_missing_alphas "$EXTRAP_ALPHAS"
echo "[step 2] Done: $LMC_DIR"

# ---------------------------------------------------------------------------
# Step 3: Queue evaluations — 1 GPU per model, start when a GPU is free
# ---------------------------------------------------------------------------
BUSY_DIR=$(mktemp -d)
trap 'rm -rf "$BUSY_DIR"' EXIT

wait_for_free_gpu() {
    while true; do
        while IFS=',' read -r idx used; do
            idx="${idx// /}"
            used="${used// /}"   # nounits → pure integer
            if [ ! -f "$BUSY_DIR/gpu_$idx" ] && [ "$used" -lt "$FREE_MEM_THRESH" ]; then
                echo "$idx"
                return
            fi
        done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
        sleep 15
    done
}

# Order: checkpoint (alpha=1) → interpolated (0.2, 0.4, 0.6, 0.8) → extrapolated (>1)
MODELS=("$HF_DIR")
for a in 0.2 0.4 0.6 0.8; do
    [ -d "$LMC_DIR/alpha-$a" ] && MODELS+=("$LMC_DIR/alpha-$a")
done
while IFS= read -r d; do
    base="$(basename "$d")"
    [[ "$base" == "alpha-0.2" || "$base" == "alpha-0.4" || "$base" == "alpha-0.6" || "$base" == "alpha-0.8" ]] && continue
    MODELS+=("$d")
done < <(ls -d "$LMC_DIR"/alpha-* 2>/dev/null | sort -V)

echo "=========================================="
echo "[step 3] Evaluating ${#MODELS[@]} models on $DATA_NAMES (free GPU thresh: ${FREE_MEM_THRESH} MiB)"
echo "=========================================="

for MODEL in "${MODELS[@]}"; do
    gpu=$(wait_for_free_gpu)
    touch "$BUSY_DIR/gpu_$gpu"
    label="opsd_748_$(basename "$(dirname "$MODEL")").$(basename "$MODEL")"
    LOG="$LOG_DIR/${label}.log"
    echo "[GPU $gpu] Starting: $MODEL  →  $LOG"
    (
        bash eval/eval.sh "$MODEL" "$DATA_NAMES" "$gpu" "bf16" > "$LOG" 2>&1 \
            && echo "[GPU $gpu] DONE: $MODEL" \
            || echo "[GPU $gpu] FAILED: $MODEL (see $LOG)"
        rm -f "$BUSY_DIR/gpu_$gpu"
    ) &
done
wait

echo "=========================================="
echo "ALL DONE"
echo "=========================================="
