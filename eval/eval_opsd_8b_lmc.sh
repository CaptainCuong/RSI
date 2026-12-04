#!/bin/bash
# Convert 8B OPSD step-700 FSDP checkpoint to HF, interpolate/extrapolate with
# Qwen/Qwen3-8B, then evaluate each alpha sequentially on a single GPU.
set -e
cd "$(dirname "$0")/.."

VERL_PYTHON="/data/home/cuong/RLCSD/.venv/bin/python"
VERL_DIR="/data/home/cuong/RLCSD/third_party/verl"
EVAL_PYTHON="/home/cuong/miniconda3/envs/llama311/bin/python"
FSDP_DIR="/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/global_step_700/actor"
HF_DIR="$FSDP_DIR/huggingface"
LMC_DIR="$FSDP_DIR/huggingface_lmc"
BASE_MODEL="Qwen/Qwen3-8B"
INTERP_ALPHAS="0.2,0.4,0.6,0.8"
EXTRAP_ALPHAS="1.1,1.2,1.3,1.4,1.5,1.7,2.0"
DATA_NAMES=${1:-"math,aime,amc,minerva,gpqa"}
EVAL_GPU=${2:-"0"}
GPU_MEM=${3:-"0.85"}
OUT_DIR="outputs/eval_8b_lmc"
LOG_DIR="outputs/eval/logs/opsd_8b_lmc"
mkdir -p "$LOG_DIR"

# Match interpolate.py's f"alpha-{alpha:g}" naming (strips trailing zeros: 2.0 -> alpha-2)
alpha_dir() { python3 -c "print(f'alpha-{float(\"$1\"):g}')"; }

alpha_ready() {
    local a; a=$(alpha_dir "$1")
    ls "$LMC_DIR/$a"/model*.safetensors 2>/dev/null | grep -q .
}

run_eval() {
    local model="$1" label="$2"
    local LOG="$LOG_DIR/${label}.log"
    # Skip if already successfully evaluated
    if grep -q "saved metrics" "$LOG" 2>/dev/null; then
        echo "[skip] $label (already done)"
        return
    fi
    echo "[GPU $EVAL_GPU] Starting: $label"
    if bash eval/eval.sh "$model" "$DATA_NAMES" "$EVAL_GPU" "bf16" "$OUT_DIR" "$GPU_MEM" \
            >"$LOG" 2>&1; then
        echo "[GPU $EVAL_GPU] DONE: $label"
    else
        echo "[GPU $EVAL_GPU] FAILED: $label"
    fi
    # Let VRAM fully drain before the next eval
    sleep 20
}

# Step 1: FSDP → HF
if ls "$HF_DIR"/*.safetensors 2>/dev/null | grep -q .; then
    echo "[step 1] HF weights already exist — skipping conversion."
else
    echo "[step 1] Converting FSDP checkpoint to HF..."
    (cd "$VERL_DIR" && "$VERL_PYTHON" -m verl.model_merger merge \
        --backend fsdp --local_dir "$FSDP_DIR" --target_dir "$HF_DIR")
    echo "[step 1] Done."
fi

# Checkpoint (alpha=1)
run_eval "$HF_DIR" "opsd_8b_huggingface"

# Interpolated alphas
IFS=',' read -ra INTERP_ARR <<< "$INTERP_ALPHAS"
for a in "${INTERP_ARR[@]}"; do
    adir=$(alpha_dir "$a")
    if ! alpha_ready "$a"; then
        echo "[lmc] Computing alpha=$a"
        "$EVAL_PYTHON" lmc/interpolate.py --start_model "$BASE_MODEL" --end_model "$HF_DIR" \
            --output_dir "$LMC_DIR" --alphas="$a"
    fi
    run_eval "$LMC_DIR/$adir" "opsd_8b_alpha-$a"
done

# Extrapolated alphas
IFS=',' read -ra EXTRAP_ARR <<< "$EXTRAP_ALPHAS"
for a in "${EXTRAP_ARR[@]}"; do
    adir=$(alpha_dir "$a")
    if ! alpha_ready "$a"; then
        echo "[lmc] Computing alpha=$a"
        "$EVAL_PYTHON" lmc/interpolate.py --start_model "$BASE_MODEL" --end_model "$HF_DIR" \
            --output_dir "$LMC_DIR" --alphas="$a"
    fi
    run_eval "$LMC_DIR/$adir" "opsd_8b_alpha-$a"
done

echo "[eval] All done."
