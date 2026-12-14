#!/usr/bin/env bash
# OPSD with REVERSE KL, KL(student || teacher) (beta=1), on the 50% highest-entropy tokens of each response (Qwen3-0.6B, math12k, 1 GPU).
# Same teacher top-k=100 + tail support and per-entry clip (jsd_token_clip=0.05) as the forward-KL runs.
# Experiment/output dir: opsd_hient50_rkl.
# Usage: GPU=0 bash train_scripts/opsd_rkl/run_qwen3_0_6b_opsd_hient_rkl.sh [extra overrides]   e.g. jsd_token_clip=0 (no clip)
set -euo pipefail
RSI="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=${GPU:-3}
source /data/home/cuong/RLCSD/.venv/bin/activate
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.6}" ]; then export CUDA_HOME=/usr/local/cuda; fi
bash "$RSI/train_scripts/opsd/_run_verl.sh" "$RSI/configs/opsd/qwen3_0_6b_opsd.yaml" \
    divergence=reverse entropy_select=high entropy_select_ratio=0.5 "$@"
