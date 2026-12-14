#!/usr/bin/env bash
# OPSD restricted to the 50% highest-entropy tokens of each response (Qwen3-0.6B, math12k, 1 GPU).
# Tokens are ranked per response by the student's full-vocab entropy (detached); the
# remaining 50% get no distillation gradient. Loss = token-mean over the selected tokens.
# Experiment/output dir are auto-suffixed with _hient50.
# Usage: GPU=0 bash train_scripts/opsd_entsel/run_qwen3_0_6b_opsd_hient.sh [extra overrides]
#   e.g. entropy_select_ratio=0.2   entropy_select_source=teacher
set -euo pipefail
RSI="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=${GPU:-3}
source /data/home/cuong/RLCSD/.venv/bin/activate
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.6}" ]; then export CUDA_HOME=/usr/local/cuda; fi
ray stop --force >/dev/null 2>&1 || true
fuser -k /dev/nvidia"${CUDA_VISIBLE_DEVICES}" >/dev/null 2>&1 || true
bash "$RSI/train_scripts/opsd/_run_verl.sh" "$RSI/configs/opsd/qwen3_0_6b_opsd.yaml" \
    entropy_select=high entropy_select_ratio=0.5 "$@"
