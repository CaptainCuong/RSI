#!/usr/bin/env bash
# OPSD restricted to the 50% highest-KL tokens of each response (Qwen3-0.6B, math12k, 1 GPU).
# Tokens are ranked per response by the detached, UNCLIPPED forward KL(teacher || student) over the
# same top-k + tail support as the loss; the remaining 50% get no distillation gradient.
# Loss = token-mean of the usual clipped OPSD loss over the selected tokens.
# Experiment/output dir are auto-suffixed with _hikl50.
# Usage: GPU=0 bash train_scripts/opsd_klsel/run_qwen3_0_6b_opsd_hikl.sh [extra overrides]
#   e.g. kl_select_ratio=0.2   kl_select_score=loss  (rank by the clipped per-token loss instead)
set -euo pipefail
RSI="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=${GPU:-3}
source /data/home/cuong/RLCSD/.venv/bin/activate
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.6}" ]; then export CUDA_HOME=/usr/local/cuda; fi
bash "$RSI/train_scripts/opsd/_run_verl.sh" "$RSI/configs/opsd/qwen3_0_6b_opsd.yaml" \
    kl_select=high kl_select_ratio=0.5 "$@"
