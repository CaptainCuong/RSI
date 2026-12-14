#!/usr/bin/env bash
# OPSD with REVERSE KL, KL(student || teacher) (beta=1), on the 50% highest-entropy tokens of each response (Qwen3-8B, math12k, 2 GPUs, param+optimizer offload).
# Tokens are ranked per response by the student's full-vocab entropy (detached); the
# remaining 50% get no distillation gradient. Loss = token-mean over the selected tokens.
# Experiment/output dir: opsd_hient50_rkl.
# Usage: GPUS=0,1 bash train_scripts/opsd_rkl/run_qwen3_8b_opsd_hient_rkl.sh [extra overrides]
set -euo pipefail
RSI="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=${GPUS:-2,3}
source /data/home/cuong/RLCSD/.venv/bin/activate
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.6}" ]; then export CUDA_HOME=/usr/local/cuda; fi

MODEL=Qwen/Qwen3-8B
timeout 3600 python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" \
    || echo "[WARN] $MODEL download failed; proceeding with cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

ray stop --force >/dev/null 2>&1 || true
bash "$RSI/train_scripts/opsd/_run_verl.sh" "$RSI/configs/opsd/qwen3_8b_opsd.yaml" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    divergence=reverse entropy_select=high entropy_select_ratio=0.5 "$@"
