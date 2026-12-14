#!/usr/bin/env bash
# OPSD + FlowTracer: Qwen3-0.6B on RSI math12k, single GPU.
# FlowTracer re-weights per-token distillation loss by attention-flow throughput
# (question -> \boxed{} answer).  Experiment is auto-suffixed with _flow.
# Usage: GPU=0 bash train_scripts/opsd_traceflow/run_qwen3_0_6b_opsd_traceflow.sh [extra hydra overrides]
set -euo pipefail
RSI="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=${GPU:-3}
source /data/home/cuong/RLCSD/.venv/bin/activate
if [ ! -d "${CUDA_HOME:-/usr/local/cuda-12.6}" ]; then export CUDA_HOME=/usr/local/cuda; fi
ray stop --force >/dev/null 2>&1 || true
# Kill any processes still holding GPU memory on the target device.
fuser -k /dev/nvidia"${CUDA_VISIBLE_DEVICES}" >/dev/null 2>&1 || true
bash "$RSI/train_scripts/opsd/_run_verl.sh" "$RSI/configs/opsd/qwen3_0_6b_opsd.yaml" \
    flow_credit=true "$@"
