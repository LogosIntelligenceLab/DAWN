#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
policy="${POLICY_PATH:-${your_ckpt:-${DAWN_ASSETS:?set DAWN_ASSETS}/policies/robotwin/checkpoints/DAWN-RoboTwin-60K.pt}}"
exec "${star_vla_python:-python}" -m deployment.model_server.server_policy \
  --ckpt_path "$policy" --port "${BASE_PORT:-5694}" --use_bf16 --device "${DAWN_DEVICE:-cuda}"
