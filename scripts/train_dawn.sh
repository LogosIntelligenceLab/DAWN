#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
benchmark=${1:?usage: train_dawn.sh libero|robotwin [trainer overrides]}
shift
case "$benchmark" in
  libero) extra=() ;;
  robotwin) extra=(--datasets.vla_data.task_names "${TASKS:-all}") ;;
  *) echo "Choose libero or robotwin" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD:${PYTHONPATH:-}" WANDB_MODE="${WANDB_MODE:-disabled}"
models="${DAWN_ASSETS:?set DAWN_ASSETS}/models"
if [[ "${DAWN_CPU:-0}" == 1 ]]; then
  launcher=(python)
else
  launcher=(accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml
    --num_processes "${NUM_PROCESSES:-$(python -c 'import torch;print(torch.cuda.device_count())')}"
    --main_process_port "${MAIN_PROCESS_PORT:-29501}")
fi
exec "${launcher[@]}" starVLA/training/train_starvla.py \
  --config_yaml "configs/$benchmark.yaml" \
  --framework.qwenvl.base_vlm "$models/Qwen3-VL-4B-Instruct" \
  --framework.video_model.pretrained_model_name_or_path "$models/LTX-Video" \
  --framework.video_model.diffusion_model.model_path "$models/RobotLTX/RobotLTX-Video.pt" \
  --datasets.vla_data.data_root_dir "${DAWN_DATA:?set DAWN_DATA}" \
  --datasets.vla_data.per_device_batch_size "${BATCH_SIZE:-16}" \
  --run_root_dir "${DAWN_RESULTS:-$PWD/results/Checkpoints}" \
  --run_id "${RUN_ID:-dawn_$benchmark}" "${extra[@]}" "$@"
