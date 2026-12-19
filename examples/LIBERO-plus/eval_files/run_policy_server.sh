#!/usr/bin/env bash
# bash examples/LIBERO-plus/eval_files/run_policy_server.sh
# GPU_IDS=0,1 TASKS_PER_GPU=4 bash examples/LIBERO-plus/eval_files/run_policy_server.sh
set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}" # let LIBERO find the websocket tools from main repo
export star_vla_python="${star_vla_python:-python}"

your_ckpt="${your_ckpt:-${DAWN_ASSETS:?set DAWN_ASSETS}/policies/libero/checkpoints/DAWN-LIBERO-50K.pt}"
BASE_PORT="${BASE_PORT:-9883}"
GPU_IDS="${GPU_IDS:-0}"
TASKS_PER_GPU="${TASKS_PER_GPU:-1}"
SERVER_LOG_DIR="${SERVER_LOG_DIR:-experiments/libero/policy_server_logs/$(date +"%Y%m%d_%H%M%S")}"


if (( TASKS_PER_GPU < 1 )); then
    echo "TASKS_PER_GPU must be >= 1, got ${TASKS_PER_GPU}" >&2
    exit 1
fi

IFS=',' read -r -a GPU_ID_ARRAY <<< "${GPU_IDS}"
mkdir -p "${SERVER_LOG_DIR}"

pids=()
worker_id=0

stop_servers() {
    if (( ${#pids[@]} > 0 )); then
        echo "Stopping ${#pids[@]} policy server process(es)..."
        kill "${pids[@]}" 2>/dev/null || true
    fi
}
trap stop_servers INT TERM

for raw_gpu_id in "${GPU_ID_ARRAY[@]}"; do
    gpu_id="${raw_gpu_id//[[:space:]]/}"
    if [[ -z "${gpu_id}" ]]; then
        continue
    fi

    for (( slot_id = 0; slot_id < TASKS_PER_GPU; slot_id++ )); do
        port=$((BASE_PORT + worker_id))
        log_file="${SERVER_LOG_DIR}/worker_${worker_id}_gpu_${gpu_id}_port_${port}.log"

        echo "Starting worker ${worker_id}: GPU=${gpu_id}, port=${port}, log=${log_file}"
        CUDA_VISIBLE_DEVICES="${gpu_id}" "${star_vla_python}" deployment/model_server/server_policy.py \
            --ckpt_path "${your_ckpt}" \
            --port "${port}" \
            --use_bf16 \
            > "${log_file}" 2>&1 &

        pids+=("$!")
        worker_id=$((worker_id + 1))
    done
done

if (( worker_id == 0 )); then
    echo "No GPU ids were provided. Set GPU_IDS, e.g. GPU_IDS=0,1." >&2
    exit 1
fi

echo "Started ${worker_id} policy server(s). Ports: ${BASE_PORT}..$((BASE_PORT + worker_id - 1))"
echo "Keep this terminal running while eval_libero.sh is evaluating."

wait_status=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        wait_status=1
    fi
done
exit "${wait_status}"
