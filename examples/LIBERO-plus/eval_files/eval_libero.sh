#!/usr/bin/env bash
# bash examples/LIBERO-plus/eval_files/eval_libero.sh
# GPU_IDS=0,1 TASKS_PER_GPU=4 SUITES=libero_spatial NUM_TRIALS_PER_TASK=1 bash examples/LIBERO-plus/eval_files/eval_libero.sh
set -euo pipefail
export LIBERO_HOME="${LIBERO_HOME:?set LIBERO_HOME}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}/libero"
export LIBERO_Python="${LIBERO_Python:-python}"

export PYTHONPATH="${PYTHONPATH:-}:${LIBERO_HOME}" # let eval_libero find the LIBERO tools
export PYTHONPATH="$(pwd):${PYTHONPATH}" # let LIBERO find the websocket tools from main repo

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

host="${HOST:-127.0.0.1}"

unnorm_key="franka"
your_ckpt="${your_ckpt:-${DAWN_ASSETS:?set DAWN_ASSETS}/policies/libero/checkpoints/DAWN-LIBERO-50K.pt}"
output_dir="${output_dir:-$PWD/results/libero_plus}"
folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')


BASE_PORT="${BASE_PORT:-9883}"
GPU_IDS="${GPU_IDS:-0}"
TASKS_PER_GPU="${TASKS_PER_GPU:-1}"
SUITES="${SUITES:-${1:-libero_goal,libero_spatial,libero_object,libero_10}}"
TASK_IDS="${TASK_IDS:-}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
WAIT_FOR_SERVERS="${WAIT_FOR_SERVERS:-1}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"
AGGREGATE="${AGGREGATE:-1}"
LOG_DIR="${LOG_DIR:-${output_dir}/logs/$(date +"%Y%m%d_%H%M%S")}"
SUITE_SLUG="${SUITES//,/__}"
SUITE_SLUG="${SUITE_SLUG// /}"
VIDEO_ROOT="${VIDEO_ROOT:-${output_dir}/${SUITE_SLUG}/${folder_name}}"

if (( TASKS_PER_GPU < 1 )); then
    echo "TASKS_PER_GPU must be >= 1, got ${TASKS_PER_GPU}" >&2
    exit 1
fi

IFS=',' read -r -a GPU_ID_ARRAY <<< "${GPU_IDS}"
NUM_GPUS=0
for raw_gpu_id in "${GPU_ID_ARRAY[@]}"; do
    gpu_id="${raw_gpu_id//[[:space:]]/}"
    if [[ -n "${gpu_id}" ]]; then
        NUM_GPUS=$((NUM_GPUS + 1))
    fi
done

if (( NUM_GPUS == 0 )); then
    echo "No GPU ids were provided. Set GPU_IDS, e.g. GPU_IDS=0,1." >&2
    exit 1
fi

NUM_WORKERS=$((NUM_GPUS * TASKS_PER_GPU))
mkdir -p "${LOG_DIR}"
mkdir -p "${VIDEO_ROOT}"

wait_for_port() {
    local target_host="$1"
    local target_port="$2"
    local timeout_s="$3"
    local start_ts
    local now_ts

    start_ts=$(date +%s)
    while true; do
        if bash -c ":</dev/tcp/${target_host}/${target_port}" 2>/dev/null; then
            return 0
        fi
        now_ts=$(date +%s)
        if (( now_ts - start_ts >= timeout_s )); then
            echo "Timed out waiting for ${target_host}:${target_port}" >&2
            return 1
        fi
        sleep 5
    done
}

echo "Launching ${NUM_WORKERS} eval worker(s): NUM_GPUS=${NUM_GPUS}, TASKS_PER_GPU=${TASKS_PER_GPU}"
echo "Suites: ${SUITES}"
echo "Ports: ${BASE_PORT}..$((BASE_PORT + NUM_WORKERS - 1))"
echo "Logs: ${LOG_DIR}"

pids=()
stop_workers() {
    if (( ${#pids[@]} > 0 )); then
        echo "Stopping ${#pids[@]} eval worker process(es)..."
        kill "${pids[@]}" 2>/dev/null || true
    fi
}
trap stop_workers INT TERM

for (( worker_id = 0; worker_id < NUM_WORKERS; worker_id++ )); do
    port=$((BASE_PORT + worker_id))

    if [[ "${WAIT_FOR_SERVERS}" == "1" ]]; then
        echo "Waiting for policy server on ${host}:${port}..."
        wait_for_port "${host}" "${port}" "${SERVER_START_TIMEOUT}"
    fi

    worker_video_path="${VIDEO_ROOT}/worker_${worker_id}"
    log_file="${LOG_DIR}/worker_${worker_id}_port_${port}.log"
    eval_args=(
        ./examples/LIBERO-plus/eval_files/eval_libero.py
        --args.pretrained-path "${your_ckpt}"
        --args.host "${host}"
        --args.port "${port}"
        --args.task-suite-names "${SUITES}"
        --args.task-shard-id "${worker_id}"
        --args.num-task-shards "${NUM_WORKERS}"
        --args.worker-id "${worker_id}"
        --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}"
        --args.video-out-path "${worker_video_path}"
        --args.log-path "${LOG_DIR}"
    )
    if [[ -n "${TASK_IDS}" ]]; then
        eval_args+=(--args.task-ids "${TASK_IDS}")
    fi

    echo "Starting eval worker ${worker_id}: port=${port}, video=${worker_video_path}, log=${log_file}"
    (
        set -o pipefail
        "${LIBERO_Python}" "${eval_args[@]}" 2>&1 | tee "${log_file}"
    ) &
    pids+=("$!")
done

echo "Waiting for all evaluation workers to finish..."
wait_status=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        wait_status=1
    fi
done

if (( wait_status == 0 )) && [[ "${AGGREGATE}" == "1" ]]; then
    echo "All workers completed. Aggregating results..."
    LOG_DIR="${LOG_DIR}" "${LIBERO_Python}" ./examples/LIBERO-plus/eval_files/aggregate_results.py
fi

exit "${wait_status}"
