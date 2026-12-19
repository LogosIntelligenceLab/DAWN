#!/bin/bash
# bash examples/LIBERO/eval_files/eval_libero.sh
set -eo pipefail


export LIBERO_HOME="${LIBERO_HOME:?set LIBERO_HOME}"
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export LIBERO_Python="${LIBERO_Python:-python}"

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

host="127.0.0.1"
base_port=${BASE_PORT:-5697}
unnorm_key="franka"
your_ckpt="${your_ckpt:-${DAWN_ASSETS:?set DAWN_ASSETS}/policies/libero/checkpoints/DAWN-LIBERO-50K.pt}"

folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')

num_trials_per_task=${NUM_TRIALS_PER_TASK:-50}
log_dir="${DAWN_RESULTS:-$PWD/results}"
mkdir -p "${log_dir}/libero_50000"
task_suite_names=(libero_spatial libero_object libero_goal libero_10)
# )

for task_suite_name in "${task_suite_names[@]}"; do
    video_out_path="${log_dir}/libero_50000/videos_${task_suite_name}"
    log_path="${log_dir}/libero_50000/eval_${task_suite_name}.log"

    echo "============================================================" | tee "$log_path"
    echo "Starting LIBERO evaluation: ${task_suite_name}" | tee -a "$log_path"
    echo "Checkpoint: ${your_ckpt}" | tee -a "$log_path"
    echo "Videos: ${video_out_path}" | tee -a "$log_path"
    echo "Log: ${log_path}" | tee -a "$log_path"
    echo "============================================================" | tee -a "$log_path"

    ${LIBERO_Python} ./examples/LIBERO/eval_files/eval_libero.py \
        --args.pretrained-path "${your_ckpt}" \
        --args.host "$host" \
        --args.port $base_port \
        --args.task-suite-name "$task_suite_name" \
        --args.num-trials-per-task "$num_trials_per_task" \
        --args.video-out-path "$video_out_path" \
        2>&1 | tee -a "$log_path"
done
