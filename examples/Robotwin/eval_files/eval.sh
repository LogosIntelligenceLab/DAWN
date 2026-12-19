#!/usr/bin/env bash
set -uo pipefail
ROBOTWIN_PATH="${ROBOTWIN_PATH:?set ROBOTWIN_PATH}"

policy_name="model2robotwin_interface"

task_name=${1}
task_config=${2:-demo_clean}
ckpt_setting=${3:-dawn}
seed=${4:-0}
gpu_id=${5:-0} # default is 0

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

EVAL_FILES_PATH=$(cd "$(dirname "$0")" && pwd)
STARVLA_PATH=$EVAL_FILES_PATH/../../..
DEPLOY_POLICY_PATH="${DEPLOY_CONFIG:-$EVAL_FILES_PATH/deploy_policy.yml}"

export PYTHONPATH=$ROBOTWIN_PATH:$PYTHONPATH
export PYTHONPATH=$STARVLA_PATH:$PYTHONPATH
export PYTHONPATH=$EVAL_FILES_PATH:$PYTHONPATH

cd "$ROBOTWIN_PATH" || exit 1

echo "PYTHONPATH: $PYTHONPATH"

RESULT_DIR="${DAWN_RESULTS:-$EVAL_FILES_PATH/results}"
mkdir -p "$RESULT_DIR"
RESULT_FILE="$RESULT_DIR/eval_summary_${task_config}_${ckpt_setting}_seed${seed}_$(date +%Y%m%d_%H%M%S).csv"

echo "task_name,task_config,ckpt_setting,seed,success_rate,exit_code,log_file" > "$RESULT_FILE"
echo -e "\033[32m[Info] 结果汇总文件: ${RESULT_FILE}\033[0m"

ALL_TASKS=(
  adjust_bottle
  beat_block_hammer
  blocks_ranking_rgb
  blocks_ranking_size
  click_alarmclock
  click_bell
  dump_bin_bigbin
  grab_roller
  handover_block
  handover_mic
  hanging_mug
  lift_pot
  move_can_pot
  move_pillbottle_pad
  move_playingcard_away
  move_stapler_pad
  open_laptop
  open_microwave
  pick_diverse_bottles
  pick_dual_bottles
  place_a2b_left
  place_a2b_right
  place_bread_basket
  place_bread_skillet
  place_burger_fries
  place_can_basket
  place_cans_plasticbox
  place_container_plate
  place_dual_shoes
  place_empty_cup
  place_fan
  place_mouse_pad
  place_object_basket
  place_object_scale
  place_object_stand
  place_phone_stand
  place_shoe
  press_stapler
  put_bottles_dustbin
  put_object_cabinet
  rotate_qrcode
  scan_object
  shake_bottle_horizontally
  shake_bottle
  stack_blocks_three
  stack_blocks_two
  stack_bowls_three
  stack_bowls_two
  stamp_seal
  turn_switch
)

extract_success_rate () {
  python - "$1" <<'PY'
import re,sys
data = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
pairs = re.findall(r"Success rate:\s*(\d+)/(\d+)", data)
print(f"{100*int(pairs[-1][0])/int(pairs[-1][1]):.1f}%" if pairs else "N/A")
PY
}

run_one_task () {
  local current_task=$1
  local task_log="${RESULT_DIR}/${current_task}_${task_config}_${ckpt_setting}_seed${seed}.log"

  echo -e "\n\033[36m[Eval] task=${current_task}, mode=${task_config}, ckpt=${ckpt_setting}, seed=${seed}\033[0m"

  # 运行评测并保存日志（同时输出到终端）
  PYTHONWARNINGS=ignore::UserWarning \
  python script/eval_policy.py --config "$DEPLOY_POLICY_PATH" \
      --overrides \
      --task_name ${current_task} \
      --task_config ${task_config} \
      --ckpt_setting ${ckpt_setting} \
      --seed ${seed} \
      --policy_ckpt_path "${POLICY_PATH:-${DAWN_ASSETS:?set DAWN_ASSETS}/policies/robotwin/checkpoints/DAWN-RoboTwin-60K.pt}" \
      --policy_name ${policy_name} \
      2>&1 | tee "$task_log"

  # 获取 python 命令真实退出码（不是 tee 的退出码）
  local exit_code=${PIPESTATUS[0]}
  local success_rate
  success_rate=$(extract_success_rate "$task_log") || return 1
  if [[ "$success_rate" == "N/A" && "$exit_code" -eq 0 ]]; then
    echo "RoboTwin exited without an episode result. Check rendering and assets." >&2
    exit_code=1
  fi

  # 写入 CSV 汇总
  echo "${current_task},${task_config},${ckpt_setting},${seed},${success_rate},${exit_code},${task_log}" >> "$RESULT_FILE"

  # 终端打印该任务成功率
  if [[ "$exit_code" -eq 0 ]]; then
    echo -e "\033[32m[Done] ${current_task} | success_rate=${success_rate}\033[0m"
  else
    echo -e "\033[31m[Failed] ${current_task} | success_rate=${success_rate}\033[0m"
  fi

  return $exit_code
}

if [[ -z "${task_name}" ]]; then
  echo "Usage: bash eval.sh <task_name|all> [demo_clean|demo_randomized] [ckpt_setting] [seed] [gpu_id]"
  exit 1
fi

if [[ "${task_name}" == "all" ]]; then
  for t in "${ALL_TASKS[@]}"; do
    run_one_task "$t" || {
      echo -e "\033[31m[Failed] ${t}\033[0m"
      echo -e "\033[33m[Info] 当前汇总文件: ${RESULT_FILE}\033[0m"
      exit 1
    }
  done
  echo -e "\n\033[32mAll tasks finished.\033[0m"
  echo -e "\033[32m[Info] 汇总结果已保存: ${RESULT_FILE}\033[0m"
else
  run_one_task "${task_name}" || exit $?
  echo -e "\033[32m[Info] 汇总结果已保存: ${RESULT_FILE}\033[0m"
fi
