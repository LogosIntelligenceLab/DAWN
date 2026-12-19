# Simulation guide

## Environments

Use separate Python 3.10 environments for model serving, LIBERO and RoboTwin. In each shell run from the repository root, set `export PYTHONPATH="$PWD:${PYTHONPATH:-}"` and export the same absolute `DAWN_ASSETS`. Leave the server running while using the client. The table records upstream revisions of the reference checkouts. Those checkouts also had local compatibility edits.

| Client | Upstream reference | Reference environment |
|---|---|---|
| LIBERO | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · `8f1084e` | Torch 2.6.0, NumPy 1.24.4, MuJoCo 3.6.0, robosuite 1.4.0, websockets 16.0 |
| LIBERO-Plus | [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) · `4976dc3` | Same environment, separate simulator root and task metadata |
| RoboTwin 2.0 | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) · `ea25643` | Torch 2.6.0, NumPy 1.26.4, SAPIEN 3.0.0b1, websockets 15.0.1 |

Install the simulator and its assets according to its upstream instructions. For LIBERO, install OSMesa for headless rendering. Both clients require `imageio[ffmpeg]`, `tyro`, `msgpack`, `json-numpy`, `rich`, `accelerate` and `omegaconf`. The RoboTwin client has [additional requirements](../examples/Robotwin/eval_files/requirements.txt). Check that PyTorch can read the simulator's initial states. The reference environments included local changes for loading legacy benchmark states under Torch 2.6. Use trusted benchmark assets only. If a trusted legacy initial-state file raises a weights-only loading error, use `torch.load(init_states_path, weights_only=False)` at that specific load site in the simulator’s `libero/libero/benchmark/__init__.py`. Never apply this globally or to an untrusted download.

The LIBERO variants import the same Python namespace. Start a fresh process when switching between them. Configure each checkout's `libero/config.yaml` so that BDDL files, initial states and assets resolve inside that checkout. LIBERO-Plus also reads `libero/libero/benchmark/task_classification.json`. Verify the active package before a long run.

```bash
export LIBERO_HOME=/absolute/path/to/the/selected/checkout
export LIBERO_CONFIG_PATH="$LIBERO_HOME/libero"
export PYTHONPATH="$LIBERO_HOME:$PWD"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python -c 'from libero.libero import benchmark; print(benchmark.__file__)'
```

For RoboTwin, set `ROBOTWIN_PATH` to its root and check `python script/test_render.py` there. Confirm it prints **Render Well**. SAPIEN needs a working graphics device and Vulkan driver. An exit status of zero alone can mask a rendering error.

## Demonstrations

Use a source dataset with `meta/`, `data/` and `videos/` under each task directory. The [preparation script](../scripts/prepare_data.py) creates a separate view for generated metadata and caches. The following names are relative to the input root.

- LIBERO uses `libero_{object,goal,spatial,10}_no_noops_1.0.0_lerobot`, with primary and wrist cameras.
- RoboTwin accepts `<task>/aloha-agilex_clean_50/` or `<task>/`. Use the Clean demonstrations for all 50 tasks. The camera order is head, left wrist, right wrist. The action has 14 absolute joint and gripper coordinates.
- For a single-task diagnostic set `TASKS=open_laptop` in the training launcher. A policy trained on that subset has different statistics from the 50-task policy.
- LIBERO-Plus uses the original LIBERO policy export. Do not train or compute new normalization statistics on the perturbed evaluation tasks.

## LIBERO

Start `bash examples/LIBERO/eval_files/run_policy_server.sh` in the model environment. The default port is 5697. In the client environment, with `LIBERO_HOME` pointing to LIBERO, run one episode or the complete suite.

```bash
python examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path "$DAWN_ASSETS/policies/libero/checkpoints/DAWN-LIBERO-50K.pt" \
  --args.host 127.0.0.1 --args.port 5697 --args.task-suite-name libero_spatial \
  --args.task-id 0 --args.num-trials-per-task 1 --args.video-out-path results/check_libero

bash examples/LIBERO/eval_files/eval_libero.sh
```

The launcher writes suite logs and videos under `results/libero_50000/` by default. Set `DAWN_RESULTS` to a fresh output root for a new evaluation.

## LIBERO-Plus

Start `bash examples/LIBERO-plus/eval_files/run_policy_server.sh`. Its default port is 9883. Point the client at LIBERO-Plus, check the package path and run one of the following commands. The default full protocol visits each perturbed task once.

```bash
SUITES=libero_spatial TASK_IDS=0 NUM_TRIALS_PER_TASK=1 bash examples/LIBERO-plus/eval_files/eval_libero.sh
bash examples/LIBERO-plus/eval_files/eval_libero.sh
```

For multiple servers, match `GPU_IDS`, `TASKS_PER_GPU` and `BASE_PORT` in both shells. The launcher writes videos, worker logs and aggregated results under `results/libero_plus/`.

## RoboTwin 2.0 Clean

Start `bash examples/Robotwin/eval_files/run_policy_server.sh` on port 5694. In the RoboTwin environment, run the reported subset as follows.

```bash
export ROBOTWIN_PATH=/absolute/path/to/RoboTwin
export DAWN_RESULTS="$PWD/results/robotwin"
for task in handover_block open_laptop pick_diverse_bottles place_bread_basket \
  place_cans_plasticbox place_mouse_pad place_object_basket place_object_scale \
  place_object_stand stack_blocks_two; do
  bash examples/Robotwin/eval_files/eval.sh "$task" demo_clean dawn_60000 0 0 || break
done
```

The last two arguments select the seed and client GPU. `all` runs 50 tasks. The client writes log files and CSV summaries to `DAWN_RESULTS`. RoboTwin writes simulator outputs under `eval_result/` inside its own checkout. Use a unique run label for each evaluation. The reference evaluator runs 100 episodes per task.

### State conditioning for RoboTwin

Keep `datasets.vla_data.include_state: true` for DAWN-RoboTwin-60K. The [client](../examples/Robotwin/eval_files/model2robotwin_interface.py) maps environment indices to `[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]` and normalizes with the paired training statistics. Supply the raw environment state exactly once. The standalone RobotLTX-WAM uses its own state-free configuration.
