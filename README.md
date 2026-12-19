<div align="center">

# DAWN
### Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation

Yajie Li<sup>∗</sup> · [Bozhou Zhang](https://zbozhou.github.io/)<sup>∗</sup> · Chun Gu · Xiaofei Wei · Nan Song · Xiatian Zhu · Li Zhang

<sup>∗</sup> Yajie Li and Bozhou Zhang contributed equally and are co-first authors.

[Model weights](https://huggingface.co/zbzzbz/DAWN) · [Paper](https://arxiv.org/abs/2612.23828) · [Project and videos](https://logosintelligencelab.github.io/DAWN/) · [Architecture](#architecture) · [Setup](#setup) · [Train](#train-dawn) · [Evaluate](#evaluate) · [RobotLTX WAM](#standalone-world-action-model) · [Citation](#citation)

</div>

DAWN distills robot dynamics into a vision-language policy. At inference time, Qwen3-VL and a regression head predict a chunk of actions from the current cameras and instruction. RoboTwin also supplies the robot's joint and gripper state. The video teacher and feature editor run only during training.

![Method figure from the DAWN project page](https://logosintelligencelab.github.io/DAWN/assets/images/method.png?v=20261027-png)

## Architecture

### DAWN policy and training losses

```text
Current images + instruction + action slots (+ state for RoboTwin)
                       |
                 Qwen3-VL-4B
                       |
             action queries [H, 2560] ------------------------+
                       |                                     |
           residual MLP (width 5120)                         |
                       |                                     |
           actions [H, D] --> L1 vs demonstrations           |
                                                             v
Observed views + instruction --> frozen RobotLTX --> adjacent latent features
                                                             |
                                      InstructPix2Pix U-Net + rank-8 LoRA
                                                             |
                                             feature denoising loss

Training objective = L1 action loss + weighted feature denoising loss
Rollout path       = observation -> Qwen3-VL -> MLP -> unnormalize -> simulator
```

The [policy](starVLA/model/framework/DAWN.py) gathers the last H action-token embeddings and applies the [same MLP](starVLA/model/modules/action_model/MLP_ActionHeader.py) at every position. The [editor](starVLA/model/modules/image_model/instruct_pix2pix.py) uses action queries and earlier features to predict changes between latent frames. Its loss trains the policy and editor while the teacher stays frozen. Legacy configs may call the policy `QwenI2iRepaOFT`. The dimensions here follow the released tensors.

### RobotLTX and the standalone world action model

```text
Instruction -> T5 encoder ---------------------+
                                               |
Camera views -> video VAE -> condition + noise v
                          +---------------------------------------+
                          | RobotLTX multi-view video transformer |
                          | 28 blocks, width 2048, 32 heads       |
                          | cross-view attention + text context   |
                          +---------------------------------------+
                             |                    |
                    video prediction       layer-wise features
                             |                    |
                    video training          +-----+----------------------+
                                            |                            |
                                   DAWN teacher features         WAM Q-Former
                                   (training only)              64 learned queries
                                                                         |
                                                       flow-matching action DiT
                                                       16 blocks, 4 sampling steps
                                                                         |
                                                       16 actions x 7 or 14
```

[RobotLTX](starVLA/model/modules/video_model/transformer_ltx_multiview.py) is the robot-adapted video backbone. The [standalone WAM](wam/LTXQformerFM.py) learns both video prediction and action flow matching. Its [Q-Former](wam/projector/QFormer.py) reads intermediate features across views. The [action head](wam/action_model/PAT_ActionHeader.py) uses 100 padded channels with a mask during training. [Simulation inference](wam/runtime.py) returns only the requested action channels. This WAM uses no proprioceptive input. Use the DAWN policies for the three benchmarks below.

## Simulation checkpoints

| Benchmark | Training and evaluation | Policy | Actions per prediction |
|---|---|---|---|
| LIBERO | Four suites covering 40 tasks | [DAWN-LIBERO-50K](https://huggingface.co/zbzzbz/DAWN/tree/main/policies/libero) | 8 × 7 |
| LIBERO-Plus | Zero-shot, one trial per perturbation | Same LIBERO policy and statistics | 8 × 7 |
| RoboTwin 2.0 Clean | Joint training on 50 tasks, ten evaluated | [DAWN-RoboTwin-60K](https://huggingface.co/zbzzbz/DAWN/tree/main/policies/robotwin) | 50 × 14 |

See the [simulation guide](docs/evaluation.md) for the protocol. Keep `datasets.vla_data.include_state: true` for RoboTwin. Its client reorders the joint and gripper positions and normalizes them with the checkpoint statistics.

## Setup

Use Linux and Python 3.10. Clone the code branch with `git clone --branch main --single-branch https://github.com/LogosIntelligenceLab/DAWN.git` and enter `DAWN/`. Run commands from this repository's root. Keep the model server, LIBERO, LIBERO-Plus and RoboTwin clients in separate environments. See the [simulator guide](docs/evaluation.md#environments). The tested model stack uses PyTorch 2.7.0 with CUDA 12.6, Transformers 4.57.0 and Diffusers 0.37.0.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export DAWN_ASSETS="$PWD/assets"
export DAWN_ATTN=sdpa
python -m pip install -r requirements.txt
```

For policy serving alone, install `requirements-load.txt`. Training uses DeepSpeed and requires a matching CUDA toolkit.

### Weights and dependencies

Download the [DAWN and RobotLTX weights](https://huggingface.co/zbzzbz/DAWN) into `DAWN_ASSETS` with the layout below. The following checker reads [exact SHA-256 digests](docs/models.sha256). With `--fetch` it retrieves missing upstream files and the selected files from `zbzzbz/DAWN`. Without that flag it works offline. Use only trusted weights and demonstrations.

```bash
python scripts/assets.py release --fetch       # all four project checkpoints and policy metadata
python scripts/assets.py libero --fetch        # also covers LIBERO-Plus
python scripts/assets.py robotwin --fetch
python scripts/assets.py train --fetch         # base files for DAWN training
python scripts/assets.py wam --fetch           # standalone action model
python scripts/assets.py release               # verify just the project files
python scripts/assets.py all                   # verify a complete local installation
```

| Project file under `DAWN_ASSETS` | Use |
|---|---|
| `policies/libero/checkpoints/DAWN-LIBERO-50K.pt` | LIBERO and LIBERO-Plus |
| `policies/robotwin/checkpoints/DAWN-RoboTwin-60K.pt` | RoboTwin Clean |
| `models/RobotLTX/RobotLTX-Video.pt` | RobotLTX teacher, video fine-tuning and WAM initialization |
| `models/RobotLTX/RobotLTX-WAM.pt` | WAM backbone, Q-Former and action head |

Each policy needs its own `config.yaml` and `dataset_statistics.json` beside the `checkpoints/` directory. Keep their pairing intact. The WAM loader restores the frozen T5 and VAE from the upstream files, then verifies all keys and shapes. It also accepts the original full state dict.

| External dependency | Destination under `DAWN_ASSETS/models/` | Required for |
|---|---|---|
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | `Qwen3-VL-4B-Instruct/` including both shards, processor and tokenizer | DAWN training and serving |
| [LTX-Video](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) | `LTX-Video/{text_encoder,tokenizer,vae}/` | Teacher, video and WAM |
| [InstructPix2Pix checkpoint](https://instruct-pix2pix.eecs.berkeley.edu/instruct-pix2pix-00-22000.ckpt) · [upstream instructions](https://github.com/timothybrooks/instruct-pix2pix) | `instruct-pix2pix/checkpoints/instruct-pix2pix-00-22000.ckpt` | DAWN training editor |

Load individual components with `python load_policy.py libero`, `python load_policy.py robotwin`, `python load_ltx.py` or `python load_editor.py`. For video-only initialization, `python scripts/assets.py video --fetch` obtains the RobotLTX teacher and LTX components.

## Train DAWN

Prepare LeRobot v2.1 demonstrations. The preparation script creates a separate directory of video and data symlinks, copies metadata and supplies the benchmark modality specification when missing. Keep the source in place. See [data layout](docs/evaluation.md#demonstrations).

```bash
python scripts/prepare_data.py libero /datasets/libero "$PWD/data/libero"
python scripts/prepare_data.py robotwin /datasets/robotwin "$PWD/data/robotwin"

export DAWN_DATA="$PWD/data/libero"
DAWN_GRAD_CHECKPOINTING=1 NUM_PROCESSES=4 BATCH_SIZE=1 bash scripts/train_dawn.sh libero

export DAWN_DATA="$PWD/data/robotwin"
DAWN_GRAD_CHECKPOINTING=1 NUM_PROCESSES=4 BATCH_SIZE=1 TASKS=all bash scripts/train_dawn.sh robotwin
```

These examples use a small per-device batch. Set it to fit available memory. Full fine-tuning needs room for optimizer state, activations and the training-only modules. See [LIBERO](configs/libero.yaml) and [RoboTwin](configs/robotwin.yaml) for learning rates, warmup, save intervals and schedule limits. The released policies are intermediate checkpoints. `RUN_ID` and `DAWN_RESULTS` control the run name and parent directory. The default is `results/Checkpoints/dawn_<benchmark>`. Use a new run name for each experiment.

### Check a local installation

With the corresponding data directory selected, run a single in-memory SGD update from an existing policy and check a fresh policy prediction. The update checks gradients and a parameter change. It leaves the checkpoint untouched and does not reproduce the training schedule.

```bash
export DAWN_DATA="$PWD/data/libero"
python scripts/validate.py libero
python scripts/validate.py libero --mode predict
export DAWN_DATA="$PWD/data/robotwin"
python scripts/validate.py robotwin --tasks open_laptop
python scripts/validate.py robotwin --tasks open_laptop --mode predict
```

For a CPU diagnostic on a large-memory host with BF16 support, add `--device cpu` to the validation command. To exercise the trainer, evaluation step and final export together, use the following one-step run. The trainer starts from the configured base models. Select a fresh output directory and allow room for the exported policy.

```bash
export DAWN_DATA="$PWD/data/libero"
DAWN_CPU=1 DAWN_GRAD_CHECKPOINTING=1 BATCH_SIZE=1 RUN_ID=libero_check \
  bash scripts/train_dawn.sh libero --datasets.vla_data.num_workers 0 \
  --trainer.max_train_steps 1 --trainer.num_warmup_steps 0 --trainer.eval_interval 1
```

## Evaluate

Start one policy server in the model environment. Use a second terminal in the matching simulator environment with the same repository and `DAWN_ASSETS`. Servers bind to loopback. The server and client must use the same policy path so the action horizon and normalization match.

| Benchmark | Server command | Client command |
|---|---|---|
| LIBERO | `bash examples/LIBERO/eval_files/run_policy_server.sh` | `bash examples/LIBERO/eval_files/eval_libero.sh` |
| LIBERO-Plus | `bash examples/LIBERO-plus/eval_files/run_policy_server.sh` | `bash examples/LIBERO-plus/eval_files/eval_libero.sh` |
| RoboTwin | `bash examples/Robotwin/eval_files/run_policy_server.sh` | `bash examples/Robotwin/eval_files/eval.sh open_laptop demo_clean dawn_60000 0 0` |

Set `LIBERO_HOME` to the matching benchmark checkout for each LIBERO client. Set `ROBOTWIN_PATH` to the installed RoboTwin repository for the bimanual client. [Evaluation instructions](docs/evaluation.md) include one-episode checks, full evaluation commands and output paths.

## Standalone world action model

The robot-adapted **video transformer** and the **action-capable WAM** are separate checkpoints. [Appendix B](https://arxiv.org/html/2612.23828v1) describes adaptation on Open X-Embodiment, AgiBotWorld, Galaxea, RoboMIND, RoboCOIN, Ego4D and Humanoid Everyday.

The [state-free checkpoint](docs/wam.sha256) for `LTXQformerFM` adds a Q-Former and flow-matching head. During training the simulation adapter reads the current observation and 24 subsequent frames per view, resizes them to 256 × 256 and masks padded dimensions in a 16-step action chunk. Predictions retain seven channels for LIBERO or fourteen for RoboTwin. The WAM can be fine-tuned independently of the DAWN policies. This release covers simulation only.

```bash
export WAM_CKPT="$DAWN_ASSETS/models/RobotLTX/RobotLTX-WAM.pt"
export DAWN_DATA="$PWD/data/libero"
python scripts/validate.py libero --model wam --checkpoint "$WAM_CKPT" --mode predict
python -m wam.train libero --checkpoint "$WAM_CKPT" --steps 1000 --output results/wam_libero

export DAWN_DATA="$PWD/data/robotwin"
python -m wam.train robotwin --tasks all --checkpoint "$WAM_CKPT" --steps 1000 --output results/wam_robotwin
```

Verify all WAM dependencies with `python scripts/assets.py wam`. The step counts are examples. Use a fresh output directory. The single-device trainer writes a full state dict, configuration and benchmark statistics at the final step. To adapt the video model alone, run `python -m wam.train robotwin --model video --steps 1000 --output results/video_robotwin`. Video-only exports have no action head.

To serve a fine-tuned WAM, set `POLICY_PATH` to its exported checkpoint in both shells. For LIBERO, run the command below and set `your_ckpt="$POLICY_PATH"` on the client. For RoboTwin, use `--benchmark robotwin --port 5694` and export `POLICY_PATH` on the client.

```bash
export POLICY_PATH="$PWD/results/wam_libero/checkpoints/steps_1000_pytorch_model.pt"
python -m deployment.model_server.server_policy --wam_checkpoint "$POLICY_PATH" --benchmark libero --port 5697
```

## Acknowledgments and licenses

DAWN builds on [starVLA](https://github.com/starVLA/starVLA), the LogosVLA RobotLTX implementation, [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [LTX-Video](https://github.com/Lightricks/LTX-Video). The feature editor adapts [InstructPix2Pix](https://github.com/timothybrooks/instruct-pix2pix) by Tim Brooks, Aleksander Holynski and Alexei A. Efros, *InstructPix2Pix: Learning to Follow Image Editing Instructions*, CVPR 2023. Only its U-Net dependencies and configuration are included. See the [InstructPix2Pix license](third_party/instruct-pix2pix/LICENSE) and [Stable Diffusion license](third_party/instruct-pix2pix/stable_diffusion/LICENSE).

Keep the [source license](LICENSE) and the notices in individual files. The [Apache License 2.0](docs/Apache-2.0.txt) and [LTXV license](docs/LTX-Video-Open-Weights-License-0.X.txt) are included for reference. Read the [model card](docs/model-card.md) and [weight notices](docs/weight-notices.md) for the scope and conditions of the model files. Upstream code, models and simulators retain their respective terms. Please cite the original works when using their components.

## Citation

```bibtex
@misc{li2026worldsteachactionsexecute,
  title={Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation},
  author={Yajie Li and Bozhou Zhang and Chun Gu and Xiaofei Wei and Nan Song and Xiatian Zhu and Li Zhang},
  year={2026},
  eprint={2612.23828},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.23828},
}
```
