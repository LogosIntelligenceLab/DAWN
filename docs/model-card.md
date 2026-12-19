---
tags:
- robotics
- manipulation
- vision-language-action
- video-generation
language:
- en
license: other
---

# DAWN simulation policies and RobotLTX

Yajie Li<sup>∗</sup>, [Bozhou Zhang](https://zbozhou.github.io/)<sup>∗</sup>, Chun Gu, Xiaofei Wei, Nan Song, Xiatian Zhu and Li Zhang

<sup>∗</sup> Yajie Li and Bozhou Zhang contributed equally and are co-first authors.

[Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation](https://arxiv.org/abs/2612.23828) · [Code and instructions](https://github.com/LogosIntelligenceLab/DAWN/tree/main) · [Project and videos](https://logosintelligencelab.github.io/DAWN/)

## Choosing a checkpoint

| File | Intended use |
|---|---|
| `policies/libero/checkpoints/DAWN-LIBERO-50K.pt` | Fine-tuned Qwen3-VL policy with an 8 × 7 action head. Use the same policy for zero-shot LIBERO-Plus. |
| `policies/robotwin/checkpoints/DAWN-RoboTwin-60K.pt` | Joint 50-task policy with a 50 × 14 action head. Keep state conditioning enabled. |
| `models/RobotLTX/RobotLTX-Video.pt` | Robot-adapted multi-view video transformer for DAWN teacher features, video adaptation and WAM initialization. |
| `models/RobotLTX/RobotLTX-WAM.pt` | Standalone state-free world action model for simulation fine-tuning. Includes the video backbone, Q-Former and action head. |

Preserve both `config.yaml` and `dataset_statistics.json` under each policy directory. Never exchange the normalization statistics. The WAM export omits 410 unchanged T5 and VAE tensors. The loader restores these from the pinned upstream components. The reconstructed tensors were checked against the original full checkpoint. The WAM needs task-specific fine-tuning and normalization before rollout.

## Loading

In a Linux environment with Python 3.10, clone the code and fetch the policy you need. The downloader defaults to `zbzzbz/DAWN` and verifies SHA-256 checksums.

```bash
git clone --branch main --single-branch https://github.com/LogosIntelligenceLab/DAWN.git
cd DAWN
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export DAWN_ASSETS="$PWD/assets"
export DAWN_ATTN=sdpa
python -m pip install -r requirements.txt
python scripts/assets.py libero --fetch
python load_policy.py libero
```

Use `robotwin` in both commands for RoboTwin. For DAWN training use `python scripts/assets.py train --fetch`. For standalone adaptation use `python scripts/assets.py wam --fetch` and follow the WAM instructions in the source README. For an offline check of the four model files and four policy metadata files run `python scripts/assets.py release`. With the complete model repository downloaded, run `sha256sum -c SHA256SUMS` inside it.

The downloader uses [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) for the policy, [LTX-Video](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) for the text encoder, tokenizer and VAE, and the [InstructPix2Pix](https://github.com/timothybrooks/instruct-pix2pix) editor for DAWN training. Obtain these components directly from their maintainers. Only load trusted PyTorch checkpoints.

## Scope

Use DAWN-LIBERO-50K with both LIBERO and LIBERO-Plus. For RoboTwin, use the state-conditioned policy and the supplied client to reorder and normalize joint positions and grippers. RobotLTX-Video and RobotLTX-WAM are separate models for teacher features and world action modeling, respectively. This release covers simulation.

## Attribution and terms

The DAWN policies adapt Qwen3-VL with action prediction and feature distillation. RobotLTX adapts the LTX video transformer for robot observations and the WAM adds an action decoder. These modifications were made by the DAWN project. See the accompanying notices and upstream license copies. The code repository's source license does not grant blanket rights to model files. Retain upstream notices when redistributing. Cite the paper and the upstream models used in your work.
