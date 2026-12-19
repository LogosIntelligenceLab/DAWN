"""One local training update on a real demonstration, or one policy prediction."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from load_policy import POLICIES
from starVLA.model.framework.base_framework import baseframework
from wam.runtime import build, clip_example, dataset, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=POLICIES)
    parser.add_argument("--model", choices=("dawn", "wam", "video"), default="dawn")
    parser.add_argument("--mode", choices=("update", "predict"), default="update")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    b = args.benchmark
    torch.manual_seed(42)
    np.random.seed(42)
    filename, window, width = POLICIES[b]
    ds = dataset(b, os.environ["DAWN_DATA"], args.tasks, args.model)
    if args.model == "dawn":
        path = args.checkpoint or Path(os.environ["DAWN_ASSETS"]) / "policies" / b / "checkpoints" / filename
        x = ds[0]
        if b == "robotwin" and "state" not in x:
            raise ValueError("The DAWN RoboTwin export requires proprioception.")
        model = baseframework.from_pretrained(str(path), policy_only=args.mode == "predict")
        if args.mode == "predict":
            assert not hasattr(model, "diffusion_model")
        else:
            assert model.teacher_loss_enabled
            assert not any(p.requires_grad for p in model.diffusion_model.parameters())
            model.qwen_vl_interface.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        x = clip_example(ds, 0, args.model) if args.mode == "update" else ds[0]
        model = build(args.model, args.checkpoint)
        window = 16
    model = model.to(device=args.device, dtype=torch.bfloat16)
    if args.device == "cpu" and args.model == "dawn" and args.mode == "update":
        model.image_edit_model.float()
    if args.mode == "predict":
        if args.model == "video":
            raise ValueError("Use WAM for action prediction")
        model.eval()
        out = model.predict_action([x]) if args.model == "dawn" else predict(model, [x], b)
        actions = out["normalized_actions"]
        assert actions.shape == (1, window, width) and np.isfinite(actions).all()
        print("PASS", b, args.model, "prediction", actions.shape, actions.dtype)
        return
    model.train()
    for name in ("video_vae", "video_text_encoder"):
        getattr(model, name).eval()
    if args.model == "dawn":
        model.diffusion_model.eval()
    else:
        model.diffusion_model.enable_gradient_checkpointing()
    # A memory-bounded gradient check. This is not the paper's optimizer schedule.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=1e-4, foreach=False)
    with torch.autocast(args.device, dtype=torch.bfloat16):
        metrics = model([x])
        loss = metrics["video_loss" if args.model == "video" else "action_loss"]
    assert torch.isfinite(loss) and loss.item() > 0
    if args.model == "dawn":
        assert torch.isfinite(metrics["image_edit_loss"]) and metrics["image_edit_loss"].item() > 0
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    assert norm.item() > 0
    groups = {"dawn": ("qwen_vl_interface", "action_model", "image_edit_model"),
              "wam": ("diffusion_model", "layer_qformer", "action_model"),
              "video": ("diffusion_model",)}[args.model]
    probes = {}
    for group in groups:
        weights = [p for p in getattr(model, group).parameters() if p.grad is not None]
        assert weights, group
        grad = torch.stack([p.grad.detach().abs().max() for p in weights])
        i = int(grad.argmax())
        assert grad[i].item() > 0, group
        probes[group] = (weights[i], weights[i].detach().clone())
    optimizer.step()
    changed = [g for g, (p, before) in probes.items() if not torch.equal(p, before)]
    assert changed, "No measurable parameter update"
    print("PASS", b, args.model, "one update", float(loss), "grad_norm", float(norm),
          "nonzero gradients", groups, "changed probes", changed,
          "peak_GiB", round(torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else 0, 2))


if __name__ == "__main__":
    main()
