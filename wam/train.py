"""Single-device simulation fine-tuning for the RobotLTX video or action model."""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from .runtime import ROOT, build, clip_example, dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("libero", "robotwin"))
    parser.add_argument("--model", choices=("wam", "video"), default="wam")
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--checkpoint", type=Path, help="Public WAM checkpoint or a full state dict for the selected architecture")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Seed the sampler, dropout and flow noise")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and lr must be positive")
    if args.model == "wam" and not args.checkpoint:
        parser.error("Supply the state-free LTXQformerFM checkpoint via --checkpoint")
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    print(f"benchmark={args.benchmark} model={args.model} seed={args.seed}", flush=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    ds = dataset(args.benchmark, os.environ["DAWN_DATA"], args.tasks, args.model)
    cfg = OmegaConf.load(ROOT / "configs/wam.yaml")
    cfg.framework.name = args.model
    cfg.benchmark = args.benchmark
    cfg.seed = args.seed
    cfg.framework.action_model.future_action_window_size = cfg.framework.action_model.action_horizon - 1
    OmegaConf.save(cfg, out / "config.yaml")
    ds.save_dataset_statistics(out / "dataset_statistics.json")
    model = build(args.model, args.checkpoint).to(device=args.device, dtype=torch.bfloat16).train()
    model.video_vae.eval()
    model.video_text_encoder.eval()
    model.diffusion_model.enable_gradient_checkpointing()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, foreach=False)
    key = "action_loss" if args.model == "wam" else "video_loss"
    for step in range(args.steps):
        index = step % len(ds)
        sample = clip_example(ds, index, args.model)
        if "actions" in sample and not torch.isfinite(sample["actions"]).all():
            raise FloatingPointError(f"Non-finite target at index {index}, seed={args.seed}")
        batch = [sample]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16):
            metrics = model(batch)
            loss = metrics[key]
        if not torch.isfinite(loss):
            details = {k: float(v) for k, v in metrics.items()}
            raise FloatingPointError(f"Non-finite loss at step {step}, seed={args.seed}, metrics={details}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"step={step + 1} loss={loss.item():.6f} grad_norm={norm.item():.4f}", flush=True)
    if any(not torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Refusing to save non-finite model parameters")
    path = out / "checkpoints" / f"steps_{args.steps}_pytorch_model.pt"
    torch.save(model.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
