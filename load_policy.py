"""Verify the released DAWN policies without connecting to a simulator."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = {"robotwin": ("DAWN-RoboTwin-60K.pt", 50, 14), "libero": ("DAWN-LIBERO-50K.pt", 8, 7)}


def load_policy(benchmark):
    assets = Path(os.environ.setdefault("DAWN_ASSETS", str(ROOT.parent / "assets"))).resolve()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("DAWN_ATTN", "sdpa")
    from starVLA.model.framework.base_framework import baseframework

    filename, window, dim = POLICIES[benchmark]
    path = assets / "policies" / benchmark / "checkpoints" / filename
    model = baseframework.from_pretrained(str(path)).eval()
    if model.chunk_len != window or model.action_model.action_dim != dim or not model.norm_stats:
        raise ValueError(f"Policy metadata mismatch for {benchmark}")
    print(f"Verified {filename}: {window} x {dim}, stats {list(model.norm_stats)}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=POLICIES)
    load_policy(parser.parse_args().benchmark)
