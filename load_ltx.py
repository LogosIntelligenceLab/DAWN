"""Load the multiview teacher with the DAWN configuration."""
import os
from pathlib import Path
from omegaconf import OmegaConf
from starVLA.model.modules.video_model import get_diffusion_model


def load_teacher():
    root = Path(__file__).resolve().parent
    models = Path(os.environ.get("DAWN_ASSETS", root.parent / "assets")) / "models"
    cfg = OmegaConf.load(root / "configs/robotwin.yaml").framework.video_model
    cfg.diffusion_model.model_path = str(models / "RobotLTX/RobotLTX-Video.pt")
    cfg.pretrained_model_name_or_path = str(models / "LTX-Video")
    return get_diffusion_model(cfg).eval().requires_grad_(False)


if __name__ == "__main__":
    print("LTX parameters:", sum(p.numel() for p in load_teacher().parameters()))
