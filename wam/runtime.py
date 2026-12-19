"""RobotLTX model construction and LeRobot v2.1 simulation adapter."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def build(kind, checkpoint=None):
    from .LTXQformerFM import LTXQformerFM
    from .LTXVideo import LTXVideo

    cfg = OmegaConf.load(ROOT / "configs/wam.yaml")
    models = Path(os.environ["DAWN_ASSETS"]) / "models"
    v = cfg.framework.video_model
    v.pretrained_model_name_or_path = str(models / "LTX-Video")
    v.diffusion_model.model_path = str(models / "RobotLTX/RobotLTX-Video.pt")
    model = {"wam": LTXQformerFM, "video": LTXVideo}[kind](cfg)
    if checkpoint:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        # Public WAM files omit only the two frozen upstream modules.
        frozen = ("video_text_encoder.", "video_vae.")
        if kind == "wam" and not any(k.startswith(frozen) for k in weights):
            weights.update({k: t for k, t in model.state_dict().items() if k.startswith(frozen)})
        model.load_state_dict(weights, strict=True)
    return model


def dataset(benchmark, root, tasks="all", kind="wam"):
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    cfg = OmegaConf.load(ROOT / "configs" / f"{benchmark}.yaml").datasets.vla_data
    cfg.data_root_dir = str(root)
    if benchmark == "robotwin":
        cfg.task_names = tasks
    if kind != "dawn":
        cfg.include_state = False
    ds = get_vla_dataset(cfg)
    if kind != "dawn":
        for sub in ds.datasets:
            for key in sub.modality_keys["video"]:
                sub.delta_indices[key] = np.arange(25)
            for key in sub.modality_keys["action"]:
                sub.delta_indices[key] = np.arange(16)
    return ds


def clip_example(ds, index, kind):
    sub, episode, start = ds.sample_step(index)
    raw = sub.get_step_data(episode, start)
    data = sub.transforms(raw)
    sample = sub._pack_sample(data)
    keys = sorted(sub.modality_keys["video"], key=lambda k: "wrist" in k)
    clips = []
    for k in keys:
        frames = torch.as_tensor(np.asarray(raw[k]).copy()).permute(0, 3, 1, 2)
        if len(frames) != 25:
            raise ValueError("Expected one observation and 24 future frames")
        x = F.interpolate(frames.float(), (256, 256), mode="bilinear", align_corners=False)
        clips.append(x.round().byte().transpose(0, 1))
    fps = float(json.loads((sub.dataset_path / "meta/info.json").read_text())["fps"])
    if kind == "video":
        return dict(image=torch.stack(clips, 1), prompt=sample["lang"], fps=fps,
                    view_mask=torch.ones(len(keys)))
    act = torch.as_tensor(sample["action"], dtype=torch.float32)
    if act.shape not in ((16, 7), (16, 14)):
        raise ValueError(f"Unexpected action shape {act.shape}")
    pad = 100 - act.shape[1]
    return dict(image=clips, lang=sample["lang"], fps=fps, view_mask=[1] * len(keys),
                actions=F.pad(act, (0, pad)), action_mask=F.pad(torch.ones_like(act, dtype=torch.bool), (0, pad)),
                data_id=0)


@torch.inference_mode()
def predict(model, examples, benchmark):
    images = []
    for example in examples:
        views = []
        for image in example["image"]:
            x = torch.as_tensor(np.array(image, copy=True)).permute(2, 0, 1)
            x = F.interpolate(x[None].float(), (256, 256), mode="bilinear", align_corners=False)
            views.append(x[0].round().byte())
        images.append(views)
    width = {"libero": 7, "robotwin": 14}[benchmark]
    pred = model.predict_action(batch_images=images, instructions=[s["lang"] for s in examples],
                                view_mask=[[1] * len(x) for x in images],
                                fps=[s.get("fps", 30 if benchmark == "robotwin" else 20) for s in examples],
                                data_id=[0] * len(images))
    return {"normalized_actions": pred["normalized_actions"][:, :, :width]}
