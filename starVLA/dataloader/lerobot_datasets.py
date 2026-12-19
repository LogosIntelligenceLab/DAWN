# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].

from pathlib import Path
from typing import Sequence
from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from starVLA.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag

def collate_fn(batch):
    return batch


def _normalize_task_names(task_names) -> list[str] | None:
    if task_names is None:
        return None

    if isinstance(task_names, str):
        normalized = [task.strip() for task in task_names.split(",") if task.strip()]
        return normalized or None

    normalized = []
    for item in task_names:
        if item is None:
            continue
        if isinstance(item, str):
            normalized.extend(task.strip() for task in item.split(",") if task.strip())
        else:
            normalized.append(str(item).strip())

    normalized = [task for task in normalized if task]
    return normalized or None


def _build_task_mixture_spec(data_root_dir: Path, data_cfg) -> list[tuple[str, float, str]] | None:
    task_names = _normalize_task_names(data_cfg.get("task_names"))
    if not task_names:
        return None

    if len(task_names) == 1 and task_names[0].lower() == "all":
        task_names = sorted(
            path.name
            for path in data_root_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".") and (path / "meta").exists() and (path / "data").exists()
        )

    if not task_names:
        raise ValueError(f"No valid tasks found under data root: {data_root_dir}")

    missing_tasks = [task_name for task_name in task_names if not (data_root_dir / task_name).is_dir()]
    if missing_tasks:
        raise FileNotFoundError(
            f"Tasks not found under `{data_root_dir}`: {missing_tasks}. "
            "Please check `datasets.vla_data.task_names`."
        )

    task_robot_type = data_cfg.get("task_robot_type", data_cfg.get("robot_type", "robotwin50"))
    return [(task_name, 1.0, task_robot_type) for task_name in task_names]

def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    
    video_backend = data_cfg.get("video_backend", "decord") if data_cfg else "torchvision_av"
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = Path(data_cfg.data_root_dir)
    data_mix = data_cfg.get("data_mix")
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    mixture_spec = _build_task_mixture_spec(data_root_dir, data_cfg)
    if mixture_spec is None:
        if not data_mix:
            raise ValueError("`datasets.vla_data.data_mix` is required when `task_names` is not provided.")
        mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        dataset_mixture.append(
            (
                make_LeRobotSingleDataset(
                    data_root_dir,
                    d_name,
                    robot_type,
                    delete_pause_frame=delete_pause_frame,
                    data_cfg=data_cfg,
                ),
                d_weight,
            )
        )

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )
