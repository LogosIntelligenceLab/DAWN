# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import (
    RESUME_STATE_MARKER,
    TrainerUtils,
    build_param_lr_groups,
    normalize_dotlist_args,
)

if os.environ.get("DAWN_CPU") == "1":
    accelerator = Accelerator(cpu=True, mixed_precision="bf16")
else:
    accelerator = Accelerator(deepspeed_plugin=DeepSpeedPlugin())
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    task_names = cfg.datasets.vla_data.get("task_names")
    include_state = cfg.datasets.vla_data.get("include_state", False)
    cfg.datasets.vla_data.include_state = include_state
    logger.info(f"VLA Dataset include_state={include_state}")
    if task_names:
        logger.info(f"Creating VLA Dataset with Tasks `{task_names}`")
    else:
        logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    accelerator.wait_for_everyone()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.resume_from_checkpoint = None
        self.resume_requires_state_load = False
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader, self.lr_scheduler = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
            self.lr_scheduler,
        )

        if self.resume_requires_state_load and self.resume_from_checkpoint:
            self._load_checkpoint(self.resume_from_checkpoint)

        self._init_wandb()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-train",
            )

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint
        self.resume_requires_state_load = False

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.resume_requires_state_load = os.path.isdir(self.resume_from_checkpoint)
                if self.resume_requires_state_load:
                    fallback_checkpoint = self._get_weight_checkpoint_for_resume_state(self.resume_from_checkpoint)
                    if not self._resume_state_has_full_state_dict(self.resume_from_checkpoint) and fallback_checkpoint:
                        self.resume_from_checkpoint = fallback_checkpoint
                        self.resume_requires_state_load = False
                        self.model = self.load_pretrained_backbones(
                            self.model, self.resume_from_checkpoint, reload_modules=None
                        )
                        logger.warning(
                            f"Resume state {resume_from_checkpoint} was created before full-state saving was fixed. "
                            f"Falling back to weight-only checkpoint: {self.resume_from_checkpoint}, "
                            f"steps: {self.completed_steps}. Optimizer and scheduler states will restart."
                        )
                        return

                    logger.info(
                        f"Resuming training from full state checkpoint: {self.resume_from_checkpoint}, "
                        f"steps: {self.completed_steps}"
                    )
                    return

                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.warning(
                    f"Falling back to weight-only resume from checkpoint: {self.resume_from_checkpoint}, "
                    f"steps: {self.completed_steps}. Optimizer and scheduler states will restart."
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.resume_requires_state_load:
            return
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        try:
            self.accelerator.load_state(checkpoint_path)
            self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")
        except Exception as exc:
            fallback_checkpoint = self._get_weight_checkpoint_for_resume_state(checkpoint_path)
            if not fallback_checkpoint:
                raise

            logger.warning(
                f"Full resume state checkpoint failed to load from {checkpoint_path}: {exc}. "
                f"Falling back to weight-only checkpoint {fallback_checkpoint}. "
                "Optimizer and scheduler states will restart."
            )
            model_to_load = self.accelerator.unwrap_model(self.model)
            self.load_pretrained_backbones(model_to_load, fallback_checkpoint, reload_modules=None)
            self._advance_lr_scheduler_for_weight_only_resume()
            self.accelerator.print(f"Resumed weights from checkpoint: {fallback_checkpoint}")

    def _get_weight_checkpoint_for_resume_state(self, checkpoint_path):
        if not os.path.isdir(checkpoint_path):
            return None
        match = re.search(r"steps_(\d+)$", os.path.basename(checkpoint_path))
        if not match:
            return None
        checkpoint_prefix = os.path.join(os.path.dirname(checkpoint_path), f"steps_{match.group(1)}")
        for suffix in ("_pytorch_model.pt", "_model.safetensors"):
            weight_checkpoint = checkpoint_prefix + suffix
            if os.path.isfile(weight_checkpoint):
                return weight_checkpoint
        return None

    def _resume_state_has_full_state_dict(self, checkpoint_path):
        marker_path = os.path.join(checkpoint_path, RESUME_STATE_MARKER)
        try:
            with open(marker_path, "r") as f:
                marker_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        return bool(marker_data.get("full_state_dict", False))

    def _advance_lr_scheduler_for_weight_only_resume(self):
        if self.completed_steps <= 0:
            return
        logger.info(f"Adjusting LR scheduler after weight-only resume from step {self.completed_steps}")
        for _ in range(self.completed_steps):
            self.lr_scheduler.step()
        logger.info(
            f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
        )

    def _get_inference_state_dict(self):
        state_dict = self.accelerator.get_state_dict(self.model)
        model_to_save = self.accelerator.unwrap_model(self.model)
        filter_fn = getattr(model_to_save, "_filter_state_dict_for_export", None)
        if callable(filter_fn):
            return filter_fn(state_dict)
        return state_dict

    def _save_checkpoint(self):
        """Save current training state."""
        checkpoint_prefix = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
        tmp_resume_checkpoint_path = checkpoint_prefix + ".tmp"

        if self.accelerator.is_main_process and os.path.exists(tmp_resume_checkpoint_path):
            shutil.rmtree(tmp_resume_checkpoint_path, ignore_errors=True)
        self.accelerator.wait_for_everyone()

        model_to_save = self.accelerator.unwrap_model(self.model)
        set_full_state_dict = getattr(model_to_save, "set_full_state_dict_for_checkpoint", None)
        if callable(set_full_state_dict):
            set_full_state_dict(True)
        try:
            self.accelerator.save_state(tmp_resume_checkpoint_path)
            self.accelerator.wait_for_everyone()
        finally:
            if callable(set_full_state_dict):
                set_full_state_dict(False)

        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = checkpoint_prefix

            resume_marker_path = os.path.join(tmp_resume_checkpoint_path, RESUME_STATE_MARKER)
            with open(resume_marker_path, "w") as f:
                json.dump({"steps": self.completed_steps, "full_state_dict": True}, f)
            if os.path.exists(checkpoint_path):
                shutil.rmtree(checkpoint_path, ignore_errors=True)
            os.rename(tmp_resume_checkpoint_path, checkpoint_path)

            state_dict = self._get_inference_state_dict()
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            self._cleanup_old_resume_states(keep_step=self.completed_steps)

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "accessed_config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _cleanup_old_resume_states(self, keep_step: int):
        """Keep only the latest full resume state; older steps retain inference weights only."""
        for checkpoint_name in os.listdir(self.checkpoint_dir):
            checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)

            tmp_match = re.match(r"steps_(\d+)\.tmp$", checkpoint_name)
            if tmp_match and os.path.isdir(checkpoint_path):
                shutil.rmtree(checkpoint_path, ignore_errors=True)
                continue

            resume_match = re.match(r"steps_(\d+)$", checkpoint_name)
            if not resume_match or not os.path.isdir(checkpoint_path):
                continue

            checkpoint_step = int(resume_match.group(1))
            if checkpoint_step == keep_step:
                continue

            shutil.rmtree(checkpoint_path, ignore_errors=True)

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and self.accelerator.is_main_process:
            metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            wandb.log(metrics, step=self.completed_steps)
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            step_metrics["data_time"] = t_end_data - t_start_data
            step_metrics["model_time"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)

            if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """Run simple action-eval on current batch and attach score to metrics."""
        examples = self._get_next_batch()
        actions = [example["action"] for example in examples]
        output_dict = self.accelerator.unwrap_model(self.model).predict_action(examples=examples)

        if self.accelerator.is_main_process:
            normalized_actions = np.asarray(output_dict["normalized_actions"])
            actions = np.array(actions)
            if normalized_actions.ndim != actions.ndim:
                raise ValueError(
                    f"Action eval rank mismatch: predicted shape={normalized_actions.shape}, "
                    f"ground truth shape={actions.shape}"
                )
            if actions.shape[0] != normalized_actions.shape[0] or actions.shape[-1] != normalized_actions.shape[-1]:
                raise ValueError(
                    f"Action eval batch/action_dim mismatch: predicted shape={normalized_actions.shape}, "
                    f"ground truth shape={actions.shape}"
                )
            pred_horizon = normalized_actions.shape[1]
            if actions.shape[1] < pred_horizon:
                raise ValueError(
                    f"Action eval ground truth horizon {actions.shape[1]} is shorter than predicted horizon {pred_horizon}."
                )
            target_actions = actions[:, -pred_horizon:, :]
            num_pots = np.prod(target_actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, target_actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        accelerator.wait_for_everyone()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            with torch.autocast(self.accelerator.device.type, dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss

            if not torch.isfinite(total_loss):
                raise FloatingPointError("Non-finite DAWN loss")
            self.accelerator.backward(total_loss)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            self.lr_scheduler.step()

        return {
            "total_loss": action_loss.item(),
            "image_edit_loss": float(output_dict["image_edit_loss"]),
        }

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self._get_inference_state_dict()
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process:
            wandb.finish()

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("Initializing DAWN")

    if accelerator.is_main_process:
        OmegaConf.save(cfg, setup_directories(cfg) / "config.yaml")
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    if accelerator.device.type == "cpu":
        vla.to(dtype=torch.bfloat16)
        vla.image_edit_model.float()
    if os.environ.get("DAWN_GRAD_CHECKPOINTING", "0") == "1":
        vla.qwen_vl_interface.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("DAWN training finished")
    accelerator.wait_for_everyone()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        required=True,
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    main(cfg)
