# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025].
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""DAWN: Decoupled World-to-Action Distillation for Robot Manipulation."""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_ltx import AutoencoderKLLTXVideo
from einops import rearrange
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import functional as _F
from transformers import T5EncoderModel, T5Tokenizer

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import add_discretized_state_to_instruction
from starVLA.model.modules.action_model.MLP_ActionHeader import get_action_model
from starVLA.model.modules.image_model import InstructPix2PixFeatureEditor
from starVLA.model.modules.video_model.transformer_ltx_multiview import get_diffusion_model
from starVLA.model.modules.video_model.utils import get_text_conditions, gen_noise_from_condition_frame_latent
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.training.trainer_utils.trainer_tools import resize_images

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100


@FRAMEWORK_REGISTRY.register("DAWN")
class DAWN(baseframework):
    """
    DAWN action policy and training-only world-model distillation.

    The teacher modules are used only during training. Runtime data formatting,
    `predict_action(examples)`, and optional state-to-instruction support follow
    the starVLA framework.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        self.config.framework.action_model.action_hidden_dim = self.qwen_vl_interface.model.config.hidden_size
        self.config.framework.action_model.diffusion_model_cfg.only_self_attention = False

        self.action_model = get_action_model(config=self.config)
        self.future_action_window_size = self.config.framework.action_model.future_action_window_size
        self.past_action_window_size = self.config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size
        self.action_horizon = self.chunk_len

        self.image_size = self.config.datasets.vla_data.image_size
        self.action_token = "🔍"
        self.action_token_id = self.qwen_vl_interface.processor.tokenizer(
            self.action_token, add_special_tokens=False
        )["input_ids"][0]
        self.l1_loss = nn.L1Loss()

        # Exported policies contain only Qwen and the action head.
        if kwargs.get("policy_only", False):
            self.teacher_loss_enabled = False
            self.save_image_edit_model = False
            self._save_full_state_dict_for_checkpoint = False
            return

        self.video_config = self.config.framework.video_model
        ltx_image_size = getattr(self.video_config, "ltx_image_size", self.image_size)
        if ltx_image_size is not None:
            if isinstance(ltx_image_size, int):
                ltx_image_size = (ltx_image_size, ltx_image_size)
            self.ltx_image_size = tuple(ltx_image_size)
            self.ltx_pixel_transforms = transforms.Compose(
                [
                    transforms.Resize(min(self.ltx_image_size)),
                    transforms.CenterCrop(self.ltx_image_size),
                ]
            )
        else:
            self.ltx_image_size = None
            self.ltx_pixel_transforms = None

        self.num_frames = self.video_config.num_frames
        self.video_tokenizer = T5Tokenizer.from_pretrained(
            self.video_config.pretrained_model_name_or_path,
            subfolder="tokenizer",
        )
        self.video_text_encoder = T5EncoderModel.from_pretrained(
            self.video_config.pretrained_model_name_or_path,
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
        ).eval()
        self.text_uncond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt="")
        self.register_buffer("uncond_prompt_embeds", self.text_uncond["prompt_embeds"], persistent=False)
        self.register_buffer(
            "uncond_prompt_attention_mask",
            self.text_uncond["prompt_attention_mask"],
            persistent=False,
        )
        self.video_vae = AutoencoderKLLTXVideo.from_pretrained(
            self.video_config.pretrained_model_name_or_path,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
        ).eval()
        self.vae_spatial_compression_ratio = self.video_vae.spatial_compression_ratio
        self.vae_temporal_compression_ratio = self.video_vae.temporal_compression_ratio
        self.diffusion_model = get_diffusion_model(config=self.video_config).to(torch.bfloat16)
        for module in (self.video_text_encoder, self.video_vae, self.diffusion_model):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

        self.scheduler = FlowMatchEulerDiscreteScheduler(**self.video_config.scheduler)
        self.register_buffer("scheduler_sigmas", self.scheduler.sigmas.clone().to(torch.bfloat16), persistent=False)
        self.enable_prompt_cache = bool(getattr(self.config.framework, "enable_prompt_cache", True))
        self._cached_prompt_key = None
        self._cached_text_cond = None
        self._cached_view_mask_key = None
        self._cached_view_mask = None
        self._cached_fps_key = None
        self._cached_fps = None

        image_edit_cfg = getattr(self.config.framework, "image_model", None)
        self.image_edit_trainable = bool(getattr(image_edit_cfg, "trainable", True)) if image_edit_cfg is not None else True
        self.image_edit_loss_weight = (
            float(getattr(image_edit_cfg, "loss_weight", 1.0)) if image_edit_cfg is not None else 1.0
        )
        self.teacher_loss_enabled = self.image_edit_loss_weight != 0.0
        self.save_image_edit_model = (
            bool(
                getattr(
                    image_edit_cfg,
                    "save_weights",
                    self.image_edit_trainable or bool(getattr(image_edit_cfg, "use_lora", False)),
                )
            )
            if image_edit_cfg is not None
            else self.image_edit_trainable
        )
        self.image_edit_model = InstructPix2PixFeatureEditor(
            edit_timestep=int(getattr(image_edit_cfg, "edit_timestep", 500)) if image_edit_cfg is not None else 500,
            text_cfg_scale=float(getattr(image_edit_cfg, "text_cfg_scale", 7.5)) if image_edit_cfg is not None else 7.5,
            image_cfg_scale=float(getattr(image_edit_cfg, "image_cfg_scale", 1.5)) if image_edit_cfg is not None else 1.5,
            output_blend=float(getattr(image_edit_cfg, "output_blend", 0.7)) if image_edit_cfg is not None else 0.7,
            chunk_size=int(getattr(image_edit_cfg, "chunk_size", 8)) if image_edit_cfg is not None else 8,
            action_query_dim=int(self.config.framework.action_model.action_hidden_dim),
            trainable=self.image_edit_trainable,
            use_lora=bool(getattr(image_edit_cfg, "use_lora", False)) if image_edit_cfg is not None else False,
            lora_rank=int(getattr(image_edit_cfg, "lora_rank", 8)) if image_edit_cfg is not None else 8,
            lora_alpha=float(getattr(image_edit_cfg, "lora_alpha", 16.0)) if image_edit_cfg is not None else 16.0,
            lora_dropout=float(getattr(image_edit_cfg, "lora_dropout", 0.05))
            if image_edit_cfg is not None
            else 0.05,
            lora_preset=getattr(image_edit_cfg, "lora_preset", None) if image_edit_cfg is not None else None,
            lora_target_modules=getattr(image_edit_cfg, "lora_target_modules", None)
            if image_edit_cfg is not None
            else None,
        )
        if not self.teacher_loss_enabled:
            for parameter in self.image_edit_model.parameters():
                parameter.requires_grad = False
        self.latest_edited_condition_features = None
        self._save_full_state_dict_for_checkpoint = False

    def train(self, mode=True):
        super().train(mode)
        if self.teacher_loss_enabled:
            for module in (self.video_vae, self.video_text_encoder, self.diffusion_model):
                module.eval()
        return self

    @staticmethod
    def _clean_state_dict_key(key: str) -> str:
        clean_key = key.replace("._orig_mod.", ".")
        if clean_key.startswith("_orig_mod."):
            clean_key = clean_key[len("_orig_mod.") :]
        return clean_key

    def _filter_state_dict_for_export(self, state_dict):
        skip_prefixes = ["video_text_encoder.", "video_vae.", "diffusion_model."]
        if not self.save_image_edit_model:
            skip_prefixes.append("image_edit_model.")
        skip_prefixes = tuple(skip_prefixes)
        filtered_state_dict = {}
        for key, value in state_dict.items():
            clean_key = self._clean_state_dict_key(key)
            if clean_key.startswith(skip_prefixes):
                continue
            if (
                self.save_image_edit_model
                and clean_key.startswith("image_edit_model.unet.")
                and getattr(self.image_edit_model, "save_lora_only", False)
            ):
                image_edit_subkey = clean_key[len("image_edit_model.unet.") :]
                if not self.image_edit_model.should_save_parameter(image_edit_subkey):
                    continue
            filtered_state_dict[key] = value
        return filtered_state_dict

    def get_ignored_missing_keys_on_load(self, missing_keys: List[str]) -> List[str]:
        skip_prefixes = ["video_text_encoder.", "video_vae.", "diffusion_model."]
        if not self.save_image_edit_model:
            skip_prefixes.append("image_edit_model.")
        skip_prefixes = tuple(skip_prefixes)
        ignored_missing_keys = []
        for key in missing_keys:
            clean_key = self._clean_state_dict_key(key)
            if clean_key.startswith(skip_prefixes):
                ignored_missing_keys.append(key)
                continue
            if (
                self.save_image_edit_model
                and clean_key.startswith("image_edit_model.unet.")
                and getattr(self.image_edit_model, "save_lora_only", False)
            ):
                image_edit_subkey = clean_key[len("image_edit_model.unet.") :]
                if not self.image_edit_model.should_save_parameter(image_edit_subkey):
                    ignored_missing_keys.append(key)
        return ignored_missing_keys

    def set_full_state_dict_for_checkpoint(self, enabled: bool) -> None:
        self._save_full_state_dict_for_checkpoint = bool(enabled)

    def get_export_state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        return self._filter_state_dict_for_export(state_dict)

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        if self._save_full_state_dict_for_checkpoint:
            return state_dict
        return self._filter_state_dict_for_export(state_dict)

    def _get_text_conditions_cached(self, prompt: List[str]):
        prompt_key = tuple(prompt)
        if self.enable_prompt_cache and self._cached_prompt_key == prompt_key and self._cached_text_cond is not None:
            return self._cached_text_cond
        text_cond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt=prompt)
        if self.enable_prompt_cache:
            self._cached_prompt_key = prompt_key
            self._cached_text_cond = text_cond
        return text_cond

    @staticmethod
    def _as_view_list(images):
        if isinstance(images, (list, tuple)):
            return list(images)
        return [images]

    def _image_to_tensor(self, image) -> torch.Tensor:
        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
            if self.image_size is not None:
                pil_image = _F.resize(pil_image, self.image_size)
            return _F.to_tensor(pil_image)

        if isinstance(image, np.ndarray):
            tensor = torch.from_numpy(image)
        elif torch.is_tensor(image):
            tensor = image.detach().cpu()
        else:
            raise TypeError(f"Unsupported image type for DAWN: {type(image)}")

        tensor = tensor.float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        elif tensor.ndim == 3:
            if tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            elif tensor.shape[0] == 4:
                tensor = tensor[:3]
            if self.image_size is not None:
                tensor = _F.resize(tensor, self.image_size, antialias=True)
        elif tensor.ndim == 4:
            if tensor.shape[0] in (1, 3, 4):
                pass
            elif tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(3, 0, 1, 2)
            elif tensor.shape[1] in (1, 3, 4):
                tensor = tensor.permute(1, 0, 2, 3)
            else:
                raise ValueError(f"Cannot infer channel axis for image tensor shape: {tuple(tensor.shape)}")
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1, 1)
            elif tensor.shape[0] == 4:
                tensor = tensor[:3]
            if self.image_size is not None:
                tensor = _F.resize(tensor, self.image_size, antialias=True)
        else:
            raise ValueError(f"Unsupported image tensor shape: {tuple(tensor.shape)}")

        if tensor.numel() > 0 and tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        return tensor.clamp(0.0, 1.0)

    def _prepare_ltx_image(self, image) -> torch.Tensor:
        if isinstance(image, Image.Image):
            tensor = _F.pil_to_tensor(image.convert("RGB"))
        elif isinstance(image, np.ndarray):
            tensor = torch.from_numpy(image)
        elif torch.is_tensor(image):
            tensor = image.detach().cpu()
        else:
            raise TypeError(f"Unsupported image type for LTXVideo input: {type(image)}")

        tensor = tensor.float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        elif tensor.ndim == 3:
            if tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            elif tensor.shape[0] == 4:
                tensor = tensor[:3]
        elif tensor.ndim == 4:
            if tensor.shape[0] in (1, 3, 4):
                pass
            elif tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(3, 0, 1, 2)
            elif tensor.shape[1] in (1, 3, 4):
                tensor = tensor.permute(1, 0, 2, 3)
            else:
                raise ValueError(f"Cannot infer channel axis for LTXVideo tensor shape: {tuple(tensor.shape)}")
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1, 1)
            elif tensor.shape[0] == 4:
                tensor = tensor[:3]
        else:
            raise ValueError(f"Unsupported LTXVideo image tensor shape: {tuple(tensor.shape)}")

        if tensor.numel() > 0 and tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        tensor = tensor.clamp(0.0, 1.0)
        if self.ltx_pixel_transforms is not None:
            tensor = self.ltx_pixel_transforms(tensor)
        return tensor

    def _prepare_ltx_video_images(self, examples: List[dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        batch_views = []
        for example in examples:
            view_tensors = []
            for image in self._as_view_list(example.get("ltx_image", example["image"])):
                tensor = self._prepare_ltx_image(image)
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(1)
                view_tensors.append(tensor)
            batch_views.append(torch.stack(view_tensors, dim=0))

        images = torch.stack(batch_views, dim=0)
        images = rearrange(images, "b v c t h w -> b c v t h w")
        return images.to(device=device, dtype=dtype)

    def _prepare_video_images(self, examples: List[dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        batch_views = []
        for example in examples:
            view_tensors = []
            for image in self._as_view_list(example["image"]):
                tensor = self._image_to_tensor(image)
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(1)
                view_tensors.append(tensor)
            batch_views.append(torch.stack(view_tensors, dim=0))

        images = torch.stack(batch_views, dim=0)
        images = rearrange(images, "b v c t h w -> b c v t h w")
        return images.to(device=device, dtype=dtype)

    def _prepare_qwen_images(self, images):
        qwen_images = []
        for image in self._as_view_list(images):
            if isinstance(image, Image.Image):
                qwen_images.append(image)
            elif isinstance(image, np.ndarray):
                if image.ndim == 3 and image.shape[-1] in (1, 3, 4):
                    qwen_images.append(to_pil_preserve(image))
                else:
                    tensor = self._image_to_tensor(image)
                    if tensor.ndim == 4:
                        tensor = tensor[:, 0]
                    qwen_images.append(_F.to_pil_image(tensor.clamp(0.0, 1.0)))
            elif torch.is_tensor(image):
                tensor = self._image_to_tensor(image)
                if tensor.ndim == 4:
                    tensor = tensor[:, 0]
                qwen_images.append(_F.to_pil_image(tensor.clamp(0.0, 1.0)))
            else:
                raise TypeError(f"Unsupported image type for Qwen-VL input: {type(image)}")
        return qwen_images

    def _prepare_view_mask(self, examples: List[dict], n_view: int, device: torch.device, dtype: torch.dtype):
        masks = []
        for example in examples:
            if "view_mask" in example:
                mask = torch.as_tensor(example["view_mask"], dtype=dtype, device=device)
            else:
                mask = torch.ones(n_view, dtype=dtype, device=device)
            if mask.numel() != n_view:
                raise ValueError(f"view_mask length {mask.numel()} does not match n_view={n_view}")
            masks.append(mask.reshape(n_view))
        return torch.stack(masks, dim=0).reshape(-1)

    def _prepare_fps(self, examples: List[dict], n_view: int, device: torch.device, dtype: torch.dtype):
        default_fps = float(getattr(self.video_config, "fps", 24))
        fps = torch.tensor(
            [float(example.get("fps", default_fps)) for example in examples],
            device=device,
            dtype=dtype,
        )
        return fps[:, None].repeat(1, n_view).reshape(-1)

    def _prepare_actions(self, examples: List[dict], device: torch.device, dtype: torch.dtype):
        action_tensors = []
        for example in examples:
            action = example.get("actions", example.get("action"))
            if action is None:
                raise KeyError("DAWN requires `action` or `actions` in each training example.")
            action_tensors.append(torch.as_tensor(action, dtype=dtype))
        return torch.stack(action_tensors, dim=0).to(device=device, dtype=dtype)

    def _prepare_condition_feature(
        self,
        condition_feature: torch.Tensor,
        n_view: int,
        latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        return rearrange(
            condition_feature,
            "(b v) (f h w) c -> b f (v h w c)",
            v=n_view,
            f=latent_frames,
            h=latent_height,
            w=latent_width,
        )

    def compile(self):
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch version.")

        mode = "default"
        fullgraph = False
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        self.action_model.model = torch.compile(
            self.action_model.model,
            mode=mode,
            fullgraph=fullgraph,
            dynamic=True,
        )

    def _forward_action_only(self, examples: List[dict]) -> Tuple:
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        instructions = add_discretized_state_to_instruction(instructions, state) if state is not None else instructions

        action_tokens = self.action_token * self.chunk_len
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", enabled=False):
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(
                last_hidden,
                input_ids,
                action_token_id=self.action_token_id,
            )
            pred_actions = self.action_model.predict_action(action_queries.to(self.action_model.model.fc1.weight.dtype))
            actions = torch.tensor(np.array(actions), device=pred_actions.device, dtype=pred_actions.dtype)
            actions_target = actions[:, -(self.future_action_window_size + 1) :, :]
            action_loss = self.l1_loss(pred_actions, actions_target)

        return {"action_loss": action_loss}

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        if not self.teacher_loss_enabled:
            return self._forward_action_only(examples)

        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        images = self._prepare_ltx_video_images(examples, device=device, dtype=dtype)
        batch_size, _, n_view, _, h, w = images.shape
        images = rearrange(images, "b c v t h w -> (b v) c t h w")
        images = images * 2.0 - 1.0

        view_mask = self._prepare_view_mask(examples, n_view=n_view, device=device, dtype=dtype)
        fps = self._prepare_fps(examples, n_view=n_view, device=device, dtype=dtype)
        prompt = [example["lang"] for example in examples]

        latent_frames = self.video_config.num_frames // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio

        text_cond = self._get_text_conditions_cached(prompt)
        prompt_embeds = text_cond["prompt_embeds"].expand(batch_size, -1, -1)
        prompt_attention_mask = text_cond["prompt_attention_mask"].expand(batch_size, -1)

        sample_mode = "argmax" if self.video_config.noise_seed else "sample"
        with torch.no_grad():
            vae_output = self.video_vae.encode(images)
            if sample_mode == "sample":
                init_latents = vae_output.latent_dist.sample()
            elif sample_mode == "argmax":
                init_latents = vae_output.latent_dist.mode()
            else:
                raise ValueError(f"Unknown sample_mode {sample_mode}.")

        latents_mean = self.video_vae.latents_mean.view(1, -1, 1, 1, 1).to(
            init_latents.device,
            init_latents.dtype,
        )
        latents_std = self.video_vae.latents_std.view(1, -1, 1, 1, 1).to(
            init_latents.device,
            init_latents.dtype,
        )
        init_latents = (init_latents - latents_mean) / latents_std

        rope_interpolation_scale = (
            self.vae_temporal_compression_ratio / fps,
            self.vae_spatial_compression_ratio,
            self.vae_spatial_compression_ratio,
        )

        indices = torch.zeros(batch_size, device=device, dtype=torch.long).unsqueeze(1).repeat(1, n_view)
        indices = rearrange(indices, "b v -> (b v)")
        sigmas = self.scheduler_sigmas[indices]
        timesteps = (sigmas * 1000.0).long()

        latents, conditioning_mask, _ = gen_noise_from_condition_frame_latent(
            init_latents,
            latent_frames,
            latent_height,
            latent_width,
            noise_to_condition_frames=0,
        )

        timesteps = timesteps.unsqueeze(-1) * (1 - conditioning_mask)
        repa_start_layer = int(self.config.framework.repa.repa_start_layer)
        repa_end_layer = int(self.config.framework.repa.repa_end_layer)
        repa_target_layer = repa_end_layer - 1 if repa_end_layer > repa_start_layer else None

        with torch.no_grad():
            video_results = self.diffusion_model(
                hidden_states=latents,
                encoder_hidden_states=prompt_embeds,
                timestep=timesteps,
                encoder_attention_mask=prompt_attention_mask,
                num_frames=latent_frames,
                height=latent_height,
                width=latent_width,
                n_view=n_view,
                rope_interpolation_scale=rope_interpolation_scale,
                video_attention_mask=view_mask,
                video_state_layer_indices=repa_target_layer,
                return_noise_pred=False,
                **kwargs,
            )

        video_states_buffer = video_results["video_states_buffer"]
        condition_features = []
        if len(video_states_buffer) > 0:
            condition_feature = video_states_buffer[-1]
            target_channels = condition_feature.shape[-1]
            condition_features.append(
                self._prepare_condition_feature(
                    condition_feature=condition_feature,
                    n_view=n_view,
                    latent_frames=latent_frames,
                    latent_height=latent_height,
                    latent_width=latent_width,
                )
            )
        self.latest_edited_condition_features = None

        batch_images = [self._prepare_qwen_images(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = self._prepare_actions(examples, device=device, dtype=torch.float32)
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        instructions = add_discretized_state_to_instruction(instructions, state) if state is not None else instructions

        action_tokens = self.action_token * self.chunk_len
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", enabled=False):
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(
                last_hidden,
                input_ids,
                action_token_id=self.action_token_id,
            )
            pred_actions = self.action_model.predict_action(action_queries.to(self.action_model.model.fc1.weight.dtype))
            actions_target = actions.to(dtype=pred_actions.dtype, device=pred_actions.device)
            actions_target = actions_target[:, -(self.future_action_window_size + 1) :, :]

            action_loss = self.l1_loss(pred_actions, actions_target)
            image_edit_loss = torch.zeros((), device=action_queries.device, dtype=torch.float32)
            if len(condition_features) > 0:
                image_edit_loss = self.image_edit_model.compute_sequence_denoising_loss(
                    condition_feature=condition_features[-1],
                    n_view=n_view,
                    latent_height=latent_height,
                    latent_width=latent_width,
                    target_channels=target_channels,
                    action_queries=action_queries,
                )
            weighted_image_edit_loss = self.image_edit_loss_weight * image_edit_loss.to(dtype=action_queries.dtype)

        if isinstance(action_loss, dict):
            result = {
                "action_loss": action_loss["total_loss"] + weighted_image_edit_loss,
                "image_edit_loss": image_edit_loss.detach(),
                "weighted_image_edit_loss": weighted_image_edit_loss.detach(),
            }
            for key, value in action_loss.items():
                if key != "total_loss":
                    result[key] = value.item() if torch.is_tensor(value) and value.ndim == 0 else value
        else:
            result = {
                "action_loss": action_loss + weighted_image_edit_loss,
                "image_edit_loss": image_edit_loss.detach(),
                "weighted_image_edit_loss": weighted_image_edit_loss.detach(),
            }
        return result

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict] = None,
        **kwargs: str,
    ) -> np.ndarray:
        if type(examples) is not list:
            examples = [examples]

        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        instructions = add_discretized_state_to_instruction(instructions, state) if state is not None else instructions

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        action_tokens = self.action_token * self.chunk_len
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", enabled=False):
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(
                last_hidden,
                input_ids,
                action_token_id=self.action_token_id,
            )
            pred_actions = self.action_model.predict_action(action_queries.to(self.action_model.model.fc1.weight.dtype))

        normalized_actions = pred_actions.detach().float().cpu().numpy()
        return {"normalized_actions": normalized_actions}

    def _gather_action_token_embeddings(
        self,
        last_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        action_token_id=None,
    ) -> torch.Tensor:
        if action_token_id is None:
            raise ValueError("action_token_id must not be None")

        device = input_ids.device
        batch_size, sequence_length, hidden_size = last_hidden.shape

        if isinstance(action_token_id, (list, tuple, set)):
            id_list = torch.tensor(list(action_token_id), device=device, dtype=input_ids.dtype)
            mask = torch.isin(input_ids, id_list)
        else:
            mask = input_ids == action_token_id

        counts = mask.sum(dim=1)
        if (counts < self.chunk_len).any():
            insufficient = (counts < self.chunk_len).nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"The following samples have insufficient action tokens (< {self.chunk_len}): "
                f"{insufficient} | counts={counts.tolist()}"
            )

        indices = torch.arange(sequence_length, device=device).unsqueeze(0).expand(batch_size, sequence_length)
        masked_positions = torch.where(mask, indices, torch.full_like(indices, -1))
        topk_positions = masked_positions.topk(k=self.chunk_len, dim=-1).values
        selected_positions = topk_positions.sort(dim=-1).values
        expanded_index = selected_positions.unsqueeze(-1).expand(-1, -1, hidden_size)
        return last_hidden.gather(dim=1, index=expanded_index)
