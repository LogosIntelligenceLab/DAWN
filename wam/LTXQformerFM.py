from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from einops import rearrange
import torchvision.transforms as transforms
from torchvision.transforms import functional as _F


# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework


from starVLA.model.modules.video_model.transformer_ltx_multiview import get_diffusion_model
from starVLA.model.modules.video_model.utils import get_text_conditions, calculate_shift, gen_noise_from_condition_frame_latent, unpack_latents, _pack_latents
from wam.projector.QFormer import get_layerwise_qformer
from wam.action_model.PAT_ActionHeader import get_action_model, PATFlowmatchingActionHead


from diffusers.models.autoencoders.autoencoder_kl_ltx import AutoencoderKLLTXVideo
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3

from transformers import T5EncoderModel, T5Tokenizer


class LTXQformerFM(baseframework):
    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.video_config = self.config.framework.video_model
        self.num_frames = self.video_config.num_frames

        self.video_tokenizer = T5Tokenizer.from_pretrained(self.config.framework.video_model.pretrained_model_name_or_path, subfolder="tokenizer")

        self.video_text_encoder = T5EncoderModel.from_pretrained(self.config.framework.video_model.pretrained_model_name_or_path, subfolder="text_encoder", torch_dtype=torch.bfloat16).eval()
        self.text_uncond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt="")
        self.register_buffer("uncond_prompt_embeds", self.text_uncond['prompt_embeds'], persistent=False)
        self.register_buffer("uncond_prompt_attention_mask", self.text_uncond['prompt_attention_mask'], persistent=False)

        self.video_vae = AutoencoderKLLTXVideo.from_pretrained(self.config.framework.video_model.pretrained_model_name_or_path, subfolder="vae", torch_dtype=torch.bfloat16).eval()
        self.vae_spatial_compression_ratio = self.video_vae.spatial_compression_ratio
        self.vae_temporal_compression_ratio = self.video_vae.temporal_compression_ratio
        for p in self.video_text_encoder.parameters():
            p.requires_grad = False
        for p in self.video_vae.parameters():
            p.requires_grad = False

        self.diffusion_model = get_diffusion_model(config=self.config.framework.video_model).to(torch.bfloat16)

        self.scheduler = FlowMatchEulerDiscreteScheduler(**self.config.framework.video_model.scheduler)
        self.register_buffer("scheduler_sigmas", self.scheduler.sigmas.clone().to(torch.bfloat16), persistent=False)

        self.config.framework.layer_qformer.input_dim = self.video_config.diffusion_model.config.num_attention_heads * self.video_config.diffusion_model.config.attention_head_dim
        self.layer_qformer = get_layerwise_qformer(config=self.config)

        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.config.framework.layer_qformer.ouptput_dim
        self.action_model: PATFlowmatchingActionHead = get_action_model(config=self.config)

        self.action_horizon = config.framework.action_model.action_horizon

        self.image_size = self.config.datasets.vla_data.image_size
        self.enable_prompt_cache = bool(getattr(self.config.framework, "enable_prompt_cache", True))
        self._cached_prompt_key = None
        self._cached_text_cond = None
        self._cached_view_mask_key = None
        self._cached_view_mask = None
        self._cached_fps_key = None
        self._cached_fps = None

        if bool(getattr(self.config.framework, "enable_cudnn_benchmark", False)):
            torch.backends.cudnn.benchmark = True

        self.use_future_frames = self.config.datasets.vla_data.use_future_frames

    def _get_text_conditions_cached(self, prompt: List[str]):
        prompt_key = tuple(prompt)
        if self.enable_prompt_cache and self._cached_prompt_key == prompt_key and self._cached_text_cond is not None:
            return self._cached_text_cond
        text_cond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt=prompt)
        if self.enable_prompt_cache:
            self._cached_prompt_key = prompt_key
            self._cached_text_cond = text_cond
        return text_cond

    def compile(self):
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch version.")

        mode = "reduce-overhead"
        fullgraph = False
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        self.video_vae = torch.compile(self.video_vae, mode=mode, fullgraph=fullgraph)
        self.diffusion_model = torch.compile(self.diffusion_model, mode=mode, fullgraph=fullgraph)
        self.layer_qformer = torch.compile(self.layer_qformer, mode=mode, fullgraph=fullgraph)
        # predict_action uses these submodules directly instead of action_model.forward
        self.action_model.action_encoder = torch.compile(self.action_model.action_encoder, mode=mode, fullgraph=fullgraph)
        self.action_model.model = torch.compile(self.action_model.model, mode=mode, fullgraph=fullgraph)
        self.action_model.action_decoder = torch.compile(self.action_model.action_decoder, mode=mode, fullgraph=fullgraph)

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        images = torch.stack([torch.stack(example["image"]) for example in examples])

        images = images / 255
        if images.ndim == 5:  # [B, V, C, H, W]
            images = images.unsqueeze(-3)  # [B, V, C, 1, H, W]
        images = rearrange(images, 'b v c t h w -> b c v t h w')
        images = images.to(device=device, dtype=dtype)
        batch_size, c, n_view, num_frames, h, w = images.shape
        images = rearrange(images, 'b c v t h w -> (b v) c t h w')
        images = images * 2.0 - 1.0

        view_mask = torch.stack([torch.tensor(example["view_mask"], dtype=dtype, device=self.device) for example in examples])
        view_mask = view_mask.reshape(-1)

        prompt = [example["lang"] for example in examples]  # [B, str]
        actions = torch.stack([example["actions"] for example in examples])  # label [B， len, 7]
        action_mask = torch.stack([example["action_mask"] for example in examples])
        data_id = torch.as_tensor([example["data_id"] for example in examples], device=self.device) if "data_id" in examples[0] else None
        state = torch.stack([example["state"] for example in examples]) if "state" in examples[0] else None  # [B, 1, state_dim]
        fps = torch.tensor([example["fps"] for example in examples], device=device, dtype=dtype)
        fps = fps[:, None].repeat(1, n_view)
        fps = rearrange(fps, 'b v -> (b v)')

        latent_frames = self.video_config.num_frames // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio

        dropout_factor = torch.rand(batch_size, device=device, dtype=dtype)
        dropout_mask_prompt = dropout_factor < self.video_config.caption_dropout_p
        dropout_mask_prompt = dropout_mask_prompt.unsqueeze(1).unsqueeze(2)

        with torch.no_grad():
            latents = self.video_vae.encode(images).latent_dist.sample()
        latents = latents.to(dtype=dtype)

        latents_mean = self.video_vae.latents_mean.view(1, -1, 1, 1, 1).to(device, dtype)
        latents_std = self.video_vae.latents_std.view(1, -1, 1, 1, 1).to(device, dtype)
        latents = (latents - latents_mean) / latents_std
        latents = _pack_latents(latents)

        latents = rearrange(latents, '(b v) (f h w) c -> (b v) c f h w',b=batch_size,h=latent_height,w=latent_width)
        condition_latents = latents[:, :, :self.video_config.n_prev]
        latents = rearrange(latents, 'bv c f h w -> bv (f h w) c')
        video_attention_mask = view_mask

        with torch.inference_mode():
            text_cond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt=prompt)
        prompt_embeds = text_cond['prompt_embeds'].expand(batch_size, -1, -1)
        prompt_attention_mask = text_cond['prompt_attention_mask'].expand(batch_size, -1)

        uncond_emb = self.uncond_prompt_embeds.expand(batch_size, -1, -1)
        uncond_mask = self.uncond_prompt_attention_mask.expand(batch_size, -1)
        prompt_embeds = torch.where(dropout_mask_prompt, uncond_emb, prompt_embeds)
        prompt_attention_mask = torch.where(dropout_mask_prompt.squeeze(-1), uncond_mask, prompt_attention_mask)

        indices = torch.zeros(batch_size, device=device, dtype=torch.long).unsqueeze(1).repeat(1,n_view)
        indices = rearrange(indices, 'b v -> (b v)')
        sigmas = self.scheduler_sigmas[indices]
        timesteps = (sigmas * 1000.0).long()

        noisy_latents, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
            condition_latents, latent_frames, latent_height, latent_width, noise_to_condition_frames=0
        )

        timesteps = timesteps.unsqueeze(-1) * (1 - conditioning_mask)

        rope_interpolation_scale = (
            self.vae_temporal_compression_ratio / fps,
            self.vae_spatial_compression_ratio,
            self.vae_spatial_compression_ratio,
        )
        video_results = self.diffusion_model(
            hidden_states=noisy_latents,
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps,
            encoder_attention_mask=prompt_attention_mask,
            num_frames=latent_frames,
            height=latent_height,
            width=latent_width,
            n_view=n_view,
            rope_interpolation_scale=rope_interpolation_scale,
            video_attention_mask=video_attention_mask,
            disable_view_embed=False,
            **kwargs,
        )
        noise_pred = video_results["noise_pred"]

        if self.use_future_frames:
            target = noisy_latents - latents
            video_loss = (noise_pred.float() - target.float()).pow(2)
            mask = 1 - conditioning_mask.unsqueeze(-1).expand_as(video_loss)
            video_loss = (video_loss * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
            video_loss = video_loss.mean()

        video_states_buffer = video_results["video_states_buffer"]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            start_layer = self.config.framework.layer_qformer.qformer_start_layer
            end_layer = self.config.framework.layer_qformer.qformer_end_layer
            condition_features = video_states_buffer[start_layer:end_layer]
            if self.config.trainer.knowledge_isolation:
                condition_features = [condition_feature.detach() for condition_feature in condition_features]
            condition_features = [rearrange(condition_feature, '(b v) l c -> b (v l) c', v=n_view) for condition_feature in condition_features]
            action_condition = self.layer_qformer(condition_features)

            actions = actions.to(device=device, dtype=action_condition.dtype)
            action_mask = action_mask.to(device)
            actions_target = actions[:, -self.action_horizon:, :]  # (B, chunk_len, action_dim)
            action_mask = action_mask[:, -self.action_horizon:, :]
            repeated_diffusion_steps = self.config.framework.action_model.repeated_diffusion_steps
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            action_mask = action_mask.repeat(repeated_diffusion_steps, 1, 1)
            action_condition_repeated = action_condition.repeat(repeated_diffusion_steps, 1, 1)

            state_repeated = None
            if state is not None:
                state = state.to(device=device, dtype=action_condition.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(actions_target_repeated, state_repeated, vl_embs=action_condition_repeated, cat_ids=data_id, action_mask=action_mask)  # (B, chunk_len, action_dim)

        # Support both dict (with loss breakdown) and scalar returns
        if isinstance(action_loss, dict):
            total_loss = action_loss["total_loss"]
            if self.use_future_frames:
                total_loss = total_loss + video_loss
                result = {"action_loss": total_loss, "video_loss": video_loss.item()}
            else:
                result = {"action_loss": total_loss}
            for k, v in action_loss.items():
                if k != "total_loss":
                    result[k] = v.item()
        else:
            if self.use_future_frames:
                action_loss = action_loss + video_loss
                result = {"action_loss": action_loss, "video_loss": video_loss.item()}
            else:
                result = {"action_loss": action_loss}
        return result

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],  # Batch of PIL Image list as [view1, view2]
        view_mask: List[torch.Tensor],
        instructions: List[str],
        fps: List[float],
        state: Optional[np.ndarray] = None,
        actions: Optional[np.ndarray] = None,
        data_id: Optional[np.ndarray] = None,
        delay: int = None,
        **kwargs: str,
    ) -> np.ndarray:
        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        if isinstance(batch_images, torch.Tensor):
            images = batch_images
        else:
            images = torch.stack([torch.stack([img if isinstance(img, torch.Tensor) else _F.pil_to_tensor(img) for img in imgs], dim=0) for imgs in batch_images], dim=0)
        if images.ndim == 5:  # [B, V, C, H, W]
            images = images.unsqueeze(-3)  # [B, V, C, 1, H, W]
        elif images.ndim == 6:
            images = images[..., :1, :, :]  # [B, V, C, 1, H, W]
        else:
            raise ValueError(f"Expected batch_images ndim in {{5, 6}}, got {images.ndim}")
        images = images / 255
        images = rearrange(images, 'b v c t h w -> b c v t h w')
        images = images.to(device=device, dtype=dtype, non_blocking=True)
        batch_size, c, n_view, num_history_frames, h, w = images.shape
        images = rearrange(images, 'b c v t h w -> (b v) c t h w')
        images = images * 2.0 - 1.0

        view_mask_key = (device.type, str(dtype), tuple(tuple(int(x) for x in torch.as_tensor(vm).reshape(-1).tolist()) for vm in view_mask))
        if self._cached_view_mask_key == view_mask_key and self._cached_view_mask is not None:
            view_mask = self._cached_view_mask
        else:
            view_mask = torch.stack([torch.as_tensor(vm) for vm in view_mask])
            view_mask = view_mask.reshape(-1).to(device=device, dtype=dtype, non_blocking=True)
            self._cached_view_mask_key = view_mask_key
            self._cached_view_mask = view_mask

        fps_key = (device.type, str(dtype), n_view, tuple(float(x) for x in fps))
        if self._cached_fps_key == fps_key and self._cached_fps is not None:
            fps = self._cached_fps
        else:
            fps = torch.tensor(fps, device=device, dtype=dtype)
            fps = fps[:, None].repeat(1, n_view)
            fps = rearrange(fps, 'b v -> (b v)')
            self._cached_fps_key = fps_key
            self._cached_fps = fps

        if state is not None:
            if isinstance(state, List):
                state = torch.stack(state)
            state = state.to(dtype=torch.float32, device=self.device, non_blocking=True)

        if actions is not None:
            if isinstance(actions, List):
                actions = torch.stack(actions)
            actions = actions.to(dtype=torch.float32, device=self.device, non_blocking=True)

        if data_id is not None:
            data_id = torch.as_tensor(data_id, device=self.device).long()

        prompt = instructions  # [B, str]

        latent_frames = self.video_config.num_frames // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio
        video_sequence_length = latent_frames * latent_height * latent_width

        text_cond = self._get_text_conditions_cached(prompt)
        prompt_embeds = text_cond['prompt_embeds'].expand(batch_size, -1, -1)
        prompt_attention_mask = text_cond['prompt_attention_mask'].expand(batch_size, -1)

        sample_mode = "argmax" if self.video_config.noise_seed else "sample"  # we use deterministic vae when noise is fixed

        vae_output = self.video_vae.encode(images)
        if sample_mode == "sample":
            init_latents = vae_output.latent_dist.sample()
        elif sample_mode == "argmax":
            init_latents = vae_output.latent_dist.mode()
        else:
            raise ValueError(f"Unknown sample_mode {sample_mode}.")
        latents_mean = self.video_vae.latents_mean.view(1, -1, 1, 1, 1).to(init_latents.device, init_latents.dtype)
        latents_std = self.video_vae.latents_std.view(1, -1, 1, 1, 1).to(init_latents.device, init_latents.dtype)
        init_latents = (init_latents - latents_mean) / latents_std

        rope_interpolation_scale = (
            self.vae_temporal_compression_ratio / fps,
            self.vae_spatial_compression_ratio,
            self.vae_spatial_compression_ratio,
        )

        indices = torch.zeros(batch_size, device=device, dtype=torch.long).unsqueeze(1).repeat(1,n_view)
        indices = rearrange(indices, 'b v -> (b v)')
        sigmas = self.scheduler_sigmas[indices]
        timesteps = (sigmas * 1000.0).long()

        latents, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
            init_latents, latent_frames, latent_height, latent_width, noise_to_condition_frames=0
        )

        video_attention_mask = view_mask

        timesteps = timesteps.unsqueeze(-1) * (1 - conditioning_mask)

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
            video_attention_mask=video_attention_mask,
            **kwargs,
        )
        noise_pred = video_results["noise_pred"]
        video_states_buffer = video_results["video_states_buffer"]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            start_layer = self.config.framework.layer_qformer.qformer_start_layer
            end_layer = self.config.framework.layer_qformer.qformer_end_layer
            condition_features = video_states_buffer[start_layer:end_layer]
            condition_features = [rearrange(condition_feature, '(b v) l c -> b (v l) c', v=n_view) for condition_feature in condition_features]
            action_condition = self.layer_qformer(condition_features)

            state = state.to(device=device, dtype=action_condition.dtype) if state is not None else None

            pred_actions = self.action_model.predict_action(state, vl_embs=action_condition, actions_prefix=actions, cat_ids=data_id, delay=delay)  # (B, chunk_len, action_dim)
        normalized_actions = pred_actions.detach().float().cpu().numpy()
        return {"normalized_actions": normalized_actions}

    @torch.no_grad()
    def predict_video(
        self,
        batch_images: List[torch.Tensor],
        view_mask: List[torch.Tensor],
        instructions: List[str],
        fps: List[float],
        disable_view_embed: bool = False,
        **kwargs: str,
    ) -> np.ndarray:
        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        video_image_size = getattr(self.config.datasets.video_data, "image_size", None)
        images = resize_images(batch_images, target_size=video_image_size)
        images = torch.stack([torch.stack(image) for image in images])

        images = images / 255
        if images.ndim == 5:  # [B, V, C, H, W]
            images = images.unsqueeze(-3)  # [B, V, C, 1, H, W]
        elif images.ndim == 6:
            images = images[..., :1, :, :]  # [B, V, C, 1, H, W]
        else:
            raise ValueError(f"Expected batch_images ndim in {{5, 6}}, got {images.ndim}")
        images = rearrange(images, 'b v c t h w -> b c v t h w')
        images = images.to(dtype=dtype, device=device)
        batch_size, c, n_view, num_history_frames, h, w = images.shape
        images = rearrange(images, "b c v t h w -> (b v) c t h w")
        images = images * 2.0 - 1.0

        view_mask = torch.stack([torch.as_tensor(vm) for vm in view_mask])
        view_mask = view_mask.reshape(-1).to(device=device, dtype=dtype, non_blocking=True)

        fps = torch.tensor(fps, device=device, dtype=dtype)
        fps = fps[:, None].repeat(1, n_view)
        fps = rearrange(fps, 'b v -> (b v)')
        if self.video_config.do_classifier_free_guidance:
            fps = torch.cat([fps] * 2) if self.video_config.do_classifier_free_guidance else fps.clone()

        latent_frames = self.config.datasets.video_data.num_frames // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio
        video_sequence_length = latent_frames * latent_height * latent_width

        prompt = instructions
        text_cond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt=prompt)
        prompt_embeds = text_cond['prompt_embeds'].expand(batch_size, -1, -1)
        prompt_attention_mask = text_cond['prompt_attention_mask'].expand(batch_size, -1)

        negative_prompt_embeds = self.uncond_prompt_embeds.expand(batch_size, -1, -1)
        negative_prompt_attention_mask = self.uncond_prompt_attention_mask.expand(batch_size, -1)

        if self.video_config.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)  # b,l,c
            prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

        sample_mode = "argmax" if self.video_config.noise_seed else "sample"  # we use deterministic vae when noise is fixed

        vae_output = self.video_vae.encode(images)
        if sample_mode == "sample":
            init_latents = vae_output.latent_dist.sample()
        elif sample_mode == "argmax":
            init_latents = vae_output.latent_dist.mode()
        else:
            raise ValueError(f"Unknown sample_mode {sample_mode}.")
        init_latents = init_latents.to(torch.float32)
        latents_mean = self.video_vae.latents_mean.view(1, -1, 1, 1, 1).to(init_latents.device, init_latents.dtype)
        latents_std = self.video_vae.latents_std.view(1, -1, 1, 1, 1).to(init_latents.device, init_latents.dtype)
        init_latents = (init_latents - latents_mean) / latents_std

        sigmas = np.linspace(1.0, 1 / self.video_config.num_inference_steps, self.video_config.num_inference_steps)
        mu = calculate_shift(
            video_sequence_length,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas, mu=mu, device=device)
        timesteps = self.scheduler.timesteps

        rope_interpolation_scale = (
            self.vae_temporal_compression_ratio / fps,
            self.vae_spatial_compression_ratio,
            self.vae_spatial_compression_ratio,
        )

        latents, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
            init_latents, latent_frames, latent_height, latent_width, noise_to_condition_frames=0
        )

        if self.video_config.do_classifier_free_guidance:
            conditioning_mask = torch.cat([conditioning_mask, conditioning_mask], dim=0)

        video_attention_mask = view_mask

        video_attention_mask = torch.cat([video_attention_mask] * 2) if self.video_config.do_classifier_free_guidance else video_attention_mask.clone()
        for i, t in enumerate(tqdm(timesteps)):
            latent_model_input = torch.cat([latents] * 2) if self.video_config.do_classifier_free_guidance else latents.clone()
            latent_model_input = latent_model_input.to(prompt_embeds.dtype)

            # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
            timestep = t.expand(latent_model_input.shape[0])
            timestep = timestep.unsqueeze(-1) * (1 - conditioning_mask)

            video_results = self.diffusion_model(
                hidden_states=latent_model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=timestep,
                encoder_attention_mask=prompt_attention_mask,
                num_frames=latent_frames,
                height=latent_height,
                width=latent_width,
                rope_interpolation_scale=rope_interpolation_scale,
                n_view=n_view,
                video_attention_mask=video_attention_mask,
                disable_view_embed=disable_view_embed,
            )
            noise_pred = video_results["noise_pred"]

            noise_pred = noise_pred.float()

            if self.video_config.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.video_config.guidance_scale * (noise_pred_text - noise_pred_uncond)
                timestep, _ = timestep.chunk(2)

            # compute the previous noisy sample x_t -> x_t-1
            noise_pred = unpack_latents(
                noise_pred,
                latent_frames,
                latent_height,
                latent_width,
            )
            latents = unpack_latents(
                latents,
                latent_frames,
                latent_height,
                latent_width,
            )

            noise_pred = noise_pred[:, :, 1:]
            noise_latents = latents[:, :, 1:]
            pred_latents = self.scheduler.step(noise_pred, t, noise_latents, return_dict=False)[0]

            latents = torch.cat([latents[:, :, :1], pred_latents], dim=2)
            latents = _pack_latents(latents)

        latents = unpack_latents(
            latents,
            latent_frames,
            latent_height,
            latent_width,
        )
        latents = latents * latents_std + latents_mean

        video = self.video_vae.decode(latents.to(prompt_embeds.dtype), return_dict=False)[0].clamp(-1, 1)
        video = video * 0.5 + 0.5
        video = rearrange(video, '(b v) c t h w -> b v c t h w ', b=batch_size)
        return {"video": video}
