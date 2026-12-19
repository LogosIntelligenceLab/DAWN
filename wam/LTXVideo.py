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


# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework


from starVLA.model.modules.video_model.transformer_ltx_multiview import get_diffusion_model
from starVLA.model.modules.video_model.utils import get_text_conditions, calculate_shift, gen_noise_from_condition_frame_latent, unpack_latents, _pack_latents


from diffusers.models.autoencoders.autoencoder_kl_ltx import AutoencoderKLLTXVideo
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
from transformers import T5EncoderModel, T5Tokenizer


class LTXVideo(baseframework):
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

        if self.video_config.use_color_jitter:
            self.jitter_transform = transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0.1)

    def compile(self):
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch version.")

        mode = "reduce-overhead"
        fullgraph = False
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        self.video_vae = torch.compile(self.video_vae, mode=mode, fullgraph=fullgraph)
        self.diffusion_model = torch.compile(self.diffusion_model, mode=mode, fullgraph=fullgraph)

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        images = torch.stack([example["image"] for example in examples])
        images = images.to(device=device, dtype=dtype)
        batch_size, c, n_view, num_frames, h, w = images.shape
        images = rearrange(images, 'b c v t h w -> (b v) c t h w')

        view_mask = torch.stack([example["view_mask"] for example in examples])
        view_mask = view_mask.reshape(-1).to(device=device, dtype=dtype)

        prompt = [example["prompt"] for example in examples]  # [B, str]
        fps = torch.tensor([example["fps"] for example in examples], device=device, dtype=dtype)
        fps = fps[:, None].repeat(1, n_view)
        fps = rearrange(fps, 'b v -> (b v)')

        images = images / 255.0
        images = images * 2.0 - 1.0

        latent_frames = (num_frames - 1) // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio

        dropout_factor = torch.rand(batch_size, device=device, dtype=dtype)
        dropout_mask_prompt = dropout_factor < self.video_config.caption_dropout_p
        dropout_mask_prompt = dropout_mask_prompt.unsqueeze(1).unsqueeze(2)

        with torch.inference_mode():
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

        repeated_diffusion_steps = self.video_config.repeated_diffusion_steps
        batch_size *= repeated_diffusion_steps
        condition_latents = condition_latents.repeat(repeated_diffusion_steps, 1, 1, 1, 1)
        latents = latents.repeat(repeated_diffusion_steps, 1, 1)
        prompt_embeds = prompt_embeds.repeat(repeated_diffusion_steps, 1, 1)
        prompt_attention_mask = prompt_attention_mask.repeat(repeated_diffusion_steps, 1)
        video_attention_mask = video_attention_mask.repeat(repeated_diffusion_steps)
        view_mask = view_mask.repeat(repeated_diffusion_steps)
        fps = fps.repeat(repeated_diffusion_steps)

        # These weighting schemes use a uniform timestep sampling and instead post-weight the loss
        weights = compute_density_for_timestep_sampling(
            weighting_scheme=self.video_config.flow_weighting_scheme,
            batch_size=batch_size,
            logit_mean=self.video_config.flow_logit_mean,
            logit_std=self.video_config.flow_logit_std,
            mode_scale=self.video_config.flow_mode_scale,
        )
        weights = weights.unsqueeze(1).repeat(1,n_view)
        weights = rearrange(weights, 'b v -> (b v)')
        indices = (weights * self.scheduler.config.num_train_timesteps).long()
        sigmas = self.scheduler_sigmas[indices]
        timesteps = (sigmas * 1000.0).long()

        noise, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
            condition_latents, latent_frames, latent_height, latent_width, noise_to_condition_frames=0
        )
        timesteps = timesteps.unsqueeze(-1) * (1 - conditioning_mask)

        # shape: bv,1,c
        ss = sigmas.reshape(-1, 1, 1).repeat(1, 1, latents.size(-1))
        noisy_latents = (1.0 - ss) * latents + ss * noise

        # These weighting schemes use a uniform timestep sampling and instead post-weight the loss, shape bv,1,c
        loss_weights = compute_loss_weighting_for_sd3(
            weighting_scheme=self.video_config.flow_weighting_scheme, sigmas=sigmas
        ).reshape(-1, 1, 1).repeat(1, 1, latents.size(-1))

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

        target = noise - latents
        loss_video = loss_weights.float() * (noise_pred.float() - target.float()).pow(2)

        mask = 1 - conditioning_mask.unsqueeze(-1).expand_as(loss_video)
        loss_video = (loss_video * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
        loss_video = loss_video.mean()

        return {"video_loss": loss_video}

    @torch.no_grad()
    def predict_video(
        self,
        image: List[torch.Tensor],
        view_mask: List[torch.Tensor],
        prompt: List[str],
        fps: List[float],
        disable_view_embed: bool = False,
        **kwargs: str,
    ) -> np.ndarray:

        device = next(self.diffusion_model.parameters()).device
        dtype = self.diffusion_model.dtype

        images = torch.stack(image)
        images = images.to(device=device, dtype=dtype)

        view_mask = torch.stack(view_mask)
        view_mask = view_mask.reshape(-1).to(device=device, dtype=dtype)

        batch_size, c, n_view, num_history_frames, h, w = images.shape

        fps = torch.tensor(fps, device=device, dtype=dtype)
        fps = fps[:, None].repeat(1, n_view)
        fps = rearrange(fps, 'b v -> (b v)')
        if self.video_config.do_classifier_free_guidance:
            fps = torch.cat([fps] * 2) if self.video_config.do_classifier_free_guidance else fps.clone()

        latent_frames = self.config.datasets.video_data.num_frames // self.vae_temporal_compression_ratio + 1
        latent_height = h // self.vae_spatial_compression_ratio
        latent_width = w // self.vae_spatial_compression_ratio
        video_sequence_length = latent_frames * latent_height * latent_width

        text_cond = get_text_conditions(self.video_tokenizer, self.video_text_encoder, prompt=prompt)
        prompt_embeds = text_cond['prompt_embeds'].expand(batch_size, -1, -1)
        prompt_attention_mask = text_cond['prompt_attention_mask'].expand(batch_size, -1)

        negative_prompt_embeds = self.uncond_prompt_embeds.expand(batch_size, -1, -1)
        negative_prompt_attention_mask = self.uncond_prompt_attention_mask.expand(batch_size, -1)

        if self.video_config.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)  # b,l,c
            prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

        images = images / 255.0
        images = images * 2.0 - 1.0
        images = images.to(device=device, dtype=prompt_embeds.dtype)

        sample_mode = "argmax" if self.video_config.noise_seed else "sample"  # we use deterministic vae when noise is fixed

        images = rearrange(images, "b c v t h w -> (b v) c t h w")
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
        return {"video": video}
