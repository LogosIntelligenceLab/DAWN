from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf


import os
_ROOT = Path(__file__).resolve().parents[4]
_HOME = _ROOT / "third_party" / "instruct-pix2pix"
DEFAULT_INSTRUCT_PIX2PIX_ROOT = Path(os.environ.get("DAWN_IP2P", _HOME))
DEFAULT_INSTRUCT_PIX2PIX_CONFIG_PATH = DEFAULT_INSTRUCT_PIX2PIX_ROOT / "configs/generate.yaml"
DEFAULT_INSTRUCT_PIX2PIX_CKPT_PATH = Path(os.environ.get("DAWN_ASSETS", _ROOT.parent / "assets")) / "models/instruct-pix2pix/checkpoints/instruct-pix2pix-00-22000.ckpt"
DEFAULT_LORA_PRESET = "balanced"
VALID_LORA_PRESETS = ("balanced", "cross_attention", "full_transformer")
DEFAULT_LORA_TARGET_MODULES = (
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "to_out.0",
    "proj_in",
    "proj_out",
    "qkv_proj",
    "to_qkv",
)
ATTENTION_LORA_SUFFIXES = ("to_q", "to_k", "to_v", "to_out.0")
TRANSFORMER_LORA_SUFFIXES = ATTENTION_LORA_SUFFIXES + ("proj_in", "proj_out")

def _append_ldm_path(instruct_pix2pix_root: Path) -> None:
    stable_diffusion_root = instruct_pix2pix_root / "stable_diffusion"
    stable_diffusion_root_str = str(stable_diffusion_root)
    if stable_diffusion_root_str not in sys.path:
        sys.path.append(stable_diffusion_root_str)


def _patch_ldm_checkpoint_for_frozen_params() -> None:
    from ldm.modules import attention as ldm_attention
    from ldm.modules.diffusionmodules import openaimodel as ldm_openaimodel
    from ldm.modules.diffusionmodules import util as ldm_util

    if getattr(ldm_util, "_logosvla_checkpoint_patch_applied", False):
        return

    from torch.utils.checkpoint import checkpoint

    def safe_checkpoint(func, inputs, params, flag):
        # Recompute with the same autocast context, including frozen LoRA bases.
        if not flag or not torch.is_grad_enabled():
            return func(*inputs)
        return checkpoint(func, *inputs, use_reentrant=False)

    def safe_group_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.group_norm(x.float(), self.num_groups, weight, bias, self.eps).type(x.dtype)

    ldm_util.checkpoint = safe_checkpoint
    ldm_attention.checkpoint = safe_checkpoint
    ldm_openaimodel.checkpoint = safe_checkpoint
    ldm_util.GroupNorm32.forward = safe_group_norm_forward
    ldm_util._logosvla_checkpoint_patch_applied = True


def _normalize_lora_target_modules(target_modules: Optional[str | Sequence[str]]) -> Optional[tuple[str, ...]]:
    if target_modules is None:
        return None
    if isinstance(target_modules, str):
        normalized = tuple(item.strip() for item in target_modules.split(",") if item.strip())
    else:
        normalized = tuple(str(item).strip() for item in target_modules if str(item).strip())
    return normalized or None


def _normalize_lora_preset(lora_preset: Optional[str]) -> str:
    if lora_preset is None:
        return DEFAULT_LORA_PRESET
    normalized = str(lora_preset).strip().lower().replace("-", "_")
    if not normalized:
        return DEFAULT_LORA_PRESET
    if normalized not in VALID_LORA_PRESETS:
        raise ValueError(
            f"Unsupported LoRA preset '{lora_preset}'. "
            f"Expected one of {VALID_LORA_PRESETS}."
        )
    return normalized


@dataclass(frozen=True)
class LoRAModuleSpec:
    rank: int
    alpha: float
    dropout: float
    group: str


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(x)
        lora_input = self.dropout(x).to(dtype=self.lora_down.weight.dtype)
        lora_output = self.lora_up(self.lora_down(lora_input)) * self.scaling
        return base_output + lora_output.to(dtype=base_output.dtype)


class LoRAConv1d(nn.Module):
    def __init__(self, base_layer: nn.Conv1d, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if base_layer.groups != 1:
            raise ValueError("LoRAConv1d only supports groups=1.")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Conv1d(base_layer.in_channels, rank, kernel_size=1, bias=False)
        self.lora_up = nn.Conv1d(
            rank,
            base_layer.out_channels,
            kernel_size=base_layer.kernel_size,
            stride=base_layer.stride,
            padding=base_layer.padding,
            dilation=base_layer.dilation,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(x)
        lora_input = self.dropout(x).to(dtype=self.lora_down.weight.dtype)
        lora_output = self.lora_up(self.lora_down(lora_input)) * self.scaling
        return base_output + lora_output.to(dtype=base_output.dtype)


class LoRAConv2d(nn.Module):
    def __init__(self, base_layer: nn.Conv2d, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if base_layer.groups != 1:
            raise ValueError("LoRAConv2d only supports groups=1.")
        self.base_layer = base_layer
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Conv2d(base_layer.in_channels, rank, kernel_size=1, bias=False)
        self.lora_up = nn.Conv2d(
            rank,
            base_layer.out_channels,
            kernel_size=base_layer.kernel_size,
            stride=base_layer.stride,
            padding=base_layer.padding,
            dilation=base_layer.dilation,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(x)
        lora_input = self.dropout(x).to(dtype=self.lora_down.weight.dtype)
        lora_output = self.lora_up(self.lora_down(lora_input)) * self.scaling
        return base_output + lora_output.to(dtype=base_output.dtype)


class GroupedLatentProjector(nn.Module):
    """
    Project each channel group into one latent channel while preserving the
    group-to-latent correspondence expected by `_lift_latent_delta`.
    """

    def __init__(self, latent_groups: int = 4, hidden_channels: int = 32) -> None:
        super().__init__()
        self.latent_groups = int(latent_groups)
        self.input_proj = nn.Conv2d(2, hidden_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=hidden_channels)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.Sigmoid(),
        )
        self.output_proj = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.normal_(self.output_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        feature_groups = torch.tensor_split(feature_map, self.latent_groups, dim=1)
        zero_channel = torch.zeros_like(feature_map[:, :1])
        group_means = []
        group_stds = []

        for group in feature_groups:
            if group.size(1) == 0:
                group_means.append(zero_channel)
                group_stds.append(zero_channel)
                continue
            group_means.append(group.mean(dim=1, keepdim=True))
            group_stds.append(group.var(dim=1, keepdim=True, unbiased=False).add(1e-6).sqrt())

        base_latents = torch.cat(group_means, dim=1)
        std_latents = torch.cat(group_stds, dim=1)
        projector_input = rearrange(
            torch.stack((base_latents, std_latents), dim=2),
            "b g c h w -> (b g) c h w",
        )

        hidden = self.input_proj(projector_input.to(self.input_proj.weight.dtype))
        hidden = self.norm(hidden)
        hidden = F.gelu(hidden)

        gate = F.adaptive_avg_pool2d(hidden, output_size=1).flatten(1)
        gate = self.gate_mlp(gate).unsqueeze(-1).unsqueeze(-1)
        residual = self.output_proj(hidden * gate)
        residual = rearrange(
            residual,
            "(b g) 1 h w -> b g h w",
            b=feature_map.size(0),
            g=self.latent_groups,
        )
        return base_latents + residual


class ConditionedGroupedLatentDecoder(nn.Module):
    """
    Decode latent groups back into a feature map by reusing the intra-group
    residual pattern of a reference feature map while predicting corrected
    group statistics from the denoised latent.
    """

    def __init__(self, latent_groups: int = 4, hidden_channels: int = 32) -> None:
        super().__init__()
        self.latent_groups = int(latent_groups)
        self.input_proj = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=hidden_channels)
        self.output_proj = nn.Conv2d(hidden_channels, 2, kernel_size=1)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, latents: torch.Tensor, reference_feature_map: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 4:
            raise ValueError(f"latents must have shape [B, G, H, W], got {tuple(latents.shape)}.")
        if reference_feature_map.ndim != 4:
            raise ValueError(
                "reference_feature_map must have shape [B, C, H, W], "
                f"got {tuple(reference_feature_map.shape)}."
            )
        if latents.size(0) != reference_feature_map.size(0) or latents.shape[-2:] != reference_feature_map.shape[-2:]:
            raise ValueError(
                "latents and reference_feature_map must share batch/spatial shape, "
                f"got {tuple(latents.shape)} and {tuple(reference_feature_map.shape)}."
            )
        if latents.size(1) != self.latent_groups:
            raise ValueError(
                f"Expected {self.latent_groups} latent groups, got {latents.size(1)}."
            )

        decoded_groups = []
        for group_index, feature_group in enumerate(torch.tensor_split(reference_feature_map, self.latent_groups, dim=1)):
            if feature_group.size(1) == 0:
                continue

            latent_group = latents[:, group_index : group_index + 1].float()
            group_mean = feature_group.mean(dim=1, keepdim=True)
            group_std = feature_group.var(dim=1, keepdim=True, unbiased=False).add(1e-6).sqrt()
            normalized_residual = (feature_group - group_mean) / group_std

            decoder_input = torch.cat([latent_group, group_mean, group_std], dim=1)
            hidden = self.input_proj(decoder_input.to(self.input_proj.weight.dtype))
            hidden = self.norm(hidden)
            hidden = F.gelu(hidden)
            mean_residual, log_std_scale = self.output_proj(hidden).chunk(2, dim=1)

            decoded_mean = latent_group + mean_residual
            decoded_std = group_std * torch.exp(log_std_scale.clamp(min=-4.0, max=4.0))
            decoded_groups.append(decoded_mean + normalized_residual * decoded_std)

        return torch.cat(decoded_groups, dim=1)


class ActionQueryTextProjector(nn.Module):
    """
    Project a short action-query chunk into the text context tensor expected by
    the InstructPix2Pix U-Net.
    """

    def __init__(
        self,
        action_query_dim: int,
        text_context_tokens: int = 77,
        text_context_dim: int = 768,
    ) -> None:
        super().__init__()
        self.action_query_dim = int(action_query_dim)
        self.text_context_tokens = int(text_context_tokens)
        self.text_context_dim = int(text_context_dim)
        self.input_proj = nn.Conv1d(
            self.action_query_dim,
            self.text_context_dim,
            kernel_size=3,
            padding=1,
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(self.text_context_dim, self.text_context_dim),
            nn.GELU(),
            nn.Linear(self.text_context_dim, self.text_context_dim),
        )

    def forward(self, action_queries: torch.Tensor) -> torch.Tensor:
        if action_queries.ndim != 3:
            raise ValueError(
                "action_queries must have shape [B, T, D], "
                f"got {tuple(action_queries.shape)}."
            )
        if action_queries.size(-1) != self.action_query_dim:
            raise ValueError(
                "action_queries feature dimension does not match the configured adapter input, "
                f"got {action_queries.size(-1)} vs expected {self.action_query_dim}."
            )

        hidden = self.input_proj(action_queries.to(self.input_proj.weight.dtype).transpose(1, 2).contiguous())
        hidden = F.gelu(hidden)
        if hidden.size(-1) != self.text_context_tokens:
            hidden = F.interpolate(
                hidden,
                size=self.text_context_tokens,
                mode="linear",
                align_corners=False,
            )
        hidden = hidden.transpose(1, 2).contiguous()
        return self.output_mlp(hidden)


class InstructPix2PixFeatureEditor(nn.Module):
    """
    Lightweight InstructPix2Pix adapter for feature tensors.

    We keep the original denoising U-Net architecture and pretrained weights,
    while replacing the image/text encoders with simple tensor adapters:
      - feature map -> 4-channel latent via groupwise stats + shallow conv/MLP projection
      - denoised latent + reference feature map -> decoded feature map via conditioned group decoder
      - action queries -> per-frame text condition via temporal conv + MLP projection
    """

    def __init__(
        self,
        instruct_pix2pix_root: Optional[str] = None,
        config_path: Optional[str] = None,
        ckpt_path: Optional[str] = None,
        edit_timestep: int = 500,
        text_cfg_scale: float = 7.5,
        image_cfg_scale: float = 1.5,
        output_blend: float = 0.7,
        chunk_size: int = 8,
        text_context_tokens: int = 77,
        text_context_dim: int = 768,
        text_seed: int = 42,
        action_query_dim: Optional[int] = None,
        trainable: bool = True,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_preset: Optional[str] = DEFAULT_LORA_PRESET,
        lora_target_modules: Optional[str | Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.instruct_pix2pix_root = (
            Path(instruct_pix2pix_root)
            if instruct_pix2pix_root is not None
            else DEFAULT_INSTRUCT_PIX2PIX_ROOT
        )
        self.config_path = (
            Path(config_path)
            if config_path is not None
            else DEFAULT_INSTRUCT_PIX2PIX_CONFIG_PATH
        )
        self.ckpt_path = (
            Path(ckpt_path)
            if ckpt_path is not None
            else DEFAULT_INSTRUCT_PIX2PIX_CKPT_PATH
        )
        self.edit_timestep = int(edit_timestep)
        self.text_cfg_scale = float(text_cfg_scale)
        self.image_cfg_scale = float(image_cfg_scale)
        self.output_blend = float(output_blend)
        self.chunk_size = int(chunk_size)
        self.text_context_tokens = int(text_context_tokens)
        self.text_context_dim = int(text_context_dim)
        self.action_query_dim = (
            int(action_query_dim) if action_query_dim is not None else self.text_context_dim
        )
        self.trainable = bool(trainable)
        self.use_lora = bool(use_lora)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_preset = _normalize_lora_preset(lora_preset)
        self.lora_target_modules = _normalize_lora_target_modules(lora_target_modules)
        self.lora_module_names: tuple[str, ...] = ()
        self.lora_module_specs: dict[str, LoRAModuleSpec] = {}

        if not self.config_path.exists():
            raise FileNotFoundError(f"InstructPix2Pix config not found: {self.config_path}")
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"InstructPix2Pix checkpoint not found: {self.ckpt_path}")

        _append_ldm_path(self.instruct_pix2pix_root)
        _patch_ldm_checkpoint_for_frozen_params()
        from ldm.modules.diffusionmodules.openaimodel import UNetModel

        config = OmegaConf.load(self.config_path)
        unet_params = OmegaConf.to_container(config.model.params.unet_config.params, resolve=True)
        self.unet = UNetModel(**unet_params)
        self._load_unet_and_schedule()

        generator = torch.Generator(device="cpu")
        generator.manual_seed(text_seed)
        dummy_text_condition = torch.randn(
            1,
            self.text_context_tokens,
            self.text_context_dim,
            generator=generator,
            dtype=torch.float32,
        ) * 0.02
        self.register_buffer("dummy_text_condition", dummy_text_condition, persistent=False)
        self.latent_projector = GroupedLatentProjector(latent_groups=4, hidden_channels=32)
        self.latent_decoder = ConditionedGroupedLatentDecoder(latent_groups=4, hidden_channels=32)
        self.action_query_projector = ActionQueryTextProjector(
            action_query_dim=self.action_query_dim,
            text_context_tokens=self.text_context_tokens,
            text_context_dim=self.text_context_dim,
        )

        self.unet.eval()
        self._configure_trainable_parameters()

    @property
    def save_lora_only(self) -> bool:
        return self.use_lora

    @staticmethod
    def is_lora_parameter_key(key: str) -> bool:
        return ".lora_down." in key or ".lora_up." in key

    def should_save_parameter(self, key: str) -> bool:
        if not self.save_lora_only:
            return True
        return self.is_lora_parameter_key(key)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        ignored_missing_prefixes = (
            prefix + "latent_projector.",
            prefix + "latent_decoder.",
            prefix + "action_query_projector.",
        )
        missing_keys[:] = [
            key for key in missing_keys if not any(key.startswith(ignored_prefix) for ignored_prefix in ignored_missing_prefixes)
        ]

    def _configure_trainable_parameters(self) -> None:
        for parameter in self.latent_projector.parameters():
            parameter.requires_grad = self.trainable
        for parameter in self.latent_decoder.parameters():
            parameter.requires_grad = self.trainable
        for parameter in self.action_query_projector.parameters():
            parameter.requires_grad = self.trainable
        for parameter in self.unet.parameters():
            parameter.requires_grad = False
        if not self.use_lora:
            for parameter in self.unet.parameters():
                parameter.requires_grad = self.trainable
            return
        if self.lora_rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.lora_rank}.")
        self.lora_module_names = self._inject_lora_modules()
        if not self.lora_module_names:
            raise RuntimeError(
                "LoRA is enabled for InstructPix2PixFeatureEditor, but no matching target modules were found. "
                f"Preset: {self.lora_preset}, manual targets: {self.lora_target_modules}"
            )
        for name, parameter in self.unet.named_parameters():
            if self.is_lora_parameter_key(name):
                parameter.requires_grad = self.trainable

    @staticmethod
    def _is_lora_compatible_module(module: nn.Module) -> bool:
        return isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d))

    @staticmethod
    def _get_lora_module_dims(module: nn.Module) -> tuple[int, int]:
        if isinstance(module, nn.Linear):
            return int(module.in_features), int(module.out_features)
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            return int(module.in_channels), int(module.out_channels)
        raise TypeError(f"Unsupported LoRA target module type: {type(module).__name__}")

    @staticmethod
    def _get_lora_hidden_dim(module: nn.Module) -> int:
        _, out_dim = InstructPix2PixFeatureEditor._get_lora_module_dims(module)
        return out_dim

    def _make_lora_spec(self, module: nn.Module, rank: int, group: str) -> Optional[LoRAModuleSpec]:
        in_dim, out_dim = self._get_lora_module_dims(module)
        max_rank = max(1, min(in_dim, out_dim))
        resolved_rank = max(1, min(int(rank), max_rank))
        alpha = self.lora_alpha * (float(resolved_rank) / float(self.lora_rank))
        return LoRAModuleSpec(
            rank=resolved_rank,
            alpha=alpha,
            dropout=self.lora_dropout,
            group=group,
        )

    @staticmethod
    def _matches_lora_suffix(full_name: str, suffixes: Sequence[str]) -> bool:
        return any(full_name.endswith(suffix) for suffix in suffixes)

    def _build_manual_lora_spec(self, full_name: str, module: nn.Module) -> Optional[LoRAModuleSpec]:
        if self.lora_target_modules is None:
            return None
        if self._matches_lora_suffix(full_name, self.lora_target_modules):
            return self._make_lora_spec(module, self.lora_rank, "manual")
        return None

    def _build_cross_attention_lora_spec(self, full_name: str, module: nn.Module) -> Optional[LoRAModuleSpec]:
        if ".attn2." not in full_name:
            return None
        if not self._matches_lora_suffix(full_name, ATTENTION_LORA_SUFFIXES):
            return None
        return self._make_lora_spec(module, self.lora_rank, "cross_attention")

    def _build_full_transformer_lora_spec(self, full_name: str, module: nn.Module) -> Optional[LoRAModuleSpec]:
        if self._matches_lora_suffix(full_name, TRANSFORMER_LORA_SUFFIXES):
            return self._make_lora_spec(module, self.lora_rank, "full_transformer")
        return None

    def _build_balanced_lora_spec(self, full_name: str, module: nn.Module) -> Optional[LoRAModuleSpec]:
        hidden_dim = self._get_lora_hidden_dim(module)

        # The action-query projector replaces the original text encoder path, so
        # cross-attention is the primary adaptation target. We only add a small
        # amount of self-attention capacity in the deeper semantic blocks.
        if ".attn2." in full_name:
            if full_name.endswith(("to_k", "to_v")):
                return self._make_lora_spec(module, self.lora_rank * 2, "balanced.cross_kv")
            if full_name.endswith(("to_q", "to_out.0")):
                return self._make_lora_spec(module, self.lora_rank, "balanced.cross_q_out")

        if (
            ".attn1." in full_name
            and hidden_dim >= 640
            and full_name.endswith(("to_q", "to_v", "to_out.0"))
        ):
            return self._make_lora_spec(module, max(1, self.lora_rank // 2), "balanced.self_deep")

        return None

    def _resolve_lora_spec(self, full_name: str, module: nn.Module) -> Optional[LoRAModuleSpec]:
        if not self._is_lora_compatible_module(module):
            return None

        manual_spec = self._build_manual_lora_spec(full_name, module)
        if manual_spec is not None:
            return manual_spec

        if self.lora_preset == "balanced":
            return self._build_balanced_lora_spec(full_name, module)
        if self.lora_preset == "cross_attention":
            return self._build_cross_attention_lora_spec(full_name, module)
        if self.lora_preset == "full_transformer":
            return self._build_full_transformer_lora_spec(full_name, module)

        raise RuntimeError(f"Unsupported LoRA preset '{self.lora_preset}'.")

    def _build_lora_module(self, module: nn.Module, spec: LoRAModuleSpec) -> nn.Module:
        if isinstance(module, nn.Linear):
            return LoRALinear(
                base_layer=module,
                rank=spec.rank,
                alpha=spec.alpha,
                dropout=spec.dropout,
            )
        if isinstance(module, nn.Conv1d):
            return LoRAConv1d(
                base_layer=module,
                rank=spec.rank,
                alpha=spec.alpha,
                dropout=spec.dropout,
            )
        if isinstance(module, nn.Conv2d):
            return LoRAConv2d(
                base_layer=module,
                rank=spec.rank,
                alpha=spec.alpha,
                dropout=spec.dropout,
            )
        raise TypeError(f"Unsupported LoRA target module type: {type(module).__name__}")

    def _inject_lora_modules(self) -> tuple[str, ...]:
        injected = []
        self.lora_module_specs = {}

        def _inject(module: nn.Module, prefix: str = "") -> None:
            for child_name, child in list(module.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                spec = self._resolve_lora_spec(full_name, child)
                if spec is not None:
                    setattr(module, child_name, self._build_lora_module(child, spec))
                    injected.append(full_name)
                    self.lora_module_specs[full_name] = spec
                    continue
                _inject(child, full_name)

        _inject(self.unet)
        return tuple(injected)

    def _load_unet_and_schedule(self) -> None:
        checkpoint = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

        prefix = "model.diffusion_model."
        unet_state_dict = {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        model_keys = set(self.unet.state_dict().keys())
        checkpoint_keys = set(unet_state_dict.keys())
        missing = sorted(model_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - model_keys)
        if missing or unexpected:
            message_parts = [
                "InstructPix2Pix U-Net checkpoint must exactly match the current model architecture."
            ]
            if missing:
                message_parts.append(f"missing keys ({len(missing)}): {missing}")
            if unexpected:
                message_parts.append(f"unexpected keys ({len(unexpected)}): {unexpected}")
            raise RuntimeError(" ".join(message_parts))

        self.unet.load_state_dict(unet_state_dict, strict=True)
        self.unet_missing_keys = ()

        for schedule_key in ("betas", "alphas_cumprod", "alphas_cumprod_prev"):
            if schedule_key not in state_dict:
                raise KeyError(f"Missing diffusion schedule key in checkpoint: {schedule_key}")
            self.register_buffer(
                schedule_key,
                state_dict[schedule_key].float().clone(),
                persistent=False,
            )

    def _prepare_runtime(self, device: torch.device) -> torch.dtype:
        # Moving or casting parameters here would invalidate optimizer / ZeRO buffers.
        weight = next(self.unet.parameters())
        if weight.device != device:
            raise RuntimeError("Move the editor to the input device before training")
        return weight.dtype

    @staticmethod
    def _normalize_feature_map(feature_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = feature_map.mean(dim=(1, 2, 3), keepdim=True)
        std = feature_map.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        return (feature_map - mean) / std, mean, std

    def _project_to_latents(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.latent_projector(feature_map)

    def _decode_from_latents(self, latents: torch.Tensor, reference_feature_map: torch.Tensor) -> torch.Tensor:
        return self.latent_decoder(latents, reference_feature_map)

    def _project_action_queries_to_text_condition(self, action_queries: torch.Tensor) -> torch.Tensor:
        return self.action_query_projector(action_queries)

    def _build_frame_text_condition_from_action_queries(
        self,
        action_queries: torch.Tensor,
        num_condition_frames: int,
    ) -> torch.Tensor:
        if num_condition_frames <= 0:
            raise ValueError(f"num_condition_frames must be positive, got {num_condition_frames}.")
        if action_queries.ndim != 3:
            raise ValueError(
                "action_queries must have shape [B, action_horizon, D], "
                f"got {tuple(action_queries.shape)}."
            )

        batch_size, action_horizon, action_dim = action_queries.shape
        chunk_size = max(1, math.ceil(action_horizon / num_condition_frames))
        padded_horizon = chunk_size * num_condition_frames

        if padded_horizon > action_horizon:
            pad_count = padded_horizon - action_horizon
            pad_values = action_queries[:, -1:, :].expand(-1, pad_count, -1)
            action_queries = torch.cat([action_queries, pad_values], dim=1)

        frame_chunks = action_queries.reshape(batch_size, num_condition_frames, chunk_size, action_dim)
        flat_chunks = frame_chunks.reshape(batch_size * num_condition_frames, chunk_size, action_dim)
        frame_text_condition = self._project_action_queries_to_text_condition(flat_chunks)
        return frame_text_condition.reshape(
            batch_size,
            num_condition_frames,
            self.text_context_tokens,
            self.text_context_dim,
        )

    @staticmethod
    def _lift_latent_delta(feature_map: torch.Tensor, latent_delta: torch.Tensor) -> torch.Tensor:
        feature_groups = torch.tensor_split(feature_map, 4, dim=1)
        edited_groups = []
        for index, group in enumerate(feature_groups):
            if group.size(1) == 0:
                continue
            edited_groups.append(group + latent_delta[:, index : index + 1])
        return torch.cat(edited_groups, dim=1)

    def _predict_guided_noise(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        image_condition: torch.Tensor,
        text_condition: torch.Tensor,
    ) -> torch.Tensor:
        zero_text = torch.zeros_like(text_condition)
        zero_image = torch.zeros_like(image_condition)

        model_input = torch.cat([noisy_latents, noisy_latents, noisy_latents], dim=0)
        model_timesteps = torch.cat([timesteps, timesteps, timesteps], dim=0)
        model_context = torch.cat([text_condition, zero_text, zero_text], dim=0)
        model_concat = torch.cat([image_condition, image_condition, zero_image], dim=0)
        eps = self.unet(
            torch.cat([model_input, model_concat], dim=1),
            model_timesteps,
            context=model_context,
        )
        eps_text, eps_image, eps_uncond = eps.chunk(3, dim=0)
        return eps_uncond + self.text_cfg_scale * (eps_text - eps_image) + self.image_cfg_scale * (
            eps_image - eps_uncond
        )

    def _predict_noise(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        image_condition: torch.Tensor,
        text_condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(
            torch.cat([noisy_latents, image_condition], dim=1),
            timesteps,
            context=text_condition,
        )

    @staticmethod
    def _predict_x0_from_noise(
        noisy_latents: torch.Tensor,
        pred_noise: torch.Tensor,
        alpha_t: torch.Tensor,
    ) -> torch.Tensor:
        alpha_t = alpha_t.float()
        return (noisy_latents.float() - torch.sqrt(1.0 - alpha_t) * pred_noise.float()) / torch.sqrt(alpha_t)

    def compute_next_frame_denoising_loss(
        self,
        x_start_feature_map: torch.Tensor,
        image_condition_feature_map: torch.Tensor,
        text_condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_start_feature_map.shape != image_condition_feature_map.shape:
            raise ValueError(
                "x_start_feature_map and image_condition_feature_map must share the same shape, "
                f"got {tuple(x_start_feature_map.shape)} and {tuple(image_condition_feature_map.shape)}."
            )

        runtime_dtype = self._prepare_runtime(x_start_feature_map.device)
        x_start_feature_map = x_start_feature_map.float()
        image_condition_feature_map = image_condition_feature_map.float()

        normalized_x_start, _, _ = self._normalize_feature_map(x_start_feature_map)
        normalized_image_condition, _, _ = self._normalize_feature_map(image_condition_feature_map)

        x_start = self._project_to_latents(normalized_x_start).to(dtype=runtime_dtype)
        image_condition = self._project_to_latents(normalized_image_condition).to(dtype=runtime_dtype)

        batch_size = x_start.size(0)
        timesteps = torch.randint(
            0,
            self.alphas_cumprod.numel(),
            (batch_size,),
            device=x_start_feature_map.device,
            dtype=torch.long,
        )
        alpha_t = self.alphas_cumprod.gather(0, timesteps).view(-1, 1, 1, 1)
        noise = torch.randn_like(x_start)
        noisy_latents = torch.sqrt(alpha_t).to(dtype=runtime_dtype) * x_start + torch.sqrt(1.0 - alpha_t).to(
            dtype=runtime_dtype
        ) * noise

        if text_condition is None:
            text_condition = self.dummy_text_condition.expand(batch_size, -1, -1)
        text_condition = text_condition.to(device=x_start_feature_map.device, dtype=runtime_dtype)

        autocast_enabled = x_start_feature_map.device.type == "cuda" and runtime_dtype in (torch.float16, torch.bfloat16)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=runtime_dtype)
            if autocast_enabled
            else nullcontext()
        )
        with autocast_context:
            pred_noise = self._predict_noise(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                image_condition=image_condition,
                text_condition=text_condition,
            )

        pred_x0 = self._predict_x0_from_noise(
            noisy_latents=noisy_latents,
            pred_noise=pred_noise,
            alpha_t=alpha_t,
        )
        decoded_pred_x0 = self._decode_from_latents(pred_x0, normalized_image_condition)
        decoded_target_x0 = self._decode_from_latents(x_start.float(), normalized_image_condition)

        feature_recon_loss = F.smooth_l1_loss(decoded_pred_x0, normalized_x_start)
        decoder_teacher_loss = F.smooth_l1_loss(decoded_target_x0, normalized_x_start)
        return feature_recon_loss + 0.25 * decoder_teacher_loss

    @torch.no_grad()
    def edit_feature_maps(self, feature_map: torch.Tensor) -> torch.Tensor:
        original_dtype = feature_map.dtype
        runtime_dtype = self._prepare_runtime(feature_map.device)

        normalized_feature_map, mean, std = self._normalize_feature_map(feature_map.float())
        image_condition = self._project_to_latents(normalized_feature_map)

        timestep = min(max(self.edit_timestep, 0), self.alphas_cumprod.numel() - 1)
        timesteps = torch.full(
            (image_condition.size(0),),
            timestep,
            device=feature_map.device,
            dtype=torch.long,
        )
        alpha_t = self.alphas_cumprod.gather(0, timesteps).view(-1, 1, 1, 1)

        image_condition = image_condition.to(dtype=runtime_dtype)
        text_condition = self.dummy_text_condition.expand(image_condition.size(0), -1, -1).to(
            device=feature_map.device,
            dtype=runtime_dtype,
        )
        noisy_latents = torch.sqrt(alpha_t).to(dtype=runtime_dtype) * image_condition + torch.sqrt(
            1.0 - alpha_t
        ).to(dtype=runtime_dtype) * torch.randn_like(image_condition)

        autocast_enabled = feature_map.device.type == "cuda" and runtime_dtype in (torch.float16, torch.bfloat16)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=runtime_dtype)
            if autocast_enabled
            else nullcontext()
        )
        with autocast_context:
            guided_noise = self._predict_guided_noise(
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                image_condition=image_condition,
                text_condition=text_condition,
            )

        pred_x0 = self._predict_x0_from_noise(
            noisy_latents=noisy_latents,
            pred_noise=guided_noise,
            alpha_t=alpha_t,
        )
        edited_latents = torch.lerp(image_condition.float(), pred_x0, self.output_blend)
        edited_feature_map = self._decode_from_latents(edited_latents.float(), normalized_feature_map)
        edited_feature_map = edited_feature_map * std + mean
        return edited_feature_map.to(dtype=original_dtype)

    @torch.no_grad()
    def edit_condition_feature_sequence(
        self,
        condition_feature: torch.Tensor,
        n_view: int,
        latent_height: int,
        latent_width: int,
        target_channels: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            condition_feature: [B, F, V*H*W*C]
        Returns:
            [B, F-1, V, H, W, C]
        """
        if condition_feature.ndim != 3:
            raise ValueError(f"Expected [B, F, V*H*W*C], got {tuple(condition_feature.shape)}")

        if target_channels is None:
            denom = n_view * latent_height * latent_width
            if condition_feature.size(-1) % denom != 0:
                raise ValueError(
                    f"Cannot infer channel count from {tuple(condition_feature.shape)} with "
                    f"n_view={n_view}, latent_height={latent_height}, latent_width={latent_width}."
                )
            target_channels = condition_feature.size(-1) // denom

        structured = rearrange(
            condition_feature,
            "b f (v h w c) -> b f v h w c",
            v=n_view,
            h=latent_height,
            w=latent_width,
            c=target_channels,
        )
        if structured.size(1) <= 1:
            return structured[:, :0]

        structured = structured[:, :-1].contiguous()
        bsz, frames, views, _, _, channels = structured.shape
        feature_map_batch = rearrange(structured, "b f v h w c -> (b f v) c h w")

        edited_chunks = []
        for feature_chunk in feature_map_batch.split(self.chunk_size, dim=0):
            edited_chunks.append(self.edit_feature_maps(feature_chunk))
        edited_feature_maps = torch.cat(edited_chunks, dim=0)

        return rearrange(
            edited_feature_maps,
            "(b f v) c h w -> b f v h w c",
            b=bsz,
            f=frames,
            v=views,
            c=channels,
        )

    def compute_sequence_denoising_loss(
        self,
        condition_feature: torch.Tensor,
        n_view: int,
        latent_height: int,
        latent_width: int,
        target_channels: Optional[int] = None,
        action_queries: Optional[torch.Tensor] = None,
        frame_pair_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Train on adjacent-frame transitions:
          - x_start = frame[t+1] condition feature
          - image condition = frame[t] condition feature
        Args:
            condition_feature: [B, F, V*H*W*C]
        Returns:
            Scalar denoising loss.
        """


        structured = rearrange(
            condition_feature,
            "b f (v h w c) -> b f v h w c",
            v=n_view,
            h=latent_height,
            w=latent_width,
            c=target_channels,
        )
        if structured.size(1) <= 1:
            return condition_feature.new_zeros(())

        num_frame_pairs = structured.size(1) - 1
        image_condition_sequence = structured[:, :-1]
        x_start_sequence = structured[:, 1:]
        if frame_pair_indices is not None:
            frame_pair_indices = torch.as_tensor(frame_pair_indices, device=structured.device, dtype=torch.long)
            if frame_pair_indices.numel() == 0:
                return condition_feature.new_zeros(())
            if frame_pair_indices.min().item() < 0 or frame_pair_indices.max().item() >= num_frame_pairs:
                raise ValueError(
                    f"frame_pair_indices must be within [0, {num_frame_pairs}), "
                    f"got {frame_pair_indices.detach().cpu().tolist()}."
                )
            image_condition_sequence = image_condition_sequence.index_select(1, frame_pair_indices)
            x_start_sequence = x_start_sequence.index_select(1, frame_pair_indices)

        image_condition_feature_map = rearrange(
            image_condition_sequence,
            "b f v h w c -> (b f v) c h w",
        ).contiguous()
        x_start_feature_map = rearrange(
            x_start_sequence,
            "b f v h w c -> (b f v) c h w",
        ).contiguous()

        selected_frame_pairs = image_condition_sequence.size(1)
        expected_pairs = structured.size(0) * selected_frame_pairs * structured.size(2)

        text_condition = None
        if action_queries is not None:
            text_condition = self._build_frame_text_condition_from_action_queries(
                action_queries=action_queries,
                num_condition_frames=num_frame_pairs,
            )
            if frame_pair_indices is not None:
                text_condition = text_condition.index_select(1, frame_pair_indices)
            text_condition = (
                text_condition[:, :, None]
                .expand(-1, -1, structured.size(2), -1, -1)
                .reshape(expected_pairs, self.text_context_tokens, self.text_context_dim)
            )

        return self.compute_next_frame_denoising_loss(
            x_start_feature_map=x_start_feature_map,
            image_condition_feature_map=image_condition_feature_map,
            text_condition=text_condition,
        )
