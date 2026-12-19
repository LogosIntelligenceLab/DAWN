# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with LogosVLA, e.g., "rm "].


from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from wam.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from wam.action_model.flow_matching_head.cross_attention_dit import DiT


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, match_input_dtype: bool = False):
        super().__init__()
        self.num_categories = num_categories
        self.input_size = input_dim
        self.output_size = hidden_dim
        self.match_input_dtype = match_input_dtype
        # For each category, we have separate weights and biases.
        self.fc = nn.Embedding(num_categories, hidden_dim * input_dim)
        self.bias = nn.Embedding(num_categories, hidden_dim)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.bias.weight)

    def forward(self, x, cat_ids):
        B = cat_ids.shape[0]
        squeeze_T = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze_T = True
        W = self.fc(cat_ids).view(B, self.input_size, self.output_size)
        b = self.bias(cat_ids).view(B, self.output_size)
        if self.match_input_dtype:
            W = W.to(x.dtype)
            b = b.to(x.dtype)
        y = torch.matmul(x, W) + b.view(B, 1, self.output_size)
        if squeeze_T:
            y = y.squeeze(1)
        return y

class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim, match_input_dtype: bool = False):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim, match_input_dtype=match_input_dtype)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class CategorySpecificActionEncoder(nn.Module):
    def __init__(self, num_categories, action_dim, hidden_size, match_input_dtype: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = CategorySpecificLinear(num_categories, action_dim, hidden_size, match_input_dtype=match_input_dtype)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        if timesteps.dim() == 2 and timesteps.shape[0] == B and timesteps.shape[1] == T:
            pass
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) or (B,T)."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x

class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        if timesteps.dim() == 2 and timesteps.shape[0] == B and timesteps.shape[1] == T:
            pass
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) or (B,T)."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    # --- Smoothness loss configs ---
    smooth_weight: float = field(default=0.0, metadata={"help": "Weight for global temporal smoothness (acceleration) loss on predicted actions."})
    transition_smooth_weight: float = field(default=0.0, metadata={"help": "Weight for prefix->new transition smoothness loss."})
    uniform_delay: bool = field(default=False, metadata={"help": "Use uniform delay sampling instead of exponentially decreasing."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-S": {"attention_head_dim": 32, "num_attention_heads": 16},
    "DiT-B": {"attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"attention_head_dim": 48, "num_attention_heads": 32},
}

class PATFlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.hidden_size = config.hidden_size
        self.full_config = full_config
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        config.diffusion_model_cfg.attention_head_dim = action_model_cfg['attention_head_dim']
        config.diffusion_model_cfg.num_attention_heads = action_model_cfg['num_attention_heads']
        self.input_embedding_dim = action_model_cfg['attention_head_dim'] * action_model_cfg['num_attention_heads']

        self.model = DiT(**config.diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
            match_input_dtype=True,
        ) if config.state_dim else None

        self.goal_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.goal_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
            match_input_dtype=True,
        )

        self.action_encoder = CategorySpecificActionEncoder(
            num_categories=config.max_num_embodiments,
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
            match_input_dtype=True,
        )
        self.action_decoder = CategorySpecificLinear(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.action_dim,
            match_input_dtype=True,
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self.rtc_enabled = bool((getattr(config, "max_delay", 0) or 0) > 0)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


    def forward(self, actions: torch.Tensor, state: torch.Tensor = None, vl_embs: torch.Tensor=None, goal: torch.Tensor = None, cat_ids: torch.Tensor = None, action_mask: torch.Tensor = None):
        """
        Train real-time chunking with a random prefix of already committed actions.
        Keep the prefix clean and apply flow matching to the remaining steps.


        vl_embs has shape (batch, sequence, feature_dim).
        actions has shape (batch, horizon, action_dim).
        """
        device = actions.device
        B, H = actions.shape[:2]

        if cat_ids is None:
            cat_ids = torch.zeros(B, dtype=torch.long, device=device)

        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None].expand(B, H, 1)

        # Sample the simulated execution delay per batch element.
        if self.rtc_enabled:
            if self.config.uniform_delay:
                delay = torch.randint(0, self.config.max_delay + 1, (B, 1, 1), device=device)
            else:
                w = torch.exp(torch.arange(self.config.max_delay, -1, -1, device=device, dtype=actions.dtype))
                w = w / w.sum()
                delay = torch.multinomial(w.expand(B, -1), num_samples=1).reshape(B, 1, 1)
        else:
            delay = torch.zeros(B, 1, 1, device=device, dtype=torch.long)

        prefix_mask = torch.arange(H, device=device)[None, :, None] < delay
        # A prefix at t = 1 stays clean throughout interpolation.
        t = torch.where(prefix_mask, 1.0, t)

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise
        # ===================================================================

        t_discretized = (t[:, :, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, cat_ids)

        state_features = self.state_encoder(state, cat_ids) if state is not None else None

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = torch.cat((state_features, action_features), dim=1) if state_features is not None else action_features

        t_discretized = torch.cat([torch.full_like(t_discretized[:, :1], self.num_timestep_buckets), t_discretized], dim=1) if state_features is not None else t_discretized
        temb = self.model.timestep_encoder(t_discretized)

        if goal is not None:
            goal_features = self.goal_encoder(goal, cat_ids)[:, None]
            temb = temb + goal_features

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            timestep=t_discretized,
            temb=temb,
            return_all_hidden_states=False,
        )

        pred  = self.action_decoder(model_output, cat_ids)
        pred_velocity = pred[:, -actions.shape[1] :]

        pred_actions = noisy_trajectory + (1 - t) * pred_velocity

        # Exclude committed actions from the velocity loss.
        mask = torch.logical_not(prefix_mask).expand_as(pred_velocity)
        if action_mask is not None:
            mask = mask & action_mask
        velocity_loss = ((pred_velocity - velocity) ** 2)
        velocity_loss = (velocity_loss * mask).sum() / (mask.sum() + 1e-8)

        loss_dict = {"velocity_loss": velocity_loss}
        total_loss = velocity_loss

        # Penalize abrupt acceleration across the prefix boundary.
        if self.config.transition_smooth_weight > 0 and self.rtc_enabled:
            accel = pred_actions[:, 2:] - 2 * pred_actions[:, 1:-1] + pred_actions[:, :-2]  # (B, H-2, D)
            delay_flat = delay.reshape(B)
            step_idx = torch.arange(H - 2, device=device).unsqueeze(0).expand(B, -1)
            boundary_weight = torch.zeros(B, H - 2, device=device)
            for offset in range(-1, 2):
                target = delay_flat.unsqueeze(1) + offset - 1
                boundary_weight += (step_idx == target).float()
            boundary_weight = boundary_weight.unsqueeze(-1)
            valid = (delay_flat > 0).float().unsqueeze(1).unsqueeze(2)
            transition_loss = (accel ** 2 * boundary_weight * valid).sum() / (boundary_weight.sum() * valid.sum() / B + 1e-8)
            loss_dict["transition_smooth_loss"] = transition_loss
            total_loss = total_loss + self.config.transition_smooth_weight * transition_loss

        # Penalize acceleration across the full sequence.
        if self.config.smooth_weight > 0:
            accel = pred_actions[:, 2:] - 2 * pred_actions[:, 1:-1] + pred_actions[:, :-2]
            smooth_mask = mask[:, 2:]
            if smooth_mask.shape[1] > accel.shape[1]:
                smooth_mask = smooth_mask[:, :accel.shape[1]]
            smooth_loss = (accel ** 2 * smooth_mask).sum() / (smooth_mask.sum() + 1e-8)
            loss_dict["smooth_loss"] = smooth_loss
            total_loss = total_loss + self.config.smooth_weight * smooth_loss

        loss_dict["total_loss"] = total_loss
        return loss_dict

    @torch.no_grad()
    def predict_action(self, state: torch.Tensor = None, vl_embs: torch.Tensor=None, goal: torch.Tensor = None, cat_ids: torch.Tensor = None, action_mask: torch.Tensor = None, actions_prefix: torch.Tensor = None, delay=None) -> torch.Tensor:
        """
        Generate a chunk using flow matching. If actions_prefix is supplied,
        keep those committed actions fixed and denoise only the remaining steps.
        """
        if goal is not None:
            batch_size = goal.shape[0]
            device = goal.device
        elif vl_embs is not None:
            batch_size = vl_embs.shape[0]
            device = vl_embs.device
        elif state is not None:
            batch_size = state.shape[0]
            device = state.device
        else:
            raise ValueError("At least one of goal, vl_embs, or state must be provided to determine batch size.")

        action_dtype = self.dtype
        if goal is not None:
            goal = goal.to(device=device, dtype=action_dtype)
        if vl_embs is not None:
            vl_embs = vl_embs.to(device=device, dtype=action_dtype)
        if state is not None:
            state = state.to(device=device, dtype=action_dtype)
        if actions_prefix is not None:
            actions_prefix = actions_prefix.to(device=device, dtype=action_dtype)

        if cat_ids is None:
            cat_ids = torch.zeros(batch_size, dtype=torch.long, device=device)

        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=action_dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        num_timestep_buckets = self.num_timestep_buckets
        timestep_template = torch.empty((batch_size, self.action_horizon), dtype=torch.long, device=device)
        state_timestep_prefix = None

        if self.rtc_enabled and actions_prefix is not None:
            if actions_prefix.shape[0] != batch_size:
                raise ValueError(
                    f"actions_prefix batch size {actions_prefix.shape[0]} does not match conditioning batch size {batch_size}."
                )
            actions_prefix = actions_prefix.to(device=device, dtype=actions.dtype)
            actions_prefix = actions_prefix[:, : self.action_horizon]
            prefix_len = actions_prefix.shape[1]
            if delay is None:
                delay_tensor = torch.full((batch_size,), prefix_len, dtype=torch.long, device=device)
            elif isinstance(delay, torch.Tensor):
                delay_tensor = delay.to(device=device, dtype=torch.long).reshape(-1)
                if delay_tensor.numel() == 1:
                    delay_tensor = delay_tensor.expand(batch_size)
                elif delay_tensor.numel() != batch_size:
                    raise ValueError(
                        f"delay has {delay_tensor.numel()} values but batch size is {batch_size}."
                    )
            else:
                delay_tensor = torch.full((batch_size,), int(delay), dtype=torch.long, device=device)
            delay_tensor = delay_tensor.clamp(min=0, max=prefix_len)
            actions_prefix = F.pad(actions_prefix, (0, 0, 0, self.action_horizon - actions_prefix.shape[1]), mode='constant', value=0.0)
            # Keep the committed steps fixed during each solver iteration.
            prefix_mask = (torch.arange(self.action_horizon, device=device)[None, :, None] < delay_tensor[:, None, None]).expand(batch_size, -1, -1)
            prefix_mask_2d = prefix_mask.squeeze(-1)
        else:
            actions_prefix = None
            prefix_mask = None
            prefix_mask_2d = None
        # ===================================================================

        state_features = self.state_encoder(state, cat_ids) if state is not None else None
        if state_features is not None:
            state_timestep_prefix = torch.full((batch_size, 1), num_timestep_buckets, dtype=torch.long, device=device)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(self.action_horizon, dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
        else:
            pos_embs = None

        if goal is not None:
            goal_features = self.goal_encoder(goal, cat_ids)[:, None]
        else:
            goal_features = None

        for t in range(num_steps):
            if actions_prefix is not None:
                actions = torch.where(prefix_mask, actions_prefix, actions)

            timestep_value = int((t / float(num_steps)) * num_timestep_buckets)
            timestep_template.fill_(timestep_value)
            # Prefix timesteps represent completed actions.
            if prefix_mask_2d is not None:
                timestep_template.masked_fill_(prefix_mask_2d, num_timestep_buckets)

            action_features = self.action_encoder(actions, timestep_template, cat_ids)

            if pos_embs is not None:
                action_features = action_features + pos_embs

            sa_embs = torch.cat((state_features, action_features), dim=1) if state_features is not None else action_features

            model_timesteps = torch.cat([state_timestep_prefix, timestep_template], dim=1) if state_features is not None else timestep_template
            temb = self.model.timestep_encoder(model_timesteps)
            if goal_features is not None:
                temb = temb + goal_features

            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=model_timesteps,
                temb=temb,
            )
            pred = self.action_decoder(model_output, cat_ids)

            pred_velocity = pred[:, -self.action_horizon :]

            actions = actions + dt * pred_velocity

        # Restore the exact committed values after the last Euler step.
        if actions_prefix is not None:
            actions = torch.where(prefix_mask, actions_prefix, actions)
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return PATFlowmatchingActionHead(
        full_config=config
    )
