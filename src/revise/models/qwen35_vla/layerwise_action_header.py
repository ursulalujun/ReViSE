# Copyright 2025 starVLA community. All rights reserved.
# Verbatim port of starVLA/model/modules/action_model/LayerwiseFM_ActionHeader.py
"""Layer-wise cross-attention DiT flow-matching action head.

NOTE on configuration boundary:
    This module is intentionally decoupled from any specific VLM backbone.
    It ONLY reads from ``global_config.framework.action_model`` (and its
    ``diffusion_model_cfg`` sub-tree). The policy (``Qwen35VLA``) is
    responsible for populating ``diffusion_model_cfg`` with the correct DiT
    shape **before** calling ``get_action_model``:

        diffusion_model_cfg.num_layers           = <DiT depth>
        diffusion_model_cfg.input_embedding_dim  = <DiT internal hidden>
        diffusion_model_cfg.cross_attention_dim  = <DiT internal hidden>
        diffusion_model_cfg.num_attention_heads  = input_embedding_dim // attention_head_dim

    See ``share_tools.populate_layerwise_dit_cfg`` for the helper.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from revise.models.qwen35_vla.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from revise.models.qwen35_vla.flow_matching_head.cross_attention_dit import (
    BasicTransformerBlock,
    DiT,
)


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MLP(nn.Module):
    """Pi-variant MLP: 2-arg signature with default hidden=1024, output=2048.

    Distinct from gr00t_action_header.MLP (3-arg signature). Kept local so
    state_dict keys match starVLA Pi checkpoints byte-for-byte.
    """

    def __init__(self, input_dim, hidden_dim=1024, output_dim=2048):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        B, T, _ = actions.shape

        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        a_emb = self.layer1(actions)
        with torch.autocast("cuda", dtype=torch.float32):
            tau_emb = self.pos_encoding(timesteps)

        x = torch.cat([a_emb.float(), tau_emb], dim=-1)
        x = swish(self.layer2(x))
        x = self.layer3(x)
        return x


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size=1024, num_embodiments=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        B, T, _ = actions.shape

        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        a_emb = self.W1(actions, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head."""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(
        default=1024, metadata={"help": "Input embedding dimension."}
    )
    max_seq_len: int = field(default=1024, metadata={"help": "Maximum Sequence Length"})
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
    max_num_embodiments: int = field(
        default=32, metadata={"help": "Number of embodiments."}
    )
    tune_projector: bool = field(
        default=True, metadata={"help": "Whether to tune the projector."}
    )
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(
        default=1.0, metadata={"help": "Detection coefficient."}
    )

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


# Default DiT config for Qwen2.5-VL (overridden at runtime by populate_layerwise_dit_cfg).
DiTConfig = {
    "num_layers": 36,
    "input_embedding_dim": 2048,
    "attention_head_dim": 64,
    "num_attention_heads": 32,
}


def _action_self_attention_positions(
    num_layers: int, interval: int | None
) -> list[int]:
    """Return 1-based cross-attention layer counts followed by self-attn."""
    if interval is None:
        return []
    interval = int(interval)
    if interval <= 0:
        raise ValueError(
            "action_self_attention_interval must be a positive integer or None, "
            f"got {interval}."
        )
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")

    positions = list(range(interval, num_layers + 1, interval))
    if not positions or positions[-1] != num_layers:
        positions.append(num_layers)
    return positions


class LayerwiseFlowmatchingActionHead(nn.Module):
    """Layer-wise cross-attention DiT action head."""

    def __init__(
        self,
        global_config,
        **kwargs,
    ):
        super().__init__()
        action_config = global_config.framework.action_model
        diffusion_model_cfg = action_config.diffusion_model_cfg

        # Pure consumer: trust diffusion_model_cfg. Apply DiTConfig only as a
        # fallback for keys the framework forgot to set.
        for k, v in DiTConfig.items():
            if diffusion_model_cfg.get(k, None) is None:
                diffusion_model_cfg[k] = v

        # Build a plain dict view and drop framework-side hints that are NOT
        # DiT constructor kwargs (e.g. `action_dit_hidden_dim`).
        _DIT_NON_KWARGS = {"action_dit_hidden_dim", "action_self_attention_interval"}
        diffusion_model_cfg_kwargs = {
            k: v for k, v in diffusion_model_cfg.items() if k not in _DIT_NON_KWARGS
        }

        self.input_embedding_dim = diffusion_model_cfg_kwargs["input_embedding_dim"]
        self.model = DiT(**diffusion_model_cfg_kwargs)
        self.action_self_attention_positions = _action_self_attention_positions(
            num_layers=len(self.model.transformer_blocks),
            interval=diffusion_model_cfg.get("action_self_attention_interval", None),
        )
        self._action_self_attention_position_to_block_idx = {
            position: block_idx
            for block_idx, position in enumerate(self.action_self_attention_positions)
        }
        self.action_self_attention_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.model.inner_dim,
                    self.model.config.num_attention_heads,
                    self.model.config.attention_head_dim,
                    dropout=self.model.config.dropout,
                    activation_fn=self.model.config.activation_fn,
                    attention_bias=self.model.config.attention_bias,
                    upcast_attention=self.model.config.upcast_attention,
                    norm_type=self.model.config.norm_type,
                    norm_elementwise_affine=self.model.config.norm_elementwise_affine,
                    norm_eps=self.model.config.norm_eps,
                    positional_embeddings=self.model.config.positional_embeddings,
                    num_positional_embeddings=self.model.config.max_num_positional_embeddings,
                    final_dropout=self.model.config.final_dropout,
                    cross_attention_dim=None,
                )
                for _ in self.action_self_attention_positions
            ]
        )
        self.dit_out_hidden_size = self.input_embedding_dim
        self.action_dim = action_config.action_dim
        self.action_horizon = int(action_config.action_horizon)
        self.num_inference_timesteps = action_config.num_inference_timesteps

        self.state_encoder = (
            MLP(
                input_dim=action_config.state_dim,
                output_dim=self.input_embedding_dim,
            )
            if action_config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(
            action_dim=action_config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.input_embedding_dim,
            hidden_dim=1024,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(
            action_config.num_target_vision_tokens, self.input_embedding_dim
        )
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if action_config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                action_config.max_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(
            action_config.noise_beta_alpha, action_config.noise_beta_beta
        )
        self.num_timestep_buckets = action_config.num_timestep_buckets
        self.config = action_config

        # Optional per-VLM-layer encoder projection. starVLA Pi feeds the DiT
        # the VLM's already-RMSNormed last hidden state directly, so no
        # projection / norm is needed. When the framework requests downsampling
        # via ``build_encoder_proj``, we register a per-layer
        # LayerNorm + Linear module here so the cross-attn invariant
        # ("encoder_hidden_states is normalized") is preserved.
        self.encoder_proj: nn.ModuleList | None = None

    def build_encoder_proj(
        self,
        in_dim: int,
        out_dim: int,
        num_layers: int,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        """Register ``self.encoder_proj`` as ``num_layers`` independent
        ``nn.Linear`` blocks (one per picked VLM layer).

        starVLA Pi feeds DiT cross-attention raw transformer-block outputs
        (no norm); we keep the same convention here. ``target_dtype``
        (optional) casts the projection weights to match the VLM's weight
        dtype, mirroring ``model/base_model/pi/libra_pytorch.py``'s post-init
        dtype alignment.
        """
        blocks = []
        for _ in range(num_layers):
            ln_proj = nn.Linear(in_dim, out_dim)
            if target_dtype is not None:
                ln_proj = ln_proj.to(dtype=target_dtype)
            blocks.append(ln_proj)
        self.encoder_proj = nn.ModuleList(blocks)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.config.noise_s * (1 - sample)

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _run_layerwise_transformer(
        self,
        hidden_states: torch.Tensor,
        vl_embs_list: list[torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
        temb: torch.Tensor,
    ) -> torch.Tensor:
        if len(vl_embs_list) != len(self.model.transformer_blocks):
            raise ValueError(
                f"Expected {len(self.model.transformer_blocks)} VLM hidden-state "
                f"layers, got {len(vl_embs_list)}."
            )

        model_output = hidden_states
        for layer_idx, layer in enumerate(self.model.transformer_blocks):
            model_output = layer(
                hidden_states=model_output,
                encoder_hidden_states=vl_embs_list[layer_idx],
                encoder_attention_mask=encoder_attention_mask,
                temb=temb,
            )

            block_idx = self._action_self_attention_position_to_block_idx.get(
                layer_idx + 1
            )
            if block_idx is not None:
                model_output = self.action_self_attention_blocks[block_idx](
                    hidden_states=model_output,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
        return model_output

    def forward(
        self,
        vl_embs_list: list,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        action_mask: torch.Tensor = None,
    ):
        """vl_embs_list: list of torch.Tensor, each shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, D_action)
        encoder_attention_mask: optional bool tensor (B, seq_length), True=keep,
            False=mask. Applied to every per-layer cross-attn over vl_embs_list.
        action_mask: required bool tensor (B, D_action). True = real
            (supervised) action dim, False = layout-pad dim. The masked-MSE
            loss only averages over True positions, so non-contiguous pad
            layouts (e.g. LIBERO's franka_libero) are handled correctly
            instead of being included in the loss.
        """
        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(
            actions.shape[0], device=actions.device, dtype=actions.dtype
        )
        return self._forward_core(
            vl_embs_list,
            actions,
            noise,
            t,
            state=state,
            encoder_attention_mask=encoder_attention_mask,
            action_mask=action_mask,
        )

    def _forward_core(
        self,
        vl_embs_list: list,
        actions: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        action_mask: torch.Tensor = None,
    ):
        """Compile-friendly DiT core: takes pre-sampled noise + timestep `t` (B,)."""
        device = actions.device
        B, L, D = vl_embs_list[0].shape
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        # Embed state
        state_features = self.state_encoder(state) if state is not None else None

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )

        # Keep timestep conditioning in FP32 while the DiT main path uses BF16.
        with torch.autocast("cuda", dtype=torch.float32):
            temb = self.model.timestep_encoder(t_discretized)

        # Layerwise cross-attention with optional inserted action self-attention.
        model_output = self._run_layerwise_transformer(
            hidden_states=sa_embs,
            vl_embs_list=vl_embs_list,
            encoder_attention_mask=encoder_attention_mask,
            temb=temb,
        )

        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        if action_mask.dim() != 2:
            raise ValueError(
                f"action_mask must be 2-D (B, D_action), got shape "
                f"{tuple(action_mask.shape)}."
            )
        with torch.autocast("cuda", dtype=torch.float32):
            mask = action_mask[:, None, :].to(torch.float32)  # (B, 1, D)
            prediction_error = pred_actions.float() - velocity.float()
            squared_error = prediction_error.square()  # (B, T, D)
            weighted_error = squared_error * mask
            # Sum over True positions then divide by per-element True count, so
            # the loss magnitude matches the legacy ``valid_action_dim`` slicing
            # path when all True dims are contiguous.
            valid_element_count = mask.expand_as(squared_error).sum().clamp(min=1.0)
            loss = weighted_error.sum() / valid_element_count

        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs_list: list,
        state: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device

        if noise is None:
            actions = torch.randn(
                size=(batch_size, self.action_horizon, self.action_dim),
                dtype=vl_embs_list[0].dtype,
                device=device,
            )
        else:
            actions = noise

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self.state_encoder(state) if state is not None else None

        for t in range(num_steps):
            t_cont = t / float(num_steps)
            t_discretized_int = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(batch_size,),
                fill_value=t_discretized_int,
                device=device,
                dtype=torch.long,
            )

            action_features = self.action_encoder(actions, timesteps_tensor)

            if self.config.add_pos_embed:
                pos_ids = torch.arange(
                    action_features.shape[1], dtype=torch.long, device=device
                )
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(
                batch_size, -1, -1
            )
            sa_embs = (
                torch.cat((state_features, future_tokens, action_features), dim=1)
                if state_features is not None
                else torch.cat((future_tokens, action_features), dim=1)
            )

            with torch.autocast("cuda", dtype=torch.float32):
                temb = self.model.timestep_encoder(timesteps_tensor)

            model_output = self._run_layerwise_transformer(
                hidden_states=sa_embs,
                vl_embs_list=vl_embs_list,
                encoder_attention_mask=encoder_attention_mask,
                temb=temb,
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.action_horizon :]

            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """Factory: build LayerwiseFlowmatchingActionHead from global framework config."""
    return LayerwiseFlowmatchingActionHead(global_config=config)
