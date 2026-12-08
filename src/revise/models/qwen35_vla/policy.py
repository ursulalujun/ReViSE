"""Qwen3.5-VLA with a layerwise flow-matching action head."""

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from revise.models.qwen35_vla.base_framework import baseframework
from revise.models.qwen35_vla.layerwise_action_header import (
    LayerwiseFlowmatchingActionHead,
    get_action_model,
)
from revise.models.qwen35_vla.qwen3_5_vl_interface import (
    _QWen3_5_VL_Interface,
)
from revise.models.qwen35_vla.share_tools import (
    apply_vlm_freeze,
    merge_framework_config,
    populate_layerwise_dit_cfg,
)

IGNORE_INDEX = -100

logger = logging.getLogger(__name__)


def _build_qwen_vl_interface(config):
    return _QWen3_5_VL_Interface(config=config)


def _query_num_vl_layers(qwen_vl_interface) -> int:
    """Extract VLM transformer layer count for DiT depth.

    Tries (in order): ``model.config.text_config.num_hidden_layers``,
    ``model.config.num_hidden_layers``, runtime introspection of the language
    model's layer list. Raises if none are available.
    """
    cfg = qwen_vl_interface.model.config
    text_cfg = getattr(cfg, "text_config", None)
    if (
        text_cfg is not None
        and getattr(text_cfg, "num_hidden_layers", None) is not None
    ):
        return int(text_cfg.num_hidden_layers)
    if getattr(cfg, "num_hidden_layers", None) is not None:
        return int(cfg.num_hidden_layers)
    inner = getattr(qwen_vl_interface.model, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    layers = getattr(lm, "layers", None) if lm is not None else None
    if layers is not None:
        return int(len(layers))
    raise RuntimeError(
        "Cannot determine VLM transformer layer count from qwen_vl_interface."
    )


def _strided_layer_indices(num_vl_layers: int, stride: int) -> list[int]:
    """Pick VLM layer indices stepping back from the last layer.

    The last layer (``num_vl_layers - 1``) is always included. Result is
    returned in ascending order so it lines up with DiT block 0 → block N-1.

    ``stride=1`` reproduces the original ``hidden_states[-N:]`` slice exactly.
    """
    if num_vl_layers <= 0:
        raise ValueError(f"num_vl_layers must be positive, got {num_vl_layers}")
    if stride < 1:
        raise ValueError(f"vl_layer_stride must be >= 1, got {stride}")

    picks: list[int] = []
    idx = num_vl_layers - 1
    while idx >= 0:
        picks.append(idx)
        idx -= stride
    picks.reverse()
    return picks


@dataclass
class Qwen35VLADefaultConfig:
    """Policy defaults; the reference experiment overrides these in model_config."""

    name: str = "qwen35_vla"

    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct",
            "attn_implementation": "flash_attention_2",
            "vl_hidden_dim": 2048,
            "num_vl_layers": 36,
            # Pick every Nth VLM layer (counted back from the last). 1 = use
            # every layer, matching starVLA Pi default.
            "vl_layer_stride": 1,
            # If set, project each picked layer down to this dim before the DiT.
            # None = no projection, DiT runs at vl_hidden_dim (starVLA default).
            "vl_downsample_dim": None,
            # When True, freeze the VLM submodule: disables grads on all
            # qwen_vl_interface params and pins the submodule to .eval() even
            # after the trainer calls .train(). Default False keeps verbatim
            # starVLA training behaviour.
            "freeze_vlm": False,
            "compile_vit": False,
            "compile_llm": False,
        }
    )

    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "LayerwiseFM",
            "action_dim": 7,
            "state_dim": 7,
            "action_horizon": 16,
            "repeated_diffusion_steps": 2,
            "num_inference_timesteps": 4,
            # Gate runtime injection of `state` into the action head's forward.
            # `state_encoder` is built unconditionally (state_dim>0) so toggling
            # this does not change the parameter set / checkpoint shape.
            "use_state": False,
            "compile_dit": False,
        }
    )


class Qwen35VLA(baseframework):
    """Qwen3.5 vision-language-action policy.

    Components:
        - Qwen3.5-VL backbone for fused language/vision token embeddings.
        - Layer-wise cross-DiT flow-matching head fed by multi-layer VLM hidden states.
    """

    def __init__(
        self,
        config: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Merge framework defaults with YAML config (YAML wins on conflicts).
        self.config = merge_framework_config(Qwen35VLADefaultConfig, config)
        # ``use_state`` only gates the runtime injection of ``state`` into the
        # action head's forward. ``state_encoder`` is built unconditionally so
        # toggling this flag does not change the parameter set / checkpoint
        # shape.
        self._use_state = bool(
            self.config.framework.action_model.get("use_state", False)
        )
        self.qwen_vl_interface = _build_qwen_vl_interface(self.config)

        # Resolve VLM shape (hidden_size + transformer layer count) at runtime.
        llm_hidden_size = int(self.qwen_vl_interface.model.config.hidden_size)
        num_vl_layers = _query_num_vl_layers(self.qwen_vl_interface)
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers

        # New (forge-side) knobs, with starVLA-compatible defaults.
        vl_layer_stride = int(
            self.config.framework.qwenvl.get("vl_layer_stride", 1) or 1
        )
        vl_downsample_dim = self.config.framework.qwenvl.get("vl_downsample_dim", None)
        if vl_downsample_dim is not None:
            vl_downsample_dim = int(vl_downsample_dim)

        self._vl_layer_indices: list[int] = _strided_layer_indices(
            num_vl_layers=num_vl_layers, stride=vl_layer_stride
        )
        self._vl_downsample_dim: int | None = vl_downsample_dim
        num_dit_layers = len(self._vl_layer_indices)

        # DiT runs at the LLM hidden size (no compression) by default.
        # When vl_downsample_dim is set, the action head's encoder_proj
        # projects each per-layer VLM tensor down to that dim *before* it
        # reaches the DiT, and the DiT itself runs entirely at vl_downsample_dim.
        populate_layerwise_dit_cfg(
            self.config,
            dit_hidden_dim=llm_hidden_size,
            num_dit_layers=num_dit_layers,
            dit_cross_dim=vl_downsample_dim,
        )

        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(
            config=self.config
        )

        # Per-layer encoder projection lives inside the action head module so
        # the existing two-group LR policy (qwen_vl_interface vs action_model)
        # automatically covers it — no third optimizer group needed.
        # starVLA Pi checkpoints (no projection) keep loading strict=True with
        # the default config (vl_downsample_dim=None ⇒ encoder_proj stays None).
        if vl_downsample_dim is not None:
            # Match the VLM's weight dtype so the cross-attention sees a
            # consistent dtype on encoder_hidden_states. Mirrors libra_pytorch
            # which casts extra_vision_proj to paligemma's dtype.
            target_dtype = self.qwen_vl_interface.model.dtype
            self.action_model.build_encoder_proj(
                in_dim=llm_hidden_size,
                out_dim=vl_downsample_dim,
                num_layers=num_dit_layers,
                target_dtype=target_dtype,
            )

        # Store Action Expert parameters in BF16; timestep conditioning opts
        # into FP32 locally inside LayerwiseFlowmatchingActionHead.
        self.action_model.to(dtype=torch.bfloat16)

        self.action_horizon = int(self.config.framework.action_model.action_horizon)

        self._freeze_vlm = bool(self.config.framework.qwenvl.get("freeze_vlm", False))
        apply_vlm_freeze(self, freeze=self._freeze_vlm)

        self._maybe_compile_dit()

        # knowledge_isolation: detach VLM hidden states before the action head so
        # continuous-action loss gradient does NOT flow into the VLM.  VLM is then
        # trained only via the VQA / FAST token branch.
        self._knowledge_isolation = bool(
            self.config.framework.get("knowledge_isolation", False)
        )

    def _maybe_compile_dit(self) -> None:
        if not self.config.framework.action_model.get("compile_dit", False):
            return
        target_fn = getattr(self.action_model, "_forward_core", None)
        if target_fn is None:
            logger.warning(
                "[COMPILE] action_model has no _forward_core; leaving DiT eager."
            )
            return
        mode = "reduce-overhead"
        dynamic = False
        fullgraph = True
        self.action_model._forward_core = torch.compile(
            target_fn, mode=mode, dynamic=dynamic, fullgraph=fullgraph
        )
        logger.warning(
            "[COMPILE] torch.compile DiT _forward_core "
            "(mode=%s, dynamic=%s, fullgraph=%s)",
            mode,
            dynamic,
            fullgraph,
        )

    def train(self, mode: bool = True):
        """Re-pin qwen_vl_interface to eval when freeze_vlm is set.

        The forge trainer calls ``model.train()`` per step, which would re-arm
        Dropout / BN running stats on the VLM. Mirrors yolo_model.py's
        train() override pattern.
        """
        super().train(mode)
        if mode and getattr(self, "_freeze_vlm", False):
            self.qwen_vl_interface.eval()
        return self

    def _gather_vl_embs_list(self, qwenvl_outputs) -> list:
        """Pick strided VLM layers, optionally projected to ``vl_downsample_dim``."""
        all_hidden = qwenvl_outputs.hidden_states
        # ``hidden_states`` is a tuple of length ``num_vl_layers + 1`` (the
        # leading entry is the embedding output). Layer index ``i`` (0-based on
        # transformer blocks) lives at ``all_hidden[i + 1]``.
        picked = [all_hidden[i + 1] for i in self._vl_layer_indices]
        encoder_proj = self.action_model.encoder_proj
        if encoder_proj is None:
            return picked
        return [proj(h) for proj, h in zip(encoder_proj, picked, strict=True)]

    @staticmethod
    def _build_vl_attention_mask(
        qwen_inputs: dict, ref_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Convert HF ``attention_mask`` (1=keep, 0=mask) to a bool mask aligned
        to ``ref_hidden``'s sequence length.

        Qwen3-VL / Qwen3.5-VL's ``apply_chat_template(tokenize=True, ...)``
        already expands ``<image>`` placeholders into per-patch tokens, so the
        returned ``attention_mask`` has the same sequence length as the LM
        ``hidden_states``. Mismatch ⇒ fail-fast (would silently corrupt
        cross-attn).
        """
        mask = qwen_inputs["attention_mask"]
        if mask.shape[1] != ref_hidden.shape[1]:
            raise RuntimeError(
                f"VLM attention_mask seq_len {mask.shape[1]} != hidden_states "
                f"seq_len {ref_hidden.shape[1]}; cross-attn mask alignment is "
                "broken. Check transformers / processor version."
            )
        return mask.to(dtype=torch.bool)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Training forward for dataloader-built Qwen processor inputs."""
        qwen_inputs = batch["qwen_inputs"]
        actions = batch["actions"]
        action_mask_tensor = batch["action_mask"]
        state = batch.get("state") if self._use_state else None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            vl_embs_list = self._gather_vl_embs_list(qwenvl_outputs)
            base_hidden = vl_embs_list[-1]
            vl_attention_mask = self._build_vl_attention_mask(
                qwen_inputs, ref_hidden=qwenvl_outputs.hidden_states[-1]
            )

        if self._knowledge_isolation:
            # Stop action-loss gradient from updating the VLM.
            vl_embs_list = [h.detach() for h in vl_embs_list]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = actions.to(device=base_hidden.device, dtype=base_hidden.dtype)
            actions_target = actions[:, -self.action_horizon :, :]

            action_mask_tensor = action_mask_tensor.to(
                device=base_hidden.device, dtype=torch.bool
            )

            repeated_diffusion_steps = (
                self.config.framework.action_model.get("repeated_diffusion_steps", 4)
                if self.config and hasattr(self.config, "framework")
                else 4
            )
            actions_target_repeated = actions_target.repeat(
                repeated_diffusion_steps, 1, 1
            )
            vl_embs_list_repeated = [
                h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list
            ]
            vl_attention_mask_repeated = vl_attention_mask.repeat(
                repeated_diffusion_steps, 1
            )
            action_mask_repeated = action_mask_tensor.repeat(
                repeated_diffusion_steps, 1
            )

            state_repeated = None
            if state is not None:
                state = state.to(device=base_hidden.device, dtype=base_hidden.dtype)
                if state.dim() == 2:
                    state = state.unsqueeze(1)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(
                vl_embs_list_repeated,
                actions_target_repeated,
                state_repeated,
                encoder_attention_mask=vl_attention_mask_repeated,
                action_mask=action_mask_repeated,
            )

        return {"action_loss": action_loss}

    def predict_action_tensor(
        self,
        *,
        qwen_inputs: dict[str, torch.Tensor],
        state: torch.Tensor | np.ndarray | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the tensor-only Qwen-VL and action-head inference path.

        ``qwen_inputs`` must be produced upstream by
        ``QwenVLChatTemplateTransform`` and batched by ``QwenVLBatchCollator``
        when needed, matching the training ``forward`` contract. ``noise=None``
        deliberately leaves sampling to the action head for runtime deployment.

        This is the single model boundary shared by task-flow inference, the
        decomposed Line 2 path, ONNX export, and Genie Store's wrapper.  Keeping
        Qwen-VL execution and its derived cross-attention mask here prevents
        those callers from drifting apart.
        """
        device = self.qwen_vl_interface.model.device
        qwen_inputs = {
            key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in qwen_inputs.items()
        }

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            vl_embs_list = self._gather_vl_embs_list(qwenvl_outputs)
            base_hidden = vl_embs_list[-1]
            vl_attention_mask = self._build_vl_attention_mask(
                qwen_inputs, ref_hidden=qwenvl_outputs.hidden_states[-1]
            )

        if self._use_state and state is not None:
            # state may be numpy (deploy) or a tensor (eval collator); normalize
            # to a (B, 1, s) tensor on device.
            state = torch.as_tensor(state).to(
                device=base_hidden.device, dtype=base_hidden.dtype
            )
            if state.dim() == 1:
                state = state.unsqueeze(0)
            if state.dim() == 2:
                state = state.unsqueeze(1)
        else:
            state = None

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                vl_embs_list,
                state,
                encoder_attention_mask=vl_attention_mask,
                noise=noise,
            )

        return pred_actions

    @torch.inference_mode()
    def predict_action(
        self,
        *,
        qwen_inputs: dict[str, torch.Tensor],
        state: torch.Tensor | np.ndarray | None = None,
        noise: torch.Tensor | None = None,
    ) -> dict[str, np.ndarray]:
        """Run deployment inference and return host-side normalized actions."""
        pred_actions = self.predict_action_tensor(
            qwen_inputs=qwen_inputs,
            state=state,
            noise=noise,
        )
        return {"normalized_actions": pred_actions.detach().cpu().numpy()}
