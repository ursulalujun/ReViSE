"""Trimmed copy of starVLA/model/framework/share_tools.py.

Helpers kept for the Qwen3-starVLA port:
    - merge_framework_config(default_config_cls, cfg)
    - apply_config_compat(cfg, *, strict=False)
    - populate_layerwise_dit_cfg(cfg, *, dit_hidden_dim, num_dit_layers)
    - apply_vlm_freeze(framework, *, freeze)
"""

import contextlib
import logging

import torch.nn as nn

logger = logging.getLogger(__name__)

CONFIG_VERSION = "0.21"


def merge_framework_config(default_config_cls, cfg):
    """Merge a framework's default config (dataclass) with the incoming YAML config.

    YAML values override dataclass defaults; extra YAML keys are preserved.
    Only touches cfg.framework sub-tree.
    """
    import dataclasses

    from omegaconf import DictConfig, OmegaConf

    defaults_instance = default_config_cls()
    defaults_dict = dataclasses.asdict(defaults_instance)
    defaults_omega = OmegaConf.create(defaults_dict)

    if hasattr(cfg, "framework"):
        yaml_fw = cfg.framework
        if hasattr(yaml_fw, "_cfg"):
            yaml_fw = yaml_fw._cfg
        if not isinstance(yaml_fw, DictConfig):
            yaml_fw = OmegaConf.create(yaml_fw if isinstance(yaml_fw, dict) else {})
    else:
        yaml_fw = OmegaConf.create({})

    merged_fw = OmegaConf.merge(defaults_omega, yaml_fw)

    if hasattr(cfg, "_cfg") and isinstance(cfg._cfg, DictConfig):
        cfg._cfg.framework = merged_fw
        if hasattr(cfg, "_children") and "framework" in cfg._children:
            old_accessed = cfg._children["framework"]._local_accessed.copy()
            del cfg._children["framework"]
            new_child = cfg.framework
            new_child._local_accessed.update(old_accessed)
    elif isinstance(cfg, DictConfig):
        cfg.framework = merged_fw
    else:
        try:
            cfg.framework = merged_fw
        except Exception:
            logger.warning("Could not write merged framework config back to cfg.")

    return cfg


def apply_config_compat(cfg, *, strict: bool = False):
    """Normalise a starVLA training config to version_id 0.21 schema.

    Idempotent. Fills: action_horizon <-> future_action_window_size,
    diffusion_model_cfg.output_dim <- hidden_size,
    diffusion_model_cfg.cross_attention_dim <- qwenvl.vl_hidden_dim,
    action_hidden_dim <- hidden_size, past_action_window_size default 0.
    """
    from omegaconf import OmegaConf

    if cfg is None:
        return cfg

    src_version = OmegaConf.select(cfg, "version_id", default=None)

    am_path = "framework.action_model"
    am = OmegaConf.select(cfg, am_path, default=None)
    if am is not None:
        ah = OmegaConf.select(am, "action_horizon", default=None)
        fw = OmegaConf.select(am, "future_action_window_size", default=None)

        if ah is None and fw is not None:
            ah = int(fw) + 1
            OmegaConf.update(cfg, f"{am_path}.action_horizon", ah, force_add=True)
        elif ah is not None and fw is None:
            fw = int(ah) - 1
            OmegaConf.update(
                cfg, f"{am_path}.future_action_window_size", fw, force_add=True
            )
        elif ah is not None and fw is not None and int(ah) != int(fw) + 1:
            msg = (
                f"[apply_config_compat] inconsistent action_horizon={ah} vs "
                f"future_action_window_size={fw}; expected action_horizon == future + 1."
            )
            if strict:
                raise ValueError(msg)
            logger.warning(msg)
            OmegaConf.update(
                cfg, f"{am_path}.future_action_window_size", int(ah) - 1, force_add=True
            )

        dm_path = f"{am_path}.diffusion_model_cfg"
        dm = OmegaConf.select(cfg, dm_path, default=None)
        if dm is not None:
            hidden_size = OmegaConf.select(am, "hidden_size", default=None)
            if (
                OmegaConf.select(dm, "output_dim", default=None) is None
                and hidden_size is not None
            ):
                OmegaConf.update(
                    cfg, f"{dm_path}.output_dim", int(hidden_size), force_add=True
                )

            if OmegaConf.select(dm, "cross_attention_dim", default=None) is None:
                vl_hidden = OmegaConf.select(
                    cfg, "framework.qwenvl.vl_hidden_dim", default=None
                )
                if vl_hidden is not None:
                    OmegaConf.update(
                        cfg,
                        f"{dm_path}.cross_attention_dim",
                        int(vl_hidden),
                        force_add=True,
                    )

        if OmegaConf.select(am, "action_hidden_dim", default=None) is None:
            hidden_size = OmegaConf.select(am, "hidden_size", default=None)
            if hidden_size is not None:
                OmegaConf.update(
                    cfg,
                    f"{am_path}.action_hidden_dim",
                    int(hidden_size),
                    force_add=True,
                )

        if OmegaConf.select(am, "past_action_window_size", default=None) is None:
            OmegaConf.update(
                cfg, f"{am_path}.past_action_window_size", 0, force_add=True
            )

    if src_version != CONFIG_VERSION:
        try:
            OmegaConf.update(cfg, "version_id", CONFIG_VERSION, force_add=True)
        except Exception:
            with contextlib.suppress(Exception):
                cfg.version_id = CONFIG_VERSION

    return cfg


def populate_layerwise_dit_cfg(
    cfg,
    *,
    dit_hidden_dim: int,
    num_dit_layers: int,
    dit_cross_dim: int | None = None,
):
    """Populate ``framework.action_model.diffusion_model_cfg`` with the DiT shape
    fields required by ``LayerwiseFlowmatchingActionHead``.

    Default behaviour (``dit_cross_dim is None``) is the verbatim starVLA port:
    DiT runs at ``dit_hidden_dim`` and the encoder is fed at the same dim
    (no projection between VLM and DiT).

    When ``dit_cross_dim`` is set, the framework is responsible for projecting
    each per-layer VLM tensor down to ``dit_cross_dim`` *before* it reaches the
    DiT. The DiT itself runs entirely at ``dit_cross_dim``.

    Fields written (override any stale YAML values):
        - num_layers           = num_dit_layers
        - input_embedding_dim  = dit_cross_dim or dit_hidden_dim
        - cross_attention_dim  = dit_cross_dim or dit_hidden_dim
        - num_attention_heads  = input_embedding_dim // attention_head_dim
                                 (uses existing attention_head_dim if set, else 64)
    """
    if dit_cross_dim is not None and int(dit_cross_dim) <= 0:
        raise ValueError(
            f"dit_cross_dim must be positive when set, got {dit_cross_dim!r}"
        )

    dit_internal = (
        int(dit_cross_dim) if dit_cross_dim is not None else int(dit_hidden_dim)
    )

    dit_cfg = cfg.framework.action_model.diffusion_model_cfg
    head_dim = dit_cfg.get("attention_head_dim", None) or 64
    dit_cfg.attention_head_dim = head_dim
    dit_cfg.num_layers = int(num_dit_layers)
    dit_cfg.input_embedding_dim = dit_internal
    dit_cfg.cross_attention_dim = dit_internal
    dit_cfg.num_attention_heads = dit_internal // int(head_dim)
    return dit_cfg


def apply_vlm_freeze(framework: nn.Module, *, freeze: bool) -> None:
    """Freeze/unfreeze the VLM submodule of a Qwen3-starVLA framework in place.

    When ``freeze`` is True, sets ``requires_grad=False`` on every parameter of
    ``framework.qwen_vl_interface`` and pins the submodule to ``.eval()``
    (no Dropout, no BN running-stat updates). The trainer's per-step
    ``model.train()`` will reset this — the framework's own ``train()``
    override is responsible for re-pinning eval after super().train().

    When ``freeze`` is False, this is a no-op on the parameter / eval state
    (callers should not flip a previously-frozen model back on; the
    requires_grad/eval state is owned by the framework's __init__ + train()
    override).

    Always logs trainable / total parameter counts on the framework so the
    actual numbers are visible regardless of ``freeze``. Counts are printed
    in raw form (with thousands separators) to surface fine-grained
    differences.
    """
    if freeze:
        vlm = framework.qwen_vl_interface
        vlm.requires_grad_(False)
        vlm.eval()

    n_total = sum(p.numel() for p in framework.parameters())
    n_train = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    logger.info(
        "freeze_vlm=%s: trainable %s / total %s params",
        freeze,
        f"{n_train:,}",
        f"{n_total:,}",
    )
