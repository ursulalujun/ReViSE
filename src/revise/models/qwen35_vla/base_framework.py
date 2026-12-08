"""Minimal baseframework shell for the verbatim Qwen_GR00T port.

starVLA's full base_framework.py has a registry, auto-import, compute_loss
dispatch, and a `from_pretrained` loader. None of that is required for
weight-identity — only `baseframework(PreTrainedModel)` with a no-arg
`__init__(hf_config=PretrainedConfig())` is needed so `Qwen_GR00T` can
inherit and call `super().__init__()`.
"""

from transformers import PretrainedConfig, PreTrainedModel


class baseframework(PreTrainedModel):
    """Lightweight base class — only carries PreTrainedModel plumbing."""

    def __init__(self, hf_config=None) -> None:
        if hf_config is None:
            hf_config = PretrainedConfig()
        super().__init__(hf_config)
