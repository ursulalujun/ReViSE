from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from revise.models.qwen35_vla.policy import Qwen35VLA


def model_config(backbone, attention="flash_attention_2", liger=True):
    return OmegaConf.create(
        {
            "framework": {
                "name": "qwen35_vla",
                "qwenvl": {
                    "base_vlm": str(backbone),
                    "vlm_variant": "qwen35",
                    "attn_implementation": attention,
                    "use_liger_kernel": liger,
                    "vl_layer_stride": 1,
                    "vl_downsample_dim": 1280,
                    "freeze_vlm": False,
                    "compile_vit": False,
                    "compile_llm": False,
                },
                "action_model": {
                    "action_dim": 32,
                    "state_dim": 32,
                    "action_horizon": 30,
                    "use_state": True,
                    "add_pos_embed": True,
                    "max_seq_len": 1024,
                    "num_target_vision_tokens": 32,
                    "repeated_diffusion_steps": 8,
                    "noise_beta_alpha": 1.5,
                    "noise_beta_beta": 1.0,
                    "noise_s": 0.999,
                    "num_timestep_buckets": 1000,
                    "num_inference_timesteps": 4,
                    "compile_dit": False,
                    "diffusion_model_cfg": {
                        "dropout": 0.2,
                        "final_dropout": True,
                        "interleave_self_attention": False,
                        "action_self_attention_interval": 4,
                        "norm_type": "ada_norm",
                        "positional_embeddings": None,
                        "attention_head_dim": 64,
                        "output_dim": 1024,
                    },
                },
            }
        }
    )


def load_policy(backbone, checkpoint, attention="flash_attention_2", liger=True):
    model = Qwen35VLA(config=model_config(backbone, attention, liger))
    path = Path(checkpoint)
    state = load_file(path / "model.safetensors" if path.is_dir() else path)
    prefix = "_task_model._backbone."
    if all(name.startswith(prefix) for name in state):
        state = {name.removeprefix(prefix): value for name, value in state.items()}
    original = dict(model.named_parameters(remove_duplicate=False))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assigned = dict(model.named_parameters(remove_duplicate=False))
    aliases = {id(original[name]): assigned[name] for name in state if name in original}
    unresolved = []
    for name in missing:
        alias = aliases.get(id(original[name])) if name in original else None
        if alias is None:
            unresolved.append(name)
        else:
            parent, field = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), field, alias)
    if unresolved or unexpected:
        raise RuntimeError(
            f"Incompatible qwen35_vla weights: missing={unresolved[:10]}, unexpected={unexpected[:10]}"
        )
    return model


def save_policy(model, directory):
    """Store independent CPU tensors, including when ZeRO uses flat GPU buffers."""
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / "model.safetensors.tmp"
    weights = {}
    seen = set()
    for name, tensor in model.state_dict(keep_vars=True).items():
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        weights[name] = tensor.detach().to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
    save_file(weights, temp)
    temp.replace(directory / "model.safetensors")
