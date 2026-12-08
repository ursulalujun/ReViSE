# Copyright 2025 starVLA community. All rights reserved.
# Verbatim copy from starVLA/model/modules/vlm/QWen3_5.py
# Only changes: replaced starVLA.training.trainer_utils logger with stdlib
# logging, and dropped the __main__ debug block — same adaptations applied to
# qwen3_vl_interface.py.

import logging
import os
from typing import ClassVar

import torch
import torch.nn as nn
from transformers import AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

from revise.models.qwen35_vla.preprocessing import normalize_robot_type

try:
    from transformers import Qwen3_5ForConditionalGeneration
except (
    ImportError
) as import_error:  # pragma: no cover - exercised only on old transformers
    raise ImportError(
        "Qwen3.5 model class is unavailable. Please install transformers >= 5.3.0 "
        "(see starVLA requirements_35.txt) or check your transformers version."
    ) from import_error

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 248056
VIDEO_TOKEN_INDEX = 248057
DEFAULT_IMAGE_TOKEN = "<image>"  # noqa: S105
DEFAULT_VIDEO_TOKEN = "<video>"  # noqa: S105

_ACTION_TOKEN_MIN = 248077
_ACTION_TOKEN_MAX = 248077 + 2047

_VIT_COMPILE_SUPPORTED_TRANSFORMERS_VERSION = "5.3.0"
_STUB_INDICES_BY_ROBOT_TYPE: ClassVar[dict[str, tuple[int, ...]]] = {
    "franka_libero": (2,),  # drop hand_right stub (single-wrist LIBERO)
}


class _QWen3_5_VL_Interface(nn.Module):
    """Lightweight wrapper around Qwen3.5-VL (Qwen3_5ForConditionalGeneration)."""

    def __init__(self, config: dict | None = None, **kwargs):
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3.5-VL-4B-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        # Genie Store trace/export is the only caller allowed to override Qwen's
        # configured attention implementation or replace its linear-attention
        # extensions.  Keeping the entire override decision here prevents an
        # unrelated process inheriting one environment variable from silently
        # changing normal Forge training/inference semantics.
        trace_mode = os.environ.get("GENIE_STORE_TRACE_MODE", "").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        use_liger_kernel = qwenvl_config.get("use_liger_kernel", False)
        if use_liger_kernel and not trace_mode:
            from liger_kernel.transformers.monkey_patch import (
                apply_liger_kernel_to_qwen3_5,
            )

            apply_liger_kernel_to_qwen3_5(
                rope=False,
                cross_entropy=False,
                fused_linear_cross_entropy=True,
                rms_norm=True,
                swiglu=True,
            )
        if trace_mode:
            logger.info(
                "GENIE_STORE_TRACE_MODE overrides configured "
                "attn_implementation=%r with eager attention and native "
                "linear-attention fallbacks",
                attn_implementation,
            )
            attn_implementation = "eager"

            # This must happen before from_pretrained: Qwen3_5GatedDeltaNet
            # reads these module globals during construction. Trace mode is
            # explicit, so an incompatible transformers build is an error,
            # not a silent fallback.
            import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

            q35mod.causal_conv1d_fn = None
            q35mod.causal_conv1d_update = q35mod.torch_causal_conv1d_update
            q35mod.chunk_gated_delta_rule = q35mod.torch_chunk_gated_delta_rule
            q35mod.fused_recurrent_gated_delta_rule = (
                q35mod.torch_recurrent_gated_delta_rule
            )
            q35mod.FusedRMSNormGated = None
            q35mod.is_fast_path_available = False
            logger.info(
                "Genie Store trace mode: pre-patched modeling_qwen3_5; "
                "causal_conv1d and fla are not required"
            )

            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id,
                attn_implementation=attn_implementation,
                torch_dtype=torch.bfloat16,
            )
            patched = 0
            for module in model.modules():
                if not isinstance(module, q35mod.Qwen3_5GatedDeltaNet):
                    continue
                module.causal_conv1d_fn = None
                module.chunk_gated_delta_rule = q35mod.torch_chunk_gated_delta_rule
                module.recurrent_gated_delta_rule = (
                    q35mod.torch_recurrent_gated_delta_rule
                )
                patched += 1
            logger.info(
                "Genie Store trace mode: patched %d Qwen3_5GatedDeltaNet modules "
                "with pure-PyTorch linear attention",
                patched,
            )
        else:
            if attn_implementation == "flash_attention_2":
                try:
                    import flash_attn  # noqa: F401
                except ImportError:
                    print("[WARNING] flash_attn not installed, falling back to sdpa")
                    attn_implementation = "sdpa"

            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id,
                attn_implementation=attn_implementation,
                torch_dtype=torch.bfloat16,
            )

        pixel_bound_overrides = {
            key: int(qwenvl_config[key])
            for key in ("max_pixels", "min_pixels")
            if key in qwenvl_config
        }

        processor = AutoProcessor.from_pretrained(model_id, **pixel_bound_overrides)
        processor.tokenizer.padding_side = "left"

        logger.info(
            "_QWen3_5_VL_Interface: image_processor size=%s",
            processor.image_processor.size,
        )

        self.model = model
        self.processor = processor
        self.config = config

        # align qwen3.5 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # Resolve action token range from the tokenizer vocab.
        _first_id = processor.tokenizer.convert_tokens_to_ids("<robot_action_0>")
        _unk_id = processor.tokenizer.unk_token_id
        if _first_id is not None and _first_id != _unk_id:
            self._ACTION_TOKEN_MIN = int(_first_id)
            self._ACTION_TOKEN_MAX = int(_first_id) + 2047
            logger.info(
                "_QWen3_5_VL_Interface: action tokens detected — "
                "_ACTION_TOKEN_MIN=%d, _ACTION_TOKEN_MAX=%d",
                self._ACTION_TOKEN_MIN,
                self._ACTION_TOKEN_MAX,
            )
        else:
            # Base model without action tokens: keep module-level fallback so
            # inference-only usage doesn't break; training will fail loudly if
            # fast tokens are needed but absent.
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

        if not trace_mode:
            self._maybe_compile_backbone()

    def _maybe_compile_backbone(self) -> None:
        dynamic = False
        qwenvl_cfg = self.config.framework.get("qwenvl", {})
        if qwenvl_cfg.get("compile_vit", False):
            self._compile_vision("reduce-overhead", dynamic)
        if qwenvl_cfg.get("compile_llm", False):
            self._compile_llm_mlps("default", dynamic)

    def _compile_llm_mlps(self, mode, dynamic) -> None:
        lm = self._resolve_language_model()
        layers = getattr(lm, "layers", None) if lm else None
        mlps = (
            [layer.mlp for layer in layers if hasattr(layer, "mlp")] if layers else None
        )
        if not mlps:
            logger.warning(
                "[COMPILE] QWEN_VL_COMPILE_LLM set but could not locate decoder MLPs; "
                "leaving LLM eager."
            )
            return
        fullgraph = True
        for mlp in mlps:
            mlp.forward = torch.compile(
                mlp.forward, mode=mode, dynamic=dynamic, fullgraph=fullgraph
            )
        logger.warning(
            "[COMPILE] LLM: compiled %d decoder MLP forwards "
            "(mode=%s, dynamic=%s, fullgraph=%s)",
            len(mlps),
            mode,
            dynamic,
            fullgraph,
        )

    def _compile_vision(self, mode, dynamic) -> None:
        import torch.nn.functional as F
        import transformers
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        if transformers.__version__ != _VIT_COMPILE_SUPPORTED_TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"[COMPILE] vision_whole requires transformers=="
                f"{_VIT_COMPILE_SUPPORTED_TRANSFORMERS_VERSION} (the ViT forward "
                f"forks are copied verbatim from it), but found "
                f"transformers=={transformers.__version__}. Pin the supported "
                f"version or disable compile_vit."
            )

        visual = self._resolve_vision_model()
        if (
            visual is None
            or not hasattr(visual, "blocks")
            or not hasattr(visual, "merger")
        ):
            logger.warning(
                "[COMPILE] vision_whole: could not locate visual(.blocks/.merger); "
                "leaving ViT eager."
            )
            return
        fullgraph = True

        # ---- patch 1: Qwen3_5VisionAttention.forward ------------------------
        from transformers.models.qwen3_5 import modeling_qwen3_5 as _m

        # fork from transformers/models/qwen3_5/modeling_qwen3_5.py:Qwen3_5VisionAttention
        def _patched_attention_forward(
            self,
            hidden_states,
            cu_seqlens,
            rotary_pos_emb=None,
            position_embeddings=None,
            max_seqlen=None,
            **kwargs,
        ):
            if max_seqlen is None:
                max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
            seq_length = hidden_states.shape[0]
            query_states, key_states, value_states = (
                self.qkv(hidden_states)
                .reshape(seq_length, 3, self.num_heads, -1)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            cos, sin = position_embeddings
            query_states, key_states = _m.apply_rotary_pos_emb_vision(
                query_states, key_states, cos, sin
            )
            query_states = query_states.transpose(0, 1).unsqueeze(0)
            key_states = key_states.transpose(0, 1).unsqueeze(0)
            value_states = value_states.transpose(0, 1).unsqueeze(0)
            attention_interface = _m.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, _m.eager_attention_forward
            )
            if _m.is_flash_attention_requested(self.config):
                attn_output, _ = attention_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    cu_seq_lens_q=cu_seqlens,
                    cu_seq_lens_k=cu_seqlens,
                    max_length_q=max_seqlen,
                    max_length_k=max_seqlen,
                    is_causal=False,
                    **kwargs,
                )
            else:
                lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                splits = [
                    torch.split(t, lengths.tolist(), dim=2)
                    for t in (query_states, key_states, value_states)
                ]
                attn_outputs = [
                    attention_interface(
                        self,
                        q,
                        k,
                        v,
                        attention_mask=None,
                        scaling=self.scaling,
                        dropout=0.0 if not self.training else self.attention_dropout,
                        is_causal=False,
                        **kwargs,
                    )[0]
                    for q, k, v in zip(*splits, strict=False)
                ]
                attn_output = torch.cat(attn_outputs, dim=1)
            attn_output = attn_output.reshape(seq_length, -1).contiguous()
            attn_output = self.proj(attn_output)
            return attn_output

        # ---- patch 2: Qwen3_5VisionModel.forward (block-loop+merger compiled) ----
        def _core(hidden_states, cu_seqlens, position_embeddings, max_seqlen):
            for blk in visual.blocks:
                hidden_states = blk(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                    max_seqlen=max_seqlen,
                )
            return hidden_states, visual.merger(hidden_states)

        compiled_core = torch.compile(
            _core, mode=mode, dynamic=dynamic, fullgraph=fullgraph
        )

        # fork from transformers/models/qwen3_5/modeling_qwen3_5.py:Qwen3_5VisionModel
        def _patched_vision_forward(hidden_states, grid_thw, **kwargs):
            hidden_states = visual.patch_embed(hidden_states)
            pos_embeds = visual.fast_pos_embed_interpolate(grid_thw)
            hidden_states = hidden_states + pos_embeds
            rotary_pos_emb = visual.rot_pos_emb(grid_thw)
            seq_len, _ = hidden_states.size()
            hidden_states = hidden_states.reshape(seq_len, -1)
            rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            position_embeddings = (emb.cos(), emb.sin())
            cu_seqlens = torch.repeat_interleave(
                grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
            ).cumsum(dim=0, dtype=torch.int32)
            cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
            # Compute max_seqlen EAGER (host int) and pass it into the compiled
            # core as a parameter — no `.item()` inside the graph.
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
            last_hidden_state, pooler_output = compiled_core(
                hidden_states, cu_seqlens, position_embeddings, max_seqlen
            )
            return BaseModelOutputWithPooling(
                last_hidden_state=last_hidden_state,
                pooler_output=pooler_output,
            )

        # Apply both patches together only after compile succeeds.
        _m.Qwen3_5VisionAttention.forward = _patched_attention_forward
        visual.forward = _patched_vision_forward
        logger.warning(
            "[COMPILE] vision_whole: patched Qwen3_5VisionAttention.forward "
            "(max_seqlen host-int) + Qwen3_5VisionModel.forward; ViT "
            "block-loop+merger compiled as one graph "
            "(mode=%s, dynamic=%s, fullgraph=%s); preamble eager.",
            mode,
            dynamic,
            fullgraph,
        )

    def _resolve_vision_model(self) -> nn.Module | None:
        """Best-effort locate the ViT module (``...visual``)."""
        for path in (("model", "visual"), ("visual",)):
            obj = self.model
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "blocks"):
                return obj
        return None

    def _resolve_language_model(self) -> nn.Module | None:
        """Best-effort locate the text decoder across HF layout variants."""
        for path in (("model", "language_model"), ("language_model",), ("model",)):
            obj = self.model
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            # A valid text tower exposes a stack of decoder layers.
            if obj is not None and hasattr(obj, "layers"):
                return obj
        return None

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    def generate(
        self,
        **kwargs,
    ):
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(
        self,
        images,
        instructions,
        solutions=None,
        image_mask=None,
        robot_types=None,
        **kwargs,
    ):
        """Build model inputs from raw data (images + instructions + optional solutions).

        ``image_mask`` (optional, deprecated for stub identification): per-sample
        list of bool with the same length and order as ``images[i]``. Historically
        used to mark stub / placeholder images so that
        ``_zero_invalid_image_patches_in_attention_mask`` could zero them out
        post-processor. Since LIBERO's hand_right stub is now injected at the
        dataset layer (and G01Inputs marks every present camera as valid), the
        mask has lost its "this is a stub" semantics on the LIBERO path. The
        ``robot_types`` argument supersedes it for stub identification: if
        provided, stub PIL images are physically removed from each sample's
        list **before** ``apply_chat_template``, and
        ``_zero_invalid_image_patches_in_attention_mask`` is skipped (no stub
        tokens reach the processor). When ``robot_types`` is None, the legacy
        attention-mask zeroing path runs (back-compat for callers that still
        pass image_mask only).

        ``robot_types`` (optional): per-sample list of strings (e.g.
        ``"franka_libero"``, ``"g2a_sim"``). Used to look up
        ``_STUB_INDICES_BY_ROBOT_TYPE`` and drop stub images from the PIL list
        before feeding the processor.
        """
        # ── Step 1: drop stub PIL images per robot_type ──────────────────
        # Done before ``apply_chat_template`` so the processor never emits
        # ``<|image_pad|>`` tokens for the stub. Result: LIBERO samples have
        # 2 image brackets, three-camera samples have 3, processor left-pads
        # the shorter ones automatically.
        if robot_types is not None:
            if len(robot_types) != len(images):
                raise ValueError(
                    f"robot_types length {len(robot_types)} != images batch "
                    f"size {len(images)}"
                )
            filtered_images = []
            for imgs, rt in zip(images, robot_types, strict=True):
                robot_type = normalize_robot_type(rt)
                drop_idx = _STUB_INDICES_BY_ROBOT_TYPE.get(robot_type, ())
                if drop_idx:
                    keep = [img for k, img in enumerate(imgs) if k not in drop_idx]
                    filtered_images.append(keep)
                else:
                    filtered_images.append(list(imgs))
            images = filtered_images

        messages = []
        assert len(images) == len(instructions), (
            "Images and instructions must have the same length"
        )
        for imgs, instruction in zip(images, instructions, strict=False):
            content = [{"type": "image", "image": img} for img in imgs]

            content.append({"type": "text", "text": instruction})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": solution}],
                    }
                )
            messages.append(msg)

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )

        if image_mask is not None and robot_types is None:
            # Legacy attention-mask zeroing path. Only used when callers
            # rely on image_mask alone for stub identification (e.g. older
            # inference paths). When robot_types is provided, stub PIL
            # images have already been physically dropped above and the
            # processor has emitted no <|image_pad|> tokens for them — no
            # post-hoc attention zeroing needed.
            self._zero_invalid_image_patches_in_attention_mask(
                batch_inputs=batch_inputs,
                images=images,
                image_mask=image_mask,
            )

        if solutions is not None:
            action_token_min = _ACTION_TOKEN_MIN
            action_token_max = _ACTION_TOKEN_MAX
            labels = batch_inputs["input_ids"].clone()
            for i in range(labels.size(0)):
                seq = labels[i]
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    seq[:] = IGNORE_INDEX
                    logger.warning(
                        "No action token found in sequence; please check action-tokenized tokenizer in "
                        "starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md"
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            batch_inputs["labels"] = labels

        return batch_inputs.to(self.model.device)

    def _zero_invalid_image_patches_in_attention_mask(
        self,
        batch_inputs,
        images,
        image_mask,
    ) -> None:
        """In-place AND ``batch_inputs['attention_mask']`` with per-image
        validity.

        Uses ``batch_inputs['image_grid_thw']`` (returned by the Qwen
        processor) to compute each image's exact patch-token count via
        ``num_image_tokens = grid.prod() // merge_size**2`` — the same
        formula the processor uses internally to expand ``<|image_pad|>``.
        For images whose ``image_mask[i][k]`` is ``False``, the corresponding
        slice of ``attention_mask`` is zeroed.
        """
        if "attention_mask" not in batch_inputs:
            return
        if len(image_mask) != len(images):
            raise ValueError(
                f"image_mask outer length {len(image_mask)} != images batch "
                f"size {len(images)}"
            )

        image_token_id = int(self.processor.image_token_id)
        merge_size = int(self.processor.image_processor.merge_size)
        image_grid_thw = batch_inputs["image_grid_thw"]
        tokens_per_image = (image_grid_thw.prod(dim=-1) // (merge_size**2)).tolist()

        # Vision boundary special tokens. Each image in the chat-templated
        # input_ids is structured as: <|vision_start|> <|image_pad|>×N <|vision_end|>.
        # For invalid (stub / black) images we zero the whole bracket — including
        # the boundary tokens — not just the inner image_pad run.
        vision_start_id = int(
            self.processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        )
        vision_end_id = int(
            self.processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        )
        unk_id = (
            int(self.processor.tokenizer.unk_token_id)
            if self.processor.tokenizer.unk_token_id is not None
            else -1
        )
        if vision_start_id == unk_id or vision_end_id == unk_id:
            raise RuntimeError(
                "Tokenizer does not recognize <|vision_start|> / <|vision_end|>; "
                "Qwen chat-template assumption violated."
            )

        total_images_declared = sum(len(v) for v in image_mask)
        if total_images_declared != len(tokens_per_image):
            raise ValueError(
                f"image_mask declares {total_images_declared} images but "
                f"image_grid_thw has {len(tokens_per_image)} entries; "
                "alignment broken."
            )

        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        if not attention_mask.is_contiguous():
            attention_mask = attention_mask.contiguous()
            batch_inputs["attention_mask"] = attention_mask

        img_cursor = 0
        for row_idx, per_sample_validity in enumerate(image_mask):
            if all(per_sample_validity):
                img_cursor += len(per_sample_validity)
                continue

            row_ids = input_ids[row_idx]
            positions = (row_ids == image_token_id).nonzero(as_tuple=True)[0]
            offset = 0
            for image_idx_in_row, valid in enumerate(per_sample_validity):
                n = tokens_per_image[img_cursor]
                slice_positions = positions[offset : offset + n]
                if not valid:
                    if slice_positions.numel() == 0:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            "empty image-token slice for an invalid image."
                        )
                    s_pos = int(slice_positions[0].item())
                    e_pos = int(slice_positions[-1].item())

                    # Verify boundary tokens before extending. Fail-fast if
                    # the chat template ever drops the [start, pad×N, end]
                    # contract — silent miscoverage would corrupt training.
                    actual_before = int(row_ids[s_pos - 1].item())
                    actual_after = int(row_ids[e_pos + 1].item())
                    if actual_before != vision_start_id:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            f"token at position {s_pos - 1} is {actual_before}, "
                            f"expected vision_start_id={vision_start_id}."
                        )
                    if actual_after != vision_end_id:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            f"token at position {e_pos + 1} is {actual_after}, "
                            f"expected vision_end_id={vision_end_id}."
                        )

                    # Zero [vision_start, image_pad×N, vision_end] in one shot.
                    attention_mask[row_idx, s_pos - 1 : e_pos + 2] = 0
                offset += n
                img_cursor += 1
