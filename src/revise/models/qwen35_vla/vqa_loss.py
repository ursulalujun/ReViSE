from __future__ import annotations

import logging
from typing import Any

import torch
import numpy as np
from PIL import Image

IGNORE_INDEX = -100
logger = logging.getLogger(__name__)


class VQALoss:
    def __init__(self, backbone, max_length):
        self._backbone = backbone
        self._vlm_max_seq_length = max_length

    def forward(self, inputs: dict[str, Any]):
        """VQA / text-generation forward for the VLM co-training branch.

        Consumes ``conversations`` from the collated batch in either of two
        forms:

          * **Inline-image** (``pack_inline_image_conversations`` in the VLM
            dataset): each turn's ``content`` is already the Qwen
            list-of-parts form with inline PIL images — fed straight to the
            processor, no reconstruction needed.
          * **Legacy**: each turn's ``content`` is a plain string and the
            camera images arrive under a separate top-level ``image`` dict
            (``dict[str, list[tensor]]``); the message is reconstructed here
            with all images embedded into the first user turn.

        Builds Qwen SFT inputs via the backbone's own processor, computes the
        LM cross-entropy loss, and stores it on ``_backbone._last_token_loss``
        so UnifiedTaskFlow picks it up via the internal-loss path.
        """
        conversations_batch: list[list[dict]] = inputs.get("conversations", [])

        if not conversations_batch:
            raise ValueError("train_token_forward requires 'conversations' in inputs. ")

        B = len(conversations_batch)
        processor = self._backbone.qwen_vl_interface.processor
        model = self._backbone.qwen_vl_interface.model

        if _is_inline_conversation(conversations_batch):
            # Images already live inside each conversation's content parts.
            messages_full: list[list[dict]] = conversations_batch
        else:
            image_dict = inputs.get("image")
            if not image_dict:
                observation = inputs.get("observation")
                image_dict = (
                    getattr(observation, "images", {})
                    if observation is not None
                    else {}
                )
            messages_full = _reconstruct_messages_from_image_dict(
                conversations_batch, image_dict
            )

        # Tokenise the full multi-turn conversation for the training forward.
        # Keep the existing tail-truncation policy unchanged.
        _processor_kwargs: dict = dict(padding=True)
        if self._vlm_max_seq_length > 0:
            _processor_kwargs.update(
                truncation=True, max_length=self._vlm_max_seq_length
            )

        full_enc = processor.apply_chat_template(
            messages_full,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=_processor_kwargs,
        )
        full_real_lens = full_enc["attention_mask"].sum(dim=-1)  # (B,)
        seq_len = full_enc["input_ids"].shape[1]

        if self._vlm_max_seq_length > 0 and seq_len >= self._vlm_max_seq_length:
            n_truncated = int((full_real_lens >= self._vlm_max_seq_length).sum().item())
            if n_truncated > 0:
                logger.warning(
                    "vlm_max_seq_length=%d: %d/%d samples were truncated to fit "
                    "(actual seq_len=%d). Tail truncation may drop the final "
                    "assistant turn's supervision.",
                    self._vlm_max_seq_length,
                    n_truncated,
                    B,
                    seq_len,
                )

        # Build labels: start fully masked, then un-mask *every* assistant turn.
        # Scan for each "<|im_start|>assistant" header and un-mask from the token
        tokenizer = processor.tokenizer
        input_ids = full_enc["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        assistant_hdr = tokenizer.encode(
            "<|im_start|>assistant", add_special_tokens=False
        )
        hdr_len = len(assistant_hdr)

        for i in range(B):
            ids = input_ids[i].tolist()
            L = len(ids)
            pos = 0
            while pos <= L - hdr_len:
                if ids[pos : pos + hdr_len] != assistant_hdr:
                    pos += 1
                    continue
                # Answer starts after the header token(s) and the trailing "\n".
                ans_start = pos + hdr_len + 1
                ans_end = ans_start
                while ans_end < L and ids[ans_end] != im_end_id:
                    ans_end += 1
                if ans_end < L:
                    # Un-mask answer content + <|im_end|> + trailing "\n".
                    labels[i, ans_start : ans_end + 2] = input_ids[
                        i, ans_start : ans_end + 2
                    ]
                    pos = ans_end + 1
                else:
                    # Unclosed turn (truncated): do not supervise; stop scanning.
                    break

        # Never supervise padding tokens.
        pad_id = tokenizer.pad_token_id
        if pad_id is not None:
            labels[input_ids == pad_id] = IGNORE_INDEX

        # decode_text_generation_labels(processor, full_enc["input_ids"], labels, conversations_batch)

        full_enc = {k: v.to(model.device) for k, v in full_enc.items()}
        labels = labels.to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**full_enc, labels=labels)

        return outputs.loss

def _images_to_pil(image_dict) -> list[list[Image.Image]]:
    """Convert batched image tensors / dict to per-sample list of PIL images.

    Camera order follows ``image_dict``'s native iteration order — which is
    insertion order in Python 3.7+. Upstream (``G01Inputs``) inserts cameras
    in ``EXPECTED_CAMERAS`` order, and the dataloader collate preserves the
    dict structure, so this is the canonical "as the VLM sees it" order.
    Callers that need to align per-sample metadata (e.g. ``image_mask``) MUST
    iterate ``image_dict.keys()`` (or use the same order returned here) — do
    NOT re-sort, otherwise alignment breaks if a non-alphabetical insertion
    order is ever introduced upstream.
    """
    camera_keys = list(image_dict.keys())
    if not camera_keys:
        raise ValueError("image_dict is empty")

    first_key = camera_keys[0]
    B = image_dict[first_key].shape[0]

    result: list[list[Image.Image]] = [[] for _ in range(B)]
    for key in camera_keys:
        imgs = image_dict[key]
        if imgs.ndim == 4 and imgs.shape[1] == 3:
            imgs = imgs.permute(0, 2, 3, 1)
        for i in range(B):
            img_np = imgs[i].detach().cpu().numpy()
            if img_np.dtype != np.uint8:
                img_np = ((img_np + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
            result[i].append(Image.fromarray(img_np))
    return result

def _is_inline_conversation(conversations_batch: list[list[dict]]) -> bool:
    """Return True when conversations already carry Qwen list-of-parts content.

    Inline-image conversations (packed at data-load time) store each turn's
    ``content`` as a ``list`` of ``{"type": ...}`` dicts with images embedded;
    the legacy form stores ``content`` as a plain string. Detection uses the
    first turn found — the VLM dataset emits a consistent form per batch.
    """
    for convs in conversations_batch:
        for turn in convs:
            return isinstance(turn.get("content"), list)
    return False

def _reconstruct_messages_from_image_dict(
    conversations_batch: list[list[dict]], image_dict: dict[str, Any]
) -> list[list[dict]]:
    """Rebuild Qwen chat messages from string-content turns + a top-level image dict.

    Legacy path: images arrive under a separate ``image`` dict
    (``view -> (B, ...) tensor``) and each turn's ``content`` is a plain
    string. All camera views are embedded into the first user turn as
    ``{"type": "image", "image": <PIL>}`` entries; every other turn becomes
    ``{"type": "text", "text": ...}``. A degenerate conversation with no user
    turn gets a synthetic empty user turn carrying the images.
    """
    B = len(conversations_batch)
    # Use insertion order (same convention as _images_to_pil — do NOT sort).
    camera_keys = list(image_dict.keys())
    pil_per_sample: list[list[Any]] = []
    for b in range(B):
        pils: list[Any] = []
        for key in camera_keys:
            arr = image_dict[key][b]
            if hasattr(arr, "detach"):
                arr = arr.detach().cpu().numpy()
            arr = np.asarray(arr)
            if arr.ndim == 3 and arr.shape[0] == 3:
                arr = arr.transpose(1, 2, 0)  # CHW → HWC
            if arr.dtype != np.uint8:
                arr = ((arr + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
            pils.append(Image.fromarray(arr))
        pil_per_sample.append(pils)

    messages_full: list[list[dict]] = []
    for b, convs in enumerate(conversations_batch):
        pils = pil_per_sample[b]

        msg: list[dict] = []
        first_user_done = False
        for turn in convs:
            role = turn.get("role")
            text = turn.get("content", "")
            if role == "user" and not first_user_done:
                # First user turn carries the camera images + its text.
                content: list[dict] = [{"type": "image", "image": img} for img in pils]
                content.append({"type": "text", "text": text})
                msg.append({"role": "user", "content": content})
                first_user_done = True
            else:
                msg.append({"role": role, "content": [{"type": "text", "text": text}]})

        # Degenerate case: no user turn seen (malformed) — attach images to
        # a synthetic empty user turn so the processor still receives them.
        if not first_user_done:
            msg.insert(
                0,
                {
                    "role": "user",
                    "content": [{"type": "image", "image": img} for img in pils]
                    + [{"type": "text", "text": ""}],
                },
            )

        messages_full.append(msg)
    return messages_full
