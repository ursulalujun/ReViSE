"""Local binary protocol between LIBERO-Pro simulation and Qwen inference."""

import socket
import struct

import numpy as np

REQUEST_HEADER = struct.Struct("<IIII")  # prompt bytes, state floats, height, width
RESPONSE_HEADER = struct.Struct("<II")  # action horizon, action dimension
MAX_PROMPT_BYTES = 16_384
MAX_IMAGE_SIDE = 1_024


def read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Inference server closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def request_actions(
    sock: socket.socket,
    prompt: str,
    state: np.ndarray,
    agent_image: np.ndarray,
    wrist_image: np.ndarray,
) -> np.ndarray:
    prompt_bytes = prompt.encode("utf-8")
    state = np.ascontiguousarray(state, dtype="<f4")
    agent_image = np.ascontiguousarray(agent_image, dtype=np.uint8)
    wrist_image = np.ascontiguousarray(wrist_image, dtype=np.uint8)
    if len(prompt_bytes) > MAX_PROMPT_BYTES or state.shape != (8,):
        raise ValueError("Prompt is too long or LIBERO state is not 8D")
    if agent_image.ndim != 3 or agent_image.shape[2] != 3:
        raise ValueError("Agent image must be HWC RGB")
    if wrist_image.shape != agent_image.shape:
        raise ValueError("Wrist and agent images must have the same shape")
    height, width, _ = agent_image.shape
    if not 0 < height <= MAX_IMAGE_SIDE or not 0 < width <= MAX_IMAGE_SIDE:
        raise ValueError("Image dimensions are outside the protocol bounds")
    sock.sendall(
        REQUEST_HEADER.pack(len(prompt_bytes), state.size, height, width)
        + prompt_bytes
        + state.tobytes()
        + agent_image.tobytes()
        + wrist_image.tobytes()
    )
    horizon, action_dim = RESPONSE_HEADER.unpack(read_exact(sock, RESPONSE_HEADER.size))
    if horizon == 0:
        if action_dim > 4_096:
            raise ValueError("Invalid error response length")
        raise RuntimeError(
            read_exact(sock, action_dim).decode("utf-8", errors="replace")
        )
    if not 0 < horizon <= 128 or action_dim != 7:
        raise ValueError(f"Invalid model output shape: {(horizon, action_dim)}")
    actions = np.frombuffer(read_exact(sock, horizon * action_dim * 4), dtype="<f4")
    return actions.reshape(horizon, action_dim).copy()


SEED_PREFIX = "__LIBERO_ROLLOUT_SEED_V1__"


def seeded_prompt(prompt: str, seed: int, chunk_index: int) -> str:
    import json

    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid rollout seed")
    if type(chunk_index) is not int or chunk_index < 0:
        raise ValueError("Invalid action chunk index")
    return (
        SEED_PREFIX
        + json.dumps({"seed": seed, "chunk_index": chunk_index})
        + "\n"
        + prompt
    )


def decode_seeded_prompt(prompt: str):
    import hashlib
    import json

    if not prompt.startswith(SEED_PREFIX):
        return prompt, None
    envelope, instruction = prompt.split("\n", 1)
    metadata = json.loads(envelope[len(SEED_PREFIX) :])
    if set(metadata) != {"seed", "chunk_index"} or not instruction:
        raise ValueError("Invalid seeded rollout envelope")
    seed, chunk = metadata["seed"], metadata["chunk_index"]
    seeded_prompt(instruction, seed, chunk)
    payload = f"libero-noise-v1:{seed}:{chunk}".encode()
    noise_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (
        2**63 - 1
    )
    return instruction, noise_seed
