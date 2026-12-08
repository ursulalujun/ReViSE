"""Batch local LIBERO rollout requests for a single qwen35_vla accelerator."""

import argparse
import asyncio
from pathlib import Path

import numpy as np
import torch

from revise.libero.protocol import (
    MAX_IMAGE_SIDE,
    MAX_PROMPT_BYTES,
    REQUEST_HEADER,
    RESPONSE_HEADER,
    decode_seeded_prompt,
)
from revise.models.qwen35_vla.model import load_policy
from revise.models.qwen35_vla.preprocessing import LiberoInputs


class Policy:
    def __init__(self, args):
        self.model = (
            load_policy(
                args.backbone, args.base_model, args.attention, not args.no_liger
            )
            .cuda()
            .eval()
        )
        self.transform = LiberoInputs(args.norm_stats)

    @torch.inference_mode()
    def predict(self, rows):
        samples = [
            self.transform(state, (head, wrist), instruction)
            for instruction, _, state, head, wrist in rows
        ]
        inputs = self.transform.collate(samples, self.model.qwen_vl_interface)
        device = self.model.qwen_vl_interface.model.device
        noise = None
        if any(row[1] is not None for row in rows):
            head = self.model.action_model
            pieces = []
            for _, seed, *_ in rows:
                generator = (
                    None
                    if seed is None
                    else torch.Generator(device=device).manual_seed(seed)
                )
                pieces.append(
                    torch.randn(
                        (30, 32), device=device, dtype=head.dtype, generator=generator
                    )
                )
            noise = torch.stack(pieces)
        actions = self.model.predict_action_tensor(**inputs, noise=noise)
        return self.transform.output(actions.float().cpu().numpy())


async def receive(reader):
    prompt_bytes, state_size, height, width = REQUEST_HEADER.unpack(
        await reader.readexactly(REQUEST_HEADER.size)
    )
    if (
        prompt_bytes > MAX_PROMPT_BYTES
        or state_size != 8
        or not 0 < height <= MAX_IMAGE_SIDE
        or not 0 < width <= MAX_IMAGE_SIDE
    ):
        raise ValueError("Invalid LIBERO inference header")
    instruction, seed = decode_seeded_prompt(
        (await reader.readexactly(prompt_bytes)).decode()
    )
    state = np.frombuffer(await reader.readexactly(state_size * 4), dtype="<f4")
    cameras = [
        np.frombuffer(
            await reader.readexactly(height * width * 3), dtype=np.uint8
        ).reshape(height, width, 3)
        for _ in range(2)
    ]
    return instruction, seed, state, *cameras


async def handle(reader, writer, queue):
    try:
        while True:
            row = await receive(reader)
            future = asyncio.get_running_loop().create_future()
            await queue.put((row, future))
            try:
                actions = await future
                writer.write(RESPONSE_HEADER.pack(*actions.shape) + actions.tobytes())
            except Exception as exc:
                body = str(exc).encode()[:4096]
                writer.write(RESPONSE_HEADER.pack(0, len(body)) + body)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        writer.close()
        await writer.wait_closed()


async def predict_batches(queue, model, batch_size, wait_ms):
    loop = asyncio.get_running_loop()
    while True:
        batch = [await queue.get()]
        deadline = loop.time() + wait_ms / 1000
        while len(batch) < batch_size and deadline > loop.time():
            try:
                batch.append(
                    await asyncio.wait_for(queue.get(), deadline - loop.time())
                )
            except TimeoutError:
                break
        try:
            values = await asyncio.to_thread(model.predict, [row for row, _ in batch])
            for (_, future), actions in zip(batch, values, strict=True):
                if not future.done():
                    future.set_result(actions)
        except Exception as exc:
            for _, future in batch:
                if not future.done():
                    future.set_exception(exc)


async def serve(args):
    policy = Policy(args)
    queue = asyncio.Queue()
    background = asyncio.create_task(
        predict_batches(queue, policy, args.batch_size, args.wait_ms)
    )
    try:
        server = await asyncio.start_server(
            lambda reader, writer: handle(reader, writer, queue), "127.0.0.1", args.port
        )
        print(f"Policy ready on 127.0.0.1:{args.port}", flush=True)
        async with server:
            await server.serve_forever()
    finally:
        background.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--wait-ms", type=float, default=100)
    parser.add_argument("--attention", default="flash_attention_2")
    parser.add_argument("--no-liger", action="store_true")
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
