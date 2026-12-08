"""Fixed-device simulator pools; model inference stays in separate processes."""

import concurrent.futures
import json
import multiprocessing
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

CPU_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LP_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
    "OPENCV_FFMPEG_THREADS",
)


def add_render_arguments(parser, *, managed=False):
    parser.add_argument(
        "--render-backend",
        choices=("osmesa", "egl"),
        default=None if managed else os.environ.get("MUJOCO_GL", "osmesa"),
        help="CPU physics with OSMesa CPU rendering or NVIDIA EGL GPU rendering",
    )
    parser.add_argument(
        "--render-gpus",
        default=None,
        help="Physical EGL device indices, comma separated (default: 0 for EGL)",
    )
    parser.add_argument("--worker-cpu-threads", type=int, default=1)


def configure_rollout(args, policy_gpus, *, osmesa_workers=32):
    manifest = args.campaign_root / "collection/rollout.json"
    previous = json.loads(manifest.read_text()) if manifest.is_file() else None
    if args.render_backend is None:
        args.render_backend = (
            previous.get("render_backend", "osmesa") if previous is not None else "egl"
        )
    if previous is not None:
        check_resume_backend(previous, args.render_backend)
    if args.render_backend == "egl" and args.render_gpus is None:
        args.render_gpus = ",".join(str(gpu) for gpu in policy_gpus)
    devices = parse_render_gpus(args.render_backend, args.render_gpus)
    if devices and len(devices) != len(policy_gpus):
        raise ValueError(
            "EGL requires one render GPU per policy endpoint, in matching order"
        )
    if args.workers is None:
        args.workers = 16 * len(devices) if devices else osmesa_workers
    if args.workers < max(1, len(devices)) or args.worker_cpu_threads < 1:
        raise ValueError(
            "Need positive worker threads and at least one worker per render GPU"
        )
    return devices


def render_command(args):
    command = [
        "--render-backend",
        args.render_backend,
        "--worker-cpu-threads",
        str(args.worker_cpu_threads),
    ]
    if args.render_gpus is not None:
        command.extend(["--render-gpus", args.render_gpus])
    return command


def check_rollout_contract(previous, expected):
    check_resume_backend(previous, expected.get("render_backend", "osmesa"))
    normalized = dict(previous)
    if normalized.get("render_backend") == "osmesa":
        normalized.pop("render_backend")
    if normalized != expected:
        raise ValueError(
            "rollout parameters differ from the existing collection/rollout.json"
        )


def record_render_settings(root, args, devices, jobs, *, name="rollout"):
    settings = {
        "render_backend": args.render_backend,
        "render_gpus": devices,
        "workers": args.workers,
        "worker_cpu_threads": args.worker_cpu_threads,
        "physics": "cpu",
        "pools": [
            {"gpu": gpu, "workers": count, "task_groups": len(assigned)}
            for gpu, count, assigned in partition_render_jobs(
                jobs, args.workers, devices
            )
        ],
    }
    from .common import atomic_write_json

    atomic_write_json(
        Path(root) / "control" / (name + "_render_settings.json"), settings
    )
    return settings


def parse_render_gpus(backend, value):
    if backend == "osmesa":
        if value is not None:
            raise ValueError("--render-gpus requires --render-backend egl")
        return []
    if backend != "egl":
        raise ValueError("Unknown render backend: " + backend)
    parts = ("0" if value is None else value).split(",")
    if any(not part.strip().isdigit() for part in parts):
        raise ValueError("render-gpus must contain nonnegative integer device indices")
    devices = [int(part.strip()) for part in parts]
    if len(devices) != len(set(devices)):
        raise ValueError("render-gpus must not contain duplicate devices")
    return devices


def check_render_backend(backend):
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        actual = os.environ.get(name)
        if actual != backend:
            raise ValueError(
                f"{name}={actual!r}; use collect/libero/run_with_{backend}.sh for {backend}"
            )


def check_resume_backend(manifest, backend):
    # Manifests predating GPU rendering were produced exclusively with OSMesa.
    previous = manifest.get("render_backend", "osmesa")
    if previous != backend:
        raise ValueError(
            f"Cannot resume: render_backend differs ({previous} -> {backend}); use the original "
            "backend or a new output directory"
        )


def _initialize_worker(backend, gpu, threads):
    os.environ.update({name: str(threads) for name in CPU_THREAD_VARIABLES})
    os.environ.update(
        MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend, CUDA_VISIBLE_DEVICES=""
    )
    if gpu is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    else:
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    import cv2
    import torch

    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if backend == "egl":
        from OpenGL import GL
        from robosuite.renderers.context.egl_context import EGLGLContext

        context = EGLGLContext(16, 16)
        try:
            context.make_current()
            vendor = GL.glGetString(GL.GL_VENDOR).decode()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            if "NVIDIA" not in vendor or "llvmpipe" in renderer.lower():
                raise RuntimeError(f"NVIDIA EGL required: {vendor} / {renderer}")
            print(
                f"RENDER_WORKER pid={os.getpid()} gpu={gpu} threads={threads} vendor={vendor} renderer={renderer}",
                flush=True,
            )
        finally:
            context.free()


def partition_render_jobs(jobs, workers, devices):
    slots = devices or [None]
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers < len(slots):
        raise ValueError("workers must be at least the number of render GPUs")
    # The same modulo assignment is used for rollout policy endpoints. Each
    # spawned pool keeps one EGL display for its entire lifetime, never forks GL.
    return [
        (
            gpu,
            min(
                workers // len(slots) + int(index < workers % len(slots)),
                len(jobs[index :: len(slots)]),
            ),
            jobs[index :: len(slots)],
        )
        for index, gpu in enumerate(slots)
        if jobs[index :: len(slots)]
    ]


@contextmanager
def submit_render_jobs(function, jobs, *, workers, backend, devices, threads=1):
    if threads < 1:
        raise ValueError("worker CPU threads must be positive")
    check_render_backend(backend)
    os.environ.update({name: str(threads) for name in CPU_THREAD_VARIABLES})
    with ExitStack() as stack:
        submitted = {}
        for gpu, count, assigned in partition_render_jobs(jobs, workers, devices):
            pool = stack.enter_context(
                concurrent.futures.ProcessPoolExecutor(
                    max_workers=count,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker,
                    initargs=(backend, gpu, threads),
                )
            )
            submitted.update((pool.submit(function, job), job) for job in assigned)
        yield submitted
