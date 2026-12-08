"""Resolve the simulator checkout without loading simulator dependencies."""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_LIBERO_ROOT = Path(__file__).resolve().parents[1] / "_vendor" / "libero-pro"


def configure_libero(repo_root: Path) -> None:
    repo_root = repo_root.expanduser().resolve()
    if not (repo_root / "libero" / "libero").is_dir():
        raise FileNotFoundError(f"LIBERO simulator package is missing: {repo_root}")
    loaded = sys.modules.get("libero")
    if loaded is not None and repo_root / "libero" not in [
        Path(path).resolve() for path in loaded.__path__
    ]:
        raise RuntimeError("A different LIBERO checkout is already imported")
    # Prefer the selected checkout over any separately installed LIBERO package.
    sys.path[:] = [path for path in sys.path if path != str(repo_root)]
    sys.path.insert(0, str(repo_root))
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(repo_root / ".libero"))


def validate_scene_instruction(bddl_path: Path, instruction: str, env) -> str:
    from libero.libero.utils.instruction_consistency import validate_runtime_instruction

    return validate_runtime_instruction(bddl_path, instruction, env.env)
