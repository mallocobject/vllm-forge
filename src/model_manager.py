from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "checkpoints"

__all__ = [
    "DEFAULT_CACHE_DIR",
    "ModelSpec",
    "QWEN3_REGISTRY",
    "is_local_model",
    "resolve_model_path",
]


@dataclass(frozen=True)
class ModelSpec:
    local_name: str
    repo_id: str


QWEN3_REGISTRY = (
    ModelSpec("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    ModelSpec("Qwen3-1.7B", "Qwen/Qwen3-1.7B"),
    ModelSpec("Qwen3-4B", "Qwen/Qwen3-4B"),
)


def is_local_model(path: str | Path) -> bool:
    path = Path(path).expanduser()
    return path.is_dir() and (path / "config.json").is_file()


def resolve_model_path(model: str | Path, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    path = Path(model).expanduser()
    return path if is_local_model(path) else cache_dir / path.name
