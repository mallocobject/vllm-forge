from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "models"
RTX_4090_VRAM_GB = 24.0  # 24.0 GB

__all__ = [
    "DEFAULT_CACHE_DIR",
    "ModelSpec",
    "QWEN3_REGISTRY",
    "RTX_4090_VRAM_GB",
    "gpu_memory_gb",
    "is_local_model",
    "resolve_model_path",
    "select_models_for_vram",
]


@dataclass(frozen=True)
class ModelSpec:
    local_name: str
    repo_id: str
    fp16_gb: float


QWEN3_REGISTRY = (
    ModelSpec("Qwen3-0.6B", "Qwen/Qwen3-0.6B", 1.2),
    ModelSpec("Qwen3-1.7B", "Qwen/Qwen3-1.7B", 3.4),
    ModelSpec("Qwen3-4B", "Qwen/Qwen3-4B", 8.0),
)


def is_local_model(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.json").is_file() or any(path.glob("*.safetensors"))
    )


def resolve_model_path(model: str | os.PathLike[str]) -> Path:
    path = Path(model).expanduser()
    if is_local_model(path):
        return path
    return DEFAULT_CACHE_DIR / path.name


def gpu_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def select_models_for_vram(
    vram_gb: float | None = None,
    reserve_gb: float = 4.0,
    registry: tuple[ModelSpec, ...] = QWEN3_REGISTRY,
) -> list[ModelSpec]:
    budget = (
        vram_gb if vram_gb is not None else gpu_memory_gb() or RTX_4090_VRAM_GB
    ) - reserve_gb
    return [s for s in registry if s.fp16_gb <= budget]
