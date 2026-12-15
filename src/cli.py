from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path, defaults: dict | None = None) -> dict:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    else:
        config = {}

    return {k: config.get(k, v) for k, v in (defaults or {}).items()}


def merge_cli(config: dict, args: Any, keys: tuple[str, ...]) -> None:
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            config[k] = v


def handle_manager_cli(args: Any) -> bool:
    if not getattr(args, "list", False):
        return False

    from .model_manager import (
        DEFAULT_CACHE_DIR,
        QWEN3_REGISTRY,
        gpu_memory_gb,
        select_models_for_vram,
    )

    vram = gpu_memory_gb() or 24.0
    selected = select_models_for_vram(vram_gb=vram)
    print(f"Cache: {DEFAULT_CACHE_DIR}")
    print(f"VRAM:  {vram:.1f} GB")
    print(f"All:   {', '.join(s.local_name for s in QWEN3_REGISTRY)}")
    print(f"Fit:   {', '.join(s.local_name for s in selected)}")
    return True
