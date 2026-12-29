import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "models"


def is_local_model(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.json").is_file() or any(path.glob("*.safetensors"))
    )


def resolve_model_path(model: str | os.PathLike[str]) -> Path:
    path = Path(model).expanduser()
    if is_local_model(path):
        return path
    return DEFAULT_CACHE_DIR / path.name


def load_config(path: Path, defaults: dict | None = None) -> dict:
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    else:
        config = {}

    return {k: config.get(k, v) for k, v in (defaults or {}).items()}


def merge_cli(config: dict, args: Any, keys: tuple[str, ...]) -> None:
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            config[k] = v
