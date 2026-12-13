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
