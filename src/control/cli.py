"""Resolve local model paths and merge CLI, YAML and engine defaults."""

from argparse import Namespace
from dataclasses import MISSING, fields
from pathlib import Path

import yaml

from .config import EngineConfig

# The model comes from the CLI or YAML. All optional engine settings inherit
# their defaults from the same dataclass used by the Python API.
ENGINE_DEFAULTS = {
    f.name: f.default
    for f in fields(EngineConfig)
    if f.init and f.default is not MISSING
}
DEFAULTS = {
    **ENGINE_DEFAULTS,
    "dp_size": 1,
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": None,
}
_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def resolve_model_path(model: str | Path) -> Path:
    path = Path(model).expanduser()
    if path.is_dir() and (
        (path / "config.json").is_file() or any(path.glob("*.safetensors"))
    ):
        return path
    return _MODEL_DIR / path.name


def load_config(args: Namespace) -> dict:
    """Explicit CLI values, including 0 and False, override YAML defaults."""
    settings = {}
    if args.config.is_file():
        settings = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    config = {}
    for key, default in DEFAULTS.items():
        value = getattr(args, key, None)
        config[key] = settings.get(key, default) if value is None else value
    return config
