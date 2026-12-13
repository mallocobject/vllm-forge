from __future__ import annotations

import argparse
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()


from src.cli import load_config, merge_cli
from src.engine import Engine
from src.config import EngineConfig
from src.model_manager import DEFAULT_CACHE_DIR, QWEN3_REGISTRY, resolve_model_path

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "dtype": "auto",
}


def run(config: dict) -> None:
    model_path = resolve_model_path(config["model"])
    print(f"Loading {model_path} ...")
    engine = Engine(
        EngineConfig(
            model=str(model_path),
            enforce_eager=config["enforce_eager"],
            dtype=config["dtype"],
        )
    )

    prompt = config["prompt"]
    print(f"Prompt: {prompt}\n{prompt}", end="", flush=True)
    start = time.perf_counter()
    n = 0
    for text, count in engine.generate(
        prompt,
        max_new_tokens=config["max_new_tokens"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        top_k=config["top_k"],
    ):
        print(text, end="", flush=True)
        n += count
    elapsed = time.perf_counter() - start
    print(f"\n\n{n} tokens in {elapsed:.2f}s ({n / elapsed:.1f} tok/s)")


def main() -> None:
    p = argparse.ArgumentParser(description="vllm-forge")
    p.add_argument("--config", default=None, help="YAML config filepath")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if args.list:
        print(f"Cache: {DEFAULT_CACHE_DIR}")
        print(f"Models: {', '.join(s.local_name for s in QWEN3_REGISTRY)}")
        return

    config_path = Path(args.config) if args.config else HERE / "config.yaml"
    config = load_config(config_path, DEFAULTS)
    merge_cli(
        config,
        args,
        ("model", "prompt", "max_new_tokens", "temperature", "top_p", "top_k"),
    )
    run(config)


if __name__ == "__main__":
    main()
