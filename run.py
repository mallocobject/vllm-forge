from __future__ import annotations

import argparse
import time
from pathlib import Path

from src import Engine, EngineConfig, SamplingParams
from src.control.cli import load_config, merge_cli
from src.control.model_registry import resolve_model_path
from src.data import PREFIX_BACKENDS

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": None,
    "dtype": "auto",
    "context_len": 2048,
    "block_size": EngineConfig.block_size,
    "prefix_backend": EngineConfig.prefix_backend,
    "max_num_seqs": 8,
    "max_num_batched_tokens": 4096,
    "enforce_eager": False,
    "gpu_memory_utilization": EngineConfig.gpu_memory_utilization,
    "num_kv_blocks": EngineConfig.num_kv_blocks,
}


def build_engine(cfg: dict) -> Engine:
    model_path = resolve_model_path(cfg["model"])
    print(f"Loading {model_path} (prefix={cfg['prefix_backend']}) ...")
    return Engine(
        EngineConfig(
            model=str(model_path),
            dtype=cfg["dtype"],
            context_len=cfg["context_len"],
            block_size=cfg["block_size"],
            prefix_backend=cfg["prefix_backend"],
            max_num_seqs=cfg["max_num_seqs"],
            max_num_batched_tokens=cfg["max_num_batched_tokens"],
            enforce_eager=cfg["enforce_eager"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            num_kv_blocks=cfg["num_kv_blocks"],
        )
    )


def sampling_options(cfg: dict) -> dict:
    return {key: cfg.get(key) for key in ("temperature", "top_p", "top_k", "min_p")}


def run_single(engine: Engine, cfg: dict) -> None:
    prompt = cfg["prompt"]
    print(f"Prompt: {prompt}", end="", flush=True)
    start = time.perf_counter()
    n = 0
    for tok in engine.generate(
        prompt, max_new_tokens=cfg["max_new_tokens"], **sampling_options(cfg)
    ):
        print(tok, end="", flush=True)
        n += 1
    elapsed = time.perf_counter() - start
    print(f"\n\n{n} tokens in {elapsed:.2f}s ({n / elapsed:.1f} tok/s)")


def run_batch(engine: Engine, cfg: dict) -> None:
    prompts = [
        "Hello, my name is",
        "Once upon a time",
        "The capital of France is",
        "In machine learning,",
    ]
    sp = SamplingParams(max_tokens=cfg["max_new_tokens"], **sampling_options(cfg))
    t0 = time.perf_counter()
    outs = engine.generate_batch(prompts, sp)
    dt = time.perf_counter() - t0
    for i, (prompt, text) in enumerate(zip(prompts, outs)):
        print(f"\n[{i}] {prompt!r}\n    → {text!r}")
    total_tok = sum(len(engine.tokenizer.encode(o)) for o in outs)
    print(f"\n{len(prompts)} requests, ~{total_tok} toks in {dt:.2f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="vllm-forge")
    p.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().with_name("config.yaml")
    )
    p.add_argument("--model")
    p.add_argument("--prompt")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--min-p", type=float)
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16"])
    p.add_argument("--context-len", type=int)
    p.add_argument("--block-size", type=int)
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        help="自动分配时整张 GPU 的目标显存占用比例",
    )
    p.add_argument("--num-kv-blocks", type=int, help="指定 KV 块数，0 表示自动计算")
    p.add_argument("--prefix-backend", choices=PREFIX_BACKENDS)
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        default=None,
        help="关闭 CUDA Graph 和 torch.compile",
    )
    p.add_argument("--batch", action="store_true", help="运行批量推理演示")
    args = p.parse_args()

    cfg = load_config(args.config, DEFAULTS)
    merge_cli(cfg, args, tuple(DEFAULTS))

    with build_engine(cfg) as engine:
        memory = engine.memory_plan
        print(
            f"KV cache: {memory.num_blocks} blocks "
            f"({memory.kv_bytes / 2**30:.2f} GiB, "
            f"{memory.num_blocks * engine.block_size} token slots)"
        )
        if args.batch:
            run_batch(engine, cfg)
        else:
            run_single(engine, cfg)


if __name__ == "__main__":
    main()
