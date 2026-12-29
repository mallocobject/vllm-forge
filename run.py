from __future__ import annotations

import argparse
import time
from dataclasses import MISSING, fields
from pathlib import Path

from src import DataParallelEngine, Engine, EngineConfig, SamplingParams
from src.control.cli import load_config, merge_cli, resolve_model_path
from src.data import PREFIX_BACKENDS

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


def build_engine(cfg: dict) -> Engine | DataParallelEngine:
    model_path = resolve_model_path(cfg["model"])
    print(f"Loading {model_path} (prefix={cfg['prefix_backend']}) ...")
    options = {name: cfg[name] for name in ENGINE_DEFAULTS}
    config = EngineConfig(model=str(model_path), **options)
    if cfg["dp_size"] > 1:
        return DataParallelEngine(config, dp_size=cfg["dp_size"])
    return Engine(config)


def sampling_options(cfg: dict) -> dict:
    return {key: cfg.get(key) for key in ("temperature", "top_p", "top_k", "min_p")}


def run_single(engine: Engine | DataParallelEngine, cfg: dict) -> None:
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


def run_batch(engine: Engine | DataParallelEngine, cfg: dict) -> None:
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
    for i, (prompt, text) in enumerate(zip(prompts, outs, strict=True)):
        print(f"\n[{i}] {prompt!r}\n    → {text!r}")
    total_tok = sum(len(engine.tokenizer.encode(o)) for o in outs)
    print(f"\n{len(prompts)} requests, ~{total_tok} toks in {dt:.2f}s")


def parse_options(argv: list[str] | None = None) -> tuple[dict, bool]:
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
    p.add_argument(
        "--dp-size", type=int, help="单机 DP 进程数，每个进程使用一张可见 GPU"
    )
    p.add_argument("--host-kv-blocks", type=int, help="共享主机 KV 页数，0 表示关闭")
    p.add_argument("--host-cache-dir", help="可复用的主机页池目录，建议位于 /dev/shm")
    p.add_argument("--disk-kv-blocks", type=int, help="共享磁盘 KV 页数，0 表示关闭")
    p.add_argument("--disk-cache-dir", help="接收主机回收页和溢出页的本地磁盘目录")
    p.add_argument("--cache-namespace", help="隔离不同任务的 KV 缓存")
    p.add_argument("--prefix-backend", choices=PREFIX_BACKENDS)
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument(
        "--max-decode-seqs", type=int, help="Decode 槽位上限，默认与 max-num-seqs 相同"
    )
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument(
        "--adaptive-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="默认合并短 Prefill 并动态分块，使用 --no-adaptive-prefill 关闭",
    )
    p.add_argument(
        "--zos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="纯 Decode 默认提前提交一轮，使用 --no-zos 关闭",
    )
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        default=None,
        help="关闭 CUDA Graph 和 torch.compile",
    )
    p.add_argument("--batch", action="store_true", help="运行批量推理演示")
    args = p.parse_args(argv)

    cfg = load_config(args.config, DEFAULTS)
    merge_cli(cfg, args, tuple(DEFAULTS))
    if type(cfg["dp_size"]) is not int or cfg["dp_size"] < 1:
        p.error("dp_size must be a positive integer")
    return cfg, args.batch


def main() -> None:
    cfg, batch = parse_options()
    with build_engine(cfg) as engine:
        plans = (
            engine.memory_plans
            if isinstance(engine, DataParallelEngine)
            else [engine.memory_plan]
        )
        for rank, memory in enumerate(plans):
            print(
                f"GPU {rank} KV cache: {memory.num_blocks} blocks "
                f"({memory.kv_bytes / 2**30:.2f} GiB, "
                f"{memory.num_blocks * cfg['block_size']} token slots), "
                f"ZOS={'on' if cfg['zos'] else 'off'}, "
                f"adaptive_prefill={'on' if cfg['adaptive_prefill'] else 'off'}"
            )
        if batch:
            run_batch(engine, cfg)
        else:
            run_single(engine, cfg)
        if cfg["host_kv_blocks"]:
            print("KV page counts:", engine.flush_cache())


if __name__ == "__main__":
    main()
