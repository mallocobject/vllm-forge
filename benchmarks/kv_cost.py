"""Calibrate service time from the first admitted Prefill step to the first token."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

from src import SamplingParams
from src.data import RoutePlan, Sequence
from src.router import CostModel, Workload


def workloads(tokens, active_decodes, block_size, all_splits):
    cases = set()
    for length in tokens:
        pages = length // block_size
        for decodes in active_decodes:
            # Always measure recomputing and keeping the same prefix in L1.
            cuts = range(pages + 1) if all_splits else {0, pages // 2, pages}
            for local in cuts:
                for end in cuts:
                    if end >= local:
                        cases.add(Workload(length, local, end - local, decodes))
    return sorted(cases)


def measure(engine, ids, case):
    """All setup, queue coalescing, tokenization and IPC stay outside the clock."""
    import torch

    engine.reset_kv()
    size = engine.block_size
    if case.local_pages:
        prefix = Sequence.from_prompt(ids[: case.local_pages * size], block_size=size)
        engine.kv.allocate(prefix)
        if prefix.num_host_tokens != case.local_pages * size:
            raise RuntimeError("could not seed the requested L1 prefix")
        engine.kv.deallocate(prefix)
        engine.flush_cache()

    if case.active_decodes:
        # Short, unshared contexts stay in one page throughout the timed steps.
        background = SamplingParams(max_tokens=size - 32, ignore_eos=True)
        for i in range(case.active_decodes):
            engine.add_request([i] * 32, background)
        engine.step()
        if len(engine.scheduler.decode_batch) != case.active_decodes:
            raise RuntimeError("background requests did not enter Decode in one step")
        engine.scheduler.policy.reset()

    seq = Sequence.from_prompt(
        ids[: case.tokens],
        block_size=size,
        sampling=SamplingParams(max_tokens=1, ignore_eos=True),
    )
    seq.route_plan = RoutePlan(
        engine.device.index, case.local_pages, case.restore_pages
    )
    seq.storage_keys()  # DP sends precomputed keys.
    engine.enqueue(seq)
    torch.cuda.synchronize(engine.device)
    start = perf_counter_ns()
    while not seq.is_finished:
        engine.step()
    elapsed = (perf_counter_ns() - start) / 1e6
    if (
        seq.num_prefix_tokens != (case.local_pages + case.restore_pages) * size
        or seq.num_host_tokens != case.restore_pages * size
        or len(engine.scheduler.decode_batch) != case.active_decodes
    ):
        raise RuntimeError(f"unexpected cache hits or Decode count for {case}")
    return elapsed


def calibrate(config, cases, rounds, warmup):
    from src import Engine
    from src.control.dp.worker import profile_key

    rng = random.Random(1714)
    length = max(case.tokens for case in cases)
    ids = [rng.randrange(config.hf_config.vocab_size) for _ in range(length)]
    samples = defaultdict(list)
    with Engine(config) as engine:
        key = profile_key(engine)
        if length > engine.model_runner.max_model_len:
            raise ValueError("input exceeds model context")
        # One immutable prefix, shared across all lengths and permutations.
        seed = engine.add_request(ids, SamplingParams(max_tokens=1, ignore_eos=True))
        while not seed.is_finished:
            engine.step()
        stats = engine.flush_cache()
        if stats["host_writes"] != length // config.block_size:
            raise RuntimeError(f"incomplete host warm-up: {stats}")
        # Mirror DP bookkeeping. Each measure() resets the previous deltas.
        engine.kv.track_prefix_changes()
        order = cases.copy()
        print(key, flush=True)
        for trial in range(-warmup, rounds):
            rng.shuffle(order)
            for case in order:
                elapsed = measure(engine, ids, case)
                if trial >= 0:
                    samples[case].append(elapsed)
            print(f"round {trial + 1}/{rounds} complete", flush=True)
        if engine.flush_cache()["host_writes"] != stats["host_writes"]:
            raise RuntimeError("calibration unexpectedly replaced host pages")
    return CostModel(key, samples)


def main():
    from src import EngineConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[288, 544, 1056])
    parser.add_argument("--active-decodes", type=int, nargs="+", default=[0])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--all-splits", action="store_true", help="Measure every feasible L1/L2 split"
    )
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--prefix-backend", choices=("hash", "radix"), default="radix")
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16"), default="auto"
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--adaptive-prefill", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cache-namespace", default="")
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0 or min(args.tokens) <= 0:
        parser.error(
            "positive rounds and token counts, and non-negative warmup required"
        )
    if args.block_size <= 0 or args.block_size % 256:
        parser.error("--block-size must be a positive multiple of 256")
    decodes = max(args.active_decodes)
    if min(args.active_decodes) < 0 or args.max_num_batched_tokens < max(
        1, decodes * 32
    ):
        parser.error(
            "active Decode rows must be non-negative and fit one background Prefill"
        )
    length = max(args.tokens)
    pages = (length + args.block_size - 1) // args.block_size
    config = EngineConfig(
        model=args.model,
        block_size=args.block_size,
        context_len=max(2048, length),
        dtype=args.dtype,
        prefix_backend=args.prefix_backend,
        max_num_seqs=max(2, 1 << decodes.bit_length()),
        max_num_batched_tokens=args.max_num_batched_tokens,
        num_kv_blocks=pages + decodes,
        host_kv_blocks=max(1, length // args.block_size),
        enforce_eager=args.enforce_eager,
        adaptive_prefill=args.adaptive_prefill,
        cache_namespace=args.cache_namespace,
    )
    cases = workloads(
        args.tokens, args.active_decodes, args.block_size, args.all_splits
    )
    model = calibrate(config, cases, args.rounds, args.warmup)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print("tokens  decode  L1_pages  H2D_pages  service_ms  saved_ms")
    for case in cases:
        cost = model.estimate(case)
        print(
            f"{case.tokens:6}  {case.active_decodes:6}  {case.local_pages:8}  "
            f"{case.restore_pages:9}  {cost.service_ms:10.3f}  {cost.savings_ms:8.3f}"
        )
    print(f"saved {len(cases)} workloads to {args.output}")


if __name__ == "__main__":
    main()
