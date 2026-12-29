"""Paired single-GPU replay of arrivals during Decode. Run from the repo root."""

import argparse
import json
import random
from collections import defaultdict
from contextlib import nullcontext
from itertools import count
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from src import Engine, EngineConfig, SamplingParams

STEPS = 40
OUTPUT = 16
# Background Decode rows, then one tuple of prompt lengths per arrival step.
CASES = {
    "decode": (8, ()),
    "single": (8, ((32,),)),
    "burst": (8, ((32,) * 16,)),
    "stream": (8, ((32,),) * 16),
    "long8": (8, ((2048,),)),
    "long16": (16, ((2048,),)),
    "long24": (24, ((2048,),)),
    "long28": (28, ((2048,),)),
    "mixed": (8, ((2048, 32, 32, 32, 32),)),
}


def replay(engine, case, adaptive, seed):
    """Start timing after background Prefill, before any ZOS submission."""
    engine.reset_kv()
    scheduler = engine.scheduler
    scheduler.adaptive_prefill = adaptive
    rows, lengths = CASES[case]
    rng = random.Random(seed)

    def prompt(index, size):
        # Unique first token avoids prefix reuse changing the amount of work.
        return [1000 + index] + [rng.randrange(2000, 48000) for _ in range(size - 1)]

    background = SamplingParams(max_tokens=STEPS + 1, ignore_eos=True)
    requests = [engine.add_request(prompt(i, 64), background) for i in range(rows)]
    engine.step()
    assert len(scheduler.decode_batch) == rows and scheduler.pending is None
    incoming = SamplingParams(max_tokens=OUTPUT, ignore_eos=True)
    indices = count(rows)
    arrivals = {
        step: [prompt(next(indices), size) for size in group]
        for step, group in enumerate(lengths, start=2)
    }
    first = {}
    ttft, intervals, prefills = [], [], []
    ahead = 0
    torch.cuda.synchronize()
    start = previous = perf_counter_ns()
    for step in range(STEPS):
        if step in arrivals:
            received = perf_counter_ns()
            for ids in arrivals[step]:
                seq = engine.add_request(ids, incoming)
                requests.append(seq)
                first[seq] = received
        # With no preemptions, EOS or ready rows every active row produces
        # one sample. Extra work is exactly the mixed Prefill token count.
        active = len(scheduler.decode_slots.active)
        _, work = engine.step()
        now = perf_counter_ns()
        intervals.append((now - previous) / 1e6)
        previous = now
        prefills.append(work - active)
        ahead += scheduler.pending is not None
        for seq in list(first):
            if seq.num_completion_tokens:
                ttft.append((now - first.pop(seq)) / 1e6)
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) / 1e9

    assert scheduler.is_finished and not first and not engine.kv.pool.used_ids
    assert all(q.num_completion_tokens == q.max_tokens for q in requests)
    assert min(prefills) >= 0 and sum(prefills) == sum(map(sum, lengths))
    output = rows * STEPS + (len(requests) - rows) * OUTPUT
    tokens = [q.token_ids[q.num_prompt_tokens :] for q in requests]
    return {
        "case": case,
        "adaptive": adaptive,
        "zos": engine.zos,
        "seed": seed,
        "output": output,
        "seconds": elapsed,
        "tokens_s": output / elapsed,
        "ttft_ms": ttft,
        "itl_ms": intervals,
        "prefill_tokens": prefills,
        "ahead_steps": ahead,
    }, tokens


def replay_pair(engine, case, seed):
    # Alternate the order to avoid consistently timing one mode first.
    adaptive_first = seed % 2 == 0
    first, left = replay(engine, case, adaptive_first, seed)
    second, right = replay(engine, case, not adaptive_first, seed)
    differences = sum(a != b for a, b in zip(left, right, strict=True))
    first["different_sequences"] = second["different_sequences"] = differences
    return first, second


def percentile(values, fraction):
    if not values:
        return "-"
    return f"{sorted(values)[ceil(len(values) * fraction) - 1]:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-0.6B")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, help="Save paired measurements as JSONL")
    parser.add_argument("--no-zos", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    config = EngineConfig(
        model=args.model, dtype="bfloat16", num_kv_blocks=48, zos=not args.no_zos
    )
    samples = defaultdict(list)
    print(
        torch.cuda.get_device_name(), torch.__version__, f"zos={config.zos}", flush=True
    )
    output = args.output.open("a", encoding="utf-8") if args.output else nullcontext()
    with output as stream, Engine(config) as engine:
        for case in args.cases:
            for mode in (False, True):
                replay(engine, case, mode, seed=0)
            print(f"warmed up {case}", flush=True)
        for seed in range(1, args.rounds + 1):
            cases = args.cases.copy()
            random.Random(seed - 1).shuffle(cases)
            for case in cases:
                for row in replay_pair(engine, case, seed):
                    samples[case, row["adaptive"]].append(row)
                    if stream is not None:
                        print(json.dumps(row), file=stream, flush=True)
            print(f"paired round {seed}/{args.rounds}", flush=True)
    print_summary(samples, args.cases)


def print_summary(samples, cases):
    print(
        "case policy mixed ahead tok/s TTFT-p50-ms TTFT-p95-ms ITL-p99-ms differing-sequences"
    )
    for case in cases:
        for mode in (False, True):
            rows = samples[case, mode]
            first = [x for row in rows for x in row["ttft_ms"]]
            intervals = [x for row in rows for x in row["itl_ms"]]
            print(
                case,
                "adaptive" if mode else "baseline",
                median(sum(n > 0 for n in r["prefill_tokens"]) for r in rows),
                median(r["ahead_steps"] for r in rows),
                round(median(r["tokens_s"] for r in rows), 1),
                percentile(first, 0.5),
                percentile(first, 0.95),
                percentile(intervals, 0.99),
                sum(r["different_sequences"] for r in rows),
            )


if __name__ == "__main__":
    main()
