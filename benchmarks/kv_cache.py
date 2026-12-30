"""Check fixed L2 capacity and compare cold, cross-GPU and local prefix hits."""

import argparse
import random
from statistics import median
from time import perf_counter

from src import SamplingParams


def timed_request(engine, prompt, rank, *, local=0, host=0, auto=False):
    sampling = SamplingParams(max_tokens=1, ignore_eos=True)
    start = perf_counter()
    job = engine.submit(prompt, sampling, rank=None if auto else rank)
    tokens = job.result()
    elapsed = (perf_counter() - start) * 1000
    if job.rank != rank or job.route.local_tokens != local:
        raise RuntimeError(
            f"expected GPU {rank} with {local} L1 tokens, got {job.route}"
        )
    if auto and job.route.hotspot != bool(host):
        raise RuntimeError(f"unexpected hotspot decision: {job.route}")
    actual = job.num_prefix_tokens - job.num_host_tokens, job.num_host_tokens
    if actual != (local, host):
        raise RuntimeError(
            f"GPU {rank} expected {(local, host)} L1/L2 tokens, got {actual}"
        )
    return tokens, elapsed


def replay(config, rounds, *, auto_route=False):
    from src import DataParallelEngine

    rng = random.Random(413)
    size = config.hf_config.vocab_size
    prefix = config.block_size * 4
    host_pages = min(4, config.host_kv_blocks)
    host = config.block_size * host_pages
    prompt = [rng.randrange(size) for _ in range(prefix + 32)]
    samples = []
    if rounds + 2 > size:
        raise ValueError("not enough unique first tokens for the requested rounds")
    with DataParallelEngine(config) as engine:
        print("round  source  cold_ms  shared_ms  local_ms")
        for i in range(rounds + 2):
            # Each new first token invalidates the whole chain. Keep L2 across
            # rounds so a full pool must replace the old, unrelated leaves.
            prompt[0] = i
            source = i % 2
            engine.reset_kv()
            cold, cold_ms = timed_request(engine, prompt, source)
            stats = engine.flush_cache()
            written = (i + 1) * host_pages
            expected = min(written, config.host_kv_blocks)
            if (
                any(s["backup_dropped"] or s["host_ready"] != expected for s in stats)
                or sum(s["host_writes"] for s in stats) != written
                or sum(s["host_evictions"] for s in stats) != written - expected
            ):
                raise RuntimeError(f"unexpected host page accounting: {stats}")

            if auto_route:
                # An idle owner wins on affinity. While it is busy, two more
                # consecutive wins trigger one hotspot redirect to the peer.
                local, local_ms = timed_request(
                    engine, prompt, source, local=prefix, auto=True
                )
                busy = engine.submit(
                    [1], SamplingParams(max_tokens=128, ignore_eos=True), rank=source
                )
                try:
                    win = engine.submit(prompt, SamplingParams(max_tokens=1))
                    shared, shared_ms = timed_request(
                        engine, prompt, 1 - source, host=host, auto=True
                    )
                    if win.rank != source or win.result() != cold:
                        raise RuntimeError(f"unexpected owner result: {win.route}")
                finally:
                    busy.cancel()
                    engine.flush_cache()
            else:
                shared, shared_ms = timed_request(engine, prompt, 1 - source, host=host)
                local, local_ms = timed_request(
                    engine, prompt, 1 - source, local=prefix
                )
            if shared != local or shared != cold:
                raise RuntimeError(f"greedy tokens differ: {cold}, {shared}, {local}")
            if i >= 2:
                samples.append((cold_ms, shared_ms, local_ms))
                print(
                    f"{i - 1:5}  {source:6}  {cold_ms:7.2f}  "
                    f"{shared_ms:9.2f}  {local_ms:8.2f}"
                )
        print("median ms", *(round(median(c), 2) for c in zip(*samples, strict=True)))
        stats = engine.flush_cache()
        if sum(s["host_reads"] for s in stats) != (rounds + 2) * host_pages:
            raise RuntimeError(f"unexpected upload count: {stats}")
        print("pages", stats)
        if auto_route:
            print(f"{rounds} automatic local and {rounds} hotspot redirects verified")


def main():
    from src import EngineConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-0.6B")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--host-kv-blocks", type=int, default=8)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--auto-route",
        action="store_true",
        help="Verify L1 affinity and hotspot redirects",
    )
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    if args.host_kv_blocks <= 0:
        parser.error("--host-kv-blocks must be positive")
    config = EngineConfig(
        model=args.model,
        max_num_seqs=4,
        num_kv_blocks=16,
        host_kv_blocks=args.host_kv_blocks,
        enforce_eager=args.enforce_eager,
    )
    replay(config, args.rounds, auto_route=args.auto_route)


if __name__ == "__main__":
    main()
