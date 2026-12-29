"""Compare cold, cross-GPU host and local prefix hits on one two-GPU server."""

import argparse
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

from src import DataParallelEngine, EngineConfig, SamplingParams


def timed_request(engine, prompt, rank, *, local=0, host=0, disk=0, auto=False):
    sampling = SamplingParams(max_tokens=1, ignore_eos=True)
    start = perf_counter()
    job = engine.submit(prompt, sampling, rank=None if auto else rank)
    tokens = job.result()
    elapsed = (perf_counter() - start) * 1000
    if auto and (
        job.rank != rank
        or job.route.local_tokens != local
        or job.route.host_tokens != host
    ):
        raise RuntimeError(
            f"expected GPU {rank} with {local}/{host} tokens, got {job.route}"
        )
    gpu = job.num_prefix_tokens - job.num_host_tokens - job.num_disk_tokens
    if (gpu, job.num_host_tokens, job.num_disk_tokens) != (local, host, disk):
        raise RuntimeError(
            f"GPU {rank} expected {(local, host, disk)} local/host/disk tokens, "
            f"got {(gpu, job.num_host_tokens, job.num_disk_tokens)}"
        )
    return tokens, elapsed


def replay(config, rounds, *, auto_route=False):
    rng = random.Random(413)
    size = config.hf_config.vocab_size
    prefix = config.block_size * 4
    host_pages = min(4, config.host_kv_blocks)
    host = config.block_size * host_pages
    disk = prefix - host if config.disk_kv_blocks else 0
    # A later stream of at least host_kv_blocks distinct pages must evict
    # this entire prompt, including its first page.
    checkpoint = rounds + 1 - (config.host_kv_blocks + 3) // 4
    prompt = [rng.randrange(size) for _ in range(prefix + 32)]
    samples = []
    if rounds + 2 > size:
        raise ValueError("not enough unique first tokens for the requested rounds")
    with DataParallelEngine(config) as engine:
        print("round  source  cold_ms  prefetch_ms  shared_ms  local_ms")
        for i in range(rounds + 2):
            # Change the first page so all chained keys are cold. Warm both
            # directions once, then alternate the source GPU between rounds.
            prompt[0] = i
            source = i % 2
            engine.reset_kv()
            cold, t0 = timed_request(engine, prompt, source)
            stats = engine.flush_cache()
            if any(s["backup_dropped"] or s["disk_errors"] for s in stats):
                raise RuntimeError(f"incomplete prefix backup: {stats}")
            if config.disk_cache_dir:
                # Proactive reclamation may have freed host slots before the
                # next arrival. Each unique page is either resident or spilled.
                resident = stats[source]["host_ready"]
                expected = (i + 1) * 4 - resident
                writes = sum(s["disk_writes"] for s in stats)
                if writes != expected:
                    raise RuntimeError(
                        f"expected {expected} overflow pages, got {writes}"
                    )
                if i == checkpoint:
                    evicted, reference = prompt.copy(), cold
            warm_ms = 0.0
            if disk:
                start = perf_counter()
                engine.prefetch_prefix(prompt)
                engine.flush_cache()
                warm_ms = (perf_counter() - start) * 1000
            if auto_route:
                # With both ranks idle, affinity must win. A short background
                # input keeps the owner busy without publishing any new pages.
                local, t2 = timed_request(
                    engine, prompt, source, local=prefix, auto=True
                )
                busy = engine.submit(
                    [1], SamplingParams(max_tokens=128, ignore_eos=True), rank=source
                )
                try:
                    shared, t1 = timed_request(
                        engine, prompt, 1 - source, host=host, auto=True
                    )
                finally:
                    busy.cancel()
                    engine.flush_cache()
            else:
                shared, t1 = timed_request(
                    engine, prompt, 1 - source, host=host, disk=disk
                )
                local, t2 = timed_request(engine, prompt, 1 - source, local=prefix)
            if shared != local or shared != cold:
                raise RuntimeError(f"greedy tokens differ: {cold}, {shared}, {local}")
            if i >= 2:
                samples.append((t0, warm_ms, t1, t2))
                print(
                    f"{i - 1:5}  {source:6}  {t0:7.2f}  {warm_ms:11.2f}  "
                    f"{t1:9.2f}  {t2:8.2f}"
                )
        print("median ms", *(round(median(c), 2) for c in zip(*samples, strict=True)))
        stats = engine.flush_cache()
        if config.disk_cache_dir:
            expected_reads = (rounds + 2) * (4 - host_pages)
            if sum(s["disk_reads"] for s in stats) != expected_reads:
                raise RuntimeError(f"expected {expected_reads} suffix reads: {stats}")
        print("pages", stats)
        if auto_route:
            print(
                f"{rounds} automatic local and {rounds} automatic cross-GPU routes verified"
            )

    if config.disk_cache_dir:
        if checkpoint < 0:
            print("no complete prompt evicted; increase --rounds for the restart check")
            return
        # New workers and an empty host pool, with only SSD files carried over.
        with DataParallelEngine(config) as engine:
            engine.prefetch_prefix(evicted)
            stats = engine.flush_cache()
            if stats[0]["disk_reads"] != 4:
                raise RuntimeError(f"disk warm-up did not restore 4 pages: {stats}")
            result, _ = timed_request(engine, evicted, 1, host=host, disk=disk)
            if result != reference:
                raise RuntimeError("greedy token changed after disk recovery")
            stats = engine.flush_cache()
            if sum(s["disk_reads"] for s in stats) != 4:
                raise RuntimeError(f"duplicate reads after disk recovery: {stats}")
            print("disk restart passed", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-0.6B")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--host-kv-blocks", type=int, default=8)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--auto-route",
        action="store_true",
        help="Verify affinity and load-based placement",
    )
    parser.add_argument(
        "--disk-dir", type=Path, help="Run a restart check in a temporary subdirectory"
    )
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    if args.host_kv_blocks <= 0:
        parser.error("--host-kv-blocks must be positive")
    if args.auto_route and args.host_kv_blocks < 4:
        parser.error("--auto-route needs at least 4 host pages for the shared prefix")
    directory = nullcontext()
    if args.disk_dir:
        args.disk_dir.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=args.disk_dir)
    with directory as disk:
        config = EngineConfig(
            model=args.model,
            max_num_seqs=4,
            num_kv_blocks=16,
            host_kv_blocks=args.host_kv_blocks,
            disk_cache_dir=disk,
            disk_kv_blocks=16 if disk else 0,
            enforce_eager=args.enforce_eager,
        )
        replay(config, args.rounds, auto_route=args.auto_route)


if __name__ == "__main__":
    main()
