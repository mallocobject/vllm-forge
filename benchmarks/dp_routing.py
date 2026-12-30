"""Compare routing a warm-prefix burst to its L1 owner or to the DP group."""

import argparse
import random
from statistics import median
from time import perf_counter

from src import SamplingParams


def burst(engine, prompt, owner, *, automatic):
    engine.reset_kv()
    seed = SamplingParams(max_tokens=1, ignore_eos=True)
    engine.submit(prompt, seed, rank=owner).result()
    engine.flush_cache()

    sampling = SamplingParams(max_tokens=8, ignore_eos=True)
    common = prompt[:-1]
    prompts = [[*common, i] for i in range(1, 9)]
    rank = None if automatic else owner
    start = perf_counter()
    jobs = [engine.submit(row, sampling, rank=rank) for row in prompts]
    outputs = [job.result() for job in jobs]
    seconds = perf_counter() - start

    prefix = 4 * engine.config.block_size
    if any(len(row) != sampling.max_tokens for row in outputs):
        raise RuntimeError("incomplete generation")
    if any(job.num_prefix_tokens != prefix for job in jobs):
        raise RuntimeError("expected every request to reuse the complete prefix")
    on_owner = sum(job.rank == owner for job in jobs)
    uploaded = sum(job.num_host_tokens for job in jobs)
    # Only the first request on the peer should need an upload.
    if uploaded != (0 if on_owner == len(jobs) else prefix):
        raise RuntimeError(f"unexpected number of tokens read from L2: {uploaded}")
    return outputs, seconds, on_owner, uploaded


def compare(config, rounds):
    from src import DataParallelEngine

    rng = random.Random(9413)
    vocab = config.hf_config.vocab_size
    if max(8, rounds + 2) >= vocab:
        raise ValueError("not enough token IDs for the requested rounds")
    prompt = [rng.randrange(vocab) for _ in range(4 * config.block_size + 32)]
    times = {"owner": [], "auto": []}
    different = requests = generated = 0
    with DataParallelEngine(config) as engine:
        print("round  owner  mode   local  peer  host_tokens  burst_ms")
        for i in range(rounds + 2):
            # Give both methods the same warm KV. Alternate the owner and
            # reverse the order every two rounds to cover both GPU directions.
            prompt[0] = i + 1
            owner = i % 2
            order = ("auto", "owner") if (i // 2) % 2 else ("owner", "auto")
            results = {}
            for mode in order:
                rows, elapsed, local, uploaded = burst(
                    engine, prompt, owner, automatic=mode == "auto"
                )
                results[mode] = rows
                if i >= 2:
                    times[mode].append(elapsed)
                    print(
                        f"{i - 1:5}  {owner:5}  {mode:5}  {local:5}  "
                        f"{len(rows) - local:4}  {uploaded:11}  {1000 * elapsed:8.2f}"
                    )
            if i >= 2:
                for a, b in zip(results["owner"], results["auto"], strict=True):
                    requests += 1
                    generated += len(a)
                    different += a != b

    for name, values in times.items():
        print(
            f"{name}: median {1000 * median(values):.2f} ms, "
            f"{generated / sum(values):.2f} output tokens/s"
        )
    print(f"Greedy outputs differing across batch layouts: {different}/{requests}")


def main():
    from src import EngineConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-0.6B")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    config = EngineConfig(
        model=args.model,
        num_kv_blocks=20,
        host_kv_blocks=8,
        max_num_seqs=4,
        max_num_batched_tokens=1536,
        enforce_eager=args.enforce_eager,
    )
    compare(config, args.rounds)


if __name__ == "__main__":
    main()
