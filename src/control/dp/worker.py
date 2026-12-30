"""One spawned worker owns one CUDA device, engine, scheduler and local Radix tree."""

from __future__ import annotations

import traceback
from queue import Empty
from threading import RLock
from time import perf_counter_ns
from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

from ...data.cache import cache_counters
from ...router import ProfileKey, Workload

if TYPE_CHECKING:
    from ..engine import TokenEngine


def profile_key(engine: TokenEngine) -> ProfileKey:
    """Collect device-specific calibration fields where the model is loaded."""
    config = engine.config
    return ProfileKey(
        cache_id=config.cache_id(engine.model.kv_layout, str(engine.dtype)),
        gpu=torch.cuda.get_device_name(engine.device),
        torch_version=str(torch.__version__),
        block_size=config.block_size,
        max_num_batched_tokens=config.max_num_batched_tokens,
        enforce_eager=config.enforce_eager,
        adaptive_prefill=config.adaptive_prefill,
        prefix_backend=config.prefix_backend,
    )


def run_worker(rank, config, inbox, outbox, measure=False):
    try:
        # Each spawned worker owns its own progress bars. A local lock avoids
        # leaving a named semaphore behind if the GPU process is killed.
        tqdm.set_lock(RLock())
        torch.cuda.set_device(rank)
        from ..engine import TokenEngine

        boot = inbox.get()
        if boot[0] == "stop":
            return
        if boot[0] != "init":
            raise RuntimeError("expected router initialization")
        with TokenEngine(config, device_index=rank, eos_token_id=boot[1]) as engine:
            host_dir = engine.host_cache.store.directory if engine.host_cache else None
            outbox.send(
                (
                    "ready",
                    engine.memory_plan,
                    engine.model_runner.max_model_len,
                    host_dir,
                    profile_key(engine) if measure else None,
                )
            )
            _serve(engine, inbox, outbox, measure)
    except BrokenPipeError:
        # The router has already shut down.
        return
    except BaseException:  # noqa: BLE001 - forward worker failures to the router
        outbox.send(("error", traceback.format_exc()))
    finally:
        outbox.close()


def _serve(engine, inbox, outbox, measure):
    active = {}
    streaming = {}
    pages = engine.kv.track_prefix_changes()
    remaining = {}
    reported_decodes = 0
    started = {}
    timings = {}
    engine.scheduler.on_prefill_progress = remaining.__setitem__

    def result(seq, tokens):
        ident = seq.seq_id
        streaming.pop(ident, None)
        started.pop(ident, None)
        outbox.send(
            (
                "result",
                ident,
                tokens,
                seq.num_prefix_tokens,
                seq.num_host_tokens,
                seq.num_restored_pages,
                timings.pop(ident, None),
            )
        )

    def report_progress():
        # Keep steady-state Decode free of control messages. This pipe is
        # ordered: the router sees newly reusable pages before completion.
        nonlocal reported_decodes
        decodes = len(engine.scheduler.decode_slots.active)
        if pages or remaining or decodes != reported_decodes:
            outbox.send(("progress", remaining, pages, decodes))
            reported_decodes = decodes
            remaining.clear()
            pages.clear()

    while True:
        # Drain a bounded amount of new work between steps. Each worker can
        # continue decoding without a per-token barrier or a router round trip.
        for _ in range(engine.config.max_num_seqs):
            try:
                message = inbox.get(block=not active)
            except Empty:
                break
            op = message[0]
            if op == "stop":
                return
            if op == "add":
                _, seq, stream = message
                if seq.route_plan is None or seq.route_plan.rank != engine.device.index:
                    raise ValueError("misrouted DP request")
                engine.enqueue(seq)
                if seq.is_finished:
                    result(seq, [])
                    continue
                active[seq.seq_id] = seq
                if stream:
                    streaming[seq.seq_id] = 0
                continue
            _, request_id = message
            if op == "cancel":
                seq = active.pop(request_id, None)
                if seq is not None:
                    engine.scheduler.cancel(seq)
                    report_progress()
                    result(seq, None)
            elif op == "flush":
                if engine.host_cache is not None:
                    engine.host_cache.flush()
                outbox.send(("reply", request_id, cache_counters(engine.host_cache)))
            elif op == "host_ready":
                outbox.send(("reply", request_id, engine.host_cache.store.ready_count))
            elif op == "reset":
                assert not active
                engine.reset_kv()
                outbox.send(("reply", request_id, None))
            else:
                raise ValueError(f"unknown worker command {op!r}")
        if not active:
            continue
        if measure:
            begin = perf_counter_ns()
        outputs, _ = engine.step()
        if measure and remaining:
            # Clock the first admitted Prefill step through the first sample.
            # No CUDA synchronization or IPC on the steady Decode path.
            end = perf_counter_ns()
            for ident, left in remaining.items():
                if ident in timings:
                    continue
                if left == active[ident].num_tokens:  # Preempted before sampling.
                    started.pop(ident, None)
                    continue
                if ident not in started:
                    seq = active[ident]
                    local = seq.num_prefix_tokens - seq.num_host_tokens
                    started[ident] = (
                        begin,
                        Workload(
                            seq.num_prompt_tokens,
                            local // seq.block_size,
                            seq.num_host_tokens // seq.block_size,
                            reported_decodes,
                        ),
                    )
                if not left:
                    first, shape = started.pop(ident)
                    timings[ident] = (end - first) / 1e6, shape
        report_progress()
        for request_id, emitted in streaming.items():
            seq = active[request_id]
            if seq.num_completion_tokens > emitted:
                outbox.send(("token", request_id, seq.last_token, seq.is_finished))
                streaming[request_id] = seq.num_completion_tokens
        for request_id, tokens in outputs:
            result(active.pop(request_id), tokens)
