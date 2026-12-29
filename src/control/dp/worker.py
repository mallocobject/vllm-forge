"""One spawned worker owns one CUDA device, engine, scheduler and local Radix tree."""

from __future__ import annotations

import traceback
from queue import Empty
from time import perf_counter_ns

import torch

from .cost_model import ProfileKey


def run_worker(rank, config, inbox, outbox, measure=False):
    try:
        torch.cuda.set_device(rank)
        from ..engine import Engine

        with Engine(config, device_index=rank) as engine:
            host_dir = engine.host_cache.store.directory if engine.host_cache else None
            outbox.send(
                (
                    "ready",
                    engine.memory_plan,
                    engine.model_runner.max_model_len,
                    host_dir,
                    ProfileKey.from_engine(engine) if measure else None,
                )
            )
            _serve(engine, inbox, outbox, measure)
    except BaseException:
        outbox.send(("error", traceback.format_exc()))
        raise
    finally:
        outbox.close()


def _serve(engine, inbox, outbox, measure):
    active = {}
    streaming = {}
    pages = engine.kv.track_prefix_changes()
    remaining = {}
    reported_decodes = 0
    started = {}
    prefill_ms = {}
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
                seq.num_disk_tokens,
                seq.num_restored_pages,
                prefill_ms.pop(ident, None),
            )
        )

    def report_progress():
        # Keep steady-state Decode free of control messages. This pipe is
        # ordered: the parent sees newly reusable pages before completion.
        nonlocal reported_decodes
        decodes = len(engine.scheduler.decode_slots.active)
        if pages or remaining or decodes != reported_decodes:
            outbox.send(("progress", remaining, pages, decodes))
            reported_decodes = decodes
            remaining.clear()
            pages.clear()

    while True:
        # Drain a bounded amount of new work between steps. Each worker can
        # continue decoding without a per-token barrier or a parent round trip.
        for _ in range(engine.config.max_num_seqs):
            try:
                message = inbox.get(block=not active)
            except Empty:
                break
            op = message[0]
            if op == "stop":
                return
            request_id = message[1]
            if op == "add":
                _, _, seq, stream = message
                if seq.route_plan is None or seq.route_plan.rank != engine.device.index:
                    raise ValueError("misrouted DP request")
                engine.enqueue(seq)
                if seq.is_finished:
                    result(seq, [])
                    continue
                active[request_id] = seq
                if stream:
                    streaming[request_id] = 0
            elif op == "cancel":
                seq = active.pop(request_id, None)
                if seq is not None:
                    engine.scheduler.cancel(seq)
                    report_progress()
                    result(seq, None)
            elif op == "flush":
                outbox.send(("reply", request_id, engine.flush_cache()))
            elif op == "reset":
                assert not active
                engine.reset_kv()
                outbox.send(("reply", request_id, None))
            elif op == "prefetch":
                engine.kv.prefetch(message[2], include_local=True)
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
                if ident in prefill_ms:
                    continue
                if left == active[ident].num_tokens:  # Preempted before sampling.
                    started.pop(ident, None)
                    continue
                first = started.setdefault(ident, begin)
                if not left:
                    prefill_ms[ident] = (end - first) / 1e6
        report_progress()
        for request_id, emitted in streaming.items():
            seq = active[request_id]
            if seq.num_completion_tokens > emitted:
                outbox.send(("token", request_id, seq.last_token))
                streaming[request_id] = seq.num_completion_tokens
        for request_id, tokens in outputs:
            result(active.pop(request_id), tokens)
