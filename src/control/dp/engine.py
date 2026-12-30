"""Client of the single-host DP router. Owns process lifetime and caller futures."""

from __future__ import annotations

import multiprocessing as mp
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, suppress
from copy import copy
from itertools import count
from pathlib import Path
from queue import Queue
from weakref import proxy, ref

import torch

from ...data import SamplingParams
from ...router import CostModel, Route, RouterConfig, ServiceCost, run_router
from ...router.requests import Prompt, batch_requests
from ..config import EngineConfig
from .worker import run_worker


class Generation(Future[list[int]]):
    """One asynchronous generation. result() returns only the new token IDs."""

    def __init__(self, engine: DataParallelEngine, stream: bool):
        super().__init__()
        self._owner = ref(engine)
        self._accepted: Future[Route] = Future()
        self._stream = Queue() if stream else None
        self.num_prefix_tokens = 0
        self.num_host_tokens = 0
        self.num_restored_pages = 0
        self.prefill_ms: float | None = None
        self.cost: ServiceCost | None = None

    @property
    def route(self) -> Route:
        return self._accepted.result()

    @property
    def rank(self) -> int:
        return self.route.rank

    def add_done_callback(self, fn):
        # User callbacks can submit another request and wait for its route.
        # The sole pipe reader must remain free to deliver that reply.
        def notify(job):
            owner = job._owner()
            if owner is not None and threading.current_thread() is owner._reader:
                owner._callbacks.submit(fn, job)
            else:
                fn(job)

        super().add_done_callback(notify)


class _RemoteTokenizer:
    """Keep encode/decode available without loading another tokenizer."""

    def __init__(self, engine, eos_token_id):
        self._engine = proxy(engine)
        self.eos_token_id = eos_token_id

    def encode(self, text, **kwargs):
        return self._engine._request("encode", text, kwargs).result()

    def decode(self, ids, **kwargs):
        return self._engine._request("decode", ids, kwargs).result()


class DataParallelEngine:
    def __init__(
        self,
        config: EngineConfig,
        dp_size: int = 2,
        *,
        cost_profile: str | Path | None = None,
    ):
        if type(dp_size) is not int or not 1 <= dp_size <= torch.cuda.device_count():
            raise ValueError("dp_size must be between 1 and the number of visible GPUs")
        self.config = copy(config)
        cost_model = CostModel.load(cost_profile) if cost_profile is not None else None
        self.dp_size = dp_size
        self._lock = threading.Lock()
        self._writer = threading.Lock()
        self._callbacks = ThreadPoolExecutor(1, thread_name_prefix="forge-callbacks")
        self._ids = count()
        self._pending: dict[int, Future] = {}
        self._error = None
        self._closed = False
        self._temp = None
        self._router = self._reader = self._conn = None
        self._workers = []
        self._inboxes = []
        try:
            if config.host_kv_blocks and not config.host_cache_dir:
                self._temp = tempfile.TemporaryDirectory(
                    prefix="forge-dp-", dir="/dev/shm"
                )
                self.config.host_cache_dir = self._temp.name
            self._start(cost_model)
        except BaseException:
            self.close()
            raise

    def _start(self, cost_model: CostModel | None) -> None:
        # Siblings let the client reap all workers even if the router crashes.
        ctx = mp.get_context("spawn")
        outboxes = []
        with ExitStack() as handles:
            for rank in range(self.dp_size):
                inbox = ctx.Queue()
                self._inboxes.append(inbox)
                outbox, sender = ctx.Pipe(duplex=False)
                handles.callback(outbox.close)
                outboxes.append(outbox)
                worker = ctx.Process(
                    target=run_worker,
                    args=(rank, self.config, inbox, sender, cost_model is not None),
                    name=f"forge-dp-{rank}",
                )
                with sender:
                    worker.start()
                self._workers.append(worker)
            router_config = RouterConfig(
                model=self.config.model,
                vocab_size=self.config.hf_config.vocab_size,
                context_len=self.config.context_len,
                block_size=self.config.block_size,
                cache_prefixes=self.config.prefix_backend != "noop",
                host_kv_blocks=self.config.host_kv_blocks,
            )
            self._conn, server = ctx.Pipe()
            router = ctx.Process(
                target=run_router,
                args=(router_config, server, self._inboxes, outboxes, cost_model),
                name="forge-router",
            )
            with server:
                router.start()
            self._router = router

        message = self._read()
        if message[0] != "ready":
            raise RuntimeError("expected router initialization")
        _, self.memory_plans, eos = message
        self.tokenizer = _RemoteTokenizer(self, eos)
        self._reader = threading.Thread(
            target=self._receive, name="forge-results", daemon=True
        )
        self._reader.start()

    def _read(self):
        try:
            message = self._conn.recv()
        except (EOFError, OSError):
            if self._closed:
                raise RuntimeError("DataParallelEngine is closed") from None
            raise RuntimeError("DP router exited") from None
        if message[0] == "error":
            raise RuntimeError(f"DP router failed\n{message[1]}")
        return message

    @staticmethod
    def _reject(future, error):
        if isinstance(future, Generation) and not future._accepted.done():
            future._accepted.set_exception(error)
        if future.set_running_or_notify_cancel():
            future.set_exception(error)

    def _fail(self, error: Exception) -> None:
        with self._lock:
            self._error = error
            pending, self._pending = self._pending, {}
        for future in pending.values():
            self._reject(future, error)

    def _receive(self) -> None:
        try:
            while True:
                op, ident, value, *metrics = self._read()
                with self._lock:
                    future = self._pending[ident]
                    if op == "accepted":
                        future._accepted.set_result(value)
                        continue
                    if op == "text":
                        future._stream.put(value)
                        continue
                    # Leave the caller reachable by _fail on a malformed reply.
                    if op == "result":
                        (
                            future.num_prefix_tokens,
                            future.num_host_tokens,
                            future.num_restored_pages,
                            future.prefill_ms,
                            future.cost,
                        ) = metrics
                        if not future._accepted.done():
                            raise RuntimeError("received a result before its route")
                    elif op not in ("reply", "rejected"):
                        raise RuntimeError(f"unknown router reply {op!r}")
                    del self._pending[ident]
                if op == "rejected":
                    self._reject(future, value)
                elif future.set_running_or_notify_cancel():
                    future.set_result(value)
        except Exception as exc:  # noqa: BLE001 - never strand callers on a dead reader
            self._fail(exc)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("DataParallelEngine is closed")
        if self._error is not None:
            raise self._error

    def _cancel(self, ident):
        with self._writer:
            if not self._closed and self._error is None:
                with suppress(OSError):
                    self._conn.send(("cancel", ident))

    def _request(self, op, *args, future=None):
        if future is None:
            future = Future()
        # A blocked write must not prevent the reader from draining replies.
        with self._writer:
            with self._lock:
                self._check_open()
                ident = next(self._ids)
                self._pending[ident] = future
            if op == "add":
                owner = ref(self)

                def finished(request):
                    if isinstance(request, Generation) and request._stream is not None:
                        request._stream.put(None)
                    engine = owner()
                    if request.cancelled() and engine is not None:
                        engine._cancel(ident)

                # Cancellation and stream termination are internal and ordered.
                Future.add_done_callback(future, finished)
            try:
                self._conn.send((op, ident, *args))
            except BaseException:
                with self._lock:
                    self._pending.pop(ident, None)
                raise
        return future

    def submit(
        self,
        prompt: Prompt,
        sampling_params: SamplingParams | None = None,
        *,
        rank: int | None = None,
        max_restore_pages: int | None = None,
    ) -> Generation:
        """Return after the router validates and places the request."""
        return self._submit(prompt, sampling_params, rank, max_restore_pages, False)

    def _submit(self, prompt, params, rank, max_restore_pages, stream) -> Generation:
        future = Generation(self, stream)
        self._request(
            "add",
            prompt,
            params,
            rank,
            max_restore_pages,
            "stream" if stream else "ids",
            future=future,
        )
        future._accepted.result()
        return future

    def generate_batch(
        self,
        prompts: list[Prompt],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        self._check_open()
        jobs = []
        try:
            # Pipeline submissions without a per-row placement round trip.
            for prompt, sp in batch_requests(prompts, sampling_params):
                jobs.append(self._request("add", prompt, sp, None, None, "text"))
            done, _ = wait(jobs, return_when=FIRST_EXCEPTION)
            for job in done:
                if job.exception() is not None:
                    job.result()
            return [job.result() for job in jobs]
        finally:
            for job in jobs:
                job.cancel()

    def generate(
        self,
        prompt: Prompt,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
    ) -> Iterator[str]:
        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            max_tokens=max_new_tokens,
        )
        future = self._submit(prompt, sp, None, None, True)
        try:
            while (text := future._stream.get()) is not None:
                yield text
            future.result()
        finally:
            future.cancel()

    def routing_stats(self) -> list[dict[str, int]]:
        """Snapshot each rank's last reported L1 membership and reserved load."""
        return self._request("stats").result()

    def flush_cache(self) -> list[dict[str, int]]:
        return self._request("flush").result()

    def reset_kv(self) -> None:
        self._request("reset").result()

    @staticmethod
    def _join(process, timeout):
        process.join(timeout)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()

    def close(self) -> None:
        with self._writer:
            if self._closed:
                return
            self._closed = True
            if self._reader is not None:
                with suppress(OSError):
                    self._conn.send(("stop",))
        if self._router is not None:
            self._join(self._router, 5 if self._reader is not None else 1)
        for inbox in self._inboxes:
            inbox.put(("stop",))
        for worker in self._workers:
            self._join(worker, 15 if self._reader is not None else 1)
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join()
        self._fail(RuntimeError("DataParallelEngine is closed"))
        self._callbacks.shutdown(wait=False)
        if self._conn is not None:
            self._conn.close()
        for inbox in self._inboxes:
            inbox.cancel_join_thread()
            inbox.close()
        if self._temp:
            self._temp.cleanup()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
