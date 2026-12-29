"""Single-server DP inference with independent continuous batches on each GPU."""

from __future__ import annotations

import logging
import multiprocessing as mp
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from copy import copy
from itertools import count
from multiprocessing.connection import wait
from pathlib import Path
from queue import Queue
from weakref import ref

import torch
from transformers import AutoTokenizer

from ...data import SamplingParams, Sequence
from ..config import EngineConfig
from ..requests import Prompt, batch_requests, make_request
from .cost_model import CostModel
from .policy import Route
from .router import PrefixRouter
from .worker import run_worker


class Generation(Future[list[int]]):
    """One asynchronous generation. result() returns only the new token IDs."""

    def __init__(self, route: Route, stream: bool):
        super().__init__()
        self.route = route
        self.rank = route.rank
        self.num_prefix_tokens = 0
        self.num_host_tokens = 0
        self.num_disk_tokens = 0
        self.num_restored_pages = 0
        self.prefill_ms: float | None = None
        self._stream = Queue() if stream else None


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
        model = CostModel.load(cost_profile) if cost_profile is not None else None
        self.dp_size = dp_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model, trust_remote_code=True
        )
        self._lock = threading.Lock()
        self._ids = count()
        self._pending: dict[int, Future] = {}
        self._error = None
        self._closed = False
        self._temp = None
        self._host_index = None
        self._workers = []
        self._inboxes = []
        self._outboxes = {}
        self._reader = None
        try:
            if config.host_kv_blocks and not config.host_cache_dir:
                self._temp = tempfile.TemporaryDirectory(
                    prefix="forge-dp-", dir="/dev/shm"
                )
                self.config.host_cache_dir = self._temp.name
            ctx = mp.get_context("spawn")
            for rank in range(dp_size):
                inbox = ctx.Queue()
                outbox, sender = ctx.Pipe(duplex=False)
                worker = ctx.Process(
                    target=run_worker,
                    args=(rank, self.config, inbox, sender, model is not None),
                    name=f"forge-dp-{rank}",
                )
                worker.start()
                sender.close()
                self._inboxes.append(inbox)
                self._outboxes[outbox] = rank
                self._workers.append(worker)
            self._start(model)
        except BaseException:
            self.close()
            raise

    def _start(self, model: CostModel | None) -> None:
        starting = self._outboxes.copy()
        self.memory_plans = [None] * self.dp_size
        max_lens = set()
        host_dirs = set()
        cost_models = [None] * self.dp_size
        while starting:
            for conn in wait(starting):
                rank = starting.pop(conn)
                try:
                    message = conn.recv()
                except EOFError:
                    raise RuntimeError(f"GPU {rank} exited during startup") from None
                if message[0] != "ready":
                    raise RuntimeError(f"GPU {rank} startup failed\n{message[1]}")
                _, plan, max_len, host_dir, key = message
                self.memory_plans[rank] = plan
                max_lens.add(max_len)
                host_dirs.add(host_dir)
                if model is not None:
                    if key == model.key:
                        cost_models[rank] = model
                    else:
                        logging.getLogger(__name__).warning(
                            "Ignoring incompatible KV cost profile on GPU %d", rank
                        )
        if len(max_lens) != 1:
            raise RuntimeError("DP workers reported different model context lengths")
        self._max_len = max_lens.pop()
        if len(host_dirs) != 1:
            raise RuntimeError("DP workers opened different host KV caches")
        host_dir = host_dirs.pop()
        if host_dir is not None and self.config.prefix_backend != "noop":
            from ...data.cache.page_store import PageIndex

            self._host_index = PageIndex(host_dir)
        self._router = PrefixRouter(
            [plan.num_blocks for plan in self.memory_plans],
            self.config.block_size,
            self._host_index,
            disk_slots=self.config.disk_kv_blocks,
            cost_models=cost_models,
        )
        self._reader = threading.Thread(
            target=self._receive, name="forge-results", daemon=True
        )
        self._reader.start()

    def _fail(self, error: Exception) -> None:
        with self._lock:
            self._error = error
            pending, self._pending = self._pending, {}
        for future in pending.values():
            if future.set_running_or_notify_cancel():
                future.set_exception(error)

    def _receive(self) -> None:
        connections = self._outboxes.copy()
        try:
            while connections:
                for conn in wait(connections):
                    rank = connections[conn]
                    try:
                        message = conn.recv()
                    except EOFError:
                        if self._closed:
                            del connections[conn]
                            continue
                        raise RuntimeError(f"GPU {rank} worker exited") from None
                    op = message[0]
                    if op == "error":
                        raise RuntimeError(f"GPU {rank} worker failed\n{message[1]}")
                    with self._lock:
                        if op == "progress":
                            self._router.update(rank, *message[1:])
                            continue
                        ident = message[1]
                        if op == "token":
                            self._pending[ident]._stream.put(message[2])
                            continue
                        # Keep the caller reachable by _fail if a reply is malformed.
                        future = self._pending[ident]
                        result = message[2]
                        if op == "result":
                            (
                                future.num_prefix_tokens,
                                future.num_host_tokens,
                                future.num_disk_tokens,
                                future.num_restored_pages,
                                future.prefill_ms,
                            ) = message[3:]
                            self._router.finish(rank, ident)
                        elif op != "reply":
                            raise RuntimeError(f"unknown GPU {rank} reply {op!r}")
                        del self._pending[ident]
                    if future.set_running_or_notify_cancel():
                        future.set_result(result)
        except Exception as exc:  # noqa: BLE001 - never leave callers waiting on a dead reader
            self._fail(exc)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("DataParallelEngine is closed")
        if self._error is not None:
            raise self._error

    def _make_request(
        self, prompt: Prompt, sampling: SamplingParams | None = None
    ) -> Sequence:
        self._check_open()
        seq = make_request(
            self.tokenizer,
            prompt,
            sampling,
            block_size=self.config.block_size,
            context_len=self.config.context_len,
            max_model_len=self._max_len,
        )
        # Reject bad IDs in the parent before they can take down a GPU worker.
        size = self.config.hf_config.vocab_size
        if any(
            type(token) is not int or not 0 <= token < size for token in seq.token_ids
        ):
            raise ValueError("expected token IDs in the model vocabulary")
        return seq

    def submit(
        self,
        prompt: Prompt,
        sampling_params: SamplingParams | None = None,
        *,
        rank: int | None = None,
        max_restore_pages: int | None = None,
    ) -> Generation:
        """Optionally pin a rank or bound this request's total H2D page count."""
        return self._submit(
            prompt,
            sampling_params,
            rank,
            stream=False,
            max_restore_pages=max_restore_pages,
        )

    def _submit(
        self, prompt, params, rank, *, stream: bool, max_restore_pages=None
    ) -> Generation:
        seq = self._make_request(prompt, params)
        # The dispatched sequence carries exactly the same chained keys used
        # to choose a worker. KV payloads stay in the shared host pool.
        keys = (
            seq.storage_keys()
            if seq.max_tokens and self.config.prefix_backend != "noop"
            else []
        )
        with self._lock:
            self._check_open()
            ident = next(self._ids)
            seq.seq_id = ident
            route = self._router.assign(
                ident,
                keys,
                seq.num_prompt_tokens,
                seq.max_tokens,
                rank,
                max_restore_pages=max_restore_pages,
            )
            seq.route_plan = route.plan
            rank = route.rank
            future = Generation(route, stream)
            self._pending[ident] = future
            owner = ref(self)

            def finished(request):
                engine = owner()
                if request.cancelled() and engine is not None and not engine._closed:
                    engine._inboxes[rank].put(("cancel", ident))
                if request._stream is not None:
                    request._stream.put(None)

            future.add_done_callback(finished)
            self._inboxes[rank].put(("add", ident, seq, stream))
            return future

    def generate_batch(
        self,
        prompts: list[Prompt],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        self._check_open()
        futures = []
        try:
            for prompt, sp in batch_requests(prompts, sampling_params):
                futures.append(self.submit(prompt, sp))
            return [self.tokenizer.decode(f.result()) for f in futures]
        finally:
            for f in futures:
                f.cancel()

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
        future = self._submit(prompt, sp, None, stream=True)
        try:
            while (token := future._stream.get()) is not None:
                yield self.tokenizer.decode([token])
            future.result()
        finally:
            future.cancel()

    def _command(self, op, ranks, *args):
        replies = []
        with self._lock:
            self._check_open()
            if op == "reset":
                if self._pending:
                    raise RuntimeError("finish pending requests before reset_kv")
                self._router.reset()
            for rank in ranks:
                ident = next(self._ids)
                reply = self._pending[ident] = Future()
                self._inboxes[rank].put((op, ident, *args))
                replies.append(reply)
        return [f.result() for f in replies]

    def flush_cache(self) -> list[dict[str, int]]:
        return self._command("flush", range(self.dp_size))

    def prefetch_prefix(self, prompt: Prompt) -> None:
        self._command("prefetch", [0], self._make_request(prompt))

    def reset_kv(self) -> None:
        self._command("reset", range(self.dp_size))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for inbox in self._inboxes:
                inbox.put(("stop",))
        for worker in self._workers:
            # A peer can still be draining KV transfers after another rank fails.
            worker.join(timeout=15 if self._reader is not None else 1)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join()
        self._fail(RuntimeError("DataParallelEngine is closed"))
        for conn in self._outboxes:
            conn.close()
        for inbox in self._inboxes:
            inbox.cancel_join_thread()
            inbox.close()
        if self._host_index is not None:
            self._host_index.close()
        if self._temp:
            self._temp.cleanup()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
