"""CPU router process. A single event loop owns all placement and text state."""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass
from multiprocessing.connection import wait

from .cost_model import CostModel
from .requests import make_request
from .router import PrefixRouter
from .text import Detokenizer, load_tokenizer

_INPUT_ERRORS = (ValueError, TypeError, OverflowError)


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Only CPU-side settings cross the router process boundary."""

    model: str
    vocab_size: int
    context_len: int
    block_size: int
    cache_prefixes: bool
    host_kv_blocks: int


@dataclass(slots=True)
class _ActiveRequest:
    rank: int
    mode: str
    decoder: Detokenizer | None


class RouterService:
    def __init__(self, config: RouterConfig, client, inboxes, outboxes):
        self.config = config
        self.client = client
        self.inboxes = inboxes
        self.workers = {conn: rank for rank, conn in enumerate(outboxes)}
        self.active: dict[int, _ActiveRequest] = {}
        self.tokenizer = load_tokenizer(config.model)

    def _read(self, conn):
        rank = self.workers[conn]
        try:
            message = conn.recv()
        except (EOFError, OSError):
            raise RuntimeError(f"GPU {rank} worker exited") from None
        if message[0] == "error":
            raise RuntimeError(f"GPU {rank} worker failed\n{message[1]}")
        return message

    def start(self, cost_model: CostModel | None = None) -> None:
        for inbox in self.inboxes:
            inbox.put(("init", self.tokenizer.eos_token_id))
        starting = set(self.workers)
        plans = [None] * len(starting)
        cost_models = [None] * len(starting)
        lengths, directories = set(), set()
        while starting:
            for conn in wait(starting):
                rank = self.workers[conn]
                op, plan, length, directory, key = self._read(conn)
                if op != "ready":
                    raise RuntimeError(f"GPU {rank} failed to initialize")
                starting.remove(conn)
                plans[rank] = plan
                lengths.add(length)
                directories.add(directory)
                if cost_model is not None:
                    if key == cost_model.key:
                        cost_models[rank] = cost_model
                    else:
                        logging.getLogger(__name__).warning(
                            "Ignoring incompatible KV cost profile on GPU %d", rank
                        )
        if len(lengths) != 1 or len(directories) != 1:
            raise RuntimeError("DP workers disagree on context length or host KV pool")
        self.max_len = lengths.pop()
        self.router = PrefixRouter(
            [plan.num_blocks for plan in plans],
            self.config.block_size,
            host_slots=self.config.host_kv_blocks,
            cost_models=cost_models,
        )
        self.client.send(("ready", plans, self.tokenizer.eos_token_id))

    def _prepare(self, ident, prompt, params, rank, max_restore_pages):
        seq = make_request(
            self.tokenizer,
            prompt,
            params,
            block_size=self.config.block_size,
            context_len=self.config.context_len,
            max_model_len=self.max_len,
        )
        vocab = self.config.vocab_size
        if any(type(t) is not int or not 0 <= t < vocab for t in seq.token_ids):
            raise ValueError("expected token IDs in the model vocabulary")
        # The dispatched sequence keeps the exact chained keys used for placement.
        keys = (
            seq.storage_keys() if seq.max_tokens and self.config.cache_prefixes else []
        )
        route = self.router.assign(
            ident,
            keys,
            seq.num_prompt_tokens,
            seq.max_tokens,
            rank,
            max_restore_pages=max_restore_pages,
        )
        seq.seq_id = ident
        seq.route_plan = route.plan
        return seq, route

    def _add(self, ident, prompt, params, rank, max_restore_pages, mode):
        try:
            seq, route = self._prepare(ident, prompt, params, rank, max_restore_pages)
        except _INPUT_ERRORS as exc:
            self.client.send(("rejected", ident, exc))
            return

        # A dispatch failure after reserving load must wake every pending caller.
        decoder = Detokenizer(self.tokenizer) if mode == "stream" else None
        self.active[ident] = _ActiveRequest(route.rank, mode, decoder)
        self.inboxes[route.rank].put(("add", seq, decoder is not None))
        if mode != "text":
            self.client.send(("accepted", ident, route))

    def _worker_message(self, conn, message):
        rank = self.workers[conn]
        op, *args = message
        if op == "progress":
            self.router.update(rank, *args)
            return
        if op == "token":
            ident, token, final = args
            request = self.active[ident]
            if rank != request.rank or request.decoder is None:
                raise RuntimeError(f"unexpected GPU {rank} token for request {ident}")
            text = request.decoder.push(token, final=final)
            self.client.send(("text", ident, text))
            return
        if op != "result":
            raise RuntimeError(f"unknown GPU {rank} reply {op!r}")
        ident, tokens, prefix, host, restored, timing = args
        request = self.active.pop(ident)
        if rank != request.rank:
            raise RuntimeError(f"unexpected GPU {rank} result for request {ident}")
        self.router.finish(rank, ident)
        if request.mode == "text":
            text = self.tokenizer.decode(tokens) if tokens else ""
            self.client.send(("reply", ident, text))
            return
        ms = cost = None
        if timing is not None:
            ms, shape = timing
            cost_model = self.router.cost_models[rank]
            if cost_model is not None:
                cost = cost_model.estimate(shape)
        self.client.send(("result", ident, tokens, prefix, host, restored, ms, cost))

    def _collect(self, op, ident, connections):
        waiting = set(connections)
        replies = {}
        for conn in waiting:
            self.inboxes[self.workers[conn]].put((op, ident))
        while waiting:
            for conn in wait(waiting):
                message = self._read(conn)
                if message[:2] == ("reply", ident):
                    replies[self.workers[conn]] = message[2]
                    waiting.remove(conn)
                else:
                    self._worker_message(conn, message)
        return replies

    def _barrier(self, op, ident):
        # Process earlier progress and completions before acknowledging the
        # barrier. No new placement may interleave with clearing the L1 indexes.
        if op == "reset":
            self.router.reset()
        replies = self._collect(op, ident, self.workers)
        if op == "flush":
            # Sample the shared gauge once, after the slowest writer publishes.
            ready = 0
            if self.config.host_kv_blocks:
                leader = next(iter(self.workers))
                ready = self._collect("host_ready", ident, [leader])[0]
            return [{"host_ready": ready, **replies[i]} for i in range(len(replies))]
        return None

    def _command(self, op, ident, *args):
        if op == "add":
            self._add(ident, *args)
            return
        if op == "cancel":
            if request := self.active.get(ident):
                self.inboxes[request.rank].put(("cancel", ident))
            return
        if op in ("encode", "decode"):
            values, kwargs = args
            try:
                reply = getattr(self.tokenizer, op)(values, **kwargs)
            except _INPUT_ERRORS as exc:
                self.client.send(("rejected", ident, exc))
                return
        elif op == "stats":
            reply = self.router.stats()
        elif op in ("flush", "reset"):
            if op == "reset" and self.active:
                error = RuntimeError("finish pending requests before reset_kv")
                self.client.send(("rejected", ident, error))
                return
            reply = self._barrier(op, ident)
        else:
            raise ValueError(f"unknown router command {op!r}")
        self.client.send(("reply", ident, reply))

    def serve(self):
        # Prefer already queued worker updates when requests arrive concurrently.
        connections = [*self.workers, self.client]
        while True:
            for conn in wait(connections):
                if conn is not self.client:
                    self._worker_message(conn, self._read(conn))
                    continue
                message = conn.recv()
                if message[0] == "stop":
                    return
                self._command(*message)


def run_router(
    config: RouterConfig, client, inboxes, outboxes, cost_model: CostModel | None = None
) -> None:
    try:
        service = RouterService(config, client, inboxes, outboxes)
        service.start(cost_model)
        service.serve()
    except (EOFError, BrokenPipeError):
        pass  # The frontend has disconnected.
    except BaseException:  # noqa: BLE001 - a failed router must wake every caller
        client.send(("error", traceback.format_exc()))
    finally:
        client.close()
        for conn in outboxes:
            conn.close()
        for inbox in inboxes:
            # A failed worker may never drain queued requests.
            inbox.cancel_join_thread()
            inbox.close()
