from __future__ import annotations

from collections.abc import Iterator
from copy import copy

import torch
from torch import nn
from transformers import AutoTokenizer

from ..compute import ModelRunner, Qwen3ForCausalLM, Sampler
from ..compute.memory import plan_memory
from ..compute.model_runner import PendingBatch, compile_prefill
from ..data import (
    PREFIX_BACKENDS,
    KVManager,
    PrefixBackend,
    SamplingParams,
    ScheduledBatch,
    Sequence,
)
from .config import EngineConfig
from .scheduler import Scheduler


class Engine:
    def __init__(self, config: EngineConfig):
        self.config = copy(config)
        self._closed = False
        self.device = torch.device("cuda:0")
        self.dtype = self._resolve_dtype()
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("flash-attn requires float16 or bfloat16")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model, trust_remote_code=True
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id
        self.context_len = config.context_len
        self.block_size = config.block_size

        try:
            self.model = Qwen3ForCausalLM.from_pretrained(
                config.hf_config, config.model, device=self.device, dtype=self.dtype
            )
            self.sampler = Sampler()
            prefill_model = (
                self.model if config.enforce_eager else compile_prefill(self.model)
            )
            self.memory_plan = plan_memory(
                self.model,
                device=self.device,
                dtype=self.dtype,
                block_size=self.block_size,
                max_seqs=config.max_num_seqs,
                max_tokens=config.max_num_batched_tokens,
                enforce_eager=config.enforce_eager,
                utilization=config.gpu_memory_utilization,
                requested=config.num_kv_blocks,
                prefill_model=prefill_model,
            )
            self.config.num_kv_blocks = self.memory_plan.num_blocks
            self._init_kv(prefill_model)
            self.model_runner.capture_decode_graphs(zos=self.zos)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Engine is closed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "scheduler", None) is not None:
            self.scheduler.clear()
        if getattr(self, "model_runner", None) is not None:
            self.model_runner.close()
        self.model_runner = self.scheduler = self.kv = None
        self.model = self.tokenizer = self.sampler = None
        torch.cuda.empty_cache()

    @property
    def last_num_cached_tokens(self) -> int:
        self._check_open()
        return self.kv.last_num_cached_tokens

    def _init_kv(self, prefill_model: nn.Module | None = None) -> None:
        self.zos = self.device.type == "cuda" and self.config.zos
        self.kv = KVManager(
            self.model,
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            prefix_backend=self.config.prefix_backend,
            device=self.device,
            dtype=self.dtype,
        )

        self.scheduler = Scheduler(
            self.kv,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_id,
            max_decode_seqs=getattr(self.config, "max_decode_seqs", None),
        )

        self.model_runner = ModelRunner(
            self.model,
            self.kv.pool,
            self.sampler,
            device=self.device,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            enforce_eager=self.config.enforce_eager,
            context_len=self.context_len,
            prefill_model=prefill_model,
        )

    def reset_kv(self, prefix_backend: PrefixBackend | None = None) -> None:
        self._check_open()
        if prefix_backend is not None:
            if prefix_backend not in PREFIX_BACKENDS:
                raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
            self.config.prefix_backend = prefix_backend
        # Drop scheduling and prefix metadata, keeping captured addresses valid.
        self.scheduler.clear()
        self.kv.reset(self.config.prefix_backend)

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        cfg = self.config.hf_config
        dt = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)

        return dt if isinstance(dt, torch.dtype) else torch.float16

    def add_request(
        self, prompt: str | list[int], sampling_params: SamplingParams | None = None
    ) -> Sequence:
        self._check_open()
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        max_len = self.model_runner.max_model_len
        prompt_limit = min(self.context_len, max_len)
        if len(token_ids) > prompt_limit:
            token_ids = token_ids[-prompt_limit:]
        seq = Sequence.from_prompt(
            token_ids,
            block_size=self.block_size,
            chained_hashes=self.config.prefix_backend == "hash",
            sampling=sampling_params,
        )
        # The last valid position still produces a token, with no further KV write.
        seq.max_tokens = min(seq.max_tokens, max_len - seq.num_prompt_tokens + 1)
        self.scheduler.add(seq)
        return seq

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        self._check_open()
        pending = self.scheduler.pending
        batch = pending.plan if pending is not None else self.scheduler.schedule()
        if not batch.sequences:
            if not self.scheduler.is_finished:
                raise RuntimeError(
                    "No request can make progress with the available KV blocks"
                )
            return [], 0

        # Count only valid work committed by this call. A pending Decode can
        # still contain rows cancelled or terminated after its submission.
        work = batch.num_tokens if pending is None else len(self.scheduler.decode_batch)
        if pending is not None or (self.zos and batch.decode_only):
            token_ids = self._run_zos(batch, pending)
        else:
            token_ids = self.model_runner.run(batch)
        finished = self.scheduler.postprocess(batch, token_ids)
        outputs = [
            (seq.seq_id, seq.token_ids[seq.num_prompt_tokens :]) for seq in finished
        ]
        return outputs, work

    def _run_zos(
        self, batch: ScheduledBatch, pending: PendingBatch | None
    ) -> list[int]:
        """Submit the next Decode before waiting for the current readback."""
        scheduler = self.scheduler
        try:
            if pending is None:
                pending = self.model_runner.submit(batch)
            ahead = scheduler.lookahead(batch) if self.zos else None
            next_pending = (
                self.model_runner.submit(ahead, pending) if ahead is not None else None
            )
            token_ids = pending.result()
        except BaseException:
            torch.cuda.synchronize(self.device)
            scheduler.reclaim_completed()
            scheduler.pending = None
            raise

        # The completed readback fences retired rows and replaced KV pages.
        if scheduler.deferred_free_queue or scheduler.deferred_blocks:
            scheduler.reclaim_completed()
        scheduler.pending = next_pending
        return token_ids

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        self._check_open()
        if isinstance(sampling_params, (list, tuple)):
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params length must match prompts")
            params = sampling_params
        else:
            params = [sampling_params] * len(prompts)

        seqs = []
        try:
            for prompt, sp in zip(prompts, params, strict=True):
                seqs.append(self.add_request(prompt, sp))
            finished_text: dict[int, str] = {}
            while not self.scheduler.is_finished:
                outputs, _ = self.step()
                for seq_id, completion_ids in outputs:
                    finished_text[seq_id] = self.tokenizer.decode(completion_ids)
            return [finished_text[seq.seq_id] for seq in seqs]
        finally:
            for seq in seqs:
                self.scheduler.cancel(seq)

    def generate(
        self,
        prompt: str | list[int],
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
        seq = self.add_request(prompt, sp)
        emitted = 0
        try:
            while not seq.is_finished:
                self.step()
                while emitted < seq.num_completion_tokens:
                    tid = seq.token_ids[seq.num_prompt_tokens + emitted]
                    emitted += 1
                    yield self.tokenizer.decode([tid])
        finally:
            if not seq.is_finished:
                self.scheduler.cancel(seq)
