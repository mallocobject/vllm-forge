from __future__ import annotations

from collections.abc import Iterator

import torch
from transformers import AutoTokenizer

from ..compute import ModelRunner, Qwen3ForCausalLM, Sampler, load_model
from ..data import PREFIX_BACKENDS, KVManager, PrefixBackend, SamplingParams, Sequence
from .config import EngineConfig
from .scheduler import Scheduler


class Engine:
    def __init__(self, config: EngineConfig):
        self.config = config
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

        self.model = Qwen3ForCausalLM(config.hf_config)
        load_model(self.model, config.model)
        self.model = self.model.to(dtype=self.dtype, device=self.device).eval()

        self.sampler = Sampler()
        self._init_kv()

    @property
    def last_num_cached_tokens(self) -> int:
        return self.kv.last_num_cached_tokens

    def _init_kv(self) -> None:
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
        )

        self.model_runner = ModelRunner(
            self.model,
            self.kv.pool,
            self.sampler,
            device=self.device,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
        )

    def reset_kv(self, prefix_backend: PrefixBackend | None = None) -> None:
        if prefix_backend is not None:
            if prefix_backend not in PREFIX_BACKENDS:
                raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
            self.config.prefix_backend = prefix_backend
        self._init_kv()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        cfg = self.config.hf_config
        dt = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)

        return dt if isinstance(dt, torch.dtype) else torch.float16

    def add_request(
        self, prompt: str | list[int], sampling_params: SamplingParams | None = None
    ) -> Sequence:
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        if len(token_ids) > self.context_len:
            token_ids = token_ids[-self.context_len :]
        seq = Sequence.from_prompt(
            token_ids,
            block_size=self.block_size,
            chained_hashes=self.config.prefix_backend == "hash",
            sampling=sampling_params,
        )
        self.scheduler.add(seq)
        return seq

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        batch = self.scheduler.schedule()
        if not batch.sequences:
            if not self.scheduler.is_finished:
                raise RuntimeError(
                    "No request can make progress with the available KV blocks"
                )
            return [], 0

        token_ids = self.model_runner.run(batch)
        finished = self.scheduler.postprocess(batch, token_ids)
        outputs = [
            (seq.seq_id, seq.token_ids[seq.num_prompt_tokens :]) for seq in finished
        ]
        return outputs, batch.num_tokens

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        if isinstance(sampling_params, (list, tuple)):
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params length must match prompts")
            params = sampling_params
        else:
            params = [sampling_params] * len(prompts)

        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]

        finished_text: dict[int, str] = {}
        while not self.scheduler.is_finished:
            outputs, _ = self.step()
            for seq_id, completion_ids in outputs:
                finished_text[seq_id] = self.tokenizer.decode(completion_ids)
        return [finished_text[seq.seq_id] for seq in seqs]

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
        while not seq.is_finished:
            self.step()
            while emitted < seq.num_completion_tokens:
                tid = seq.token_ids[seq.num_prompt_tokens + emitted]
                emitted += 1
                yield self.tokenizer.decode([tid])
