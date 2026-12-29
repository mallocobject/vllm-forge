from __future__ import annotations

import os
from dataclasses import dataclass, field

from transformers import AutoConfig, PretrainedConfig

from ..data import PREFIX_BACKENDS, PrefixBackend


@dataclass
class EngineConfig:
    model: str
    context_len: int = 2048
    dtype: str = "auto"

    prefix_backend: PrefixBackend = "radix"
    block_size: int = 256
    num_kv_blocks: int = 0

    max_num_seqs: int = 32
    max_num_batched_tokens: int = 4096
    enforce_eager: bool = False
    gpu_memory_utilization: float = 0.9
    zos: bool = True
    max_decode_seqs: int | None = None
    adaptive_prefill: bool = True

    hf_config: PretrainedConfig = field(init=False)

    def __post_init__(self) -> None:
        self.model = os.path.expanduser(self.model)
        if self.prefix_backend not in PREFIX_BACKENDS:
            raise ValueError(f"invalid prefix_backend: {self.prefix_backend!r}")
        if self.block_size <= 0 or self.block_size % 256:
            raise ValueError(
                "flash-attn requires block_size to be a positive multiple of 256"
            )
        if (
            type(self.max_num_seqs) is not int
            or self.max_num_seqs <= 0
            or self.max_num_seqs & (self.max_num_seqs - 1)
        ):
            raise ValueError("max_num_seqs must be a positive power of two")
        if self.max_decode_seqs is not None and (
            type(self.max_decode_seqs) is not int
            or not 1 <= self.max_decode_seqs <= self.max_num_seqs
        ):
            raise ValueError("max_decode_seqs must be between 1 and max_num_seqs")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be > 0")
        if not isinstance(self.adaptive_prefill, bool):
            raise TypeError("adaptive_prefill must be a boolean")
        if self.context_len <= 0:
            raise ValueError("context_len must be positive")
        if self.num_kv_blocks < 0:
            raise ValueError("num_kv_blocks must be zero (auto) or positive")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
