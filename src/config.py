from __future__ import annotations

import math
import os

from dataclasses import dataclass, field
from typing import Literal, get_args

from transformers import AutoConfig, PretrainedConfig

PrefixBackend = Literal["noop", "hash", "radix"]
PREFIX_BACKENDS = get_args(PrefixBackend)


@dataclass
class EngineConfig:
    model: str
    context_len: int = 2048
    dtype: str = "auto"

    prefix_backend: PrefixBackend = "radix"
    block_size: int = 16
    num_kv_blocks: int = 0

    max_num_seqs: int = 8
    max_num_batched_tokens: int = 4096

    hf_config: PretrainedConfig = field(init=False)

    def __post_init__(self) -> None:
        self.model = os.path.expanduser(self.model)
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        if self.prefix_backend not in PREFIX_BACKENDS:
            raise ValueError(f"invalid prefix_backend: {self.prefix_backend!r}")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be > 0")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be > 0")
        if self.num_kv_blocks <= 0:
            pages = math.ceil(self.context_len / self.block_size)
            self.num_kv_blocks = max(pages * self.max_num_seqs, pages + 8)
