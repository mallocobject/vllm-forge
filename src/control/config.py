from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoConfig, PretrainedConfig

from ..data import PREFIX_BACKENDS, KVLayout, PrefixBackend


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
    host_kv_blocks: int = 0
    host_cache_dir: str | None = None
    cache_namespace: str = ""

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
        for name in ("num_kv_blocks", "host_kv_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.host_cache_dir is not None:
            if not self.host_cache_dir:
                raise ValueError("host_cache_dir must be a nonempty path")
            if not self.host_kv_blocks:
                raise ValueError("host_cache_dir requires host_kv_blocks > 0")
            self.host_cache_dir = os.path.expanduser(self.host_cache_dir)
        if not isinstance(self.cache_namespace, str):
            raise TypeError("cache_namespace must be a string")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)

    def cache_id(self, layout: KVLayout, dtype: str) -> str:
        """Identify this local checkpoint revision and the serialized page format."""
        root = Path(self.model).resolve()
        shards = []
        for path in sorted(root.glob("*.safetensors")):
            stat = path.stat()
            shards.append(
                (
                    path.name,
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            )
        identity = (
            "forge-kv-v2",
            self.cache_namespace,
            str(root),
            shards,
            # Transformers also stores the original path inside the config.
            # Keep the CLI, Python API and calibration tools on the same key.
            {**self.hf_config.to_dict(), "_name_or_path": str(root)},
            layout.shape(1, self.block_size),
            dtype,
        )
        encoded = json.dumps(identity, sort_keys=True, default=str).encode()
        return hashlib.blake2b(encoded, digest_size=20).hexdigest()
