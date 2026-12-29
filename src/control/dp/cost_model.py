"""Offline worker service times. Missing measurements have no assigned cost."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from ...data import PREFIX_BACKENDS, PrefixBackend

if TYPE_CHECKING:
    from ..engine import Engine


@dataclass(frozen=True, slots=True)
class ProfileKey:
    cache_id: str
    gpu: str
    torch_version: str
    block_size: int
    max_num_batched_tokens: int
    enforce_eager: bool
    adaptive_prefill: bool
    prefix_backend: PrefixBackend

    def __post_init__(self) -> None:
        if (
            any(
                not isinstance(s, str) or not s
                for s in (self.cache_id, self.gpu, self.torch_version)
            )
            or any(
                type(n) is not int or n <= 0
                for n in (self.block_size, self.max_num_batched_tokens)
            )
            or type(self.enforce_eager) is not bool
            or type(self.adaptive_prefill) is not bool
            or self.prefix_backend not in PREFIX_BACKENDS
        ):
            raise ValueError("invalid KV cost profile identity")

    @classmethod
    def from_engine(cls, engine: Engine) -> ProfileKey:
        import torch

        config = engine.config
        return cls(
            cache_id=config.cache_id(engine.model.kv_layout, str(engine.dtype)),
            gpu=torch.cuda.get_device_name(engine.device),
            torch_version=str(torch.__version__),
            block_size=config.block_size,
            max_num_batched_tokens=config.max_num_batched_tokens,
            enforce_eager=config.enforce_eager,
            adaptive_prefill=config.adaptive_prefill,
            prefix_backend=config.prefix_backend,
        )


@dataclass(frozen=True, slots=True, order=True)
class Workload:
    tokens: int
    local_pages: int
    restore_pages: int
    active_decodes: int


@dataclass(frozen=True, slots=True)
class ServiceCost:
    """Both alternatives include Prefill. Do not add H2D to service_ms again."""

    service_ms: float
    recompute_ms: float | None

    @property
    def savings_ms(self) -> float | None:
        if self.recompute_ms is None:
            return None
        return self.recompute_ms - self.service_ms


class CostModel:
    """Exact medians only. The dispatch policy remains independent of this table."""

    def __init__(self, key: ProfileKey, samples: dict[Workload, list[float]]):
        if not samples:
            raise ValueError("empty KV cost profile")
        self.key = key
        self._samples = {}
        self._medians = {}
        for shape, times in samples.items():
            if (
                any(type(v) is not int or v < 0 for v in asdict(shape).values())
                or not shape.tokens
                or shape.active_decodes >= key.max_num_batched_tokens
                or (shape.local_pages + shape.restore_pages) * key.block_size
                > shape.tokens
                or not times
                or any(
                    type(t) not in (float, int) or not math.isfinite(t) or t <= 0
                    for t in times
                )
            ):
                raise ValueError(f"invalid measurements for {shape}")
            self._samples[shape] = tuple(times)
            self._medians[shape] = median(times)

    def estimate(self, shape: Workload) -> ServiceCost | None:
        service = self._medians.get(shape)
        if service is None:
            return None
        recompute = self._medians.get(replace(shape, restore_pages=0))
        return ServiceCost(service, recompute)

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "key": asdict(self.key),
            "measurements": [
                {**asdict(shape), "samples_ms": self._samples[shape]}
                for shape in sorted(self._samples)
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CostModel:
        try:
            payload = json.loads(Path(path).read_text())
            if type(payload["version"]) is not int or payload["version"] != 1:
                raise ValueError("unsupported KV cost profile version")
            key = ProfileKey(**payload["key"])
            samples = {}
            for row in payload["measurements"]:
                times = row.pop("samples_ms")
                if not isinstance(times, list):
                    raise TypeError("expected samples_ms to be a list")
                shape = Workload(**row)
                if shape in samples:
                    raise ValueError(f"duplicate measurements for {shape}")
                samples[shape] = times
            return cls(key, samples)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid KV cost profile {path}: {exc}") from exc
