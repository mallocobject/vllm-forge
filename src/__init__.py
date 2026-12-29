"""Public API. Data-only imports do not initialize the engine or model kernels."""

from typing import TYPE_CHECKING

from .data import SamplingParams

if TYPE_CHECKING:
    from .control import DataParallelEngine, Engine, EngineConfig

__all__ = ["DataParallelEngine", "Engine", "EngineConfig", "SamplingParams"]


def __getattr__(name: str):
    if name in ("DataParallelEngine", "Engine", "EngineConfig"):
        from . import control

        return getattr(control, name)
    raise AttributeError(name)
