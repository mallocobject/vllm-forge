"""Public API. Data-only imports do not initialize the engine or model kernels."""

from typing import TYPE_CHECKING

from .data import SamplingParams

if TYPE_CHECKING:
    from .control import Engine, EngineConfig

__all__ = ["Engine", "EngineConfig", "SamplingParams"]


def __getattr__(name: str):
    if name in ("Engine", "EngineConfig"):
        from . import control

        return getattr(control, name)
    raise AttributeError(name)
