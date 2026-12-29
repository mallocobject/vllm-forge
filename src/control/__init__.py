"""Scheduling can run independently of the model, tokenizer and CUDA runtime."""

from typing import TYPE_CHECKING

from .scheduler import Scheduler
from .scheduling_policy import SchedulingPolicy

if TYPE_CHECKING:
    from .config import EngineConfig
    from .engine import Engine

__all__ = ["Engine", "EngineConfig", "Scheduler", "SchedulingPolicy"]


def __getattr__(name: str):
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name == "EngineConfig":
        from .config import EngineConfig

        return EngineConfig
    raise AttributeError(name)
