"""CPU request routing. Placement uses only metadata shared by the workers."""

from typing import TYPE_CHECKING

from .cost_model import CostModel, ProfileKey, ServiceCost, Workload
from .directory import PrefixDirectory
from .policy import LMetricPolicy, Route
from .router import PrefixRouter

if TYPE_CHECKING:
    from .service import RouterConfig, RouterService, run_router

__all__ = [
    "CostModel",
    "LMetricPolicy",
    "PrefixDirectory",
    "PrefixRouter",
    "ProfileKey",
    "Route",
    "RouterConfig",
    "RouterService",
    "ServiceCost",
    "Workload",
    "run_router",
]


def __getattr__(name: str):
    # Policy users and profiling tools do not need the text or IPC runtime.
    if name in ("RouterConfig", "RouterService", "run_router"):
        from . import service

        return getattr(service, name)
    raise AttributeError(name)
