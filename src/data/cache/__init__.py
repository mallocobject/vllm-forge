"""Fixed-capacity shared host KV pages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .host_cache import HostCache


def cache_counters(host: HostCache | None) -> dict[str, int]:
    """Counters maintained by the worker that initiated each transfer."""
    return {
        "host_reads": host.reads if host else 0,
        "host_writes": host.writes if host else 0,
        "backup_dropped": host.dropped if host else 0,
        "host_evictions": host.evictions if host else 0,
    }


def cache_stats(host: HostCache | None) -> dict[str, int]:
    return {"host_ready": host.store.ready_count if host else 0, **cache_counters(host)}
