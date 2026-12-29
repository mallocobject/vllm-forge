"""Shared host KV pages and bounded local disk overflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .host_cache import HostCache


def cache_stats(host: HostCache | None) -> dict[str, int]:
    """The shared occupancy is a gauge. The remaining counters are per worker."""
    disk = host.disk if host else None
    return {
        "host_ready": host.store.ready_count if host else 0,
        "host_reads": host.reads if host else 0,
        "host_writes": host.writes if host else 0,
        "backup_dropped": host.dropped if host else 0,
        "host_reclaimed": host.io.evicted if host and host.io else 0,
        "disk_reads": disk.reads if disk else 0,
        "disk_writes": disk.writes if disk else 0,
        "disk_errors": disk.errors if disk else 0,
    }
