"""Measure shared L2 metadata on tmpfs without loading a model or copying KV."""

import random
import tempfile
from contextlib import closing
from itertools import cycle
from pathlib import Path
from statistics import median
from timeit import repeat

from src.data.cache.page_store import PageStore

REPEATS = 7
REPLACEMENTS = 64


def microseconds(operation, count):
    samples = repeat(operation, number=count, repeat=REPEATS)
    return median(samples) * 1e6 / count


def measure(slots):
    rng = random.Random(112)
    keys = [rng.randbytes(32) for _ in range(slots)]
    misses = cycle([rng.randbytes(32) for _ in range(256)])
    incoming = iter([rng.randbytes(32) for _ in range(REPEATS * REPLACEMENTS)])
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm") as root,
        closing(PageStore(Path(root), slots, 64)) as writer,
        closing(PageStore(Path(root), slots, 64)) as reader,
    ):
        # Eight-page chains put the oldest slots behind protected ancestors.
        for i, key in enumerate(keys):
            depth = i % 8 + 1
            parent = keys[i - 1] if depth > 1 else None
            with closing(writer.reserve(key, depth, i, parent)) as lease:
                writer.publish(lease)
        if reader.ready_count != slots or not reader.contains(keys[-1]):
            raise RuntimeError("peer did not see all published pages")

        def pin_four():
            leases = reader.acquire(keys[-4:])
            for lease in leases:
                lease.close()
            if len(leases) != 4:
                raise RuntimeError("incomplete prefix")

        def replace():
            with closing(reader.reserve(next(incoming), 1, slots + 1)) as lease:
                if not lease.evicted:
                    raise RuntimeError("expected eviction from a full pool")
                reader.publish(lease)

        miss = microseconds(lambda: reader.contains(next(misses)), 1000)
        hit = microseconds(lambda: reader.contains(keys[-1]), 1000)
        pin = microseconds(pin_four, 200)
        eviction = microseconds(replace, REPLACEMENTS)
        if writer.ready_count != slots:
            raise RuntimeError("unexpected page count after replacement")
    print(f"{slots:6} {miss:8.2f} {hit:8.2f} {pin:9.2f} {eviction:10.2f}", flush=True)


if __name__ == "__main__":
    print(" slots  miss_us   hit_us   pin4_us replace_us")
    for size in (8, 256, 1024, 4096, 16384):
        measure(size)
