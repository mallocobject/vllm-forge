"""Small KV pools with deterministic page contents for cross-tier tests."""

import tempfile
import unittest

import torch

from src.compute.kv_transfer import KVTransfer
from src.data import KVLayout, KVManager, Sequence
from src.data.cache.host_cache import HostCache

LAYOUT = KVLayout(num_layers=2, num_key_value_heads=2, head_dim=4)


def prompt(tokens=9):
    ids = list(range(tokens)) if isinstance(tokens, int) else tokens
    return Sequence.from_prompt(ids, block_size=4)


class CacheTestCase(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.disk = self.enterContext(tempfile.TemporaryDirectory())

    def manager(
        self,
        *,
        backend="radix",
        slots=4,
        blocks=8,
        disk=False,
        disk_slots=8,
        fresh=False,
        namespace="test",
        device="cpu",
    ):
        device = torch.device(device)
        dtype = torch.bfloat16
        host = HostCache(
            KVTransfer(LAYOUT, 4, dtype, device),
            namespace=namespace,
            slots=slots,
            directory=None if fresh else self.directory,
            disk_directory=self.disk if disk else None,
            disk_slots=disk_slots if disk else 0,
        )
        self.addCleanup(host.close)
        return KVManager(
            LAYOUT,
            block_size=4,
            num_blocks=blocks,
            prefix_backend=backend,
            device=device,
            dtype=dtype,
            host=host,
        )

    def populate(self, kv, seq, *, confirmed=None, base=0, flush=True):
        kv.allocate(seq)
        for i in range(seq.num_published_blocks, len(seq.block_table)):
            bid = seq.block_table[i]
            kv.pool.k[:, bid].fill_(base + i + 1)
            kv.pool.v[:, bid].fill_(-base - i - 1)
        seq.num_cached_tokens = confirmed if confirmed is not None else seq.num_tokens
        kv.deallocate(seq)
        if flush:
            kv.host.flush()
