"""Decode graphs including the LM head and greedy token selection."""

import torch
from torch import nn

from ..data import Batch


def decode_buckets(limit: int) -> tuple[int, ...]:
    """Generate powers of two up to the configured sequence limit."""
    if limit <= 0:
        raise ValueError("Decode capacity must be positive")
    return tuple(1 << i for i in range(limit.bit_length()))


DECODE_BUCKETS = decode_buckets(32)


def decode_bucket(rows: int, buckets: tuple[int, ...] = DECODE_BUCKETS) -> int | None:
    if not 0 < rows <= buckets[-1]:
        return None
    return buckets[(rows - 1).bit_length()]


class DecodeGraphs:
    """One runner owns the input storage, model, page pool and captured graphs."""

    def __init__(self, max_rows: int, updates: torch.Tensor, block_size: int):
        self.updates = updates
        self.block_size = block_size
        self.max_rows = max_rows
        self.buckets = decode_buckets(max_rows)
        self.graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}
        self.logits = None
        self.greedy = None
        self.stream = None
        self.pool = None

    def close(self) -> None:
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.updates = None
        self.logits = self.greedy = None
        self.stream = None
        self.pool = None

    @staticmethod
    def _key(batch: Batch, advance: bool) -> tuple[int, int, bool]:
        # Padding can change, but the captured shape and page-table stride cannot.
        return batch.input_ids.numel(), batch.block_tables.size(1), advance

    def replay(self, batch: Batch, *, advance: bool) -> bool:
        """Replay a cached graph without rebuilding the attention context."""
        graph = self.graphs.get(self._key(batch, advance))
        if graph is None:
            return False
        graph.replay()
        return True

    def outputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        # All buckets share these outputs. Consume them before the next replay.
        return self.logits[:rows], self.greedy[:rows]

    def _forward(self, model: nn.Module, batch: Batch, advance: bool):
        size = batch.input_ids.numel()
        if advance:
            from .decode_step import advance_decode

            # Consume the preceding graph's IDs before argmax overwrites them.
            advance_decode(batch, self.greedy[:size], self.updates, self.block_size)
        hidden = model(batch.input_ids, batch.positions)
        logits = model.compute_logits(hidden, out=self.logits[:size])
        torch.argmax(logits, dim=-1, out=self.greedy[:size])

    def capture(self, model: nn.Module, batch: Batch, *, advance: bool) -> None:
        """Execute the first step and record future replays on the same buffers."""
        with torch.cuda.device(batch.input_ids.device):
            if self.stream is None:
                weight = model.lm_head.weight
                self.logits = weight.new_empty((self.max_rows, weight.size(0)))
                self.greedy = weight.new_empty((self.max_rows,), dtype=torch.long)
                self.stream = torch.cuda.Stream()
                self.pool = torch.cuda.graph_pool_handle()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                # Warmup executes the first real step. Capture only records the
                # commands, so replaying immediately would advance the inputs twice.
                self._forward(model, batch, advance)
            current.wait_stream(self.stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream, pool=self.pool):
                self._forward(model, batch, advance)
            self.graphs[self._key(batch, advance)] = graph
