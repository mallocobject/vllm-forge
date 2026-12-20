"""Decode graphs including the LM head and greedy token selection."""

import torch
from torch import nn

from ..data import Batch

DECODE_BUCKETS = (1, 2, 4, 8, 16, 32)


def decode_bucket(rows: int) -> int | None:
    if not 0 < rows <= DECODE_BUCKETS[-1]:
        return None
    return next(size for size in DECODE_BUCKETS if rows <= size)


class DecodeGraphs:
    """One runner owns the input storage, model, page pool and captured graphs."""

    def __init__(self, max_rows: int):
        self.max_rows = max_rows
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.logits = None
        self.greedy = None
        self.stream = None
        self.pool = None

    def close(self) -> None:
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.logits = self.greedy = None
        self.stream = None
        self.pool = None

    def run(
        self, model: nn.Module, batch: Batch, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The captured page-table stride depends on the context width.
        key = (batch.input_ids.numel(), batch.block_tables.size(1))
        if key not in self.graphs:
            with torch.cuda.device(batch.input_ids.device):
                self.graphs[key] = self._capture(model, batch)
        self.graphs[key].replay()
        # All buckets share these outputs. Consume them before the next replay.
        return self.logits[:rows], self.greedy[:rows]

    def _forward(self, model: nn.Module, batch: Batch):
        size = batch.input_ids.numel()
        hidden = model(batch.input_ids, batch.positions)
        logits = model.compute_logits(hidden, out=self.logits[:size])
        torch.argmax(logits, dim=-1, out=self.greedy[:size])

    def _capture(self, model: nn.Module, batch: Batch):
        if self.stream is None:
            weight = model.lm_head.weight
            self.logits = weight.new_empty((self.max_rows, weight.size(0)))
            self.greedy = weight.new_empty((self.max_rows,), dtype=torch.long)
            self.stream = torch.cuda.Stream()
            self.pool = torch.cuda.graph_pool_handle()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            # Warm up JIT kernels and library handles on the capture stream.
            # Repeating the same forward overwrites only the current step's KV.
            self._forward(model, batch)
        current.wait_stream(self.stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream, pool=self.pool):
            self._forward(model, batch)
        return graph
