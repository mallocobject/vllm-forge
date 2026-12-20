"""CUDA graphs for one-token-per-sequence model forwards."""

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

    def __init__(self):
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.stream = None
        self.pool = None

    def close(self) -> None:
        for graph, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.stream = None
        self.pool = None

    def run(self, model: nn.Module, batch: Batch, rows: int) -> torch.Tensor:
        size = batch.input_ids.numel()
        if size not in self.graphs:
            with torch.cuda.device(batch.input_ids.device):
                self.graphs[size] = self._capture(model, batch)
        graph, hidden = self.graphs[size]
        graph.replay()
        # The caller consumes this view before the next replay on the same stream.
        return hidden[:rows]

    def _capture(self, model: nn.Module, batch: Batch):
        if self.stream is None:
            self.stream = torch.cuda.Stream()
            self.pool = torch.cuda.graph_pool_handle()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            # Warm up JIT kernels and library handles on the capture stream.
            # Repeating the same forward overwrites only the current step's KV.
            model(batch.input_ids, batch.positions)
        current.wait_stream(self.stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream, pool=self.pool):
            hidden = model(batch.input_ids, batch.positions)
        return graph, hidden
