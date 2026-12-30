"""GPU page copies. The compute layer never reserves slots or runs filesystem I/O."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import torch

from ..data import BlockPool, KVLayout


class KVTransfer:
    """One staging page per direction, shared by operations on the same stream."""

    def __init__(
        self,
        layout: KVLayout,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.shape = (
            2,
            layout.num_layers,
            block_size,
            layout.num_key_value_heads,
            layout.head_dim,
        )
        self.dtype = dtype
        self.device = device
        self._registered = None
        self._pending: deque[Future[None]] = deque()
        self._outgoing: dict[int, torch.cuda.Event] = {}
        self._completions = ThreadPoolExecutor(1, thread_name_prefix="kv-events")
        if device.type == "cuda":
            # Allocate before memory planning so both buffers count against free VRAM.
            self._upload = torch.cuda.Stream(device=device)
            self._download = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self._upload):
                self._incoming_page = torch.empty(
                    self.shape, dtype=dtype, device=device
                )
            with torch.cuda.stream(self._download):
                self._outgoing_page = torch.empty(
                    self.shape, dtype=dtype, device=device
                )

    def register(self, pages: torch.Tensor) -> None:
        if self.device.type == "cuda":
            # Register this worker's mapping of the shared pages, avoiding a copy
            # through another process-private pinned CPU buffer.
            with torch.cuda.device(self.device):
                result = torch.cuda.cudart().cudaHostRegister(
                    pages.data_ptr(), pages.nbytes, 1
                )
            if int(result):
                raise RuntimeError(
                    f"cudaHostRegister failed (error {int(result)}). Use a tmpfs "
                    "host_cache_dir such as /dev/shm and check available pinned memory."
                )
            self._registered = pages

    @staticmethod
    def _complete(
        done: torch.cuda.Event | None, release: Callable[[bool], None]
    ) -> None:
        try:
            if done is not None:
                done.synchronize()
        except BaseException:
            release(False)
            raise
        release(True)

    def _release_after(
        self, event: torch.cuda.Event | None, release: Callable[[bool], None]
    ) -> None:
        self._pending.append(self._completions.submit(self._complete, event, release))

    def poll(self) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()

    def before_reuse(self, bid: int) -> None:
        packed = self._outgoing.pop(bid, None)
        if packed is not None:
            # The source is reusable as soon as the staging page owns a copy.
            torch.cuda.current_stream(self.device).wait_event(packed)

    def backup(
        self,
        pool: BlockPool,
        bid: int,
        page: torch.Tensor,
        release: Callable[[bool], None],
    ) -> None:
        src = (pool.k[:, bid], pool.v[:, bid])
        if self.device.type == "cpu":
            torch.stack(src, out=page)
            self._release_after(None, release)
            return

        # One engine thread submits all copies. Each event also fences any
        # earlier reads of this block on the same download stream.
        stream = self._download
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                torch.stack(src, out=self._outgoing_page)
                self._outgoing[bid] = stream.record_event()
                page.copy_(self._outgoing_page, non_blocking=True)
                done = stream.record_event()
            self._release_after(done, release)
        except BaseException:
            stream.synchronize()
            raise

    def restore(
        self,
        pool: BlockPool,
        bid: int,
        page: torch.Tensor,
        release: Callable[[bool], None],
    ) -> None:
        if self.device.type == "cpu":
            pool.k[:, bid].copy_(page[0])
            pool.v[:, bid].copy_(page[1])
            release(True)
            return

        current = torch.cuda.current_stream(self.device)
        stream = self._upload
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                self._incoming_page.copy_(page, non_blocking=True)
                copied = stream.record_event()
                pool.k[:, bid].copy_(self._incoming_page[0])
                pool.v[:, bid].copy_(self._incoming_page[1])
            current.wait_stream(stream)
            self._release_after(copied, release)
        except BaseException:
            stream.synchronize()
            raise

    def flush(self) -> None:
        if self.device.type == "cuda":
            self._upload.synchronize()
            self._download.synchronize()
        self._outgoing.clear()
        while self._pending:
            self._pending.popleft().result()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._completions.shutdown()
            if self.device.type == "cuda":
                self._incoming_page = self._outgoing_page = None
            if self._registered is not None:
                with torch.cuda.device(self.device):
                    code = torch.cuda.cudart().cudaHostUnregister(
                        self._registered.data_ptr()
                    )
                self._registered = None
                if int(code):
                    raise RuntimeError(
                        f"cudaHostUnregister failed with error {int(code)}"
                    )
