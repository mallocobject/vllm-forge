"""GPU page copies. The compute layer never reserves slots or runs filesystem I/O."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import torch

from ..data import BlockPool, KVLayout


class Download:
    """A cancellable source read. A late writer must never read a reused L1 slot."""

    def __init__(self, transfer: KVTransfer, pool: BlockPool, bid: int):
        self.transfer = transfer
        self.pool = pool
        self.bid = bid
        self._lock = threading.Lock()
        self.cancelled = False
        self.packed = None
        self.ready = (
            torch.cuda.current_stream(transfer.device).record_event()
            if transfer.device.type == "cuda"
            else None
        )

    def retire(self) -> None:
        # Never wait for a queued write, a host slot, D2H, or publication.
        # If packing has started, only the GPU overwriting the source waits.
        with self._lock:
            self.cancelled = True
            if self.packed is not None:
                torch.cuda.current_stream(self.transfer.device).wait_event(self.packed)

    def _pack(self, target: torch.Tensor, stream: torch.cuda.Stream | None) -> bool:
        # Retiring this source is safe as soon as the staging page owns a copy.
        with self._lock:
            if self.cancelled:
                return False
            if stream is not None:
                stream.wait_event(self.ready)
            try:
                torch.stack(
                    (self.pool.k[:, self.bid], self.pool.v[:, self.bid]), out=target
                )
            finally:
                if stream is not None:
                    self.packed = stream.record_event()
            return True

    def __call__(
        self, target: torch.Tensor, release: Callable[[bool], None] | None = None
    ) -> bool:
        """Submit to a reserved page, or finish a deferred download on the I/O thread."""
        t = self.transfer
        done = None
        if self.ready is None:
            if not self._pack(target, None):
                return False
        else:
            # One staging page per device. Serialize submission, not completion.
            # A foreground backup may skip a busy stream instead of waiting on
            # a pageable disk mapping being filled by a background task.
            if not t._submit_lock.acquire(blocking=release is None):
                return False
            try:
                stream = t._download
                # Deferred copies run on a fresh CPU thread. Select the owning
                # rank before querying streams so it never initializes GPU 0.
                with torch.cuda.device(t.device), torch.cuda.stream(stream):
                    if not self._pack(t._outgoing_page, stream):
                        return False
                    target.copy_(t._outgoing_page, non_blocking=True)
                    done = stream.record_event()
            except BaseException:
                t._download.synchronize()
                raise
            finally:
                t._submit_lock.release()
        if release is not None:
            t._release_after(done, release)
        elif done is not None:
            done.synchronize()
        return True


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
        self._outgoing: dict[int, Download] = {}
        self._completions = ThreadPoolExecutor(1, thread_name_prefix="kv-events")
        self._submit_lock = threading.Lock()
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
        snapshot = self._outgoing.pop(bid, None)
        if snapshot is not None:
            snapshot.retire()

    def backup(self, pool: BlockPool, bid: int) -> Download:
        # Only the engine thread registers and retires downloads. Repeated
        # attempts for the same immutable ID must also fence the old reader.
        self.before_reuse(bid)
        snapshot = Download(self, pool, bid)
        self._outgoing[bid] = snapshot
        return snapshot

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
