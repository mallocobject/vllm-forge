from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from hashlib import blake2b
from itertools import count
from struct import pack

from .prefix.hash_util import compute_block_hash
from .sampling_params import SamplingParams

_SEQ_IDS = count(1)


class SequenceStatus(Enum):
    """Request phase. Decode slot ownership belongs to the scheduler."""

    WAITING = auto()
    PREFILL = auto()
    DECODE = auto()
    FINISHED = auto()


@dataclass(frozen=True, slots=True)
class RoutePlan:
    """Page counts only. The receiving worker owns all physical addresses."""

    rank: int
    local_pages: int
    restore_pages: int

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or v < 0
            for v in (self.rank, self.local_pages, self.restore_pages)
        ):
            raise ValueError("rank and page counts must be non-negative integers")

    def restore_limit(self, local: int, room: int, spent: int = 0) -> int:
        # A longer L1 hit shrinks the gap. A shorter one never buys more PCIe
        # traffic, even if a preempted request has to be admitted a second time.
        gap = self.local_pages + self.restore_pages - local
        return max(0, min(room, gap, self.restore_pages - spent))


@dataclass(eq=False)
class Sequence:
    """A mutable request identified by object identity, even for identical prompts."""

    token_ids: list[int]
    block_size: int
    seq_id: int = 0
    route_plan: RoutePlan | None = field(default=None, kw_only=True)
    chained_hashes: bool = field(default=True, kw_only=True)
    block_table: list[int] = field(default_factory=list)
    _block_hashes: list[int] = field(default_factory=list, init=False, repr=False)
    _storage_keys: list[bytes] | None = field(default=None, init=False, repr=False)

    num_cached_tokens: int = 0
    num_prefix_tokens: int = field(default=0, init=False)
    num_host_tokens: int = field(default=0, init=False)
    num_disk_tokens: int = field(default=0, init=False)
    num_restored_pages: int = field(default=0, init=False)
    num_published_blocks: int = field(default=0, init=False)

    status: SequenceStatus = SequenceStatus.WAITING
    num_scheduled_tokens: int = 0
    num_prompt_tokens: int = 0
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    max_tokens: int = 128
    ignore_eos: bool = False

    @classmethod
    def from_prompt(
        cls,
        token_ids: list[int],
        *,
        block_size: int,
        chained_hashes: bool = True,
        sampling: SamplingParams | None = None,
    ) -> Sequence:
        sp = sampling or SamplingParams()
        ids = list(token_ids)
        if not ids:
            raise ValueError("empty prompt")
        return cls(
            token_ids=ids,
            block_size=block_size,
            seq_id=next(_SEQ_IDS),
            chained_hashes=chained_hashes,
            num_prompt_tokens=len(ids),
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            min_p=sp.min_p,
            max_tokens=sp.max_tokens,
            ignore_eos=sp.ignore_eos,
        )

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def last_token(self) -> int:
        return self.token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def need_sample(self) -> bool:
        # A preempted request must replay generated tokens as well as its prompt.
        return (
            self.num_scheduled_tokens > 0
            and self.num_cached_tokens + self.num_scheduled_tokens == self.num_tokens
        )

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def num_full_blocks(self) -> int:
        return self.num_tokens // self.block_size

    def block_token_ids(self, block_id: int) -> tuple[int, ...]:
        begin = block_id * self.block_size
        return tuple(self.token_ids[begin : begin + self.block_size])

    def restore_limit(self, local: int, room: int) -> int:
        if self.route_plan is None:
            return room
        return self.route_plan.restore_limit(local, room, self.num_restored_pages)

    def storage_keys(self, end: int | None = None, *, start: int = 0) -> list[bytes]:
        """Full-page keys within a model namespace, independent of local block IDs."""
        if end is None:
            end = self.num_full_blocks
        if not 0 <= start <= end <= self.num_full_blocks:
            raise ValueError("storage keys require complete pages")
        if self._storage_keys is None:
            self._storage_keys = []
        keys = self._storage_keys
        for i in range(len(keys), end):
            parent = keys[-1] if keys else b""
            data = pack(f"<{self.block_size}i", *self.block_token_ids(i))
            keys.append(blake2b(parent + data, digest_size=32).digest())
        return keys[start:end]

    def get_block_hashes(
        self, count: int | None = None, *, start: int = 0
    ) -> list[int]:
        """Return cached keys for the flat hash index. Treat the result as read-only."""
        if count is None:
            count = self.num_full_blocks
        if not 0 <= start <= count <= self.num_full_blocks:
            raise ValueError("Can only hash complete blocks")

        hashes = self._block_hashes
        for i in range(len(hashes), count):
            prefix = hashes[-1] if self.chained_hashes and hashes else -1
            hashes.append(compute_block_hash(self.block_token_ids(i), prefix))
        return hashes if start == 0 and count == len(hashes) else hashes[start:count]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
