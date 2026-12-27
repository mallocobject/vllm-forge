from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..block_pool import BlockPool


@dataclass(slots=True, eq=False)
class RadixNode:
    parent: RadixNode | None = None
    key: list[int] = field(default_factory=list)  # Logical block hashes.
    value: list[int] = field(default_factory=list)  # Physical block IDs.
    children: dict[int, RadixNode] = field(default_factory=dict)


class RadixTree:
    def __init__(self):
        self.root = RadixNode()
        self._owners: dict[int, RadixNode] = {}

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._owners

    def _add(self, parent: RadixNode, key: list[int], value: list[int]) -> RadixNode:
        node = RadixNode(parent, key, value)
        parent.children[key[0]] = node
        for bid in value:
            self._owners[bid] = node
        return node

    def _split(self, node: RadixNode, offset: int) -> RadixNode:
        prefix = self._add(node.parent, node.key[:offset], node.value[:offset])
        node.parent = prefix
        node.key = node.key[offset:]
        node.value = node.value[offset:]
        prefix.children[node.key[0]] = node
        return prefix

    def remove_block(self, block_id: int) -> list[int]:
        """Detach the evicted block and every path that depends on its prefix."""
        node = self._owners.get(block_id)
        if node is None:
            return []

        # Tail-first LRU usually trims one leaf page. Avoid splitting and
        # rebuilding the owner map for the remaining compressed edge.
        if not node.children and node.value[-1] == block_id:
            del self._owners[block_id]
            if len(node.value) == 1:
                del node.parent.children[node.key[0]]
            else:
                node.key.pop()
                node.value.pop()
            return [block_id]

        offset = node.value.index(block_id)
        if offset:
            self._split(node, offset)
        del node.parent.children[node.key[0]]

        removed = []
        pending = [node]
        while pending:
            current = pending.pop()
            pending.extend(current.children.values())
            for bid in current.value:
                del self._owners[bid]
                removed.append(bid)
        return removed

    def continuation(self, block_id: int) -> RadixNode | None:
        """Look up the current edge endpoint even if another insert split it."""
        node = self._owners.get(block_id)
        return node if node is not None and node.value[-1] == block_id else None

    def _walk(self, key: list[int], node: RadixNode) -> Iterator[tuple[RadixNode, int]]:
        """Yield each matching edge and the number of matching blocks on it."""
        offset = 0
        while offset < len(key):
            child = node.children.get(key[offset])
            if child is None:
                return
            # The child lookup already matched the first block.
            count = 1
            limit = min(len(child.key), len(key) - offset)
            while count < limit and child.key[count] == key[offset + count]:
                count += 1
            yield child, count
            if count < len(child.key):
                return
            offset += count
            node = child

    def insert(
        self,
        key: list[int],
        value: list[int],
        *,
        pool: BlockPool,
        parent: RadixNode | None = None,
    ) -> None:
        if parent is None:
            parent = self.root
        offset = 0
        for child, count in self._walk(key, parent):
            # A concurrent Prefill can have a distinct physical copy. Never
            # attach its suffix to an unrelated prefix with the same hash.
            for i in range(count):
                old, new = child.value[i], value[offset + i]
                if (
                    old != new
                    and pool.blocks[old].token_ids != pool.blocks[new].token_ids
                ):
                    return
            offset += count
            if offset == len(key):
                return
            if count < len(child.key):
                parent = self._split(child, count)
                break
            parent = child
        if offset < len(key):
            self._add(parent, key[offset:], value[offset:])

    def match_prefix(self, key: list[int]) -> list[int]:
        blocks = []
        for child, count in self._walk(key, self.root):
            blocks.extend(child.value[:count])
        return blocks
