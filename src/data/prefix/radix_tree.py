from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

# One immutable key per complete KV page. The path supplies its left context.
PageKey = tuple[int, ...]


@dataclass(slots=True, eq=False)
class RadixNode:
    parent: RadixNode | None = None
    key: list[PageKey] = field(default_factory=list)
    value: list[int] = field(default_factory=list)  # Physical block IDs.
    children: dict[PageKey, RadixNode] = field(default_factory=dict)


class RadixTree:
    def __init__(self):
        self.root = RadixNode()
        self._owners: dict[int, RadixNode] = {}

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._owners

    def _add(
        self, parent: RadixNode, key: list[PageKey], value: list[int]
    ) -> RadixNode:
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

    def remove_leaf(self, block_id: int) -> bool:
        """Trim one terminal page, never a branch or the middle of an edge."""
        node = self._owners[block_id]
        if node.children or node.value[-1] != block_id:
            return False
        del self._owners[block_id]
        if len(node.value) == 1:
            del node.parent.children[node.key[0]]
        else:
            node.key.pop()
            node.value.pop()
        return True

    def _walk(
        self, key: Iterable[PageKey], node: RadixNode
    ) -> Iterator[tuple[RadixNode, int]]:
        """Read only through the first mismatch, including inside a compressed edge."""
        pages = iter(key)
        for first in pages:
            child = node.children.get(first)
            if child is None:
                return
            count = 1
            while count < len(child.key):
                if next(pages, None) != child.key[count]:
                    yield child, count
                    return
                count += 1
            yield child, count
            node = child

    def insert(
        self, key: list[PageKey], value: list[int], *, after: int | None = None
    ) -> list[int]:
        """Append a suffix and return existing page IDs for its overlapping part."""
        if not key:
            return []
        parent = self.root
        if after is not None:
            # A prior lookup may have ended inside a compressed edge. Split
            # only now, when there is a real suffix to publish.
            parent = self._owners[after]
            if parent.value[-1] != after:
                parent = self._split(parent, parent.value.index(after) + 1)

        shared = []
        for child, count in self._walk(key, parent):
            shared.extend(child.value[:count])
            if len(shared) == len(key):
                return shared
            if count < len(child.key):
                parent = self._split(child, count)
                break
            parent = child
        offset = len(shared)
        self._add(parent, key[offset:], value[offset:])
        return shared

    def match_prefix(self, key: Iterable[PageKey]) -> list[int]:
        blocks = []
        for child, count in self._walk(key, self.root):
            blocks.extend(child.value[:count])
        return blocks
