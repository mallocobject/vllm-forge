from typing import Literal, get_args

from .hash_index import HashPrefixIndex
from .noop_index import NoopPrefixIndex
from .radix_index import RadixPrefixIndex

PrefixBackend = Literal["noop", "hash", "radix"]
PREFIX_BACKENDS = get_args(PrefixBackend)

__all__ = [
    "PREFIX_BACKENDS",
    "PrefixBackend",
    "HashPrefixIndex",
    "NoopPrefixIndex",
    "RadixPrefixIndex",
]
