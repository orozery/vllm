# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from typing import NamedTuple

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus, Segment


class OfferFit(NamedTuple):
    """The part of a store offer that fits, and the keys to offer again."""

    keys_to_store: list[OffloadKey]
    keys_to_retry: list[OffloadKey]


class Residency(ABC):
    """Decides which cached chunks the CPU tier keeps, offers for eviction,
    and removes as one unit, and owns the policy's residency state.

    The manager owns the chunk pool and `ChunkStatus.ref_cnt`, and reports
    each chunk transition here. A transition that removes chunks from the
    policy returns them as one `Segment` for the manager to free and report.
    """

    @abstractmethod
    def lookup(self, key: OffloadKey) -> LookupResult:
        """Whether the key is resident and readable (see
        `OffloadingManager.lookup`)."""

    @property
    @abstractmethod
    def num_evictable_chunks(self) -> int:
        """Chunks that eviction may free now."""

    @abstractmethod
    def num_protected_evictable_chunks(self, keys: Collection[OffloadKey]) -> int:
        """Evictable chunks that keeping `keys` resident keeps from eviction."""

    @abstractmethod
    def is_evictable(self, key: OffloadKey, chunk: ChunkStatus) -> bool:
        """Whether eviction may free the resident key now."""

    @abstractmethod
    def is_retained(self, key: OffloadKey, chunk: ChunkStatus) -> bool:
        """Whether a lease keeps the resident key from an invalidate."""

    @abstractmethod
    def insert(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[ChunkStatus],
        req_context: ReqContext,
    ) -> None:
        """Add the request's newly allocated, write-pending chunks."""

    @abstractmethod
    def fit_offer(
        self,
        offered: list[OffloadKey],
        new_keys: list[OffloadKey],
        room: int,
        req_context: ReqContext,
    ) -> OfferFit:
        """Choose which of an offer's `new_keys` to store when only `room` of
        them fit, and which `offered` keys the connector should offer again."""

    @abstractmethod
    def complete_store(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        """The key's chunk became readable."""

    @abstractmethod
    def fail_store(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        """The key's chunk will never become readable."""

    @abstractmethod
    def acquire(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        """A readable chunk with no readers gained one."""

    @abstractmethod
    def release(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        """A chunk lost its last reader."""

    @abstractmethod
    def keys_dropped_with(self, key: OffloadKey) -> Sequence[OffloadKey]:
        """The other keys that dropping the resident key also drops."""

    @abstractmethod
    def drop(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        """Drop the resident key now, or once no transfer uses it."""

    @abstractmethod
    def evict(self, n: int, protected: set[OffloadKey]) -> list[Segment] | None:
        """Evict evictable chunks as `CachePolicy.evict` does."""

    @abstractmethod
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        """The key's chunk gained its first lease or lost its last."""

    @abstractmethod
    def clear(self) -> None:
        """Remove every chunk."""
