# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from vllm.v1.kv_offload.base import OffloadKey, ReqContext


def order_request_keys(
    key_groups: Sequence[Sequence[OffloadKey]], req_context: ReqContext
) -> list[OffloadKey]:
    """Return one head-to-tail order across all KV cache groups."""
    keys = [key for group in key_groups for key in group]
    positions = {
        key: position
        for key in keys
        if (position := req_context.get_offload_key_position(key)) is not None
    }
    if len(positions) == len(keys):
        keys.sort(key=positions.__getitem__)
    return keys


class ChunkStatus(ctypes.Structure):
    """Offloading status for a single chunk of KV data.
    Holds the following information:

    ref_cnt - the current number of reads using this chunk as a source.
    chunk_id - index of the physical CPU buffer slot.
    ready_time - monotonic time at which the chunk became readable.
    last_demand_time - monotonic time of the last demand, or ready_time
        if there was none.
    ever_used - whether a GPU load or a peer demanded the chunk.
    """

    _fields_ = [
        ("ref_cnt", ctypes.c_int32),
        ("chunk_id", ctypes.c_int64),
        ("ready_time", ctypes.c_double),
        ("last_demand_time", ctypes.c_double),
        ("ever_used", ctypes.c_bool),
    ]

    def __init__(self, chunk_id: int):
        super().__init__()
        self.chunk_id = chunk_id


@dataclass(slots=True)
class EntryStatus:
    """One cache entry's chunks and write progress.

    `chunks` holds the allocated chunks in entry order: the readable prefix
    `chunks[:stored_chunks]`, plus the range being written while `writing` is
    set. An entry never holds a hole.
    """

    chunks: list[ChunkStatus]
    num_chunks: int
    stored_chunks: int = 0
    writing: bool = False
    invalidated: bool = False
    lease_cnt: int = 0
    # The entry's chunk keys, when KV events are enabled. See CacheEntry.
    event_keys: Sequence[OffloadKey] | None = None

    @property
    def retained(self) -> bool:
        """Whether this entry has an active retention lease."""
        return self.lease_cnt > 0

    @property
    def evictable(self) -> bool:
        """Whether this entry may be evicted now."""
        return (
            not self.writing
            and not self.invalidated
            and all(chunk.ref_cnt == 0 for chunk in self.chunks)
        )


class CachePolicy(ABC):
    """Eviction order over cache entries. An entry is a list of chunks the caller
    keeps or evicts as a whole, identified by one entry key the caller sets.

    The policy sees only entry keys, entry sizes, and the evictability and
    lease state the caller reports; it never reads chunk records. LRU and ARC
    differ in both organization and replacement decisions: ARC's ghost lists
    and target_t1_size live at the intersection of the two.

    An entry is inserted non-evictable and unretained. `on_request_access` and
    `on_request_finished` ignore keys that identify no entry.
    """

    # Whether the policy's order accounts for entries holding more than one
    # chunk. A manager refuses a multi-chunk entry when it does not.
    supports_multi_chunk: ClassVar[bool] = True

    def __init__(self, cache_capacity: int) -> None:
        self.cache_capacity = cache_capacity

    @abstractmethod
    def insert(self, key: OffloadKey, num_chunks: int, req_context: ReqContext) -> None:
        """Add the entry identified by key, holding num_chunks newly allocated
        chunks, with the storing request's context. Called again when a store
        extends the entry, to update its size and recency; the entry is not
        evictable then.

        For ARC: also removes from ghost lists.
        """

    @abstractmethod
    def remove(self, key: OffloadKey) -> None:
        """Remove the entry identified by key (used to clean up after a failed
        store)."""

    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        """Observe store misses before their cache entries are inserted.

        Policies may override this hook when a miss has distinct semantics,
        such as ARC adapting to a ghost-list hit.
        """
        return

    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Observe first accesses without inserting new entries.

        Keys first observed here may not identify an entry yet. This hook can
        maintain prefix order during a request without committing the
        frequency access handled by `on_request_finished`.
        """
        return

    @abstractmethod
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Apply one request-scoped cache access in prefix order.

        `key_groups` contains keys observed for each KV cache group in
        head-to-tail order. `insertion_only_keys` and `reused_keys`
        distinguish entries only created by this request from ready entries it
        actually reused, which matters for policies such as ARC where reuse
        changes frequency but insertion and pending observations do not.
        """

    @abstractmethod
    def evict(
        self,
        n: int,
        protected: set[OffloadKey],
        *,
        refreshed_before: Collection[OffloadKey] = (),
    ) -> list[OffloadKey] | None:
        """Evict evictable entries holding at least n chunks in total, skipping
        entries whose key is in protected.

        `refreshed_before` names the entries the store extends: a candidate must
        have been refreshed before every one of them, so two short entries
        cannot evict each other in turn. Empty allows any evictable entry.

        Built-in policies prefer eligible non-retained entries, falling back
        to eligible retained entries if needed. Retention is optional for
        external policies.

        Returns the keys of the evicted entries, or None if n chunks cannot be
        evicted. The operation is atomic: if None is returned, no state
        changes are made.

        For ARC: ghost list cleanup (trimming to cache_capacity) is performed
        at the end of a successful eviction.
        """

    @abstractmethod
    def clear(self) -> None:
        """Remove ALL entries regardless of evictability.

        Ghost lists and adaptive state are also reset.
        """

    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        """Called whenever the entry identified by key gains its first lease
        or loses its last."""
        return

    def mark_evictable(self, key: OffloadKey) -> None:
        """Called when the entry identified by key becomes evictable: no
        chunk of it is being written or read."""
        return

    def mark_non_evictable(self, key: OffloadKey) -> None:
        """Called when the entry identified by key stops being evictable."""
        return
