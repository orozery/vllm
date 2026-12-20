# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Iterator, Sequence
from itertools import chain

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    Segment,
    order_request_keys,
)
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex

_Rank = tuple[int, int]
_IndexEntry = tuple[_Rank, OffloadKey]


def _is_idle(chunks: Iterable[ChunkStatus]) -> bool:
    # A loop is ~2.5x cheaper than all() with a generator on this hot path.
    for chunk in chunks:  # noqa: SIM110
        if chunk.ref_cnt != 0:
            return False
    return True


class LRUCachePolicy(CachePolicy):
    """LRU caching policy with logical recency independent of transfer pinning.

    Eviction takes unretained chunks before retained chunks, in increasing
    (rank, key) order within each class. Recency can be updated while pinned;
    when it later becomes evictable, it is ordered by the rank assigned by the
    request rather than by its transfer-completion time.

    Active requests share a provisional rank across batches, ordered by token
    position so tails precede heads. Finalization commits the request's recency.

    A use is indicated by,
     - First time the key is added (store).
     - A request-scoped access.

    Each evictable chunk is indexed exactly once, under its current retention
    class and rank. Updates avoid full rebuilds of the eviction order.
    """

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        # Multi-chunk segments, under their last key. A key not here is a
        # segment of its own. A segment is ranked and indexed under its last key.
        self._segments: dict[OffloadKey, Segment] = {}
        self._ranks: dict[OffloadKey, _Rank] = {}
        # Record the indexed class so a lease change can remove the old entry.
        self._evictable: dict[OffloadKey, bool] = {}
        self._indexes: tuple[EvictionIndex[_Rank], EvictionIndex[_Rank]] = (
            EvictionIndex(),
            EvictionIndex(),
        )  # unretained, retained
        self._next_rank = 0
        # Provisional rank of each unfinished request, by req_id.
        self._request_ranks: dict[str, int] = {}

    def _get_request_rank(self, req_context: ReqContext) -> int:
        rank = self._request_ranks.get(req_context.req_id)
        if rank is None:
            self._next_rank += 1
            rank = self._request_ranks[req_context.req_id] = self._next_rank
        return rank

    def _unindex(self, key: OffloadKey) -> None:
        retained = self._evictable.pop(key, None)
        if retained is not None:
            self._indexes[retained].discard(key)

    def _push_evictable(self, key: OffloadKey) -> None:
        """Index an evictable key using its current lease state."""
        self._unindex(key)
        segment = self._segments.get(key)
        if segment is None:
            retained = self.chunks[key].retained
        else:
            retained = any(chunk.retained for chunk in segment.chunks)
        self._evictable[key] = retained
        self._indexes[retained].add(key, self._ranks[key])

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if key not in self._ranks:
                continue
            self._next_rank += 1
            rank = (self._next_rank, 0)
            self._ranks[key] = rank
            retained = self._evictable.get(key)
            if retained is not None:
                index = self._indexes[retained]
                index.discard(key)
                # A fresh rank sorts after every indexed rank.
                index.tail[key] = rank

    def _iter_evictable(self) -> Iterator[_IndexEntry]:
        return chain.from_iterable(self._indexes)

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(self, segment: Segment, req_context: ReqContext) -> None:
        self.chunks.update(zip(segment.keys, segment.chunks))
        key = segment.keys[-1]
        if len(segment.keys) > 1:
            self._segments[key] = segment
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)
        if _is_idle(segment.chunks):
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        segment = self._segments.pop(key, None)
        for segment_key in (key,) if segment is None else segment.keys:
            del self.chunks[segment_key]
        self._ranks.pop(key, None)
        self._unindex(key)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        for key in keys:
            position = req_context.get_offload_key_position(key)
            if position is None or key not in self._ranks:
                continue
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, -position)
            if self._ranks[key] >= rank:
                continue
            self._ranks[key] = rank
            retained = self._evictable.get(key)
            if retained is not None:
                index = self._indexes[retained]
                index.discard(key)
                index.add(key, rank)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self._request_ranks.pop(req_context.req_id, None)
        self._update_recency(reversed(order_request_keys(key_groups, req_context)))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._segments.clear()
        self._ranks.clear()
        self._evictable.clear()
        for index in self._indexes:
            index.clear()
        self._next_rank = 0
        self._request_ranks.clear()

    @override
    def evict(self, n: int, protected: set[OffloadKey]) -> list[Segment] | None:
        if n <= 0:
            return []

        selected: list[Segment] = []
        num_selected_chunks = 0
        for _, key in self._iter_evictable():
            segment = self._segments.get(key)
            if segment is None:
                if key in protected:
                    continue
                segment = Segment([key], [self.chunks[key]])
            elif not protected.isdisjoint(segment.keys):
                continue
            assert _is_idle(segment.chunks)
            selected.append(segment)
            num_selected_chunks += len(segment.keys)
            if num_selected_chunks >= n:
                break
        if num_selected_chunks < n:
            return None

        for segment in selected:
            key = segment.keys[-1]
            self._unindex(key)
            del self._ranks[key]
            self._segments.pop(key, None)
            for segment_key in segment.keys:
                del self.chunks[segment_key]
        return selected

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        if key not in self._ranks:
            return
        previous = self._evictable.get(key)
        if previous is None or previous == retained:
            return
        self._indexes[previous].discard(key)
        self._evictable[key] = retained
        self._indexes[retained].add(key, self._ranks[key])

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        # chunks can become evictable when,
        # store completes - i.e. ref_cnt -1 -> 0 # not in evictable list
        # all loads complete - i.e ref_cnt 1 -> 0  # not in evictable list
        self._push_evictable(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        retained = self._evictable.pop(key)
        self._indexes[retained].discard(key)
