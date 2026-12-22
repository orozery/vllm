# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Collection, Iterable, Iterator, Sequence

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, order_request_keys
from vllm.v1.kv_offload.cpu.policies.eviction_index import EvictionIndex

_Rank = tuple[int, int]
_PROBATION = 0
_PROTECTED = 1


class SegmentedLRUCachePolicy(CachePolicy):
    """SLRU: a probation segment and a protected one, both sized in chunks.

    A new entry enters probation. An entry a request reuses is promoted to
    protected, which holds at most `protected_percent` of the tier; the least
    recently used protected entry is demoted back to probation when that cap
    is exceeded. Eviction takes probation before protected, so entries that
    are hit at least once survive while cold stores churn through probation.

    For a cyclic access pattern larger than the tier this keeps a stable
    subset resident instead of evicting exactly what is about to come back,
    which is LRU's worst case. It works for one-chunk and multi-chunk entries
    alike, so it can serve both `chunk` and `turn`.

    Recency ranks follow LRU: a request's provisional rank orders its keys by
    token position, and finishing the request commits the order.
    """

    def __init__(self, cache_capacity: int, protected_percent: int = 80):
        super().__init__(cache_capacity)
        self._protected_capacity = cache_capacity * protected_percent // 100
        # Sizes of multi-chunk entries; an entry absent here holds one chunk.
        self._sizes: dict[OffloadKey, int] = {}
        self._ranks: dict[OffloadKey, _Rank] = {}
        self._segment: dict[OffloadKey, int] = {}
        self._retained: set[OffloadKey] = set()
        # The indexed segment of an evictable key; absent when not indexed.
        self._evictable: dict[OffloadKey, int] = {}
        self._indexes: tuple[EvictionIndex[_Rank], EvictionIndex[_Rank]] = (
            EvictionIndex(),
            EvictionIndex(),
        )
        self._protected_chunks = 0
        self._next_rank = 0
        # Provisional rank of each unfinished request, by req_id.
        self._request_ranks: dict[str, int] = {}

    def _size(self, key: OffloadKey) -> int:
        return self._sizes.get(key, 1)

    def _get_request_rank(self, req_context: ReqContext) -> int:
        rank = self._request_ranks.get(req_context.req_id)
        if rank is None:
            self._next_rank += 1
            rank = self._request_ranks[req_context.req_id] = self._next_rank
        return rank

    def _unindex(self, key: OffloadKey) -> None:
        segment = self._evictable.pop(key, None)
        if segment is not None:
            self._indexes[segment].discard(key)

    def _push_evictable(self, key: OffloadKey) -> None:
        self._unindex(key)
        segment = self._segment[key]
        self._evictable[key] = segment
        self._indexes[segment].add(key, self._ranks[key])

    def _set_segment(self, key: OffloadKey, segment: int) -> None:
        previous = self._segment[key]
        if previous == segment:
            return
        if previous == _PROTECTED:
            self._protected_chunks -= self._size(key)
        else:
            self._protected_chunks += self._size(key)
        self._segment[key] = segment
        if key in self._evictable:
            self._push_evictable(key)

    def _trim_protected(self) -> None:
        """Demote protected entries until the cap holds.

        The index only holds evictable entries, so a pinned entry keeps its
        segment until it becomes evictable and the cap is next trimmed.
        """
        while self._protected_chunks > self._protected_capacity:
            victim = next(
                (
                    key
                    for _, key in self._indexes[_PROTECTED]
                    if key not in self._retained
                ),
                None,
            )
            if victim is None:
                victim = next((key for _, key in self._indexes[_PROTECTED]), None)
            if victim is None:
                return
            self._set_segment(victim, _PROBATION)

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if key not in self._ranks:
                continue
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
            if key in self._evictable:
                self._push_evictable(key)

    @override
    def insert(self, key: OffloadKey, num_chunks: int, req_context: ReqContext) -> None:
        previous_size = self._size(key)
        if num_chunks > 1:
            self._sizes[key] = num_chunks
        else:
            self._sizes.pop(key, None)
        if key in self._segment and self._segment[key] == _PROTECTED:
            self._protected_chunks += self._size(key) - previous_size
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)
        self._segment.setdefault(key, _PROBATION)

    @override
    def remove(self, key: OffloadKey) -> None:
        if self._segment.get(key) == _PROTECTED:
            self._protected_chunks -= self._size(key)
        self._sizes.pop(key, None)
        self._ranks.pop(key, None)
        self._segment.pop(key, None)
        self._retained.discard(key)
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
            rank = (request_rank, -position)
            if self._ranks[key] >= rank:
                continue
            self._ranks[key] = rank
            if key in self._evictable:
                self._indexes[self._evictable[key]].discard(key)
                self._indexes[self._evictable[key]].add(key, rank)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys
        self._request_ranks.pop(req_context.req_id, None)
        self._update_recency(reversed(order_request_keys(key_groups, req_context)))
        for key in reused_keys:
            if key in self._segment:
                self._set_segment(key, _PROTECTED)
        self._trim_protected()

    @override
    def clear(self) -> None:
        self._sizes.clear()
        self._ranks.clear()
        self._segment.clear()
        self._retained.clear()
        self._evictable.clear()
        for index in self._indexes:
            index.clear()
        self._protected_chunks = 0
        self._next_rank = 0
        self._request_ranks.clear()

    def _iter_eviction_order(
        self, skip_retained: bool
    ) -> Iterator[tuple[_Rank, OffloadKey, int]]:
        for segment in (_PROBATION, _PROTECTED):
            for rank, key in self._indexes[segment]:
                if skip_retained and key in self._retained:
                    continue
                yield rank, key, segment

    @override
    def evict(
        self,
        n: int,
        protected: set[OffloadKey],
        *,
        refreshed_before: Collection[OffloadKey] = (),
    ) -> list[OffloadKey] | None:
        if n <= 0:
            return []

        limit = min(
            (self._ranks[key] for key in refreshed_before if key in self._ranks),
            default=None,
        )
        selected: list[OffloadKey] = []
        chosen: set[OffloadKey] = set()
        num_selected_chunks = 0
        # Unleased entries first, then leased ones; probation before protected.
        for skip_retained in (True, False):
            for rank, key, _ in self._iter_eviction_order(skip_retained):
                if key in chosen or key in protected:
                    continue
                if limit is not None and rank >= limit:
                    continue
                chosen.add(key)
                selected.append(key)
                num_selected_chunks += self._size(key)
                if num_selected_chunks >= n:
                    break
            if num_selected_chunks >= n:
                break
        if num_selected_chunks < n:
            return None

        for key in selected:
            self.remove(key)
        return selected

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        if key not in self._segment:
            return
        if retained:
            self._retained.add(key)
        else:
            self._retained.discard(key)

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._push_evictable(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._unindex(key)
