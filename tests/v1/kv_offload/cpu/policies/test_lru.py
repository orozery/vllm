# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the exact eviction-order index of LRUCachePolicy.

The randomized test replays identical operation streams on LRUCachePolicy and
on a reference copy of the upstream lazy min-heap implementation, and requires
identical eviction results and policy state after every operation, with and
without retention leases.
"""

import heapq
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pytest

from tests.v1.kv_offload.cpu.helpers import insert_entry
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, order_request_keys
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

_HeapEntry = tuple[bool, tuple[int, int], OffloadKey]


@dataclass
class _EntryState:
    """Caller-owned entry state, as the CPU manager tracks it."""

    ready: bool
    ref_cnt: int = 0
    lease_cnt: int = 0

    @property
    def retained(self) -> bool:
        return self.lease_cnt > 0

    @property
    def evictable(self) -> bool:
        return self.ready and self.ref_cnt == 0


class _HeapLRUReference(CachePolicy):
    """The upstream lazy min-heap LRU policy, including retention ordering."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self._ranks: dict[OffloadKey, tuple[int, int]] = {}
        self._retained: set[OffloadKey] = set()
        self._evictable: set[OffloadKey] = set()
        self._heap: list[_HeapEntry] = []
        self._next_rank = 0
        self._request_ranks: dict[str, int] = {}

    def _get_request_rank(self, req_context: ReqContext) -> int:
        rank = self._request_ranks.get(req_context.req_id)
        if rank is None:
            self._next_rank += 1
            rank = self._request_ranks[req_context.req_id] = self._next_rank
        return rank

    def _assign_new_rank(self, key: OffloadKey) -> bool:
        if key not in self._ranks:
            return False
        self._next_rank += 1
        self._ranks[key] = (self._next_rank, 0)
        return key in self._evictable

    def _heap_entry(self, key: OffloadKey) -> _HeapEntry:
        return key in self._retained, self._ranks[key], key

    def _push_evictable(self, key: OffloadKey) -> None:
        heapq.heappush(self._heap, self._heap_entry(key))

    def _is_current(self, entry: _HeapEntry) -> bool:
        retained, rank, key = entry
        return (
            key in self._evictable
            and self._ranks[key] == rank
            and (key in self._retained) == retained
        )

    def _rebuild_heap(self) -> None:
        self._heap = [self._heap_entry(key) for key in self._evictable]
        heapq.heapify(self._heap)

    def _maybe_compact_heap(self) -> None:
        if len(self._heap) >= max(64, 2 * len(self._evictable)):
            self._rebuild_heap()

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        updated_evictable = [key for key in keys if self._assign_new_rank(key)]
        self._update_heap(updated_evictable)

    def _update_heap(self, updated_evictable: Sequence[OffloadKey]) -> None:
        if not updated_evictable:
            return
        # Rebuilding is linear and substantially cheaper than k heap pushes
        # for a long prefix. Small updates retain the incremental path.
        if len(updated_evictable) >= max(64, len(self._evictable) // 4):
            self._rebuild_heap()
        else:
            for key in updated_evictable:
                self._push_evictable(key)
            self._maybe_compact_heap()

    def insert(self, key: OffloadKey, num_chunks: int, req_context: ReqContext) -> None:
        assert num_chunks == 1
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)

    def remove(self, key: OffloadKey) -> None:
        self._ranks.pop(key, None)
        self._retained.discard(key)
        self._evictable.discard(key)

    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        updated_evictable = []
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
            if key in self._evictable:
                updated_evictable.append(key)
        self._update_heap(updated_evictable)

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

    def clear(self) -> None:
        self._ranks.clear()
        self._retained.clear()
        self._evictable.clear()
        self._heap.clear()
        self._next_rank = 0
        self._request_ranks.clear()

    def evict(self, n: int, protected: set[OffloadKey]) -> list[OffloadKey] | None:
        if n == 0:
            return []

        selected: list[_HeapEntry] = []
        selected_keys: set[OffloadKey] = set()
        deferred: list[_HeapEntry] = []
        while self._heap and len(selected) < n:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            key = entry[2]
            # Transfer pinning or retention changes can leave equivalent
            # lazy entries behind. Select each cache key at most once.
            if key in selected_keys:
                continue
            if key in protected:
                deferred.append(entry)
                continue
            selected.append(entry)
            selected_keys.add(key)

        if len(selected) < n:
            for entry in selected:
                heapq.heappush(self._heap, entry)
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            return None

        for entry in deferred:
            heapq.heappush(self._heap, entry)

        candidates: list[OffloadKey] = []
        for entry in selected:
            key = entry[2]
            self._evictable.remove(key)
            self._retained.discard(key)
            del self._ranks[key]
            candidates.append(key)
        self._maybe_compact_heap()
        return candidates

    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        if key not in self._ranks:
            return
        if retained:
            self._retained.add(key)
        else:
            self._retained.discard(key)
        if key in self._evictable:
            self._push_evictable(key)
            self._maybe_compact_heap()

    def mark_evictable(self, key: OffloadKey) -> None:
        self._evictable.add(key)
        self._push_evictable(key)
        self._maybe_compact_heap()

    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        self._evictable.remove(key)


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def _assert_index_invariant(policy: LRUCachePolicy) -> None:
    indexed_keys: set[OffloadKey] = set()
    for retained in (False, True):
        index = policy._indexes[retained]
        sorted_entries = list(index.sorted_entries)
        assert len(sorted_entries) == len(index.sorted_entries)
        assert sorted_entries == sorted(
            (rank, key) for key, rank in index.sorted_ranks.items()
        )
        tail_entries = [(rank, key) for key, rank in index.tail.items()]
        assert tail_entries == sorted(tail_entries)
        for rank, key in tail_entries + sorted_entries:
            assert key not in indexed_keys
            indexed_keys.add(key)
            assert policy._ranks[key] == rank
            assert policy._evictable[key] == retained == (key in policy._retained)
    assert indexed_keys == set(policy._evictable)


def _state(policy: _HeapLRUReference | LRUCachePolicy):
    return (
        sorted(policy._retained),
        sorted(policy._evictable),
        sorted(policy._ranks.items()),
        policy._next_rank,
    )


@pytest.mark.parametrize("seed", range(24))
def test_lru_eviction_matches_heap_reference(seed: int):
    rng = random.Random(seed)
    with_retention = seed % 2 == 0
    capacity = rng.choice((8, 64, 400))
    policies: tuple[_HeapLRUReference, LRUCachePolicy] = (
        _HeapLRUReference(capacity),
        LRUCachePolicy(capacity),
    )
    reference, policy = policies
    keyspace = [_key(i) for i in range(capacity * 3)]
    contexts: list[ReqContext] = []
    # Entry records, owned by the caller as in the CPU manager.
    chunks: dict[OffloadKey, _EntryState] = {}

    for op in range(800):
        if not contexts or rng.random() < 0.1:
            sample = rng.sample(keyspace, rng.randrange(1, min(40, len(keyspace))))
            positions = {
                key: rng.randrange(4096) * 16 for key in sample if rng.random() < 0.9
            }
            ctx = ReqContext(
                req_id=f"req-{seed}-{op}", _offload_key_positions=positions
            )
            contexts.append(ctx)
            if len(contexts) > 6:
                contexts.pop(rng.randrange(len(contexts)))
        ctx = rng.choice(contexts)
        request_keys = list(ctx._offload_key_positions)
        kind = rng.random()

        if kind < 0.25:
            key = rng.choice(
                request_keys if request_keys and rng.random() < 0.7 else keyspace
            )
            if key in chunks:
                continue
            entry = chunks[key] = _EntryState(ready=rng.random() < 0.3)
            entry.lease_cnt = rng.choice((0, 0, 0, 1, 2)) if with_retention else 0
            for p in policies:
                insert_entry(p, key, ctx, ready=entry.ready, retained=entry.retained)
        elif kind < 0.42:
            pending = sorted(
                k for k, u in chunks.items() if not u.ready or u.ref_cnt > 0
            )
            if not pending:
                continue
            key = rng.choice(pending)
            chunks[key].ready = True
            chunks[key].ref_cnt = 0
            for p in policies:
                p.mark_evictable(key)
        elif kind < 0.52:
            if not reference._evictable:
                continue
            key = rng.choice(sorted(reference._evictable))
            chunks[key].ref_cnt = 1
            for p in policies:
                p.mark_non_evictable(key)
        elif with_retention and kind < 0.59:
            if not chunks:
                continue
            key = rng.choice(sorted(chunks))
            chunk = chunks[key]
            previously_retained = chunk.retained
            chunk.lease_cnt = rng.randrange(3)
            if chunk.retained != previously_retained:
                for p in policies:
                    p.on_retention_changed(key, chunk.retained)
        elif kind < 0.66:
            if not request_keys:
                continue
            keys = rng.sample(request_keys, rng.randrange(1, len(request_keys) + 1))
            for p in policies:
                p.on_request_access(keys, ctx)
        elif kind < 0.76:
            groups = (tuple(request_keys),)
            for p in policies:
                p.on_request_finished(groups, set(), set(), ctx)
        elif kind < 0.94:
            n = rng.randrange(0, 8)
            protected = set(rng.sample(keyspace, rng.randrange(0, 12)))
            results = [p.evict(n, protected) for p in policies]
            assert results[0] == results[1], f"seed {seed} op {op}"
            for key in results[0] or ():
                del chunks[key]
        elif kind < 0.995:
            not_ready = sorted(k for k, u in chunks.items() if not u.ready)
            if not not_ready:
                continue
            key = rng.choice(not_ready)
            del chunks[key]
            for p in policies:
                p.remove(key)
        else:
            chunks.clear()
            for p in policies:
                p.clear()

        assert _state(reference) == _state(policy), f"seed {seed} op {op}"
        assert set(policy._ranks) == set(chunks)
        _assert_index_invariant(policy)

    # Drain both policies completely: the full eviction order must match.
    for key, entry in chunks.items():
        if not entry.evictable:
            entry.ready = True
            entry.ref_cnt = 0
            for p in policies:
                p.mark_evictable(key)
    n = len(chunks)
    assert reference.evict(n, set()) == policy.evict(n, set())
    _assert_index_invariant(policy)


def test_lru_finished_request_ranks_are_appended_to_the_tail():
    policy = LRUCachePolicy(16)
    index = policy._indexes[False]
    positions: dict[OffloadKey, int] = {}
    ctx = ReqContext(req_id="r", _offload_key_positions=positions)
    keys = [_key(i) for i in range(8)]
    for i, key in enumerate(keys):
        positions[key] = (i + 1) * 16
        insert_entry(policy, key, ctx)
    # Tails precede heads within the running request: out of tail order.
    assert len(index.sorted_ranks) == len(keys) - 1

    policy.on_request_finished((tuple(keys),), set(), set(), ctx)

    assert list(index.tail) == list(reversed(keys))
    assert not index.sorted_ranks
    _assert_index_invariant(policy)


def test_lru_running_request_chunks_are_evicted_by_provisional_rank():
    policy = LRUCachePolicy(16)
    running_keys = [_key(i) for i in range(4)]
    running = ReqContext(
        req_id="running",
        _offload_key_positions={
            key: (i + 1) * 16 for i, key in enumerate(running_keys)
        },
    )
    # The running request takes its rank first, then a later request finishes.
    insert_entry(policy, running_keys[0], running)
    finished = ReqContext(req_id="finished")
    finished_key = _key(50)
    insert_entry(policy, finished_key, finished)
    policy.on_request_finished(((finished_key,),), set(), set(), finished)
    # More chunks of the running request complete after that: they are not
    # newer than the finished chunk, so they go to the sorted part.
    for key in running_keys[1:]:
        policy.insert(key, 1, running)
        policy.mark_evictable(key)
    assert set(running_keys[1:]) <= set(policy._indexes[False].sorted_ranks)
    _assert_index_invariant(policy)

    # Tails before heads within the running request, all before the finished
    # request's chunk.
    assert policy.evict(5, set()) == [*reversed(running_keys), finished_key]
    _assert_index_invariant(policy)


def test_lru_failed_eviction_keeps_the_index_unchanged():
    policy = LRUCachePolicy(16)
    index = policy._indexes[False]
    positions: dict[OffloadKey, int] = {}
    running = ReqContext(req_id="running", _offload_key_positions=positions)
    keys = [_key(i) for i in range(6)]
    for i, key in enumerate(keys):
        positions[key] = (i + 1) * 16
        insert_entry(policy, key, running)
    policy.on_request_finished((tuple(keys[:3]),), set(), set(), running)
    before = (list(index.tail.items()), list(index.sorted_entries))

    assert policy.evict(4, set(keys[:3])) is None

    assert (list(index.tail.items()), list(index.sorted_entries)) == before
    _assert_index_invariant(policy)


def test_lru_pinning_and_removal_unindex_chunks():
    policy = LRUCachePolicy(16)
    keys = [_key(i) for i in range(5)]
    ctx = ReqContext(
        req_id="r",
        _offload_key_positions={key: (i + 1) * 16 for i, key in enumerate(keys)},
    )
    for key in keys[:4]:
        insert_entry(policy, key, ctx)
    # A store that is still in flight, then fails.
    policy.insert(keys[4], 1, ctx)

    policy.mark_non_evictable(keys[0])
    policy.remove(keys[4])
    _assert_index_invariant(policy)

    assert policy.evict(4, set()) is None
    assert policy.evict(3, set()) == [keys[3], keys[2], keys[1]]
    _assert_index_invariant(policy)


def test_lru_negative_eviction_count_keeps_entries():
    policy = LRUCachePolicy(1)
    key = _key(0)
    insert_entry(policy, key, ReqContext(req_id="r"))

    assert policy.evict(-1, set()) == []
    assert policy.evict(1, set()) == [key]


def _insert_entries(policy: LRUCachePolicy, sizes: Sequence[int]) -> list[OffloadKey]:
    keys = [_key(i) for i in range(len(sizes))]
    for i, (key, size) in enumerate(zip(keys, sizes)):
        insert_entry(policy, key, ReqContext(req_id=f"r{i}"), num_chunks=size)
    return keys


def test_lru_evicts_whole_entries():
    policy = LRUCachePolicy(cache_capacity=8)
    older, newer = _insert_entries(policy, (3, 2))

    assert policy.evict(1, set()) == [older]
    assert policy._sizes == {newer: 2}
    _assert_index_invariant(policy)


def test_lru_skips_entry_with_a_protected_key():
    policy = LRUCachePolicy(cache_capacity=8)
    older, newer = _insert_entries(policy, (3, 2))

    assert policy.evict(3, {older}) is None
    assert policy.evict(2, {older}) == [newer]
    _assert_index_invariant(policy)


def test_lru_removes_entry_by_its_key():
    policy = LRUCachePolicy(cache_capacity=8)
    (key,) = _insert_entries(policy, (3,))

    policy.remove(key)

    assert key not in policy._ranks and not policy._sizes
    assert policy.evict(1, set()) is None
    _assert_index_invariant(policy)


def test_lru_pins_entry_by_its_key():
    policy = LRUCachePolicy(cache_capacity=8)
    older, newer = _insert_entries(policy, (2, 2))

    policy.mark_non_evictable(older)
    assert policy.evict(1, set()) == [newer]

    policy.mark_evictable(older)
    assert policy.evict(1, set()) == [older]
