# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Segmented LRU: probation and protected segments, sized in chunks."""

from tests.v1.kv_offload.cpu.helpers import insert_entry
from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.policies.slru import SegmentedLRUCachePolicy

_CTX = ReqContext(req_id="req")


def _key(idx: int):
    return make_offload_key(bytes([idx]), 0)


def _ctx(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


def _promote(policy: SegmentedLRUCachePolicy, keys, req_id: str = "hit") -> None:
    """Report a finished request that reused `keys`, as the manager does."""
    ctx = _ctx(req_id)
    policy.on_request_finished([keys], set(), set(keys), ctx)


def test_new_entries_enter_probation_and_evict_before_protected():
    policy = SegmentedLRUCachePolicy(8)
    a, b = _key(1), _key(2)
    insert_entry(policy, a, _CTX)
    insert_entry(policy, b, _CTX)
    # b was inserted last, so probation evicts a first.
    assert policy.evict(1, set()) == [a]
    assert policy.evict(1, set()) == [b]


def test_a_reused_entry_is_promoted_and_outlives_new_stores():
    policy = SegmentedLRUCachePolicy(8)
    hot, cold = _key(1), _key(2)
    insert_entry(policy, hot, _CTX)
    insert_entry(policy, cold, _CTX)
    _promote(policy, [hot])

    fresh = _key(3)
    insert_entry(policy, fresh, _CTX)
    # Probation holds cold and fresh; the promoted entry is untouched.
    assert policy.evict(1, set()) == [cold]
    assert policy.evict(1, set()) == [fresh]
    assert policy.evict(1, set()) == [hot]


def test_protected_cap_demotes_the_oldest_protected_entry():
    # 4 chunks of capacity, 80% protected: 3 chunks.
    policy = SegmentedLRUCachePolicy(4)
    keys = [_key(i) for i in range(4)]
    for key in keys:
        insert_entry(policy, key, _CTX)
        _promote(policy, [key])
    # Promoting four one-chunk entries leaves three protected; the oldest
    # was demoted, so probation evicts it first.
    assert policy.evict(1, set()) == [keys[0]]
    assert policy.evict(1, set()) == [keys[1]]


def test_multi_chunk_entries_evict_whole():
    policy = SegmentedLRUCachePolicy(8)
    small, big = _key(1), _key(2)
    insert_entry(policy, small, _CTX)
    insert_entry(policy, big, _CTX, num_chunks=3)
    # A four-chunk request takes both; sizes are counted per entry.
    assert policy.evict(4, set()) == [small, big]
    assert policy.evict(1, set()) is None


def test_refreshed_before_bounds_the_eviction():
    policy = SegmentedLRUCachePolicy(8)
    old, older = _key(1), _key(2)
    insert_entry(policy, old, _CTX)
    insert_entry(policy, older, _CTX)
    extending = _key(3)
    insert_entry(policy, extending, _CTX)
    # Only entries refreshed before the one being extended may go.
    assert policy.evict(1, set(), refreshed_before=[extending]) == [old]
    assert policy.evict(2, set(), refreshed_before=[older]) is None


def test_leased_entries_evict_last():
    policy = SegmentedLRUCachePolicy(8)
    leased, free = _key(1), _key(2)
    insert_entry(policy, leased, _CTX, retained=True)
    insert_entry(policy, free, _CTX)
    assert policy.evict(1, set()) == [free]
    assert policy.evict(1, set()) == [leased]
