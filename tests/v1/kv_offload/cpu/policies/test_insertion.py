# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Insertion-position policies: hit-gated and bimodal (BIP)."""

from tests.v1.kv_offload.cpu.helpers import insert_entry
from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.policies.insertion import (
    BimodalCachePolicy,
    HitGatedCachePolicy,
)

_CTX = ReqContext(req_id="req")


def _key(idx: int):
    return make_offload_key(bytes([idx]), 0)


def _ctx(req_id: str, *, history_hit: bool = False) -> ReqContext:
    return ReqContext(req_id=req_id, history_hit=history_hit)


def test_a_missed_store_is_inserted_cold_and_loses_to_residents():
    policy = HitGatedCachePolicy(8)
    resident, missed = _key(1), _key(2)
    insert_entry(policy, resident, _ctx("a", history_hit=True))
    insert_entry(policy, missed, _ctx("b", history_hit=False))
    # The resident was inserted hot, the missed store cold, so it goes first.
    assert policy.evict(1, set()) == [missed]
    assert policy.evict(1, set()) == [resident]


def test_cold_stores_churn_among_themselves_in_insertion_order():
    policy = HitGatedCachePolicy(8)
    resident = _key(1)
    insert_entry(policy, resident, _ctx("a", history_hit=True))
    first, second = _key(2), _key(3)
    insert_entry(policy, first, _ctx("b"))
    insert_entry(policy, second, _ctx("c"))
    # FIFO among cold inserts, and the resident is untouched.
    assert policy.evict(1, set()) == [first]
    assert policy.evict(1, set()) == [second]
    assert policy.evict(1, set()) == [resident]


def test_a_hit_moves_a_cold_entry_hot():
    policy = HitGatedCachePolicy(8)
    cold, other = _key(1), _key(2)
    insert_entry(policy, cold, _ctx("a"))
    insert_entry(policy, other, _ctx("b"))
    # A request that reused `cold` finishes; LRU recency then promotes it.
    policy.on_request_finished([[cold]], set(), {cold}, _ctx("c", history_hit=True))
    insert_entry(policy, other, _ctx("b"))
    assert policy.evict(1, set()) == [_key(2)]


def test_bip_inserts_one_in_period_hot():
    policy = BimodalCachePolicy(32, period=4)
    keys = [_key(idx) for idx in range(4)]
    for key in keys:
        insert_entry(policy, key, _CTX)
    # Insert 4 of 4 is the hot one; the others were inserted cold in order.
    assert policy.evict(1, set()) == [keys[0]]
    assert policy.evict(1, set()) == [keys[1]]
    assert policy.evict(1, set()) == [keys[2]]
    assert policy.evict(1, set()) == [keys[3]]


def test_both_policies_accept_multi_chunk_entries():
    for policy in (HitGatedCachePolicy(8), BimodalCachePolicy(8)):
        entry = _key(9)
        insert_entry(policy, entry, _ctx("a"), num_chunks=3)
        assert policy.evict(3, set()) == [entry]
