# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Promoting a peer's keys from the GPU prefix cache.

The device is one more source a claim may promote from. A tier's lookup gets
the device answer in the same call, on whatever thread it runs on; the copy a
claim starts goes out with the step after the claim.
"""

from collections.abc import Sequence

import pytest

from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingParent,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)

from .test_tier_poll_thread import _make_manager
from .test_tiering_offloading import to_keys

_CTX = ReqContext(req_id="peer")
_POSITION = 16
_EMPTY_SCHEDULE_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


class _DeviceParent(OffloadingParent):
    """Parent whose device answers this test controls."""

    def __init__(self) -> None:
        self.answers: dict[OffloadKey, LookupResult] = {}
        self.lookups: list[list[OffloadKey]] = []
        self.requested: list[list[OffloadKey]] = []

    def refresh_request(self, req_id: str) -> None:
        pass

    def lookup(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> Sequence[LookupResult]:
        self.lookups.append(list(keys))
        return [self.answers.get(key, LookupResult.MISS) for key in keys]

    def request_store(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        self.requested.append(list(keys))


@pytest.fixture
def device_setup(manager_lock):
    parent = _DeviceParent()
    manager, tier = _make_manager(
        manager_lock,
        offloading_parent=parent,
        tier_poll_interval_s=0,
    )
    manager.on_new_request(_CTX)
    try:
        yield manager, manager._tier_parents[tier], parent
    finally:
        manager.shutdown()


def _key() -> OffloadKey:
    (key,) = to_keys([1])
    return key


def _stage_claim(manager, peer, parent, key: OffloadKey) -> None:
    """Get `key` answered device-held, claimed, and handed to the parent."""
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    claim = peer.claim_hits([key], _CTX)
    assert claim.pending_keys == [key]
    parent.lookups.clear()
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    # The step asks the parent to store the key without looking it up again.
    assert parent.lookups == []
    assert parent.requested == [[key]]


def test_the_device_answer_arrives_in_the_lookup_call(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    other = to_keys([2])[0]
    parent.answers[key] = LookupResult.HIT

    # One call per slice, and one result per key, in order.
    assert peer.lookup([key, other], _CTX) == [
        LookupResult.HIT_PENDING,
        LookupResult.MISS,
    ]
    assert parent.lookups == [[key, other]]
    # No step was needed for the answer.
    assert peer.is_landing(key, _CTX) is False


def test_an_async_parent_retry_is_forwarded(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.RETRY

    assert peer.lookup([key], _CTX) == [LookupResult.RETRY]


def test_the_local_request_path_never_reaches_the_device(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT

    assert manager.lookup([key], _CTX) == [LookupResult.MISS]
    assert parent.lookups == []


def test_a_claimed_key_is_landing_until_it_lands(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]

    claim = peer.claim_hits([key], _CTX)
    assert claim.pending_keys == [key]
    assert not claim.missing_keys and not claim.rejected_keys
    assert peer.is_landing(key, _CTX)

    parent.lookups.clear()
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.lookups == []
    assert parent.requested == [[key]]
    # Staged, with no primary write yet, so a claim must not repeat it.
    assert peer.is_landing(key, _CTX)

    # The parent dropped it (no prepare_store): a device MISS is final.
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.lookups == []
    assert key in manager._req_state[_CTX.req_id].device_missing
    assert not manager._req_state[_CTX.req_id].staged_device_claims
    assert not peer.is_landing(key, _CTX)
    # Not re-queued: the device is not asked about the key again.
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    assert parent.lookups == []


def test_a_claimed_key_lands_in_the_primary(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)

    store = manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    assert store is not None
    assert store.keys_to_store == [key]
    # The sweep keeps a key the primary took; it lands the normal way.
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]

    manager.complete_store([key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND)
    assert peer.lookup([key], _CTX) == [LookupResult.HIT]


def test_the_step_end_does_not_look_up_the_device_again(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    assert peer.claim_hits([key], _CTX).pending_keys == [key]

    # Evicted between the lookup and the safe point.
    parent.answers[key] = LookupResult.MISS
    parent.lookups.clear()
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)

    # No second lookup: the parent is asked to store and drops it itself.
    assert parent.lookups == []
    assert parent.requested == [[key]]
    assert manager._req_state[_CTX.req_id].staged_device_claims == {key}

    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert key in manager._req_state[_CTX.req_id].device_missing
    assert not peer.is_landing(key, _CTX)
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    assert parent.lookups == []


def test_a_claim_without_promote_does_not_reach_the_device(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT

    claim = peer.claim_hits([key], _CTX, promote=False)
    assert claim.missing_keys == [key]
    assert not claim.pending_keys
    assert parent.lookups == []
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.requested == []


def test_a_device_claim_stages_at_schedule_end(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    assert peer.is_landing(key, _CTX) is False

    claim = peer.claim_hits([key], _CTX)
    assert claim.pending_keys == [key]
    assert manager._req_state[_CTX.req_id].pending_device_claims == {key}
    parent.lookups.clear()
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.lookups == []
    assert parent.requested == [[key]]
    assert manager._req_state[_CTX.req_id].staged_device_claims == {key}


@pytest.mark.parametrize("success", [True, False])
def test_a_staged_claim_settles_on_complete_store(device_setup, success: bool):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)
    assert manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)

    # The ON_DEMAND store is in flight: the claim stays staged and the request
    # stays tracked.
    assert manager._req_state[_CTX.req_id].staged_device_claims == {key}
    assert peer.is_landing(key, _CTX)
    manager.on_request_finished(_CTX)
    assert _CTX.req_id in manager._req_state

    manager.complete_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND, success=success
    )
    assert not peer.is_landing(key, _CTX)
    assert _CTX.req_id not in manager._req_state
    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [
        LookupResult.HIT if success else LookupResult.MISS
    ]
    if not success:
        # Tried once: a failed copy is not asked of the device again.
        assert all(key not in asked for asked in parent.lookups)


def test_a_finished_request_survives_its_staged_claim(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)

    manager.on_request_finished(_CTX)
    # Only the staged claim keeps the request tracked.
    state = manager._req_state[_CTX.req_id]
    assert state.staged_device_claims == {key}
    assert state.pending_primary_store_keys == 0
    assert not state.pending_cascade_keys

    # The connector's store path runs before the next safe point, then the
    # copy reports back.
    store = manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    assert store is not None
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    # The primary reports the store in flight: the claim stays staged.
    assert state.staged_device_claims == {key}
    assert _CTX.req_id in manager._req_state

    manager.complete_store([key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND)
    assert _CTX.req_id not in manager._req_state


def test_a_finished_request_drops_its_queued_claims(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    assert peer.claim_hits([key], _CTX).pending_keys == [key]
    parent.lookups.clear()

    manager.on_request_finished(_CTX)

    assert _CTX.req_id not in manager._req_state
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.lookups == []
    assert parent.requested == []


def test_a_request_finished_while_staged_releases_primary_state_once(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)
    primary = manager.primary_tier
    assert _CTX.req_id in primary._request_accesses

    manager.on_request_finished(_CTX)
    # The staged copy's prepare_store would re-create primary per-request
    # state, so its release waits for the copy to complete.
    assert _CTX.req_id in manager._req_state
    assert _CTX.req_id in primary._request_accesses

    assert manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    assert _CTX.req_id in primary._request_accesses
    manager.complete_store([key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND)

    assert _CTX.req_id not in manager._req_state
    assert _CTX.req_id not in primary._request_accesses


def test_a_successful_store_dropped_by_the_primary_is_device_missing(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)
    assert manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )

    # Another request retains the pending chunk, then a hint invalidates it.
    holder = ReqContext(
        "holder",
        kv_hints=KvHintsEnvelope(
            "0.1",
            "m-hold",
            [KvHintAction("a1", "cpu.retain", "1.0", {"lease_id": "L1"})],
        ),
    )
    manager.on_new_request(holder)
    assert manager.prepare_store(
        [key], [_POSITION], holder, trigger=StoreTrigger.ON_COMPUTE
    )
    manager.on_request_finished(holder)

    dropper = ReqContext(
        "dropper",
        kv_hints=KvHintsEnvelope(
            "0.1",
            "m-drop",
            [KvHintAction("a2", "cpu.invalidate", "1.0", {"lease_id": "L1"})],
        ),
    )
    manager.on_new_request(dropper)
    manager.on_request_finished(dropper)

    manager.complete_store([key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND)

    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    assert parent.lookups == []


def test_a_rejected_staged_claim_becomes_device_missing(manager_lock):
    parent = _DeviceParent()
    manager, tier = _make_manager(
        manager_lock,
        num_chunks=1,
        offloading_parent=parent,
        tier_poll_interval_s=0,
    )
    peer = manager._tier_parents[tier]
    other = ReqContext(req_id="other")
    try:
        manager.on_new_request(_CTX)
        manager.on_new_request(other)
        # Fill the single primary chunk with a pending write.
        (blocker,) = to_keys([2])
        assert manager.prepare_store(
            [blocker], [_POSITION], other, trigger=StoreTrigger.ON_COMPUTE
        )
        key = _key()
        _stage_claim(manager, peer, parent, key)
        assert manager._req_state[_CTX.req_id].staged_device_claims == {key}

        store = manager.prepare_store(
            [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
        )
        assert store is not None
        assert store.keys_to_store == []
        assert store.keys_to_retry == [key]

        manager.on_schedule_end(_EMPTY_SCHEDULE_END)
        assert key in manager._req_state[_CTX.req_id].device_missing
        assert not peer.is_landing(key, _CTX)
        parent.lookups.clear()
        assert peer.lookup([key], _CTX) == [LookupResult.MISS]
        assert parent.lookups == []
    finally:
        manager.shutdown()


def test_the_device_keeps_a_polled_engine_stepping(manager_lock):
    """A parent is a promotion source, so a device claim always needs a step."""
    manager, _ = _make_manager(
        manager_lock,
        offloading_parent=_DeviceParent(),
        tier_poll_interval_s=0.001,
    )
    try:
        assert manager.has_pending_work()
    finally:
        manager.shutdown()


def test_a_single_polled_tier_without_a_parent_can_go_idle(manager_lock):
    manager, _ = _make_manager(manager_lock, tier_poll_interval_s=0.001)
    try:
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()


def test_reset_drops_device_work_and_answers(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    assert peer.claim_hits([key], _CTX).pending_keys == [key]

    manager.reset_cache()

    state = manager._req_state[_CTX.req_id]
    assert not state.has_device_work()
    assert not state.device_missing
    # The dropped claim is not requested; the device is asked afresh.
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.requested == []
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
