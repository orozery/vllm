# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Promoting a peer's keys from the GPU prefix cache.

The device is one more source a claim may promote from. A tier's lookup gets
the device answer in the same call, on whatever thread it runs on; the copy a
claim starts goes out with the step after the claim.
"""

from collections.abc import Sequence

import pytest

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
        self.claimed: list[list[OffloadKey]] = []
        self.claimed_positions: list[list[int]] = []

    def refresh_request(self, req_id: str) -> None:
        pass

    def lookup(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> Sequence[LookupResult]:
        self.lookups.append(list(keys))
        return [self.answers.get(key, LookupResult.MISS) for key in keys]

    def claim_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        self.claimed.append(list(keys))
        self.claimed_positions.append(list(positions))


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
    claim = peer.claim_hits([key], {key: _POSITION}, _CTX)
    assert claim.pending_keys == [key]
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)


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

    claim = peer.claim_hits([key], {key: _POSITION}, _CTX)
    assert claim.pending_keys == [key]
    assert not claim.missing_keys and not claim.rejected_keys
    assert peer.is_landing(key, _CTX)

    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.claimed == [[key]]
    assert parent.claimed_positions == [[_POSITION]]
    # Staged, with no primary write yet, so a claim must not repeat it.
    assert peer.is_landing(key, _CTX)

    # The parent dropped it (no prepare_store): device-missing from now on.
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert not peer.is_landing(key, _CTX)
    parent.lookups.clear()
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


def test_a_stale_hit_is_caught_at_claim_time(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    assert peer.claim_hits([key], {key: _POSITION}, _CTX).pending_keys == [key]

    # Evicted between the lookup and the claim safe point.
    parent.answers[key] = LookupResult.MISS
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)

    assert parent.claimed == []
    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    # Tried once: the manager does not ask the device about it again.
    assert all(key not in asked for asked in parent.lookups)


def test_a_claim_without_promote_does_not_reach_the_device(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT

    claim = peer.claim_hits([key], {key: _POSITION}, _CTX, promote=False)
    assert claim.missing_keys == [key]
    assert not claim.pending_keys
    assert parent.lookups == []
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.claimed == []


def test_a_claim_without_a_position_is_missing(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    parent.answers[key] = LookupResult.HIT
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
    parent.lookups.clear()

    claim = peer.claim_hits([key], {}, _CTX)

    assert claim.missing_keys == [key]
    assert not claim.pending_keys
    assert parent.lookups == []
    assert not peer.is_landing(key, _CTX)
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert parent.claimed == []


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
    assert peer.is_landing(key, _CTX)
    manager.on_request_finished(_CTX)
    assert _CTX.req_id in manager._req_state

    manager.complete_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND, success=success
    )
    assert not peer.is_landing(key, _CTX)
    assert _CTX.req_id not in manager._req_state
    assert peer.lookup([key], _CTX) == [
        LookupResult.HIT if success else LookupResult.MISS
    ]


def test_a_failed_copy_marks_the_device_missing(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)
    assert manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)

    manager.complete_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND, success=False
    )

    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    assert all(key not in asked for asked in parent.lookups)


def test_a_finished_request_survives_its_staged_claim(device_setup):
    manager, peer, parent = device_setup
    key = _key()
    _stage_claim(manager, peer, parent, key)

    manager.on_request_finished(_CTX)
    assert _CTX.req_id in manager._req_state

    # The connector's store path runs before the next safe point, then the
    # copy reports back.
    store = manager.prepare_store(
        [key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND
    )
    assert store is not None
    manager.on_schedule_end(_EMPTY_SCHEDULE_END)
    assert _CTX.req_id in manager._req_state

    manager.complete_store([key], [_POSITION], _CTX, trigger=StoreTrigger.ON_DEMAND)
    assert _CTX.req_id not in manager._req_state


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
    assert peer.claim_hits([key], {key: _POSITION}, _CTX).pending_keys == [key]

    manager.reset_cache()

    state = manager._req_state[_CTX.req_id]
    assert not state.has_device_work()
    assert not state.device_missing
    # While promotions are held a missing chunk is a MISS, not a question.
    parent.lookups.clear()
    assert peer.lookup([key], _CTX) == [LookupResult.MISS]
    assert parent.lookups == []

    manager.on_reset_flushed()
    assert peer.lookup([key], _CTX) == [LookupResult.HIT_PENDING]
