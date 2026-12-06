# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Micro-benchmark of the per-step pending check for unscheduled plans.

Not for merge: prints timings with -s.
"""

import threading
import time

import pytest

from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    _mock_mmap_region,
    _parent_ctx,
    to_keys,
)
from vllm.v1.kv_offload.base import ReqContext, ScheduleEndContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

_NOT_LIVE = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


def _build(num_plans: int, keys_per_plan: int, pending: bool):
    num_chunks = num_plans * (keys_per_plan + 1) + 8
    region = _mock_mmap_region(num_chunks)
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(num_chunks=num_chunks, mmap_region=region)
    secondary = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(region.create_kv_memoryview(), lock),
        tier_type="example",
    )
    manager = TieringOffloadingManager(
        lock=lock, primary_tier=primary, secondary_tiers=[secondary]
    )
    states = []
    for p in range(num_plans):
        ctx = ReqContext(req_id=f"r{p}")
        manager.on_new_request(ctx)
        base = p * (keys_per_plan + 1)
        resident = to_keys(range(base, base + keys_per_plan))
        assert primary.prepare_write(resident, ctx) is not None
        primary.complete_write(resident, ctx, success=True)
        keys = list(resident)
        if pending:
            # Last in the plan, so the check scans every key before finding it.
            [last] = to_keys([base + keys_per_plan])
            assert primary.prepare_write([last], ctx) is not None
            keys.append(last)
        assert manager.commit_hits(keys, ctx) is not None
        states.append(manager._req_state[ctx.req_id])
    return manager, states


@pytest.mark.parametrize("num_plans", [16, 128, 512])
@pytest.mark.parametrize("keys_per_plan", [64, 512, 2048])
def test_bench_pending_check(num_plans, keys_per_plan):
    steps = 20
    manager, states = _build(num_plans, keys_per_plan, pending=True)
    manager.on_schedule_end(_NOT_LIVE)  # warm-up
    t0 = time.perf_counter()
    for _ in range(steps):
        manager.on_schedule_end(_NOT_LIVE)
    step_ms = (time.perf_counter() - t0) / steps * 1e3
    assert all(s.commit_pins for s in states), "pending plans must keep pins"

    t0 = time.perf_counter()
    for _ in range(steps):
        for s in states:
            manager._plan_has_pending_key(s)
    check_ms = (time.perf_counter() - t0) / steps * 1e3

    # Same plans with nothing pending: one step releases every pin.
    manager2, states2 = _build(num_plans, keys_per_plan, pending=False)
    t0 = time.perf_counter()
    manager2.on_schedule_end(_NOT_LIVE)
    release_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for _ in range(steps):
        manager2.on_schedule_end(_NOT_LIVE)
    idle_ms = (time.perf_counter() - t0) / steps * 1e3
    assert not any(s.commit_pins for s in states2)

    total_keys = num_plans * keys_per_plan
    print(
        f"\n@@BENCH plans={num_plans} keys/plan={keys_per_plan} "
        f"total_keys={total_keys} step_ms={step_ms:.3f} check_ms={check_ms:.3f} "
        f"ns/key={check_ms * 1e6 / total_keys:.1f} "
        f"release_step_ms={release_ms:.3f} idle_step_ms={idle_ms:.3f}"
    )
