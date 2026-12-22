# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.pacing import (
    DemandTracker,
)


def test_demand_tracker_prices_recompute_from_scheduled_tokens():
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])

    now[0] = 1.0
    _, demand = tracker.take(
        lead_time_s=0.5, scheduled_tokens=100, kv_bytes_per_token=2.0
    )

    # 100 tokens x 2 bytes in a 1 s step.
    assert demand.recompute_bytes_per_s == 200.0


def test_demand_tracker_caps_the_rate_at_the_step_token_budget():
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])

    now[0] = 1.0
    _, demand = tracker.take(
        lead_time_s=0.5,
        scheduled_tokens=100,
        kv_bytes_per_token=2.0,
        max_num_batched_tokens=20,
    )

    # One 100-token step cannot prefill faster than 20 tokens in that step.
    assert demand.recompute_bytes_per_s == 40.0


def test_demand_tracker_floor_uses_the_longest_prefill_step():
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])

    now[0] = 1.0
    tracker.take(
        0.5, scheduled_tokens=100, kv_bytes_per_token=2.0, max_num_batched_tokens=100
    )
    # A short step must not make the floor cheap.
    now[0] = 1.1
    tracker.take(
        0.5, scheduled_tokens=100, kv_bytes_per_token=2.0, max_num_batched_tokens=100
    )
    _, demand = tracker.take(
        0.5, scheduled_tokens=0, kv_bytes_per_token=2.0, max_num_batched_tokens=100
    )

    # 100 tokens in the longest (1 s) prefill step, x 2 bytes.
    assert demand.recompute_floor_bytes_per_s == 200.0


def test_demand_tracker_keeps_the_rate_through_an_idle_step():
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])

    now[0] = 1.0
    tracker.take(lead_time_s=0.5, scheduled_tokens=100, kv_bytes_per_token=2.0)
    now[0] = 2.0
    _, demand = tracker.take(
        lead_time_s=0.5, scheduled_tokens=0, kv_bytes_per_token=2.0
    )

    assert demand.recompute_bytes_per_s == 200.0


def test_demand_tracker_splits_unmet_demand_by_cause():
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])
    tracker.on_load_completed(100)
    tracker.on_load_deferred(10)
    tracker.on_secondary_wait(20)

    now[0] = 0.5
    step, demand = tracker.take(lead_time_s=0.25)

    assert step.step_s == 0.5
    assert step.consumed_bytes == 100
    assert step.unmet_bytes == 30
    # Only the level below's share crosses the boundary.
    assert demand.consumed_bytes == 100
    assert demand.unmet_bytes == 20
    assert demand.lead_time_s == 0.25
    assert tracker.starved_by_load == 1
    assert tracker.starved_by_secondary == 1

    now[0] = 1.0
    step, demand = tracker.take(lead_time_s=0.25)
    assert (step.consumed_bytes, step.unmet_bytes) == (0, 0)
    assert demand.unmet_bytes == 0
    assert tracker.starved_by_load == 1


def test_demand_tracker_reports_each_workload_and_resets(caplog):
    """The end-of-workload line carries both starved fractions."""
    now = [0.0]
    tracker = DemandTracker(clock=lambda: now[0])
    tracker.on_load_deferred(10)
    tracker.take(lead_time_s=0.25)
    now[0] = 1.0
    tracker.on_secondary_wait(20)
    tracker.take(lead_time_s=0.25)

    with caplog.at_level(logging.INFO):
        tracker.report()

    assert "over 2 steps" in caplog.text
    assert "50.00% starved by the load window" in caplog.text
    assert "50.00% starved by the secondary tier" in caplog.text
    assert tracker.steps == 0 and tracker.starved_by_load == 0
    # An empty tracker logs nothing.
    caplog.clear()
    tracker.report()
    assert caplog.text == ""
