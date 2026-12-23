# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.admission.adaptive import AdaptivePacingPolicy
from vllm.v1.kv_offload.admission.base import (
    Admit,
    Defer,
    DemandSample,
    FlowId,
    JobSample,
    Skip,
    StepSample,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook


def _candidate(num_bytes: int) -> TransferCandidate:
    return TransferCandidate("r", (TransferPart(FlowId(TransferFlow.LOAD), num_bytes),))


def test_adaptive_window_holds_one_candidate_before_any_measurement():
    """An unmeasured window is one candidate, never the whole tier."""
    policy = AdaptivePacingPolicy(cpu_capacity_bytes=64)
    assert policy.window_bytes() is None

    book = ReservationBook()
    assert isinstance(policy.admit(_candidate(10), book), Admit)
    assert policy.window_bytes() == 10


def test_adaptive_window_tracks_demand_inside_the_cap():
    now = [0.0]
    policy = AdaptivePacingPolicy(cpu_capacity_bytes=10_000, clock=lambda: now[0])
    for _ in range(20):
        now[0] += 1.0
        policy.on_step(StepSample(step_s=1.0, consumed_bytes=1000))

    window = policy.window_bytes()
    assert window is not None
    assert 1000 <= window <= 10_000
    # The lead time covers at least the measured step.
    assert policy.lead_time_s() >= 1.0


def test_adaptive_window_does_not_shrink_when_demand_is_starved():
    """Unmet bytes repeat every step a request waits, so they trim the
    quantile but must not size (and inflate) the window."""
    now = [0.0]
    policy = AdaptivePacingPolicy(clock=lambda: now[0])
    for _ in range(20):
        now[0] += 1.0
        policy.on_step(StepSample(step_s=1.0, consumed_bytes=1000))
    quiet = policy.window_bytes()
    for _ in range(20):
        now[0] += 1.0
        policy.on_step(StepSample(step_s=1.0, consumed_bytes=1000, unmet_bytes=500))
    starved = policy.window_bytes()

    assert quiet is not None and starved is not None
    assert starved >= quiet


def test_adaptive_policy_defers_a_busy_flow_past_its_window():
    policy = AdaptivePacingPolicy(cpu_capacity_bytes=64)
    # Measure a 64-byte window first; an unmeasured one holds one candidate.
    policy.on_step(StepSample(step_s=0.1, consumed_bytes=64))
    book = ReservationBook()
    book.reserve("held", FlowId(TransferFlow.LOAD), 64)

    assert isinstance(policy.admit(_candidate(1), book), Defer)
    # An idle flow admits whatever it is offered.
    assert isinstance(policy.admit(_candidate(1 << 20), ReservationBook()), Admit)


def test_adaptive_prices_a_recompute_from_the_connector_rate():
    policy = AdaptivePacingPolicy()
    assert policy.recompute_seconds(1024) is None

    policy.on_demand(
        DemandSample(
            consumed_bytes=0,
            unmet_bytes=0,
            lead_time_s=0.1,
            recompute_bytes_per_s=2048.0,
        )
    )

    assert policy.recompute_seconds(1024) == 0.5


def test_adaptive_prices_a_wait_from_the_measured_read_rate():
    now = [0.0]
    policy = AdaptivePacingPolicy(clock=lambda: now[0])
    flow = FlowId(TransferFlow.LOAD, 0)
    now[0] = 1.0
    policy.on_job_finished(
        JobSample(flow, num_bytes=1_000_000, elapsed_s=0.1, success=True)
    )
    policy.on_step(StepSample(step_s=0.05, consumed_bytes=0))
    candidate = TransferCandidate("r", (TransferPart(flow, 1_000_000),))

    eta = policy.transfer_seconds(candidate, 0)

    # 1 MB at the measured 10 MB/s, plus the lead time.
    assert eta is not None
    assert eta >= 0.1


def test_adaptive_cap_excludes_store_bytes_in_flight():
    policy = AdaptivePacingPolicy(cpu_capacity_bytes=64)
    policy.on_step(StepSample(step_s=0.1, consumed_bytes=64))
    book = ReservationBook()
    book.reserve("other", FlowId(TransferFlow.LOAD), 5)
    book.reserve("writer", FlowId(TransferFlow.STORE), 60)

    # 64 - 60 bytes of stores in flight leaves room for fewer than 5 + 1.
    assert isinstance(policy.admit(_candidate(1), book), Defer)


def test_adaptive_cascade_window_counts_held_store_bytes():
    now = [0.0]
    policy = AdaptivePacingPolicy(clock=lambda: now[0])
    flow = FlowId(TransferFlow.STORE, 0)
    now[0] = 1.0
    policy.on_job_finished(JobSample(flow, num_bytes=100, elapsed_s=1.0, success=True))
    policy.on_step(StepSample(step_s=0.1, consumed_bytes=0))
    book = ReservationBook()
    book.reserve("writer", flow, 500)

    candidate = TransferCandidate("r", (TransferPart(flow, 100),))

    # Window is 100 B/s x 1 s + 100 B; 500 B already held exceeds it.
    assert isinstance(policy.admit(candidate, book), Defer)


def test_adaptive_floor_overrides_a_refused_cascade():
    now = [0.0]
    policy = AdaptivePacingPolicy(cascade_share=0.5, clock=lambda: now[0])
    store = FlowId(TransferFlow.STORE, 0)
    for _ in range(20):
        now[0] += 1.0
        policy.on_step(StepSample(step_s=1.0, consumed_bytes=1000))
    # Capacity 10 kB/s, but only 1 kB written inside the lead: below the floor.
    policy.on_job_finished(
        JobSample(store, num_bytes=1_000, elapsed_s=0.1, success=True)
    )
    refused = TransferCandidate(
        "r", (TransferPart(store, 100),), refused=frozenset({store})
    )

    assert isinstance(policy.admit(refused, ReservationBook()), Admit)


def test_adaptive_honors_a_refusal_without_a_measurement():
    policy = AdaptivePacingPolicy(cascade_share=0.5)
    store = FlowId(TransferFlow.STORE, 0)
    refused = TransferCandidate(
        "r", (TransferPart(store, 100),), refused=frozenset({store})
    )

    assert isinstance(policy.admit(refused, ReservationBook()), Skip)


def test_adaptive_policy_measures_tier_capacity():
    now = [0.0]
    policy = AdaptivePacingPolicy(clock=lambda: now[0])
    flow = FlowId(TransferFlow.STORE, 0)

    now[0] = 1.0
    policy.on_job_finished(
        JobSample(flow, num_bytes=2_000, elapsed_s=1.0, success=True)
    )
    now[0] = 2.5
    policy.on_job_finished(
        JobSample(flow, num_bytes=1_000, elapsed_s=0.5, success=True)
    )

    # 3000 bytes over the 1.5 s the tier had work in flight.
    assert policy.tier_capacity_bytes_s(0) == 2_000.0
    assert policy.tier_capacity_bytes_s(1) is None
