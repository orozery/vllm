# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.admission.base import (
    Admit,
    DemandSample,
    FlowId,
    JobSample,
    Skip,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook
from vllm.v1.kv_offload.admission.cost import CostRoutingPolicy


def _load_candidate(num_bytes: int, ahead: int = 0) -> TransferCandidate:
    return TransferCandidate(
        "r",
        (TransferPart(FlowId(TransferFlow.LOAD, 0), num_bytes),),
        bytes_ahead=ahead,
    )


def _measured_policy(
    clock, read_bytes: int = 1000, read_s: float = 10.0, price_bytes_s: float = 1e9
) -> CostRoutingPolicy:
    """A policy that has seen one completed plan on tier 0."""
    policy = CostRoutingPolicy(clock=clock)
    policy.on_job_finished(
        JobSample(
            FlowId(TransferFlow.LOAD, 0),
            read_bytes,
            read_s,
            success=True,
            plan_span=True,
        )
    )
    policy.on_demand(
        DemandSample(
            consumed_bytes=0,
            unmet_bytes=0,
            lead_time_s=0.0,
            recompute_bytes_per_s=price_bytes_s,
        )
    )
    return policy


def test_cost_skips_a_slow_load_on_a_busy_tier():
    now = [1.0]
    policy = _measured_policy(lambda: now[0])
    book = ReservationBook()
    # X*L = 100 B/s * 10 s = 1000 B, so one admitted kilobyte keeps it busy.
    book.reserve("other", FlowId(TransferFlow.LOAD, 0), 1000)

    assert isinstance(policy.admit(_load_candidate(1000), book), Skip)


def test_cost_admits_while_the_tier_is_idle():
    now = [1.0]
    policy = _measured_policy(lambda: now[0])

    # ETA is above the price, but an idle tier must not stay idle.
    assert isinstance(policy.admit(_load_candidate(1000), ReservationBook()), Admit)


def test_cost_admits_without_measurements():
    policy = CostRoutingPolicy()
    book = ReservationBook()
    book.reserve("other", FlowId(TransferFlow.LOAD, 0), 1000)

    assert isinstance(policy.admit(_load_candidate(1000), book), Admit)


def test_cost_loads_when_the_eta_is_cheaper():
    now = [1.0]
    policy = _measured_policy(lambda: now[0], price_bytes_s=1.0)
    book = ReservationBook()
    book.reserve("other", FlowId(TransferFlow.LOAD, 0), 1000)

    # A 1 kB hit at 1 B/s recompute would take 1000 s; the load is 20 s.
    assert isinstance(policy.admit(_load_candidate(1000), book), Admit)


def test_cost_prices_a_wait_from_bytes_ahead():
    now = [1.0]
    policy = _measured_policy(lambda: now[0])
    candidate = _load_candidate(1000, ahead=1000)

    eta = policy.transfer_seconds(candidate, candidate.bytes_ahead)

    # (1000 ahead + 1000 own) at 100 B/s, plus the 10 s latency.
    assert eta is not None
    assert eta >= 30.0


def test_cost_prices_a_recompute_from_the_connector_rate():
    policy = CostRoutingPolicy()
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


def test_cost_measures_tier_capacity_as_busy_time():
    now = [0.0]
    policy = CostRoutingPolicy(clock=lambda: now[0])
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


def test_cost_honors_a_refused_cascade_without_a_share():
    policy = CostRoutingPolicy()
    store = FlowId(TransferFlow.STORE, 0)
    refused = TransferCandidate(
        "r", (TransferPart(store, 100),), refused=frozenset({store})
    )

    assert isinstance(policy.admit(refused, ReservationBook()), Skip)


def test_cost_share_floor_overrides_a_refused_cascade():
    now = [0.0]
    policy = CostRoutingPolicy(cascade_share=0.5, clock=lambda: now[0])
    store = FlowId(TransferFlow.STORE, 0)
    now[0] = 1.0
    policy.on_job_finished(
        JobSample(store, num_bytes=1_000, elapsed_s=1.0, success=True)
    )
    refused = TransferCandidate(
        "r", (TransferPart(store, 100),), refused=frozenset({store})
    )

    # Write rate 1000 B/s sits above half of the measured capacity.
    assert isinstance(policy.admit(refused, ReservationBook()), Admit)
