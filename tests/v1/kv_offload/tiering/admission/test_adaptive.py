# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.tiering.admission.adaptive import AdaptivePacingPolicy
from vllm.v1.kv_offload.tiering.admission.backpressure import TierBackpressure
from vllm.v1.kv_offload.tiering.admission.base import (
    Admit,
    Defer,
    FlowId,
    JobSample,
    Skip,
    StepSample,
    TransferCandidate,
    TransferPart,
)
from vllm.v1.kv_offload.tiering.admission.factory import (
    TransferAdmissionPolicyFactory,
)
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

_WARMUP_SAMPLES = 3


class _Detector:
    def __init__(self, allow: bool) -> None:
        self.allow = allow
        self.stats: dict[str, float] = {}

    def should_store(self, num_blocks: int) -> bool:
        return self.allow

    def is_under_pressure(self) -> bool:
        return False

    def update(self, elapsed_s: float, num_bytes: int) -> None:
        pass

    def on_store_failed(self) -> None:
        pass

    def reset(self) -> None:
        pass


def _tier_policy(allow: bool, cascade_share: float | None) -> AdaptivePacingPolicy:
    backpressure = TierBackpressure({0: _Detector(allow)}, {0: 16}, {0: "tier"})
    return AdaptivePacingPolicy(backpressure, cascade_share)


def _cascade_candidate(num_bytes: int) -> TransferCandidate:
    return TransferCandidate(
        "r", (TransferPart(FlowId(TransferFlow.CASCADE, 0), num_bytes),)
    )


def _seed_tier_rates(
    policy: AdaptivePacingPolicy,
    read_bytes: int,
    write_bytes: int,
    step_s: float,
) -> None:
    """Give the tier an X_tier and last-step read and write rates."""
    policy.on_job_finished(
        JobSample(FlowId(TransferFlow.PROMOTE, 0), read_bytes, step_s / 2, True)
    )
    policy.on_job_finished(
        JobSample(FlowId(TransferFlow.CASCADE, 0), write_bytes, step_s / 2, True)
    )
    policy.on_step(StepSample(demand_bytes=0, step_s=step_s))


def _policy() -> AdaptivePacingPolicy:
    return AdaptivePacingPolicy(TierBackpressure())


def _candidate(num_bytes: int, flow: TransferFlow = TransferFlow.PROMOTE):
    return TransferCandidate("r", (TransferPart(FlowId(flow), num_bytes),))


def _feed_latencies(policy: AdaptivePacingPolicy) -> None:
    for _ in range(_WARMUP_SAMPLES):
        policy.on_job_finished(JobSample(FlowId(TransferFlow.PROMOTE), 1000, 0.1, True))
        policy.on_job_finished(JobSample(FlowId(TransferFlow.LOAD), 400, 0.2, True))


def _warm(policy: AdaptivePacingPolicy) -> None:
    """Steady workload: 0.1s promotions, 0.2s loads, 0.5s steps at demand."""
    for _ in range(_WARMUP_SAMPLES):
        _feed_latencies(policy)
        policy.on_step(StepSample(demand_bytes=800, step_s=0.5))


def test_policy_is_unbounded_until_every_estimate_warms_up():
    policy = _policy()

    assert policy.window_bytes(TransferFlow.PROMOTE) is None
    assert policy.window_bytes(TransferFlow.LOAD) is None
    assert isinstance(policy.admit(_candidate(1 << 40), ReservationBook()), Admit)

    # One step supplies S and the first consumption sample.
    _feed_latencies(policy)
    policy.on_step(StepSample(demand_bytes=800, step_s=0.5))
    assert policy.window_bytes(TransferFlow.PROMOTE) is not None


def test_windows_are_consumption_quantiles_once_warm():
    policy = _policy()
    _warm(policy)

    promote = policy.window_bytes(TransferFlow.PROMOTE)
    load = policy.window_bytes(TransferFlow.LOAD)
    assert promote is not None and promote >= 800
    assert load is not None and load >= 800


def test_a_consumption_burst_raises_the_window():
    policy = _policy()
    _warm(policy)
    before = policy.window_bytes(TransferFlow.PROMOTE)
    assert before is not None

    # One step frees several slots at once.
    _feed_latencies(policy)
    policy.on_step(StepSample(demand_bytes=8000, step_s=0.5))

    assert policy.window_bytes(TransferFlow.PROMOTE) > before


def test_starved_steps_trim_the_quantile_up():
    policy = _policy()
    _feed_latencies(policy)
    before = policy._quantile
    for _ in range(3):
        # Demand far above the completed loads.
        policy.on_job_finished(JobSample(FlowId(TransferFlow.PROMOTE), 1000, 0.1, True))
        policy.on_job_finished(JobSample(FlowId(TransferFlow.LOAD), 400, 0.2, True))
        policy.on_step(StepSample(demand_bytes=8000, step_s=0.5))

    assert policy._quantile > before


def test_slack_steps_trim_the_quantile_down():
    policy = _policy()
    _feed_latencies(policy)
    before = policy._quantile
    for _ in range(4):
        _feed_latencies(policy)
        policy.on_job_finished(JobSample(FlowId(TransferFlow.LOAD), 800, 0.1, True))
        policy.on_step(StepSample(demand_bytes=800, step_s=0.5))

    assert policy._quantile < before


def test_lead_time_includes_a_step_and_async_adds_one():
    policy = _policy()
    _warm(policy)
    sync = policy._lead_times()
    assert sync is not None

    policy.on_step(StepSample(demand_bytes=0, step_s=0.5, async_scheduling=True))
    asynchronous = policy._lead_times()
    assert asynchronous is not None
    assert asynchronous[1] > sync[1]


def test_an_idle_flow_admits_a_hit_larger_than_the_window():
    policy = _policy()
    _warm(policy)
    window = policy.window_bytes(TransferFlow.PROMOTE)
    assert window is not None
    candidate = _candidate(window + 1)

    assert isinstance(policy.admit(candidate, ReservationBook()), Admit)

    book = ReservationBook()
    book.reserve("other", TransferFlow.PROMOTE, window)
    assert isinstance(policy.admit(candidate, book), Defer)


def test_tier_capacity_is_the_max_and_expires():
    policy = _policy()
    _feed_latencies(policy)
    assert policy.tier_capacity_bytes_per_s(0) is None

    # Reads alone do not measure the tier's combined capacity.
    policy.on_job_finished(JobSample(FlowId(TransferFlow.PROMOTE, 0), 1000, 0.5, True))
    policy.on_step(StepSample(demand_bytes=0, step_s=0.5))
    assert policy.tier_capacity_bytes_per_s(0) is None

    policy.on_job_finished(JobSample(FlowId(TransferFlow.PROMOTE, 0), 1000, 0.5, True))
    policy.on_job_finished(JobSample(FlowId(TransferFlow.CASCADE, 0), 3000, 0.5, True))
    policy.on_step(StepSample(demand_bytes=0, step_s=0.5))
    assert policy.tier_capacity_bytes_per_s(0) == pytest.approx(8000.0)

    # A slower step does not lower the max filter.
    policy.on_job_finished(JobSample(FlowId(TransferFlow.PROMOTE, 0), 100, 0.5, True))
    policy.on_job_finished(JobSample(FlowId(TransferFlow.CASCADE, 0), 100, 0.5, True))
    policy.on_step(StepSample(demand_bytes=0, step_s=0.5))
    assert policy.tier_capacity_bytes_per_s(0) == pytest.approx(8000.0)

    # It expires once the lead-time window passes without fresh samples.
    for _ in range(4):
        _feed_latencies(policy)
        policy.on_step(StepSample(demand_bytes=0, step_s=0.5))
    assert policy.tier_capacity_bytes_per_s(0) is None


def test_policy_is_selected_by_an_empty_config_mapping():
    policy = TransferAdmissionPolicyFactory.create_policy({"adaptive_pacing": {}})

    assert isinstance(policy, AdaptivePacingPolicy)
    assert "adaptive_pacing" in TransferAdmissionPolicyFactory.extra_config_keys()


def test_adaptive_is_selected_over_a_backpressure_config():
    policy = TransferAdmissionPolicyFactory.create_policy(
        {
            "adaptive_pacing": {},
            "backpressure": {"backpressure_cls": "EMABackpressureDetector"},
        }
    )

    assert isinstance(policy, AdaptivePacingPolicy)


def test_policy_rejects_unknown_settings():
    with pytest.raises(ValueError, match="does not support"):
        TransferAdmissionPolicyFactory.create_policy(
            {"adaptive_pacing": {"margin": 2.0}}
        )


def test_cascade_share_must_be_a_fraction():
    with pytest.raises(ValueError, match="between 0 and 1"):
        TransferAdmissionPolicyFactory.create_policy(
            {"adaptive_pacing": {"cascade_share": 1.5}}
        )


def test_cascade_share_is_read_from_the_config():
    policy = TransferAdmissionPolicyFactory.create_policy(
        {"adaptive_pacing": {"cascade_share": 0.25}}
    )

    assert isinstance(policy, AdaptivePacingPolicy)
    assert policy._cascade_share == 0.25


def test_the_floor_needs_a_measured_capacity():
    policy = _tier_policy(allow=False, cascade_share=1.0)

    # Without X_tier the detector decides, as before.
    assert isinstance(policy.admit(_cascade_candidate(16), ReservationBook()), Skip)


def test_share_floor_admits_a_cascade_the_detector_refuses():
    policy = _tier_policy(allow=False, cascade_share=1.0)
    _seed_tier_rates(policy, read_bytes=1000, write_bytes=3000, step_s=2.0)

    # X_tier is 2000 B/s and the write rate 1500 B/s: the floor overrides
    # backpressure.
    assert isinstance(policy.admit(_cascade_candidate(16), ReservationBook()), Admit)


def test_above_the_floor_the_detector_decides():
    policy = _tier_policy(allow=False, cascade_share=0.1)
    _seed_tier_rates(policy, read_bytes=1000, write_bytes=3000, step_s=2.0)

    # The floor is max(200, 2000 - 500) = 1500 B/s and the write rate is 1500.
    assert isinstance(policy.admit(_cascade_candidate(16), ReservationBook()), Skip)


def test_cascades_use_bandwidth_the_promotions_leave_unused():
    policy = _tier_policy(allow=False, cascade_share=0.1)
    _seed_tier_rates(policy, read_bytes=1900, write_bytes=100, step_s=1.0)

    # The floor is max(200, 2000 - 1900) = 200 B/s and the write rate is 100.
    assert isinstance(policy.admit(_cascade_candidate(16), ReservationBook()), Admit)
