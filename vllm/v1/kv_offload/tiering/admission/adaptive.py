# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive admission policy.

Each window is a high quantile of the bytes consumed over its flow's lead
time: `W1 = quantile_q(consumption over H1)` for promotions and `W2 =
quantile_q(consumption over H2)` for loads, with `H1 = L1 + L2 + S` and
`H2 = L2 + S`. `L1` and `L2` are the promotion and load service latencies, `S`
the step duration, and one more step is added when async scheduling plans
ahead. The quantile level `q` is trimmed by feedback: starved steps push it up,
idle slack lets it down. Until every estimate warms up the policy is unbounded.
Cascades keep their tier's backpressure detector.

The policy also measures each tier's combined read and write capacity,
`X_tier`, as a windowed maximum of the throughput observed in a step where
both directions completed transfers. With a `cascade_share` set, cascades are
admitted while a tier's write rate stays below
`max(w*X_tier, X_tier - read rate)`, so the share never starves; above that the
tier's detector decides.

Selected by `adaptive_pacing` in kv_connector_extra_config, an empty mapping
or `{"cascade_share": <fraction>}`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.admission import backpressure
from vllm.v1.kv_offload.tiering.admission.backpressure import TierBackpressure
from vllm.v1.kv_offload.tiering.admission.base import (
    Admission,
    Admit,
    Defer,
    JobSample,
    MetricSink,
    StepSample,
    TierPolicyConfig,
    TransferAdmissionPolicy,
    TransferCandidate,
)
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

CONFIG_KEY = "adaptive_pacing"
CASCADE_SHARE_KEY = "cascade_share"

# Latencies, the step time and consumption use a high quantile, so one stall
# cannot deflate them the way an average would.
_HIGH_QUANTILE = 0.9
# The window quantile level and the trim feedback applies to it. Starvation
# shows up about one lead time after the decision, so the trim is slow.
_QUANTILE_START = 0.9
_QUANTILE_MIN = 0.5
_QUANTILE_MAX = 0.99
_QUANTILE_STEP = 0.01
# Demand above the achieved load rate by this ratio marks a starved step.
_STARVED_RATIO = 1.1

_MICRO = 1_000_000


class _SlidingQuantile:
    """A high quantile of samples over a sliding window, in bit-length buckets.

    A sample's bucket is its highest set bit, so the reported quantile is the
    top of a bucket and never underestimates. Counts are kept in a fixed small
    array; expiry is amortized O(1).
    """

    def __init__(self) -> None:
        self._counts: list[int] = []
        self._entries: deque[tuple[float, int]] = deque()

    def add(self, at: float, value: int) -> None:
        bucket = max(0, int(value).bit_length())
        if bucket >= len(self._counts):
            self._counts.extend([0] * (bucket + 1 - len(self._counts)))
        self._counts[bucket] += 1
        self._entries.append((at, bucket))

    def expire(self, before: float) -> None:
        while self._entries and self._entries[0][0] < before:
            _, bucket = self._entries.popleft()
            self._counts[bucket] -= 1

    @property
    def samples(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._counts.clear()
        self._entries.clear()

    def quantile(self, level: float) -> int | None:
        if not self._entries:
            return None
        target = math.ceil(level * len(self._entries))
        seen = 0
        for bucket, count in enumerate(self._counts):
            seen += count
            if seen >= target:
                return (1 << bucket) - 1
        return None


class _SlidingMax:
    """A monotonic deque keeping the maximum over a sliding time window."""

    def __init__(self) -> None:
        self._entries: deque[tuple[float, float]] = deque()

    def add(self, at: float, value: float) -> None:
        while self._entries and self._entries[-1][1] <= value:
            self._entries.pop()
        self._entries.append((at, value))

    def value(self, at: float, window_s: float) -> float | None:
        while self._entries and self._entries[0][0] < at - window_s:
            self._entries.popleft()
        return self._entries[0][1] if self._entries else None

    def clear(self) -> None:
        self._entries.clear()


class AdaptivePacingPolicy(TransferAdmissionPolicy):
    """Set the windows from measured consumption quantiles over each lead time."""

    config_keys = (CONFIG_KEY,)

    def __init__(
        self,
        tier_backpressure: TierBackpressure,
        cascade_share: float | None = None,
    ) -> None:
        self._backpressure = tier_backpressure
        # The guaranteed fraction of a tier's capacity for cascades; None
        # leaves cascade admission to the detector alone.
        self._cascade_share = cascade_share
        self._step_s = _SlidingQuantile()
        self._promotion_latency = _SlidingQuantile()
        self._load_latency = _SlidingQuantile()
        self._consumption: dict[TransferFlow, _SlidingQuantile] = {
            TransferFlow.PROMOTE: _SlidingQuantile(),
            TransferFlow.LOAD: _SlidingQuantile(),
        }
        # Per-step consumption, cumulative in time; the trailing sum over a
        # lead time is one sample of a window's quantile.
        self._step_consumption: deque[tuple[float, int]] = deque()
        # Step-boundary time, accumulated from the step durations so the
        # estimator is deterministic from its inputs.
        self._now = 0.0
        self._async_scheduling = False
        # The last measured (H1, H2), so a tier's capacity still expires while
        # no transfer has completed for a lead time.
        self._last_lead: tuple[float, float] | None = None
        self._quantile = _QUANTILE_START
        self._load_bytes_since_step = 0
        # X_tier: combined read and write capacity, once both directions have
        # transferred within a step.
        self._tier_capacity: dict[int, _SlidingMax] = {}
        self._tier_read_bytes: dict[int, int] = {}
        self._tier_write_bytes: dict[int, int] = {}
        # Each tier's rates over the last step.
        self._tier_read_bytes_per_s: dict[int, float] = {}
        self._tier_write_bytes_per_s: dict[int, float] = {}

    @classmethod
    @override
    def from_config(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig],
    ) -> AdaptivePacingPolicy:
        value = extra_config[CONFIG_KEY]
        if not isinstance(value, Mapping):
            raise ValueError(f"{CONFIG_KEY} must be a mapping")
        unsupported = set(value) - {CASCADE_SHARE_KEY}
        if unsupported:
            raise ValueError(
                f"{CONFIG_KEY} does not support {sorted(unsupported)}; "
                f"the supported setting is {CASCADE_SHARE_KEY!r}"
            )
        share = value.get(CASCADE_SHARE_KEY)
        if share is not None and not 0.0 <= float(share) <= 1.0:
            raise ValueError(
                f"{CASCADE_SHARE_KEY} must be a fraction between 0 and 1, got {share}"
            )
        return cls(
            TierBackpressure.from_tiers(extra_config, tiers),
            None if share is None else float(share),
        )

    def tier_capacity_bytes_per_s(self, tier: int) -> float | None:
        """X_tier: the tier's measured combined read and write capacity."""
        history = self._tier_capacity.get(tier)
        if history is None:
            return None
        window_s = self._last_lead[0] if self._last_lead is not None else math.inf
        return history.value(self._now, window_s)

    def _lead_times(self) -> tuple[float, float] | None:
        """(H1, H2) once the latencies and the step time have warmed up."""
        step = self._step_s.quantile(_HIGH_QUANTILE)
        promotion = self._promotion_latency.quantile(_HIGH_QUANTILE)
        load = self._load_latency.quantile(_HIGH_QUANTILE)
        if step is None or promotion is None or load is None:
            return None
        step_s = step / _MICRO
        if self._async_scheduling:
            # The scheduler plans one step ahead.
            step_s += step / _MICRO
        return (
            promotion / _MICRO + load / _MICRO + step_s,
            load / _MICRO + step_s,
        )

    def _consumption_over(self, horizon_s: float) -> int:
        """Bytes consumed in the last `horizon_s`, at this step boundary."""
        boundary = self._now - horizon_s
        total = 0
        for at, num_bytes in reversed(self._step_consumption):
            if at <= boundary:
                break
            total += num_bytes
        return total

    @property
    def _ready(self) -> bool:
        return self._lead_times() is not None and all(
            history.samples for history in self._consumption.values()
        )

    @override
    def on_job_finished(self, sample: JobSample) -> None:
        flow = sample.flow_id.flow
        tier = sample.flow_id.tier
        if sample.success and sample.num_bytes > 0 and tier is not None:
            if flow is TransferFlow.PROMOTE:
                self._tier_read_bytes[tier] = (
                    self._tier_read_bytes.get(tier, 0) + sample.num_bytes
                )
            elif flow is TransferFlow.CASCADE:
                self._tier_write_bytes[tier] = (
                    self._tier_write_bytes.get(tier, 0) + sample.num_bytes
                )
        if flow is TransferFlow.CASCADE:
            self._backpressure.on_job_finished(sample)
            return
        if sample.elapsed_s <= 0 or sample.num_bytes <= 0:
            return
        if flow is TransferFlow.PROMOTE:
            self._promotion_latency.add(self._now, int(sample.elapsed_s * _MICRO))
        elif flow is TransferFlow.LOAD:
            self._load_latency.add(self._now, int(sample.elapsed_s * _MICRO))
            self._load_bytes_since_step += sample.num_bytes

    @override
    def on_step(self, sample: StepSample) -> None:
        if sample.step_s <= 0:
            return
        self._now += sample.step_s
        self._async_scheduling = sample.async_scheduling
        self._step_s.add(self._now, int(sample.step_s * _MICRO))

        consumed = self._load_bytes_since_step
        # Demand the GPU was starved of still counts as consumption: it will
        # be consumed as soon as the window feeds it.
        self._step_consumption.append((self._now, max(consumed, sample.demand_bytes)))
        self._load_bytes_since_step = 0

        lead = self._lead_times()
        if lead is not None:
            self._last_lead = lead
            h1, h2 = lead
            window = max(h1, h2)
            expired_before = self._now - window
            self._step_s.expire(expired_before)
            self._promotion_latency.expire(expired_before)
            self._load_latency.expire(expired_before)
            self._consumption[TransferFlow.PROMOTE].expire(expired_before)
            self._consumption[TransferFlow.LOAD].expire(expired_before)
            while (
                self._step_consumption
                and self._step_consumption[0][0] <= expired_before
            ):
                self._step_consumption.popleft()
            self._consumption[TransferFlow.PROMOTE].add(
                self._now, self._consumption_over(h1)
            )
            self._consumption[TransferFlow.LOAD].add(
                self._now, self._consumption_over(h2)
            )

            demand_rate = sample.demand_bytes / sample.step_s
            achieved_rate = consumed / sample.step_s
            if demand_rate > achieved_rate * _STARVED_RATIO:
                self._quantile = min(_QUANTILE_MAX, self._quantile + _QUANTILE_STEP)
            else:
                self._quantile = max(_QUANTILE_MIN, self._quantile - _QUANTILE_STEP / 4)

        tiers = (
            self._tier_read_bytes.keys()
            | self._tier_write_bytes.keys()
            | self._tier_read_bytes_per_s.keys()
            | self._tier_write_bytes_per_s.keys()
        )
        for tier in tiers:
            read = self._tier_read_bytes.get(tier, 0)
            write = self._tier_write_bytes.get(tier, 0)
            self._tier_read_bytes_per_s[tier] = read / sample.step_s
            self._tier_write_bytes_per_s[tier] = write / sample.step_s
            if read and write:
                history = self._tier_capacity.setdefault(tier, _SlidingMax())
                history.add(self._now, (read + write) / sample.step_s)
        self._tier_read_bytes.clear()
        self._tier_write_bytes.clear()

    @override
    def window_bytes(self, flow: TransferFlow) -> int | None:
        if flow not in self._consumption or not self._ready:
            return None
        return self._consumption[flow].quantile(self._quantile)

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        flow_bytes: dict[TransferFlow, int] = {}
        for part in candidate.parts:
            flow = part.flow_id.flow
            if flow is TransferFlow.CASCADE:
                if self._cascade_below_share(part.flow_id.tier):
                    continue
                admission = self._backpressure.admit(part.flow_id, part.num_bytes)
                if not isinstance(admission, Admit):
                    return admission
            else:
                flow_bytes[flow] = flow_bytes.get(flow, 0) + part.num_bytes
        for flow, num_bytes in flow_bytes.items():
            window = self.window_bytes(flow)
            held = book.total_bytes(flow)
            # An idle flow admits what fits capacity; the soft window never
            # turns a whole hit into recompute.
            if window is None or held == 0 or held + num_bytes <= window:
                continue
            return Defer()
        return Admit()

    def _cascade_below_share(self, tier: int | None) -> bool:
        """Whether the floor admits a cascade on `tier` without the detector.

        The floor is the larger of the guaranteed share and the bandwidth the
        promotions leave unused, and it overrides backpressure below it.
        """
        if self._cascade_share is None or tier is None:
            return False
        capacity = self.tier_capacity_bytes_per_s(tier)
        if capacity is None:
            return False
        write_rate = self._tier_write_bytes_per_s.get(tier, 0.0)
        read_rate = self._tier_read_bytes_per_s.get(tier, 0.0)
        return write_rate < max(self._cascade_share * capacity, capacity - read_rate)

    @classmethod
    @override
    def metric_definitions(cls) -> Mapping[str, OffloadingMetricMetadata]:
        return backpressure.metric_definitions()

    @override
    def record_metrics(
        self, sink: MetricSink, tier_label: Callable[[int], tuple[str, ...]]
    ) -> None:
        self._backpressure.record_metrics(sink, tier_label)

    @override
    def reset(self) -> None:
        self._backpressure.reset()
        self._step_s.clear()
        self._promotion_latency.clear()
        self._load_latency.clear()
        for history in self._consumption.values():
            history.clear()
        self._step_consumption.clear()
        self._now = 0.0
        self._last_lead = None
        self._load_bytes_since_step = 0
        self._quantile = _QUANTILE_START
        for history in self._tier_capacity.values():
            history.clear()
        self._tier_read_bytes.clear()
        self._tier_write_bytes.clear()
        self._tier_read_bytes_per_s.clear()
        self._tier_write_bytes_per_s.clear()
