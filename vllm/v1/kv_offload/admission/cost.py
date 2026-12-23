# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost-based routing: load a hit or recompute it, by measured price."""

import time
from collections import deque
from collections.abc import Callable

from typing_extensions import override

from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    DemandSample,
    JobSample,
    ReservationView,
    Skip,
    StepSample,
    TransferAdmissionPolicy,
    TransferCandidate,
    TransferFlow,
)
from vllm.v1.kv_offload.admission.estimators import (
    SlidingQuantile,
    aggregate_rate,
)

# Estimator windows keep at least this many samples.
_MIN_SAMPLES = 20


class CostRoutingPolicy(TransferAdmissionPolicy):
    """Route each hit by price: load it when its ETA beats recomputing.

    ETA = (bytes ahead + own) / X_t + L_t, priced against the recompute time
    of the hit. A skip also needs the tier busy: admitted LOAD bytes on it at
    least X_t * L_t. Otherwise the hit is admitted, and the mechanism deadline
    bounds its wait; with no measurement the policy admits (fails closed).
    """

    def __init__(
        self,
        cascade_share: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cascade_share is not None and not 0.0 <= cascade_share <= 1.0:
            raise ValueError(
                f"cascade_share must be a fraction between 0 and 1, got {cascade_share}"
            )
        self._cascade_share = cascade_share
        self._clock = clock
        self._recompute_bytes_per_s = 0.0
        # Per-tier completed transfers: (completion, bytes, service).
        self._read_samples: dict[int, deque[tuple[float, int, float]]] = {}
        self._write_samples: dict[int, deque[tuple[float, int, float]]] = {}
        # One request's first job submitted to its last key landed.
        self._latency = SlidingQuantile()

    @override
    def lead_time_s(self) -> float:
        return (
            self._latency.quantile(self._clock(), self._window_s(), 0.5, _MIN_SAMPLES)
            or 0.0
        )

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        load_bytes = 0
        store_bytes = 0
        for part in candidate.parts:
            flow = part.flow_id.flow
            if flow is TransferFlow.STORE and part.flow_id in candidate.refused:
                # The guaranteed share overrides backpressure below it.
                if not self._cascade_below_share(part.flow_id.tier):
                    return Skip()
            elif flow is TransferFlow.LOAD:
                load_bytes += part.num_bytes
            else:
                store_bytes += part.num_bytes
        if store_bytes or not load_bytes:
            # A cascade's backlog bound is the mechanism's; the policy only
            # overrides backpressure inside it.
            return Admit()
        eta = self.transfer_seconds(candidate, candidate.bytes_ahead)
        price = self.recompute_seconds(load_bytes)
        if eta is None or price is None or eta <= price:
            return Admit()
        if self._busy(candidate, book):
            return Skip()
        # An idle tier must not be left idle; the deadline bounds the wait.
        return Admit()

    @override
    def transfer_seconds(
        self, candidate: TransferCandidate, bytes_ahead: int
    ) -> float | None:
        """The slowest ETA among the candidate's load tiers, if measured."""
        worst: float | None = None
        for part in candidate.parts:
            if part.flow_id.flow is not TransferFlow.LOAD:
                continue
            tier = part.flow_id.tier
            rate = self._read_bytes_s(tier)
            latency = self._latency_s(tier)
            if rate is None or latency is None:
                return None
            eta = (bytes_ahead + part.num_bytes) / rate + latency
            worst = eta if worst is None else max(worst, eta)
        return worst

    @override
    def recompute_seconds(self, num_bytes: int) -> float | None:
        if not self._recompute_bytes_per_s:
            return None
        return num_bytes / self._recompute_bytes_per_s

    def _busy(self, candidate: TransferCandidate, book: ReservationView) -> bool:
        """Whether admitted promotions keep the candidate's tiers busy."""
        for part in candidate.parts:
            if part.flow_id.flow is not TransferFlow.LOAD:
                continue
            tier = part.flow_id.tier
            rate = self._read_bytes_s(tier)
            latency = self._latency_s(tier)
            if rate is None or latency is None:
                return False
            if tier is None:
                held = book.flow_bytes(TransferFlow.LOAD)
            else:
                held = book.total_bytes(part.flow_id)
            if held < rate * latency:
                return False
        return True

    def _read_bytes_s(self, tier: int | None) -> float | None:
        if tier is None:
            rates = [
                rate
                for samples in self._read_samples.values()
                if (rate := aggregate_rate(samples)) is not None
            ]
            return min(rates) if rates else None
        return aggregate_rate(self._read_samples.get(tier))

    def _latency_s(self, tier: int | None) -> float | None:
        del tier
        return self._latency.quantile(
            self._clock(), self._window_s(), 0.5, _MIN_SAMPLES
        )

    def _window_s(self) -> float:
        return 30.0

    def _write_bytes_s(self, tier: int | None) -> float | None:
        if tier is None:
            return None
        return aggregate_rate(self._write_samples.get(tier))

    def _rate(self, samples: deque[tuple[float, int, float]] | None) -> float:
        return aggregate_rate(samples) or 0.0

    def _cascade_below_share(self, tier: int | None) -> bool:
        """Whether the floor admits a cascade on `tier` without its detector.

        The floor is the larger of the guaranteed share and the bandwidth the
        promotions leave unused, and it overrides backpressure below it.
        """
        if self._cascade_share is None or tier is None:
            return False
        capacity = self._write_bytes_s(tier)
        if capacity is None:
            return False
        write_rate = self._rate(self._write_samples.get(tier))
        read_rate = self._rate(self._read_samples.get(tier))
        return write_rate < max(self._cascade_share * capacity, capacity - read_rate)

    @override
    def on_job_finished(self, sample: JobSample) -> None:
        now = self._clock()
        if sample.elapsed_s <= 0:
            return
        tier = sample.flow_id.tier
        if tier is None:
            return
        if sample.flow_id.flow is TransferFlow.STORE:
            if sample.success and sample.num_bytes:
                samples = self._write_samples.setdefault(tier, deque())
                samples.append((now, sample.num_bytes, sample.elapsed_s))
                self._prune(samples, now)
            return
        if not sample.success:
            return
        if sample.plan_span:
            self._latency.add(now, sample.elapsed_s)
        if sample.num_bytes:
            samples = self._read_samples.setdefault(tier, deque())
            samples.append((now, sample.num_bytes, sample.elapsed_s))
            self._prune(samples, now)

    def _prune(self, samples: deque[tuple[float, int, float]], now: float) -> None:
        cutoff = now - self._window_s()
        while len(samples) > _MIN_SAMPLES and samples[0][0] < cutoff:
            samples.popleft()

    @override
    def on_step(self, sample: StepSample) -> None:
        return

    @override
    def on_demand(self, sample: DemandSample) -> None:
        self._recompute_bytes_per_s = sample.recompute_bytes_per_s

    def tier_capacity_bytes_s(self, tier: int) -> float | None:
        """The tier's measured write capacity in bytes per second, if seen."""
        return self._write_bytes_s(tier)

    def tier_latency_s(self, tier: int | None = None) -> float | None:
        return self._latency_s(tier)


__all__ = ["CostRoutingPolicy"]
