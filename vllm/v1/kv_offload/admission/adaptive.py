# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive pacing: windows measured from demand and latency."""

import time
from collections import deque
from collections.abc import Callable

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    Defer,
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
    ConsumptionWindow,
    SlidingMax,
    SlidingQuantile,
)

# `q` starts high and is trimmed slowly, inside these bounds.
_Q_START = 0.9
_Q_MIN = 0.5
_Q_MAX = 0.99
_Q_STEP = 0.005
# The lead time before any latency is measured.
_LEAD_START_S = 0.001
# Quantiles keep at least this many samples regardless of the lead time.
_MIN_SAMPLES = 20

logger = init_logger(__name__)


class AdaptivePacingPolicy(TransferAdmissionPolicy):
    """Size this instance's LOAD window from measured demand and latency.

    The window is the `q`-quantile of the demand any interval of one lead
    time carried, capped by the configured hard cap. The lead time is this
    level's latency quantile plus one step (two when asynchronous scheduling
    plans ahead), plus the lead the level above reports.
    """

    def __init__(
        self,
        cpu_capacity_bytes: int | None = None,
        extra_step: bool = False,
        cascade_share: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cpu_capacity_bytes is not None and cpu_capacity_bytes <= 0:
            raise ValueError(
                f"cpu_capacity_bytes must be positive, got {cpu_capacity_bytes}"
            )
        if cascade_share is not None and not 0.0 <= cascade_share <= 1.0:
            raise ValueError(
                f"cascade_share must be a fraction between 0 and 1, got {cascade_share}"
            )
        self._cpu_capacity_bytes = cpu_capacity_bytes
        self._extra_step = extra_step
        self._cascade_share = cascade_share
        self._clock = clock
        self._q = _Q_START
        self._lead_s = _LEAD_START_S
        self._lead_from_above = 0.0
        self._recompute_bytes_per_s = 0.0
        self._window_bytes = 0.0
        # The largest recent candidate, so the window holds a whole request.
        self._candidate_bytes = SlidingMax()
        self._last_window_log = 0.0
        self._demand = ConsumptionWindow()
        self._latency = SlidingQuantile()
        self._steps = SlidingQuantile()
        # Per-transfer bytes and service time per tier; a ratio of sums
        # makes capacity robust to a small job's misleading rate.
        self._write_samples: dict[int, deque[tuple[float, int, float]]] = {}
        self._read_samples: dict[int, deque[tuple[float, int, float]]] = {}
        # Write service time per tier, for the cascade flow's own window.
        self._write_latency: dict[int, SlidingQuantile] = {}
        # Recent bytes read from and written to each tier, for the share floor.
        self._reads: dict[int, deque[tuple[float, int]]] = {}
        self._writes: dict[int, deque[tuple[float, int]]] = {}

    def window_bytes(self) -> int | None:
        """The current window, or the hard cap before any measurement."""
        if self._window_bytes:
            return int(self._window_bytes)
        # No measurement yet: hold one candidate, never the whole tier.
        candidate = self._candidate_bytes.max(self._clock(), 4 * self._lead_s, 1)
        return int(candidate) if candidate else None

    @override
    def lead_time_s(self) -> float:
        return self._lead_s

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        load_bytes = 0
        store_bytes = 0
        for part in candidate.parts:
            flow = part.flow_id.flow
            if flow is TransferFlow.STORE and part.flow_id in candidate.refused:
                # The guaranteed share, or the bandwidth the promotions leave
                # unused, overrides the tier's backpressure verdict.
                if not self._cascade_below_share(part.flow_id.tier):
                    return Skip()
            elif flow is TransferFlow.LOAD:
                load_bytes += part.num_bytes
            elif flow is TransferFlow.STORE:
                store_bytes += part.num_bytes
        if store_bytes and not load_bytes:
            return self._admit_store(candidate, book, store_bytes)
        window = self.window_bytes()
        if load_bytes:
            self._candidate_bytes.add(self._clock(), float(load_bytes))
        if not load_bytes or window is None:
            return Admit()
        if self._cpu_capacity_bytes is not None:
            # The hard cap is CPU capacity less the store bytes in flight.
            window = min(
                window,
                self._cpu_capacity_bytes - book.flow_bytes(TransferFlow.STORE),
            )
        # A request's own held bytes must not block its remaining promotions:
        # its landed data is only consumed once the whole hit is in.
        held = book.flow_bytes(TransferFlow.LOAD) - book.request_flow_bytes(
            candidate.req_id, TransferFlow.LOAD
        )
        if held and held + load_bytes > window:
            return Defer()
        return Admit()

    def _admit_store(
        self, candidate: TransferCandidate, book: ReservationView, store_bytes: int
    ) -> Admission:
        """Bound a cascade flow by its own bandwidth-delay window.

        Background writes beyond the window stay ordinary cache entries:
        unqueued, unpinned, and evictable. One job's bytes are added so a
        whole cascade can pass the window it exceeds.
        """
        flow_id = candidate.parts[0].flow_id
        tier = flow_id.tier
        if tier is None:
            return Admit()
        capacity = self.tier_capacity_bytes_s(tier)
        latency = self._write_latency.get(tier)
        service = (
            latency.quantile(
                self._clock(),
                4 * max(self._lead_s, _LEAD_START_S),
                self._q,
                _MIN_SAMPLES,
            )
            if latency
            else None
        )
        # A cascade request gains nothing from excluding its own bytes: one
        # request's batches would fill the tier by themselves.
        held = book.flow_bytes(flow_id)
        if not capacity or not service:
            # No measurement: one job in flight per tier, never unbounded.
            return Defer() if held else Admit()
        read_rate = self._rate(self._reads.get(tier))
        share = max((self._cascade_share or 0.0) * capacity, capacity - read_rate)
        window = share * service + store_bytes
        if held and held + store_bytes > window:
            return Defer()
        return Admit()

    @override
    def on_job_finished(self, sample: JobSample) -> None:
        now = self._clock()
        if sample.elapsed_s <= 0:
            return
        tier = sample.flow_id.tier
        if tier is not None and sample.success and sample.num_bytes:
            samples = (
                self._writes
                if sample.flow_id.flow is TransferFlow.STORE
                else self._reads
            )
            recent = samples.setdefault(tier, deque())
            recent.append((now, sample.num_bytes))
            while len(recent) > _MIN_SAMPLES and recent[0][0] < now - 4 * max(
                self._lead_s, _LEAD_START_S
            ):
                recent.popleft()
        if sample.flow_id.flow is TransferFlow.STORE:
            # A tier's write capacity: the maximum observed while it works.
            if tier is not None and sample.success and sample.num_bytes:
                samples = self._write_samples.setdefault(tier, deque())
                samples.append((now, sample.num_bytes, sample.elapsed_s))
                self._prune_samples(samples, now)
                latency = self._write_latency.setdefault(tier, SlidingQuantile())
                latency.add(now, sample.elapsed_s)
            return
        if sample.success:
            # The manager reports one span per plan; the connector has no
            # plans, so its per-job transfers are the latency it sees.
            if sample.plan_span or tier is None:
                self._latency.add(now, sample.elapsed_s)
            if tier is not None and sample.num_bytes:
                samples = self._read_samples.setdefault(tier, deque())
                samples.append((now, sample.num_bytes, sample.elapsed_s))
                self._prune_samples(samples, now)

    @override
    def on_step(self, sample: StepSample) -> None:
        now = self._clock()
        self._steps.add(now, sample.step_s)
        self._lead_from_above = max(0.0, sample.lead_time_s)
        self._observe(now, sample.consumed_bytes, sample.unmet_bytes)

    @override
    def on_demand(self, sample: DemandSample) -> None:
        now = self._clock()
        self._lead_from_above = max(0.0, sample.lead_time_s)
        # The connector keeps its last measured rate through idle steps.
        self._recompute_bytes_per_s = sample.recompute_bytes_per_s
        # A skipped hit was still demanded; compute served it instead.
        self._observe(
            now,
            sample.consumed_bytes + sample.skipped_bytes,
            sample.unmet_bytes,
        )

    def _observe(self, now: float, consumed_bytes: int, unmet_bytes: int) -> None:
        # Unmet bytes repeat every step a request waits; summing them would
        # count the same demand again and again. Only served demand sizes the
        # window; unmet still trims the quantile.
        self._demand.add(now, consumed_bytes, 0)
        # Feedback trims the quantile level, never the window directly: the
        # model sets the window and the trim only learns how much variance the
        # lead time carries.
        if unmet_bytes:
            self._q = min(_Q_MAX, self._q + _Q_STEP)
        else:
            self._q = max(_Q_MIN, self._q - _Q_STEP)
        self._resize(now)

    def _resize(self, now: float) -> None:
        lead = self._lead_s
        # A window covers at least the newest samples the quantiles need.
        window = 4 * max(self._lead_s, _LEAD_START_S)
        latency = self._latency.quantile(now, window, self._q, _MIN_SAMPLES) or 0.0
        step = self._steps.quantile(now, window, self._q, _MIN_SAMPLES) or 0.0
        lead = max(
            latency + step * (2 if self._extra_step else 1) + self._lead_from_above,
            # The lead spans at least one step.
            step * (2 if self._extra_step else 1),
            _LEAD_START_S,
        )
        self._lead_s = lead
        # Changes faster than one lead time are noise; keep two leads of history.
        self._demand.dropped(now - 4 * lead)
        quantile = self._demand.quantile_bytes(lead, self._q) or 0
        mean_rate = self._demand.rate_bytes_s(now, 4 * lead, _MIN_SAMPLES) or 0.0
        # Consumption arrives in whole requests; over a short lead most
        # intervals are empty, so a quantile alone can read zero. The mean
        # rate spans the lumps, and one candidate's bytes let the window
        # pipeline at all.
        candidate = self._candidate_bytes.max(now, 4 * lead, 1) or 0.0
        window = max(quantile, mean_rate * lead) + candidate
        if self._cpu_capacity_bytes is not None:
            window = min(window, self._cpu_capacity_bytes)
        self._window_bytes = float(window)
        if now - self._last_window_log >= 1.0:
            self._last_window_log = now
            logger.info(
                "window: D=%.2fGB/s H=%.3fs H2=%.3fs L=%.3fs zero=%.2f q=%.2f "
                "quantile=%.2fGB cand=%.2fGB -> %.2fGB",
                mean_rate / 1e9,
                lead,
                self._lead_from_above,
                latency,
                self._demand.zero_fraction(lead),
                self._q,
                quantile / 1e9,
                candidate / 1e9,
                window / 1e9,
            )

    @override
    def transfer_seconds(
        self, candidate: TransferCandidate, bytes_ahead: int
    ) -> float | None:
        rate = self._read_bytes_s(candidate)
        if not rate:
            return None
        own_bytes = sum(
            part.num_bytes
            for part in candidate.parts
            if part.flow_id.flow is TransferFlow.LOAD
        )
        return (bytes_ahead + own_bytes) / rate + self._lead_s + self._lead_from_above

    @override
    def tier_bdp_bytes(self, candidate: TransferCandidate) -> float | None:
        rate = self._read_bytes_s(candidate)
        if not rate:
            return None
        return rate * self._lead_s

    @override
    def recompute_seconds(self, num_bytes: int) -> float | None:
        if not self._recompute_bytes_per_s:
            return None
        return num_bytes / self._recompute_bytes_per_s

    def _read_bytes_s(self, candidate: TransferCandidate) -> float | None:
        """The slowest measured read rate among the candidate's load tiers."""
        rates = []
        for part in candidate.parts:
            if part.flow_id.flow is not TransferFlow.LOAD:
                continue
            tier = part.flow_id.tier
            rate = (
                self._sample_rate(self._read_samples.get(tier))
                if tier is not None
                else None
            )
            if not rate:
                return None
            rates.append(rate)
        return min(rates) if rates else None

    def _prune_samples(
        self, samples: deque[tuple[float, int, float]], now: float
    ) -> None:
        cutoff = now - 4 * max(self._lead_s, _LEAD_START_S)
        while len(samples) > _MIN_SAMPLES and samples[0][0] < cutoff:
            samples.popleft()

    @staticmethod
    def _sample_rate(
        samples: deque[tuple[float, int, float]] | None,
    ) -> float | None:
        if not samples:
            return None
        total_s = sum(elapsed for _, _, elapsed in samples)
        total_bytes = sum(num for _, num, _ in samples)
        return total_bytes / total_s if total_s > 0 else None

    def tier_capacity_bytes_s(self, tier: int) -> float | None:
        """The tier's measured write capacity in bytes per second, if seen."""
        return self._sample_rate(self._write_samples.get(tier))

    def _rate(self, samples: deque[tuple[float, int]] | None) -> float:
        """Bytes per second over whole steps inside the history window."""
        if not samples:
            return 0.0
        now = self._clock()
        cutoff = now - 4 * max(self._lead_s, _LEAD_START_S)
        keep = max(0, len(samples) - _MIN_SAMPLES)
        items = [
            (at, num)
            for idx, (at, num) in enumerate(samples)
            if at >= cutoff or idx >= keep
        ]
        if len(items) < 2:
            return 0.0
        span = items[-1][0] - items[0][0]
        if span <= 0:
            return 0.0
        return sum(num for _, num in items) / span

    def _cascade_below_share(self, tier: int | None) -> bool:
        """Whether the floor admits a cascade on `tier` without its detector.

        The floor is the larger of the guaranteed share and the bandwidth the
        promotions leave unused, and it overrides backpressure below it.
        """
        if self._cascade_share is None or tier is None:
            return False
        capacity = self.tier_capacity_bytes_s(tier)
        if capacity is None:
            return False
        write_rate = self._rate(self._writes.get(tier))
        read_rate = self._rate(self._reads.get(tier))
        return write_rate < max(self._cascade_share * capacity, capacity - read_rate)
