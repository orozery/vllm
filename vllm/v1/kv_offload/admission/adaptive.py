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
# Service and capacity measurements keep this much history regardless of the
# lead time: a collapsed lead would otherwise empty every estimator window and
# no latency could ever bootstrap the lead back up.
_HISTORY_S = 30.0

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
        # A tier's capacity is a maximum, not a quantile; measured per tier.
        self._capacity: dict[int, SlidingMax] = {}
        self._read_capacity: dict[int, SlidingMax] = {}
        # Write service time per tier, for the cascade flow's own window.
        self._write_latency: dict[int, SlidingQuantile] = {}
        # Recent bytes read from and written to each tier, for the share floor.
        self._reads: dict[int, deque[tuple[float, int]]] = {}
        self._writes: dict[int, deque[tuple[float, int]]] = {}

    def window_bytes(self) -> int | None:
        """The current window, or the hard cap before any measurement."""
        if self._window_bytes:
            return int(self._window_bytes)
        return self._cpu_capacity_bytes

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
            latency.quantile(self._clock(), _HISTORY_S, self._q) if latency else None
        )
        if not capacity or not service:
            return Admit()
        read_rate = self._rate(self._reads.get(tier))
        share = max((self._cascade_share or 0.0) * capacity, capacity - read_rate)
        window = share * service + store_bytes
        held = book.flow_bytes(flow_id) - book.request_flow_bytes(
            candidate.req_id, flow_id
        )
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
            while recent and recent[0][0] < now - _HISTORY_S:
                recent.popleft()
        if sample.flow_id.flow is TransferFlow.STORE:
            # A tier's write capacity: the maximum observed while it works.
            if tier is not None and sample.success and sample.num_bytes:
                capacity = self._capacity.setdefault(tier, SlidingMax())
                capacity.add(now, sample.num_bytes / sample.elapsed_s)
                latency = self._write_latency.setdefault(tier, SlidingQuantile())
                latency.add(now, sample.elapsed_s)
            return
        if sample.success:
            if sample.plan_span:
                self._latency.add(now, sample.elapsed_s)
            if tier is not None and sample.num_bytes:
                # The rate a wait is priced at.
                read = self._read_capacity.setdefault(tier, SlidingMax())
                read.add(now, sample.num_bytes / sample.elapsed_s)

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
        self._observe(now, sample.consumed_bytes, sample.unmet_bytes)

    def _observe(self, now: float, consumed_bytes: int, unmet_bytes: int) -> None:
        self._demand.add(now, consumed_bytes, unmet_bytes)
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
        latency = self._latency.quantile(now, _HISTORY_S, self._q) or 0.0
        step = self._steps.quantile(now, _HISTORY_S, self._q) or 0.0
        lead = max(
            latency + step * (2 if self._extra_step else 1) + self._lead_from_above,
            _LEAD_START_S,
        )
        self._lead_s = lead
        # Changes faster than one lead time are noise; keep two leads of history.
        self._demand.dropped(now - max(2 * lead, _HISTORY_S))
        quantile = self._demand.quantile_bytes(lead, self._q) or 0
        mean_rate = self._demand.rate_bytes_s(now, max(4 * lead, _HISTORY_S)) or 0.0
        # Consumption arrives in whole requests; over a short lead most
        # intervals are empty, so a quantile alone can read zero. The mean
        # rate spans the lumps, and one candidate's bytes let the window
        # pipeline at all.
        candidate = self._candidate_bytes.max(now, 4 * lead) or 0.0
        window = max(quantile, mean_rate * lead) + candidate
        if self._cpu_capacity_bytes is not None:
            window = min(window, self._cpu_capacity_bytes)
        self._window_bytes = float(window)
        if now - self._last_window_log >= 1.0:
            self._last_window_log = now
            logger.info(
                "window: D=%.2fGB/s H=%.3fs L=%.3fs zero=%.2f q=%.2f "
                "quantile=%.2fGB cand=%.2fGB -> %.2fGB",
                mean_rate / 1e9,
                lead,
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
            capacity = self._read_capacity.get(tier) if tier is not None else None
            rate = capacity.max(self._clock(), _HISTORY_S) if capacity else None
            if not rate:
                return None
            rates.append(rate)
        return min(rates) if rates else None

    def tier_capacity_bytes_s(self, tier: int) -> float | None:
        """The tier's measured write capacity in bytes per second, if seen."""
        capacity = self._capacity.get(tier)
        if capacity is None:
            return None
        return capacity.max(self._clock(), _HISTORY_S)

    def _rate(self, samples: deque[tuple[float, int]] | None) -> float:
        """Bytes per second of the samples inside the history window."""
        if not samples:
            return 0.0
        now = self._clock()
        total = sum(num for at, num in samples if at >= now - _HISTORY_S)
        return total / _HISTORY_S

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
