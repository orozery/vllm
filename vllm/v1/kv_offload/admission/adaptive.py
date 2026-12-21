# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive pacing: windows measured from demand and latency."""

import time
from collections.abc import Callable

from typing_extensions import override

from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    Defer,
    DemandSample,
    JobSample,
    ReservationView,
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


class AdaptivePacingPolicy(TransferAdmissionPolicy):
    """Size this instance's LOAD window from measured demand and latency.

    The window is the `q`-quantile of the demand any interval of one lead
    time carried, capped by the configured hard cap. The lead time is this
    level's latency quantile plus one step (two when asynchronous scheduling
    plans ahead), plus the lead the level above reports.
    """

    def __init__(
        self,
        cap_bytes: int | None = None,
        extra_step: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cap_bytes is not None and cap_bytes <= 0:
            raise ValueError(f"cap_bytes must be positive, got {cap_bytes}")
        self._cap_bytes = cap_bytes
        self._extra_step = extra_step
        self._clock = clock
        self._q = _Q_START
        self._lead_s = _LEAD_START_S
        self._lead_from_above = 0.0
        self._window_bytes = 0.0
        self._demand = ConsumptionWindow()
        self._latency = SlidingQuantile()
        self._steps = SlidingQuantile()
        # A tier's capacity is a maximum, not a quantile; measured per tier.
        self._capacity: dict[int, SlidingMax] = {}

    def window_bytes(self) -> int | None:
        """The current window, or the hard cap before any measurement."""
        if self._window_bytes:
            return int(self._window_bytes)
        return self._cap_bytes

    @override
    def lead_time_s(self) -> float:
        return self._lead_s

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        load_bytes = sum(
            part.num_bytes
            for part in candidate.parts
            if part.flow_id.flow is TransferFlow.LOAD
        )
        window = self.window_bytes()
        if not load_bytes or window is None:
            return Admit()
        # A request's own held bytes must not block its remaining promotions:
        # its landed data is only consumed once the whole hit is in.
        held = book.flow_bytes(TransferFlow.LOAD) - book.request_flow_bytes(
            candidate.req_id, TransferFlow.LOAD
        )
        if held and held + load_bytes > window:
            return Defer()
        return Admit()

    @override
    def on_job_finished(self, sample: JobSample) -> None:
        now = self._clock()
        if sample.elapsed_s <= 0:
            return
        if sample.flow_id.flow is TransferFlow.STORE:
            # A tier's write capacity: the maximum observed while it works.
            tier = sample.flow_id.tier
            if tier is not None and sample.success and sample.num_bytes:
                capacity = self._capacity.setdefault(tier, SlidingMax())
                capacity.add(now, sample.num_bytes / sample.elapsed_s)
            return
        if sample.success:
            self._latency.add(now, sample.elapsed_s)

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
        latency = self._latency.quantile(now, lead, self._q) or 0.0
        step = self._steps.quantile(now, lead, self._q) or 0.0
        lead = max(
            latency + step * (2 if self._extra_step else 1) + self._lead_from_above,
            _LEAD_START_S,
        )
        self._lead_s = lead
        # Changes faster than one lead time are noise; keep two leads of history.
        self._demand.dropped(now - 2 * lead)
        window = self._demand.quantile_bytes(lead, self._q) or 0
        if self._cap_bytes is not None:
            window = min(window, self._cap_bytes)
        self._window_bytes = float(window)

    def tier_capacity_bytes_s(self, tier: int) -> float | None:
        """The tier's measured write capacity in bytes per second, if seen."""
        capacity = self._capacity.get(tier)
        if capacity is None:
            return None
        return capacity.max(self._clock(), self._lead_s)
