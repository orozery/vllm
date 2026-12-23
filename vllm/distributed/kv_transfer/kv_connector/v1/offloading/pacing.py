# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connector-side accounting that builds the demand samples for pacing."""

import time
from collections import deque
from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.base import DemandSample, StepSample

logger = init_logger(__name__)


# Steps a recompute rate is measured over; long enough to average a burst.
_RATE_STEPS = 16


class DemandTracker:
    """Consumed bytes and unmet demand of one step, split by cause.

    Unmet demand is attributed to the stage that caused it: a load this
    connector deferred (the load window is full) or a request still waiting
    for the level below (its data was not on the CPU tier yet). Only the
    second cause crosses the boundary, because the manager cannot fix the
    first.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._step_started = clock()
        self._consumed = 0
        self._unmet_by_load = 0
        self._unmet_by_secondary = 0
        self._skipped = 0
        # Steps starved at least once by each cause; the sweep reads them.
        self.starved_by_load = 0
        self.starved_by_secondary = 0
        self.steps = 0
        # Prefill steps, for the compute rate a skipped transfer is priced at.
        self._rate_steps: deque[tuple[float, int]] = deque(maxlen=_RATE_STEPS)
        self._tokens_per_s = 0.0
        # Recent prefill step times. The floor uses the longest, so a short
        # decode step never makes a recompute look nearly free.
        self._prefill_step_s: deque[float] = deque(maxlen=_RATE_STEPS)

    def on_load_completed(self, num_bytes: int) -> None:
        self._consumed += num_bytes

    def on_load_deferred(self, num_bytes: int) -> None:
        self._unmet_by_load += num_bytes

    def on_secondary_wait(self, num_bytes: int) -> None:
        self._unmet_by_secondary += num_bytes

    def on_load_skipped(self, num_bytes: int) -> None:
        """A hit served by recompute is still demand on the tier."""
        self._skipped += num_bytes

    def take(
        self,
        lead_time_s: float,
        scheduled_tokens: int = 0,
        kv_bytes_per_token: float = 0.0,
        max_num_batched_tokens: int = 0,
    ) -> tuple[StepSample, DemandSample]:
        """Close the step and return both views of it."""
        now = self._clock()
        step_s = max(now - self._step_started, 0.0)
        self._step_started = now
        step = StepSample(
            step_s=step_s,
            consumed_bytes=self._consumed + self._skipped,
            unmet_bytes=self._unmet_by_load + self._unmet_by_secondary,
        )
        demand = DemandSample(
            consumed_bytes=self._consumed,
            unmet_bytes=self._unmet_by_secondary,
            skipped_bytes=self._skipped,
            lead_time_s=lead_time_s,
            recompute_bytes_per_s=(
                self._measure_rate(scheduled_tokens, step_s, max_num_batched_tokens)
                * kv_bytes_per_token
            ),
            recompute_floor_bytes_per_s=(
                max_num_batched_tokens * kv_bytes_per_token / max(self._prefill_step_s)
                if max_num_batched_tokens and self._prefill_step_s
                else 0.0
            ),
        )
        if self._unmet_by_load:
            self.starved_by_load += 1
        if self._unmet_by_secondary:
            self.starved_by_secondary += 1
        self.steps += 1
        self._consumed = 0
        self._unmet_by_load = 0
        self._unmet_by_secondary = 0
        self._skipped = 0
        return step, demand

    def _measure_rate(
        self, scheduled_tokens: int, step_s: float, max_num_batched_tokens: int
    ) -> float:
        """Prefill tokens per second, as a ratio of sums over prefill steps.

        Steps that scheduled nothing (a stall) are not samples, and the last
        measured rate is kept through them. The rate is capped by the engine's
        per-step token budget, which a burst's shortest step would otherwise
        overstate.
        """
        if scheduled_tokens and step_s > 0:
            self._prefill_step_s.append(step_s)
            self._rate_steps.append((step_s, scheduled_tokens))
        if self._rate_steps:
            total_s = sum(sample_s for sample_s, _ in self._rate_steps)
            total_tokens = sum(tokens for _, tokens in self._rate_steps)
            if total_s > 0:
                self._tokens_per_s = total_tokens / total_s
        if max_num_batched_tokens and self._prefill_step_s:
            # No burst can prefill faster than the token budget allows, one
            # step at a time; this also prices a recompute during a stall.
            floor_rate = max_num_batched_tokens / max(self._prefill_step_s)
            if not self._tokens_per_s or self._tokens_per_s > floor_rate:
                self._tokens_per_s = floor_rate
        return self._tokens_per_s

    def report(self) -> None:
        """Log and reset the totals of the workload that just ended.

        A workload ends when its last request leaves; the counters then cover
        exactly that workload, so a benchmark reads the starved fraction from
        this line.
        """
        if not self.steps:
            return
        logger.info(
            "KV offload demand over %d steps: %.2f%% starved by the load "
            "window, %.2f%% by the secondary tier",
            self.steps,
            100.0 * self.starved_by_load / self.steps,
            100.0 * self.starved_by_secondary / self.steps,
        )
        self.starved_by_load = 0
        self.starved_by_secondary = 0
        self.steps = 0
