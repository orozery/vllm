# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connector-side accounting that builds the demand samples for pacing."""

import time
from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.base import DemandSample, StepSample

logger = init_logger(__name__)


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
        # Steps starved at least once by each cause; the sweep reads them.
        self.starved_by_load = 0
        self.starved_by_secondary = 0
        self.steps = 0

    def on_load_completed(self, num_bytes: int) -> None:
        self._consumed += num_bytes

    def on_load_deferred(self, num_bytes: int) -> None:
        self._unmet_by_load += num_bytes

    def on_secondary_wait(self, num_bytes: int) -> None:
        self._unmet_by_secondary += num_bytes

    def take(
        self,
        lead_time_s: float,
        scheduled_tokens: int = 0,
        kv_bytes_per_token: float = 0.0,
    ) -> tuple[StepSample, DemandSample]:
        """Close the step and return both views of it."""
        now = self._clock()
        step_s = max(now - self._step_started, 0.0)
        self._step_started = now
        step = StepSample(
            step_s=step_s,
            consumed_bytes=self._consumed,
            unmet_bytes=self._unmet_by_load + self._unmet_by_secondary,
        )
        demand = DemandSample(
            consumed_bytes=self._consumed,
            unmet_bytes=self._unmet_by_secondary,
            lead_time_s=lead_time_s,
            recompute_bytes_per_s=(
                scheduled_tokens * kv_bytes_per_token / step_s if step_s else 0.0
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
        return step, demand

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
