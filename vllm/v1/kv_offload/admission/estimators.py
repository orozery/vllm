# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sliding estimates over the samples a policy collects.

Windows hold one sample per step or per transfer, so a lead time of a few
seconds keeps tens to thousands of samples: exact arithmetic on the live
window is cheaper to get right than a bucketed approximation.
"""

import math
from collections import deque
from collections.abc import Sequence

# Hard bound on a window's samples; the oldest leave first.
_MAX_SAMPLES = 4096


def aggregate_rate(
    samples: Sequence[tuple[float, int, float]],
) -> float | None:
    """Tier throughput: bytes completed over the time it had work in flight.

    Samples are (completion time, bytes, service time). The denominator is
    the union of the transfers' [completion - service, completion] intervals,
    never the completion span: idle gaps between transfers are not capacity,
    and counting them would make an underfed tier look slower and slower.
    """
    if not samples:
        return None
    intervals = sorted((end - service, end) for end, _, service in samples)
    busy = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            busy += cur_end - cur_start
            cur_start, cur_end = start, end
    busy += cur_end - cur_start
    if busy <= 0:
        return None
    return sum(bytes_ for _, bytes_, _ in samples) / busy


def median_service(samples: Sequence[tuple[float, int, float]]) -> float | None:
    if not samples:
        return None
    services = sorted(service for _, _, service in samples)
    return services[len(services) // 2]


class SlidingMax:
    """Largest sample inside a sliding window, in O(1) amortized."""

    def __init__(self) -> None:
        self._samples: deque[tuple[float, float]] = deque()

    def add(self, at_s: float, value: float) -> None:
        while self._samples and self._samples[-1][1] <= value:
            self._samples.pop()
        self._samples.append((at_s, value))
        if len(self._samples) > _MAX_SAMPLES:
            self._samples.popleft()

    def max(self, now_s: float, window_s: float, min_samples: int = 0) -> float | None:
        cutoff = now_s - window_s
        while len(self._samples) > min_samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return self._samples[0][1] if self._samples else None

    def clear(self) -> None:
        self._samples.clear()


class SlidingQuantile:
    """High quantile of the samples inside a sliding window."""

    def __init__(self) -> None:
        self._samples: deque[tuple[float, float]] = deque()

    def add(self, at_s: float, value: float) -> None:
        self._samples.append((at_s, value))
        if len(self._samples) > _MAX_SAMPLES:
            self._samples.popleft()

    def quantile(
        self, now_s: float, window_s: float, q: float, min_samples: int = 0
    ) -> float | None:
        cutoff = now_s - window_s
        while len(self._samples) > min_samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if not self._samples:
            return None
        values = sorted(value for _, value in self._samples)
        idx = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
        return values[idx]

    def clear(self) -> None:
        self._samples.clear()


