# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.admission.estimators import (
    ConsumptionWindow,
    SlidingMax,
    SlidingQuantile,
)


def test_sliding_max_expires_old_samples():
    values = SlidingMax()
    values.add(0.0, 10.0)
    values.add(1.0, 30.0)

    assert values.max(1.0, window_s=5.0) == 30.0
    assert values.max(10.0, window_s=5.0) is None


def test_sliding_quantile_is_nearest_rank_over_the_window():
    values = SlidingQuantile()
    for i, value in enumerate([1.0, 2.0, 3.0, 4.0]):
        values.add(float(i), value)

    assert values.quantile(3.0, window_s=10.0, q=0.5) == 2.0
    assert values.quantile(3.0, window_s=10.0, q=0.99) == 4.0
    assert values.quantile(100.0, window_s=10.0, q=0.5) is None


def test_consumption_window_spans_lumpy_consumption():
    window = ConsumptionWindow()
    # Three whole requests, seconds apart: most short intervals are empty.
    for at, num in ((0.0, 0), (1.0, 1_000), (2.0, 0), (3.0, 0), (4.0, 1_000)):
        window.add(at, num, 0)

    # Below the share of non-empty intervals, the quantile reads zero.
    assert window.quantile_bytes(0.5, 0.5) == 0
    rate = window.rate_bytes_s(4.0, 4.0)
    assert rate is not None
    assert 400 <= rate <= 600
    assert window.zero_fraction(0.5) > 0.5


def test_consumption_window_quantile_covers_one_lead_time():
    demand = ConsumptionWindow()
    # One sample per second: 10 bytes each, one interval of two seconds.
    for i in range(6):
        demand.add(float(i), consumed_bytes=10, unmet_bytes=0)

    assert demand.quantile_bytes(lead_s=2.0, q=0.5) == 30
    assert demand.quantile_bytes(lead_s=0.0, q=0.99) == 10
