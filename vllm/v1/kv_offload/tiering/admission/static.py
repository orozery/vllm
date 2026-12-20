# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission with fixed or unbounded windows and per-tier backpressure."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.admission import backpressure
from vllm.v1.kv_offload.tiering.admission.base import (
    Admission,
    Admit,
    Defer,
    JobSample,
    MetricSink,
    Skip,
    TierPolicyConfig,
    TransferAdmissionPolicy,
    TransferCandidate,
)
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

PROMOTION_WINDOW_KEY = "promotion_window_bytes"
LOAD_WINDOW_KEY = "load_window_bytes"


class StaticAdmissionPolicy(TransferAdmissionPolicy):
    """Keep each flow's held bytes inside a fixed window, when one is set.

    A promotion that would overflow the window waits and retries instead of
    falling back to recompute, and each cascade is admitted while its tier's
    backpressure detector allows another store.
    """

    config_keys: ClassVar[tuple[str, ...]] = (
        backpressure.POLICY_CONFIG_KEY,
        PROMOTION_WINDOW_KEY,
        LOAD_WINDOW_KEY,
    )

    def __init__(
        self,
        tier_backpressure: backpressure.TierBackpressure,
        promotion_window_bytes: int | None = None,
        load_window_bytes: int | None = None,
    ) -> None:
        for key, value in (
            (PROMOTION_WINDOW_KEY, promotion_window_bytes),
            (LOAD_WINDOW_KEY, load_window_bytes),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{key} must be positive, got {value}")
        self._backpressure = tier_backpressure
        self._windows = {
            TransferFlow.PROMOTE: promotion_window_bytes,
            TransferFlow.LOAD: load_window_bytes,
        }

    @classmethod
    @override
    def from_config(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig],
    ) -> StaticAdmissionPolicy:
        def optional_int(key: str) -> int | None:
            value = extra_config.get(key)
            return None if value is None else int(value)

        return cls(
            backpressure.TierBackpressure.from_tiers(extra_config, tiers),
            promotion_window_bytes=optional_int(PROMOTION_WINDOW_KEY),
            load_window_bytes=optional_int(LOAD_WINDOW_KEY),
        )

    @override
    def window_bytes(self, flow: TransferFlow) -> int | None:
        return self._windows.get(flow)

    @classmethod
    @override
    def resolve_tier_configs(
        cls, extra_config: Mapping[str, Any], tier_configs: list[dict[str, Any]]
    ) -> None:
        backpressure.resolve_tier_configs(extra_config, tier_configs)

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        flow_bytes: dict[TransferFlow, int] = {}
        for part in candidate.parts:
            flow = part.flow_id.flow
            if flow is TransferFlow.CASCADE:
                admission = self._backpressure.admit(part.flow_id, part.num_bytes)
                if not isinstance(admission, Admit):
                    return admission
            else:
                flow_bytes[flow] = flow_bytes.get(flow, 0) + part.num_bytes
        for flow, num_bytes in flow_bytes.items():
            window = self._windows.get(flow)
            if window is None:
                continue
            if num_bytes > window:
                # Transfers are never sliced: one larger than the window
                # cannot fit however long it waits.
                return Skip()
            if book.total_bytes(flow) + num_bytes > window:
                return Defer()
        return Admit()

    @override
    def on_job_finished(self, sample: JobSample) -> None:
        self._backpressure.on_job_finished(sample)

    @override
    def reset(self) -> None:
        self._backpressure.reset()

    @classmethod
    @override
    def metric_definitions(cls) -> Mapping[str, OffloadingMetricMetadata]:
        return backpressure.metric_definitions()

    @override
    def record_metrics(
        self, sink: MetricSink, tier_label: Callable[[int], tuple[str, ...]]
    ) -> None:
        self._backpressure.record_metrics(sink, tier_label)
