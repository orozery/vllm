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

WINDOW_CONFIG_KEY = "promotion_window_bytes"


class StaticAdmissionPolicy(TransferAdmissionPolicy):
    """Keep each flow's held bytes inside a fixed window, when one is set.

    A promotion that would overflow the window waits and retries instead of
    falling back to recompute, and each cascade is admitted while its tier's
    backpressure detector allows another store.
    """

    config_keys: ClassVar[tuple[str, ...]] = (
        backpressure.POLICY_CONFIG_KEY,
        WINDOW_CONFIG_KEY,
    )

    def __init__(
        self,
        tier_backpressure: backpressure.TierBackpressure,
        window_bytes: int | None = None,
    ) -> None:
        if window_bytes is not None and window_bytes <= 0:
            raise ValueError(f"window_bytes must be positive, got {window_bytes}")
        self._backpressure = tier_backpressure
        self._window_bytes = window_bytes

    @classmethod
    @override
    def from_config(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig],
    ) -> StaticAdmissionPolicy:
        window = extra_config.get(WINDOW_CONFIG_KEY)
        return cls(
            backpressure.TierBackpressure.from_tiers(extra_config, tiers),
            None if window is None else int(window),
        )

    @classmethod
    @override
    def resolve_tier_configs(
        cls, extra_config: Mapping[str, Any], tier_configs: list[dict[str, Any]]
    ) -> None:
        backpressure.resolve_tier_configs(extra_config, tier_configs)

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        promote_bytes = 0
        for part in candidate.parts:
            if part.flow_id.flow is TransferFlow.PROMOTE:
                promote_bytes += part.num_bytes
            elif part.flow_id.flow is TransferFlow.CASCADE:
                admission = self._backpressure.admit(part.flow_id, part.num_bytes)
                if not isinstance(admission, Admit):
                    return admission
        if self._window_bytes is not None and promote_bytes:
            if promote_bytes > self._window_bytes:
                # Hits are never sliced: a promotion larger than the window
                # cannot fit however long it waits.
                return Skip()
            if (
                book.total_bytes(TransferFlow.PROMOTE) + promote_bytes
                > self._window_bytes
            ):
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
