# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission with unbounded windows and per-tier backpressure."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.admission import backpressure
from vllm.v1.kv_offload.tiering.admission.base import (
    Admission,
    Admit,
    JobSample,
    MetricSink,
    TierPolicyConfig,
    TransferAdmissionPolicy,
    TransferCandidate,
)
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow


class StaticAdmissionPolicy(TransferAdmissionPolicy):
    """Admit every transfer that a tier's backpressure detector allows."""

    config_keys: ClassVar[tuple[str, ...]] = (backpressure.POLICY_CONFIG_KEY,)

    def __init__(self, tier_backpressure: backpressure.TierBackpressure) -> None:
        self._backpressure = tier_backpressure

    @classmethod
    @override
    def from_config(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig],
    ) -> StaticAdmissionPolicy:
        return cls(backpressure.TierBackpressure.from_tiers(extra_config, tiers))

    @classmethod
    @override
    def resolve_tier_configs(
        cls, extra_config: Mapping[str, Any], tier_configs: list[dict[str, Any]]
    ) -> None:
        backpressure.resolve_tier_configs(extra_config, tier_configs)

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        for part in candidate.parts:
            if part.flow_id.flow is TransferFlow.CASCADE:
                admission = self._backpressure.admit(part.flow_id, part.num_bytes)
                if not isinstance(admission, Admit):
                    return admission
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
