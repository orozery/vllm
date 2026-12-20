# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contracts for deciding which tiered KV transfers are admitted."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager


@dataclass(frozen=True, slots=True)
class FlowId:
    """One transfer flow, and the secondary tier it belongs to."""

    flow: TransferFlow
    # The manager's secondary-tier index for a promote or cascade; None for a
    # load or a store.
    tier: int | None = None


@dataclass(frozen=True, slots=True)
class TransferPart:
    """The bytes one candidate moves through one flow."""

    flow_id: FlowId
    num_bytes: int


@dataclass(frozen=True, slots=True)
class TransferCandidate:
    """A transfer the policy is asked to admit.

    A request's promotion carries one part per source tier, so the policy can
    weigh tiers separately while deciding on the hit as a whole.
    """

    req_id: str
    parts: tuple[TransferPart, ...]


@dataclass(frozen=True, slots=True)
class Admit:
    """Start the transfer now."""


@dataclass(frozen=True, slots=True)
class Defer:
    """Hold the transfer back without giving up on it."""


@dataclass(frozen=True, slots=True)
class Skip:
    """Give up on the transfer: a skipped load recomputes its chunks, and a
    skipped store drops them."""


Admission = Admit | Defer | Skip


class MetricSink(Protocol):
    """Writes a policy's observations into the connector's stats payload."""

    def set_gauge(
        self, name: str, value: float, labelvalues: tuple[str, ...]
    ) -> None: ...

    def increase_counter(
        self, name: str, value: float, labelvalues: tuple[str, ...]
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class TierPolicyConfig:
    """One secondary tier, as a policy's config resolution sees it."""

    tier_config: Mapping[str, Any]
    tier_cls: type["SecondaryTierManager"]
    block_size_bytes: int
    # Log name of the tier.
    name: str


@dataclass(frozen=True, slots=True)
class JobSample:
    """A transfer job that ended, as the policy observes it."""

    flow_id: FlowId
    num_bytes: int
    elapsed_s: float
    success: bool


@dataclass(frozen=True, slots=True)
class StepSample:
    """One scheduler step, as the policy observes it."""

    # Load bytes the scheduler wanted this step, including unmet demand.
    demand_bytes: int
    # Duration of the step.
    step_s: float
    # Whether the scheduler plans one step ahead (async scheduling), which
    # adds a step to every lead time.
    async_scheduling: bool = False


class TransferAdmissionPolicy(ABC):
    """Decides which transfers are admitted.

    One policy covers every flow and every secondary tier; per-tier state, such
    as a tier's backpressure detector, lives inside it keyed by `FlowId`. The
    manager keeps every flow's bytes in a `ReservationBook` and asks the policy
    before each admission. The policy decides; the book and the capacity caps
    remain the mechanism that enforces the decision. Each policy owns the
    config keys that select it and builds itself from that config, so the
    layers above name a decision, never a policy's settings.
    """

    # Extra-config keys that may select this policy; empty when it is only
    # ever chosen by name.
    config_keys: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def from_config(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig],
    ) -> "TransferAdmissionPolicy | None":
        """Build the policy this config selects, or None when it selects none.

        `tiers` describes every secondary tier, so a policy can build the
        per-tier state its detectors and measurements need.
        """
        return None

    @classmethod
    def resolve_tier_configs(
        cls, extra_config: Mapping[str, Any], tier_configs: list[dict[str, Any]]
    ) -> None:
        """Resolve per-tier configs in place, before any policy is built."""
        return

    @classmethod
    def metric_definitions(cls) -> Mapping[str, OffloadingMetricMetadata]:
        """Metrics this policy emits, registered when the spec builds them."""
        return {}

    def window_bytes(self, flow: TransferFlow) -> int | None:
        """The byte window this policy holds `flow` to, or None when unbounded."""
        return None

    @abstractmethod
    def admit(
        self, candidate: TransferCandidate, book: ReservationBook
    ) -> Admission: ...

    def on_job_finished(self, sample: JobSample) -> None:
        """Observe a transfer job that ended."""
        return

    def on_step(self, sample: StepSample) -> None:
        """Observe one scheduler step's demand and duration."""
        return

    def reset(self) -> None:
        """Drop measurements, e.g. when the primary cache is reset."""
        return

    def record_metrics(
        self, sink: MetricSink, tier_label: Callable[[int], tuple[str, ...]]
    ) -> None:
        """Report this policy's observations through `sink`.

        `tier_label` gives the metric labels for a secondary-tier index.
        """
        return
