# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contracts for deciding which offload transfers are admitted."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class TransferFlow(Enum):
    """A flow of KV bytes, named relative to the level that owns it.

    The connector's instance owns the flows toward and away from the GPU; the
    tiering manager's instance owns the flows between the primary tier and a
    secondary tier, where `LOAD` is a promotion and `STORE` a cascade.
    """

    # Toward the level above: the next stage reads these bytes.
    LOAD = "load"
    # Away from the level above: the bytes are kept for a possible future hit.
    STORE = "store"


@dataclass(frozen=True, slots=True)
class FlowId:
    """One transfer flow, and the secondary tier it belongs to."""

    flow: TransferFlow
    # The owning instance's secondary-tier index; None where it has none.
    tier: int | None = None


@dataclass(frozen=True, slots=True)
class TransferPart:
    """The bytes one candidate moves through one flow."""

    flow_id: FlowId
    num_bytes: int


@dataclass(frozen=True, slots=True)
class TransferCandidate:
    """A transfer the policy is asked to admit.

    A candidate carries one part per flow it moves bytes through, so a policy
    can weigh tiers separately while deciding on the transfer as a whole.
    """

    req_id: str
    parts: tuple[TransferPart, ...]
    # Flows whose own gate (a tier's backpressure) already refused them. Only
    # a policy may override the verdict.
    refused: frozenset[FlowId] = frozenset()
    # The scheduler's queue key, so a policy can order or age the candidate.
    rank: tuple[int, int] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class Admit:
    """Start the transfer now."""


@dataclass(frozen=True, slots=True)
class Defer:
    """Hold the transfer back without giving up on it."""


@dataclass(frozen=True, slots=True)
class Skip:
    """Give up on the transfer: a skipped load recomputes, a skipped store
    drops."""


Admission = Admit | Defer | Skip


@dataclass(frozen=True, slots=True)
class JobSample:
    """A transfer job that ended, as the policy observes it."""

    flow_id: FlowId
    num_bytes: int
    elapsed_s: float
    success: bool
    # The sample spans a whole plan's promotion, from its first job starting
    # to its last landing; the latency that matters to the next request.
    plan_span: bool = False


@dataclass(frozen=True, slots=True)
class StepSample:
    """One scheduler step, as the policy observes it."""

    step_s: float
    # Bytes consumed from transfers this step, plus bytes the demand left
    # unmet; the policy treats their sum as the step's demand.
    consumed_bytes: int
    unmet_bytes: int = 0
    # The lead time reported by the level above, if any.
    lead_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class DemandSample:
    """The demand one step put on the level above, sent to the manager.

    The connector reports it in `ScheduleEndContext`. `unmet_bytes` counts
    only the demand starved by the level below (data not on CPU yet), so the
    manager can trim its own window from what it controls.
    """

    consumed_bytes: int
    unmet_bytes: int
    lead_time_s: float
    # KV bytes a recompute produces per second, so the manager can bound a
    # wait by what computing the data instead would cost.
    recompute_bytes_per_s: float = 0.0
    # The slowest a recompute can go: the per-step token budget at the last
    # measured step time. Always defined once a step has run, so the mechanism
    # can bound a wait without any policy measurement.
    recompute_floor_bytes_per_s: float = 0.0
    # Hit bytes a skip sent to recompute; still demand, served elsewhere.
    skipped_bytes: int = 0


class ReservationView(Protocol):
    """A policy's read-only view of the bytes one side holds."""

    def flow_bytes(self, flow: TransferFlow) -> int: ...

    def request_flow_bytes(self, req_id: str, flow: TransferFlow) -> int: ...


class TransferAdmissionPolicy(ABC):
    """Decides which transfers are admitted.

    A side of the offload pipeline owns one policy and one reservation book;
    the connector's admits loads and stores. The book is the mechanism that
    enforces a decision; the policy only decides. A policy that cannot wait
    for a flow treats `Defer` as `Skip`.
    """

    def recompute_seconds(self, num_bytes: int) -> float | None:
        """Time to compute `num_bytes` of KV instead of transferring it.

        None when the policy has no measured compute rate and so cannot price
        a wait against a recompute.
        """
        return None

    def tier_bdp_bytes(self, candidate: TransferCandidate) -> float | None:
        """The tier's bandwidth-delay product for this candidate, if known.

        In-flight promotion bytes below it mean the tier would sit idle, so a
        skip must not be taken.
        """
        return None

    def transfer_seconds(
        self, candidate: TransferCandidate, bytes_ahead: int
    ) -> float | None:
        """Estimated time this transfer waits for its turn, or None when
        the policy has no measured rate to price it with."""
        return None

    @abstractmethod
    def admit(
        self, candidate: TransferCandidate, book: ReservationView
    ) -> Admission: ...

    def on_job_finished(self, sample: JobSample) -> None:
        """Observe a transfer job that ended."""
        return

    def on_step(self, sample: StepSample) -> None:
        """Observe one scheduler step of this level."""
        return

    def on_demand(self, sample: DemandSample) -> None:
        """Observe the demand the level above reports, if it reports any."""
        return

    def lead_time_s(self) -> float:
        """This level's lead time, for the level above to add to its own."""
        return 0.0
