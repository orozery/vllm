# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contracts for deciding which offload transfers are admitted."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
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

    @abstractmethod
    def admit(
        self, candidate: TransferCandidate, book: ReservationView
    ) -> Admission: ...
