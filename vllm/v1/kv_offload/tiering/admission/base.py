# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from typing import NamedTuple


class PrimaryPins(NamedTuple):
    """Counts the manager keeps of primary chunks reserved for admitted plans
    and pinned by in-flight stores."""

    reserved_chunks: int
    reserved_requests: int
    pinned_store_chunks: int


class TransferAdmissionPolicy(ABC):
    """Decides which promotions and secondary-tier stores may pin primary chunks."""

    @property
    @abstractmethod
    def holds_plans(self) -> bool:
        """Whether an admitted request's plan keeps its pins across steps until
        it loads."""

    @abstractmethod
    def admit_promotion(
        self, req_id: str, num_chunks: int, own_reserved_chunks: int, pins: PrimaryPins
    ) -> bool:
        """Whether the request may reserve `num_chunks` for its plan. Called in
        the scheduler's visit order within a step; a refusal may close the step to
        later requests."""

    @abstractmethod
    def readmit_promotion(
        self, req_id: str, num_chunks: int, own_reserved_chunks: int, pins: PrimaryPins
    ) -> bool:
        """Whether a plan re-committed outside the scheduler's visit pass may
        reserve `num_chunks`. Same budget rules as `admit_promotion`, but never
        closes the step and is not affected by a closed step."""

    @abstractmethod
    def admit_store(self, tier_idx: int, num_chunks: int, pins: PrimaryPins) -> bool:
        """Whether a store to secondary tier `tier_idx` may pin `num_chunks`
        primary chunks. Called per store claim; with several
        secondary tiers each job pins independently. A store to a
        `can_drop_stores` tier ends in `on_store_completed` or `on_store_failed`
        unless its submission raises."""

    @abstractmethod
    def on_store_completed(
        self,
        tier_idx: int,
        elapsed_s: float,
        num_bytes: int,
    ) -> None:
        """Observe a store to `tier_idx` that finished successfully, with its
        elapsed time and bytes written."""

    @abstractmethod
    def on_store_failed(self, tier_idx: int) -> None:
        """Observe a store to `tier_idx` that finished unsuccessfully."""

    @abstractmethod
    def on_schedule_end(self) -> None:
        """End of a scheduling step."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the policy."""
