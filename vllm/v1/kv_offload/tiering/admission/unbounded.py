# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.kv_offload.tiering.admission.base import (
    PrimaryPins,
    TransferAdmissionPolicy,
)


class UnboundedAdmission(TransferAdmissionPolicy):
    """No admission limits: the tiering manager's default behaviour."""

    @property
    def holds_plans(self) -> bool:
        return False

    def admit_promotion(
        self, req_id: str, num_chunks: int, own_reserved_chunks: int, pins: PrimaryPins
    ) -> bool:
        return True

    def readmit_promotion(
        self, req_id: str, num_chunks: int, own_reserved_chunks: int, pins: PrimaryPins
    ) -> bool:
        return True

    def admit_store(self, tier_idx: int, num_chunks: int, pins: PrimaryPins) -> bool:
        return True

    def on_store_completed(
        self,
        tier_idx: int,
        elapsed_s: float,
        num_bytes: int,
    ) -> None:
        pass

    def on_store_failed(self, tier_idx: int) -> None:
        pass

    def on_schedule_end(self) -> None:
        pass

    def reset(self) -> None:
        pass
