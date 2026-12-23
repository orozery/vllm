# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unpaced policy: admit every hit, today's behavior."""

from typing_extensions import override

from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    ReservationView,
    Skip,
    TransferAdmissionPolicy,
    TransferCandidate,
    TransferFlow,
)


class UnpacedPolicy(TransferAdmissionPolicy):
    """Admit every transfer; a refused cascade is skipped."""

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        for part in candidate.parts:
            if (
                part.flow_id.flow is TransferFlow.STORE
                and part.flow_id in candidate.refused
            ):
                return Skip()
        return Admit()
