# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unbounded admission policy: the baseline with no window."""

from typing_extensions import override

from vllm.v1.kv_offload.tiering.admission.base import (
    Admission,
    Admit,
    TransferAdmissionPolicy,
    TransferCandidate,
)
from vllm.v1.kv_offload.tiering.reservation import ReservationBook


class UnboundedAdmissionPolicy(TransferAdmissionPolicy):
    """Admit every candidate, with no window."""

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        return Admit()
