# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static admission policy: the unpaced baseline."""

from typing_extensions import override

from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    ReservationView,
    TransferAdmissionPolicy,
    TransferCandidate,
)


class StaticAdmissionPolicy(TransferAdmissionPolicy):
    """Admit every candidate, with no window."""

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        return Admit()
