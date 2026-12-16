# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.tiering.admission.base import (
    Admit,
    FlowId,
    TransferCandidate,
    TransferPart,
)
from vllm.v1.kv_offload.tiering.admission.unbounded import UnboundedAdmissionPolicy
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow


def test_unbounded_policy_admits_every_candidate():
    policy = UnboundedAdmissionPolicy()
    book = ReservationBook()

    admission = policy.admit(
        TransferCandidate("r", (TransferPart(FlowId(TransferFlow.LOAD), 1 << 40),)),
        book,
    )

    assert isinstance(admission, Admit)
