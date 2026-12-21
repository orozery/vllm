# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.admission.base import (
    Admit,
    FlowId,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook
from vllm.v1.kv_offload.admission.static import StaticAdmissionPolicy


def test_static_policy_admits_every_candidate():
    policy = StaticAdmissionPolicy()
    book = ReservationBook()
    candidate = TransferCandidate(
        "r",
        (
            TransferPart(FlowId(TransferFlow.LOAD), 1 << 40),
            TransferPart(FlowId(TransferFlow.STORE, 0), 1 << 40),
        ),
    )

    assert isinstance(policy.admit(candidate, book), Admit)
