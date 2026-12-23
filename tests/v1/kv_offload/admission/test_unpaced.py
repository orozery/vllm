# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.kv_offload.admission.base import (
    Admit,
    FlowId,
    Skip,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook
from vllm.v1.kv_offload.admission.unpaced import UnpacedPolicy


def test_unpaced_admits_every_load():
    policy = UnpacedPolicy()
    candidate = TransferCandidate(
        "r", (TransferPart(FlowId(TransferFlow.LOAD, 0), 1 << 20),)
    )

    assert isinstance(policy.admit(candidate, ReservationBook()), Admit)


def test_unpaced_honors_a_refused_cascade():
    policy = UnpacedPolicy()
    store = FlowId(TransferFlow.STORE, 0)
    refused = TransferCandidate(
        "r", (TransferPart(store, 100),), refused=frozenset({store})
    )

    assert isinstance(policy.admit(refused, ReservationBook()), Skip)
