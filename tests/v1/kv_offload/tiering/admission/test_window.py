# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.tiering.admission.backpressure import TierBackpressure
from vllm.v1.kv_offload.tiering.admission.base import (
    Admit,
    Defer,
    FlowId,
    Skip,
    TransferCandidate,
    TransferPart,
)
from vllm.v1.kv_offload.tiering.admission.factory import (
    TransferAdmissionPolicyFactory,
)
from vllm.v1.kv_offload.tiering.admission.static import StaticAdmissionPolicy
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

_WINDOW = 64


def _candidate(num_bytes: int, flow: TransferFlow = TransferFlow.PROMOTE):
    return TransferCandidate("r", (TransferPart(FlowId(flow), num_bytes),))


def _policy(window_bytes: int | None = _WINDOW) -> StaticAdmissionPolicy:
    return StaticAdmissionPolicy(TierBackpressure(), window_bytes)


def test_window_admits_while_the_flow_fits():
    book = ReservationBook()
    book.reserve("other", TransferFlow.PROMOTE, 32)

    assert isinstance(_policy().admit(_candidate(32), book), Admit)


def test_window_defers_when_the_flow_would_overflow():
    book = ReservationBook()
    book.reserve("other", TransferFlow.PROMOTE, 32)

    assert isinstance(_policy().admit(_candidate(33), book), Defer)


def test_window_skips_a_transfer_larger_than_the_window():
    assert isinstance(_policy().admit(_candidate(_WINDOW + 1), ReservationBook()), Skip)


def test_window_counts_each_flow_separately():
    book = ReservationBook()
    book.reserve("other", TransferFlow.LOAD, _WINDOW)

    assert isinstance(_policy().admit(_candidate(_WINDOW), book), Admit)


def test_window_sums_a_candidates_promotion_parts():
    candidate = TransferCandidate(
        "r",
        (
            TransferPart(FlowId(TransferFlow.PROMOTE, 0), 32),
            TransferPart(FlowId(TransferFlow.PROMOTE, 1), 32),
        ),
    )

    assert isinstance(_policy().admit(candidate, ReservationBook()), Admit)


def test_unset_window_admits_every_promotion():
    book = ReservationBook()
    book.reserve("other", TransferFlow.PROMOTE, _WINDOW)

    assert isinstance(_policy(None).admit(_candidate(_WINDOW * 2), book), Admit)


def test_window_is_selected_from_extra_config():
    policy = TransferAdmissionPolicyFactory.create_policy(
        {"promotion_window_bytes": "64"}
    )

    assert isinstance(policy, StaticAdmissionPolicy)
    assert isinstance(policy.admit(_candidate(64), ReservationBook()), Admit)


def test_window_rejects_a_non_positive_size():
    with pytest.raises(ValueError, match="window_bytes must be positive"):
        _policy(0)
