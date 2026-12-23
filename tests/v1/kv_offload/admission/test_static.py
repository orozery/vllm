# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.admission.base import (
    Admit,
    Defer,
    FlowId,
    Skip,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook
from vllm.v1.kv_offload.admission.static import StaticAdmissionPolicy

_WINDOW = 64


def _candidate(flow_id: FlowId, num_bytes: int) -> TransferCandidate:
    return TransferCandidate("r", (TransferPart(flow_id, num_bytes),))


def test_static_policy_admits_every_candidate_without_a_window():
    policy = StaticAdmissionPolicy()
    candidate = TransferCandidate(
        "r",
        (
            TransferPart(FlowId(TransferFlow.LOAD), 1 << 40),
            TransferPart(FlowId(TransferFlow.STORE, 0), 1 << 40),
        ),
    )

    assert isinstance(policy.admit(candidate, ReservationBook()), Admit)
    assert policy.window_bytes() is None


def test_static_policy_defers_a_load_past_the_window():
    book = ReservationBook()
    book.reserve("held", FlowId(TransferFlow.LOAD), 32)
    policy = StaticAdmissionPolicy(_WINDOW)
    load = FlowId(TransferFlow.LOAD)

    assert isinstance(policy.admit(_candidate(load, 32), book), Admit)
    assert isinstance(policy.admit(_candidate(load, 48), book), Defer)


def test_static_policy_admits_an_oversized_load_on_an_idle_flow():
    """Windows pace concurrency, not size: an idle flow admits anything."""
    policy = StaticAdmissionPolicy(_WINDOW)

    admission = policy.admit(
        _candidate(FlowId(TransferFlow.LOAD), 4 * _WINDOW), ReservationBook()
    )

    assert isinstance(admission, Admit)


def test_static_policy_ignores_stores_and_reports_its_window():
    book = ReservationBook()
    book.reserve("held", FlowId(TransferFlow.LOAD), _WINDOW)
    policy = StaticAdmissionPolicy(_WINDOW)

    admission = policy.admit(_candidate(FlowId(TransferFlow.STORE, 0), 1 << 20), book)

    assert isinstance(admission, Admit)
    assert policy.window_bytes() == _WINDOW


def test_static_policy_honors_a_refused_cascade():
    policy = StaticAdmissionPolicy()
    store = FlowId(TransferFlow.STORE, 0)
    candidate = TransferCandidate(
        "r", (TransferPart(store, 16),), refused=frozenset({store})
    )

    assert isinstance(policy.admit(candidate, ReservationBook()), Skip)


def test_static_policy_rejects_a_non_positive_window():
    with pytest.raises(ValueError):
        StaticAdmissionPolicy(0)
