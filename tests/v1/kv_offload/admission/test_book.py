# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.admission.base import FlowId, TransferFlow
from vllm.v1.kv_offload.admission.book import ReservationBook


def test_book_tracks_each_flow_and_request_separately():
    book = ReservationBook()
    book.reserve("r", FlowId(TransferFlow.LOAD), 32)
    book.reserve("r", FlowId(TransferFlow.STORE), 16)
    book.reserve("s", FlowId(TransferFlow.LOAD), 64)
    tiered = FlowId(TransferFlow.LOAD, 1)
    book.reserve("r", tiered, 8)

    assert book.total_bytes(FlowId(TransferFlow.LOAD)) == 96
    assert book.total_bytes(FlowId(TransferFlow.STORE)) == 16
    assert book.total_bytes(tiered) == 8

    book.release("r", FlowId(TransferFlow.LOAD), 32)

    assert book.total_bytes(FlowId(TransferFlow.LOAD)) == 64
    assert book.total_bytes(FlowId(TransferFlow.STORE)) == 16


def test_book_rejects_release_of_unheld_bytes():
    book = ReservationBook()
    book.reserve("r", FlowId(TransferFlow.LOAD), 16)

    with pytest.raises(AssertionError):
        book.release("r", FlowId(TransferFlow.LOAD), 32)
    with pytest.raises(AssertionError):
        book.release("other", FlowId(TransferFlow.LOAD), 16)


def test_book_ignores_zero_byte_reservations():
    book = ReservationBook()
    book.reserve("r", FlowId(TransferFlow.LOAD), 0)
    book.release("r", FlowId(TransferFlow.LOAD), 0)

    assert book.total_bytes(FlowId(TransferFlow.LOAD)) == 0


def test_book_clear_drops_every_reservation():
    book = ReservationBook()
    book.reserve("r", FlowId(TransferFlow.LOAD), 32)
    book.reserve("r", FlowId(TransferFlow.STORE, 1), 16)

    book.clear()

    assert book.total_bytes(FlowId(TransferFlow.LOAD)) == 0
    assert book.total_bytes(FlowId(TransferFlow.STORE, 1)) == 0
    # A cleared request can reserve again without inheriting old bytes.
    book.reserve("r", FlowId(TransferFlow.LOAD), 8)
    assert book.total_bytes(FlowId(TransferFlow.LOAD)) == 8
