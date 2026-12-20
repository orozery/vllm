# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow


def test_book_tracks_each_flow_and_request_separately():
    book = ReservationBook()
    book.reserve("r", TransferFlow.PROMOTE, 32)
    book.reserve("r", TransferFlow.LOAD, 16)
    book.reserve("s", TransferFlow.PROMOTE, 64)

    assert book.total_bytes(TransferFlow.PROMOTE) == 96
    assert book.total_bytes(TransferFlow.LOAD) == 16

    book.release("r", TransferFlow.PROMOTE, 32)

    assert book.total_bytes(TransferFlow.PROMOTE) == 64
    assert book.total_bytes(TransferFlow.LOAD) == 16


def test_book_rejects_release_of_unheld_bytes():
    book = ReservationBook()
    book.reserve("r", TransferFlow.LOAD, 16)

    with pytest.raises(AssertionError):
        book.release("r", TransferFlow.LOAD, 32)


def test_book_ignores_zero_byte_reservations():
    book = ReservationBook()
    book.reserve("r", TransferFlow.LOAD, 0)
    book.release("r", TransferFlow.LOAD, 0)

    assert book.total_bytes(TransferFlow.LOAD) == 0


def test_book_reports_bytes_for_one_request():
    book = ReservationBook()
    book.reserve("r", TransferFlow.PROMOTE, 32)
    book.reserve("r", TransferFlow.LOAD, 16)
    book.reserve("s", TransferFlow.PROMOTE, 8)

    assert book.bytes_for("r", TransferFlow.PROMOTE) == 32
    assert book.bytes_for("r", TransferFlow.LOAD) == 16
    assert book.bytes_for("s", TransferFlow.PROMOTE) == 8
    assert book.bytes_for("missing", TransferFlow.PROMOTE) == 0


def test_book_clear_drops_every_reservation():
    book = ReservationBook()
    book.reserve("r", TransferFlow.PROMOTE, 32)
    book.reserve("r", TransferFlow.LOAD, 16)

    book.clear()

    assert book.total_bytes(TransferFlow.PROMOTE) == 0
    assert book.total_bytes(TransferFlow.LOAD) == 0
    # A cleared request can reserve again without inheriting old bytes.
    book.reserve("r", TransferFlow.PROMOTE, 8)
    assert book.total_bytes(TransferFlow.PROMOTE) == 8
