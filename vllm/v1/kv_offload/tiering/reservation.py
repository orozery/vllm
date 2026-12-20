# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reservation accounting for tiered KV transfer flows."""

from enum import Enum


class TransferFlow(Enum):
    """A flow of KV bytes through the offload pipeline."""

    # Secondary tier into the primary tier, ahead of a load.
    PROMOTE = "promote"
    # Primary tier into the GPU, consumed by compute.
    LOAD = "load"
    # GPU into the primary tier, kept for a possible future hit.
    STORE = "store"
    # Primary tier into a secondary tier, staged for a future hit or a peer.
    CASCADE = "cascade"


class ReservationBook:
    """Bytes each request holds in each transfer flow.

    The book is the mechanism: it records what a flow holds and returns it
    when the next stage takes the bytes. Every release must match an earlier
    reserve for the same request and flow.
    """

    def __init__(self) -> None:
        self._by_request: dict[str, dict[TransferFlow, int]] = {}
        self._total: dict[TransferFlow, int] = dict.fromkeys(TransferFlow, 0)

    def reserve(self, req_id: str, flow: TransferFlow, num_bytes: int) -> None:
        if num_bytes <= 0:
            return
        held = self._by_request.setdefault(req_id, dict.fromkeys(TransferFlow, 0))
        held[flow] += num_bytes
        self._total[flow] += num_bytes

    def release(self, req_id: str, flow: TransferFlow, num_bytes: int) -> None:
        if num_bytes <= 0:
            return
        held = self._by_request.get(req_id)
        assert held is not None, (
            f"Releasing {flow.value} bytes of request {req_id!r}, which holds none"
        )
        remaining = held[flow] - num_bytes
        assert remaining >= 0, (
            f"Releasing {num_bytes} unheld {flow.value} bytes of request {req_id!r}"
        )
        held[flow] = remaining
        self._total[flow] -= num_bytes
        if not any(held.values()):
            del self._by_request[req_id]

    def total_bytes(self, flow: TransferFlow) -> int:
        return self._total[flow]

    def bytes_for(self, req_id: str, flow: TransferFlow) -> int:
        held = self._by_request.get(req_id)
        return held[flow] if held is not None else 0

    def clear(self) -> None:
        """Drop every reservation, e.g. when the primary tier is reset."""
        self._by_request.clear()
        self._total = dict.fromkeys(TransferFlow, 0)
