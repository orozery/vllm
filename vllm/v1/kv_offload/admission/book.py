# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reservation accounting for offload transfer flows."""

from vllm.v1.kv_offload.admission.base import FlowId, TransferFlow


class ReservationBook:
    """Bytes each request holds in each transfer flow.

    The book is the mechanism: it records what a flow holds and gives the
    bytes back when the next stage takes them. Every release must match an
    earlier reservation for the same request and flow.
    """

    def __init__(self) -> None:
        self._by_request: dict[str, dict[FlowId, int]] = {}
        # Per-flow totals, kept alongside the per-request amounts so a policy
        # reads them in O(1) rather than over every waiting request.
        self._total: dict[FlowId, int] = {}

    def reserve(self, req_id: str, flow_id: FlowId, num_bytes: int) -> None:
        if num_bytes <= 0:
            return
        held = self._by_request.setdefault(req_id, {})
        held[flow_id] = held.get(flow_id, 0) + num_bytes
        self._total[flow_id] = self._total.get(flow_id, 0) + num_bytes

    def release(self, req_id: str, flow_id: FlowId, num_bytes: int) -> None:
        if num_bytes <= 0:
            return
        held = self._by_request.get(req_id)
        assert held is not None and held.get(flow_id, 0) >= num_bytes, (
            f"Releasing {num_bytes} unheld {flow_id.flow.value} bytes of "
            f"request {req_id!r}"
        )
        held[flow_id] -= num_bytes
        self._total[flow_id] -= num_bytes
        if not any(held.values()):
            del self._by_request[req_id]

    def total_bytes(self, flow_id: FlowId) -> int:
        return self._total.get(flow_id, 0)

    def flow_bytes(self, flow: TransferFlow) -> int:
        """Bytes held across every tier of `flow`."""
        assert isinstance(flow, TransferFlow), (
            "flow_bytes takes a TransferFlow; use total_bytes(FlowId) for one tier"
        )
        return sum(
            held for flow_id, held in self._total.items() if flow_id.flow is flow
        )

    def bytes_for(self, req_id: str, flow_id: FlowId) -> int:
        held = self._by_request.get(req_id)
        return held.get(flow_id, 0) if held is not None else 0

    def request_flow_bytes(self, req_id: str, flow: TransferFlow) -> int:
        """Bytes one request holds across every tier of `flow`."""
        assert isinstance(flow, TransferFlow), (
            "request_flow_bytes takes a TransferFlow; use bytes_for(req, "
            "FlowId) for one tier"
        )
        held = self._by_request.get(req_id)
        if held is None:
            return 0
        return sum(num for flow_id, num in held.items() if flow_id.flow is flow)

    def clear(self) -> None:
        """Drop every reservation, e.g. when the primary tier is reset."""
        self._by_request.clear()
        self._total.clear()
