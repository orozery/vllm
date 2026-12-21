# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static admission policy: fixed or unbounded windows."""

from typing_extensions import override

from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    Defer,
    ReservationView,
    Skip,
    TransferAdmissionPolicy,
    TransferCandidate,
    TransferFlow,
)


class StaticAdmissionPolicy(TransferAdmissionPolicy):
    """Keep this instance's LOAD flow inside a fixed window, when one is set.

    A transfer that would overflow a busy flow's window is deferred instead of
    falling back to recompute. An idle flow admits whatever it is offered,
    even past the window, so the pipeline always makes progress.
    """

    def __init__(self, window_bytes: int | None = None) -> None:
        if window_bytes is not None and window_bytes <= 0:
            raise ValueError(f"window_bytes must be positive, got {window_bytes}")
        self._window_bytes = window_bytes

    def window_bytes(self) -> int | None:
        """The window bounding this instance's LOAD flow, if one is set."""
        return self._window_bytes

    @override
    def admit(self, candidate: TransferCandidate, book: ReservationView) -> Admission:
        for part in candidate.parts:
            if (
                part.flow_id.flow is TransferFlow.STORE
                and part.flow_id in candidate.refused
            ):
                return Skip()
        load_bytes = sum(
            part.num_bytes
            for part in candidate.parts
            if part.flow_id.flow is TransferFlow.LOAD
        )
        if self._window_bytes is None or not load_bytes:
            return Admit()
        # A request's own held bytes must not block its remaining promotions:
        # its landed data is only consumed once the whole hit is in.
        held = book.flow_bytes(TransferFlow.LOAD) - book.request_flow_bytes(
            candidate.req_id, TransferFlow.LOAD
        )
        if held and held + load_bytes > self._window_bytes:
            return Defer()
        return Admit()
