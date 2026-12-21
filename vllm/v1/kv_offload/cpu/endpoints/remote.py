# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A worker whose CPU rows live in another node's offload region.

This endpoint only holds placement facts. The remote backend that created it owns
the transport: the engines it returns address the rows on the head node.
"""

from __future__ import annotations

from collections.abc import Callable

from vllm.v1.kv_offload.base import CanonicalKVCacheRef
from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.rows import TensorRows


class RemoteCPUEndpoint(CPUEndpoint):
    """This worker's rows inside the head node's CPU offload region."""

    def __init__(
        self,
        cpu_rows: list[TensorRows],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        create_engine: Callable[[bool], CopyEngine],
        on_cleanup: Callable[[], None] | None = None,
    ):
        self._cpu_rows = cpu_rows
        self._blocks_per_chunk = blocks_per_chunk
        self._layer_refs = layer_refs_per_group
        self._create_engine = create_engine
        self._on_cleanup = on_cleanup

    @property
    def cpu_rows(self) -> list[TensorRows]:
        return list(self._cpu_rows)

    @property
    def canonical_layout(self) -> bool:
        return False

    @property
    def blocks_per_chunk(self) -> int:
        return self._blocks_per_chunk

    @property
    def layer_refs_per_group(self) -> list[list[CanonicalKVCacheRef]]:
        return self._layer_refs

    def create_engine(self, device_to_cpu: bool) -> CopyEngine:
        return self._create_engine(device_to_cpu)

    def start(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    def stop(self) -> None:
        pass

    def cleanup(self) -> None:
        on_cleanup, self._on_cleanup = self._on_cleanup, None
        if on_cleanup is not None:
            on_cleanup()
