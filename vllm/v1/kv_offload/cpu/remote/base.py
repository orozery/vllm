# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract for reaching a worker's CPU rows that live on another node.

A backend owns everything transport-specific: how the head exports its region,
how a remote worker imports it, and how the remote worker's device memory is
registered and its engines are built. The spec only chooses roles, exchanges
one opaque blob per rank, and validates the geometry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


@dataclass(frozen=True, slots=True)
class RemoteGeometry:
    """The CPU region geometry every worker of a spanning engine must share."""

    slot_bytes: int
    row_stride: int
    num_chunks: int
    blocks_per_chunk: int


class RemoteBackend(ABC):
    """One transport for CPU rows that live on another node."""

    @abstractmethod
    def validate(self) -> None:
        """Fail construction when the transport cannot run here."""

    @abstractmethod
    def export(self, region: SharedOffloadRegion, geometry: RemoteGeometry) -> bytes:
        """Register the head region and return the blob remotes import."""

    @abstractmethod
    def close(self) -> None:
        """Release this rank's registrations and agents, once."""

    @abstractmethod
    def create_endpoint(
        self,
        kv_caches: CanonicalKVCaches,
        geometry: RemoteGeometry,
        rank: int,
        head_blob: bytes,
    ) -> CPUEndpoint:
        """Register this worker's device memory and build its endpoint."""
