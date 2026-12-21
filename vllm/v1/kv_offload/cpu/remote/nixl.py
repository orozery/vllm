# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL transport for CPU rows that live on the head node."""

from __future__ import annotations

import threading

import msgspec
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint
from vllm.v1.kv_offload.cpu.endpoints.remote import RemoteCPUEndpoint
from vllm.v1.kv_offload.cpu.engines.nixl import (
    NixlAgent,
    NixlCopyEngine,
    NixlEngineConfig,
    NixlRegion,
)
from vllm.v1.kv_offload.cpu.engines.nixl.planning import RegionIndex
from vllm.v1.kv_offload.cpu.engines.nixl.types import ComputeFence
from vllm.v1.kv_offload.cpu.remote.base import (
    RemoteBackend,
    RemoteGeometry,
)
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

logger = init_logger(__name__)

# One config object for bounds, so the index and the engines cannot drift.
_MAX_REQUEST_BYTES = NixlEngineConfig.__dataclass_fields__["max_request_bytes"].default
_MAX_DESCRIPTORS = NixlEngineConfig.__dataclass_fields__["max_descriptors"].default
# Bump when the exported blob's shape changes.
_BLOB_VERSION = 1


def _page_sizes(kv_caches: CanonicalKVCaches) -> dict[int, int]:
    """The copy size of each tensor's pages, one per canonical tensor.

    A padded page is addressed by its padded size but copied at its usable
    size, so the two are kept apart.
    """
    sizes: dict[int, set[int]] = {}
    for refs in kv_caches.group_data_refs:
        for ref in refs:
            sizes.setdefault(ref.tensor_idx, set()).add(ref.page_size_bytes)
    for t_idx, values in sizes.items():
        if len(values) != 1:
            raise ValueError(
                f"cross-node offload needs one page size per KV tensor, "
                f"got {sorted(values)} for tensor {t_idx}"
            )
    return {t_idx: next(iter(values)) for t_idx, values in sizes.items()}


class _EventFence:
    def __init__(self, event: torch.Event):
        self._event = event

    def ready(self) -> bool:
        return self._event.query()


def _record_compute_fence() -> ComputeFence:
    event = torch.Event()
    event.record(torch.accelerator.current_stream())
    return _EventFence(event)


def _release(agent, registration=None, peer: str | None = None) -> None:
    """Release one agent's registration and peer; teardown is best effort."""
    if agent is None:
        return
    if registration is not None:
        try:
            agent.deregister_memory(registration)
        except Exception:
            logger.warning("NIXL deregister_memory failed", exc_info=True)
    if peer is not None:
        try:
            agent.remove_remote_agent(peer)
        except Exception:
            logger.warning("NIXL remove_remote_agent failed", exc_info=True)


def _geometry_key(geometry: RemoteGeometry) -> tuple[int, int, int, int]:
    return (
        geometry.slot_bytes,
        geometry.row_stride,
        geometry.num_chunks,
        geometry.blocks_per_chunk,
    )


def _check_geometry(region: SharedOffloadRegion, geometry: RemoteGeometry) -> None:
    """Reject a geometry that does not describe the region being exported."""
    if geometry.slot_bytes != region.cpu_page_size:
        raise ValueError(
            f"slot_bytes {geometry.slot_bytes} does not match the region's "
            f"{region.cpu_page_size}-byte slot"
        )
    if geometry.num_chunks != region.num_chunks:
        raise ValueError(
            f"num_chunks {geometry.num_chunks} does not match the region's "
            f"{region.num_chunks}"
        )
    if geometry.row_stride * geometry.num_chunks != region.total_size_bytes:
        raise ValueError(
            f"row_stride*num_chunks {geometry.row_stride * geometry.num_chunks} "
            f"does not match the region's {region.total_size_bytes} bytes"
        )


class NixlRemoteBackend(RemoteBackend):
    """The head exports its region; remotes import it and use NIXL engines."""

    def __init__(self, engine_id: str):
        self._engine_id = engine_id
        # Keeps the head's agent and its registration alive until close().
        self._head_agent = None
        self._head_registration = None

    def validate(self) -> None:
        from vllm.distributed import nixl_utils

        if not nixl_utils.is_nixl_available():
            raise NotImplementedError(
                "cross-node CPU offloading requires NIXL to be installed"
            )

    @staticmethod
    def _create_agent(name: str):
        from vllm.distributed import nixl_utils

        return nixl_utils.NixlWrapper(
            name,
            nixl_utils.nixl_agent_config(num_threads=1, capture_telemetry=True),
        )

    def export(self, region: SharedOffloadRegion, geometry: RemoteGeometry) -> bytes:
        if self._head_agent is not None:
            raise RuntimeError("this backend already exported its region")
        _check_geometry(region, geometry)
        agent = self._create_agent(f"{self._engine_id}_head")
        self._head_agent = agent
        try:
            base_tensor = region.base_tensor
            assert base_tensor is not None
            base = base_tensor.data_ptr()
            descs = agent.get_reg_descs(
                [(base, region.total_size_bytes, 0, "")], "DRAM"
            )
            self._head_registration = agent.register_memory(descs, backends=["UCX"])
            return msgspec.msgpack.encode(
                {
                    "version": _BLOB_VERSION,
                    "metadata": agent.get_agent_metadata(),
                    "base": base,
                    "size": region.total_size_bytes,
                    "geometry": _geometry_key(geometry),
                }
            )
        except BaseException:
            self._head_agent = None
            self._head_registration = None
            _release(agent)
            raise

    def close(self) -> None:
        """Release this rank's NIXL registration and agent, once."""
        agent, registration = self._head_agent, self._head_registration
        self._head_agent = None
        self._head_registration = None
        _release(agent, registration)

    def create_endpoint(
        self,
        kv_caches: CanonicalKVCaches,
        geometry: RemoteGeometry,
        rank: int,
        head_blob: bytes,
    ) -> CPUEndpoint:
        # Layout and bounds are checked before anything is registered, so a
        # rejected geometry leaves no live NIXL resource behind.
        page_sizes = _page_sizes(kv_caches)
        device_index = torch.accelerator.current_device_index()
        head = msgspec.msgpack.decode(head_blob)
        if head.get("version") != _BLOB_VERSION:
            raise ValueError(
                f"the head exported blob version {head.get('version')!r}, "
                f"this worker speaks {_BLOB_VERSION}"
            )
        if tuple(head.get("geometry", ())) != _geometry_key(geometry):
            raise ValueError("the head region's geometry differs from this worker's")
        head_base = int(head["base"])
        head_size = int(head["size"])
        if (rank + 1) * geometry.slot_bytes > geometry.row_stride:
            raise ValueError(
                f"rank {rank} does not fit the head's {geometry.row_stride}-byte row"
            )
        cpu_rows: list[TensorRows] = []
        tensor_offset = 0
        for t_idx, kv_tensor in enumerate(kv_caches.tensors):
            page = page_sizes.get(t_idx)
            if page is None:
                raise ValueError(f"KV tensor {t_idx} has no data reference")
            cpu_page = kv_tensor.page_size_bytes * geometry.blocks_per_chunk
            cpu_rows.append(
                TensorRows(
                    base=head_base + geometry.slot_bytes * rank + tensor_offset,
                    stride=geometry.row_stride,
                    size=cpu_page,
                    num_rows=geometry.num_chunks,
                )
            )
            tensor_offset += cpu_page
        if tensor_offset > geometry.slot_bytes:
            raise ValueError(
                f"KV tensor views need {tensor_offset} bytes, more than the "
                f"{geometry.slot_bytes}-byte slot"
            )
        if (
            geometry.slot_bytes * rank
            + (geometry.num_chunks - 1) * geometry.row_stride
            + tensor_offset
            > head_size
        ):
            raise ValueError("this rank's rows fall outside the head's region")

        agent = self._create_agent(f"{self._engine_id}_r{rank}")
        registration = None
        head_name = None
        try:
            registered: set[int] = set()
            regs = []
            for kv_tensor in kv_caches.tensors:
                tensor = kv_tensor.tensor
                if tensor.data_ptr() in registered:
                    continue
                registered.add(tensor.data_ptr())
                stride = tensor.stride(0) * tensor.element_size()
                span = (tensor.shape[0] - 1) * stride + tensor.shape[
                    1
                ] * tensor.element_size()
                regs.append((tensor.data_ptr(), span, device_index, ""))
            if regs:
                registration = agent.register_memory(
                    agent.get_reg_descs(regs, "VRAM"), backends=["UCX"]
                )
            head_name = agent.add_remote_agent(head["metadata"])

            nixl_agent = NixlAgent(agent=agent, lock=threading.Lock())
            regions: list[NixlRegion] = []
            for t_idx, kv_tensor in enumerate(kv_caches.tensors):
                page = page_sizes[t_idx]
                device_page = kv_tensor.page_size_bytes
                base = cpu_rows[t_idx].base
                regions.append(
                    NixlRegion(
                        base=base,
                        # Unused for a row region, which is addressed through
                        # its row and entry strides.
                        stride=device_page,
                        entry_size=page,
                        count=geometry.num_chunks * geometry.blocks_per_chunk,
                        mem_type="DRAM",
                        peer=head_name,
                        remote_base=base,
                        row_stride=geometry.row_stride,
                        entries_per_row=geometry.blocks_per_chunk,
                        entry_stride=device_page,
                    )
                )
                tensor = kv_tensor.tensor
                regions.append(
                    NixlRegion(
                        base=tensor.data_ptr(),
                        stride=tensor.stride(0) * tensor.element_size(),
                        entry_size=page,
                        count=tensor.shape[0],
                        mem_type="VRAM",
                        device_id=device_index,
                    )
                )
            region_tuple = tuple(regions)
            index = RegionIndex(
                region_tuple, nixl_agent, _MAX_REQUEST_BYTES, _MAX_DESCRIPTORS
            )
        except BaseException:
            _release(agent, registration, head_name)
            raise

        def create_engine(device_to_cpu: bool) -> NixlCopyEngine:
            return NixlCopyEngine(
                NixlEngineConfig(
                    agent=nixl_agent,
                    regions=region_tuple,
                    record_compute_fence=_record_compute_fence,
                ),
                device_to_cpu=device_to_cpu,
                index=index,
            )

        def close_endpoint() -> None:
            index.close()
            _release(agent, registration, head_name)

        return RemoteCPUEndpoint(
            cpu_rows=cpu_rows,
            blocks_per_chunk=geometry.blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            create_engine=create_engine,
            on_cleanup=close_endpoint,
        )
