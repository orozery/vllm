# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL transport for CPU rows that live on the head node."""

from __future__ import annotations

import threading

import msgspec
import torch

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

_MAX_REQUEST_BYTES = 32 << 20
_MAX_DESCRIPTORS = 8192


class _EventFence:
    def __init__(self, event: torch.Event):
        self._event = event

    def ready(self) -> bool:
        return self._event.query()


def _record_compute_fence() -> ComputeFence:
    event = torch.Event()
    event.record(torch.accelerator.current_stream())
    return _EventFence(event)


class NixlRemoteBackend(RemoteBackend):
    """The head exports its region; remotes import it and use NIXL engines."""

    def __init__(self, engine_id: str):
        self._engine_id = engine_id
        # Keeps the exporter's agent and its registration alive.
        self._head_agent = None  # unref: ignore[unused-attribute]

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
        agent = self._create_agent(f"{self._engine_id}_head")
        base_tensor = region._base
        assert base_tensor is not None
        base = base_tensor.data_ptr()
        descs = agent.get_reg_descs([(base, region.total_size_bytes, 0, "")], "DRAM")
        agent.register_memory(descs, backends=["UCX"])
        self._head_agent = agent
        return msgspec.msgpack.encode(
            {"metadata": agent.get_agent_metadata(), "base": base}
        )

    def create_endpoint(
        self,
        kv_caches: CanonicalKVCaches,
        geometry: RemoteGeometry,
        rank: int,
        head_blob: bytes,
    ) -> CPUEndpoint:
        agent = self._create_agent(f"{self._engine_id}_r{rank}")
        device_index = torch.accelerator.current_device_index()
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
            agent.register_memory(agent.get_reg_descs(regs, "VRAM"), backends=["UCX"])
        head = msgspec.msgpack.decode(head_blob)
        head_name = agent.add_remote_agent(head["metadata"])
        head_base = int(head["base"])

        nixl_agent = NixlAgent(agent=agent, lock=threading.Lock())
        cpu_rows: list[TensorRows] = []
        regions: list[NixlRegion] = []
        page_sizes: dict[int, set[int]] = {}
        for refs in kv_caches.group_data_refs:
            for ref in refs:
                page_sizes.setdefault(ref.tensor_idx, set()).add(ref.page_size_bytes)

        tensor_offset = 0
        for t_idx, kv_tensor in enumerate(kv_caches.tensors):
            device_page = kv_tensor.page_size_bytes
            cpu_page = device_page * geometry.blocks_per_chunk
            base = head_base + geometry.slot_bytes * rank + tensor_offset
            cpu_rows.append(
                TensorRows(
                    base,
                    geometry.row_stride,
                    cpu_page,
                    geometry.num_chunks,
                )
            )
            regions.append(
                NixlRegion(
                    base=base,
                    stride=device_page,
                    entry_size=device_page,
                    count=geometry.num_chunks * geometry.blocks_per_chunk,
                    mem_type="DRAM",
                    peer=head_name,
                    remote_base=base,
                    row_stride=geometry.row_stride,
                    entries_per_row=geometry.blocks_per_chunk,
                )
            )
            sizes = page_sizes.get(t_idx, set())
            if len(sizes) != 1:
                raise ValueError("cross-node offload needs one page size per KV tensor")
            tensor = kv_tensor.tensor
            regions.append(
                NixlRegion(
                    base=tensor.data_ptr(),
                    stride=tensor.stride(0) * tensor.element_size(),
                    entry_size=next(iter(sizes)),
                    count=tensor.shape[0],
                    mem_type="VRAM",
                    device_id=device_index,
                )
            )
            tensor_offset += cpu_page
        if tensor_offset > geometry.slot_bytes:
            raise ValueError(
                f"KV tensor views need {tensor_offset} bytes, more than the "
                f"{geometry.slot_bytes}-byte slot"
            )

        region_tuple = tuple(regions)
        index = RegionIndex(
            region_tuple, nixl_agent, _MAX_REQUEST_BYTES, _MAX_DESCRIPTORS
        )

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

        return RemoteCPUEndpoint(
            cpu_rows=cpu_rows,
            blocks_per_chunk=geometry.blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            create_engine=create_engine,
        )
