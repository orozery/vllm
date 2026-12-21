# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the NIXL remote backend and its transport."""

import pytest
import torch

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
)
from vllm.v1.kv_offload.cpu.remote.base import RemoteGeometry
from vllm.v1.kv_offload.cpu.remote.nixl import (
    NixlRemoteBackend,
    _geometry_key,
    _page_sizes,
)

_PAGE = 128


def _caches(padded: int = _PAGE, unpadded: int = _PAGE) -> CanonicalKVCaches:
    return CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=torch.zeros(4, padded, dtype=torch.int8),
                page_size_bytes=padded,
            )
        ],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=unpadded)]],
    )


def _geometry(**overrides) -> RemoteGeometry:
    values = dict(slot_bytes=1024, row_stride=2048, num_chunks=2, blocks_per_chunk=4)
    values.update(overrides)
    return RemoteGeometry(**values)


def _head_blob(geometry: RemoteGeometry, base: int = 0x1000, size: int = 4096) -> bytes:
    import msgspec

    return msgspec.msgpack.encode(
        {
            "version": 1,
            "metadata": b"meta",
            "base": base,
            "size": size,
            "geometry": _geometry_key(geometry),
        }
    )


def test_usable_page_size_is_the_copy_size() -> None:
    assert _page_sizes(_caches(padded=128, unpadded=128)) == {0: 128}


def test_padded_page_keeps_its_usable_size() -> None:
    """A padded page is copied at its usable size and addressed by its stride."""
    assert _page_sizes(_caches(padded=128, unpadded=96)) == {0: 96}


def test_shared_tensor_pages_must_agree() -> None:
    caches = _caches(padded=128, unpadded=128)
    caches.group_data_refs.append(
        [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=64)]
    )
    with pytest.raises(ValueError, match="one page size per KV tensor"):
        _page_sizes(caches)


class FakeNixlAgent:
    """NIXL agent stand-in that records what the backend does to it."""

    def __init__(self) -> None:
        self.registered: list[list] = []
        self.deregistered: list = []
        self.peers: list[bytes] = []
        self.removed: list[str] = []
        self.prepped: list[dict] = []
        self.released: list[dict] = []

    def get_reg_descs(self, descs, mem_type):
        return list(descs)

    def register_memory(self, descs, backends=None):
        handle = object()
        self.registered.append(descs)
        return handle

    def deregister_memory(self, handle):
        self.deregistered.append(handle)

    def get_agent_metadata(self):
        return b"meta"

    def add_remote_agent(self, metadata):
        self.peers.append(metadata)
        return "head"

    def remove_remote_agent(self, peer):
        self.removed.append(peer)

    def get_xfer_descs(self, descs, mem_type):
        return list(descs)

    def prep_xfer_dlist(self, agent_name, xfer):
        handle = {"agent": agent_name, "descs": list(xfer)}
        self.prepped.append(handle)
        return handle

    def release_dlist_handle(self, handle):
        self.released.append(handle)


def _fake_backend(monkeypatch) -> tuple[NixlRemoteBackend, dict[str, FakeNixlAgent]]:
    agents: dict[str, FakeNixlAgent] = {}

    def create(name: str) -> FakeNixlAgent:
        return agents.setdefault(name, FakeNixlAgent())

    monkeypatch.setattr(NixlRemoteBackend, "_create_agent", staticmethod(create))
    return NixlRemoteBackend("eng"), agents


def _region(base: int, size: int, num_chunks: int, slot: int):
    from types import SimpleNamespace

    return SimpleNamespace(
        base_tensor=None,
        total_size_bytes=size,
        cpu_page_size=slot,
        num_chunks=num_chunks,
    )


def test_export_registers_the_head_region_and_publishes_its_extent(monkeypatch) -> None:
    import msgspec

    backend, agents = _fake_backend(monkeypatch)
    tensor = torch.zeros(16, dtype=torch.int8)
    region = _region(base=0, size=16, num_chunks=1, slot=16)
    region.base_tensor = tensor
    geometry = _geometry(slot_bytes=16, row_stride=16, num_chunks=1)

    blob = backend.export(region, geometry)

    head = agents["eng_head"]
    assert head.registered == [[(tensor.data_ptr(), 16, 0, "")]]
    published = msgspec.msgpack.decode(blob)
    assert published["base"] == tensor.data_ptr()
    assert published["size"] == 16
    assert tuple(published["geometry"]) == _geometry_key(geometry)
    assert published["version"] == 1

    with pytest.raises(RuntimeError, match="already exported"):
        backend.export(region, geometry)

    backend.close()
    assert head.deregistered
    backend.close()
    assert len(head.deregistered) == 1


def test_export_rejects_a_geometry_that_misses_the_region(monkeypatch) -> None:
    backend, _ = _fake_backend(monkeypatch)
    tensor = torch.zeros(16, dtype=torch.int8)
    region = _region(base=0, size=16, num_chunks=1, slot=16)
    region.base_tensor = tensor

    with pytest.raises(ValueError, match="slot_bytes"):
        backend.export(region, _geometry(slot_bytes=32, row_stride=16, num_chunks=1))


def test_create_endpoint_places_rows_in_this_ranks_slot(monkeypatch) -> None:
    backend, agents = _fake_backend(monkeypatch)
    geometry = _geometry()
    caches = _caches()

    endpoint = backend.create_endpoint(
        caches, geometry, rank=1, head_blob=_head_blob(geometry)
    )

    (row,) = endpoint.cpu_rows
    base = 0x1000 + geometry.slot_bytes
    assert (row.base, row.stride, row.size, row.num_rows) == (base, 2048, 512, 2)
    agent = agents["eng_r1"]
    assert agent.peers == [b"meta"]
    remote = next(p for p in agent.prepped if p["agent"] == "head")
    assert remote["descs"][0][0] == base
    assert remote["descs"][4][0] == base + 2048
    assert remote["descs"][:2] == [(base, 128, 0), (base + 128, 128, 0)]

    endpoint.cleanup()
    assert agent.removed == ["head"]
    assert len(agent.deregistered) == 1
    assert len(agent.released) == 2


def test_padded_page_is_addressed_by_its_stride(monkeypatch) -> None:
    backend, agents = _fake_backend(monkeypatch)
    geometry = _geometry()
    caches = _caches(padded=128, unpadded=96)

    endpoint = backend.create_endpoint(
        caches, geometry, rank=0, head_blob=_head_blob(geometry)
    )

    remote = next(p for p in agents["eng_r0"].prepped if p["agent"] == "head")
    assert remote["descs"][:2] == [(0x1000, 96, 0), (0x1000 + 128, 96, 0)]
    endpoint.cleanup()


def test_create_endpoint_rejects_a_rank_outside_the_row(monkeypatch) -> None:
    backend, _ = _fake_backend(monkeypatch)
    geometry = _geometry(slot_bytes=1024, row_stride=1024)

    with pytest.raises(ValueError, match="does not fit"):
        backend.create_endpoint(
            _caches(), geometry, rank=1, head_blob=_head_blob(geometry)
        )


def test_create_endpoint_rejects_another_geometry(monkeypatch) -> None:
    backend, _ = _fake_backend(monkeypatch)

    with pytest.raises(ValueError, match="geometry differs"):
        backend.create_endpoint(
            _caches(),
            _geometry(),
            rank=0,
            head_blob=_head_blob(_geometry(row_stride=4096)),
        )


def test_create_endpoint_rejects_an_unknown_blob_version(monkeypatch) -> None:
    import msgspec

    backend, _ = _fake_backend(monkeypatch)
    geometry = _geometry()
    blob = msgspec.msgpack.encode(
        {
            "version": 0,
            "metadata": b"meta",
            "base": 0x1000,
            "size": 4096,
            "geometry": _geometry_key(geometry),
        }
    )

    with pytest.raises(ValueError, match="blob version"):
        backend.create_endpoint(_caches(), geometry, rank=0, head_blob=blob)


def test_nixl_is_selected_through_its_remote_backend() -> None:
    from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
    from vllm.v1.kv_offload.cpu.remote.factory import RemoteBackendFactory

    backend = RemoteBackendFactory.create("nixl", engine_id="test")
    assert isinstance(backend, NixlRemoteBackend)
    # Only the backend is a selectable mechanism; the engine is its internals.
    with pytest.raises(ValueError, match="Unknown copy mechanism"):
        CopyEngineFactory.get_engine("nixl")
