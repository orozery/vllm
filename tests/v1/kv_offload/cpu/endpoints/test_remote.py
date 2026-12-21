# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the endpoint whose rows live in another node's region."""

from unittest.mock import MagicMock

from vllm.v1.kv_offload.cpu.endpoints.remote import RemoteCPUEndpoint
from vllm.v1.kv_offload.cpu.rows import TensorRows


def test_remote_endpoint_exposes_placement_and_engine_factory() -> None:
    rows = [TensorRows(base=0x1000, stride=64, size=16, num_rows=4)]
    engine = MagicMock()
    calls: list[bool] = []

    def create_engine(device_to_cpu: bool):
        calls.append(device_to_cpu)
        return engine

    endpoint = RemoteCPUEndpoint(
        cpu_rows=rows,
        blocks_per_chunk=2,
        layer_refs_per_group=[],
        create_engine=create_engine,
    )

    assert endpoint.cpu_rows == rows
    assert not endpoint.canonical_layout
    assert endpoint.blocks_per_chunk == 2
    assert endpoint.layer_refs_per_group == []
    assert endpoint.create_engine(device_to_cpu=True) is engine
    assert calls == [True]
    assert endpoint.is_ready()


def test_remote_endpoint_cleanup_runs_once() -> None:
    cleanup = MagicMock()
    endpoint = RemoteCPUEndpoint(
        cpu_rows=[],
        blocks_per_chunk=1,
        layer_refs_per_group=[],
        create_engine=MagicMock(),
        on_cleanup=cleanup,
    )

    endpoint.cleanup()
    endpoint.cleanup()

    cleanup.assert_called_once_with()
