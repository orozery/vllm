# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-off benchmark for NIXL posting patterns (scratch branch, not for merge).

Compares, against a real NIXL agent pair on one node:
  A. per-transfer get_xfer_descs + initialize_xfer (the old prototype path)
  B. prepped descriptor lists + make_prepped_xfer (the connector pattern)
  C. the rewritten NixlCopyEngine end to end, same prepped lists.

Run with: pytest -s tests/v1/kv_offload/cpu/engines/test_nixl_bench.py
"""

import threading
import time

import numpy as np
import pytest


class _ReadyFence:
    def ready(self) -> bool:
        return True


def _nixl():
    from vllm.distributed import nixl_utils

    if not nixl_utils.is_nixl_available():
        pytest.skip("NIXL is not installed")
    return nixl_utils


def _wait(agent, handle, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        state = agent.check_xfer_state(handle)
        if state == "DONE":
            return
        if state != "PROC":
            raise RuntimeError(f"unexpected NIXL state: {state}")
        if time.monotonic() > deadline:
            raise TimeoutError("NIXL transfer did not finish")
        time.sleep(1e-4)


def _agents(nu, total: int):
    a = nu.NixlWrapper(
        "bench-a", nu.nixl_agent_config(num_threads=1, capture_telemetry=True)
    )
    b = nu.NixlWrapper(
        "bench-b", nu.nixl_agent_config(num_threads=1, capture_telemetry=True)
    )
    local = np.zeros(total, dtype=np.uint8)
    remote = np.zeros(total, dtype=np.uint8)
    local[:] = np.arange(total, dtype=np.uint8)
    for agent, array in ((a, local), (b, remote)):
        descs = agent.get_reg_descs([(array.ctypes.data, total, 0, "")], "DRAM")
        agent.register_memory(descs)
    # Metadata includes the registered regions, so exchange it after registering.
    remote_name = a.add_remote_agent(b.get_agent_metadata())
    b.add_remote_agent(a.get_agent_metadata())
    return a, b, local, remote, remote_name


def _old_pattern(a, addrs, remote_addrs, remote_name, repeats):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        local = a.get_xfer_descs(addrs, "DRAM")
        remote = a.get_xfer_descs(remote_addrs, "DRAM")
        handle = a.initialize_xfer("WRITE", local, remote, remote_name)
        a.transfer(handle)
        _wait(a, handle)
        a.release_xfer_handle(handle)
        samples.append(time.perf_counter() - started)
    return samples


def _prepped_pattern(a, addrs, remote_addrs, remote_name, repeats):
    local_handle = a.prep_xfer_dlist("NIXL_INIT_AGENT", a.get_xfer_descs(addrs, "DRAM"))
    remote_handle = a.prep_xfer_dlist(
        remote_name, a.get_xfer_descs(remote_addrs, "DRAM")
    )
    ids = list(range(len(addrs)))
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        handle = a.make_prepped_xfer("WRITE", local_handle, ids, remote_handle, ids)
        a.transfer(handle)
        _wait(a, handle)
        a.release_xfer_handle(handle)
        samples.append(time.perf_counter() - started)
    return samples


def _engine_pattern(a, local, remote, remote_name, size, count, repeats):
    from vllm.v1.kv_offload.cpu.engines.nixl import (
        NixlAgent,
        NixlCopyEngine,
        NixlEngineConfig,
        NixlRegion,
    )

    synthetic_base = 0x1000_0000
    engine = NixlCopyEngine(
        NixlEngineConfig(
            agent=NixlAgent(agent=a, lock=threading.Lock()),
            regions=(
                NixlRegion(
                    base=local.ctypes.data,
                    stride=size,
                    entry_size=size,
                    count=count,
                    mem_type="DRAM",
                ),
                NixlRegion(
                    base=synthetic_base,
                    stride=size,
                    entry_size=size,
                    count=count,
                    mem_type="DRAM",
                    peer=remote_name,
                    remote_base=remote.ctypes.data,
                ),
            ),
            record_compute_fence=_ReadyFence,
            timeout_s=60.0,
        ),
        device_to_cpu=True,
    )
    batch = engine.new_batch(count)
    batch.src_ptrs[:] = local.ctypes.data + np.arange(count) * size
    batch.dst_ptrs[:] = synthetic_base + np.arange(count) * size
    batch.sizes[:] = size
    samples = []
    builds = []
    for _ in range(repeats):
        started = time.perf_counter()
        engine.build_requests(batch, count)
        builds.append(time.perf_counter() - started)
        started = time.perf_counter()
        stream = engine.new_stream()
        stream.wait_for_compute()
        stream.submit(batch, count)
        while not stream.done():
            time.sleep(1e-5)
        samples.append(time.perf_counter() - started)
    return samples, builds


def _stats(samples):
    ordered = sorted(samples)
    mean = sum(ordered) / len(ordered)
    p50 = ordered[len(ordered) // 2]
    return mean, p50


@pytest.mark.parametrize(
    "count,size,repeats",
    [
        (1, 4096, 30),
        (64, 4096, 20),
        (1024, 4096, 10),
        (16, 1 << 20, 10),
        (256, 64 << 10, 10),
    ],
)
def test_nixl_patterns(count: int, size: int, repeats: int) -> None:
    nu = _nixl()
    total = count * size
    a, b, local, remote, remote_name = _agents(nu, total)
    addrs = [(local.ctypes.data + i * size, size, 0) for i in range(count)]
    remote_addrs = [(remote.ctypes.data + i * size, size, 0) for i in range(count)]

    old = _old_pattern(a, addrs, remote_addrs, remote_name, repeats)
    prepped = _prepped_pattern(a, addrs, remote_addrs, remote_name, repeats)
    engine, builds = _engine_pattern(
        a, local, remote, remote_name, size, count, repeats
    )

    mib = total / (1 << 20)
    old_mean, old_p50 = _stats(old)
    prep_mean, prep_p50 = _stats(prepped)
    eng_mean, eng_p50 = _stats(engine)
    build_mean, _ = _stats(builds)
    print(
        f"BENCH n={count:<5} size={size:<8} payload={mib:7.1f}MiB "
        f"old mean={old_mean * 1e6:9.1f}us p50={old_p50 * 1e6:9.1f}us "
        f"prepped mean={prep_mean * 1e6:9.1f}us p50={prep_p50 * 1e6:9.1f}us "
        f"build mean={build_mean * 1e6:8.1f}us "
        f"engine mean={eng_mean * 1e6:9.1f}us p50={eng_p50 * 1e6:9.1f}us "
        f"speedup={old_mean / prep_mean:5.2f}x",
        flush=True,
    )
    np.testing.assert_array_equal(remote, local)
