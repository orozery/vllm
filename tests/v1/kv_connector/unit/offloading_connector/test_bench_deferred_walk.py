# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Micro-benchmark: per-step cost of a deferred request's walk + commit versus
re-checking a cached plan (poll + commit, and poll only).

Not for merge: prints BENCH lines with -s.
"""

import threading
import time

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_vllm_config,
    _swa_group,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import as_single_stage, create_request
from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    _mock_mmap_region,
    _parent_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

_BLOCK = 16
_STEPS = 30
_NOT_LIVE = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


def _spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=_BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def _kv_cache_config(layout: str, num_blocks: int) -> KVCacheConfig:
    spec = _spec()
    groups = [make_kv_cache_group(["full"], spec)]
    layers = ["full"]
    if layout == "fa+swa":
        groups.append(_swa_group(["swa"], spec, sliding_window=8 * _BLOCK))
        layers.append("swa")
    tensors = [
        KVCacheTensor(
            size=spec.page_size_bytes * num_blocks,
            layers=[layer],
            layer_stride=spec.page_size_bytes * num_blocks,
            block_stride=spec.page_size_bytes,
        )
        for layer in layers
    ]
    return as_single_stage(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups
        )
    )


def _build(num_keys: int, layout: str, secondary: str):
    vllm_config = _make_vllm_config()
    vllm_config.speculative_config = None
    vllm_config.model_config.max_model_len = num_keys * _BLOCK + _BLOCK
    kv_config = _kv_cache_config(layout, num_blocks=num_keys + 8)
    kv_config.cache_hit_alignment_tokens = None

    num_chunks = 4 * num_keys + 64
    region = _mock_mmap_region(num_chunks)
    lock = threading.RLock()
    primary = CPUPrimaryTierOffloadingManager(num_chunks=num_chunks, mmap_region=region)
    tier = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=_parent_ctx(region.create_kv_memoryview(), lock),
        tier_type="example",
    )
    # A slow tier: promotions stay in flight, so the request keeps deferring.
    tier.submit_load = lambda job_metadata: None
    manager = TieringOffloadingManager(
        lock=lock, primary_tier=primary, secondary_tiers=[tier]
    )
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_config))
    spec.manager = manager
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_config)

    request = create_request(
        num_tokens=num_keys * _BLOCK + 1, block_size=_BLOCK, max_tokens=1
    )
    scheduler.on_new_request(request)
    req_status = scheduler._req_status[request.request_id]
    all_keys = [key for group in req_status.group_states for key in group.offload_keys]

    # Secondary-only keys are the tail of each group's keys.
    secondary_keys: set = set()
    for group in req_status.group_states:
        keys = list(group.offload_keys)
        cut = len(keys) - 1 if secondary == "last" else len(keys) // 2
        secondary_keys.update(keys[cut:])
    resident = [key for key in all_keys if key not in secondary_keys]

    producer = ReqContext("producer")
    manager.on_new_request(producer)
    trigger = StoreTrigger.ON_COMPUTE
    assert manager.prepare_store(resident, producer, trigger=trigger) is not None
    manager.complete_store(resident, producer, trigger=trigger, success=True)
    for key in secondary_keys:
        tier.chunks[key] = True
    manager.on_schedule_end(_NOT_LIVE)
    return scheduler, manager, request, req_status


def _step_end(scheduler, manager):
    scheduler._release_step()
    manager.on_schedule_end(_NOT_LIVE)


@pytest.mark.parametrize("secondary", ["last", "half"])
@pytest.mark.parametrize("layout", ["fa", "fa+swa"])
@pytest.mark.parametrize("num_keys", [64, 512, 4096])
def test_bench_deferred_walk(num_keys, layout, secondary):
    scheduler, manager, request, req_status = _build(num_keys, layout, secondary)

    # Step 1 commits and queues the promotions; later steps stay deferred.
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    _step_end(scheduler, manager)
    ctx = req_status.make_req_context()
    plan = list(manager._req_state[request.request_id].plan_sources)
    assert plan

    walk = 0.0
    for _ in range(_STEPS):
        t0 = time.perf_counter()
        result = scheduler.get_num_new_matched_tokens(request, 0)
        walk += time.perf_counter() - t0
        assert result == (None, False)
        _step_end(scheduler, manager)

    poll_commit = poll = 0.0
    for _ in range(_STEPS):
        t0 = time.perf_counter()
        with manager.lock:
            results = [manager.lookup(key, ctx) for key in plan]
        poll += time.perf_counter() - t0
        assert any(r is not LookupResult.HIT for r in results)
        t0 = time.perf_counter()
        with manager.lock:
            results = [manager.lookup(key, ctx) for key in plan]
            assert manager.commit_hits(plan, ctx) is not None
        poll_commit += time.perf_counter() - t0
        manager.on_schedule_end(_NOT_LIVE)

    ms = 1e3 / _STEPS
    print(
        f"BENCH keys={num_keys} layout={layout} secondary={secondary} "
        f"plan={len(plan)} walk_ms={walk * ms:.3f} "
        f"poll_commit_ms={poll_commit * ms:.3f} poll_ms={poll * ms:.3f} "
        f"saved={1 - poll_commit / walk:.0%}"
    )
