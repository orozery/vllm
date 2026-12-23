# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step 0: what the CPU offload manager's long-lived objects cost the cyclic GC.

Prints "S0| gc_..." lines and asserts no timing. Scratch; not for merging.
"""

import gc
import os
import sys
import time
from collections import Counter, OrderedDict
from typing import Any

import pytest

from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

SMOKE = os.environ.get("S0_SMOKE") == "1"
POLICIES = ("lru", "arc")
SIZES = (1_000, 5_000) if SMOKE else (1_000, 100_000, 1_000_000)
STEPS = 50 if SMOKE else 2000
TRIGGER = StoreTrigger.ON_COMPUTE
CHUNK_TOKENS = 256
HIT_SET = 256
STORE_BATCH = 16
CONTAINER_TYPES = (dict, list, set, OrderedDict)
SCHEDULE_EMPTY = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)
STEP_EMPTY = StepEndContext()
# Small sizes first, so the N=1_000_000 cases run last.
SIZE_PARAMS = [(policy, n) for n in SIZES for policy in POLICIES]


def emit(line: str) -> None:
    print(f"S0| {line}", flush=True)


emit(f"gc_env sys_version={sys.version!r}")
emit(f"gc_env threshold={gc.get_threshold()}")
emit(f"gc_env enabled={gc.isenabled()}")
emit(f"gc_env smoke={SMOKE} sizes={SIZES} steps={STEPS}")


def make_keys(count: int, offset: int = 0) -> list[OffloadKey]:
    return [make_offload_key((offset + i).to_bytes(32, "big"), 0) for i in range(count)]


def make_positions(count: int, offset: int = 0) -> list[int]:
    return [(offset + i + 1) * CHUNK_TOKENS for i in range(count)]


def make_context(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


def populate(
    manager: CPUOffloadingManager,
    keys: list[OffloadKey],
    positions: list[int],
    batch: int = 512,
) -> None:
    """Make every key resident and ready, with no live request state left."""
    for start in range(0, len(keys), batch):
        batch_keys = keys[start : start + batch]
        batch_positions = positions[start : start + batch]
        ctx = make_context(f"populate-{start}")
        for key, position in zip(batch_keys, batch_positions):
            out = manager.prepare_store([key], [position], ctx, trigger=TRIGGER)
            assert out is not None and out.keys_to_store == [key]
            manager.complete_store([key], [position], ctx, trigger=TRIGGER)
        manager.on_request_finished(ctx)


def full_collect_ms() -> float:
    """Minimum of three full collections, in milliseconds."""
    times = []
    for _ in range(3):
        start = time.perf_counter_ns()
        gc.collect()
        times.append(time.perf_counter_ns() - start)
    return min(times) / 1e6


def type_counts() -> Counter[str]:
    return Counter(type(obj).__name__ for obj in gc.get_objects())


def emit_containers(
    cache_policy: str, num_chunks: int, owner: str, obj: object
) -> None:
    for name, value in vars(obj).items():
        if not isinstance(value, CONTAINER_TYPES):
            continue
        emit(
            f"gc_container policy={cache_policy} N={num_chunks} owner={owner} "
            f"attr={name} type={type(value).__name__} len={len(value)} "
            f"tracked={gc.is_tracked(value)}"
        )


def build_store_batches(
    base: int, steps: int
) -> tuple[list[list[OffloadKey]], list[list[int]]]:
    keys = []
    positions = []
    for rep in range(steps):
        offset = base + rep * STORE_BATCH
        keys.append(make_keys(STORE_BATCH, offset))
        positions.append(make_positions(STORE_BATCH, offset))
    return keys, positions


def run_load(
    manager: CPUOffloadingManager,
    label: str,
    hit_keys: list[OffloadKey],
    hit_positions: list[int],
    store_keys: list[list[OffloadKey]],
    store_positions: list[list[int]],
    steps: int,
) -> dict[str, Any]:
    """Run the mixed step under a gc.callbacks timer and return GC totals."""
    counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    ms: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    max_pause = [0.0]
    stack: list[tuple[int, int]] = []

    def hook(phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            stack.append((info["generation"], time.perf_counter_ns()))
            return
        generation, start_ns = stack.pop()
        pause_ms = (time.perf_counter_ns() - start_ns) / 1e6
        counts[generation] += 1
        ms[generation] += pause_ms
        max_pause[0] = max(max_pause[0], pause_ms)

    def mixed_step(rep: int) -> None:
        ctx = make_context(f"{label}-{rep}")
        for key in hit_keys:
            manager.lookup(key, ctx)
        manager.commit_hits(hit_keys, hit_positions, ctx)
        manager.prepare_load(hit_keys, hit_positions, ctx)
        manager.complete_load(hit_keys, ctx)
        keys = store_keys[rep]
        positions = store_positions[rep]
        out = manager.prepare_store(keys, positions, ctx, trigger=TRIGGER)
        assert out is not None
        by_key = dict(zip(keys, positions))
        stored = out.keys_to_store
        manager.complete_store(
            stored, [by_key[key] for key in stored], ctx, trigger=TRIGGER
        )
        manager.on_request_finished(ctx)
        manager.on_schedule_end(SCHEDULE_EMPTY)
        manager.on_step_end(STEP_EMPTY)

    gc.callbacks.append(hook)
    try:
        start_ns = time.perf_counter_ns()
        for rep in range(steps):
            mixed_step(rep)
        loop_ms = (time.perf_counter_ns() - start_ns) / 1e6
    finally:
        gc.callbacks.remove(hook)

    total_ms = sum(ms.values())
    return {
        "loop_ms": loop_ms,
        "counts": counts,
        "ms": ms,
        "total_ms": total_ms,
        "max_pause_ms": max_pause[0],
        "percent": 100.0 * total_ms / loop_ms if loop_ms else 0.0,
    }


def emit_load(
    cache_policy: str,
    num_chunks: int,
    hit_size: int,
    steps: int,
    label: str,
    result: dict[str, Any],
) -> None:
    counts = result["counts"]
    ms = result["ms"]
    emit(
        f"gc_load policy={cache_policy} N={num_chunks} hit_set={hit_size} "
        f"hit_set_sized_by=min(256,N//4) steps={steps} label={label} "
        f"loop_ms={result['loop_ms']:.3f} "
        f"count_gen0={counts[0]} count_gen1={counts[1]} count_gen2={counts[2]} "
        f"ms_gen0={ms[0]:.3f} ms_gen1={ms[1]:.3f} ms_gen2={ms[2]:.3f} "
        f"gc_total_ms={result['total_ms']:.3f} "
        f"gc_percent={result['percent']:.3f} "
        f"max_pause_ms={result['max_pause_ms']:.3f}"
    )


@pytest.mark.parametrize(("cache_policy", "num_chunks"), SIZE_PARAMS)
def test_gc_index_cost(cache_policy: str, num_chunks: int) -> None:
    # 1. Baseline collector state.
    gc.collect()
    base_objs = len(gc.get_objects())
    base_types = type_counts()
    base_ms = full_collect_ms()

    # 2. Fill the cache completely and measure the delta.
    manager = CPUOffloadingManager(num_chunks=num_chunks, cache_policy=cache_policy)
    keys = make_keys(num_chunks)
    positions = make_positions(num_chunks)
    populate(manager, keys, positions)

    objs = len(gc.get_objects())
    ms = full_collect_ms()
    delta_objs = objs - base_objs
    emit(
        f"gc_index policy={cache_policy} N={num_chunks} "
        f"base_objs={base_objs} objs={objs} delta_objs={delta_objs} "
        f"objs_per_chunk={delta_objs / num_chunks:.6f} "
        f"base_ms={base_ms:.3f} ms={ms:.3f} delta_ms={ms - base_ms:.3f}"
    )

    # 3. Types with the largest tracked-object increase.
    after_types = type_counts()
    diffs = [
        (
            after_types[name] - base_types.get(name, 0),
            name,
            base_types.get(name, 0),
            after_types[name],
        )
        for name in after_types
        if after_types[name] - base_types.get(name, 0) > 0
    ]
    diffs.sort(reverse=True)
    for delta, name, before, after in diffs[:8]:
        emit(
            f"gc_type policy={cache_policy} N={num_chunks} type={name} "
            f"before={before} after={after} delta={delta}"
        )

    # 4. Is the index visible to the collector at all?
    sample_chunk = manager._policy.get(keys[0])
    assert sample_chunk is not None
    emit(
        f"gc_tracked policy={cache_policy} N={num_chunks} what=ChunkStatus "
        f"type={type(sample_chunk).__name__} tracked={gc.is_tracked(sample_chunk)}"
    )
    emit(
        f"gc_tracked policy={cache_policy} N={num_chunks} what=offload_key "
        f"type={type(keys[0]).__name__} tracked={gc.is_tracked(keys[0])}"
    )
    emit_containers(cache_policy, num_chunks, "policy", manager._policy)
    emit_containers(cache_policy, num_chunks, "manager", manager)

    # 3b. Residual at the largest size: which per-chunk objects stay tracked.
    if num_chunks == 1_000_000:
        for delta, name, before, after in diffs[:10]:
            emit(
                f"gc_top10 policy={cache_policy} N={num_chunks} type={name} "
                f"before={before} after={after} delta={delta}"
            )

    # Keep the hit keys most-recently-used so the store path never evicts them.
    hit_size = min(HIT_SET, num_chunks // 4)
    hit_keys = keys[:hit_size]
    hit_positions = make_positions(hit_size)
    warm = make_context("warm")
    for _ in range(2):
        manager.prepare_load(hit_keys, hit_positions, warm)
        manager.complete_load(hit_keys, warm)
    manager.on_request_finished(warm)

    base_offset = num_chunks
    store_keys_a, store_pos_a = build_store_batches(base_offset, STEPS)
    store_keys_b, store_pos_b = build_store_batches(
        base_offset + STEPS * STORE_BATCH, STEPS
    )

    # 5. Automatic-collection cost under load.
    auto = run_load(
        manager,
        f"{cache_policy}-{num_chunks}",
        hit_keys,
        hit_positions,
        store_keys_a,
        store_pos_a,
        STEPS,
    )
    emit_load(cache_policy, num_chunks, hit_size, STEPS, "auto", auto)

    # 6. Same load with the populated index frozen out of the collector's reach.
    gc.collect()
    gc.freeze()
    frozen = run_load(
        manager,
        f"{cache_policy}-{num_chunks}-frozen",
        hit_keys,
        hit_positions,
        store_keys_b,
        store_pos_b,
        STEPS,
    )
    emit_load(cache_policy, num_chunks, hit_size, STEPS, "frozen", frozen)
    gc.unfreeze()

    # 7. Drop the manager.
    del manager
    gc.collect()
