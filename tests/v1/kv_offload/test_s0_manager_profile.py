# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scratch profile of CPUOffloadingManager scheduler-thread CPU cost.

Step 0 measurement for the Rust port: how manager time splits between chunk
bookkeeping (cache policy, chunk status) and the rest. Prints "S0| " lines and
asserts no timing. Not intended to be merged.
"""

import cProfile
import os
import pstats
import statistics
import time
import tracemalloc
from collections.abc import Callable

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
TRIGGER = StoreTrigger.ON_COMPUTE
CHUNK_TOKENS = 256
ROUNDS = 1 if SMOKE else 9
KEY_SIZES = (16,) if SMOKE else (16, 256, 4096)
STORE_BATCHES = (1,) if SMOKE else (1, 16, 256)
CAPACITY = 256 if SMOKE else 65536
PROFILE_REPS = 5 if SMOKE else 200
PROFILE_KEYS = 16 if SMOKE else 256
PROFILE_STORE_BATCH = 1 if SMOKE else 16
LIVE_REQUESTS = 16 if SMOKE else 256
INDEX_CHUNKS = 10_000 if SMOKE else 1_000_000
BUCKETS = (
    "policy",
    "manager",
    "retention_hints",
    "kv_offload_other",
    "builtins_and_other",
)
SCHEDULE_EMPTY = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)
STEP_EMPTY = StepEndContext()


def emit(line: str) -> None:
    print(f"S0| {line}", flush=True)


def make_keys(count: int, offset: int = 0) -> list[OffloadKey]:
    return [make_offload_key((offset + i).to_bytes(32, "big"), 0) for i in range(count)]


def make_positions(count: int, offset: int = 0) -> list[int]:
    return [(offset + i + 1) * CHUNK_TOKENS for i in range(count)]


def make_context(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


def bench(
    fn: Callable[[], None],
    setup: Callable[[], None] | None = None,
    rounds: int = ROUNDS,
) -> tuple[float, float]:
    """Return (min, median) of one fn() call in microseconds."""
    samples: list[int] = []
    for _ in range(rounds):
        if setup is not None:
            setup()
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - start)
    samples.sort()
    return min(samples) / 1000.0, statistics.median(samples) / 1000.0


def emit_bench(
    label: str, result: tuple[float, float], nkeys: int | None = None
) -> None:
    low, median = result
    line = f"{label}: min={low:.2f}us median={median:.2f}us"
    if nkeys is not None:
        line += f" ns/key={median * 1000.0 / nkeys:.1f}"
    emit(line)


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


class _StoreDriver:
    """Fresh keys per round; the pending completion is flushed untimed."""

    def __init__(
        self,
        manager: CPUOffloadingManager,
        batch: int,
        tag: str,
        base_offset: int = 0,
    ) -> None:
        self.manager = manager
        self.batch = batch
        self.tag = tag
        self.next_offset = base_offset
        self.keys: list[OffloadKey] = []
        self.positions: list[int] = []
        self.ctx: ReqContext | None = None
        self.out = None
        self.entry: tuple[list[OffloadKey], list[int], ReqContext] | None = None

    def flush(self) -> None:
        if self.out is not None:
            self.resolve()
        if self.entry is None:
            return
        keys, positions, ctx = self.entry
        self.entry = None
        self.manager.complete_store(keys, positions, ctx, trigger=TRIGGER)
        self.manager.on_request_finished(ctx)

    def setup_fresh(self) -> None:
        self.flush()
        offset = self.next_offset
        self.next_offset += self.batch
        self.keys = make_keys(self.batch, offset)
        self.positions = make_positions(self.batch, offset)
        self.ctx = make_context(f"{self.tag}-{offset}")

    def prepare_store(self) -> None:
        assert self.ctx is not None
        self.out = self.manager.prepare_store(
            self.keys, self.positions, self.ctx, trigger=TRIGGER
        )
        assert self.out is not None

    def resolve(self) -> None:
        by_key = dict(zip(self.keys, self.positions))
        stored = self.out.keys_to_store
        self.entry = (stored, [by_key[key] for key in stored], self.ctx)
        self.out = None

    def complete_store(self) -> None:
        assert self.entry is not None
        keys, positions, ctx = self.entry
        self.entry = None
        self.manager.complete_store(keys, positions, ctx, trigger=TRIGGER)

    def setup_prepared(self) -> None:
        self.flush()
        self.setup_fresh()
        self.prepare_store()
        self.resolve()


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("num_keys", KEY_SIZES)
def test_hit_path(cache_policy: str, num_keys: int) -> None:
    manager = CPUOffloadingManager(num_chunks=2 * num_keys, cache_policy=cache_policy)
    keys = make_keys(num_keys)
    positions = make_positions(num_keys)
    populate(manager, keys, positions)

    counter = [0]
    cell: dict[str, ReqContext] = {}

    def setup_ctx() -> None:
        counter[0] += 1
        cell["ctx"] = make_context(f"hit-{cache_policy}-{num_keys}-{counter[0]}")

    def lookup_all() -> None:
        for key in keys:
            manager.lookup(key, cell["ctx"])

    def commit_all() -> None:
        manager.commit_hits(keys, positions, cell["ctx"])

    def prepare_load_all() -> None:
        manager.prepare_load(keys, positions, cell["ctx"])

    def setup_loaded() -> None:
        setup_ctx()
        manager.prepare_load(keys, positions, cell["ctx"])

    def complete_load_all() -> None:
        manager.complete_load(keys, cell["ctx"])

    prefix = f"hit_path policy={cache_policy} N={num_keys}"
    emit_bench(f"{prefix} lookup", bench(lookup_all, setup_ctx), num_keys)
    emit_bench(f"{prefix} commit_hits", bench(commit_all, setup_ctx), num_keys)
    emit_bench(f"{prefix} prepare_load", bench(prepare_load_all, setup_ctx), num_keys)
    emit_bench(
        f"{prefix} complete_load", bench(complete_load_all, setup_loaded), num_keys
    )


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("batch", STORE_BATCHES)
def test_store_path(cache_policy: str, batch: int) -> None:
    capacity = CAPACITY
    manager = CPUOffloadingManager(num_chunks=capacity, cache_policy=cache_policy)
    populate(manager, make_keys(capacity), make_positions(capacity))

    full = _StoreDriver(manager, batch, f"store-{cache_policy}-{batch}", capacity)
    prefix = f"store_path policy={cache_policy} K={batch} cache_full"

    emit_bench(
        f"{prefix} prepare_store", bench(full.prepare_store, full.setup_fresh), batch
    )
    full.flush()
    emit_bench(
        f"{prefix} complete_store",
        bench(full.complete_store, full.setup_prepared),
        batch,
    )

    empty_manager = CPUOffloadingManager(num_chunks=capacity, cache_policy=cache_policy)
    empty = _StoreDriver(empty_manager, batch, f"empty-{cache_policy}-{batch}")
    prefix = f"store_path policy={cache_policy} K={batch} cache_empty"

    emit_bench(
        f"{prefix} prepare_store", bench(empty.prepare_store, empty.setup_fresh), batch
    )
    empty.flush()
    emit_bench(
        f"{prefix} complete_store",
        bench(empty.complete_store, empty.setup_prepared),
        batch,
    )


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("num_keys", KEY_SIZES)
def test_request_lifecycle(cache_policy: str, num_keys: int) -> None:
    manager = CPUOffloadingManager(num_chunks=2 * num_keys, cache_policy=cache_policy)
    keys = make_keys(num_keys)
    positions = make_positions(num_keys)
    populate(manager, keys, positions)

    counter = [0]
    cell: dict[str, ReqContext] = {}

    def setup_new() -> None:
        counter[0] += 1
        cell["ctx"] = make_context(f"new-{cache_policy}-{num_keys}-{counter[0]}")

    def new_request() -> None:
        manager.on_new_request(cell["ctx"])

    def setup_loaded() -> None:
        counter[0] += 1
        ctx = make_context(f"loaded-{cache_policy}-{num_keys}-{counter[0]}")
        cell["ctx"] = ctx
        manager.on_new_request(ctx)
        for key in keys:
            manager.lookup(key, ctx)
        manager.commit_hits(keys, positions, ctx)
        manager.prepare_load(keys, positions, ctx)
        manager.complete_load(keys, ctx)

    def finish_request() -> None:
        manager.on_request_finished(cell["ctx"])

    prefix = f"request_lifecycle policy={cache_policy} N={num_keys}"
    emit_bench(f"{prefix} on_new_request", bench(new_request, setup_new))
    emit_bench(
        f"{prefix} on_request_finished",
        bench(finish_request, setup_loaded),
        num_keys,
    )


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_step_overhead(cache_policy: str) -> None:
    manager = CPUOffloadingManager(num_chunks=1024, cache_policy=cache_policy)
    for index in range(LIVE_REQUESTS):
        manager.on_new_request(make_context(f"live-{cache_policy}-{index}"))

    def one_step() -> None:
        manager.on_schedule_end(SCHEDULE_EMPTY)
        manager.on_step_end(STEP_EMPTY)

    emit_bench(
        f"step_overhead policy={cache_policy} live_requests={LIVE_REQUESTS} "
        "on_schedule_end+on_step_end",
        bench(one_step),
    )


def _bucket_for(filename: str) -> str:
    path = filename.replace("\\", "/")
    if "/vllm/v1/kv_offload/cpu/policies/" in path:
        return "policy"
    if path.endswith("vllm/v1/kv_offload/cpu/manager.py"):
        return "manager"
    if path.endswith("vllm/v1/kv_offload/cpu/retention.py") or path.endswith(
        "vllm/v1/kv_offload/cpu/hints.py"
    ):
        return "retention_hints"
    if "vllm/v1/kv_offload/" in path:
        return "kv_offload_other"
    return "builtins_and_other"


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_profile_buckets(cache_policy: str) -> None:
    capacity = CAPACITY
    hit_keys = make_keys(PROFILE_KEYS)
    hit_positions = make_positions(PROFILE_KEYS)
    store_reps = PROFILE_REPS
    store_batch = PROFILE_STORE_BATCH
    manager = CPUOffloadingManager(num_chunks=capacity, cache_policy=cache_policy)
    populate(manager, make_keys(capacity), make_positions(capacity))

    warm = make_context("warm")
    for _ in range(2):
        manager.prepare_load(hit_keys, hit_positions, warm)
        manager.complete_load(hit_keys, warm)
    manager.on_request_finished(warm)

    store_keys = [
        make_keys(store_batch, capacity + rep * store_batch)
        for rep in range(store_reps)
    ]
    store_positions = [
        make_positions(store_batch, capacity + rep * store_batch)
        for rep in range(store_reps)
    ]

    def mixed_step(rep: int) -> None:
        ctx = make_context(f"profile-{cache_policy}-{rep}")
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

    profiler = cProfile.Profile()
    profiler.enable()
    try:
        for rep in range(store_reps):
            mixed_step(rep)
    finally:
        profiler.disable()

    stats = pstats.Stats(profiler).stats
    bucket_seconds = {name: 0.0 for name in BUCKETS}
    entries: list[tuple[float, str, int, str, int]] = []
    total = 0.0
    for (filename, line, func), entry in stats.items():
        tottime = entry[2]
        ncalls = entry[1]
        bucket_seconds[_bucket_for(filename)] += tottime
        total += tottime
        entries.append((tottime, filename, line, func, ncalls))

    for name in BUCKETS:
        seconds = bucket_seconds[name]
        percent = 100.0 * seconds / total if total else 0.0
        emit(
            f"profile policy={cache_policy} bucket={name} "
            f"seconds={seconds:.6f} percent={percent:.2f}"
        )

    entries.sort(key=lambda item: item[0], reverse=True)
    for tottime, filename, line, func, ncalls in entries[:15]:
        emit(
            f"profile policy={cache_policy} top "
            f"{filename}:{line}({func}) tottime={tottime:.6f} ncalls={ncalls}"
        )


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_index_memory(cache_policy: str) -> None:
    num_chunks = INDEX_CHUNKS
    keys = make_keys(num_chunks)
    positions = make_positions(num_chunks)

    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot()
        manager = CPUOffloadingManager(num_chunks=num_chunks, cache_policy=cache_policy)
        populate(manager, keys, positions)
        after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    total_bytes = sum(stat.size_diff for stat in after.compare_to(before, "filename"))
    emit(
        f"index_memory policy={cache_policy} N={num_chunks} "
        f"total_bytes={total_bytes} "
        f"bytes_per_chunk={total_bytes / num_chunks:.2f}"
    )
