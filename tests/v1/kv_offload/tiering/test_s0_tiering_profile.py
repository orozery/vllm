# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scratch profile of TieringOffloadingManager scheduler-thread CPU cost.

Step 0 measurement for the Rust port: what the tiering layer adds on the
scheduler thread over the primary CPUOffloadingManager it composes. The primary
is a CPUPrimaryTierOffloadingManager and the one secondary tier is the
in-memory ExampleSecondaryTierManager. Prints "S0| " lines and asserts no
timing. Not intended to be merged.
"""

import cProfile
import os
import pstats
import statistics
import threading
import time
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

SMOKE = os.environ.get("S0_SMOKE") == "1"
POLICIES = ("lru", "arc")
TRIGGER = StoreTrigger.ON_COMPUTE
CHUNK_TOKENS = 256
CAPACITY = 256 if SMOKE else 65536
ROUNDS = 1 if SMOKE else 9
KEY_SIZES = (16,) if SMOKE else (16, 256, 4096)
STORE_BATCHES = (1,) if SMOKE else (1, 16, 256)
PROFILE_REPS = 5 if SMOKE else 200
PROFILE_KEYS = 16 if SMOKE else 256
PROFILE_STORE_BATCH = 1 if SMOKE else 16
PROMOTION_REPS = 5 if SMOKE else 50
PROMOTION_KEYS = 16 if SMOKE else 256
LIVE_REQUESTS = 16 if SMOKE else 256
BUCKETS = (
    "policy",
    "cpu_manager",
    "tiering_manager",
    "secondary_tier",
    "kv_offload_other",
    "metrics",
    "builtins_and_other",
)
TIERING_MANAGER_FILES = (
    "vllm/v1/kv_offload/tiering/manager.py",
    "vllm/v1/kv_offload/tiering/backpressure.py",
    "vllm/v1/kv_offload/tiering/metrics.py",
    "vllm/v1/kv_offload/tiering/base.py",
)
SCHEDULE_EMPTY = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)
STEP_EMPTY = StepEndContext()
_MOCK_OFFLOADING_SPEC = MagicMock()


def emit(line: str) -> None:
    print(f"S0| {line}", flush=True)


def make_keys(count: int, offset: int = 0) -> list[OffloadKey]:
    return [make_offload_key((offset + i).to_bytes(32, "big"), 0) for i in range(count)]


def make_positions(count: int, offset: int = 0) -> list[int]:
    return [(offset + i + 1) * CHUNK_TOKENS for i in range(count)]


def make_context(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


def mock_mmap_region(num_chunks: int, row_bytes: int = 16):
    mock = MagicMock()
    view = memoryview(torch.zeros((num_chunks, row_bytes), dtype=torch.int8).numpy())
    mock.create_kv_memoryview.return_value = view
    return mock


def build_manager(
    cache_policy: str, num_chunks: int, lock: threading.Lock
) -> TieringOffloadingManager:
    """A tiering manager over a CPU primary and one in-memory secondary tier."""
    region = mock_mmap_region(num_chunks)
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=num_chunks, mmap_region=region, cache_policy=cache_policy
    )
    parent_ctx = ParentContext(lock, primary.get_kv_memoryview())
    tier = ExampleSecondaryTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=parent_ctx,
        tier_type="example",
    )
    return TieringOffloadingManager(
        lock=lock, primary_tier=primary, secondary_tiers=[tier]
    )


def one_step(manager: TieringOffloadingManager) -> None:
    """The pair of manager calls one scheduler step makes."""
    manager.on_schedule_end(SCHEDULE_EMPTY)
    manager.on_step_end(STEP_EMPTY)


def drive_until_idle(manager: TieringOffloadingManager, min_steps: int = 0) -> int:
    """Run steps until no cascade or promotion job is outstanding.

    A promotion queued by commit_hits() is not a job yet and
    has_pending_work() does not see it, so its first step is forced.
    """
    steps = 0
    while steps < min_steps or manager.has_pending_work():
        one_step(manager)
        steps += 1
        assert steps <= 100, "tiered transfer jobs did not settle"
    return steps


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


def bench_steps(
    fn: Callable[[], int],
    setup: Callable[[], None],
    rounds: int = ROUNDS,
) -> tuple[float, float, int]:
    """Return (min, median) microseconds of fn() and the steps it took."""
    samples: list[int] = []
    counts: list[int] = []
    for _ in range(rounds):
        setup()
        start = time.perf_counter_ns()
        counts.append(fn())
        samples.append(time.perf_counter_ns() - start)
    samples.sort()
    return min(samples) / 1000.0, statistics.median(samples) / 1000.0, max(counts)


def summarize(samples: list[int]) -> tuple[float, float]:
    ordered = sorted(samples)
    return ordered[0] / 1000.0, statistics.median(ordered) / 1000.0


def emit_bench(
    label: str, result: tuple[float, float], nkeys: int | None = None
) -> None:
    low, median = result
    line = f"{label}: min={low:.2f}us median={median:.2f}us"
    if nkeys is not None:
        line += f" ns/key={median * 1000.0 / nkeys:.1f}"
    emit(line)


def populate(
    manager: TieringOffloadingManager,
    keys: list[OffloadKey],
    positions: list[int],
    batch: int = 512,
) -> None:
    """Make every key resident and ready, with no live request state left."""
    for start in range(0, len(keys), batch):
        batch_keys = keys[start : start + batch]
        batch_positions = positions[start : start + batch]
        ctx = make_context(f"populate-{start}")
        manager.on_new_request(ctx)
        out = manager.prepare_store(batch_keys, batch_positions, ctx, trigger=TRIGGER)
        assert out is not None
        assert len(out.keys_to_store) == len(batch_keys)
        manager.complete_store(batch_keys, batch_positions, ctx, trigger=TRIGGER)
        drive_until_idle(manager)
        manager.on_request_finished(ctx)


class _StoreDriver:
    """Fresh keys per round; the timed completion is drained separately."""

    def __init__(
        self,
        manager: TieringOffloadingManager,
        batch: int,
        tag: str,
        base_offset: int,
    ) -> None:
        self.manager = manager
        self.batch = batch
        self.tag = tag
        self.next_offset = base_offset
        self.keys: list[OffloadKey] = []
        self.positions: list[int] = []
        self.ctx: ReqContext | None = None
        self.out = None
        self.entry: tuple[list[OffloadKey], list[int]] | None = None

    def finish_request(self) -> None:
        if self.ctx is not None:
            self.manager.on_request_finished(self.ctx)
            self.ctx = None

    def setup_fresh(self) -> None:
        self.finish_request()
        offset = self.next_offset
        self.next_offset += self.batch
        self.keys = make_keys(self.batch, offset)
        self.positions = make_positions(self.batch, offset)
        self.ctx = make_context(f"{self.tag}-{offset}")
        self.manager.on_new_request(self.ctx)

    def prepare_store(self) -> None:
        assert self.ctx is not None
        self.out = self.manager.prepare_store(
            self.keys, self.positions, self.ctx, trigger=TRIGGER
        )
        assert self.out is not None

    def resolve(self) -> None:
        by_key = dict(zip(self.keys, self.positions))
        stored = self.out.keys_to_store
        self.entry = (stored, [by_key[key] for key in stored])
        self.out = None

    def complete_store(self) -> None:
        assert self.entry is not None and self.ctx is not None
        keys, positions = self.entry
        self.entry = None
        self.manager.complete_store(keys, positions, self.ctx, trigger=TRIGGER)


def bench_store_rounds(
    driver: _StoreDriver, rounds: int = ROUNDS
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Time prepare/complete separately and the cascade drain after each."""
    prepare: list[int] = []
    complete: list[int] = []
    drain: list[int] = []
    steps: list[int] = []
    for _ in range(rounds):
        driver.setup_fresh()
        start = time.perf_counter_ns()
        driver.prepare_store()
        prepare.append(time.perf_counter_ns() - start)
        driver.resolve()
        start = time.perf_counter_ns()
        driver.complete_store()
        complete.append(time.perf_counter_ns() - start)
        start = time.perf_counter_ns()
        steps.append(drive_until_idle(driver.manager))
        drain.append(time.perf_counter_ns() - start)
        driver.finish_request()
    return prepare, complete, drain, steps


class _PromotionDriver:
    """Fresh manager per round; the keys end up only in the secondary tier."""

    def __init__(
        self,
        cache_policy: str,
        num_keys: int,
        lock: threading.Lock,
        tag: str,
    ) -> None:
        self.cache_policy = cache_policy
        self.num_keys = num_keys
        self.lock = lock
        self.tag = tag
        self.round = 0
        self.manager: TieringOffloadingManager | None = None
        self.keys = make_keys(num_keys)
        self.positions = make_positions(num_keys)
        self.ctx: ReqContext | None = None

    def build(self) -> None:
        if self.manager is not None:
            self.manager.shutdown()
        self.round += 1
        manager = build_manager(self.cache_policy, self.num_keys, self.lock)
        self.manager = manager
        store_ctx = make_context(f"{self.tag}-store-{self.round}")
        manager.on_new_request(store_ctx)
        out = manager.prepare_store(
            self.keys, self.positions, store_ctx, trigger=TRIGGER
        )
        assert out is not None
        manager.complete_store(self.keys, self.positions, store_ctx, trigger=TRIGGER)
        drive_until_idle(manager)
        # Evict the keys by filling the primary tier, as the promotion tests do.
        for key in make_keys(self.num_keys, 1 << 40):
            assert manager.primary_tier.prepare_write([key], {}, store_ctx) is not None
            manager.primary_tier.complete_write([key], {}, store_ctx, success=True)
        assert all(
            manager.primary_tier.lookup(key, store_ctx) is LookupResult.MISS
            for key in self.keys
        )
        manager.on_request_finished(store_ctx)
        self.ctx = make_context(f"{self.tag}-load-{self.round}")
        manager.on_new_request(self.ctx)

    def lookup_all(self) -> None:
        assert self.manager is not None and self.ctx is not None
        for key in self.keys:
            self.manager.lookup(key, self.ctx)

    def commit_all(self) -> None:
        assert self.manager is not None and self.ctx is not None
        self.manager.commit_hits(self.keys, self.positions, self.ctx)

    def build_and_commit(self) -> None:
        self.build()
        self.lookup_all()
        self.commit_all()

    def promote_steps(self) -> int:
        assert self.manager is not None
        return drive_until_idle(self.manager, min_steps=1)

    def build_promoted(self) -> None:
        self.build_and_commit()
        self.promote_steps()
        assert self.manager is not None and self.ctx is not None
        assert all(
            self.manager.primary_tier.lookup(key, self.ctx) is LookupResult.HIT
            for key in self.keys
        )

    def prepare_load(self) -> None:
        assert self.manager is not None and self.ctx is not None
        self.manager.prepare_load(self.keys, self.positions, self.ctx)

    def build_loaded(self) -> None:
        self.build_promoted()
        self.prepare_load()

    def complete_load(self) -> None:
        assert self.manager is not None and self.ctx is not None
        self.manager.complete_load(self.keys, self.ctx)

    def finish_request(self) -> None:
        assert self.manager is not None and self.ctx is not None
        self.manager.on_request_finished(self.ctx)
        self.ctx = None

    def close(self) -> None:
        if self.manager is not None:
            self.manager.shutdown()
            self.manager = None


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("num_keys", KEY_SIZES)
def test_tiered_hit_path(cache_policy: str, num_keys: int, manager_lock) -> None:
    manager = build_manager(cache_policy, 2 * num_keys, manager_lock)
    try:
        keys = make_keys(num_keys)
        positions = make_positions(num_keys)
        populate(manager, make_keys(2 * num_keys), make_positions(2 * num_keys))

        counter = [0]
        cell: dict[str, ReqContext] = {}

        def setup_ctx() -> None:
            counter[0] += 1
            ctx = make_context(f"hit-{cache_policy}-{num_keys}-{counter[0]}")
            manager.on_new_request(ctx)
            cell["ctx"] = ctx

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

        prefix = f"tiered_hit_path policy={cache_policy} N={num_keys}"
        emit_bench(f"{prefix} lookup", bench(lookup_all, setup_ctx), num_keys)
        emit_bench(f"{prefix} commit_hits", bench(commit_all, setup_ctx), num_keys)
        emit_bench(
            f"{prefix} prepare_load", bench(prepare_load_all, setup_ctx), num_keys
        )
        emit_bench(
            f"{prefix} complete_load", bench(complete_load_all, setup_loaded), num_keys
        )
    finally:
        manager.shutdown()


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("batch", STORE_BATCHES)
def test_tiered_store_path(cache_policy: str, batch: int, manager_lock) -> None:
    manager = build_manager(cache_policy, CAPACITY, manager_lock)
    try:
        populate(manager, make_keys(CAPACITY), make_positions(CAPACITY))
        driver = _StoreDriver(manager, batch, f"store-{cache_policy}-{batch}", CAPACITY)
        prefix = f"tiered_store_path policy={cache_policy} K={batch} cache_full"
        prepare, complete, drain, steps = bench_store_rounds(driver)
        emit_bench(f"{prefix} prepare_store", summarize(prepare))
        emit_bench(f"{prefix} complete_store", summarize(complete))
        low, median = summarize(drain)
        emit(
            f"{prefix} cascade_steps: min={low:.2f}us "
            f"median={median:.2f}us steps={max(steps)}"
        )
    finally:
        manager.shutdown()


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("num_keys", KEY_SIZES)
def test_tiered_promotion_path(cache_policy: str, num_keys: int, manager_lock) -> None:
    driver = _PromotionDriver(
        cache_policy, num_keys, manager_lock, f"promote-{cache_policy}-{num_keys}"
    )
    prefix = f"tiered_promotion_path policy={cache_policy} N={num_keys}"
    try:
        driver.build()
        assert driver.manager is not None and driver.ctx is not None
        results = [driver.manager.lookup(key, driver.ctx) for key in driver.keys]
        assert all(result is LookupResult.HIT_PENDING for result in results), results
        driver.build()
        assert (
            driver.manager.commit_hits(driver.keys, driver.positions, driver.ctx)
            is not None
        )

        emit_bench(f"{prefix} lookup", bench(driver.lookup_all, driver.build), num_keys)
        emit_bench(
            f"{prefix} commit_hits", bench(driver.commit_all, driver.build), num_keys
        )
        low, median, steps = bench_steps(driver.promote_steps, driver.build_and_commit)
        emit(
            f"{prefix} promote_steps: min={low:.2f}us "
            f"median={median:.2f}us steps={steps}"
        )
        driver.build_promoted()  # verifies the timed steps leave the keys ready
        emit_bench(
            f"{prefix} prepare_load",
            bench(driver.prepare_load, driver.build_promoted),
            num_keys,
        )
        emit_bench(
            f"{prefix} complete_load",
            bench(driver.complete_load, driver.build_loaded),
            num_keys,
        )
    finally:
        driver.close()


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_tiered_promotion_profile(cache_policy: str, manager_lock) -> None:
    driver = _PromotionDriver(
        cache_policy, PROMOTION_KEYS, manager_lock, f"promote-profile-{cache_policy}"
    )
    profiler = cProfile.Profile()
    try:
        for _ in range(PROMOTION_REPS):
            # The setup that leaves the keys only in the secondary tier.
            driver.build()
            profiler.enable()
            try:
                driver.lookup_all()
                driver.commit_all()
                driver.promote_steps()
                driver.prepare_load()
                driver.complete_load()
                driver.finish_request()
            finally:
                profiler.disable()
        emit_profile(profiler, "tiered_promotion_profile", cache_policy)
    finally:
        driver.close()


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_tiered_step_overhead(cache_policy: str, manager_lock) -> None:
    manager = build_manager(cache_policy, 1024, manager_lock)
    try:
        for index in range(LIVE_REQUESTS):
            manager.on_new_request(make_context(f"live-{cache_policy}-{index}"))

        def one() -> None:
            one_step(manager)

        emit_bench(
            f"tiered_step_overhead policy={cache_policy} "
            f"live_requests={LIVE_REQUESTS} on_schedule_end+on_step_end",
            bench(one),
        )
    finally:
        manager.shutdown()


@pytest.mark.parametrize("cache_policy", POLICIES)
@pytest.mark.parametrize("num_keys", KEY_SIZES)
def test_tiered_request_lifecycle(
    cache_policy: str, num_keys: int, manager_lock
) -> None:
    manager = build_manager(cache_policy, 2 * num_keys, manager_lock)
    try:
        keys = make_keys(num_keys)
        positions = make_positions(num_keys)
        populate(manager, make_keys(2 * num_keys), make_positions(2 * num_keys))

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

        prefix = f"tiered_request_lifecycle policy={cache_policy} N={num_keys}"
        emit_bench(f"{prefix} on_new_request", bench(new_request, setup_new))
        emit_bench(f"{prefix} on_request_finished", bench(finish_request, setup_loaded))
    finally:
        manager.shutdown()


def _bucket_for(filename: str) -> str:
    path = filename.replace("\\", "/")
    if "/kv_offload/cpu/policies/" in path:
        return "policy"
    if path.endswith(tuple(f"/{name}" for name in TIERING_MANAGER_FILES)):
        return "tiering_manager"
    if "/kv_offload/tiering/" in path:
        return "secondary_tier"
    if "/kv_offload/cpu/" in path:
        return "cpu_manager"
    if "/kv_offload/" in path:
        return "kv_offload_other"
    if "/kv_transfer/" in path or "/v1/metrics/" in path:
        return "metrics"
    return "builtins_and_other"


def emit_profile(profiler: cProfile.Profile, label: str, cache_policy: str) -> None:
    """Emit the bucket totals and top-20 entries of a profile."""
    stats = vars(pstats.Stats(profiler))["stats"]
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
            f"{label} policy={cache_policy} bucket={name} "
            f"seconds={seconds:.6f} percent={percent:.2f}"
        )

    entries.sort(key=lambda item: item[0], reverse=True)
    for tottime, filename, line, func, ncalls in entries[:20]:
        emit(
            f"{label} policy={cache_policy} top "
            f"{filename}:{line}({func}) tottime={tottime:.6f} ncalls={ncalls}"
        )


@pytest.mark.parametrize("cache_policy", POLICIES)
def test_tiered_profile_buckets(cache_policy: str, manager_lock) -> None:
    reps = PROFILE_REPS
    hit_keys = make_keys(PROFILE_KEYS)
    hit_positions = make_positions(PROFILE_KEYS)
    store_batch = PROFILE_STORE_BATCH
    manager = build_manager(cache_policy, CAPACITY, manager_lock)
    try:
        populate(manager, make_keys(CAPACITY), make_positions(CAPACITY))

        warm = make_context("warm")
        manager.on_new_request(warm)
        for _ in range(2):
            manager.prepare_load(hit_keys, hit_positions, warm)
            manager.complete_load(hit_keys, warm)
        manager.on_request_finished(warm)

        store_keys = [
            make_keys(store_batch, CAPACITY + rep * store_batch) for rep in range(reps)
        ]
        store_positions = [
            make_positions(store_batch, CAPACITY + rep * store_batch)
            for rep in range(reps)
        ]

        def mixed_step(rep: int) -> None:
            ctx = make_context(f"profile-{cache_policy}-{rep}")
            manager.on_new_request(ctx)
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
            drive_until_idle(manager)
            manager.on_request_finished(ctx)
            manager.on_schedule_end(SCHEDULE_EMPTY)
            manager.on_step_end(STEP_EMPTY)

        profiler = cProfile.Profile()
        profiler.enable()
        try:
            for rep in range(reps):
                mixed_step(rep)
        finally:
            profiler.disable()

        emit_profile(profiler, "tiered_profile", cache_policy)
    finally:
        manager.shutdown()
