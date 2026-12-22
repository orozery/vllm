# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side cost of chunk entries against per-chunk keys.

Not a correctness test: run it with ENTRY_COST_BENCH=1 to print a table of
microseconds per request step for the CPU offloading manager. The step is one
batched lookup over the request's keys plus one store of a turn, with a tier
half the size of the context so every store evicts.
"""

import hashlib
import os
import time

import pytest

from vllm.v1.kv_offload.base import (
    CacheEntry,
    OffloadKey,
    ReqContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

CHUNK_TOKENS = 64
TURN_CHUNKS = 64  # a 4k-token turn

pytestmark = pytest.mark.skipif(
    not os.environ.get("ENTRY_COST_BENCH"),
    reason="set ENTRY_COST_BENCH=1 to run the cost benchmark",
)


def _key(idx: int) -> OffloadKey:
    return OffloadKey(hashlib.sha256(idx.to_bytes(8, "little")).digest())


def _entry_keys(keys: list[OffloadKey], entry_chunks: int) -> list[OffloadKey]:
    """One key per entry, as the connector derives it: the chunk's own key for
    a one-chunk entry, else the hash of the first and last chunk keys."""
    out: list[OffloadKey] = []
    for i in range(0, len(keys), entry_chunks):
        group = keys[i : i + entry_chunks]
        if len(group) == 1:
            out.append(group[0])
        else:
            out.append(OffloadKey(hashlib.sha256(group[0] + group[-1]).digest()))
    return out


def _step(
    manager: CPUOffloadingManager,
    ctx: ReqContext,
    keys: list[OffloadKey],
    entry_chunks: int,
    turn_base: int,
) -> tuple[float, float]:
    """One request step: batched lookup, then store and complete one turn."""
    t0 = time.perf_counter()
    manager.lookup(_entry_keys(keys, entry_chunks), ctx)
    t1 = time.perf_counter()
    turn_keys = keys[turn_base : turn_base + TURN_CHUNKS]
    entries = [
        CacheEntry(key, entry_chunks) for key in _entry_keys(turn_keys, entry_chunks)
    ]
    out = manager.prepare_store(entries, ctx, trigger=StoreTrigger.ON_COMPUTE)
    if out is not None and out.ranges:
        manager.complete_store(
            [chunk_range.key for chunk_range in out.ranges],
            ctx,
            trigger=StoreTrigger.ON_COMPUTE,
        )
    t2 = time.perf_counter()
    return (t1 - t0) * 1e6, (t2 - t1) * 1e6


@pytest.mark.parametrize("context_tokens", [8192, 32768, 131072, 524288])
@pytest.mark.parametrize("entry_chunks", [1, 4, 16, 64])
def test_entry_lookup_cost(context_tokens: int, entry_chunks: int):
    context_chunks = context_tokens // CHUNK_TOKENS
    keys = [_key(idx) for idx in range(context_chunks)]
    ctx = ReqContext(req_id="bench")
    # Half the context fits, so each stored turn evicts another one.
    manager = CPUOffloadingManager(num_chunks=context_chunks // 2)
    steps = 200
    lookup_us = store_us = 0.0
    for step in range(steps):
        turn_base = (step * TURN_CHUNKS) % (context_chunks - TURN_CHUNKS)
        lu, st = _step(manager, ctx, keys, entry_chunks, turn_base)
        lookup_us += lu
        store_us += st
    print(
        f"context={context_tokens:>7} entry_chunks={entry_chunks:>2} "
        f"lookup_us={lookup_us / steps:8.1f} store_us={store_us / steps:8.1f} "
        f"total_us={(lookup_us + store_us) / steps:8.1f}",
        flush=True,
    )
