# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scratch scheduler-thread timing for KV offload. Measurement only."""

import atexit
import functools
import inspect
import json
import os
import sys
import threading
import time

ENABLED = os.environ.get("VLLM_S0_TIMING") == "1"

_WALL_NS = time.perf_counter_ns
_CPU_NS = time.thread_time_ns
_IDENT = threading.get_ident

_entries: dict[str, dict[str, int]] = {}
_owner: int | None = None
_depth = 0
_first_ns: int | None = None
_last_emit_ns: int | None = None
_steps = 0

EMIT_INTERVAL_NS = 10_000_000_000

COUNTERS: dict[str, int] = {}


def count(name: str, n: int = 1) -> None:
    """Add `n` to counter `name`. No-op unless timing is enabled."""
    if not ENABLED:
        return
    COUNTERS[name] = COUNTERS.get(name, 0) + n


def _get(name: str) -> dict[str, int]:
    entry = _entries.get(name)
    if entry is None:
        entry = _entries[name] = {
            "calls": 0,
            "wall_ns": 0,
            "cpu_ns": 0,
            "max_wall_ns": 0,
            "over_1ms": 0,
            "over_10ms": 0,
            "over_100ms": 0,
        }
    return entry


def _add(name: str, wall_ns: int, cpu_ns: int) -> None:
    entry = _get(name)
    entry["calls"] += 1
    entry["wall_ns"] += wall_ns
    entry["cpu_ns"] += cpu_ns
    if wall_ns > entry["max_wall_ns"]:
        entry["max_wall_ns"] = wall_ns
    if wall_ns > 1_000_000:
        entry["over_1ms"] += 1
    if wall_ns > 10_000_000:
        entry["over_10ms"] += 1
    if wall_ns > 100_000_000:
        entry["over_100ms"] += 1


def timed(name: str, fn):
    """Time `fn` into entry `name` on the recorder's owner thread only."""
    if not ENABLED:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _depth
        if _IDENT() != _owner:
            return fn(*args, **kwargs)
        start_wall = _WALL_NS()
        start_cpu = _CPU_NS()
        _depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            wall_ns = _WALL_NS() - start_wall
            cpu_ns = _CPU_NS() - start_cpu
            _add(name, wall_ns, cpu_ns)
            _depth -= 1
            # Outermost offload call: non-overlapping offload time.
            if _depth == 0:
                _add("offload_top", wall_ns, cpu_ns)

    return wrapper


def wrap_instance(obj, prefix: str):
    """Time every public method of `type(obj)` on this instance."""
    if not ENABLED:
        return obj
    for name in dir(type(obj)):
        if name.startswith("_"):
            continue
        if isinstance(
            inspect.getattr_static(type(obj), name),
            property | classmethod | staticmethod,
        ):
            continue
        value = getattr(obj, name)
        if callable(value):
            setattr(obj, name, timed(f"{prefix}.{name}", value))
    return obj


def _emit(now_ns: int | None = None) -> None:
    global _last_emit_ns
    if _first_ns is None or not _entries:
        return
    if now_ns is None:
        now_ns = _WALL_NS()
    _last_emit_ns = now_ns
    payload: dict = dict(_entries)
    payload["t"] = round((now_ns - _first_ns) / 1e9, 3)
    payload["steps"] = _steps
    payload["counters"] = dict(COUNTERS)
    line = "S0TIMING " + json.dumps(payload, sort_keys=True)
    print(line, file=sys.stderr, flush=True)


def timed_step(fn):
    """Time an engine step into entry `step`; emit a line every 10 s."""
    if not ENABLED:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _owner, _first_ns, _last_emit_ns, _steps
        if _owner is None:
            _owner = _IDENT()
            _first_ns = _last_emit_ns = _WALL_NS()
        if _IDENT() != _owner:
            return fn(*args, **kwargs)
        start_wall = _WALL_NS()
        start_cpu = _CPU_NS()
        try:
            return fn(*args, **kwargs)
        finally:
            _add("step", _WALL_NS() - start_wall, _CPU_NS() - start_cpu)
            _steps += 1
            now_ns = _WALL_NS()
            if now_ns - _last_emit_ns >= EMIT_INTERVAL_NS:
                _emit(now_ns)

    return wrapper


if ENABLED:
    atexit.register(_emit)
