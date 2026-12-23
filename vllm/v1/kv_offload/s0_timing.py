# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scratch scheduler-thread timing for KV offload. Measurement only."""

import atexit
import contextvars
import functools
import inspect
import json
import os
import sys
import threading
import time
from contextlib import contextmanager

ENABLED = os.environ.get("VLLM_S0_TIMING") == "1"

_WALL_NS = time.perf_counter_ns
_CPU_NS = time.thread_time_ns
_IDENT = threading.get_ident

_entries: dict[str, dict[str, int]] = {}
# Non-step threads: thread name -> entries, same shape as _entries.
_thread_entries: dict[str, dict[str, dict[str, int]]] = {}
_threads_lock = threading.Lock()
_owner: int | None = None
_depth = 0
_first_ns: int | None = None
_last_emit_ns: int | None = None
_steps = 0

EMIT_INTERVAL_NS = 10_000_000_000

# Counters: free-form loop-iteration counts, emitted under "counters". No
# thread check, as the tiers count from more than one thread.
COUNTERS: dict[str, int] = {}

# Enclosing entry method, so a native call site can name its span after the
# method that drove it (gfj.nixl.check_xfer_state vs submit_store.nixl.*).
_PREFIX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "s0_timing_prefix", default=""
)


def _new_entry() -> dict[str, int]:
    return {
        "calls": 0,
        "wall_ns": 0,
        "cpu_ns": 0,
        "max_wall_ns": 0,
        "over_1ms": 0,
        "over_10ms": 0,
        "over_100ms": 0,
    }


def _get(name: str) -> dict[str, int]:
    entry = _entries.get(name)
    if entry is None:
        entry = _entries[name] = _new_entry()
    return entry


def _record(entry: dict[str, int], wall_ns: int, cpu_ns: int) -> None:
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


def _add(name: str, wall_ns: int, cpu_ns: int) -> None:
    _record(_get(name), wall_ns, cpu_ns)


def _add_any(name: str, wall_ns: int, cpu_ns: int) -> None:
    """Route a sample to the step thread's entries or to its thread's own."""
    if _IDENT() == _owner:
        _record(_get(name), wall_ns, cpu_ns)
        return
    thread_name = threading.current_thread().name
    with _threads_lock:
        entries = _thread_entries.setdefault(thread_name, {})
        entry = entries.get(name)
        if entry is None:
            entry = entries[name] = _new_entry()
        _record(entry, wall_ns, cpu_ns)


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


def timed_any(name: str, fn):
    """Time `fn` into entry `name` on any thread.

    On the step thread the sample lands in the top-level entries; on any
    other thread it lands in `threads[<thread name>][name]`. Does not touch
    `offload_top` or the nesting depth.
    """
    if not ENABLED:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start_wall = _WALL_NS()
        start_cpu = _CPU_NS()
        try:
            return fn(*args, **kwargs)
        finally:
            _add_any(name, _WALL_NS() - start_wall, _CPU_NS() - start_cpu)

    return wrapper


@contextmanager
def span(name: str):
    """Time a block into entry `name`, routed like `timed_any`."""
    if not ENABLED:
        yield
        return
    start_wall = _WALL_NS()
    start_cpu = _CPU_NS()
    try:
        yield
    finally:
        _add_any(name, _WALL_NS() - start_wall, _CPU_NS() - start_cpu)


@contextmanager
def phase(prefix: str):
    """Name the enclosing entry method for `span(pname(...))`/`nname(...)`."""
    if not ENABLED:
        yield
        return
    token = _PREFIX.set(prefix)
    try:
        yield
    finally:
        _PREFIX.reset(token)


def pname(phase_name: str) -> str:
    """Name a Python phase span, qualified by the enclosing `phase()`."""
    return f"{_PREFIX.get() or 'native'}.{phase_name}"


def nname(lib: str, fn: str) -> str:
    """Name a native-library call span, qualified by the enclosing phase."""
    return f"{_PREFIX.get() or lib}.{lib}.{fn}"


def count(name: str, n: int = 1) -> None:
    """Add `n` iterations to counter `name`; no thread check."""
    if not ENABLED:
        return
    COUNTERS[name] = COUNTERS.get(name, 0) + n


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


def wrap_instance_any(obj, prefix: str):
    """Like `wrap_instance`, recording on any thread."""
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
            setattr(obj, name, timed_any(f"{prefix}.{name}", value))
    return obj


def _emit(now_ns: int | None = None) -> None:
    global _last_emit_ns
    if _first_ns is None or not _entries:
        return
    if now_ns is None:
        now_ns = _WALL_NS()
    _last_emit_ns = now_ns
    payload: dict = dict(_entries)
    with _threads_lock:
        payload["threads"] = {
            thread_name: {name: dict(entry) for name, entry in entries.items()}
            for thread_name, entries in _thread_entries.items()
        }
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
