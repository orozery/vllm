# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NixlTransport: Data-plane transport for RDMA-based KV block transfers via NIXL.

Threading: after initialization, one dedicated progress thread
(`vllm-p2p-nixl-progress`) owns the transfer plane and is the only caller of
`make_prepped_xfer`, `transfer`, `check_xfer_state` and
`release_xfer_handle`. Public methods called under the manager lock only
enqueue requests (`write_blocks`, `remove_remote_peer`, `cancel`) or drain
results the progress thread published (`poll`, `poll_retired`), so no agent
call runs on, or blocks, the caller's thread.

The agent runs with NIXL_THREAD_SYNC_NONE (`enable_listen` is not set and no
`sync_mode` is passed), so its internal locking compiles to no-ops and every
agent entry point is unguarded. `_agent_lock` therefore still serializes each
individual agent call between the progress thread and the registration worker
(`add_remote_agent`, `get_xfer_descs`, `prep_xfer_dlist`, descriptor/agent
release) and `get_agent_metadata`; public callers never take it.

Serialized use from a second thread is supported (checked against NIXL 1.4.1
sources): NIXL never creates its UCX worker in UCS_THREAD_MODE_SINGLE, the only
creator-thread-affine mode. The weakest mode it ever requests is
UCS_THREAD_MODE_SERIALIZED, documented as "multiple threads can access, but only
one at a time", and because `enable_prog_thread` defaults on here it actually
requests UCS_THREAD_MODE_MULTI and fails construction if the UCX build cannot
provide it.

Two caveats. NIXL binds a shared UCX worker per calling thread
(`tlsSharedWorkerMap`), which is harmless only while there is exactly one
shared worker -- true here, but it would stop being true if a `num_workers`
UCX backend param were ever set. And NIXL 1.4.1 does accept an explicit
`sync_mode` (including NIXL_THREAD_SYNC_RW), which would make its own locking
real; that parameter does not exist before 1.x, so passing it would need a
version gate, the way `capture_telemetry` does.
"""

from __future__ import annotations

import itertools
import os
import threading
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, NamedTuple

import numpy as np

from vllm.distributed.nixl_utils import NixlWrapper as _NixlAgent
from vllm.distributed.nixl_utils import nixl_agent_config as _NixlAgentConfig
from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.nixl_params import to_nixl_param
from vllm.v1.kv_offload.tiering.p2p.data.base import (
    CancelMode,
    ConnectCompatField,
    DataTransport,
    PollResult,
)

logger = init_logger(__name__)

# Shared sentinel returned by poll() in the steady state (no inflight, or
# no transfer changed state since the last poll). Tuples make it immutable;
# callers only iterate / membership-test / equality-check.
_EMPTY_POLL_RESULT: PollResult = PollResult(done=(), failed=())

# Consecutive transfer-scope failures, with no success between, that fault
# a peer (see "Failure model" in data/base.py).
_MAX_CONSECUTIVE_TRANSFER_FAILURES = 3

# UCX settings for the UCX-only agent, one KEY=VALUE per ','-separated item
# (NIXL splits on ',', so a value cannot contain one).
# - TLS=^rc_gda: the tier moves host memory only. UCX otherwise also wires up
#   rc_gda GPU lanes to every peer, and their connect fails after a peer stalls
#   or is replaced, leaving that peer unreachable until restart.
# - REG_NONBLOCK_MEM_TYPES= (empty): pin the registered host region. UCX's
#   ucx.conf turns on on-demand-paging registration of host memory on NVIDIA
#   Grace and Vera CPUs, so pulls page-fault through the NIC. Empty is already
#   the default on other CPUs.
_UCX_ENGINE_CONFIG = "TLS=^rc_gda,REG_NONBLOCK_MEM_TYPES="

# NIXL errors that fault the peer's registration at once, even when raised
# at submission, by exception name → status: the remote endpoint is gone,
# or the remote agent is unknown.
_PEER_FAULT_ERRORS = {
    "nixlRemoteDisconnectError": "NIXL_ERR_REMOTE_DISCONNECT",
    "nixlNotFoundError": "NIXL_ERR_NOT_FOUND",
}

# UCX backend init params the transport owns, so user-provided
# `ucx_backend_params` may not override them:
#   - engine_config carries the load-bearing "TLS=^rc_gda" (see _init);
#   - num_threads is the tier's first-class `num_threads` option;
#   - num_workers would break the one-shared-UCX-worker invariant the
#     threading model above relies on.
_RESERVED_UCX_BACKEND_PARAMS = frozenset(
    {"engine_config", "num_threads", "num_workers"}
)

# Bound on joining the progress thread in close().
_PROGRESS_JOIN_TIMEOUT_S = 5.0

# ConnectMsg wire key of the UCX error handling mode — the one connect-compat
# field this transport declares (see DataTransport.connect_compat_fields).
UCX_ERROR_HANDLING_MODE_KEY = "ucx_error_handling_mode"

# NIXL's config setting for the UCX error handling mode. NIXL consults it
# before the backend param and uses it when it parses, so it decides the mode
# the process runs. The handshake must advertise that mode, not only the
# configured param.
_ENV_UCX_ERROR_HANDLING_MODE = "NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE"


def _peer_fault_status(exc: Exception) -> str | None:
    """The NIXL status of *exc* if it is a peer-scope failure, else None.

    Matched by name and status string so the bindings need not be imported.
    """
    status = _PEER_FAULT_ERRORS.get(type(exc).__name__)
    if status is not None:
        return status
    text = str(exc)
    return next((s for s in _PEER_FAULT_ERRORS.values() if s in text), None)


def _is_terminal_state_error(exc: Exception) -> bool:
    """True if a failed NIXL state check ends the transfer.

    Only `nixlRemoteDisconnectError` does: NIXL raises it once the target
    endpoint is gone, so nothing more can land. Any other raise says nothing
    about the WRITE itself; #59790 measured a WRITE that kept landing after
    `remove_remote_agent` while its handle raised `nixlNotFoundError`.
    Such a transfer stays inflight, so its pins and the peer's destination
    blocks are not reused under it. The raise still faults its peer (see
    `_record_state_check_failure`), which bounds how long it stays.
    """
    return _peer_fault_status(exc) == "NIXL_ERR_REMOTE_DISCONNECT"


def _is_terminal_outcome(outcome: str | Exception | None) -> bool:
    """True if an observed status check ended the transfer."""
    if outcome is None:
        return False
    if isinstance(outcome, Exception):
        return _is_terminal_state_error(outcome)
    return outcome not in ("PROC", "PEND")


class _Inflight(NamedTuple):
    """A submitted-but-not-yet-drained transfer.

    `peer_id` lets poll() scope to a single owning session, since the
    transport is shared across all peer sessions of the engine.
    `handle` is None until the progress thread posts the transfer, and is
    owned by that thread afterwards.
    `struck` is set once the transfer has counted against its peer, so a
    state check that keeps raising charges it once, not once per check.
    `retired` is set once its peer is removed while it still runs; only
    poll_retired() sees it from then on.
    """

    peer_id: str
    handle: object | None = None
    struck: bool = False
    retired: bool = False


class _Finished(NamedTuple):
    """A terminal outcome the progress thread published for a transfer."""

    peer_id: str
    ok: bool
    # Transfer-scope failure cause to charge in poll(), or None when the
    # failure was already counted (submit failure / state-check raise).
    cause: str | None = None
    # False when releasing the terminal handle raised (wait-cancel keeps it).
    releasable: bool = True


class _Submit(NamedTuple):
    transfer_id: int
    peer_id: str
    remote_dlist: object
    local_idxs: Iterable[int]
    remote_idxs: Iterable[int]


class _ReleaseRemote(NamedTuple):
    peer_id: str
    dlist: object | None
    nixl_name: str | None


class _ReleaseHandles(NamedTuple):
    handles: tuple[object, ...]


class _CancelWait(NamedTuple):
    transfer_ids: tuple[int, ...]


_Request = _Submit | _ReleaseRemote | _ReleaseHandles | _CancelWait


# A removed peer's (peer_id, dlist, nixl_name, retired transfer_ids).
_DeferredRemote = tuple[str, object | None, str | None, set[int]]


class NixlTransport(DataTransport):
    """Manages a NIXL agent, memory registration, and block transfers.

    Wraps the NIXL C library behind a Python interface so the rest of the
    P2P tier code never touches NIXL types directly. Tracks inflight
    handles internally and returns completed/failed tags on poll.
    """

    def __init__(
        self,
        agent_name: str,
        view: memoryview,
        config_fields: dict | None = None,
        backends: list[str] | None = None,
        num_threads: int = 4,
        ucx_backend_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(view, config_fields=config_fields)
        self._agent_name = agent_name
        self._backends = list(backends) if backends else ["UCX"]
        self._num_threads = num_threads
        self._ucx_backend_params = self._validate_ucx_backend_params(
            ucx_backend_params, self._backends
        )
        # NIXL lets the environment override the backend param, so this is the
        # mode the process runs and the handshake advertises.
        self._ucx_error_handling_mode = self._effective_ucx_error_handling_mode()
        if self._ucx_only and self._ucx_error_handling_mode == "none":
            logger.warning(
                "NixlTransport %s: ucx_error_handling_mode=none disables "
                "the UCX endpoint error handler, so a peer dying mid-"
                "transfer no longer surfaces as NIXL_ERR_REMOTE_DISCONNECT. "
                "Peer failures are then detected only by the control-plane "
                "heartbeat, and a stalled transfer holds its blocks until "
                "the retained-transfer deadline.",
                self._agent_name,
            )
        self._agent: Any = None
        self._reg: Any = None
        self._local_dlist: Any = None
        self._remote_dlists: dict[str, object] = {}
        self._peer_nixl_names: dict[str, str] = {}
        # Serializes each agent call between the progress thread and
        # registration/metadata callers. Never taken by public methods.
        self._agent_lock = threading.Lock()
        # Guards all transfer state and the request/result containers.
        self._state_lock = threading.Lock()
        self._state_cond = threading.Condition(self._state_lock)
        # transfer_id → _Inflight(peer_id, handle).
        self._inflight: dict[int, _Inflight] = {}
        # transfer_id → terminal outcome published by the progress thread.
        self._results: dict[int, _Finished] = {}
        # Work queued for the progress thread (submits, cancels, releases).
        self._requests: deque[_Request] = deque()
        # transfer_ids whose agent call the progress thread is executing.
        self._checking: set[int] = set()
        self._closing = False
        self._progress_thread: threading.Thread | None = None
        self._next_id = itertools.count()
        # peer_id → transfer-scope failures since its last success.
        self._peer_strikes: dict[str, int] = {}
        # peer_id → fault cause; reported by poll(peer_id) until removal.
        self._peer_faults: dict[str, str] = {}
        # Remote handles of removed peers that retired transfers still
        # reference. Released by poll_retired() once those transfers are gone.
        self._deferred_remote: list[_DeferredRemote] = []
        # Registration is O(num_blocks) NIXL work — add_remote_agent plus a
        # prep_xfer_dlist over every block of the peer's region — so it runs
        # off the scheduler thread, mirroring the NIXL connector's
        # _handshake_initiation_executor. One worker only: NIXL is not
        # guaranteed to be thread-safe, so registrations stay serialized
        # against each other.
        self._reg_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vllm-p2p-nixl-reg"
        )
        # peer_id → registration generation, bumped on every add and remove.
        # A worker that finishes building handles under a stale generation
        # releases them instead of publishing, so a late completion cannot
        # revive a peer that was reaped or superseded meanwhile.
        self._peer_gen: dict[str, int] = {}
        # Guards _peer_gen together with _peer_nixl_names/_remote_dlists so
        # the generation check and the publish are one atomic step.
        self._peer_lock = threading.Lock()

        try:
            self._init(view)
        except Exception:
            self.close()
            raise

    @property
    def available(self) -> bool:
        return self._agent is not None

    @property
    def _ucx_only(self) -> bool:
        return all(backend == "UCX" for backend in self._backends)

    def _effective_ucx_error_handling_mode(self) -> str:
        """The mode the handshake advertises: the env override, else the param."""
        override = os.environ.get(_ENV_UCX_ERROR_HANDLING_MODE)
        if override:
            return override
        return self._ucx_backend_params.get(UCX_ERROR_HANDLING_MODE_KEY, "peer")

    @property
    def connect_compat_fields(self) -> dict[str, ConnectCompatField]:
        """The UCX error handling mode, which peers must agree on.

        UCX wireup rejects endpoints whose modes differ (UCS_ERR_UNSUPPORTED,
        "asymmetric endpoint configuration") on every transport, including
        cross-host tcp, so the mode is a connect-compat field rather than
        left to fail at first transfer. The advertised value follows NIXL's
        precedence: a NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE override, else the
        configured param. An override NIXL cannot parse is advertised as
        given, so it fails the peer check instead of being silently ignored.
        Peers that omit the field predate it and run UCX's default "peer".
        """
        if not self._ucx_only:
            return {}
        return {
            UCX_ERROR_HANDLING_MODE_KEY: ConnectCompatField(
                value=self._ucx_error_handling_mode,
                absent_default="peer",
            )
        }

    def _validate_ucx_backend_params(
        self, params: dict[str, Any] | None, backends: list[str]
    ) -> dict[str, str]:
        """Check user UCX params and render them as NIXL param strings.

        Raises:
            ValueError: If `params` is not a dict, overrides a key the
                transport owns, or is set while a non-UCX backend is also
                requested (the UCX backend is then created inside NIXL,
                where these params never reach).

        """
        if params is None:
            return {}
        if not isinstance(params, dict):
            raise ValueError(
                f"ucx_backend_params must be a dict, got {type(params).__name__}"
            )
        # JSON null means unset: drop the key rather than render "None",
        # which would pass an equal-value handshake on both sides and then
        # fail at UCX wireup with an opaque error.
        params = {key: value for key, value in params.items() if value is not None}
        if params and any(b != "UCX" for b in backends):
            raise ValueError(
                "ucx_backend_params is only supported with UCX-only "
                "backends; with a non-UCX backend the UCX backend is "
                "created inside NIXL and these params never reach it."
            )
        reserved = _RESERVED_UCX_BACKEND_PARAMS.intersection(params)
        if reserved:
            raise ValueError(
                "ucx_backend_params cannot override the transport-owned "
                f"keys: {sorted(reserved)}. Use the tier's num_threads "
                "option instead of the UCX num_threads/num_workers params."
            )
        return {key: to_nixl_param(value) for key, value in params.items()}

    def _init(self, view: memoryview) -> None:
        if _NixlAgent is None:
            return

        non_ucx_backends = [b for b in self._backends if b != "UCX"]
        if non_ucx_backends:
            cfg = _NixlAgentConfig(backends=self._backends, capture_telemetry=True)
            logger.info(
                "NixlTransport %s: NIXL backends=%s",
                self._agent_name,
                self._backends,
            )
        else:
            cfg = _NixlAgentConfig(backends=[], capture_telemetry=True)
            logger.info(
                "NixlTransport %s: NIXL backends=[UCX] num_threads=%d",
                self._agent_name,
                self._num_threads,
            )
        self._agent = _NixlAgent(self._agent_name, cfg)
        if not non_ucx_backends:
            # UCX_* env vars win over engine_config.
            env_reg_nb = os.environ.get("UCX_REG_NONBLOCK_MEM_TYPES")
            if env_reg_nb is not None:
                logger.info(
                    "NixlTransport %s: UCX_REG_NONBLOCK_MEM_TYPES=%r from the "
                    "environment overrides pinned host registration",
                    self._agent_name,
                    env_reg_nb,
                )
            params = {"engine_config": _UCX_ENGINE_CONFIG}
            if self._num_threads > 0:
                params["num_threads"] = str(self._num_threads)
            params.update(self._ucx_backend_params)
            self._agent.create_backend("UCX", params)

        total_size = self._num_blocks * self._block_len
        reg_descs = [(self._base_addr, total_size, 0, "")]
        self._reg = self._agent.register_memory(reg_descs, mem_type="DRAM")

        block_tuples = [
            (self._base_addr + i * self._block_len, self._block_len, 0)
            for i in range(self._num_blocks)
        ]
        xfer_dlist = self._agent.get_xfer_descs(block_tuples, mem_type="DRAM")
        self._local_dlist = self._agent.prep_xfer_dlist("NIXL_INIT_AGENT", xfer_dlist)
        logger.info(
            "NixlTransport %s: registered %d blocks", self._agent_name, self._num_blocks
        )
        self._progress_thread = threading.Thread(
            target=self._progress_loop,
            name="vllm-p2p-nixl-progress",
            daemon=True,
        )
        self._progress_thread.start()

    def get_agent_metadata(self) -> bytes:
        assert self._agent is not None
        with self._agent_lock:
            return self._agent.get_agent_metadata()

    # ------------------------------------------------------------------
    # Peer management
    # ------------------------------------------------------------------

    def add_remote_peer(
        self,
        peer_id: str,
        agent_metadata: bytes,
        base_addr: int,
        num_blocks: int,
        block_len: int,
    ) -> None:
        self.add_remote_peer_async(
            peer_id, agent_metadata, base_addr, num_blocks, block_len
        ).result()

    def add_remote_peer_async(
        self,
        peer_id: str,
        agent_metadata: bytes,
        base_addr: int,
        num_blocks: int,
        block_len: int,
    ) -> Future[None]:
        gen = self._begin_registration(peer_id)

        def register() -> None:
            nixl_name, remote_dlist = self._build_peer_handles(
                peer_id, agent_metadata, base_addr, num_blocks, block_len
            )
            if not self._publish_peer(peer_id, gen, nixl_name, remote_dlist):
                raise RuntimeError(
                    f"registration for peer {peer_id} was superseded "
                    "(peer removed or re-registered while registering)"
                )

        return self._reg_executor.submit(register)

    def remove_remote_peer(self, peer_id: str) -> None:
        with self._peer_lock:
            # Invalidate any registration still being built for this peer so
            # its worker releases the handles instead of publishing them.
            self._peer_gen[peer_id] = self._peer_gen.get(peer_id, 0) + 1
            nixl_name = self._peer_nixl_names.pop(peer_id, None)
            dlist = self._remote_dlists.pop(peer_id, None)
        # Transfers still inflight here may still be writing. Retire them so
        # a reconnected session under the same peer_id never sees them, and
        # keep the remote handles they were prepped against until they end.
        with self._state_lock:
            self._peer_strikes.pop(peer_id, None)
            self._peer_faults.pop(peer_id, None)
            retired: set[int] = set()
            for tid, entry in self._inflight.items():
                if entry.peer_id == peer_id and not entry.retired:
                    self._inflight[tid] = entry._replace(retired=True)
                    retired.add(tid)
            if retired:
                self._deferred_remote.append((peer_id, dlist, nixl_name, retired))
                return
            if self._agent is not None:
                self._requests.append(_ReleaseRemote(peer_id, dlist, nixl_name))
                self._state_cond.notify_all()

    def _begin_registration(self, peer_id: str) -> int:
        """Claim the next registration generation for *peer_id*."""
        with self._peer_lock:
            gen = self._peer_gen.get(peer_id, 0) + 1
            self._peer_gen[peer_id] = gen
            return gen

    def _build_peer_handles(
        self,
        peer_id: str,
        agent_metadata: bytes,
        base_addr: int,
        num_blocks: int,
        block_len: int,
    ) -> tuple[str, Any]:
        """The expensive half: agent wireup plus one descriptor per block.

        Holding the peer lock across native registration would stall the
        scheduler thread for exactly as long as the registration it is
        meant to move off that thread.
        """
        with self._agent_lock:
            nixl_name = self._agent.add_remote_agent(agent_metadata)
        try:
            block_descs = [
                (base_addr + i * block_len, block_len, 0) for i in range(num_blocks)
            ]
            with self._agent_lock:
                xfer_dlist = self._agent.get_xfer_descs(block_descs, mem_type="DRAM")
            with self._agent_lock:
                remote_dlist = self._agent.prep_xfer_dlist(nixl_name, xfer_dlist)
        except Exception:
            # All builds run on the single-worker _reg_executor, so another
            # registration cannot acquire this name between check and release.
            with self._peer_lock:
                published = nixl_name in self._peer_nixl_names.values()
            if not published:
                self._release_remote_handles(peer_id, None, nixl_name)
            raise
        return nixl_name, remote_dlist

    def _publish_peer(
        self,
        peer_id: str,
        gen: int,
        nixl_name: str,
        remote_dlist: Any,
    ) -> bool:
        """Install freshly built handles, unless *gen* is stale.

        Returns False when the peer was removed or re-registered while the
        handles were being built; the handles are released here since
        nothing else ever saw them.
        """
        with self._peer_lock:
            fresh = self._peer_gen.get(peer_id) == gen
            if fresh:
                self._peer_nixl_names[peer_id] = nixl_name
                self._remote_dlists[peer_id] = remote_dlist
        if fresh:
            return True
        logger.info(
            "NixlTransport %s: discarding superseded registration for peer=%s",
            self._agent_name,
            peer_id,
        )
        if self._agent is not None:
            self._release_remote_handles(peer_id, remote_dlist, nixl_name)
        return False

    def _release_remote_handles(
        self, peer_id: str, dlist: object | None, nixl_name: str | None
    ) -> None:
        """Release a peer's descriptor list and remote agent independently.

        The two teardown operations are independent: NIXL may reject one
        after a transport failure, and a `release_dlist_handle` that
        raises must not skip `remove_remote_agent`. Skipping it would
        leave a stale remote registration behind after the peer is gone
        (peer removal) or after its registration was superseded.
        """
        if dlist is not None:
            try:
                with self._agent_lock:
                    self._agent.release_dlist_handle(dlist)
            except Exception as exc:
                logger.warning(
                    "NixlTransport %s: releasing dlist handle for peer=%s failed: %s",
                    self._agent_name,
                    peer_id,
                    exc,
                )
        if nixl_name:
            try:
                with self._agent_lock:
                    self._agent.remove_remote_agent(nixl_name)
            except Exception as exc:
                logger.warning(
                    "NixlTransport %s: removing remote agent for peer=%s failed: %s",
                    self._agent_name,
                    peer_id,
                    exc,
                )

    # ------------------------------------------------------------------
    # Transfer submission and polling
    # ------------------------------------------------------------------

    def write_blocks(
        self,
        peer_id: str,
        local_idxs: list[int],
        remote_idxs: list[int],
    ) -> int | None:
        """Submit a WRITE transfer to *peer_id*.

        Returns a transfer ID, or None if the peer is not registered. The
        transfer is posted by the progress thread; a submission failure
        surfaces as a failed transfer ID on a later poll().
        """
        with self._peer_lock:
            remote_dlist = self._remote_dlists.get(peer_id)
            known_peers = list(self._remote_dlists)
        if remote_dlist is None:
            logger.warning(
                "NixlTransport %s: write_blocks NO REMOTE DLIST for peer=%s "
                "(known peers=%s)",
                self._agent_name,
                peer_id,
                known_peers,
            )
            return None
        logger.debug(
            "NixlTransport %s: write_blocks NIXL.transfer peer=%s blocks=%d",
            self._agent_name,
            peer_id,
            len(local_idxs),
        )
        transfer_id = next(self._next_id)
        with self._state_lock:
            self._inflight[transfer_id] = _Inflight(peer_id)
            self._requests.append(
                _Submit(transfer_id, peer_id, remote_dlist, local_idxs, remote_idxs)
            )
            self._state_cond.notify_all()
        return transfer_id

    def poll(self, peer_id: str | None = None) -> PollResult:
        """Poll inflight transfers.

        When *peer_id* is given, only transfers submitted for that peer_id are
        checked and drained — the transport is shared across peer sessions, so
        an unscoped poll by one session would consume and discard siblings'
        completions. *peer_id* None polls every peer (shutdown drain only).

        Drains the terminal outcomes the progress thread published.
        Completed handles were already released by the progress thread.
        `peer_fault` is set on a scoped poll once *peer_id* is faulted.
        """
        done_ids: list[int] | None = None
        failed_ids: list[int] | None = None
        # Strikes are applied once the batch is classified: poll() sees
        # completions, not their order, so a DONE anywhere in the batch is
        # the success "between" its peer's earlier failures.
        succeeded: set[str] | None = None
        failures: list[tuple[str, str]] | None = None

        with self._state_lock:
            drained: list[tuple[int, _Finished]] = []
            for transfer_id, result in list(self._results.items()):
                entry = self._inflight.get(transfer_id)
                if entry is None:
                    self._results.pop(transfer_id, None)
                    continue
                if entry.retired:
                    continue
                if peer_id is not None and entry.peer_id != peer_id:
                    continue
                drained.append((transfer_id, result))
            for transfer_id, result in drained:
                self._results.pop(transfer_id, None)
                self._inflight.pop(transfer_id, None)
                if result.ok:
                    if done_ids is None:
                        done_ids = []
                    done_ids.append(transfer_id)
                    if succeeded is None:
                        succeeded = set()
                    succeeded.add(result.peer_id)
                else:
                    if failed_ids is None:
                        failed_ids = []
                    failed_ids.append(transfer_id)
                    if result.cause is not None:
                        if failures is None:
                            failures = []
                        failures.append((result.peer_id, result.cause))

            for pid in succeeded or ():
                self._peer_strikes.pop(pid, None)
            for pid, cause in failures or ():
                self._record_transfer_failure(pid, cause)
            fault = self._peer_faults.get(peer_id) if peer_id is not None else None

        if done_ids is None and failed_ids is None and fault is None:
            return _EMPTY_POLL_RESULT
        return PollResult(
            done=done_ids if done_ids is not None else _EMPTY_POLL_RESULT.done,
            failed=failed_ids if failed_ids is not None else _EMPTY_POLL_RESULT.failed,
            peer_fault=fault,
        )

    def poll_retired(self) -> list[int]:
        """Release retired transfers that have stopped; return their ids.

        A transfer stopped once NIXL reports it terminal, by the same rule
        as `cancel(mode="wait")`, but without charging its peer: the
        peer is gone, and a reconnected one under the same id is not at
        fault. A removed peer's remote handles are released once none of
        its retired transfers remain.
        """
        stopped: list[int] = []
        with self._state_lock:
            for tid, _result in list(self._results.items()):
                entry = self._inflight.get(tid)
                if entry is None or not entry.retired:
                    continue
                stopped.append(tid)
                self._results.pop(tid, None)
                self._inflight.pop(tid, None)
        if stopped:
            self._release_deferred_remote()
        return stopped

    def force_release_retired(self, transfer_ids: Iterable[int]) -> None:
        """Release retired transfers that never stopped (bounded hold)."""
        self.cancel(transfer_ids, mode="immediate")
        self._release_deferred_remote()

    def _release_deferred_remote(self) -> None:
        pending: list[_DeferredRemote] = []
        with self._state_lock:
            inflight = set(self._inflight)
            for peer_id, dlist, nixl_name, tids in self._deferred_remote:
                remaining = tids & inflight
                if remaining:
                    pending.append((peer_id, dlist, nixl_name, remaining))
                elif self._agent is not None:
                    self._requests.append(_ReleaseRemote(peer_id, dlist, nixl_name))
                    self._state_cond.notify_all()
        self._deferred_remote = pending

    def cancel(
        self,
        transfer_ids: Iterable[int],
        mode: CancelMode = "immediate",
    ) -> list[int]:
        """Cancel inflight transfers by their IDs.

        See `DataTransport.cancel` for the contract. In "wait" mode, a
        transfer is released only once NIXL reports it terminal. Releasing
        a PROC/PEND handle does not stop the WRITE: the UCX backend frees
        the request without cancelling RMA, and the bytes keep landing. So
        PROC/PEND transfers, and those whose state check or
        `release_xfer_handle` raises, stay in `self._inflight` for a
        later `poll()` to observe. A state check that raises faults the
        peer; only a remote disconnect also counts as terminal (see
        `_is_terminal_state_error`).
        """
        ids = list(transfer_ids)
        if mode == "immediate":
            handles: list[object] = []
            with self._state_lock:
                for tid in ids:
                    entry = self._inflight.pop(tid, None)
                    self._results.pop(tid, None)
                    if (
                        entry is not None
                        and entry.handle is not None
                        and tid not in self._checking
                    ):
                        handles.append(entry.handle)
                if handles:
                    self._requests.append(_ReleaseHandles(tuple(handles)))
                    self._state_cond.notify_all()
            return []

        still_inflight: list[int] = []
        with self._state_lock:
            for tid in ids:
                entry = self._inflight.get(tid)
                if entry is None:
                    self._results.pop(tid, None)
                    continue
                result = self._results.get(tid)
                if result is not None and result.releasable:
                    self._results.pop(tid, None)
                    self._inflight.pop(tid, None)
                    continue
                still_inflight.append(tid)
            if still_inflight:
                self._requests.append(_CancelWait(tuple(still_inflight)))
                self._state_cond.notify_all()
        return still_inflight

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        # Stop accepting registrations and let any in-flight one finish
        # before the agent goes away underneath it.
        self._reg_executor.shutdown(wait=True)
        if not self._stop_progress_thread():
            return
        if self._agent is None:
            return
        with self._state_lock:
            handles = [
                entry.handle
                for entry in self._inflight.values()
                if entry.handle is not None
            ]
            self._inflight.clear()
            self._results.clear()
            self._requests.clear()
            self._checking.clear()
        self._release_handles(handles)
        deferred = self._deferred_remote
        self._deferred_remote = []
        for peer_id, dlist, nixl_name, _tids in deferred:
            self._release_remote_handles(peer_id, dlist, nixl_name)
        with self._peer_lock:
            peers = [
                (
                    peer_id,
                    self._remote_dlists.pop(peer_id),
                    self._peer_nixl_names.pop(peer_id, None),
                )
                for peer_id in list(self._remote_dlists)
            ]
        for peer_id, dlist, nixl_name in peers:
            self._release_remote_handles(peer_id, dlist, nixl_name)
        if self._local_dlist is not None:
            with self._agent_lock:
                self._agent.release_dlist_handle(self._local_dlist)
            self._local_dlist = None
        if self._reg is not None:
            with self._agent_lock:
                self._agent.deregister_memory(self._reg)
            self._reg = None
        self._agent = None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _stop_progress_thread(self) -> bool:
        with self._state_lock:
            self._closing = True
            self._state_cond.notify_all()
        thread = self._progress_thread
        if thread is not None:
            thread.join(timeout=_PROGRESS_JOIN_TIMEOUT_S)
            if thread.is_alive():
                logger.error(
                    "NixlTransport %s: progress thread did not exit within %.1fs",
                    self._agent_name,
                    _PROGRESS_JOIN_TIMEOUT_S,
                )
                return False
            self._progress_thread = None
        return True

    def _progress_loop(self) -> None:
        while True:
            self._service_once()
            with self._state_lock:
                if self._closing:
                    break
                if self._has_work_locked():
                    continue
                self._state_cond.wait()
        self._shutdown_cleanup()

    def _has_work_locked(self) -> bool:
        if self._requests:
            return True
        return any(
            entry.handle is not None
            and tid not in self._checking
            and tid not in self._results
            for tid, entry in self._inflight.items()
        )

    def _drain_requests(self) -> bool:
        did_work = False
        while True:
            with self._state_lock:
                if not self._requests:
                    break
                req = self._requests.popleft()
            did_work = True
            if isinstance(req, _Submit):
                self._process_submit(req)
            elif isinstance(req, _ReleaseRemote):
                self._release_remote_handles(req.peer_id, req.dlist, req.nixl_name)
            elif isinstance(req, _ReleaseHandles):
                self._release_handles(list(req.handles))
            else:
                self._process_cancel_wait(req)
        return did_work

    def _service_once(self) -> bool:
        did_work = self._drain_requests()
        with self._state_lock:
            closing = self._closing
        if not closing and self._check_inflight_once():
            did_work = True
        return did_work

    def _process_submit(self, req: _Submit) -> None:
        tid = req.transfer_id
        with self._state_lock:
            if self._closing or tid not in self._inflight:
                return
        handle = None
        try:
            local_arr = np.asarray(req.local_idxs, dtype=np.int32)
            remote_arr = np.asarray(req.remote_idxs, dtype=np.int32)
            with self._agent_lock:
                handle = self._agent.make_prepped_xfer(
                    "WRITE", self._local_dlist, local_arr, req.remote_dlist, remote_arr
                )
            # transfer() reports a failed post as "ERR" instead of raising.
            with self._agent_lock:
                if self._agent.transfer(handle) == "ERR":
                    raise RuntimeError("transfer() posted with status ERR")
        except Exception as exc:
            logger.warning(
                "NixlTransport %s: write_blocks failed for peer=%s: %s",
                self._agent_name,
                req.peer_id,
                exc,
            )
            if handle is not None:
                self._release_handles([handle])
            with self._state_lock:
                self._record_failure(req.peer_id, exc)
                if tid in self._inflight:
                    self._results[tid] = _Finished(req.peer_id, ok=False)
                self._state_cond.notify_all()
            return
        with self._state_lock:
            entry = self._inflight.get(tid)
            if entry is None or self._closing:
                cancelled = True
            else:
                self._inflight[tid] = entry._replace(handle=handle)
                cancelled = False
                self._state_cond.notify_all()
        if cancelled:
            self._release_handles([handle])

    def _process_cancel_wait(self, req: _CancelWait) -> None:
        for tid in req.transfer_ids:
            with self._state_lock:
                entry = self._inflight.get(tid)
                result = self._results.get(tid)
                if (
                    entry is None
                    or result is None
                    or result.releasable
                    or entry.handle is None
                ):
                    continue
                handle = entry.handle
            try:
                with self._agent_lock:
                    self._agent.release_xfer_handle(handle)
            except Exception as exc:
                logger.debug(
                    "NixlTransport %s: cancel pending for transfer_id=%d: %s",
                    self._agent_name,
                    tid,
                    exc,
                )
                continue
            with self._state_lock:
                entry = self._inflight.get(tid)
                result = self._results.get(tid)
                if entry is not None and result is not None:
                    self._inflight[tid] = entry._replace(handle=None)
                    self._results[tid] = result._replace(releasable=True)

    def _check_inflight_once(self) -> bool:
        """One status-check sweep over the inflight transfers.

        Returns True if any transfer was checked. A transfer with a
        published result is left alone until poll() or cancel() drains it,
        so its handle is never checked and released concurrently.
        """
        with self._state_lock:
            batch = [
                (tid, entry.handle)
                for tid, entry in self._inflight.items()
                if entry.handle is not None
                and tid not in self._checking
                and tid not in self._results
            ]
            for tid, _ in batch:
                self._checking.add(tid)
        if not batch:
            return False
        for tid, handle in batch:
            try:
                with self._agent_lock:
                    outcome: str | Exception = self._agent.check_xfer_state(handle)
            except Exception as exc:
                outcome = exc
            self._finish_check(tid, handle, outcome)
            if self._requests:
                self._drain_requests()
        return True

    def _finish_check(self, tid: int, handle: object, outcome: str | Exception) -> None:
        publish: _Finished | None = None
        with self._state_lock:
            entry = self._inflight.get(tid)
            if entry is None:
                release_cancelled = True
            else:
                release_cancelled = False
                if isinstance(outcome, Exception):
                    if entry.retired:
                        if _is_terminal_state_error(outcome):
                            publish = _Finished(entry.peer_id, ok=False)
                    else:
                        (logger.debug if entry.struck else logger.warning)(
                            "NixlTransport %s: check_xfer_state failed for "
                            "transfer_id=%d: %s",
                            self._agent_name,
                            tid,
                            outcome,
                        )
                        if not entry.struck:
                            entry = entry._replace(struck=True)
                            self._inflight[tid] = entry
                            self._record_state_check_failure(entry.peer_id, outcome)
                        if _is_terminal_state_error(outcome):
                            publish = _Finished(entry.peer_id, ok=False)
                    if publish is None:
                        self._checking.discard(tid)
                        self._state_cond.notify_all()
                        return
                elif outcome == "DONE":
                    publish = _Finished(entry.peer_id, ok=True)
                elif outcome in ("PROC", "PEND"):
                    self._checking.discard(tid)
                    self._state_cond.notify_all()
                    return
                else:
                    cause = None if entry.struck else f"state {outcome}"
                    publish = _Finished(entry.peer_id, ok=False, cause=cause)
        release_ok = True
        try:
            with self._agent_lock:
                self._agent.release_xfer_handle(handle)
        except Exception as exc:
            release_ok = False
            logger.warning(
                "NixlTransport %s: release_xfer_handle failed: %s",
                self._agent_name,
                exc,
            )
        with self._state_lock:
            entry = self._inflight.get(tid)
            if not release_cancelled and entry is not None and publish is not None:
                if release_ok:
                    self._inflight[tid] = entry._replace(handle=None)
                if not release_ok and isinstance(outcome, Exception):
                    # A terminal error drops the handle regardless.
                    release_ok = True
                self._results[tid] = publish._replace(releasable=release_ok)
            self._checking.discard(tid)
            self._state_cond.notify_all()

    def _shutdown_cleanup(self) -> None:
        handles: list[object] = []
        remote: list[_ReleaseRemote] = []
        with self._state_lock:
            while self._requests:
                req = self._requests.popleft()
                if isinstance(req, _ReleaseHandles):
                    handles.extend(req.handles)
                elif isinstance(req, _ReleaseRemote):
                    remote.append(req)
            for entry in self._inflight.values():
                if entry.handle is not None:
                    handles.append(entry.handle)
            self._inflight.clear()
            self._results.clear()
            self._checking.clear()
        self._release_handles(handles)
        for req in remote:
            self._release_remote_handles(req.peer_id, req.dlist, req.nixl_name)

    def _record_failure(self, peer_id: str, exc: Exception) -> None:
        """Classify a NIXL exception: a peer fault, or one strike."""
        status = _peer_fault_status(exc)
        if status is not None:
            self._set_peer_fault(peer_id, status)
        else:
            self._record_transfer_failure(peer_id, f"{type(exc).__name__}: {exc}")

    def _record_state_check_failure(self, peer_id: str, exc: Exception) -> None:
        """Fault *peer_id* for a `check_xfer_state` that raised.

        The bindings raise for every NIXL error status (only success and
        in-progress are returned), so a raise is a failure NIXL reported,
        not a flaky check. A peer whose transfer state can't be trusted is
        torn down rather than given strikes: with strikes, successes to the
        same peer could keep resetting them while the transfer stays
        inflight, holding its pins, for good.
        """
        self._set_peer_fault(
            peer_id,
            _peer_fault_status(exc)
            or f"check_xfer_state raised {type(exc).__name__}: {exc}",
        )

    def _record_transfer_failure(self, peer_id: str, cause: str) -> None:
        strikes = self._peer_strikes.get(peer_id, 0) + 1
        self._peer_strikes[peer_id] = strikes
        if strikes >= _MAX_CONSECUTIVE_TRANSFER_FAILURES:
            self._set_peer_fault(
                peer_id, f"{strikes} consecutive transfer failures (last: {cause})"
            )

    def _set_peer_fault(self, peer_id: str, cause: str) -> None:
        if peer_id in self._peer_faults:
            return
        self._peer_faults[peer_id] = cause
        logger.warning(
            "NixlTransport %s: registration for peer=%s judged unusable: %s",
            self._agent_name,
            peer_id,
            cause,
        )

    def _release_handles(self, handles: list[object]) -> None:
        if self._agent is None:
            return
        for handle in handles:
            try:
                with self._agent_lock:
                    self._agent.release_xfer_handle(handle)
            except Exception as exc:
                logger.warning(
                    "NixlTransport %s: release_xfer_handle failed: %s",
                    self._agent_name,
                    exc,
                )
