# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. When a chunk is stored to the primary tier, cascade it to secondary tiers
   that accept stores for the request
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Chunks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting chunks from eviction until complete_read() is called
"""

import functools
import threading
import time
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.base import (
    Admission,
    Admit,
    Defer,
    FlowId,
    JobSample,
    Skip,
    TransferAdmissionPolicy,
    TransferCandidate,
    TransferFlow,
    TransferPart,
)
from vllm.v1.kv_offload.admission.book import ReservationBook
from vllm.v1.kv_offload.admission.estimators import (
    aggregate_rate,
    median_service,
)
from vllm.v1.kv_offload.admission.factory import create_policy
from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadingParent,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import (
    TIER_LABEL,
    ClaimResult,
    JobId,
    JobResult,
    ParentManager,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)


# Default pause between tier-poll rounds; the user-facing default of the
# ``tier_poll_interval_s`` extra-config key. A round is a non-blocking sweep, so
# this sets how long a peer's request can sit unserved; 1 ms is three orders of
# magnitude below the model step it hides, and matches the pause the p2p tier's
# own drain loops and EngineCoreProc's GIL-yield sleep already use.
DEFAULT_TIER_POLL_INTERVAL_S = 0.001
# How long a round waits for the manager lock before giving up and retrying.
# Bounded so the thread stays responsive to shutdown even if a caller holds the
# lock for a long time, or leaked it.
_TIER_POLL_LOCK_TIMEOUT_S = 1.0
# Warn after this much continuous failure to acquire the lock. Above the 5 s
# warning drain_jobs() emits, so a slow reset_cache() does not warn twice.
_TIER_POLL_STALL_WARN_S = 30.0
# Back off after this much continuous failure (time, not rounds, so a brief
# fault doesn't trip it). Never exit: an idle engine would leave peers unserved.
_TIER_POLL_BACK_OFF_AFTER_S = 30.0
# Minimum wait between rounds while backing off.
_TIER_POLL_BACKOFF_S = 1.0
# Minimum spacing between failure logs.
_TIER_POLL_ERROR_LOG_INTERVAL_S = 30.0
# How long shutdown() waits for the thread to finish its round.
_TIER_POLL_JOIN_TIMEOUT_S = 5.0


@dataclass(slots=True)
class PendingPromotion:
    """Accumulator for chunks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)


@dataclass(slots=True)
class RequestState:
    # Context from the request's latest manager call, forwarded on the calls
    # the manager makes for it later (cascades, plan pins, finalization).
    req_context: ReqContext
    pending_primary_stores: int = 0
    is_finished: bool = False
    request_level_tiers: set[int] | None = None
    skip_cascade_tiers: set[int] | None = None
    # Cascades the store window deferred, oldest first, in prefix order.
    deferred_cascades: list[tuple[int, list[OffloadKey]]] = field(default_factory=list)
    # This waiting episode: when it began, and whether its deadline already
    # sent the request to recompute. Both reset only when the core schedules
    # the request (or preempts it), never by a re-commit.
    wait_since: float | None = None
    skip_rest: bool = False
    # The plan was admitted by the policy and may hold pins.
    admitted: bool = False
    pending_cascade_keys: list[OffloadKey] = field(default_factory=list)
    # Committed plan's key -> source map, populated only by commit_hits().
    plan_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Pins held on readable chunks of the committed plan: taken by the commit,
    # or by its promotion as it claims primary slots, and as each key lands.
    commit_pins: set[OffloadKey] = field(default_factory=set)

    # Promotion jobs submitted on account of this request.
    promotion_job_ids: set[JobId] = field(default_factory=set)


PrimaryAllocFn = Callable[
    [Collection[OffloadKey], ReqContext], tuple[list[OffloadKey], np.ndarray] | None
]


class TieringTransferJob(TransferJob):
    """TransferJob whose keys/chunk_ids are memoized in `_keys_chunks`.

    A promotion job passes `alloc_fn` and materializes lazily, on the
    tier's first access, by claiming primary slots through it. A cascade
    job passes `chunk_ids` instead and is materialized at construction.
    `_keys_chunks is None` means the claim has not been materialized yet.
    """

    def __init__(
        self,
        job_id: JobId,
        req_context: ReqContext,
        keys: Collection[OffloadKey],
        is_promotion: bool,
        alloc_fn: PrimaryAllocFn | None = None,
        chunk_ids: np.ndarray | None = None,
    ):
        super().__init__(job_id, req_context, is_promotion=is_promotion)
        self.requested_keys = keys
        self._alloc_fn = alloc_fn
        self._is_alloc_failed = False
        self._is_cancelled = False
        self._keys_chunks: tuple[Collection[OffloadKey], np.ndarray] | None = None

        if is_promotion:
            assert alloc_fn is not None and chunk_ids is None, (
                "Promotion jobs materialize lazily"
            )
        else:
            # Materialized at construction
            assert chunk_ids is not None and alloc_fn is None, (
                "Cascade jobs must materialize at construction"
            )
            assert len(chunk_ids) == len(keys), "Mismatch between chunk IDs and keys"
            self._keys_chunks = (keys, chunk_ids)

    def is_materialized(self) -> bool:
        return self._keys_chunks is not None

    def maybe_cancel(self) -> bool:
        """Cancel if not already materialized. Cancellation denies job
        materialization. Run under manager lock.
        """
        if self._is_cancelled or self.is_materialized():
            return False
        self._is_cancelled = True
        return True

    def materialize(self) -> bool:
        if not self.is_promotion:
            # Cascade jobs materialize at construction
            return True

        if self.is_cancelled:
            return False

        assert self._keys_chunks is None and not self._is_alloc_failed, (
            f"TransferJob {self.job_id} materialized more than once"
        )
        assert self._alloc_fn is not None
        alloc = self._alloc_fn(self.requested_keys, self.req_context)
        if alloc is None:
            self._is_alloc_failed = True
            return False
        self._keys_chunks = alloc
        return True

    @property
    def is_cancelled(self) -> bool:
        return self._is_cancelled

    @property
    def keys(self) -> Collection[OffloadKey]:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[0]

    @property
    def chunk_ids(self) -> np.ndarray:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[1]


class JobMetadata(NamedTuple):
    transfer_job: TieringTransferJob
    tier_idx: int


class _SecondaryCopy(NamedTuple):
    """Where a key was found, or that no tier has converged yet."""

    tier_idx: int | None
    result: LookupResult


class _DeferredRelease(NamedTuple):
    event: threading.Event
    tier_idx: int
    chunk_ids: list[int]
    deferred_at: float


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing operations. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion | None,
        **cpu_manager_kwargs: Any,
    ):
        super().__init__(num_chunks=num_chunks, **cpu_manager_kwargs)
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.complete_read = self.complete_load
        # Chunks of failed writes the writer may still be filling; their
        # release to the free pool is deferred until release_deferred_write().
        self._deferred_release_chunk_ids: set[int] = set()

        self._kv_memoryview = (
            mmap_region.create_kv_memoryview()
            if mmap_region is not None
            else memoryview(b"")
        )

    def prepare_write(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """Prepare a secondary-to-primary write. It has no store trigger."""
        return self._prepare_store(keys, req_context)

    def complete_write(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        """Complete a secondary-to-primary write."""
        self._complete_store(keys, req_context, success)

    def prepare_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Pin chunks without recording a request access: for a
        CPU-to-secondary transfer, or to hold a committed plan until its load.

        Cascade reads and commit pins are implementation details of tiering,
        not request accesses, so they must not alter request-scoped recency.
        """
        return self._prepare_load(keys, req_context, record_access=False)

    def defer_write_release(self, keys: Collection[OffloadKey]) -> list[int]:
        """Fail pending writes like `complete_write(False)`, deferring the release.

        The keys leave the cache (lookups miss and a later store allocates a
        fresh chunk), while the chunks stay counted as write-pending and out
        of the free pool. Returns the deferred chunk ids, to be passed to
        `release_deferred_write` once the writer can no longer touch them.
        """
        chunk_ids: list[int] = []
        for key in keys:
            chunk = self._policy.get(key)
            # Every key must still be pending, or a chunk the tier may still
            # write to would go unheld.
            assert chunk is not None and not chunk.is_ready, (
                f"defer_write_release: key {key!r} is not a pending write"
            )
            self._policy.remove(key)
            self._retention.on_chunk_evicted(key)
            self._deferred_release_chunk_ids.add(chunk.chunk_id)
            chunk_ids.append(chunk.chunk_id)
        if chunk_ids and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=list(keys),
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )
        return chunk_ids

    def release_deferred_write(self, chunk_ids: Iterable[int]) -> None:
        """Complete a deferred release: return the chunks to the free pool."""
        for chunk_id in chunk_ids:
            self._deferred_release_chunk_ids.remove(chunk_id)
            self._num_write_pending_chunks -= 1
            self._free_list.append(chunk_id)

    @property
    def num_deferred_release_chunks(self) -> int:
        return len(self._deferred_release_chunk_ids)

    @override
    def reset_cache(self) -> None:
        assert not self._deferred_release_chunk_ids, (
            "reset_cache with deferred-release chunks: a tier may still write to them"
        )
        super().reset_cache()

    def get_kv_memoryview(self) -> memoryview:
        """Return the primary KV view, or an empty view if the scheduler has no mapping.

        A mapped view has shape (num_chunks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address chunk *c* as
        `view[c]`.
        """
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        if self._mmap_region is not None:
            self._mmap_region.cleanup()


class _SecondaryTierFacingParent(ParentManager):
    """Wrapper that implements ParentManager by delegating to the
    TieringOffloadingManager with exclude_tier_idx set to the origin tier."""

    __slots__ = ("_m", "_origin_idx")

    def __init__(
        self,
        manager: "TieringOffloadingManager",
        tier_idx: int,
    ):
        self._m = manager
        self._origin_idx = tier_idx

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return self._m.on_new_request(req_context, exclude_tier_idx=self._origin_idx)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return self._m.lookup(key, req_context, exclude_tier_idx=self._origin_idx)

    def claim_hits(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        # Settle finished jobs first, as lookup does.
        self._m._maybe_process_finished_jobs()
        return self._m._claim(keys, req_context, self._origin_idx, promote=promote)

    def is_landing(self, key: OffloadKey, req_context: ReqContext) -> bool:
        return self._m._is_landing(key, req_context)

    def on_request_finished(self, req_context: ReqContext) -> None:
        return self._m.on_request_finished(
            req_context, exclude_tier_idx=self._origin_idx
        )

    def on_demand(self, keys: Collection[OffloadKey], at: float) -> None:
        self._m.primary_tier.on_demand(keys, at)

    def refresh_request(self, req_id: str) -> None:
        self._m._ready_lookups.add(req_id)


class TieringOffloadingManager(OffloadingManager):
    """Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        lock: threading.Lock,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
        tier_poll_interval_s: float = DEFAULT_TIER_POLL_INTERVAL_S,
        offloading_parent: OffloadingParent | None = None,
        promotion_window_bytes: int | None = None,
        admission_policy: str = "static",
        cascade_share: float | None = None,
    ):
        """Initialize the TieringOffloadingManager.

        Args:
            lock: Manager lock, to be held when calling into this Manager's
                functions (for example by the secondary tiers).
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.
            tier_poll_interval_s: Pause between tier-poll rounds for
                tiers that set tolerates_off_thread_polling. Zero or negative
                disables the thread, leaving those tiers serviced once per
                engine step as before.
            offloading_parent: The layer that owns GPU access and scheduler
                state. The manager calls it at its poll safe points when a
                tier signals, through its parent handle, that an async lookup
                has resolved.
            promotion_window_bytes: Bytes the promotion flow may hold at once.
                None leaves promotions unbounded. A policy that measures its
                own window treats it as the hard cap.
            admission_policy: The policy that decides transfers: "static" or
                "adaptive".
            cascade_share: The fraction of a tier's capacity guaranteed to
                cascades, overriding its backpressure; None leaves cascades to
                the detector alone.

        """
        # Guards this manager and every tier it composes, the primary tier
        # included. A real lock because the tier-poll thread enters the
        # manager too; the primary tier has none of its own.
        self._lock = lock
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []
        self._offloading_parent = offloading_parent
        # Requests whose async probes resolved and that should be re-looked-up
        # at the next safe point. Filled by ParentManager.refresh_request from
        # a tier, always under this manager's lock.
        self._ready_lookups: set[str] = set()
        # Requests already handed to the parent. A deferred parent may run
        # them after returning, so their promotions are flushed on later safe
        # points until the request finishes.
        self._issued_lookups: set[str] = set()
        # Guards against re-entering the connector through a lookup the
        # queued-work drain itself starts.
        self._processing_ready_lookups = False

        self._job_id_counter: int = 0
        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # TransferJob.is_promotion distinguishes direction:
        #   True:  secondary → primary (promotion)
        #   False: primary → secondary (cascade)
        self._jobs: dict[JobId, JobMetadata] = {}
        # Finished promotions whose failed chunks await release until the tier
        # sets their JobResult.deferred_release event.
        self._deferred_releases: dict[JobId, _DeferredRelease] = {}
        # Set by reset_cache() until on_reset_flushed(); see lookup().
        self._promotions_held = False
        primary_chunk_size = 0
        if self.secondary_tiers:
            primary_view = self.primary_tier.get_kv_memoryview()
            assert primary_view.strides is not None
            primary_chunk_size = primary_view.strides[0]
        self._metrics = TieringMetricsTracker(
            tier_types=[tier.tier_type for tier in self.secondary_tiers],
            num_primary_chunks=self.primary_tier._num_chunks,
            primary_chunk_size=primary_chunk_size,
        )

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in on_schedule_end().
        # Keyed by (tier_idx, req_context.req_id) so multiple lookup() calls for
        # the same request within a step coalesce into one PendingPromotion.
        self._pending_load_submissions: dict[int, dict[str, PendingPromotion]] = {}

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in on_schedule_end().
        self._processed_jobs_this_step: bool = False

        # Per-request state for prepared GPU->primary stores and finalization.
        # Secondary tiers are finalized only after pending primary stores reach
        # complete_store(), since complete_store() can still submit cascades.
        self._req_state: dict[str, RequestState] = {}

        # Cached ParentManager wrappers for each secondary tier.
        self._tier_parents: dict[SecondaryTierManager, _SecondaryTierFacingParent] = {
            tier: _SecondaryTierFacingParent(self, tier_idx)
            for tier_idx, tier in enumerate(self.secondary_tiers)
        }
        self._tier_index: dict[SecondaryTierManager, int] = {
            tier: i for i, tier in enumerate(self.secondary_tiers)
        }

        # Tiers that serve external requests, and so must also be serviced
        # between engine steps.
        self._polled_tiers: list[SecondaryTierManager] = [
            tier for tier in self.secondary_tiers if tier.tolerates_off_thread_polling
        ]
        # A refresh walks every readable tier; run it off-thread only when
        # they all tolerate that.
        self._refresh_off_thread = all(
            tier.tolerates_off_thread_polling
            for tier in self.secondary_tiers
            if tier.access_mode.can_read
        )
        self._tier_poll_interval_s = tier_poll_interval_s
        self._tier_poll_stop = threading.Event()
        self._tier_poll_thread: threading.Thread | None = None
        self._start_tier_poll_thread()

        # Bytes each request holds in each flow of this level, and the policy
        # that decides admissions. The book is the mechanism; the policy sizes
        # the promotion window.
        self._chunk_size_bytes = 0
        if self.secondary_tiers:
            primary_view = self.primary_tier.get_kv_memoryview()
            assert primary_view.strides is not None
            self._chunk_size_bytes = primary_view.strides[0]
        self._book = ReservationBook()
        self._admission_policy: TransferAdmissionPolicy = create_policy(
            admission_policy,
            promotion_window_bytes,
            cascade_share=cascade_share,
            cpu_capacity_bytes=(self.primary_tier._num_chunks * self._chunk_size_bytes),
        )
        # Requests whose commit left data pending, keyed with the scheduler
        # rank that orders them; and whether a release freed room worth a wake.
        self._waiting: dict[str, tuple[int, int]] = {}
        # Requests the window or capacity deferred. A candidate is never
        # admitted past an older deferred one on the same flow.
        self._deferred_rank: dict[str, tuple[int, int]] = {}
        # When each request's first promotion job started, for the plan-span
        # latency a wait is priced with.
        self._promotion_started: dict[str, float] = {}
        # The mechanism's recompute price, independent of the policy.
        self._recompute_floor_bytes_per_s = 0.0
        # Completed cascade jobs per tier: (time, bytes, service). The
        # store window is the tier's bandwidth-delay product plus one batch.
        self._store_samples: dict[int, deque[tuple[float, int, float]]] = {}
        # Completed promotion transfers per tier, same shape: the tier's own
        # read throughput and latency.
        self._read_samples: dict[int, deque[tuple[float, int, float]]] = {}
        # Why each waiting request deferred ("window", "capacity", "store").
        # The wait clock itself lives on the request state.
        # Prefix sums of waiting hit bytes in rank order, so a candidate's
        # "bytes ahead" includes deferred requests, not only admitted ones.
        self._ahead_dirty = True
        self._ahead_ranks: list[tuple[int, int]] = []
        self._ahead_prefix: list[int] = [0]
        self._defer_kind: dict[str, str] = {}
        self._last_defer_log = 0.0
        self._last_wake_log = 0.0
        self._capacity_skips = 0
        self._window_skips = 0
        self._slow_warned: set[str] = set()
        self._admit_count = 0
        # TEMP: wait times from first deferral to admission.
        self._admit_waits: list[float] = []

        # set of keys being promoted
        self._inflight_promotion_keys: set[OffloadKey] = set()
        # Keys of in-flight promotions that have not claimed a primary slot.
        self._unallocated_promotion_keys: set[OffloadKey] = set()
        # Requests whose promotion failed to allocate primary slots
        # atleast once. Request discarded in _maybe_finalize_request.
        self._promotion_failed_requests: set[str] = set()

    @override
    def on_workers_ready(self) -> None:
        for tier in self.secondary_tiers:
            tier.start_background_init()

    @property
    @override
    def lock(self) -> threading.Lock:
        return self._lock

    # ------------------------------------------------------------------
    # Tier polling
    # ------------------------------------------------------------------

    def _start_tier_poll_thread(self) -> None:
        """Start the tier-poll thread, if any tier asked for one."""
        if not self._polled_tiers or self._tier_poll_interval_s <= 0:
            return
        self._tier_poll_thread = threading.Thread(
            target=self._tier_poll_loop,
            name="vllm_offload_tier_poll",
            daemon=True,
        )
        self._tier_poll_thread.start()
        logger.info(
            "KV offload tier-poll thread started for tier(s) %s, interval %.3fs",
            [tier.tier_type for tier in self._polled_tiers],
            self._tier_poll_interval_s,
        )

    def _stop_tier_poll_thread(self) -> None:
        """Stop and join the tier-poll thread.

        Must run before any tier teardown: the thread drives tier transports,
        and closing one underneath it can crash the process rather than raise.
        """
        self._tier_poll_stop.set()
        thread = self._tier_poll_thread
        if thread is None:
            return
        thread.join(timeout=_TIER_POLL_JOIN_TIMEOUT_S)
        if thread.is_alive():
            logger.error(
                "KV offload tier-poll thread did not exit within %.1fs",
                _TIER_POLL_JOIN_TIMEOUT_S,
            )
        else:
            self._tier_poll_thread = None

    def _tier_poll_loop(self) -> None:
        stalled_since: float | None = None
        # Current failure run: start, count, and last log time.
        failing_since: float | None = None
        failures = 0
        last_error_log = 0.0
        backing_off = False
        backoff_s = max(self._tier_poll_interval_s, _TIER_POLL_BACKOFF_S)
        while not self._tier_poll_stop.is_set():
            if not self._lock.acquire(timeout=_TIER_POLL_LOCK_TIMEOUT_S):
                now = time.monotonic()
                if stalled_since is None:
                    stalled_since = now
                elif now - stalled_since > _TIER_POLL_STALL_WARN_S:
                    logger.warning(
                        "KV offload tier-poll thread has not acquired the "
                        "manager lock for %.0fs; peer requests are only being "
                        "served at engine-step boundaries.",
                        now - stalled_since,
                    )
                    stalled_since = None
                continue
            stalled_since = None
            try:
                self.poll_tiers()
                failing_since = None
                failures = 0
            except Exception:
                # Keep retrying so peers are served while idle. Rate-limit
                # logs: traceback on the first failure, a summary after.
                now = time.monotonic()
                if failing_since is None:
                    failing_since = now
                failures += 1
                if now - last_error_log >= _TIER_POLL_ERROR_LOG_INTERVAL_S:
                    last_error_log = now
                    if failures == 1:
                        logger.exception("KV offload tier-poll round failed")
                    else:
                        logger.warning(
                            "KV offload tier-poll thread has failed %d "
                            "consecutive rounds (%.0fs); still retrying so "
                            "peers are served while the engine is idle.",
                            failures,
                            now - failing_since,
                        )
            finally:
                self._lock.release()
            if (
                failing_since is not None
                and time.monotonic() - failing_since >= _TIER_POLL_BACK_OFF_AFTER_S
            ):
                if not backing_off:
                    logger.error(
                        "KV offload tier-poll thread backing off to %.1fs "
                        "after %.0fs of consecutive failures; it keeps "
                        "retrying so peers are still served while the engine "
                        "is idle.",
                        backoff_s,
                        _TIER_POLL_BACK_OFF_AFTER_S,
                    )
                    backing_off = True
                self._tier_poll_stop.wait(backoff_s)
                continue
            backing_off = False
            # Yield unconditionally, and only after release(). Python locks are
            # not fair, so a release-then-reacquire loop could starve the
            # scheduler thread; this pause is what bounds its wait to one round.
            self._tier_poll_stop.wait(self._tier_poll_interval_s)

    def poll_tiers(self) -> None:
        """Advance the control plane of tiers that cannot wait for a step.

        Polls those tiers for finished jobs and lets them serve whatever their
        counterpart has asked for -- the same two steps on_schedule_end() runs,
        narrowed to the tiers that opted in.

        Excludes _flush_pending_cascades() and the unfiltered
        _flush_pending_promotions() by design: both are per-step batching
        points, and running them here would fragment batches the scheduler
        thread accumulated during schedule(). The exception is the filtered
        flush for a request a tier asked to re-look-up: that request's own
        batch is submitted here so its fetch does not wait for the step
        boundary.

        The caller must hold self.lock for the whole call. serve_external_requests()
        relies on that: it establishes lookup() HITs and then pins them, and the
        two must not be separated by an eviction.

        Serving can look keys up through the parent, and lookup() runs the
        step's once-per-step poll. From here that poll would reach every tier
        off-thread, re-enter the serving tier's get_finished_jobs() from inside
        its own serve, and leave the gate set so the next step skips its poll.
        The round has just polled its tiers itself, so it holds the gate shut
        for its duration and then puts it back untouched.
        """
        gate = self._processed_jobs_this_step
        self._processed_jobs_this_step = True
        try:
            self._process_finished_jobs(self._polled_tiers)
            for tier in self._polled_tiers:
                tier.serve_external_requests(self._tier_parents[tier])
            if self._refresh_off_thread:
                self._process_ready_lookups(self._polled_tiers)
        finally:
            self._processed_jobs_this_step = gate

    @property
    def _transfer_jobs(self) -> dict[JobId, JobMetadata]:
        return self._jobs

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def _register_job(self, transfer_job: TieringTransferJob, tier_idx: int) -> None:
        job_metadata = JobMetadata(transfer_job, tier_idx)
        self._jobs[transfer_job.job_id] = job_metadata
        if transfer_job.is_promotion:
            state = self._req_state[transfer_job.req_context.req_id]
            state.promotion_job_ids.add(transfer_job.job_id)
        self._metrics.on_job_registered(job_metadata)

    def _pop_job(self, job_id: JobId) -> JobMetadata | None:
        job_metadata = self._jobs.pop(job_id, None)
        if job_metadata is not None and job_metadata.transfer_job.is_promotion:
            state = self._req_state.get(job_metadata.transfer_job.req_context.req_id)
            if state is not None:
                state.promotion_job_ids.discard(job_id)
        return job_metadata

    def _maybe_process_finished_jobs(self):
        """Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in on_schedule_end() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _maybe_update_plan_sources(
        self, job_metadata: JobMetadata, failed_keys: Collection[OffloadKey]
    ):
        """Update request load sources for failed keys of a transfer job"""
        transfer_job = job_metadata.transfer_job
        state = self._req_state.get(transfer_job.req_context.req_id)
        if state is not None:
            source = self.secondary_tiers[job_metadata.tier_idx].cache_hit_source
            for key in failed_keys:
                if state.plan_sources.get(key) == source:
                    del state.plan_sources[key]
            self._ahead_dirty = True

    def _service_time(
        self, transfer_job: TieringTransferJob, completed_job: JobResult
    ) -> float:
        """The job's transfer time, excluding time spent queueing at the tier."""
        if completed_job.transfer_time is not None:
            return max(completed_job.transfer_time, 0.0)
        finished_at = completed_job.finished_at
        if finished_at is None:
            finished_at = time.monotonic()
        return max(finished_at - transfer_job.submit_time, 0.0)

    def _complete_promotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        transfer_job = job_metadata.transfer_job
        req_id = transfer_job.req_context.req_id
        requested = transfer_job.requested_keys
        tier_idx = job_metadata.tier_idx

        if transfer_job.is_cancelled:
            assert not transfer_job.is_materialized()
            return

        self._drop_promotion_keys({tier_idx: requested})
        self._observe_promotion_job(tier_idx, completed_job)
        self._observe_plan_span(req_id, tier_idx, completed_job.success)

        self._admission_policy.on_job_finished(
            JobSample(
                flow_id=FlowId(TransferFlow.LOAD, tier_idx),
                num_bytes=(
                    completed_job.transfer_bytes
                    if completed_job.transfer_bytes is not None
                    else len(requested) * self._chunk_size_bytes
                ),
                elapsed_s=self._service_time(transfer_job, completed_job),
                success=completed_job.success,
            )
        )

        if not transfer_job.is_materialized():
            ## Promotion failed. lets not doom the request into a retry loop.
            self._book.release(
                req_id,
                FlowId(TransferFlow.LOAD, tier_idx),
                len(requested) * self._chunk_size_bytes,
            )
            if req_id in self._req_state:
                self._promotion_failed_requests.add(req_id)
            self._maybe_update_plan_sources(job_metadata, set(requested))
            return

        if completed_job.success:
            successful_keys = transfer_job.keys
        else:
            successful_keys = completed_job.successful_keys or ()
            assert set(transfer_job.keys).issuperset(successful_keys), (
                f"Finished promotion job_id {completed_job.job_id} "
                "reported unknown successful keys"
            )
        failed_keys = set(transfer_job.keys) - set(successful_keys)

        # Keys the promotion skipped because they were already in the
        # primary and were not fetched from the tier for this request; drop
        # their entries so they are reported as host hits.
        already_in_primary = set(requested) - set(transfer_job.keys)
        self._maybe_update_plan_sources(job_metadata, failed_keys | already_in_primary)

        # Landed data the plan still holds stays in the window until its load
        # consumes it; everything else leaves now.
        state = self._req_state.get(req_id)
        held = (
            sum(key in state.plan_sources for key in successful_keys)
            if state is not None
            else 0
        )
        self._book.release(
            req_id,
            FlowId(TransferFlow.LOAD, tier_idx),
            (len(requested) - held) * self._chunk_size_bytes,
        )

        if successful_keys:
            self.primary_tier.complete_write(
                successful_keys,
                transfer_job.req_context,
                True,
            )
            self._pin_for_plans(successful_keys)
        if not failed_keys:
            assert completed_job.deferred_release is None
        elif completed_job.deferred_release is not None:
            chunk_ids = self.primary_tier.defer_write_release(failed_keys)
            self._deferred_releases[completed_job.job_id] = _DeferredRelease(
                event=completed_job.deferred_release,
                tier_idx=job_metadata.tier_idx,
                chunk_ids=chunk_ids,
                deferred_at=time.monotonic(),
            )
            self._metrics.on_release_deferred(job_metadata.tier_idx, len(chunk_ids))
        else:
            self.primary_tier.complete_write(
                failed_keys,
                transfer_job.req_context,
                False,
            )

    def _process_finished_jobs(
        self,
        tiers: Sequence[SecondaryTierManager] | None = None,
    ):
        """Unconditionally poll secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make chunks available

        Args:
            tiers: Tiers to poll. Defaults to every secondary tier. Pass a
                subset to poll only the tiers a caller is responsible for, so
                a tier that expects to be polled on the scheduler thread is
                not dragged elsewhere.

        """
        if tiers is None:
            tiers = self.secondary_tiers
        for tier in tiers:
            i = self._tier_index[tier]
            finished_jobs = list(tier.get_finished_jobs())
            tier.report_demand(self._tier_parents[tier])
            for completed_job in finished_jobs:
                job_id = completed_job.job_id
                job_metadata = self._pop_job(job_id)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _jobs"
                )
                assert job_metadata.tier_idx == i, (
                    f"Finished job_id {job_id} reported by tier #{i}"
                    f" but belongs to tier #{job_metadata.tier_idx}"
                )
                transfer_job = job_metadata.transfer_job
                assert (
                    transfer_job.is_promotion or completed_job.deferred_release is None
                )
                self._metrics.on_job_finished(job_metadata, completed_job)

                if transfer_job.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make chunks available in primary tier.
                    self._complete_promotion(job_metadata, completed_job)
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary chunks.
                    self._book.release(
                        transfer_job.req_context.req_id,
                        FlowId(TransferFlow.STORE, i),
                        len(transfer_job.keys) * self._chunk_size_bytes,
                    )
                    self._admission_policy.on_job_finished(
                        JobSample(
                            flow_id=FlowId(TransferFlow.STORE, i),
                            num_bytes=(
                                completed_job.transfer_bytes
                                if completed_job.transfer_bytes is not None
                                else len(transfer_job.keys) * self._chunk_size_bytes
                            ),
                            elapsed_s=self._service_time(transfer_job, completed_job),
                            success=completed_job.success,
                        )
                    )
                    self.primary_tier.complete_read(
                        transfer_job.keys, transfer_job.req_context
                    )
                    samples = self._store_samples.setdefault(i, deque(maxlen=64))
                    samples.append(
                        (
                            time.monotonic(),
                            len(transfer_job.keys) * self._chunk_size_bytes,
                            self._service_time(transfer_job, completed_job),
                        )
                    )
                    self._update_backpressure(tier, job_metadata, completed_job)
            if self._deferred_releases:
                self._complete_deferred_releases(i)

    def _complete_deferred_releases(self, tier_idx: int) -> None:
        released = [
            job_id
            for job_id, deferred in self._deferred_releases.items()
            if deferred.tier_idx == tier_idx and deferred.event.is_set()
        ]
        now = time.monotonic()
        for job_id in released:
            deferred = self._deferred_releases.pop(job_id)
            self.primary_tier.release_deferred_write(deferred.chunk_ids)
            self._metrics.on_deferred_release_done(
                tier_idx, len(deferred.chunk_ids), now - deferred.deferred_at
            )

    def _should_store_to_tier(
        self, req_context: ReqContext, tier_idx: int, num_blocks: int
    ) -> Admission:
        """Ask the policy about a cascade. Skip sticks, Defer is retried."""
        tier = self.secondary_tiers[tier_idx]
        # A read-only tier never accepts stores; skipping the job here (rather
        # than in the tier) avoids pinning primary chunks for a job that would
        # never complete.
        if not tier.access_mode.can_write:
            return Skip()
        detector = tier.bp_detector
        refused: frozenset[FlowId] = frozenset()
        if detector is not None and not detector.policy.should_store(detector):
            refused = frozenset({FlowId(TransferFlow.STORE, tier_idx)})
        candidate = TransferCandidate(
            req_id=req_context.req_id,
            parts=(
                TransferPart(
                    FlowId(TransferFlow.STORE, tier_idx),
                    num_blocks * self._chunk_size_bytes,
                ),
            ),
            refused=refused,
        )
        admission = self._admission_policy.admit(candidate, self._book)
        if isinstance(admission, Admit) and self._store_window_full(
            tier_idx, num_blocks
        ):
            admission = Defer()
        if isinstance(admission, Skip):
            if detector is not None:
                # Record the drop only once the policy has had its say, so an
                # overriding floor is not counted as a drop.
                detector.policy.on_store_skipped(num_blocks)
            self._mark_cascade_skip(req_context, tier_idx)
        return admission

    def _store_window_full(self, tier_idx: int, num_blocks: int) -> bool:
        """Whether one more cascade would exceed the tier's store window.

        The window bounds admitted writes to the tier's bandwidth-delay
        product plus this batch, so chunks awaiting a cascade stay ordinary
        evictable cache entries instead of pinning the tier.
        """
        batch = num_blocks * self._chunk_size_bytes
        held = self._book.total_bytes(FlowId(TransferFlow.STORE, tier_idx))
        samples = self._store_samples.get(tier_idx)
        if not samples:
            # Unmeasured: one batch in flight at a time.
            return held > 0
        rate = aggregate_rate(samples)
        service = median_service(samples)
        if not rate or not service:
            return True
        window = rate * service + batch
        return held + batch > window

    def _missing_on_tier(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        tier_idx: int,
    ) -> list[OffloadKey]:
        """Keys the destination does not already hold.

        A cascade that rewrites a key the tier already has spends window
        bytes and bandwidth for nothing.
        """
        tier = self.secondary_tiers[tier_idx]
        return [
            key for key in keys if tier.lookup(key, req_context) is not LookupResult.HIT
        ]

    def _mark_cascade_skip(self, req_context: ReqContext, tier_idx: int) -> None:
        """A skip sticks for the request's prefix: a hole is worth nothing."""
        state = self._get_req_state(req_context)
        if state.skip_cascade_tiers is None:
            state.skip_cascade_tiers = set()
        state.skip_cascade_tiers.add(tier_idx)

    def _submit_cascade(
        self, keys: Collection[OffloadKey], req_context: ReqContext, tier_idx: int
    ) -> None:
        claim = self._claim(keys, req_context, tier_idx, promote=False)
        assert not claim.pending_keys and not claim.missing_keys
        if claim.job is not None:
            self.secondary_tiers[tier_idx].submit_store(claim.job)

    def _defer_cascade(
        self,
        req_context: ReqContext,
        tier_idx: int,
        keys: Collection[OffloadKey],
    ) -> None:
        state = self._get_req_state(req_context)
        for entry_tier, entry_keys in state.deferred_cascades:
            if entry_tier == tier_idx:
                entry_keys.extend(key for key in keys if key not in entry_keys)
                return
        state.deferred_cascades.append((tier_idx, list(keys)))

    def _retry_deferred_cascades(self) -> None:
        """Admit deferred cascades oldest first while their window has room.

        A candidate whose chunks were evicted meanwhile is a sticky skip: a
        stored prefix with a hole in it is worth nothing.
        """
        for req_id in sorted(
            self._req_state, key=lambda r: self._rank_of(self._req_state[r])
        ):
            state = self._req_state.get(req_id)
            if state is None:
                continue
            for entry in list(state.deferred_cascades):
                tier_idx, keys = entry
                resident = all(
                    self.primary_tier.lookup(key, state.req_context) is LookupResult.HIT
                    for key in keys
                )
                if not resident:
                    self._mark_cascade_skip(state.req_context, tier_idx)
                    state.deferred_cascades.remove(entry)
                    continue
                admission = self._should_store_to_tier(
                    state.req_context, tier_idx, len(keys)
                )
                if isinstance(admission, Defer):
                    return
                state.deferred_cascades.remove(entry)
                if isinstance(admission, Admit):
                    self._submit_cascade(keys, state.req_context, tier_idx)

    def _update_backpressure(
        self,
        tier: SecondaryTierManager,
        job_metadata: JobMetadata,
        completed_job: JobResult,
    ) -> None:
        detector = tier.bp_detector
        if detector is None:
            return
        was_under_pressure = detector.is_under_pressure()
        if completed_job.success:
            tj = job_metadata.transfer_job
            num_bytes = (
                completed_job.transfer_bytes
                if completed_job.transfer_bytes is not None
                else len(tj.keys) * tier.block_size_bytes
            )
            finished_at = completed_job.finished_at
            if finished_at is None:
                finished_at = time.monotonic()
            detector.update(finished_at - tj.submit_time, num_bytes)
        else:
            detector.on_store_failed()
        if detector.is_under_pressure() != was_under_pressure:
            tier_idx = self._tier_index[tier]
            logger.info(
                "Tier #%d (%s) back-pressure %s (stats=%s)",
                tier_idx,
                tier.tier_type,
                "activated" if detector.is_under_pressure() else "cleared",
                detector.stats,
            )

    @override
    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
        record_sync: bool = True,
    ) -> LookupResult:
        """Check whether a single chunk is offloaded and ready.

        Discovery only: nothing is promoted here; commit_hits() promotes a
        chunk held only by a secondary tier.

        Algorithm:
            1. Process any completed async jobs first.
            2. Query primary tier — short-circuit on hit or in-flight.
            3. On primary miss, query secondary tiers — stop on first hit.

        Args:
            key: Chunk hash to look up.
            req_context: Per-request context.
            exclude_tier_idx: Skip this tier index during the lookup.
            record_sync: Record blocking lookup time and queried keys. False
                for an off-step refresh.

        Returns:
            HIT       — chunk is ready in the primary tier.
            HIT_PENDING — chunk found but not yet readable: a write in
                        flight on the primary tier, a promotion queued
                        or started, or a copy only on a secondary tier.
            RETRY     — a secondary tier has not converged.
            MISS      — chunk not found in any tier, held only by a
                        secondary tier for a request whose promotion
                        failed, or promotions are held after a cache
                        reset (see reset_cache()).

        """
        # Poll first so a promotion that finished since the last call is
        # already reflected as HIT (not stale HIT_PENDING/MISS) below.
        self._maybe_process_finished_jobs()
        self._record_req_context(req_context)

        start_time = time.monotonic()
        primary_hit = self.primary_tier.lookup(key, req_context)
        lookup_duration = time.monotonic() - start_time
        self._metrics.on_lookup(
            req_context,
            key,
            self._metrics.primary_tier_label,
            primary_hit,
            lookup_duration,
            record_sync=record_sync,
        )
        if primary_hit is LookupResult.HIT:
            return LookupResult.HIT
        if primary_hit is LookupResult.HIT_PENDING:
            return LookupResult.HIT_PENDING
        if self._promotion_cannot_hit(key):
            return LookupResult.MISS
        if key in self._inflight_promotion_keys:
            return LookupResult.HIT_PENDING
        if self._promotions_held:
            return LookupResult.MISS

        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not tier.access_mode.can_read:
                # A write-only tier never serves loads.
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            labelvalues = self._metrics.tier_label(i)
            start_time = time.monotonic()
            result = tier.lookup(key, req_context)
            lookup_duration = time.monotonic() - start_time
            if result is LookupResult.HIT:
                self._metrics.on_lookup(
                    req_context,
                    key,
                    labelvalues,
                    result,
                    lookup_duration,
                    record_sync=record_sync,
                )
                if req_context.req_id in self._promotion_failed_requests:
                    return LookupResult.MISS
                return LookupResult.HIT_PENDING
            if result is LookupResult.RETRY:
                any_retry = True
            self._metrics.on_lookup(
                req_context,
                key,
                labelvalues,
                result,
                lookup_duration,
                record_sync=record_sync,
            )

        if any_retry:
            return LookupResult.RETRY
        return LookupResult.MISS

    @override
    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        """Record the set a request will read and return its provenance.

        Promotes every key held only by a secondary tier, all or nothing: if
        a key is not present, or the primary tier cannot fit every promotion
        the set needs, the whole set is released, nothing is queued, and None
        is returned. Readable keys are pinned now if nothing is promoted;
        otherwise the promotion pins them as it claims primary slots, so the
        request holds both or neither. A promoted key is pinned when it lands.

        Runs while the request is considered for scheduling, before its device
        blocks are allocated; an unscheduled request's pins are released at
        the end of the step. A repeat call reconciles the plan, promotes a key
        evicted since, or else re-pins readable keys; an empty set releases it.

        Args:
            keys: Every key the load will read.
            req_context: Per-request context.

        Returns:
            A mapping from each key to the tier it came from, or None if part
            of the set cannot be served from offloaded cache.

        """
        self._maybe_process_finished_jobs()
        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        if not keys:
            self._release_plan(req_id)
            return None
        keys = list(dict.fromkeys(keys))

        wanted = set(keys)
        for key in [k for k in state.plan_sources if k not in wanted]:
            del state.plan_sources[key]
        self._ahead_dirty = True
        # A key the re-commit dropped needs no protection or promotion.
        self._unpin(state, [k for k in state.commit_pins if k not in wanted])
        self._drop_unshared_queued_promotions(req_id, keep=wanted)

        if state.skip_rest:
            # A deadline already sent this request to recompute; it stays
            # sticky for the rest of the episode.
            self._release_plan(req_id)
            return None

        # A recorded key can be evicted while the plan waits; check every key.
        to_promote: list[tuple[int, OffloadKey]] = []
        pending: list[tuple[int, OffloadKey]] = []
        unreadable_keys: list[OffloadKey] = []
        unreadable = False
        for key in keys:
            result, source_tier = self._locate(key, req_context)
            if result is LookupResult.HIT:
                if key in self._inflight_promotion_keys:
                    # The CPU copy became ready before the promotion finished.
                    state.plan_sources[key] = CacheHitSource.HOST
            elif result is LookupResult.HIT_PENDING:
                unreadable = True
                unreadable_keys.append(key)
                if source_tier is not None:
                    pending.append((source_tier, key))
                    # A key already queued or in flight stays reserved and is
                    # still reported as a pending hit from its tier; queuing
                    # it again would reserve its bytes twice.
                    if key not in self._inflight_promotion_keys:
                        to_promote.append((source_tier, key))
            else:
                self._release_plan(req_id)
                return None

        if to_promote:
            keys_by_tier: dict[int, list[OffloadKey]] = {}
            for tier_idx, key in to_promote:
                keys_by_tier.setdefault(tier_idx, []).append(key)
            admission = self._admit_promotions(state, keys_by_tier, residents=keys)
            if isinstance(admission, Skip):
                self._release_plan(req_id)
                return None
            if isinstance(admission, Admit):
                for tier_idx, key in to_promote:
                    self._queue_promotion(tier_idx, key, req_context)
        # An unreadable key, whichever tier owes it, leaves the plan waiting
        # for a retry even when there is no promotion to queue.
        if unreadable:
            self._waiting[req_id] = self._rank_of(state)
            self._ahead_dirty = True
            if state.wait_since is None:
                state.wait_since = time.monotonic()
            if req_id not in self._deferred_rank:
                # Waiting on a primary store is a deferral kind like any
                # other; it gets the same deadline.
                self._defer_kind[req_id] = "store"
            if self._wait_deadline_expired(req_id, len(keys)):
                # Load the readable prefix and prefill the rest instead of
                # waiting for a store that may never allocate; the rest of
                # the episode recomputes.
                state.skip_rest = True
                self._release_plan(req_id)
                return None
        else:
            self._waiting.pop(req_id, None)
            self._ahead_dirty = True
        for tier_idx, key in pending:
            state.plan_sources[key] = self.secondary_tiers[tier_idx].cache_hit_source

        for key in keys:
            state.plan_sources.setdefault(key, CacheHitSource.HOST)
        self._ahead_dirty = True
        if not unreadable:
            # A plan that waits for data holds nothing: its readable chunks
            # stay a cache entry, and a retry re-locates what survived.
            state.admitted = True
            self._pin_readable(state, keys)
        return {key: state.plan_sources[key] for key in keys}

    def _pin_readable(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Pin the plan's `keys` that are readable and not pinned yet."""
        req_context = state.req_context
        to_pin = [
            key
            for key in dict.fromkeys(keys)
            if key not in state.commit_pins
            and self.primary_tier.lookup(key, req_context) is LookupResult.HIT
        ]
        if not to_pin:
            return
        # Internal housekeeping; prepare_load records the request access.
        self.primary_tier.prepare_read(to_pin, req_context)
        state.commit_pins.update(to_pin)

    def _unpin(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Release the plan's commit pins on `keys`; a load's own pins are
        separate."""
        to_release = [key for key in dict.fromkeys(keys) if key in state.commit_pins]
        if not to_release:
            return
        state.commit_pins.difference_update(to_release)
        # Drops the one reference `_pin_readable`'s prepare_read took per key.
        self.primary_tier.complete_load(to_release, state.req_context)

    def _get_req_state(self, req_context: ReqContext) -> RequestState:
        """Return the request's state, storing this call's context on it."""
        state = self._req_state[req_context.req_id]
        state.req_context = req_context
        return state

    def _record_req_context(self, req_context: ReqContext) -> RequestState | None:
        """Store this call's context on the request's state, if it is tracked."""
        state = self._req_state.get(req_context.req_id)
        if state is not None:
            state.req_context = req_context
        return state

    def _release_plan(self, req_id: str) -> None:
        """Drop a request's committed plan, releasing everything it took."""
        state = self._req_state.get(req_id)
        if state is not None:
            self._unpin(state, list(state.commit_pins))
            self._release_landed_promotions(req_id)
            state.plan_sources.clear()
        # A released plan is no longer waiting for its data.
        if state is not None:
            state.admitted = False
        self._waiting.pop(req_id, None)
        self._ahead_dirty = True
        self._deferred_rank.pop(req_id, None)
        self._defer_kind.pop(req_id, None)
        self._promotion_started.pop(req_id, None)
        self._slow_warned.discard(req_id)
        self._drop_unshared_queued_promotions(req_id)

    def _release_landed_promotions(self, req_id: str) -> None:
        """Return the request's unconsumed promotion bytes to the window.

        A promotion stays reserved while its data is in the plan; a job still
        in flight owns its own bytes and releases them when it ends.
        """
        queued: dict[int, int] = {
            tier_idx: len(entry.keys)
            for tier_idx, pending_by_ctx in self._pending_load_submissions.items()
            if (entry := pending_by_ctx.get(req_id)) is not None
        }
        in_flight: dict[int, int] = {}
        for meta in self._jobs.values():
            transfer_job = meta.transfer_job
            if (
                transfer_job.is_promotion
                and not transfer_job.is_cancelled
                and transfer_job.req_context.req_id == req_id
            ):
                in_flight[meta.tier_idx] = len(transfer_job.requested_keys)
        for tier_idx in range(len(self.secondary_tiers)):
            flow_id = FlowId(TransferFlow.LOAD, tier_idx)
            held = self._book.bytes_for(req_id, flow_id)
            pending = (
                queued.get(tier_idx, 0) + in_flight.get(tier_idx, 0)
            ) * self._chunk_size_bytes
            assert held >= pending, (
                f"pending promotions exceed the reservation for {req_id!r} "
                f"tier={tier_idx} held={held} pending={pending} "
                f"queued={queued.get(tier_idx, 0)} "
                f"in_flight={in_flight.get(tier_idx, 0)} "
                f"chunk_bytes={self._chunk_size_bytes}"
            )
            self._book.release(req_id, flow_id, held - pending)

    def _promotion_allocation(
        self,
        tier_idx: int,
        offload_keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> tuple[list[OffloadKey], np.ndarray] | None:
        """Allocate primary tier slots for promotion, after pinning the
        request's readable plan keys so the allocation cannot evict them.
        If the allocation fails, the request keeps no pins."""
        self._unallocated_promotion_keys.difference_update(offload_keys)
        state = self._req_state.get(req_context.req_id)
        # A job submitted for a plan since replaced leaves the new plan's pins.
        if state is not None and not any(
            key in state.plan_sources and key not in state.commit_pins
            for key in offload_keys
        ):
            state = None
        if state is not None:
            self._pin_readable(state, list(state.plan_sources))
        primary_write_result = self.primary_tier.prepare_write(
            offload_keys, req_context
        )

        if primary_write_result is None:
            # Primary tier is full
            if state is not None:
                self._unpin(state, list(state.commit_pins))
            self._metrics.on_promotion_allocation_failure()
            return None

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)

        self._metrics.on_promotion_allocated(tier_idx, len(store_spec.chunk_ids))
        return primary_write_result.keys_to_store, store_spec.chunk_ids

    def _initiate_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> Admission:
        """Queue a chunk for promotion if the request may promote it.

        Args:
            tier_idx: The secondary tier index to promote from
            key: Chunk to promote
            req_context: Per-request context forwarded to the promotion job.

        Returns:
            Admit if the promotion is queued or already in flight, Defer if a
            shortage may clear later, or Skip if the chunk can never land.

        """
        if self._promotion_cannot_hit(key):
            return Skip()
        if key in self._inflight_promotion_keys:
            return Admit()
        admission = self._admit_promotions(
            self._req_state[req_context.req_id], {tier_idx: [key]}
        )
        if isinstance(admission, Admit):
            self._queue_promotion(tier_idx, key, req_context)
        return admission

    def _is_landing(self, key: OffloadKey, req_context: ReqContext) -> bool:
        """Whether `key` is queued or being promoted, or written into the
        primary, so it lands without another claim."""
        return (
            key in self._inflight_promotion_keys
            or self.primary_tier.lookup(key, req_context) is LookupResult.HIT_PENDING
        )

    def _promotion_cannot_hit(self, key: OffloadKey) -> bool:
        """An invalidated chunk stays in primary until its transfers finish
        and drops what is written into it, so promoting the key cannot hit.
        """
        return self.primary_tier.is_invalidated(key)

    @staticmethod
    def _rank_of(state: RequestState) -> tuple[int, int]:
        return state.req_context.rank or (0, 0)

    def _admit_promotions(
        self,
        state: RequestState,
        keys_by_tier: Mapping[int, Collection[OffloadKey]],
        residents: Collection[OffloadKey] = (),
    ) -> Admission:
        """Decide whether the request may promote every one of its keys now.

        Admission is strictly in rank order: a candidate never takes room an
        older deferred candidate could use. The oldest deferred candidate is
        the head, and only the head is exempt from the window; hard capacity
        still applies to it. A shortage waits, because only the policy may
        choose recompute.
        """
        req_id = state.req_context.req_id
        if req_id in self._promotion_failed_requests:
            return Skip()
        keys = [key for tier_keys in keys_by_tier.values() for key in tier_keys]
        if any(self._promotion_cannot_hit(key) for key in keys):
            return Skip()
        rank = self._rank_of(state)
        candidate = TransferCandidate(
            req_id=req_id,
            parts=tuple(
                TransferPart(
                    FlowId(TransferFlow.LOAD, tier_idx),
                    len(tier_keys) * self._chunk_size_bytes,
                )
                for tier_idx, tier_keys in keys_by_tier.items()
            ),
            rank=state.req_context.rank,
        )
        # Price every candidate, whatever its queue position: if waiting for
        # it costs more than computing it, skip now. The rank rule only
        # decides who gets window room among those that wait.
        if self._eta_says_recompute(req_id, candidate, residents):
            state.skip_rest = True
            self._forget_deferral(req_id)
            return Skip()
        if self._defer_kind.get(req_id) == "capacity" and self._capacity_wait_expired(
            req_id, residents
        ):
            state.skip_rest = True
            self._forget_deferral(req_id)
            return Skip()
        if any(other < rank for other in self._deferred_rank.values()):
            self._deferred_rank[req_id] = rank
            self._defer_kind[req_id] = "window"
            state.admitted = False
            self._log_admission("rank")
            return Defer()
        if req_id not in self._deferred_rank:
            admission = self._admission_policy.admit(candidate, self._book)
            if not isinstance(admission, Admit):
                if isinstance(admission, Defer):
                    self._deferred_rank[req_id] = rank
                    self._defer_kind[req_id] = "window"
                    state.admitted = False
                    self._log_admission("window")
                return admission
        num_evictable = sum(
            bool(self.primary_tier.is_evictable(key)) for key in residents
        )
        num_needed = len(keys) + num_evictable + len(self._unallocated_promotion_keys)
        if num_needed > self.primary_tier.get_num_available_chunks():
            # A set larger than the whole primary tier can never be promoted
            # whole, however long it waits.
            if len(keys) > self.primary_tier._num_chunks:
                self._forget_deferral(req_id)
                return Skip()
            self._deferred_rank[req_id] = rank
            self._defer_kind[req_id] = "capacity"
            state.admitted = False
            self._log_admission(
                f"capacity needed={num_needed} available="
                f"{self.primary_tier.get_num_available_chunks()} "
                f"free={self.primary_tier._get_num_free_chunks()} "
                f"tier_evictable={self.primary_tier._num_evictable_cache_chunks} "
                f"plan_evictable={num_evictable} unallocated="
                f"{len(self._unallocated_promotion_keys)} "
                f"store_bytes={self._book.flow_bytes(TransferFlow.STORE)} "
                f"chunks={self.primary_tier._num_chunks}"
            )
            return Defer()
        since = state.wait_since
        if since is not None:
            self._admit_waits.append(time.monotonic() - since)
        self._forget_deferral(req_id)
        state.admitted = True
        self._admit_count += 1
        return Admit()

    def _eta_says_recompute(
        self,
        req_id: str,
        candidate: TransferCandidate,
        residents: Collection[OffloadKey],
    ) -> bool:
        """Whether waiting for this transfer costs more than recomputing.

        Priced for every candidate, not only the head: bytes ahead are the
        bytes other requests already hold on the flow, admitted or deferred.
        """
        hit_bytes = len(residents) * self._chunk_size_bytes
        budget_s = self._wait_budget_s(hit_bytes)
        if budget_s is None:
            return False
        eta = self._admission_policy.transfer_seconds(
            candidate, self._bytes_ahead(candidate)
        )
        if eta is None or eta <= budget_s:
            return False
        if not self._tier_busy(candidate):
            # Never idle the tier: admit and let the deadline bound the wait
            # unless admitted promotions already keep it busy.
            return False
        self._window_skips += 1
        self._log_admission(f"eta skip eta={eta:.2f}s price={budget_s:.2f}s")
        return True

    def _tier_busy(self, candidate: TransferCandidate) -> bool:
        """Whether admitted promotions keep the tier at its read rate.

        With no measurement the answer is no: the skip fails closed and the
        mechanism deadline still bounds the wait.
        """
        tier = next(
            (
                part.flow_id.tier
                for part in candidate.parts
                if part.flow_id.flow is TransferFlow.LOAD
            ),
            None,
        )
        samples = self._read_samples.get(tier) if tier is not None else None
        throughput = aggregate_rate(samples) if samples is not None else None
        latency = median_service(samples) if samples is not None else None
        if throughput is None or latency is None:
            return False
        busy = len(self._inflight_promotion_keys) * self._chunk_size_bytes
        return busy >= throughput * latency

    def _capacity_wait_expired(
        self, req_id: str, residents: Collection[OffloadKey]
    ) -> bool:
        """A capacity shortage clears only on external events: bound it by
        elapsed time against the recompute price."""
        since = self._req_state[req_id].wait_since
        if since is None:
            return False
        budget_s = self._wait_budget_s(len(residents) * self._chunk_size_bytes)
        if budget_s is None:
            return False
        expired = time.monotonic() - since >= budget_s
        if expired:
            self._capacity_skips += 1
            self._log_admission(
                f"capacity deadline waited={time.monotonic() - since:.2f}s"
                f" price={budget_s:.2f}s"
            )
        return expired

    def _wait_budget_s(self, hit_bytes: int) -> float | None:
        """How long a head may wait before recomputing is cheaper.

        A measured policy rate adds accuracy; the token-budget floor guards
        liveness, so the deadline is the longer of the two.
        """
        budget_s = (
            self._admission_policy.recompute_seconds(hit_bytes) if hit_bytes else None
        )
        if hit_bytes and self._recompute_floor_bytes_per_s:
            floor_s = hit_bytes / self._recompute_floor_bytes_per_s
            if budget_s is None or floor_s > budget_s:
                budget_s = floor_s
        return budget_s

    def _wait_deadline_expired(self, req_id: str, num_keys: int) -> bool:
        since = self._req_state[req_id].wait_since
        if since is None:
            return False
        budget_s = self._wait_budget_s(num_keys * self._chunk_size_bytes)
        return budget_s is not None and time.monotonic() - since >= budget_s

    def _bytes_ahead(self, candidate: TransferCandidate) -> int:
        """Bytes ahead of the candidate on its flows.

        Admitted and in-flight bytes are held in the book; deferred requests
        hold nothing, so their hit bytes come from the rank-ordered prefix
        sums. A candidate 100 deep must see the 99 plans queued ahead.
        """
        held = sum(
            max(
                self._book.flow_bytes(part.flow_id)
                - self._book.request_flow_bytes(candidate.req_id, part.flow_id),
                0,
            )
            for part in candidate.parts
            if part.flow_id.flow is TransferFlow.LOAD
        )
        return held + self._waiting_bytes_before(candidate.rank)

    def _waiting_bytes_before(self, rank: tuple[int, int] | None) -> int:
        if self._ahead_dirty:
            items = sorted(
                (self._waiting[req_id], req_id)
                for req_id in self._waiting
                if req_id in self._req_state
            )
            self._ahead_ranks = [item_rank for item_rank, _ in items]
            prefix = [0]
            total = 0
            for _, req_id in items:
                total += (
                    len(self._req_state[req_id].plan_sources) * self._chunk_size_bytes
                )
                prefix.append(total)
            self._ahead_prefix = prefix
            self._ahead_dirty = False
        if rank is None:
            return self._ahead_prefix[-1]
        return self._ahead_prefix[bisect_left(self._ahead_ranks, rank)]

    def _forget_deferral(self, req_id: str) -> None:
        self._slow_warned.discard(req_id)
        self._deferred_rank.pop(req_id, None)
        self._defer_kind.pop(req_id, None)
        self._waiting.pop(req_id, None)
        self._ahead_dirty = True

    def _log_admission(self, detail: str) -> None:
        """Temporary: one deferral diagnosis per second."""
        now = time.monotonic()
        if now - self._last_defer_log >= 1.0:
            self._last_defer_log = now
            logger.info(
                "promotion admission defer: %s (waiting=%d)",
                detail,
                len(self._waiting),
            )

    def _queue_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> None:
        """Queue a chunk for promotion from a secondary tier to the primary tier.

        No primary slots are allocated here. The chunk is recorded in
        _inflight_promotion_keys (so subsequent lookups see it as in-flight),
        and _flush_pending_promotions() later submits one batched job per
        (tier, request). Primary slots are allocated lazily by
        TieringTransferJob.materialize(), when the tier first needs them.
        """
        # Defer submit_load to on_schedule_end(). Group by (tier, request) so
        # each request's chunks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier_idx, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            tier_pending[ctx_id] = PendingPromotion(
                keys=[],
                req_context=req_context,
            )
        tier_pending[ctx_id].keys.append(key)
        self._inflight_promotion_keys.add(key)
        self._unallocated_promotion_keys.add(key)
        self._book.reserve(
            req_context.req_id,
            FlowId(TransferFlow.LOAD, tier_idx),
            self._chunk_size_bytes,
        )

    def _drop_unshared_queued_promotions(
        self, req_id: str, keep: Collection[OffloadKey] = ()
    ) -> None:
        """Drop the request's promotions not submitted yet, except those in
        `keep` and those another request's plan waits on."""
        queued = [
            key
            for pending_by_ctx in self._pending_load_submissions.values()
            if req_id in pending_by_ctx
            for key in pending_by_ctx[req_id].keys
            if key not in keep
        ]
        shared = {
            key
            for state, keys in self._plans_containing(queued)
            if state.req_context.req_id != req_id
            for key in keys
        }
        self._drop_queued_promotions(req_id, keep={*keep, *shared})

    def _drop_queued_promotions(
        self, req_id: str, keep: Collection[OffloadKey] = ()
    ) -> None:
        """Drop the request's promotions not submitted yet, except those in
        `keep`."""
        for tier_idx, pending_by_ctx in list(self._pending_load_submissions.items()):
            entry = pending_by_ctx.get(req_id)
            if entry is not None:
                kept: list[OffloadKey] = []
                dropped: list[OffloadKey] = []
                for key in entry.keys:
                    (kept if key in keep else dropped).append(key)
                self._forget_promotions(req_id, {tier_idx: dropped})
                entry.keys = kept
                if not entry.keys:
                    del pending_by_ctx[req_id]
            if not pending_by_ctx:
                del self._pending_load_submissions[tier_idx]

    def _drop_promotion_keys(
        self, keys_by_tier: Mapping[int, Collection[OffloadKey]]
    ) -> None:
        """Stop tracking promotions that finished or never ran."""
        for keys in keys_by_tier.values():
            self._inflight_promotion_keys.difference_update(keys)
            self._unallocated_promotion_keys.difference_update(keys)

    def _forget_promotions(
        self, req_id: str, keys_by_tier: Mapping[int, Collection[OffloadKey]]
    ) -> None:
        """Stop tracking promotions that never ran, and give their bytes back."""
        for tier_idx, keys in keys_by_tier.items():
            keys = list(keys)
            self._drop_promotion_keys({tier_idx: keys})
            self._book.release(
                req_id,
                FlowId(TransferFlow.LOAD, tier_idx),
                len(keys) * self._chunk_size_bytes,
            )

    def _plans_containing(
        self, keys: Collection[OffloadKey]
    ) -> list[tuple[RequestState, list[OffloadKey]]]:
        """Committed plans holding any of `keys`, each with those keys."""
        plans: list[tuple[RequestState, list[OffloadKey]]] = []
        for state in self._req_state.values():
            if not state.plan_sources:
                continue
            common = [key for key in keys if key in state.plan_sources]
            if common:
                plans.append((state, common))
        return plans

    def _plan_has_pending_key(self, state: RequestState) -> bool:
        """Whether a committed key has not landed yet.

        A plan whose keys are all pinned waits on nothing. Otherwise an
        unpinned key may be in flight, or resident or gone once the plan's
        pins were released, so check where each one is.
        """
        if len(state.plan_sources) == len(state.commit_pins):
            return False
        return any(
            self._locate(key, state.req_context, promote=False)[0]
            is LookupResult.HIT_PENDING
            for key in state.plan_sources
            if key not in state.commit_pins
        )

    def _observe_promotion_job(self, tier_idx: int, completed_job: JobResult) -> None:
        """Record a completed transfer for the tier's throughput estimate.

        Jobs complete long before a whole plan, so this is what makes the
        throughput known during bootstrap.
        """
        service = (
            completed_job.transfer_time
            if completed_job.transfer_time is not None
            else 0.0
        )
        num_bytes = completed_job.transfer_bytes or 0
        if not completed_job.success or num_bytes <= 0 or service <= 0:
            return
        samples = self._read_samples.setdefault(tier_idx, deque(maxlen=64))
        samples.append((time.monotonic(), num_bytes, service))

    def _observe_plan_span(self, req_id: str, tier_idx: int, success: bool) -> None:
        """Report a request's whole promotion as one latency sample.

        One job's service time understates a plan whose chunks the tier's
        threads serialize, and admission wait is excluded because the clock
        starts at the first job's submission.
        """
        if not success:
            self._promotion_started.pop(req_id, None)
            return
        state = self._req_state.get(req_id)
        if state is not None and any(
            key in self._inflight_promotion_keys for key in state.plan_sources
        ):
            return
        started = self._promotion_started.pop(req_id, None)
        if started is None:
            return
        span_s = time.monotonic() - started
        self._admission_policy.on_job_finished(
            JobSample(
                flow_id=FlowId(TransferFlow.LOAD, tier_idx),
                num_bytes=0,
                elapsed_s=span_s,
                success=True,
                plan_span=True,
            )
        )

    def _pin_for_plans(self, keys: Collection[OffloadKey]) -> None:
        """Pin newly readable chunks for every plan that committed them."""
        for state, plan_keys in self._plans_containing(keys):
            if not state.admitted:
                # A deferred plan pins nothing; an admitted one gathering its
                # data pins what has landed.
                continue
            self._pin_readable(state, plan_keys)

    def _find_secondary_copy(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        exclude_tier_idx: int | None = None,
    ) -> _SecondaryCopy | None:
        """Return the first secondary copy of `key`, or RETRY if no tier has
        converged; None when no allowed tier holds it."""
        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not tier.access_mode.can_read:
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            result = tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                return _SecondaryCopy(i, result)
            if result is LookupResult.RETRY:
                any_retry = True
        if any_retry:
            return _SecondaryCopy(None, LookupResult.RETRY)
        return None

    def _locate(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        exclude_tier_idx: int | None = None,
        *,
        promote: bool = True,
    ) -> tuple[LookupResult, int | None]:
        """Where `key` is now, and the tier to promote it from if it is not
        resident. HIT_PENDING without a tier is a primary write in flight."""
        result = self.primary_tier.lookup(key, req_context)
        if result is LookupResult.MISS and key in self._inflight_promotion_keys:
            # A queued promotion claims its primary slot when it materializes.
            return LookupResult.HIT_PENDING, None
        if result is not LookupResult.MISS or not promote or self._promotions_held:
            return result, None
        copy = self._find_secondary_copy(key, req_context, exclude_tier_idx)
        if copy is None:
            return LookupResult.MISS, None
        if copy.result is LookupResult.RETRY:
            return LookupResult.RETRY, None
        return LookupResult.HIT_PENDING, copy.tier_idx

    def _flush_pending_promotions(
        self,
        req_ids: Collection[str] | None = None,
        *,
        tiers: Collection[SecondaryTierManager] | None = None,
    ) -> set[str]:
        """Submit one batched submit_load() per (tier, request).

        Called from on_schedule_end() at the end of each scheduler step,
        flushing all promotions queued by commit_hits() and serve claims. A
        ready-triggered re-run passes its own request ids so the fetch starts
        immediately instead of waiting for the step boundary; `tiers`
        restricts an off-thread call to tiers that tolerate it. Returns the
        request ids whose promotions were submitted.
        """
        if not self._pending_load_submissions:
            return set()
        assert tiers is None or req_ids is not None

        allowed: set[int] | None = None
        if tiers is not None:
            allowed = {self._tier_index[tier] for tier in tiers}

        entries: list[tuple[int, PendingPromotion]] = []
        if req_ids is None:
            for tier_idx, pending_by_ctx in self._pending_load_submissions.items():
                entries.extend((tier_idx, entry) for entry in pending_by_ctx.values())
            self._pending_load_submissions.clear()
        else:
            wanted = set(req_ids)
            for tier_idx in list(self._pending_load_submissions):
                if allowed is not None and tier_idx not in allowed:
                    continue
                pending_by_ctx = self._pending_load_submissions[tier_idx]
                for req_id in list(pending_by_ctx):
                    if req_id in wanted:
                        entries.append((tier_idx, pending_by_ctx.pop(req_id)))
                if not pending_by_ctx:
                    del self._pending_load_submissions[tier_idx]

        submitted: set[str] = set()
        for idx, (tier_idx, entry) in enumerate(entries):
            tier = self.secondary_tiers[tier_idx]
            alloc_fn = functools.partial(self._promotion_allocation, tier_idx)
            job_id = self._next_job_id()
            job_metadata = TieringTransferJob(
                is_promotion=True,
                job_id=job_id,
                req_context=entry.req_context,
                keys=entry.keys,
                alloc_fn=alloc_fn,
            )
            self._register_job(job_metadata, tier_idx)
            try:
                tier.submit_load(job_metadata)
                self._promotion_started.setdefault(
                    entry.req_context.req_id, time.monotonic()
                )
            except Exception:
                popped = self._pop_job(job_id)
                if job_metadata.is_materialized():
                    # Raised after materialize(): fail the primary write so
                    # its slots are not left write-pending.
                    self.primary_tier.complete_write(
                        job_metadata.keys, job_metadata.req_context, False
                    )
                if popped is not None:
                    self._metrics.on_job_unregistered(popped)
                    self._maybe_update_plan_sources(popped, job_metadata.requested_keys)
                # Drop this batch: its keys are no longer in flight, so the
                # request reports them missing and recomputes instead of
                # retrying a failing submit forever.
                self._forget_promotions(
                    entry.req_context.req_id, {tier_idx: entry.keys}
                )
                self._promotion_failed_requests.add(entry.req_context.req_id)
                for retry_tier_idx, retry_entry in entries[idx + 1 :]:
                    self._pending_load_submissions.setdefault(retry_tier_idx, {})[
                        retry_entry.req_context.req_id
                    ] = retry_entry
                raise
            submitted.add(entry.req_context.req_id)
        return submitted

    def _process_ready_lookups(
        self, tiers: Collection[SecondaryTierManager] | None = None
    ) -> None:
        """Ask the parent to refresh queued requests, then submit promotions.

        Called at the manager's safe points, with the lock held. The parent
        call only requests the work; it does not guarantee the lookup has run
        when it returns, so requests already issued are flushed on every
        following round until their promotions are submitted. Passing `tiers`
        restricts the immediate flush to tiers that tolerate off-thread
        servicing; on the scheduler path (`tiers=None`) promotions are left to
        the step-end flush, which runs after unscheduled pins are released.
        """
        parent = self._offloading_parent
        if parent is None or self._promotions_held:
            return
        if self._processing_ready_lookups:
            return
        if not self._ready_lookups and not self._issued_lookups:
            return
        # A signal can arrive after its request was finalized; drop those so
        # the sets stay bounded by live requests.
        live = self._req_state.keys()
        self._issued_lookups.intersection_update(live)
        ready = list(self._ready_lookups & live)
        self._ready_lookups = set()
        if not ready and not self._issued_lookups:
            return
        self._processing_ready_lookups = True
        try:
            if tiers is not None:
                # A deferred parent may have queued promotions for requests
                # issued on a previous round.
                try:
                    flushed = self._flush_pending_promotions(
                        self._issued_lookups, tiers=tiers
                    )
                    self._issued_lookups.difference_update(flushed)
                except Exception:
                    self._ready_lookups.update(ready)
                    raise
            for idx, req_id in enumerate(ready):
                try:
                    parent.refresh_request(req_id)
                except Exception:
                    # The tier signals once. Drop the id that keeps failing and
                    # retry the rest on the next round.
                    self._ready_lookups.update(ready[idx + 1 :])
                    raise
                self._issued_lookups.add(req_id)
            if tiers is not None:
                # An in-process lookup already queued its promotions.
                flushed = self._flush_pending_promotions(ready, tiers=tiers)
                self._issued_lookups.difference_update(flushed)
        finally:
            self._processing_ready_lookups = False

    @override
    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Prepare chunks to be loaded from primary tier to GPU.

        Callers only pass keys already confirmed HIT by lookup() earlier this
        step.

        This increments ref_cnt on the chunks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Chunks to prepare for loading.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.

        """
        spec = self.primary_tier.prepare_load(keys, req_context)
        self._record_req_context(req_context)
        # The load now pins its own chunks; the plan's pins can go.
        self._release_plan(req_context.req_id)
        return spec

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Mark chunks as done loading from primary tier to GPU.

        This decrements ref_cnt on the chunks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Chunks that finished loading.
            req_context: Per-request context.

        """
        self.primary_tier.complete_load(keys, req_context)
        self._record_req_context(req_context)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        """Prepare chunks to be stored from GPU to primary tier.

        CRITICAL: This method polls for finished jobs FIRST to ensure that any
        completed async transfers have their ref_cnt decremented before the
        primary tier makes eviction decisions.

        For request-level tiers, chunks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Chunks to prepare for storing.
            req_context: Per-request context.
            trigger: Why the connector asks for the store.
            drain: Whether the store continues a finished request's tail.

        Returns:
            PrepareStoreOutput describing where to store chunks and what was
            evicted, or None if store cannot proceed.

        """
        # Step 1: Poll for completed async jobs FIRST
        # _process_finished_jobs() handles two kinds of completions here:
        #  - Cascade completions (store to a secondary tier, either a local
        #    cascade or a store job created for a remote requester via
        #    claim_hits()): decrements ref_cnt on the primary chunks
        #    that were read, making them evictable again once ref_cnt hits 0.
        #  - Promotion completions (secondary->primary loads): sets a
        #    not-yet-ready chunk's ref_cnt from -1 to 0 via complete_write(),
        #    making it evictable for the first time.
        # Both must be accounted for before the eviction decision below.
        # Unconditional, not _maybe_process_finished_jobs(): eviction must see
        # the freshest completions, and on_schedule_end now runs at the very end
        # of the step, so the once-per-step gate would otherwise still be set by
        # this step's first lookup() and skip the poll.
        self._processed_jobs_this_step = True
        self._process_finished_jobs()
        state = self._get_req_state(req_context)

        # Step 2: Store to primary tier (new chunks only).
        # Cascading of these newly-stored chunks to participating tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        if drain:
            skip_tiers = state.skip_cascade_tiers
            drain = not any(
                (skip_tiers is None or tier_idx not in skip_tiers)
                and tier.access_mode.can_read
                and tier.access_mode.can_write
                for tier_idx, tier in enumerate(self.secondary_tiers)
            )
        primary_result = self.primary_tier.prepare_store(
            keys, req_context, trigger=trigger, drain=drain
        )

        if primary_result is None:
            return None

        if primary_result.keys_to_store:
            state.pending_primary_stores += 1
            # A queued promotion skips a key this store writes, so the store
            # holds that key's slot instead.
            self._unallocated_promotion_keys.difference_update(
                primary_result.keys_to_store
            )

        # Step 3: For request-level tiers, cascade chunks already in primary
        request_level_tiers = state.request_level_tiers
        if request_level_tiers:
            # Keys to store cascade once stored, and keys to retry when offered
            # again.
            deferred_keys = set(primary_result.keys_to_store)
            deferred_keys.update(primary_result.keys_to_retry)
            keys_already_in_primary = tuple(k for k in keys if k not in deferred_keys)
            if keys_already_in_primary:
                self._cascade_existing_chunks_to_request_level_tiers(
                    keys_already_in_primary, req_context, request_level_tiers
                )

        return primary_result

    def _cascade_existing_chunks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        request_level_tiers: set[int],
    ) -> None:
        """For tiers that requested request-level policy, submit_store() for
        chunks that are already present in the primary tier.

        A key whose primary write is still in flight (HIT_PENDING) cannot be
        dropped: prepare_store already excluded it as present, and the
        scheduler advances past its chunk, so no path offers it again. Park it
        instead. MISS keys are dropped, since nothing is there to read.

        The primary tier resolves every key it holds, so RETRY cannot reach
        here. Parking on it would have no guarantee of ever draining, which is
        what makes parking HIT_PENDING safe, so it is rejected rather than
        guessed at.
        """
        state = self._req_state[req_context.req_id]
        ready_keys = []
        for key in keys:
            result = self.primary_tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                ready_keys.append(key)
            elif result is LookupResult.HIT_PENDING:
                state.pending_cascade_keys.append(key)
            else:
                assert result is LookupResult.MISS, (
                    f"primary tier returned {result} for a cascade key"
                )
        if not ready_keys:
            return

        for tier_idx in request_level_tiers:
            missing = self._missing_on_tier(ready_keys, req_context, tier_idx)
            if not missing:
                continue
            admission = self._should_store_to_tier(req_context, tier_idx, len(missing))
            if isinstance(admission, Defer):
                self._defer_cascade(req_context, tier_idx, missing)
                continue
            if isinstance(admission, Admit):
                self._submit_cascade(missing, req_context, tier_idx)

    def _flush_pending_cascades(self) -> None:
        """Retry request-level cascades parked on an in-flight primary write.

        A parked key always resolves, to HIT or to MISS, so the set drains and
        a request cannot be held from finalization forever.
        """
        for req_id, state in list(self._req_state.items()):
            if not state.pending_cascade_keys:
                continue
            assert state.request_level_tiers
            keys, state.pending_cascade_keys = state.pending_cascade_keys, []
            self._cascade_existing_chunks_to_request_level_tiers(
                keys, state.req_context, state.request_level_tiers
            )
            self._maybe_finalize_request(req_id)

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        """Mark chunks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after chunks are
        confirmed to be in the primary tier, they are cascaded to secondary
        tiers that accept stores for this request.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting chunks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Chunks that finished storing.
            req_context: Per-request context forwarded to primary.prepare_read().
            trigger: The trigger given to the matching prepare_store().
            success: Whether the GPU→primary transfer succeeded.

        """
        req_id = req_context.req_id
        state = self._get_req_state(req_context)

        # Step 1: Complete store in primary tier (makes chunks loadable)
        dropped_keys = self.primary_tier.complete_store(
            keys, req_context, trigger=trigger, success=success
        )
        if success:
            self._pin_for_plans(keys)

        if success and dropped_keys:
            # Invalidated keys were dropped instead of stored.
            dropped = set(dropped_keys)
            keys = [key for key in keys if key not in dropped]
        if success and keys:
            # Each participating tier gets its own pin for the async transfer.
            skip_tiers = state.skip_cascade_tiers
            for tier_idx in range(len(self.secondary_tiers)):
                if skip_tiers is not None and tier_idx in skip_tiers:
                    continue
                missing = self._missing_on_tier(keys, req_context, tier_idx)
                if not missing:
                    continue
                admission = self._should_store_to_tier(
                    req_context, tier_idx, len(missing)
                )
                if isinstance(admission, Defer):
                    self._defer_cascade(req_context, tier_idx, missing)
                    continue
                if isinstance(admission, Admit):
                    self._submit_cascade(missing, req_context, tier_idx)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().
        assert state.pending_primary_stores > 0
        state.pending_primary_stores -= 1
        self._maybe_finalize_request(req_id)

    def _quarantine_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        """Hold the primary chunks: a late write may still reach them."""
        self.primary_tier.quarantine_store(keys)
        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        assert state.pending_primary_stores > 0
        state.pending_primary_stores -= 1
        self._maybe_finalize_request(req_id)

    def _claim(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        tier_idx: int,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        """Shared claim path. `tier_idx` is excluded from promotion discovery."""
        keys = list(dict.fromkeys(keys))

        resident: list[OffloadKey] = []
        pending: list[OffloadKey] = []
        missing: list[OffloadKey] = []
        to_promote: list[tuple[int, OffloadKey]] = []

        for key in keys:
            result, source_tier = self._locate(
                key, req_context, tier_idx, promote=promote
            )
            if result is LookupResult.HIT:
                resident.append(key)
            elif result is LookupResult.HIT_PENDING:
                if source_tier is None:
                    pending.append(key)
                else:
                    to_promote.append((source_tier, key))
            else:
                (pending if result is LookupResult.RETRY else missing).append(key)

        job: TieringTransferJob | None = None
        # Pin residents now: a promotion claims its primary slot later, when it
        # materializes, and that allocation can evict idle chunks.
        if resident:
            # A serve claim is not a local load: pin without touching the
            # request's recency.
            primary_chunks_spec = self.primary_tier.prepare_read(resident, req_context)
            assert isinstance(primary_chunks_spec, CPULoadStoreSpec)
            job = TieringTransferJob(
                is_promotion=False,
                job_id=self._next_job_id(),
                req_context=req_context,
                keys=resident,
                chunk_ids=primary_chunks_spec.chunk_ids,
            )
            self._book.reserve(
                req_context.req_id,
                FlowId(TransferFlow.STORE, tier_idx),
                len(resident) * self._chunk_size_bytes,
            )
            self._register_job(job, tier_idx)

        rejected: list[OffloadKey] = []
        # Only a skip is final; an admitted or deferred key is pending.
        for source_tier, key in to_promote:
            if isinstance(
                self._initiate_promotion(source_tier, key, req_context), Skip
            ):
                rejected.append(key)
            else:
                pending.append(key)
        return ClaimResult(job, pending, missing, rejected)

    @override
    def on_new_request(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> RequestOffloadingContext:
        """Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Record request-level and cascade opt-out decisions separately.
        """
        state = RequestState(req_context=req_context)
        self._metrics.on_new_request(req_context)
        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier_ctx = tier.on_new_request(req_context)
            if not tier_ctx.receives_stores:
                if state.skip_cascade_tiers is None:
                    state.skip_cascade_tiers = set()
                state.skip_cascade_tiers.add(tier_idx)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                if state.request_level_tiers is None:
                    state.request_level_tiers = set()
                state.request_level_tiers.add(tier_idx)
        self.primary_tier.on_new_request(req_context)
        self._req_state[req_context.req_id] = state

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if state.request_level_tiers
            else OffloadPolicy.CHUNK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    @override
    def on_request_finished(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> None:
        self.primary_tier.on_request_finished(req_context)
        state = self._get_req_state(req_context)
        state.is_finished = True
        # A plan that never reached prepare_load gives its pins back now.
        self._release_plan(req_context.req_id)
        self._cancel_request_promotions(req_context.req_id)
        self._maybe_finalize_request(req_context.req_id, exclude_tier_idx)

    def _maybe_cancel_promotion(self, job_id: JobId) -> None:
        job_meta = self._jobs[job_id]
        transfer_job = job_meta.transfer_job
        assert transfer_job.is_promotion
        if transfer_job.maybe_cancel():
            assert not transfer_job.is_materialized()
            # Cancellation prevents materialization. Safe to update
            # inflight promotion keys book-keeping.
            self._forget_promotions(
                transfer_job.req_context.req_id,
                {job_meta.tier_idx: transfer_job.requested_keys},
            )
            self._maybe_update_plan_sources(job_meta, transfer_job.requested_keys)

    def _cancel_request_promotions(self, req_id: str) -> None:
        """Stop a finished request's promotions before they materialize.

        Drops queued (not yet submitted) promotions and cancels
        unmaterialized in-flight promotion jobs.
        """
        self._drop_queued_promotions(req_id)

        # Cancel submitted promotions, that are still unmaterialized
        # for the request.
        state = self._req_state[req_id]
        for job_id in state.promotion_job_ids:
            self._maybe_cancel_promotion(job_id)

    def _maybe_finalize_request(
        self,
        req_id: str,
        exclude_tier_idx: int | None = None,
    ) -> None:
        """Finalize secondary tiers once no more cascades can be submitted.

        Their finalization is delayed until pending GPU->primary stores
        finish, since those callbacks may still submit secondary stores.
        """
        state = self._req_state[req_id]
        if not state.is_finished:
            return
        if state.pending_primary_stores != 0:
            return
        if state.pending_cascade_keys:
            return

        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier.on_request_finished(state.req_context)
        self._metrics.on_request_finished(state.req_context)
        del self._req_state[req_id]
        self._waiting.pop(req_id, None)
        self._ahead_dirty = True
        self._deferred_rank.pop(req_id, None)
        self._defer_kind.pop(req_id, None)
        self._promotion_failed_requests.discard(req_id)
        self._ready_lookups.discard(req_id)
        self._issued_lookups.discard(req_id)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.fatal:
                # A fatal load is terminal in the worker, so it never completes.
                assert transfer.trigger is not None
                self._quarantine_store(transfer.keys, transfer.req_context)
                continue
            if transfer.trigger is None:
                self.complete_load(transfer.keys, transfer.req_context)
            else:
                self.complete_store(
                    transfer.keys,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=transfer.success,
                )
        return StepResult(
            pending=self.has_pending_work(),
            events=list(self.take_events()),
            stats=self.get_stats(),
        )

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        """End-of-schedule hook: process finished jobs, flush deferred
        promotions, and reset the per-step gate.

        Called once per scheduler step, as the last manager call of the step,
        from OffloadingConnectorScheduler.build_connector_meta().
        """
        # Catch-all poll: guarantees jobs are processed even on steps where
        # lookup()/prepare_store() were never called (e.g. no requests
        # scheduled but a tier still has_pending_work()).
        for req_id in (*context.scheduled_req_ids, *context.preempted_req_ids):
            state = self._req_state.get(req_id)
            if state is None:
                continue
            state.wait_since = None
            state.skip_rest = False
            state.admitted = False
            self._slow_warned.discard(req_id)
        self._maybe_process_finished_jobs()
        if context.demand is not None:
            self._recompute_floor_bytes_per_s = (
                context.demand.recompute_floor_bytes_per_s
            )
            self._admission_policy.on_demand(context.demand)
        # Completions freed window room; admit deferred cascades oldest first.
        self._retry_deferred_cascades()

        for tier in self.secondary_tiers:
            tier.serve_external_requests(self._tier_parents[tier])

        # A plan whose request was not scheduled this step must not hold pins
        # while it waits for device blocks. A plan still waiting for one of its
        # chunks to land (its own promotion, or another request's promotion or
        # store) keeps them: it waits on data, and dropping the pins only
        # invites evictions that the next commit would have to repair.
        # Release before the flush, so a promotion that claims its slot as it is
        # submitted finds the space these pins held.
        live = context.live_plan_req_ids
        for req_id, req_state in self._req_state.items():
            if req_id in live or not req_state.commit_pins:
                continue
            if self._plan_has_pending_key(req_state):
                continue
            if any(
                self._book.bytes_for(req_id, FlowId(TransferFlow.LOAD, tier_idx))
                for tier_idx in range(len(self.secondary_tiers))
            ):
                # Promoted data the plan has not consumed stays pinned.
                continue
            self._unpin(req_state, list(req_state.commit_pins))

        # Retries may queue promotions; submit them after the release above,
        # so a promotion finds the space those pins held.
        try:
            self._process_ready_lookups()
            flushed = self._flush_pending_promotions()
            self._issued_lookups.difference_update(flushed)
        finally:
            # Keep the gate shut through the drain so its commit_hits() calls
            # skip a second tier poll.
            self._processed_jobs_this_step = False
        self._promotion_failed_requests.difference_update(context.preempted_req_ids)

        # Keys parked by this step's prepare_store cannot have completed yet, so
        # they are simply re-parked here and retried on the next step. That is
        # safe: _maybe_finalize_request() holds off while pending_cascade_keys is
        # non-empty, so nothing finalizes early and the list still drains.
        self._flush_pending_cascades()
        self.primary_tier.on_schedule_end(context)
        for tier in self.secondary_tiers:
            tier.on_schedule_end(context)

        for req_id in context.new_req_ids:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            self._metrics.on_request_allocated(state.req_context)

        self._wake_window_deferred()
        return self.has_pending_work()

    def _wake_window_deferred(self) -> None:
        """Walk the waiting requests from the head until one does not fit.

        A pass happens every step, because the head's deadline is time-based
        and capacity frees through events the manager never sees. Refresh is
        chained: admitting the head makes the next request the head, so it is
        tried in the same pass, and the chain stops at the first deferral.
        """
        if not self._waiting or self._offloading_parent is None:
            return
        now = time.monotonic()
        for req_id, state in self._req_state.items():
            since = state.wait_since
            if since is None or req_id in self._slow_warned or now - since < 20.0:
                continue
            self._slow_warned.add(req_id)
            logger.info(
                "slow wait req=%s kind=%s age=%.1fs in_waiting=%s",
                req_id,
                self._defer_kind.get(req_id),
                now - since,
                req_id in self._waiting,
            )
        if now - self._last_wake_log >= 1.0:
            self._last_wake_log = now
            logger.info(
                "wake pass: waiting=%d oldest_age=%.2f admits=%d "
                "window_skips=%d capacity_skips=%d recompute=%.2fs/GB",
                len(self._waiting),
                now
                - min(
                    (
                        self._req_state[req_id].wait_since
                        for req_id in self._waiting
                        if self._req_state[req_id].wait_since is not None
                    ),
                    default=now,
                ),
                self._admit_count,
                self._window_skips,
                self._capacity_skips,
                self._admission_policy.recompute_seconds(1 << 30) or -1.0,
            )
            read_estimate = aggregate_rate(
                self._read_samples.get(0) if self._read_samples else None
            )
            kinds = {
                kind: sum(1 for value in self._defer_kind.values() if value == kind)
                for kind in sorted(set(self._defer_kind.values()))
            }
            logger.info(
                "read estimate: %.2fGB/s samples=%d queue=%s",
                (read_estimate or 0.0) / 1e9,
                len(self._read_samples.get(0, ())),
                kinds,
            )
            waits = sorted(self._admit_waits)
            self._admit_waits = []
            if waits:
                logger.info(
                    "admit waits: n=%d p50=%.2f p90=%.2f max=%.2f "
                    "held_load=%.2fGB window=%.2fGB",
                    len(waits),
                    waits[len(waits) // 2],
                    waits[min(len(waits) - 1, int(len(waits) * 0.9))],
                    waits[-1],
                    self._book.total_bytes(FlowId(TransferFlow.LOAD, 0)) / 1e9,
                    (self._admission_policy.window_bytes() or 0) / 1e9,
                )
        for req_id in sorted(self._waiting, key=self._waiting.__getitem__):
            self._offloading_parent.refresh_request(req_id)
            if req_id in self._waiting:
                # It still does not fit, and nothing may overtake it.
                break

    def has_pending_work(self) -> bool:
        """Report whether outstanding work needs an engine step to finish.

        Work a live tier-poll thread finishes on its own, other than
        promotions, is excluded, so an engine that only serves peers can go
        idle.
        """
        if self._polled_tiers:
            # Without a live thread, or with another tier a peer lookup can
            # promote from, only a step makes progress.
            thread = self._tier_poll_thread
            if thread is None or not thread.is_alive() or len(self.secondary_tiers) > 1:
                return True
            # Promotions emit stored events; see StepResult.pending.
            return any(
                state.pending_cascade_keys for state in self._req_state.values()
            ) or any(job.transfer_job.is_promotion for job in self._jobs.values())
        return (
            bool(self._jobs)
            or bool(self._deferred_releases)
            or any(state.pending_cascade_keys for state in self._req_state.values())
            or any(tier.has_pending_work() for tier in self.secondary_tiers)
        )

    def take_events(self) -> Iterable[OffloadingEvent]:
        """Yield events owned by the primary and secondary tiers.

        Yields:
            New OffloadingEvents collected by each tier since the last call.

        """
        yield from self.primary_tier.take_events()
        for tier in self.secondary_tiers:
            yield from tier.take_events()

    @override
    def reset_cache(self) -> None:
        """Reset transfer bookkeeping and primary-tier cache.

        Called during sleep, weight update, or resume. Each secondary tier
        drains its in-flight transfers via drain_jobs() so no tier I/O is
        touching primary memory before the primary tier is reset. A stuck
        tier will block here visibly — preferable to silent corruption
        from reusing primary slots while a transfer is mid-copy.

        Secondary tiers are intentionally not reset: persistent stores
        (FS, network) keep their data across resets. Active request state is
        retained so those requests can continue after the reset; finished
        requests are finalized and removed.

        Promotions are then held until on_reset_flushed(): a worker may still
        write a freed primary chunk for a job in flight at the reset (a late
        DMA), so no promotion may fill one meanwhile. Promotions also start
        from serve_external_requests() claims through each tier's
        ParentManager, so the hold sits here rather than in the scheduler.
        While held, a chunk missing from the primary tier is a MISS, so the
        request recomputes it and a peer is told it is absent; RETRY would
        instead stall both until the hold is released.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        # All tier I/O has stopped; consume their completion notifications
        # so manager bookkeeping is consistent before the primary reset.
        self._process_finished_jobs()
        assert not self._jobs
        assert not self._deferred_releases, (
            "drain_jobs() returned with deferred releases still pending"
        )

        # _inflight_promotion_keys are updated as soon as promotions are initiated.
        # Work in _pending_load_submissions are never submitted (cleared below).
        for tier_idx, pending_by_ctx in self._pending_load_submissions.items():
            for entry in pending_by_ctx.values():
                self._forget_promotions(
                    entry.req_context.req_id, {tier_idx: entry.keys}
                )
        assert not self._inflight_promotion_keys, (
            "inflight promotion keys survived drain + pending-submission removal"
        )

        # Deferred promotion submissions reserve primary slots that the
        # reset below invalidates; their submit_load() has not yet been
        # called so no tier I/O is touching that memory.
        self._pending_load_submissions.clear()
        assert not any(
            self._book.total_bytes(FlowId(TransferFlow.STORE, tier_idx))
            for tier_idx in range(len(self.secondary_tiers))
        ), "cascade reservations survived drain"
        # A promotion can be held by a live plan whose data the reset evicts;
        # it goes with the book.
        self._book.clear()
        self._ready_lookups.clear()
        self._issued_lookups.clear()
        for state in self._req_state.values():
            state.plan_sources.clear()
            state.commit_pins.clear()
        self._promotion_failed_requests.clear()
        self._metrics.assert_idle()

        finished_req_ids = []
        for req_id, state in self._req_state.items():
            state.pending_primary_stores = 0
            state.pending_cascade_keys.clear()
            if not state.is_finished:
                continue
            for tier in self.secondary_tiers:
                tier.on_request_finished(state.req_context)
            self._metrics.on_request_finished(state.req_context)
            finished_req_ids.append(req_id)

        self.primary_tier.reset_cache()

        for req_id in finished_req_ids:
            del self._req_state[req_id]
        self._processed_jobs_this_step = False

        for tier in self.secondary_tiers:
            if tier.bp_detector is not None:
                tier.bp_detector.reset()
        self._promotions_held = bool(self.secondary_tiers)

    @override
    def on_reset_flushed(self) -> None:
        self._promotions_held = False

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self.primary_tier.get_stats()

        if stats is not None and stats.is_empty():
            stats = None

        self._metrics.record_backpressure(self.secondary_tiers)
        self._metrics.record_admission(
            self._book, self._admission_policy.window_bytes()
        )
        self._metrics.record_tier_ready(self.secondary_tiers)
        metrics_stats = self._metrics.take_stats()
        if metrics_stats is not None:
            if stats is None:
                stats = metrics_stats
            else:
                stats.aggregate(metrics_stats)

        for tier in self.secondary_tiers:
            tier_stats = tier.get_stats()
            if tier_stats is None or tier_stats.is_empty():
                continue
            self._metrics.add_tier_label(self._tier_index[tier], tier_stats)
            if stats is None:
                stats = tier_stats
            else:
                stats.aggregate(tier_stats)

        return stats

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Return one mapping for each tier, primary tier first, with TIER_LABEL.

        Raises:
            ValueError: If the primary tier returns more than one mapping.

        """
        (primary_info,) = self.primary_tier.config_info()
        primary_tier_info = dict(primary_info)
        primary_tier_info[TIER_LABEL] = self._metrics.primary_tier_label[0]
        tier_infos = [primary_tier_info]

        for tier in self.secondary_tiers:
            tier_info = dict(tier.config_info())
            tier_info[TIER_LABEL] = self._metrics.tier_label(self._tier_index[tier])[0]
            tier_infos.append(tier_info)

        return tier_infos

    @override
    def shutdown(self) -> None:
        """Shut down secondary tiers before releasing primary resources.

        Stops the tier-poll thread first: it drives tier transports, and
        tearing one down underneath it (closing a socket, destroying a ZMQ
        context) can take the process down rather than raise. If the thread
        will not exit, hold the manager lock across tier teardown so it cannot
        be mid-round, and raise if even that is unavailable -- tearing a tier
        down under a live round risks a crash, and skipping it silently would
        leak the primary's shared memory region.

        Unlike every other manager method, call this WITHOUT holding
        self.lock: it takes the lock itself, which is not reentrant, and the
        tier-poll thread needs the lock free to notice the stop request
        and exit. A caller that does hold it only gets the RuntimeError above,
        after waiting out the timeout.

        Every secondary tier is given a shutdown attempt. If any shutdown
        fails, preserve the primary mmap because a failed tier may still use it.
        """
        self._stop_tier_poll_thread()
        if self._tier_poll_thread is not None:
            if not self._lock.acquire(timeout=_TIER_POLL_JOIN_TIMEOUT_S):
                raise RuntimeError(
                    "KV offload tier-poll thread is still running and the "
                    "manager lock is unavailable; secondary tiers were not "
                    "shut down. shutdown() must be called without holding "
                    "manager.lock."
                )
            try:
                self._shutdown_tiers()
            finally:
                self._lock.release()
            return
        self._shutdown_tiers()

    def _shutdown_tiers(self) -> None:
        shutdown_error: Exception | None = None
        for tier_idx, tier in enumerate(self.secondary_tiers):
            try:
                tier.shutdown()
            except Exception as exc:
                shutdown_error = exc
                logger.exception(
                    "Failed to shut down secondary tier #%d "
                    "(tier_type=%s, impl_class=%s)",
                    tier_idx,
                    tier.tier_type,
                    type(tier).__name__,
                )

        if shutdown_error is not None:
            raise shutdown_error

        self.primary_tier.shutdown()
