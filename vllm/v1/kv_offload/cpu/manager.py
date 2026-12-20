# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
)
from vllm.v1.kv_offload.cpu.hints import (
    INVALIDATE_ACTION_TYPE,
    RETAIN_ACTION_TYPE,
)
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus, Segment
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.cpu.residencies.base import Residency
from vllm.v1.kv_offload.cpu.residencies.chunk import ChunkResidency
from vllm.v1.kv_offload.cpu.retention import HintKeyOutcomes, RetentionLeases
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)

# How many finished req_ids to remember for detecting late accesses.
_MAX_RECENTLY_FINISHED_REQ_IDS = 1024


@dataclass(slots=True)
class _RequestCacheAccess:
    """Cache keys observed by one request, grouped in prefix order."""

    key_groups: dict[int, list[OffloadKey]] = field(default_factory=dict)
    seen_keys: set[OffloadKey] = field(default_factory=set)
    inserted_keys: set[OffloadKey] = field(default_factory=set)
    # Chunks stored from the GPU by key, without tiering promotions. Recorded only
    # for a request-scoped cpu.invalidate, which drops them when the request finishes.
    stored_chunks: dict[OffloadKey, ChunkStatus] | None = None
    reused_keys: set[OffloadKey] = field(default_factory=set)
    store_miss_keys: set[OffloadKey] = field(default_factory=set)
    # Keys this request has counted toward store_threshold. Each counts once
    # per request: a retry of a failed offer, or a re-offer after preemption,
    # is not another use of the content.
    counted_keys: set[OffloadKey] = field(default_factory=set)


@dataclass(slots=True)
class _RemovedKeys:
    """Keys of the chunks one call removed, by whether they became readable."""

    ready: list[OffloadKey] = field(default_factory=list)
    # Never announced as stored, so their removal is metadata only.
    never_ready: list[OffloadKey] = field(default_factory=list)


class CPUOffloadingManager(OffloadingManager):
    """An OffloadingManager with a pluggable CachePolicy, resolved by name via
    CachePolicyFactory (built in: "lru", "arc"; external policies can either
    register their own or be loaded out-of-tree via cache_policy_module_path).

    The manager owns all shared logic: ref-counting, event emission,
    chunk pool management, and the prepare_store/complete_store skeletons.
    Policy-specific chunk organization and eviction decisions are delegated
    to the CachePolicy implementation.
    Which chunks stay resident and leave together is delegated to a
    Residency, the only writer of the policy's residency state.
    """

    def __init__(
        self,
        num_chunks: int,
        cache_policy: str = "lru",
        cache_policy_module_path: str | None = None,
        enable_events: bool = False,
        store_threshold: int = 1,
        max_tracker_size: int = 64_000,
        info: CPUOffloadingInfo | None = None,
    ):
        self.medium: Medium = Medium.CPU
        self._num_chunks: int = num_chunks
        self._config_info: ConfigInfoMapping = (
            info.as_config_info() if info is not None else {}
        )
        self._num_allocated_chunks: int = 0
        self._free_list: list[int] = []
        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        policy_cls = CachePolicyFactory.get_cache_policy_cls(
            cache_policy, cache_policy_module_path
        )
        self._policy: CachePolicy = policy_cls(cache_capacity=num_chunks)
        self._residency: Residency = ChunkResidency(self._policy)
        # Track chunks with an in-flight store (ref_cnt -1, not yet completed).
        self._num_write_pending_chunks: int = 0
        # Chunks a fatal store may still write to. They are out of the pool and
        # never reused; a cache reset must not recycle their ids.
        self._quarantined_chunk_ids: set[int] = set()

        self.store_threshold: int = store_threshold
        self.max_tracker_size: int = max_tracker_size
        self.stores_skipped_in_current_batch: int = 0
        self.allocation_sizes_in_current_batch: list[int] = []
        # Unfinished requests' cache accesses, by req_id. Dropped when the
        # request finishes. A reset keeps only counted_keys and whether the
        # request has a request-scoped invalidate. A req_id is assumed unique
        # for the lifetime of its request.
        self._request_accesses: dict[str, _RequestCacheAccess] = {}
        # Recently finished req_ids, oldest first.
        self._finished_req_ids: OrderedDict[str, None] = OrderedDict()
        self._chunk_stats = OffloadingConnectorStats()

        self._retention = RetentionLeases(
            self._policy, self._residency.on_retention_changed
        )

        # Number of chunk references. It is ordered so can evict the LRU entry in O(1).
        self.counts: OrderedDict[OffloadKey, int] | None = (
            OrderedDict() if store_threshold >= 2 else None
        )

    # --- chunk pool ---

    @property
    def _num_evictable_cache_chunks(self) -> int:
        return self._residency.num_evictable_chunks

    def _get_num_free_chunks(self) -> int:
        return len(self._free_list) + self._num_chunks - self._num_allocated_chunks

    def _allocate_chunks(self, keys: list[OffloadKey]) -> list[ChunkStatus]:
        num_fresh = min(len(keys), self._num_chunks - self._num_allocated_chunks)
        num_reused = len(keys) - num_fresh
        assert len(self._free_list) >= num_reused

        # allocate fresh chunks
        chunks: list[ChunkStatus] = []
        for _ in range(num_fresh):
            chunks.append(ChunkStatus(self._num_allocated_chunks))
            self._num_allocated_chunks += 1

        # allocate reused chunks
        for _ in range(num_reused):
            chunks.append(ChunkStatus(self._free_list.pop()))
        return chunks

    def _free_chunk(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        self._retention.on_chunk_evicted(key)
        self._free_list.append(chunk.chunk_id)

    def _free_removed(self, segment: Segment, removed: _RemovedKeys) -> None:
        """Free the chunks the residency removed from the policy."""
        for key, chunk in zip(segment.keys, segment.chunks):
            if chunk.is_ready:
                self._chunk_stats.observe_histogram(
                    CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                    monotonic() - chunk.ready_time,
                    labelvalues=("invalidation",),
                )
                removed.ready.append(key)
            else:
                removed.never_ready.append(key)
            # A fatal store may still write to a quarantined chunk.
            if chunk.chunk_id not in self._quarantined_chunk_ids:
                self._free_chunk(key, chunk)

    def _add_removed_event(
        self, keys: list[OffloadKey], metadata_only: bool = False
    ) -> None:
        if keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=keys,
                    medium=self.medium,
                    removed=True,
                    metadata_only=metadata_only,
                )
            )

    def _add_removed_events(self, removed: _RemovedKeys) -> None:
        self._add_removed_event(removed.ready)
        self._add_removed_event(removed.never_ready, metadata_only=True)

    def _count_hint_keys(self, action_type: str, outcomes: HintKeyOutcomes) -> None:
        for outcome, count in zip(outcomes._fields, outcomes):
            if count:
                self._chunk_stats.increase_counter(
                    CPUOffloadingMetrics.HINT_KEYS,
                    count,
                    labelvalues=(action_type, outcome),
                )

    def _invalidate(
        self, targets: Iterable[tuple[OffloadKey, ChunkStatus | None]]
    ) -> None:
        """Drop keys no live lease retains; ones in use are dropped once released."""
        removed = _RemovedKeys()
        # Keys that earlier targets of this call dropped along with theirs.
        dropped: set[OffloadKey] = set()
        applied = not_cached = retained = 0
        for key, expected in targets:
            if key in dropped:
                applied += 1
                continue
            chunk = self._policy.get(key)
            if chunk is None or chunk.invalidated or chunk is not expected:
                not_cached += 1
                continue
            if self._residency.is_retained(key, chunk):
                retained += 1
                continue
            applied += 1
            dropped.update(self._residency.keys_dropped_with(key))
            if (segment := self._residency.drop(key, chunk)) is not None:
                self._free_removed(segment, removed)
        self._add_removed_events(removed)
        self._count_hint_keys(
            INVALIDATE_ACTION_TYPE,
            HintKeyOutcomes(applied=applied, not_cached=not_cached, retained=retained),
        )

    def _get_load_store_spec(
        self,
        keys: Iterable[OffloadKey],
        chunks: Iterable[ChunkStatus],
    ) -> CPULoadStoreSpec:
        return CPULoadStoreSpec([chunk.chunk_id for chunk in chunks])

    def _record_accesses(
        self, keys: Collection[OffloadKey], counted: Collection[OffloadKey]
    ) -> None:
        """Record an offer without evicting its tracked candidates.

        Keys in `counted` were counted by an earlier offer of the same request:
        they stay tracked but don't count again.
        """
        assert self.counts is not None
        protected: set[OffloadKey] = set()
        for key in keys:
            if key in self.counts:
                self.counts.move_to_end(key)
                if key not in counted:
                    self.counts[key] += 1
                protected.add(key)

        num_unprotected = len(self.counts) - len(protected)
        for key in keys:
            if key in self.counts:
                continue
            if len(self.counts) >= self.max_tracker_size:
                if num_unprotected == 0:
                    continue
                self.counts.popitem(last=False)
                num_unprotected -= 1
            self.counts[key] = 1

    def _get_request_cache_access(self, req_context: ReqContext) -> _RequestCacheAccess:
        state = self._request_accesses.get(req_context.req_id)
        if state is None:
            if req_context.req_id in self._finished_req_ids:
                del self._finished_req_ids[req_context.req_id]
                logger.warning(
                    "Request %s used the CPU offload cache after it finished; "
                    "tracking it as a new request.",
                    req_context.req_id,
                )
            state = _RequestCacheAccess()
            self._request_accesses[req_context.req_id] = state
        return state

    def _record_request_cache_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        inserted_keys: Iterable[OffloadKey] = (),
        reused_keys: Iterable[OffloadKey] = (),
    ) -> None:
        state = self._get_request_cache_access(req_context)
        new_keys = []
        for key in keys:
            if key in state.seen_keys:
                continue
            group_idx = get_offload_group_idx(key)
            state.key_groups.setdefault(group_idx, []).append(key)
            state.seen_keys.add(key)
            new_keys.append(key)
        if new_keys:
            self._policy.on_request_access(new_keys, req_context)
        state.inserted_keys.update(inserted_keys)
        # Re-reading a chunk inserted by this request is an internal transfer
        # (for example, a tiering cascade), not a second cache access.
        state.reused_keys.update(
            key for key in reused_keys if key not in state.inserted_keys
        )

    def _mark_demand(self, chunk: ChunkStatus, at: float) -> None:
        if not chunk.ever_used:
            chunk.ever_used = True
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND,
                at - chunk.ready_time,
            )
        chunk.last_demand_time = max(chunk.last_demand_time, at)

    def on_demand(self, keys: Iterable[OffloadKey], at: float) -> None:
        """Record that a consumer demanded these keys at monotonic time `at`.

        Keys that are no longer cached, or were stored again since, are skipped.
        """
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is not None and chunk.is_ready and at >= chunk.ready_time:
                self._mark_demand(chunk, at)

    # --- CPUOffloadingManager interface ---

    def get_num_available_chunks(self) -> int:
        """Chunks allocatable now: free plus idle (evictable) cached chunks."""
        return self._get_num_free_chunks() + self._num_evictable_cache_chunks

    def is_evictable(self, key: OffloadKey) -> bool | None:
        chunk = self._policy.get(key)
        if chunk is None:
            return None
        return self._residency.is_evictable(key, chunk)

    def is_invalidated(self, key: OffloadKey) -> bool:
        """Whether an invalidated chunk of the key waits for its transfers."""
        chunk = self._policy.get(key)
        return chunk is not None and chunk.invalidated

    # --- OffloadingManager interface ---

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._finished_req_ids.pop(req_context.req_id, None)
        state = self._get_request_cache_access(req_context)
        invalidations = self._retention.on_new_request(req_context)
        if invalidations.invalidate_request and state.stored_chunks is None:
            state.stored_chunks = {}
        if invalidations.lease_keys:
            self._invalidate(
                (key, self._policy.get(key)) for key in invalidations.lease_keys
            )
        return RequestOffloadingContext()

    @override
    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> LookupResult:
        return self._residency.lookup(key)

    @override
    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        # No pins yet: a present key is committable, even while still pending.
        if not keys or any(
            self.lookup(key, req_context) is LookupResult.MISS for key in keys
        ):
            return None
        return dict.fromkeys(keys, CacheHitSource.HOST)

    @override
    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        return self._prepare_load(keys, req_context, record_access=True)

    def _prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        record_access: bool,
    ) -> LoadStoreSpec:
        chunks = []
        for key in keys:
            chunk = self._policy.get(key)
            assert chunk is not None, f"Chunk {key!r} not found in cache"
            assert chunk.is_ready, f"Chunk {key!r} is not ready for reading"
            if record_access:
                self._mark_demand(chunk, monotonic())
            if chunk.ref_cnt == 0:
                self._residency.acquire(key, chunk)
            chunk.ref_cnt += 1
            chunks.append(chunk)
        if record_access:
            self._record_request_cache_access(keys, req_context, reused_keys=keys)
        return self._get_load_store_spec(keys, chunks)

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        removed = _RemovedKeys()
        for key in keys:
            chunk = self._policy.get(key)
            assert chunk is not None, f"Chunk {key!r} not found"
            assert chunk.ref_cnt > 0, f"Chunk {key!r} ref_cnt is already 0"
            chunk.ref_cnt -= 1
            if chunk.ref_cnt > 0:
                continue
            if (segment := self._residency.release(key, chunk)) is not None:
                self._free_removed(segment, removed)
        self._add_removed_events(removed)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        return self._prepare_store(
            keys,
            req_context,
            allow_partial=True,
            record_stored=True,
            drain=drain,
        )

    def _prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        allow_partial: bool = False,
        drain: bool = False,
        record_stored: bool = False,
    ) -> PrepareStoreOutput | None:
        keys = list(keys)
        # Expire elapsed leases before eviction and re-insert, even when an idle
        # engine has not run on_schedule_end.
        self._retention.sweep_expired()
        state = self._get_request_cache_access(req_context)
        if self.counts is not None:
            self._record_accesses(keys, state.counted_keys)
        # Partition the original offer before admission filtering. Ready
        # resident chunks are request reuses even if their tracker entry was
        # aged out; the threshold applies only to new store candidates.
        keys_to_store: list[OffloadKey] = []
        ready_existing_keys: list[OffloadKey] = []
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None:
                keys_to_store.append(key)
            elif chunk.is_ready and not chunk.invalidated:
                ready_existing_keys.append(key)

        if self.counts is not None:
            admitted_keys: list[OffloadKey] = []
            for key in keys_to_store:
                if self.counts.get(key, 0) >= self.store_threshold:
                    admitted_keys.append(key)
                elif key not in state.counted_keys:
                    self.stores_skipped_in_current_batch += 1
            keys_to_store = admitted_keys
            state.counted_keys.update(keys)

        new_store_misses = [
            key for key in keys_to_store if key not in state.store_miss_keys
        ]
        if new_store_misses:
            # ARC learns from B1/B2 before insert() removes the ghost entry.
            # Deduplication makes this one policy observation per request.
            self._policy.on_store_miss(new_store_misses, req_context)
            state.store_miss_keys.update(new_store_misses)

        recorded_keys = set(keys_to_store)
        recorded_keys.update(ready_existing_keys)
        # Record once before any allocation-related early return. Store
        # candidates are classified as insertions only after allocation succeeds.
        self._record_request_cache_access(
            (key for key in keys if key in recorded_keys),
            req_context,
            reused_keys=ready_existing_keys,
        )

        if not keys_to_store:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )

        # Chunks from the original input are excluded from eviction candidates:
        # a chunk that was already stored must remain in the cache after this call.
        protected = set(keys)
        if drain:
            # A drain extends the request's prefix, inserted or reused; evicting
            # that prefix would make the stored suffix unreachable.
            protected |= state.seen_keys

        keys_to_retry: list[OffloadKey] = []
        if allow_partial:
            # Protected chunks are not evicted, so they are not room for the offer.
            num_storable_keys = (
                self._get_num_free_chunks()
                + self._num_evictable_cache_chunks
                - self._residency.num_protected_evictable_chunks(protected)
            )
            if len(keys_to_store) > num_storable_keys:
                keys_to_store, keys_to_retry = self._residency.fit_offer(
                    keys, keys_to_store, num_storable_keys, req_context
                )
                if not keys_to_store:
                    return PrepareStoreOutput(
                        keys_to_store=[],
                        store_spec=self._get_load_store_spec([], []),
                        evicted_keys=[],
                        keys_to_retry=keys_to_retry,
                    )

        self.allocation_sizes_in_current_batch.append(len(keys_to_store))
        num_chunks_to_evict = len(keys_to_store) - self._get_num_free_chunks()

        to_evict: list[OffloadKey] = []
        if num_chunks_to_evict > 0:
            if num_chunks_to_evict > self._num_evictable_cache_chunks:
                # Eviction will fail.
                return None
            # There is a still a chance for eviction failure as some of the
            # idle chunks might be in the protected list.
            evicted = self._residency.evict(num_chunks_to_evict, protected)
            if evicted is None:
                return None

            evicted_chunks = [
                (key, chunk)
                for segment in evicted
                for key, chunk in zip(segment.keys, segment.chunks)
            ]
            now = monotonic()
            for key, chunk in evicted_chunks:
                self._chunk_stats.observe_histogram(
                    CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                    now - chunk.ready_time,
                    labelvalues=("eviction",),
                )
                if chunk.ever_used:
                    self._chunk_stats.observe_histogram(
                        CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT,
                        now - chunk.last_demand_time,
                    )
                self._chunk_stats.increase_counter(
                    CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS,
                    labelvalues=("true" if chunk.ever_used else "false",),
                )
                self._free_chunk(key, chunk)
                to_evict.append(key)
        self._add_removed_event(to_evict)

        chunks = self._allocate_chunks(keys_to_store)
        assert len(chunks) == len(keys_to_store), (
            "Chunk pool did not allocate the expected number of chunks"
        )

        for key, chunk in zip(keys_to_store, chunks):
            self._retention.on_key_inserted(key, chunk)
        self._residency.insert(keys_to_store, chunks, req_context)
        self._num_write_pending_chunks += len(keys_to_store)
        state.inserted_keys.update(keys_to_store)
        # Promotions are not recorded, so a request-scoped invalidate keeps them.
        if record_stored and state.stored_chunks is not None:
            state.stored_chunks.update(zip(keys_to_store, chunks))

        # build store specs for allocated chunks
        store_spec = self._get_load_store_spec(keys_to_store, chunks)

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=store_spec,
            evicted_keys=to_evict,
            keys_to_retry=keys_to_retry,
        )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> list[OffloadKey]:
        """Complete a store from the GPU.

        Returns the keys removed instead of made loadable: every pending key of
        a failed store, and the invalidated keys of a successful one.
        """
        return self._complete_store(keys, req_context, success)

    def _complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> list[OffloadKey]:
        stored_keys: list[OffloadKey] = []
        removed = _RemovedKeys()

        now = monotonic()
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.is_ready:
                continue
            self._num_write_pending_chunks -= 1
            # An invalidated store is dropped like a failed one.
            if success and not chunk.invalidated:
                chunk.ref_cnt = 0
                chunk.ready_time = chunk.last_demand_time = now
                stored_keys.append(key)
                segment = self._residency.complete_store(key, chunk)
            else:
                segment = self._residency.fail_store(key, chunk)
            if segment is not None:
                self._free_removed(segment, removed)

        self._add_removed_event(removed.never_ready, metadata_only=True)

        if stored_keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=stored_keys,
                    medium=self.medium,
                    removed=False,
                    removal_expected=True,
                    req_id=req_context.req_id,
                    positions=[
                        req_context.get_offload_key_position(key) for key in stored_keys
                    ],
                )
            )
        # After the stored event, as a removal may cover keys this call stored.
        self._add_removed_event(removed.ready)
        return removed.never_ready + removed.ready

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        state = self._finalize_request_access(req_context)
        if state is None:
            self._retention.on_request_finished(req_context, ())
            return
        stored_chunks = state.stored_chunks
        # Keys a request-scoped invalidate drops are not retained.
        keys = state.seen_keys - (stored_chunks or {}).keys()
        # After policy finalization and all of the request's prepare_store calls.
        outcomes = self._retention.on_request_finished(req_context, keys)
        self._count_hint_keys(RETAIN_ACTION_TYPE, outcomes)
        if stored_chunks:
            # An expired lease keeps no key, even before on_schedule_end sweeps it.
            self._retention.sweep_expired()
            self._invalidate(stored_chunks.items())

    def _finalize_request_access(
        self, req_context: ReqContext
    ) -> _RequestCacheAccess | None:
        """Report the request's accesses to the policy and return its state."""
        state = self._request_accesses.pop(req_context.req_id, None)
        self._finished_req_ids[req_context.req_id] = None
        self._finished_req_ids.move_to_end(req_context.req_id)
        if len(self._finished_req_ids) > _MAX_RECENTLY_FINISHED_REQ_IDS:
            self._finished_req_ids.popitem(last=False)
        if state is None:
            return None
        key_groups = []
        for group_idx in sorted(state.key_groups):
            keys = state.key_groups[group_idx]
            positions = {
                key: position
                for key in keys
                if (position := req_context.get_offload_key_position(key)) is not None
            }
            if len(positions) == len(keys):
                keys = sorted(keys, key=positions.__getitem__)
            key_groups.append(tuple(keys))
        self._policy.on_request_finished(
            tuple(key_groups),
            state.inserted_keys - state.reused_keys,
            state.reused_keys,
            req_context,
        )
        return state

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        self._retention.sweep_expired()
        return False

    @override
    def reset_cache(self) -> None:
        """Clear all cached chunks. Keep `counts`: it is admission history
        keyed by content, which a reset does not invalidate."""
        assert not self._quarantined_chunk_ids, (
            "reset_cache with quarantined chunks: a failed write may still touch them"
        )
        # Clear ALL chunks unconditionally. The scheduler's _stale_job_threshold
        # guarantees that complete_load / complete_store are never called for
        # pre-reset jobs, so no lazy cleanup is needed. The scheduler also
        # flushes in-flight load job IDs to the workers before any new stores
        # can begin, preventing a cross-direction data race on reused offload chunk IDs.
        self._residency.clear()
        self._request_accesses = {
            req_id: _RequestCacheAccess(
                stored_chunks={} if state.stored_chunks is not None else None,
                counted_keys=state.counted_keys,
            )
            for req_id, state in self._request_accesses.items()
            if state.counted_keys or state.stored_chunks is not None
        }
        self._finished_req_ids.clear()
        self._retention.reset_cache()
        self._num_write_pending_chunks = 0

        self._free_list.clear()
        self._num_allocated_chunks = 0

    def quarantine_store(self, keys: Collection[OffloadKey]) -> None:
        """Fail pending writes without returning their chunks to the pool.

        A fatal store may still land, so the keys leave the index (lookups miss)
        and the chunks stay allocated until the process exits.
        """
        removed = _RemovedKeys()
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.is_ready:
                continue
            self._num_write_pending_chunks -= 1
            self._quarantined_chunk_ids.add(chunk.chunk_id)
            if (segment := self._residency.fail_store(key, chunk)) is not None:
                self._free_removed(segment, removed)
        self._add_removed_events(removed)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.fatal:
                # A fatal load is terminal in the worker, so it never completes.
                assert transfer.trigger is not None
                self.quarantine_store(transfer.keys)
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
        return StepResult(events=list(self.take_events()), stats=self.get_stats())

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is None:
            return
        # Detach the batch up front so a partially consumed drain cannot
        # replay cleanup against a key a retry has since re-allocated.
        events, self.events = self.events, []
        for event in events:
            if event.metadata_only:
                # A retry may already own this key before cleanup is drained.
                keys = [key for key in event.keys if self._policy.get(key) is None]
                if not keys:
                    continue
                event = replace(event, keys=keys)
            yield event

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Report the CPU cache facts of the one cache this manager holds."""
        return [self._config_info]

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats, self._chunk_stats = self._chunk_stats, OffloadingConnectorStats()

        # Compute cache usage.
        num_used = (
            self._num_allocated_chunks
            - len(self._free_list)
            - self._num_evictable_cache_chunks
        )
        usage = num_used / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, usage)

        for allocation_size in self.allocation_sizes_in_current_batch:
            stats.observe_histogram(
                CPUOffloadingMetrics.CPU_ALLOCATION_SIZE, allocation_size
            )
        self.allocation_sizes_in_current_batch.clear()

        write_usage = (
            self._num_write_pending_chunks / self._num_chunks
            if self._num_chunks > 0
            else 0.0
        )
        read_usage = max(usage - write_usage, 0.0)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC, write_usage)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC, read_usage)

        # `usage` counts chunks in flight, not chunks resident: a ready chunk
        # with no readers is evictable and is subtracted there. The share an
        # operator needs is how much of the pool holds KV at all, so this
        # reports the resident set and the part of it under a lease. The
        # resident set also covers write-pending chunks -- a lease outliving an
        # eviction can retain one before its write completes.
        resident = self._num_allocated_chunks - len(self._free_list)
        retained = self._retention.resident_retained
        assert retained <= resident
        retained_perc = retained / self._num_chunks if self._num_chunks > 0 else 0.0
        resident_perc = resident / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC, retained_perc)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC, resident_perc)

        if self.store_threshold >= 2:
            stats.increase_counter(
                CPUOffloadingMetrics.STORES_SKIPPED,
                self.stores_skipped_in_current_batch,
            )
            self.stores_skipped_in_current_batch = 0

        for labels, count in self._retention.take_action_outcomes().items():
            stats.increase_counter(
                CPUOffloadingMetrics.HINT_ACTIONS, count, labelvalues=labels
            )

        return stats
