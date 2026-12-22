# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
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
    CacheEntry,
    ChunkRange,
    ConfigInfoMapping,
    EntryHit,
    EntryLookup,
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
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    EntryStatus,
)
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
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
    # Keys another request was still writing when this request offered them.
    # Drains and retains treat them as part of this request's prefix.
    offered_pending_keys: set[OffloadKey] = field(default_factory=set)
    inserted_keys: set[OffloadKey] = field(default_factory=set)
    # Entries stored from the GPU by key, without tiering promotions. Recorded
    # only for a request-scoped cpu.invalidate, which drops them when the
    # request finishes.
    stored_entries: dict[OffloadKey, EntryStatus] | None = None
    reused_keys: set[OffloadKey] = field(default_factory=set)
    # Whether the tier served any of this request's history: commit_hits
    # returned hits, so the connector loads them. The GPU holds the shared
    # prefix, so this is history the tier supplied, not store-side reuse.
    loaded_from_tier: bool = False
    store_miss_keys: set[OffloadKey] = field(default_factory=set)
    # Keys this request has counted toward store_threshold. Each counts once
    # per request: a retry of a failed offer, or a re-offer after preemption,
    # is not another use of the content.
    counted_keys: set[OffloadKey] = field(default_factory=set)


class CPUOffloadingManager(OffloadingManager):
    """An OffloadingManager with a pluggable CachePolicy, resolved by name via
    CachePolicyFactory (built in: "lru", "arc"; external policies can either
    register their own or be loaded out-of-tree via cache_policy_module_path).

    The manager owns the entry records and all shared logic: ref-counting,
    event emission, chunk pool management, and the prepare_store/complete_store
    skeletons. An entry is one key mapped to an ordered list of chunks: it holds
    the readable prefix plus the range being written, and delegates the
    eviction order to the CachePolicy implementation.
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
        self._entries: dict[OffloadKey, EntryStatus] = {}
        # Chunks in the cache that are evictable: whole entries neither being
        # written nor read.
        self._num_evictable_cache_chunks: int = 0
        # Chunks in an in-flight write.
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
        # (req_id, entry key) -> chunk ranges of loads not completed yet.
        self._load_pins: dict[tuple[str, OffloadKey], list[tuple[int, int]]] = {}

        self._retention = RetentionLeases(self._policy, self._entries)

        # Number of chunk references. It is ordered so can evict the LRU entry in O(1).
        self.counts: OrderedDict[OffloadKey, int] | None = (
            OrderedDict() if store_threshold >= 2 else None
        )

    # --- chunk pool ---

    def _get_num_free_chunks(self) -> int:
        return len(self._free_list) + self._num_chunks - self._num_allocated_chunks

    def _allocate_chunks(self, num_chunks: int) -> list[ChunkStatus]:
        num_fresh = min(num_chunks, self._num_chunks - self._num_allocated_chunks)
        num_reused = num_chunks - num_fresh
        assert len(self._free_list) >= num_reused

        chunks = [ChunkStatus(self._num_allocated_chunks + i) for i in range(num_fresh)]
        self._num_allocated_chunks += num_fresh
        chunks.extend(ChunkStatus(self._free_list.pop()) for _ in range(num_reused))
        return chunks

    def _free_entry(self, key: OffloadKey, entry: EntryStatus) -> None:
        self._retention.on_entry_evicted(key)
        self._free_list.extend(chunk.chunk_id for chunk in entry.chunks)

    def _remove_entry(self, key: OffloadKey, entry: EntryStatus, reason: str) -> None:
        assert not entry.writing
        now = monotonic()
        for chunk in entry.chunks[: entry.stored_chunks]:
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                now - chunk.ready_time,
                labelvalues=(reason,),
            )
        self._policy.remove(key)
        del self._entries[key]
        self._free_entry(key, entry)

    def _set_evictable(self, key: OffloadKey, entry: EntryStatus) -> None:
        if entry.evictable:
            self._num_evictable_cache_chunks += len(entry.chunks)
            self._policy.mark_evictable(key)

    def _clear_evictable(self, key: OffloadKey, entry: EntryStatus) -> None:
        self._num_evictable_cache_chunks -= len(entry.chunks)
        assert self._num_evictable_cache_chunks >= 0
        self._policy.mark_non_evictable(key)

    @staticmethod
    def _event_keys(
        key: OffloadKey, entry: EntryStatus, start: int, stop: int
    ) -> list[OffloadKey]:
        """The chunk keys of an entry's chunk range, for KV events."""
        if entry.event_keys is None:
            return [key]
        return list(entry.event_keys[start:stop])

    def _add_removed_event(
        self, removed: Iterable[tuple[OffloadKey, EntryStatus]]
    ) -> None:
        if self.events is None:
            return
        keys = [
            event_key
            for key, entry in removed
            for event_key in self._event_keys(key, entry, 0, entry.stored_chunks)
        ]
        if keys:
            self.events.append(
                OffloadingEvent(keys=keys, medium=self.medium, removed=True)
            )

    def _count_hint_keys(self, action_type: str, outcomes: HintKeyOutcomes) -> None:
        for outcome, count in zip(outcomes._fields, outcomes):
            if count:
                self._chunk_stats.increase_counter(
                    CPUOffloadingMetrics.HINT_KEYS,
                    count,
                    labelvalues=(action_type, outcome),
                )

    def _invalidate(
        self, targets: Iterable[tuple[OffloadKey, EntryStatus | None]]
    ) -> None:
        """Drop keys no live lease retains; ones in use are dropped once released."""
        removed: list[tuple[OffloadKey, EntryStatus]] = []
        applied = not_cached = retained = 0
        for key, expected in targets:
            entry = self._entries.get(key)
            if entry is None or entry.invalidated or entry is not expected:
                not_cached += 1
                continue
            if entry.retained:
                retained += 1
                continue
            applied += 1
            if entry.evictable:
                self._clear_evictable(key, entry)
                entry.invalidated = True
                self._remove_entry(key, entry, "invalidation")
                removed.append((key, entry))
            else:
                entry.invalidated = True
        self._add_removed_event(removed)
        self._count_hint_keys(
            INVALIDATE_ACTION_TYPE,
            HintKeyOutcomes(applied=applied, not_cached=not_cached, retained=retained),
        )

    @staticmethod
    def _get_load_store_spec(chunks: Iterable[ChunkStatus]) -> CPULoadStoreSpec:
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
            entry = self._entries.get(key)
            if entry is None:
                continue
            for chunk in entry.chunks[: entry.stored_chunks]:
                if at >= chunk.ready_time:
                    self._mark_demand(chunk, at)

    # --- CPUOffloadingManager interface ---

    def get_num_available_chunks(self) -> int:
        """Chunks allocatable now: free plus idle (evictable) cached chunks."""
        return self._get_num_free_chunks() + self._num_evictable_cache_chunks

    def is_evictable(self, key: OffloadKey) -> bool | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        return entry.evictable

    def is_invalidated(self, key: OffloadKey) -> bool:
        """Whether an invalidated entry of the key waits for its transfers."""
        entry = self._entries.get(key)
        return entry is not None and entry.invalidated

    # --- OffloadingManager interface ---

    @property
    @override
    def supports_multi_chunk(self) -> bool:
        return self._policy.supports_multi_chunk

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._finished_req_ids.pop(req_context.req_id, None)
        state = self._get_request_cache_access(req_context)
        invalidations = self._retention.on_new_request(req_context)
        if invalidations.invalidate_request and state.stored_entries is None:
            state.stored_entries = {}
        if invalidations.lease_keys:
            self._invalidate(
                (key, self._entries.get(key)) for key in invalidations.lease_keys
            )
        return RequestOffloadingContext()

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[EntryLookup]:
        results: list[EntryLookup] = []
        for key in keys:
            entry = self._entries.get(key)
            if entry is None or entry.invalidated:
                results.append(EntryLookup(LookupResult.MISS))
            elif entry.stored_chunks:
                results.append(EntryLookup(LookupResult.HIT, entry.stored_chunks))
            else:
                results.append(EntryLookup(LookupResult.HIT_PENDING))
        return results

    @override
    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, EntryHit] | None:
        # No pins yet: a present key is committable, even while still pending.
        if not keys:
            return None
        results = self.lookup(list(keys), req_context)
        if any(result.result is LookupResult.MISS for result in results):
            return None
        self._get_request_cache_access(req_context).loaded_from_tier = True
        return {
            key: EntryHit(CacheHitSource.HOST, result.readable_chunks)
            for key, result in zip(keys, results)
        }

    @override
    def prepare_load(
        self,
        ranges: Sequence[ChunkRange],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        return self._prepare_load(ranges, req_context, record_access=True)

    def _prepare_load(
        self,
        ranges: Sequence[ChunkRange],
        req_context: ReqContext,
        *,
        record_access: bool,
    ) -> LoadStoreSpec:
        chunks: list[ChunkStatus] = []
        now = monotonic()
        for chunk_range in ranges:
            key = chunk_range.key
            assert chunk_range.start < chunk_range.stop, (
                f"Empty load range for entry {key!r}"
            )
            entry = self._entries.get(key)
            assert entry is not None, f"Entry {key!r} not found in cache"
            assert entry.stored_chunks >= chunk_range.stop, (
                f"Entry {key!r} has {entry.stored_chunks} readable chunks; "
                f"cannot read {chunk_range!r}"
            )
            if entry.evictable:
                self._clear_evictable(key, entry)
            pinned = entry.chunks[chunk_range.start : chunk_range.stop]
            for chunk in pinned:
                if record_access:
                    self._mark_demand(chunk, now)
                chunk.ref_cnt += 1
            self._load_pins.setdefault((req_context.req_id, key), []).append(
                (chunk_range.start, chunk_range.stop)
            )
            chunks.extend(pinned)
        if record_access:
            keys = [chunk_range.key for chunk_range in ranges]
            self._record_request_cache_access(keys, req_context, reused_keys=keys)
        return self._get_load_store_spec(chunks)

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        removed: list[tuple[OffloadKey, EntryStatus]] = []
        for key in keys:
            entry = self._entries.get(key)
            assert entry is not None, f"Entry {key!r} not found"
            pins = self._load_pins.get((req_context.req_id, key))
            assert pins, f"Entry {key!r} has no load pin for {req_context.req_id!r}"
            start, stop = pins.pop(0)
            if not pins:
                del self._load_pins[(req_context.req_id, key)]
            for chunk in entry.chunks[start:stop]:
                assert chunk.ref_cnt > 0, f"Chunk ref_cnt of entry {key!r} is already 0"
                chunk.ref_cnt -= 1
            if entry.invalidated:
                unpinned = not entry.writing and all(
                    chunk.ref_cnt == 0 for chunk in entry.chunks
                )
                if unpinned:
                    self._remove_entry(key, entry, "invalidation")
                    removed.append((key, entry))
            else:
                self._set_evictable(key, entry)
        self._add_removed_event(removed)

    @override
    def prepare_store(
        self,
        entries: Sequence[CacheEntry],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        return self._prepare_store(
            entries,
            req_context,
            allow_partial=True,
            record_stored=True,
            drain=drain,
        )

    def _empty_store_output(
        self, keys_to_retry: list[OffloadKey] | None = None
    ) -> PrepareStoreOutput:
        return PrepareStoreOutput(
            ranges=[],
            store_spec=self._get_load_store_spec([]),
            evicted_keys=[],
            keys_to_retry=keys_to_retry or [],
        )

    def _prepare_store(
        self,
        entries: Sequence[CacheEntry],
        req_context: ReqContext,
        *,
        allow_partial: bool = False,
        drain: bool = False,
        record_stored: bool = False,
    ) -> PrepareStoreOutput | None:
        entries = list(entries)
        if not self.supports_multi_chunk:
            assert all(entry.num_chunks == 1 for entry in entries), (
                f"{type(self._policy).__name__} keeps single-chunk entries"
            )
        # Expire elapsed leases before eviction and re-insert, even when an idle
        # engine has not run on_schedule_end.
        self._retention.sweep_expired()
        state = self._get_request_cache_access(req_context)
        # Let an insertion policy keep the subset that is already being served.
        req_context = replace(req_context, history_hit=state.loaded_from_tier)
        keys = [entry.key for entry in entries]
        if self.counts is not None:
            self._record_accesses(keys, state.counted_keys)
        # Partition the original offer before admission filtering. Complete
        # resident entries are request reuses even if their tracker entry was
        # aged out; the threshold applies only to new store candidates.
        to_store: list[CacheEntry] = []
        ready_existing_keys: list[OffloadKey] = []
        for entry in entries:
            record = self._entries.get(entry.key)
            if record is None:
                to_store.append(entry)
                continue
            assert record.num_chunks == entry.num_chunks, (
                f"Entry {entry.key!r} was stored with {record.num_chunks} chunks"
            )
            if record.invalidated:
                continue
            if record.writing:
                state.offered_pending_keys.add(entry.key)
            elif record.stored_chunks == record.num_chunks:
                ready_existing_keys.append(entry.key)
            else:
                to_store.append(entry)

        if self.counts is not None:
            admitted: list[CacheEntry] = []
            for entry in to_store:
                if self.counts.get(entry.key, 0) >= self.store_threshold:
                    admitted.append(entry)
                elif entry.key not in state.counted_keys:
                    self.stores_skipped_in_current_batch += 1
            to_store = admitted
            state.counted_keys.update(keys)

        new_store_misses = [
            entry.key for entry in to_store if entry.key not in state.store_miss_keys
        ]
        if new_store_misses:
            # ARC learns from B1/B2 before insert() removes the ghost entry.
            # Deduplication makes this one policy observation per request.
            self._policy.on_store_miss(new_store_misses, req_context)
            state.store_miss_keys.update(new_store_misses)

        recorded_keys = {entry.key for entry in to_store}
        recorded_keys.update(ready_existing_keys)
        # Record once before any allocation-related early return. Store
        # candidates are classified as insertions only after allocation succeeds.
        self._record_request_cache_access(
            (key for key in keys if key in recorded_keys),
            req_context,
            reused_keys=ready_existing_keys,
        )

        if not to_store:
            return self._empty_store_output()

        # Entries from the original input are excluded from eviction candidates:
        # an entry that was already stored must remain in the cache after this
        # call.
        protected = set(keys)
        if drain:
            # A drain extends the request's prefix: inserted, reused, or pending
            # when offered. Evicting that prefix would make the stored suffix
            # unreachable.
            protected |= state.seen_keys | state.offered_pending_keys

        # Store the lowest positions, so that the groups stay aligned.
        order = {
            entry.key: (
                math.inf
                if (position := req_context.get_offload_key_position(entry.key)) is None
                else position,
                offer_idx,
            )
            for offer_idx, entry in enumerate(entries)
        }
        keys_to_retry: list[OffloadKey] = []
        if allow_partial:
            # Protected chunks are not evicted, so they are not room for the
            # offer. Each entry takes the chunks from its stored prefix on.
            capacity = (
                self._get_num_free_chunks()
                + self._num_evictable_cache_chunks
                - sum(
                    len(record.chunks)
                    for key in protected
                    if (record := self._entries.get(key)) is not None
                    and record.evictable
                )
            )
            ordered = sorted(to_store, key=lambda entry: order[entry.key])
            granted = []
            num_granted = 0
            retry_from = len(ordered)
            for idx, entry in enumerate(ordered):
                record = self._entries.get(entry.key)
                start = record.stored_chunks if record is not None else 0
                needed = entry.num_chunks - start
                take = min(needed, capacity - num_granted)
                if take <= 0:
                    retry_from = idx
                    break
                num_granted += take
                granted.append((entry, start, start + take))
                if take < needed:
                    retry_from = idx + 1
                    break
            if retry_from < len(ordered):
                # Retry each group from its first entry that did not fit on,
                # resident entries included, as the connector offers all again.
                group_cuts: dict[int, tuple[float, int]] = {}
                for entry in ordered[retry_from:]:
                    group_cuts.setdefault(
                        get_offload_group_idx(entry.key), order[entry.key]
                    )
                keys_to_retry = [
                    key
                    for key in keys
                    if (cut := group_cuts.get(get_offload_group_idx(key))) is not None
                    and order[key] >= cut
                ]
                if not granted:
                    return self._empty_store_output(keys_to_retry)
        else:
            granted = []
            for entry in to_store:
                record = self._entries.get(entry.key)
                start = record.stored_chunks if record is not None else 0
                granted.append((entry, start, entry.num_chunks))

        total_chunks = sum(stop - start for _, start, stop in granted)
        self.allocation_sizes_in_current_batch.append(total_chunks)
        num_chunks_to_evict = total_chunks - self._get_num_free_chunks()

        to_evict: list[tuple[OffloadKey, EntryStatus]] = []
        if num_chunks_to_evict > 0:
            if num_chunks_to_evict > self._num_evictable_cache_chunks:
                # Eviction will fail.
                return None
            # An extending store may only take entries refreshed before the
            # entries it extends, so two short entries cannot evict each other.
            extensions = [entry.key for entry, start, _ in granted if start > 0]
            # There is still a chance for eviction failure as some of the idle
            # entries might be in the protected list.
            evicted = self._policy.evict(
                num_chunks_to_evict, protected, refreshed_before=extensions
            )
            if evicted is None:
                return None

            now = monotonic()
            for key in evicted:
                entry = self._entries.pop(key)
                self._num_evictable_cache_chunks -= len(entry.chunks)
                assert self._num_evictable_cache_chunks >= 0
                assert entry.stored_chunks == len(entry.chunks)
                for chunk in entry.chunks:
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
                self._free_entry(key, entry)
                to_evict.append((key, entry))
        self._add_removed_event(to_evict)

        ranges: list[ChunkRange] = []
        store_chunks: list[ChunkStatus] = []
        inserted: list[tuple[OffloadKey, EntryStatus]] = []
        # Answer in offer order: the spec's chunks line up with the source
        # chunks the caller lists in the same order.
        granted.sort(key=lambda entry: order[entry[0].key][1])
        for entry, start, stop in granted:
            record = self._entries.get(entry.key)
            is_new = record is None
            if record is None:
                record = EntryStatus(chunks=[], num_chunks=entry.num_chunks)
                self._entries[entry.key] = record
            elif record.evictable:
                self._clear_evictable(entry.key, record)
            assert not record.writing
            if entry.event_keys is not None:
                record.event_keys = entry.event_keys
            new_chunks = self._allocate_chunks(stop - start)
            record.chunks.extend(new_chunks)
            record.writing = True
            # Also updates the size and recency of an entry this store extends.
            self._policy.insert(entry.key, len(record.chunks), req_context)
            if is_new:
                self._retention.on_key_inserted(entry.key, record)
                state.inserted_keys.add(entry.key)
                inserted.append((entry.key, record))
            self._num_write_pending_chunks += stop - start
            ranges.append(ChunkRange(entry.key, start, stop))
            store_chunks.extend(new_chunks)
        # Promotions are not recorded, so a request-scoped invalidate keeps them.
        if record_stored and state.stored_entries is not None:
            state.stored_entries.update(inserted)

        return PrepareStoreOutput(
            ranges=ranges,
            store_spec=self._get_load_store_spec(store_chunks),
            evicted_keys=[key for key, _ in to_evict],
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
        stored: list[tuple[OffloadKey, EntryStatus, int, int]] = []
        removed: list[tuple[OffloadKey, EntryStatus]] = []
        removed_keys: list[OffloadKey] = []

        now = monotonic()
        for key in keys:
            entry = self._entries.get(key)
            if entry is None or not entry.writing:
                continue
            start, stop = entry.stored_chunks, len(entry.chunks)
            self._num_write_pending_chunks -= stop - start
            entry.writing = False
            # An invalidated store is dropped like a failed one.
            if success and not entry.invalidated:
                for chunk in entry.chunks[start:stop]:
                    chunk.ready_time = chunk.last_demand_time = now
                entry.stored_chunks = stop
                self._set_evictable(key, entry)
                stored.append((key, entry, start, stop))
            elif start and not entry.invalidated:
                # A failed write drops its range only; the prefix stays.
                for chunk in entry.chunks[start:]:
                    self._free_list.append(chunk.chunk_id)
                del entry.chunks[start:]
                self._policy.insert(key, len(entry.chunks), req_context)
                self._set_evictable(key, entry)
            else:
                self._remove_entry(key, entry, "invalidation")
                removed.append((key, entry))
                removed_keys.append(key)

        if removed_keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=removed_keys,
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )

        if stored and self.events is not None:
            stored_keys = [
                event_key
                for key, entry, start, stop in stored
                for event_key in self._event_keys(key, entry, start, stop)
            ]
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
        return removed_keys

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        state = self._finalize_request_access(req_context)
        if state is None:
            self._retention.on_request_finished(req_context, ())
            return
        stored_entries = state.stored_entries
        # Keys a request-scoped invalidate drops are not retained.
        keys = (state.seen_keys | state.offered_pending_keys) - (
            stored_entries or {}
        ).keys()
        # After policy finalization and all of the request's prepare_store calls.
        outcomes = self._retention.on_request_finished(req_context, keys)
        self._count_hint_keys(RETAIN_ACTION_TYPE, outcomes)
        if stored_entries:
            # An expired lease keeps no key, even before on_schedule_end sweeps it.
            self._retention.sweep_expired()
            self._invalidate(stored_entries.items())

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
        self._policy.clear()
        self._entries.clear()
        self._load_pins.clear()
        self._request_accesses = {
            req_id: _RequestCacheAccess(
                stored_entries={} if state.stored_entries is not None else None,
                counted_keys=state.counted_keys,
            )
            for req_id, state in self._request_accesses.items()
            if state.counted_keys or state.stored_entries is not None
        }
        self._finished_req_ids.clear()
        self._retention.reset_cache()
        self._num_evictable_cache_chunks = 0
        self._num_write_pending_chunks = 0

        self._free_list.clear()
        self._num_allocated_chunks = 0

    def quarantine_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        """Fail pending writes without returning their chunks to the pool.

        A fatal store may still land, so the chunks it may touch stay allocated
        until the process exits. An entry with no readable prefix leaves the
        index; one with a prefix keeps it, and a later store extends it.
        """
        held: list[OffloadKey] = []
        for key in keys:
            entry = self._entries.get(key)
            if entry is None or not entry.writing:
                continue
            start = entry.stored_chunks
            self._num_write_pending_chunks -= len(entry.chunks) - start
            self._quarantined_chunk_ids.update(
                chunk.chunk_id for chunk in entry.chunks[start:]
            )
            del entry.chunks[start:]
            entry.writing = False
            if start:
                self._policy.insert(key, len(entry.chunks), req_context)
                self._set_evictable(key, entry)
                continue
            self._policy.remove(key)
            self._retention.on_entry_evicted(key)
            del self._entries[key]
            held.append(key)
        if held and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=held, medium=self.medium, removed=True, metadata_only=True
                )
            )

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.fatal:
                # A fatal load is terminal in the worker, so it never completes.
                assert transfer.trigger is not None
                self.quarantine_store(transfer.keys, transfer.req_context)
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
                keys = [key for key in event.keys if key not in self._entries]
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

        resident = (
            self._num_allocated_chunks
            - len(self._free_list)
            - len(self._quarantined_chunk_ids)
        )
        # Compute cache usage.
        num_used = resident - self._num_evictable_cache_chunks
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
