# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Collection, Sequence

from typing_extensions import override

from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus, Segment
from vllm.v1.kv_offload.cpu.residencies.base import OfferFit, Residency


class ChunkResidency(Residency):
    """Each chunk is resident on its own and evictable while no transfer uses
    it. A short offer stores the lowest positions that fit."""

    def __init__(self, policy: CachePolicy) -> None:
        self._policy = policy
        # Chunks in the cache with ref_cnt 0.
        self._num_evictable_chunks: int = 0

    @override
    def lookup(self, key: OffloadKey) -> LookupResult:
        chunk = self._policy.get(key)
        if chunk is None or chunk.invalidated:
            return LookupResult.MISS
        if not chunk.is_ready:
            return LookupResult.HIT_PENDING
        return LookupResult.HIT

    @property
    @override
    def num_evictable_chunks(self) -> int:
        return self._num_evictable_chunks

    @override
    def num_protected_evictable_chunks(self, keys: Collection[OffloadKey]) -> int:
        return sum(
            1
            for key in keys
            if (chunk := self._policy.get(key)) is not None and chunk.ref_cnt == 0
        )

    @override
    def is_evictable(self, key: OffloadKey, chunk: ChunkStatus) -> bool:
        return chunk.ref_cnt == 0

    @override
    def is_retained(self, key: OffloadKey, chunk: ChunkStatus) -> bool:
        return chunk.retained

    @override
    def insert(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[ChunkStatus],
        req_context: ReqContext,
    ) -> None:
        for key, chunk in zip(keys, chunks):
            self._policy.insert(Segment([key], [chunk]), req_context)

    @override
    def fit_offer(
        self,
        offered: list[OffloadKey],
        new_keys: list[OffloadKey],
        room: int,
        req_context: ReqContext,
    ) -> OfferFit:
        # Store the lowest positions, so that the groups stay aligned.
        order = {
            key: (
                math.inf
                if (position := req_context.get_offload_key_position(key)) is None
                else position,
                offer_idx,
            )
            for offer_idx, key in enumerate(offered)
        }
        keys_by_position = sorted(new_keys, key=order.__getitem__)
        # Retry each group from its first key that does not fit, resident
        # keys included, as the connector offers all of them again.
        group_cuts: dict[int, tuple[float, int]] = {}
        for key in keys_by_position[room:]:
            group_cuts.setdefault(get_offload_group_idx(key), order[key])
        keys_to_retry = [
            key
            for key in offered
            if (cut := group_cuts.get(get_offload_group_idx(key))) is not None
            and order[key] >= cut
        ]
        retried_keys = set(keys_to_retry)
        return OfferFit(
            [key for key in new_keys if key not in retried_keys], keys_to_retry
        )

    @override
    def complete_store(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        self._num_evictable_chunks += 1
        self._policy.mark_evictable(key)
        return None

    @override
    def fail_store(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        return self._remove(key, chunk)

    @override
    def acquire(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        self._policy.mark_non_evictable(key)
        self._num_evictable_chunks -= 1  # ref_cnt 0 -> 1
        assert self._num_evictable_chunks >= 0

    @override
    def release(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        if chunk.invalidated:
            return self._remove(key, chunk)
        self._num_evictable_chunks += 1  # ref_cnt 1 -> 0
        self._policy.mark_evictable(key)
        return None

    @override
    def keys_dropped_with(self, key: OffloadKey) -> Sequence[OffloadKey]:
        return ()

    @override
    def drop(self, key: OffloadKey, chunk: ChunkStatus) -> Segment | None:
        if chunk.ref_cnt == 0:
            self._num_evictable_chunks -= 1
            assert self._num_evictable_chunks >= 0
            return self._remove(key, chunk)
        chunk.invalidated = True
        return None

    @override
    def evict(self, n: int, protected: set[OffloadKey]) -> list[Segment] | None:
        evicted = self._policy.evict(n, protected)
        if evicted is not None:
            # cache-policy removes only idle chunks.
            self._num_evictable_chunks -= sum(len(segment.keys) for segment in evicted)
            assert self._num_evictable_chunks >= 0
        return evicted

    @override
    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        self._policy.on_retention_changed(key, retained)

    @override
    def clear(self) -> None:
        self._policy.clear()
        self._num_evictable_chunks = 0

    def _remove(self, key: OffloadKey, chunk: ChunkStatus) -> Segment:
        self._policy.remove(key)
        return Segment([key], [chunk])
