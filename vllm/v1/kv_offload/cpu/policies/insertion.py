# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eviction policies that choose where a store is inserted.

LRU's worst case is a cyclic access pattern larger than the tier: it evicts
exactly what is about to come back. Both policies here keep a stable subset
by inserting most stores at the *cold* end of the recency order, so a store
evicts the previous cold store (churn among newcomers) instead of the resident
subset, and a hit still promotes an entry to the hot end. They work for
one-chunk and multi-chunk entries alike, unlike ARC.

`hit_gated` uses the request signal: a store from a request whose history the
tier already served or reused goes in hot, so a resident session's next turn
refreshes its chain; a store from a request that missed goes in cold.
`bip` uses no request information: one insert in `period` goes in hot.
"""

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

logger = init_logger(__name__)

# Cold ranks sort below every hot rank, which only ever grows from zero.
_COLD_BASE = -(1 << 62)
# Report the hot-insert fraction every this many inserts, so one run's log
# shows whether the signal is keeping most stores cold.
_REPORT_EVERY = 32


class _ColdInsertCachePolicy(LRUCachePolicy):
    """LRU with a cold insertion end, FIFO among entries inserted cold."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self._cold_rank = _COLD_BASE

    def _insert_cold(self, key: OffloadKey) -> None:
        self._cold_rank += 1
        self._ranks[key] = (self._cold_rank, 0)

    @override
    def clear(self) -> None:
        super().clear()
        self._cold_rank = _COLD_BASE


class HitGatedCachePolicy(_ColdInsertCachePolicy):
    """Insert a store hot only when the tier served this request's history.

    A session that is resident keeps its chain: each turn's store refreshes it
    at the hot end. A session that was evicted recomputes, so its store is
    cold and churns against the other cold stores rather than the residents.
    """

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.hot_inserts = 0
        self.cold_inserts = 0

    @override
    def insert(self, key: OffloadKey, num_chunks: int, req_context: ReqContext) -> None:
        super().insert(key, num_chunks, req_context)
        if req_context.history_hit:
            self.hot_inserts += 1
        else:
            self.cold_inserts += 1
            self._insert_cold(key)
        inserts = self.hot_inserts + self.cold_inserts
        if inserts % _REPORT_EVERY == 0:
            logger.info(
                "hit_gated inserts: hot=%d cold=%d hot_fraction=%.2f",
                self.hot_inserts,
                self.cold_inserts,
                self.hot_inserts / inserts,
            )

    @override
    def clear(self) -> None:
        super().clear()
        self.hot_inserts = 0
        self.cold_inserts = 0


class BimodalCachePolicy(_ColdInsertCachePolicy):
    """Insert one store in `period` hot, the rest cold (BIP, Qureshi 2006)."""

    def __init__(self, cache_capacity: int, period: int = 32):
        super().__init__(cache_capacity)
        self._period = max(1, period)
        self._inserts = 0

    @override
    def insert(self, key: OffloadKey, num_chunks: int, req_context: ReqContext) -> None:
        super().insert(key, num_chunks, req_context)
        self._inserts += 1
        if self._inserts % self._period:
            self._insert_cold(key)

    @override
    def clear(self) -> None:
        super().clear()
        self._inserts = 0
