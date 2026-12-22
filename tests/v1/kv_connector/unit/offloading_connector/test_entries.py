# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Segment boundaries and cache entries built by the connector."""

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_kv_cache_config,
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import create_request
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.segment_boundaries import (
    SegmentBoundaryIndex,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
    SegmentBoundaries,
    parse_segment_ends,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    EntryHit,
    EntryLookup,
    LookupResult,
    RequestOffloadingContext,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource


def _make_config(
    kv_cache_config: KVCacheConfig | None = None,
    **extra_config: object,
) -> SchedulerOffloadConfig:
    if kv_cache_config is None:
        kv_cache_config = _make_kv_cache_config()
    config = _make_vllm_config(extra_config=dict(extra_config))
    offloading_config = build_offloading_config(config, kv_cache_config)
    return SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(offloading_config), config, kv_cache_config
    )


def _make_turn_status(
    hints: list[int] | None,
    *,
    num_tokens: int = 128,
    block_size: int = 16,
) -> RequestOffloadState:
    request = create_request(num_tokens=num_tokens, block_size=block_size)
    request.kv_transfer_params = None if hints is None else {"kv_segment_ends": hints}
    request.block_hashes = [
        BlockHash(f"h{idx}".encode()) for idx in range(num_tokens // block_size)
    ]
    return RequestOffloadState(
        config=_make_config(segment_boundaries="turn"),
        req=request,
        offloading_context=RequestOffloadingContext(),
    )


def test_segment_ends_parse_rejects_malformed_hints():
    assert parse_segment_ends({"kv_segment_ends": [32, 64]}) == (32, 64)
    assert parse_segment_ends(None) == ()
    assert parse_segment_ends({}) == ()
    # Not a list.
    assert parse_segment_ends({"kv_segment_ends": 32}) == ()
    # Not increasing (equal and decreasing), or not a positive int.
    assert parse_segment_ends({"kv_segment_ends": [32, 32]}) == ()
    assert parse_segment_ends({"kv_segment_ends": [64, 32]}) == ()
    assert parse_segment_ends({"kv_segment_ends": [32, True]}) == ()
    assert parse_segment_ends({"kv_segment_ends": [0, 32]}) == ()


def test_segment_boundaries_default_is_chunk():
    assert SegmentBoundaries.from_config(None) is SegmentBoundaries.CHUNK
    assert SegmentBoundaries.from_config("turn") is SegmentBoundaries.TURN
    with pytest.raises(ValueError, match="segment_boundaries"):
        SegmentBoundaries.from_config("block")


def _make_windowed_turn_status(
    hints: list[int] | None,
    *,
    sliding_window: int = 32,
    num_tokens: int = 128,
    block_size: int = 16,
) -> RequestOffloadState:
    spec_kwargs = dict(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = _make_kv_cache_config()
    kv_cache_config.kv_cache_groups[0] = make_kv_cache_group(
        ["layer"],
        sliding_window_layer(**spec_kwargs, sliding_window=sliding_window),
    )
    request = create_request(num_tokens=num_tokens, block_size=block_size)
    request.kv_transfer_params = None if hints is None else {"kv_segment_ends": hints}
    request.block_hashes = [
        BlockHash(f"h{idx}".encode()) for idx in range(num_tokens // block_size)
    ]
    return RequestOffloadState(
        config=_make_config(
            kv_cache_config, segment_boundaries="turn", offload_prompt_only=False
        ),
        req=request,
        offloading_context=RequestOffloadingContext(),
    )


def test_turn_windowed_entries_hold_the_window_ending_at_the_segment():
    req_status = _make_windowed_turn_status([48, 96])
    assert req_status.boundary_chunks(0) == [0, 3, 6]
    # The window is two chunks, clipped to each segment.
    assert list(req_status.entry_spans(0, 8)) == [(1, 3), (4, 6), (6, 8)]


def test_turn_window_shorter_than_the_segment_keeps_the_segment():
    req_status = _make_windowed_turn_status([96], sliding_window=16)
    # A one-chunk window: the entry is the segment's last chunk.
    assert req_status.boundary_chunks(0) == [0, 6]
    assert list(req_status.entry_spans(0, 8)) == [(5, 6), (7, 8)]


def test_turn_entries_follow_hint_boundaries():
    req_status = _make_turn_status([48, 96])
    group_state = req_status.group_states[0]

    # Hints floor to the group's chunk boundary; 48 and 96 are 3 and 6 chunks.
    assert req_status.boundary_chunks(0) == [0, 3, 6]
    assert req_status.open_end_chunk(0) == 8
    assert list(req_status.entry_spans(0, req_status.open_end_chunk(0))) == [
        (0, 3),
        (3, 6),
        (6, 8),
    ]

    first = req_status.make_entry(0, 0, 3, with_event_keys=True)
    assert first.num_chunks == 3
    assert first.event_keys == list(group_state.offload_keys[0:3])
    # The entry's first and last keys fix its content.
    assert first.key != group_state.offload_keys[0]
    assert req_status.key_index.positions[first.key] == 3 * 16

    # A one-chunk entry's key is its chunk's key.
    single = req_status.make_entry(0, 6, 7, with_event_keys=False)
    assert single.key == group_state.offload_keys[6]
    assert single.event_keys is None


def test_turn_without_hints_is_one_open_entry():
    req_status = _make_turn_status(None)
    assert req_status.boundary_chunks(0) == [0]
    assert list(req_status.entry_spans(0, 4)) == [(0, 4)]


def test_preemption_point_becomes_a_boundary():
    req_status = _make_turn_status([96])
    req_status.add_boundary_tokens(48)
    assert req_status.boundary_chunks(0) == [0, 3, 6]
    assert list(req_status.entry_spans(0, 8)) == [(0, 3), (3, 6), (6, 8)]


@pytest.mark.cpu_test
def test_a_new_request_ends_its_open_segment_at_its_prompt_end():
    """The store stops at the prompt end under offload_prompt_only, so the
    lookup must not ask for a segment that runs past it to the request end."""
    scheduler = _make_turn_scheduler()
    request = create_request(num_tokens=128, block_size=16)
    request.num_prompt_tokens = 96
    request.kv_transfer_params = None
    request.block_hashes = [BlockHash(f"h{idx}".encode()) for idx in range(8)]
    scheduler.on_new_request(request)
    req_status = scheduler._req_status[request.request_id]

    assert req_status.boundary_chunks(0) == [0, 6]
    assert list(req_status.entry_spans(0, 8)) == [(0, 6), (6, 8)]


def test_local_boundaries_come_from_an_earlier_request_end():
    earlier = _make_turn_status(None, num_tokens=128)
    later = _make_turn_status(None, num_tokens=160)
    # Both requests share their first eight chunks (h0..h7).
    index = SegmentBoundaryIndex()
    index.record(earlier)

    assert index.local_boundaries(later) == [(0, 128)]
    assert index.local_boundaries(earlier) == [(0, 128)]


def test_local_boundary_index_is_bounded():
    earlier = _make_turn_status(None, num_tokens=128)
    later = _make_turn_status(None, num_tokens=160)
    index = SegmentBoundaryIndex(max_keys=1)
    index.record(earlier)
    # The prompt and request ends collapse onto one key here; a second
    # request's end evicts it.
    index.record(later)
    assert index.local_boundaries(earlier) == []


def _make_turn_scheduler(num_chunks: int = 8) -> OffloadingConnectorScheduler:
    """A turn-mode scheduler whose manager answers every lookup as readable."""
    kv_cache_config = _make_kv_cache_config()
    vllm_config = _make_vllm_config(extra_config={"segment_boundaries": "turn"})
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)

    def lookup(keys, req_context, **kwargs):
        return [EntryLookup(LookupResult.HIT, num_chunks) for _ in keys]

    def commit(keys, req_context, **kwargs):
        return {key: EntryHit(CacheHitSource.HOST, num_chunks) for key in keys}

    scheduler.manager.lookup.side_effect = lookup
    scheduler.manager.commit_hits.side_effect = commit
    return scheduler


@pytest.mark.cpu_test
def test_a_load_reads_the_committed_entry_after_a_preemption_boundary():
    """A boundary added between the commit and the load (a preemption point)
    re-keys the entries the load covers. The load must read what the commit
    pinned, not the entries the new boundary would build."""
    scheduler = _make_turn_scheduler()
    request = create_request(num_tokens=128, block_size=16)
    request.kv_transfer_params = None
    request.block_hashes = [BlockHash(f"h{idx}".encode()) for idx in range(8)]
    scheduler.on_new_request(request)
    req_status = scheduler._req_status[request.request_id]
    committed_key = req_status.make_entry(
        0, 0, req_status.open_end_chunk(0), with_event_keys=False
    ).key

    # The GPU holds two chunks; the rest of the one open entry is offloadable.
    external, _ = scheduler.get_num_new_matched_tokens(request, 32)
    assert external == 96

    # A preemption point closes the open entry at the GPU boundary.
    req_status.add_boundary_tokens(32)
    assert req_status.boundary_chunks(0)[:2] == [0, 2]
    scheduler.update_state_after_alloc(
        request, KVCacheBlocks(([KVCacheBlock(idx) for idx in range(8)],)), external
    )
    [load_job] = scheduler._current_batch_load_jobs.values()
    assert load_job.src_spec.offload_keys == [committed_key]
