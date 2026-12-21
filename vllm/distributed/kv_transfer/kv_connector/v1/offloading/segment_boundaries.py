# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local segment boundaries from the instance's own request history."""

from collections import OrderedDict

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
)
from vllm.v1.kv_offload.base import OffloadKey

DEFAULT_MAX_KEYS = 8192


class SegmentBoundaryIndex:
    """A bounded set of earlier requests' prompt- and request-end chunk keys.

    Under `segment_boundaries='turn'`, a request without router hints takes
    its boundaries from the ends of earlier requests whose keys appear among
    its own: a chained key fixes the tokens before it, so a matching key marks
    where an earlier turn ended. The index is per instance and lost on restart.
    """

    def __init__(self, max_keys: int = DEFAULT_MAX_KEYS) -> None:
        assert max_keys > 0
        self._max_keys = max_keys
        self._keys: OrderedDict[OffloadKey, None] = OrderedDict()

    def record(self, req_status: RequestOffloadState) -> None:
        """Remember one request's prompt and request ends, per group."""
        req = req_status.req
        for config_group_idx, group_config in enumerate(
            req_status.config.kv_group_configs
        ):
            group_state = req_status.group_states[config_group_idx]
            num_keyed_chunks = len(group_state.offload_keys)
            for end_tokens in (req.num_prompt_tokens, req.num_tokens):
                chunk = min(
                    end_tokens // group_config.tokens_per_chunk, num_keyed_chunks
                )
                if chunk > 0:
                    self._remember(group_state.offload_keys[chunk - 1])

    def _remember(self, key: OffloadKey) -> None:
        self._keys[key] = None
        self._keys.move_to_end(key)
        if len(self._keys) > self._max_keys:
            self._keys.popitem(last=False)

    def local_boundaries(
        self, req_status: RequestOffloadState
    ) -> list[tuple[int, int]]:
        """(config group index, end token) boundaries the request's own keys
        prove it shares with an earlier request."""
        req_context = req_status.make_req_context()
        boundaries: list[tuple[int, int]] = []
        for config_group_idx, group_config in enumerate(
            req_status.config.kv_group_configs
        ):
            group_state = req_status.group_states[config_group_idx]
            tokens_per_chunk = group_config.tokens_per_chunk
            for chunk in range(req_status.open_end_chunk(config_group_idx)):
                key = group_state.offload_keys[chunk]
                if key not in self._keys:
                    continue
                position = req_context.get_offload_key_position(key)
                if position is not None:
                    boundaries.append((config_group_idx, position))
                    continue
                # Without a position the chunk's own end is the boundary.
                boundaries.append((config_group_idx, (chunk + 1) * tokens_per_chunk))
        return boundaries
