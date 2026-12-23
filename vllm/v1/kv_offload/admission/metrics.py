# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Names and label vocabulary of the admission metrics.

Both sides report into one family, labeled by the physical endpoints of a
transfer. `0:primary` is the tiering label of the CPU primary tier, which is
also the connector's offload endpoint.
"""

from vllm.v1.kv_offload.base import (
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
)

GPU_ENDPOINT = "gpu"
PRIMARY_ENDPOINT = "0:primary"
SOURCE_LABEL = "source"
DESTINATION_LABEL = "destination"

HELD_BYTES = "vllm:kv_offload_admission_held_bytes"
RECOMPUTED_BYTES = "vllm:kv_offload_admission_recomputed_bytes"
UNMET_BYTES = "vllm:kv_offload_admission_unmet_bytes"


def metric_definitions() -> dict[str, OffloadingMetricMetadata]:
    """The admission family, as the spec or connector registers it."""
    return {
        HELD_BYTES: OffloadingGaugeMetadata(
            documentation=(
                "Current bytes admitted and not yet released in one transfer "
                "direction, from source to destination: queued, in flight, or "
                "landed and waiting. Bytes not admitted are excluded."
            ),
            labelnames=(SOURCE_LABEL, DESTINATION_LABEL),
        ),
        RECOMPUTED_BYTES: OffloadingCounterMetadata(
            documentation=(
                "Cumulative hit bytes routed to recompute instead of loaded, "
                "by the tier that held them. Bytes of hits never offered for "
                "routing are excluded."
            ),
            labelnames=(SOURCE_LABEL,),
        ),
        UNMET_BYTES: OffloadingCounterMetadata(
            documentation=(
                "Cumulative hit bytes of reached requests whose KV was not "
                "ready, by where it still was. Bytes a request recomputes by "
                "a routing decision are excluded."
            ),
            labelnames=(SOURCE_LABEL,),
        ),
    }
