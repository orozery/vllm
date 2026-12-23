# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Names and label vocabulary of the admission metrics.

Both sides report into one family, labeled by the physical endpoints of a
transfer. `0:primary` is the tiering label of the CPU primary tier, which is
also the connector's offload endpoint.
"""

from vllm.v1.kv_offload.base import (
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
)

GPU_ENDPOINT = "gpu"
PRIMARY_ENDPOINT = "0:primary"
SOURCE_LABEL = "source"
DESTINATION_LABEL = "destination"

HELD_BYTES = "vllm:kv_offload_admission_held_bytes"
WINDOW_BYTES = "vllm:kv_offload_admission_window_bytes"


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
        WINDOW_BYTES: OffloadingGaugeMetadata(
            documentation=(
                "Current window bounding loads into the destination endpoint. "
                "Excludes stores; an unpaced endpoint has no series."
            ),
            labelnames=(DESTINATION_LABEL,),
        ),
    }
