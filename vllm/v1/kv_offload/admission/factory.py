# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policy selection from the offload extra config."""

from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.base import TransferAdmissionPolicy
from vllm.v1.kv_offload.admission.cost import CostRoutingPolicy
from vllm.v1.kv_offload.admission.unpaced import UnpacedPolicy

logger = init_logger(__name__)

UNPACED = "unpaced"
COST = "cost"
NAMES = (UNPACED, COST)


def create_policy(
    name: str,
    cascade_share: float | None = None,
) -> TransferAdmissionPolicy:
    """Build the routing policy `name`."""
    logger.info("kv_offload routing policy: name=%s", name)
    if name == UNPACED:
        return UnpacedPolicy()
    if name == COST:
        return CostRoutingPolicy(cascade_share)
    raise ValueError(f"Unknown admission policy: {name!r}. Supported: {list(NAMES)}.")
