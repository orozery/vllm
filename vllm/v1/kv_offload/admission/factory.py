# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policy selection from the offload extra config."""

from vllm.logger import init_logger
from vllm.v1.kv_offload.admission.adaptive import AdaptivePacingPolicy
from vllm.v1.kv_offload.admission.base import TransferAdmissionPolicy
from vllm.v1.kv_offload.admission.static import StaticAdmissionPolicy

logger = init_logger(__name__)

STATIC = "static"
ADAPTIVE = "adaptive"
NAMES = (STATIC, ADAPTIVE)


def create_policy(
    name: str,
    cap_bytes: int | None = None,
    extra_step: bool = False,
    cascade_share: float | None = None,
    cpu_capacity_bytes: int | None = None,
) -> TransferAdmissionPolicy:
    """Build the policy `name`. `cap_bytes` is a static window; an adaptive
    policy instead caps at `cpu_capacity_bytes` less the store bytes in
    flight."""
    logger.info(
        "kv_offload admission policy: name=%s cap=%s cpu_capacity=%s",
        name,
        cap_bytes,
        cpu_capacity_bytes,
    )
    if name == STATIC:
        return StaticAdmissionPolicy(cap_bytes)
    if name == ADAPTIVE:
        return AdaptivePacingPolicy(cpu_capacity_bytes, extra_step, cascade_share)
    raise ValueError(f"Unknown admission policy: {name!r}. Supported: {list(NAMES)}.")
