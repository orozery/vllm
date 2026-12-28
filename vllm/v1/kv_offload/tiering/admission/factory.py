# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

from vllm.v1.kv_offload.tiering.admission.base import TransferAdmissionPolicy
from vllm.v1.kv_offload.tiering.admission.unbounded import UnboundedAdmission


@dataclass(frozen=True)
class AdmissionPolicyConfig:
    name: str = "unbounded"

    def __post_init__(self) -> None:
        if self.name != "unbounded":
            raise ValueError(f"unknown admission_policy name: {self.name!r}")

    @classmethod
    def from_dict(cls, config: dict | None) -> "AdmissionPolicyConfig":
        if config is None:
            return cls()
        if not isinstance(config, dict):
            raise ValueError(f"admission_policy must be a dict, got {config!r}")
        unknown = set(config) - {"name"}
        if unknown:
            raise ValueError(f"unknown admission_policy keys: {sorted(unknown)}")
        return cls(name=config.get("name", "unbounded"))


def create_admission_policy(
    config: AdmissionPolicyConfig, capacity_chunks: int
) -> TransferAdmissionPolicy:
    """Build the policy named by `config`; the set is closed, not a registry."""
    return UnboundedAdmission()
