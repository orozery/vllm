# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for transfer admission policy parsing and default semantics."""

import pytest

from vllm.v1.kv_offload.tiering.admission.base import PrimaryPins
from vllm.v1.kv_offload.tiering.admission.factory import (
    AdmissionPolicyConfig,
    create_admission_policy,
)
from vllm.v1.kv_offload.tiering.admission.unbounded import UnboundedAdmission

# ---------------------------------------------------------------------------
# Factory validation
# ---------------------------------------------------------------------------


def test_factory_default_is_unbounded():
    for raw in (None, {}):
        policy = create_admission_policy(AdmissionPolicyConfig.from_dict(raw), 100)
        assert isinstance(policy, UnboundedAdmission)
        assert policy.holds_plans is False


def test_factory_unknown_name():
    with pytest.raises(ValueError, match="unknown admission_policy name"):
        AdmissionPolicyConfig.from_dict({"name": "bogus"})


def test_factory_rejects_non_dict():
    with pytest.raises(ValueError, match="must be a dict"):
        AdmissionPolicyConfig.from_dict(["queue_order"])


# ---------------------------------------------------------------------------
# Unbounded policy
# ---------------------------------------------------------------------------


def test_unbounded_admits_everything_and_holds_nothing():
    policy = UnboundedAdmission()
    pins = PrimaryPins(0, 0, 0)
    assert policy.holds_plans is False
    assert policy.admit_promotion("a", 10**9, 0, pins)
    assert policy.readmit_promotion("a", 10**9, 0, pins)
    assert policy.admit_store(0, 10**9, pins)
    policy.on_store_completed(0, 0.1, 100)
    policy.on_store_failed(0)
    policy.on_schedule_end()
    policy.reset()
