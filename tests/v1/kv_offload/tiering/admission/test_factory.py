# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping

import pytest

from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.admission import factory
from vllm.v1.kv_offload.tiering.admission.base import (
    Admission,
    TierPolicyConfig,
    TransferAdmissionPolicy,
    TransferCandidate,
)
from vllm.v1.kv_offload.tiering.admission.unbounded import UnboundedAdmissionPolicy
from vllm.v1.kv_offload.tiering.reservation import ReservationBook


def test_factory_resolves_built_in_policy():
    policy_cls = factory.TransferAdmissionPolicyFactory.get_policy_cls("unbounded")

    assert policy_cls is UnboundedAdmissionPolicy


def test_factory_creates_no_policy_when_the_config_selects_none():
    assert factory.TransferAdmissionPolicyFactory.create_policy({}) is None


def test_factory_rejects_unknown_policy_without_module_path():
    with pytest.raises(ValueError, match="Unknown admission policy"):
        factory.TransferAdmissionPolicyFactory.get_policy_cls("missing")


class _ConfiguredPolicy(TransferAdmissionPolicy):
    config_keys = ("configured",)

    def __init__(self, value: str) -> None:
        self.value = value

    @classmethod
    def from_config(cls, extra_config, tiers=()):
        return cls(extra_config["configured"])

    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        raise AssertionError("not called")


class _TierConfiguredPolicy(_ConfiguredPolicy):
    config_keys = ("tier_configured",)

    @classmethod
    def from_config(cls, extra_config, tiers=()):
        return cls(tiers[0].tier_config["tier_configured"])


class _Tier:
    pass


def test_factory_builds_the_policy_the_top_level_config_selects(monkeypatch):
    monkeypatch.setitem(
        factory.TransferAdmissionPolicyFactory._registry,
        "configured",
        lambda: _ConfiguredPolicy,
    )

    policy = factory.TransferAdmissionPolicyFactory.create_policy(
        {"configured": "window"}
    )

    assert isinstance(policy, _ConfiguredPolicy)
    assert policy.value == "window"


def test_factory_builds_the_policy_a_tier_config_selects(monkeypatch):
    monkeypatch.setitem(
        factory.TransferAdmissionPolicyFactory._registry,
        "tier_configured",
        lambda: _TierConfiguredPolicy,
    )
    tiers = [TierPolicyConfig({"tier_configured": "tier"}, _Tier, 16, "tier")]

    policy = factory.TransferAdmissionPolicyFactory.create_policy({}, tiers)

    assert isinstance(policy, _TierConfiguredPolicy)
    assert policy.value == "tier"


class _DefinedPolicy(TransferAdmissionPolicy):
    MY_METRIC = "vllm:test_policy_metric"

    @classmethod
    def metric_definitions(cls) -> Mapping[str, OffloadingMetricMetadata]:
        return {cls.MY_METRIC: OffloadingMetricMetadata(documentation="Test.")}

    def admit(self, candidate: TransferCandidate, book: ReservationBook) -> Admission:
        raise AssertionError("not called")


def test_factory_collects_metric_definitions_of_registered_policies(monkeypatch):
    monkeypatch.setitem(
        factory.TransferAdmissionPolicyFactory._registry,
        "defined",
        lambda: _DefinedPolicy,
    )

    definitions = factory.TransferAdmissionPolicyFactory.metric_definitions()

    assert _DefinedPolicy.MY_METRIC in definitions
