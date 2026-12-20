# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.tiering.admission.backpressure import (
    TierBackpressure,
)
from vllm.v1.kv_offload.tiering.admission.base import (
    Admit,
    FlowId,
    Skip,
    TierPolicyConfig,
    TransferCandidate,
    TransferPart,
)
from vllm.v1.kv_offload.tiering.admission.factory import (
    TransferAdmissionPolicyFactory,
)
from vllm.v1.kv_offload.tiering.admission.static import StaticAdmissionPolicy
from vllm.v1.kv_offload.tiering.reservation import ReservationBook, TransferFlow

_BLOCK_SIZE = 16


class _Tier:
    supports_store_policy = True


class _Detector:
    def __init__(self, allow: bool) -> None:
        self.allow = allow
        self.calls: list[int] = []

    def should_store(self, num_blocks: int) -> bool:
        self.calls.append(num_blocks)
        return self.allow


def _tier_config(config: dict) -> TierPolicyConfig:
    return TierPolicyConfig(config, _Tier, _BLOCK_SIZE, "fs")


def _candidate(num_blocks: int) -> TransferCandidate:
    return TransferCandidate(
        "r",
        (TransferPart(FlowId(TransferFlow.CASCADE, 0), num_blocks * _BLOCK_SIZE),),
    )


def _policy(detector) -> StaticAdmissionPolicy:
    return StaticAdmissionPolicy(
        TierBackpressure({0: detector}, {0: _BLOCK_SIZE}, {0: "fs"})
    )


def test_backpressure_admits_when_the_detector_allows():
    detector = _Detector(allow=True)

    admission = _policy(detector).admit(_candidate(3), ReservationBook())

    assert isinstance(admission, Admit)
    assert detector.calls == [3]


def test_backpressure_skips_when_the_detector_refuses():
    detector = _Detector(allow=False)

    admission = _policy(detector).admit(_candidate(2), ReservationBook())

    assert isinstance(admission, Skip)
    assert detector.calls == [2]


def test_backpressure_is_selected_from_tier_config():
    policy = TransferAdmissionPolicyFactory.create_policy(
        {},
        [
            _tier_config(
                {
                    "type": "fs",
                    "backpressure": {"backpressure_cls": "EMABackpressureDetector"},
                }
            )
        ],
    )

    assert isinstance(policy, StaticAdmissionPolicy)
    assert "backpressure" in TransferAdmissionPolicyFactory.extra_config_keys()


def test_without_backpressure_config_no_policy_is_selected():
    policy = TransferAdmissionPolicyFactory.create_policy(
        {}, [_tier_config({"type": "fs"})]
    )

    assert policy is None


def test_backpressure_resolves_top_level_and_tier_configs():
    tier_configs = [{"type": "fs", "backpressure": {"high_water_s": 1.0}}]

    TransferAdmissionPolicyFactory.resolve_tier_configs(
        {
            "backpressure": {
                "backpressure_cls": "EMABackpressureDetector",
                "low_water_s": 0.5,
            }
        },
        tier_configs,
    )

    assert tier_configs[0]["backpressure"] == {
        "backpressure_cls": "EMABackpressureDetector",
        "low_water_s": 0.5,
        "high_water_s": 1.0,
    }


def test_backpressure_rejects_an_unknown_detector():
    with pytest.raises(ValueError, match="Unknown backpressure detector"):
        TransferAdmissionPolicyFactory.create_policy(
            {},
            [
                _tier_config(
                    {"type": "fs", "backpressure": {"backpressure_cls": "missing"}}
                )
            ],
        )


def test_backpressure_rejects_an_unknown_drop_policy():
    with pytest.raises(ValueError, match="Unknown drop policy"):
        TransferAdmissionPolicyFactory.create_policy(
            {},
            [
                _tier_config(
                    {
                        "type": "fs",
                        "backpressure": {
                            "backpressure_cls": "EMABackpressureDetector",
                            "policy_cls": "missing",
                        },
                    }
                )
            ],
        )
