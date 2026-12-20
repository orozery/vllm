# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadingMetricMetadata
from vllm.v1.kv_offload.tiering.admission.base import (
    TierPolicyConfig,
    TransferAdmissionPolicy,
)

logger = init_logger(__name__)


class TransferAdmissionPolicyFactory:
    """Registry for TransferAdmissionPolicy implementations, resolved by name.

    Mirrors SecondaryTierFactory and CachePolicyFactory: built-in policies are
    pre-registered below. External policies can either register_policy() a
    friendly short name up front, or skip registration entirely and pass a
    module path at lookup time (out-of-tree, no vLLM fork/patch required).
    """

    _registry: dict[str, Callable[[], type[TransferAdmissionPolicy]]] = {}

    @classmethod
    def register_policy(cls, name: str, module_path: str, class_name: str) -> None:
        """Register a policy with a lazy-loading module and class name."""
        if name in cls._registry:
            raise ValueError(f"Admission policy '{name}' is already registered.")

        def loader() -> type[TransferAdmissionPolicy]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = loader

    @classmethod
    def get_policy_cls(
        cls, name: str, module_path: str | None = None
    ) -> type[TransferAdmissionPolicy]:
        """Get a policy class by name.

        Args:
            name: Name of the admission policy. Checked against the registry
                first; if it is not registered and `module_path` is given,
                `name` is imported from there instead.
            module_path: Python import path to load `name` from when it is not
                a registered policy.

        Returns:
            The admission policy class.

        Raises:
            ValueError: If the policy is neither registered nor resolvable via
                `module_path`.

        """
        if name in cls._registry:
            return cls._registry[name]()
        if module_path is None:
            raise ValueError(
                f"Unknown admission policy: {name!r}. "
                f"Supported: {list(cls._registry)}. For an out-of-tree "
                "policy, also set policy_module_path."
            )
        logger.warning_once(
            "Loading out-of-tree admission policy. This API is "
            "experimental and subject to change in the future as we iterate "
            "the design."
        )
        logger.info(
            "Loading out-of-tree admission policy '%s' from '%s'.",
            name,
            module_path,
        )
        policy_cls = getattr(importlib.import_module(module_path), name)
        assert issubclass(policy_cls, TransferAdmissionPolicy)
        return policy_cls

    @classmethod
    def create_policy(
        cls,
        extra_config: Mapping[str, Any],
        tiers: Sequence[TierPolicyConfig] = (),
    ) -> TransferAdmissionPolicy | None:
        """Build the policy these config layers select, or None.

        A policy is selected when one of its config keys appears in the
        top-level config or in a secondary tier's config.
        """
        for loader in cls._registry.values():
            policy_cls = loader()
            keys = policy_cls.config_keys
            if not any(
                key in extra_config or any(key in tier.tier_config for tier in tiers)
                for key in keys
            ):
                continue
            return policy_cls.from_config(extra_config, tiers)
        return None

    @classmethod
    def resolve_tier_configs(
        cls, extra_config: Mapping[str, Any], tier_configs: list[dict[str, Any]]
    ) -> None:
        """Let each policy that a tier config selects resolve it in place."""
        for loader in cls._registry.values():
            policy_cls = loader()
            if any(
                key in extra_config or any(key in cfg for cfg in tier_configs)
                for key in policy_cls.config_keys
            ):
                policy_cls.resolve_tier_configs(extra_config, tier_configs)

    @classmethod
    def extra_config_keys(cls) -> frozenset[str]:
        """The extra-config keys the registered policies are selected by."""
        return frozenset(
            key for loader in cls._registry.values() for key in loader().config_keys
        )

    @classmethod
    def metric_definitions(cls) -> dict[str, OffloadingMetricMetadata]:
        """Union of the metric definitions of every registered policy."""
        definitions: dict[str, OffloadingMetricMetadata] = {}
        for loader in cls._registry.values():
            definitions.update(loader().metric_definitions())
        return definitions


# Registered in precedence order: the first policy whose config keys are
# present is selected, so a policy that composes another (adaptive owns the
# same backpressure detectors) must come first.
TransferAdmissionPolicyFactory.register_policy(
    "adaptive",
    "vllm.v1.kv_offload.tiering.admission.adaptive",
    "AdaptivePacingPolicy",
)
TransferAdmissionPolicyFactory.register_policy(
    "static",
    "vllm.v1.kv_offload.tiering.admission.static",
    "StaticAdmissionPolicy",
)
