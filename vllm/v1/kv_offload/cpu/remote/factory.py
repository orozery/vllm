# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry of the transports for CPU rows that live on another node."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import cast

from vllm.v1.kv_offload.cpu.remote.base import RemoteBackend


class RemoteBackendFactory:
    """Registry of remote transports by name."""

    _registry: dict[str, Callable[[], type[RemoteBackend]]] = {}

    @classmethod
    def register(cls, name: str, module_path: str, class_name: str) -> None:
        if name in cls._registry:
            raise ValueError(f"Remote backend {name!r} is already registered.")

        def load() -> type[RemoteBackend]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = load

    @classmethod
    def create(cls, name: str, *, engine_id: str) -> RemoteBackend:
        load = cls._registry.get(name)
        if load is None:
            raise ValueError(f"Unknown remote backend: {name!r}")
        ctor = cast(Callable[[str], RemoteBackend], load())
        return ctor(engine_id)


RemoteBackendFactory.register(
    "nixl",
    "vllm.v1.kv_offload.cpu.remote.nixl",
    "NixlRemoteBackend",
)
