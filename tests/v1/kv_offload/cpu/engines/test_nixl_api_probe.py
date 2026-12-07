# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scratch probe: what NIXL 1.5 exposes for posting and progress."""

import inspect
import pathlib
import re

import pytest


def _show(label, obj) -> None:
    try:
        signature = str(inspect.signature(obj))
    except Exception as e:  # noqa: BLE001
        signature = f"<no signature: {e}>"
    print(f"PROBE {label}: {signature}")
    for line in (inspect.getdoc(obj) or "").splitlines()[:25]:
        print(f"DOC {label}: {line[:220]}")


def test_nixl_api_probe() -> None:
    from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

    if NixlWrapper is None or nixl_agent_config is None:
        pytest.skip("NIXL is not installed")

    _show("nixl_agent_config", nixl_agent_config)
    try:
        config = nixl_agent_config(num_threads=1, capture_telemetry=True)
        print("PROBE config type", type(config))
        print(
            "PROBE config dir",
            [n for n in dir(config) if not n.startswith("_")],
        )
        for name in dir(config):
            if name.startswith("_"):
                continue
            try:
                print("PROBE config attr", name, getattr(config, name))
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        print("PROBE config failed", repr(e))

    print(
        "PROBE agent attrs",
        [n for n in dir(NixlWrapper) if not n.startswith("_")],
    )
    for name in (
        "transfer",
        "make_prepped_xfer",
        "initialize_xfer",
        "check_xfer_state",
        "get_new_notifs",
        "get_xfer_telemetry",
    ):
        method = getattr(NixlWrapper, name, None)
        if method is None:
            print("PROBE missing", name)
            continue
        _show(name, method)

    import nixl

    root = pathlib.Path(nixl.__file__).parent
    print(
        "PROBE nixl root",
        root,
        "version",
        getattr(nixl, "__version__", None),
    )
    pattern = re.compile(
        r"stream|progress_thread|callback|cuda_stream|notify|wait", re.I
    )
    hits = 0
    for path in sorted(root.rglob("*.py")):
        try:
            text = path.read_text(errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits += 1
                if hits <= 120:
                    print(f"HIT {path.name}:{number}: {line.strip()[:180]}")
    print("PROBE hits", hits)
