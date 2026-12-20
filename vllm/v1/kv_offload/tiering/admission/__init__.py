# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission policies for tiered KV transfers.

Each policy module owns its config key and parsing; the factory dispatches on
that key, so callers name only the decision they need.
"""
