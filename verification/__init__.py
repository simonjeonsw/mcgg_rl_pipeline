"""Parameterized, domain-modular verification package for MCGG RL Pipeline."""

from __future__ import annotations

from verification.registry import (
    DEFAULT_REGISTRY,
    SuiteRegistry,
    SuiteSpec,
    register_suite,
    resolve_worker_count,
)

__all__ = [
    "DEFAULT_REGISTRY",
    "SuiteRegistry",
    "SuiteSpec",
    "register_suite",
    "resolve_worker_count",
]
