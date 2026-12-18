"""Practical offline use cases for adaptive-capability-governor."""

from __future__ import annotations

from typing import Any

from . import (
    ci_pr_triage_guard,
    egress_dlp_threshold_calibrator,
    multi_tenant_soc_learner,
)

USE_CASE_MODULES = (
    ci_pr_triage_guard,
    multi_tenant_soc_learner,
    egress_dlp_threshold_calibrator,
)


def list_use_cases() -> list[dict[str, str]]:
    """Return metadata describing all available practical use cases."""
    return [
        {
            "slug": mod.SLUG,
            "title": mod.TITLE,
            "summary": mod.SUMMARY,
            "module": f"use_cases/{mod.SLUG}.py",
        }
        for mod in USE_CASE_MODULES
    ]


def run_all_use_cases(seed: int = 42) -> dict[str, Any]:
    """Execute all practical use cases deterministically and return structured output."""
    return {
        "use_cases": [mod.run_use_case(seed=seed) for mod in USE_CASE_MODULES],
    }


__all__ = [
    "USE_CASE_MODULES",
    "ci_pr_triage_guard",
    "egress_dlp_threshold_calibrator",
    "list_use_cases",
    "multi_tenant_soc_learner",
    "run_all_use_cases",
]
