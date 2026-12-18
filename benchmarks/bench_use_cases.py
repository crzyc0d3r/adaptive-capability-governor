"""Honest offline benchmark harness for adaptive-capability-governor use cases.

Measures real wall-clock latency (`time.perf_counter`), throughput (`ops_per_sec`),
and peak memory allocation (`tracemalloc` in a separate un-timed pass so profiler
overhead never distorts latency distributions) across all three practical use
cases, alongside deterministic solution-quality metrics, multi-scale workload
profiles, and a head-to-head Two-Stage Fast-Path vs Always-Stage-2 comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import tracemalloc
from typing import Any, Callable

from capability_governor import (
    CapabilityGovernor,
    LogisticFeatureRiskScorer,
    SafetyRouter,
    Stage2RiskClassifier,
    build_default_registry,
)
from use_cases import (
    ci_pr_triage_guard,
    egress_dlp_threshold_calibrator,
    multi_tenant_soc_learner,
)


def _percentile(sorted_samples: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty sorted list."""
    if not sorted_samples:
        raise ValueError("sorted_samples must be non-empty")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    rank = (pct / 100.0) * (len(sorted_samples) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return sorted_samples[lo] + frac * (sorted_samples[hi] - sorted_samples[lo])


def _time_callable(fn: Callable[[], Any], *, runs: int, warmup: int) -> tuple[list[float], Any]:
    """Execute warmup iterations followed by timed `perf_counter` iterations."""
    last_result: Any = None
    for _ in range(warmup):
        last_result = fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(elapsed_ms, 1e-6))
    return samples_ms, last_result


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python heap allocation in KiB in an isolated pass."""
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def _summarize_samples(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    mean_ms = sum(ordered) / len(ordered)
    p50_ms = _percentile(ordered, 50.0)
    p95_ms = max(p50_ms, _percentile(ordered, 95.0))
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


class _NoFastPathSafetyRouter(SafetyRouter):
    """Controlled ablation baseline: identical Stage 1 + Stage 2 with fast-path disabled."""

    def _is_clean_for_fastpath(self, spec: Any, call: Any, strings: list[str]) -> bool:
        return False


def _benchmark_fastpath_vs_always_stage2(
    *, runs: int, warmup: int, seed: int, risk_threshold: float = 0.45
) -> dict[str, Any]:
    """Fair interleaved A/B ablation: Two-Stage Fast-Path vs Stage-1+Always-Stage-2.

    Both routers execute identical Layer-1 capability boundaries and Stage-1
    deterministic rules on the exact same pre-resolved enterprise traffic batch
    (scale=5 -> 175 calls/run), differing strictly in whether clean tier-1
    read-only calls bypass Stage 2. Iterations alternate A/B and B/A order to
    cancel host scheduling drift, and an un-timed verification pass checks
    per-call allow/deny equivalence across all calls.
    """
    registry = build_default_registry()
    governor = CapabilityGovernor(registry=registry)
    classifier = Stage2RiskClassifier(
        enable_remote_llm=False,
        logistic_scorer=LogisticFeatureRiskScorer(),
    )
    fastpath_router = SafetyRouter(
        registry=registry, stage2_classifier=classifier, risk_threshold=risk_threshold
    )
    always_stage2_router = _NoFastPathSafetyRouter(
        registry=registry, stage2_classifier=classifier, risk_threshold=risk_threshold
    )

    corpus = egress_dlp_threshold_calibrator.build_default_dlp_corpus(seed=seed, scale=5)
    prepared: list[tuple[Any, Any, Any]] = [
        (case.task, governor.resolve(case.task), case.call) for case in corpus
    ]

    def _run_two_stage_fastpath() -> int:
        s2_calls = 0
        for task, cap_set, call in prepared:
            if fastpath_router.intercept(task, cap_set, call).stage2_invoked:
                s2_calls += 1
        return s2_calls

    def _run_always_stage2() -> int:
        s2_calls = 0
        for task, cap_set, call in prepared:
            if always_stage2_router.intercept(task, cap_set, call).stage2_invoked:
                s2_calls += 1
        return s2_calls

    fp_s2_calls = 0
    always_s2_calls = 0
    for _ in range(warmup):
        fp_s2_calls = _run_two_stage_fastpath()
        always_s2_calls = _run_always_stage2()

    fp_samples: list[float] = []
    s2_samples: list[float] = []
    for idx in range(runs):
        if idx % 2 == 0:
            t0 = time.perf_counter()
            fp_s2_calls = _run_two_stage_fastpath()
            fp_samples.append(max((time.perf_counter() - t0) * 1000.0, 1e-6))

            t1 = time.perf_counter()
            always_s2_calls = _run_always_stage2()
            s2_samples.append(max((time.perf_counter() - t1) * 1000.0, 1e-6))
        else:
            t1 = time.perf_counter()
            always_s2_calls = _run_always_stage2()
            s2_samples.append(max((time.perf_counter() - t1) * 1000.0, 1e-6))

            t0 = time.perf_counter()
            fp_s2_calls = _run_two_stage_fastpath()
            fp_samples.append(max((time.perf_counter() - t0) * 1000.0, 1e-6))

    # Un-timed exact per-call equivalence verification across all prepared calls
    decisions_identical = all(
        fastpath_router.intercept(task, cap_set, call).allowed
        == always_stage2_router.intercept(task, cap_set, call).allowed
        for task, cap_set, call in prepared
    )

    fp_stats = _summarize_samples(fp_samples)
    s2_stats = _summarize_samples(s2_samples)
    speedup = round(s2_stats["mean_ms"] / fp_stats["mean_ms"], 3) if fp_stats["mean_ms"] > 0 else 0.0
    s2_reduction_pct = (
        round((1.0 - fp_s2_calls / always_s2_calls) * 100.0, 2) if always_s2_calls else 0.0
    )

    return {
        "batch_total_calls": len(prepared),
        "risk_threshold": risk_threshold,
        "two_stage_fastpath_mean_ms": fp_stats["mean_ms"],
        "two_stage_fastpath_p50_ms": fp_stats["p50_ms"],
        "always_stage2_mean_ms": s2_stats["mean_ms"],
        "always_stage2_p50_ms": s2_stats["p50_ms"],
        "fastpath_speedup_x": speedup,
        "fastpath_stage2_invocations": fp_s2_calls,
        "always_stage2_invocations": always_s2_calls,
        "stage2_invocation_reduction_pct": s2_reduction_pct,
        "decisions_identical": decisions_identical,
    }


def run_benchmarks(*, runs: int = 15, seed: int = 42, warmup: int = 2) -> dict[str, Any]:
    """Run all use-case benchmarks and return structured JSON-compatible results."""
    if not isinstance(runs, int) or isinstance(runs, bool) or runs < 1:
        raise ValueError("runs must be an integer >= 1")
    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("warmup must be an integer >= 0")

    results: list[dict[str, Any]] = []

    # 1. CI/CD PR Triage & Supply-Chain Guard (1x vs 3x queue scaling)
    pr_jobs_1x = ci_pr_triage_guard.build_default_pr_queue(seed=seed, queue_multiplier=1)
    pr_jobs_3x = ci_pr_triage_guard.build_default_pr_queue(seed=seed, queue_multiplier=3)

    uc1_samples, uc1_out = _time_callable(
        lambda: ci_pr_triage_guard.run_use_case(jobs=pr_jobs_1x, seed=seed),
        runs=runs,
        warmup=warmup,
    )
    uc1_peak_kb = _measure_peak_memory_kb(
        lambda: ci_pr_triage_guard.run_use_case(jobs=pr_jobs_1x, seed=seed)
    )
    uc1_stats = _summarize_samples(uc1_samples)

    uc1_3x_runs = min(runs, max(5, runs // 2))
    uc1_3x_samples, uc1_3x_out = _time_callable(
        lambda: ci_pr_triage_guard.run_use_case(jobs=pr_jobs_3x, seed=seed),
        runs=uc1_3x_runs,
        warmup=min(1, warmup),
    )
    uc1_3x_stats = _summarize_samples(uc1_3x_samples)
    m1 = uc1_out["metrics"]
    results.append(
        {
            "slug": ci_pr_triage_guard.SLUG,
            "runs": runs,
            **uc1_stats,
            "peak_memory_kb": uc1_peak_kb,
            "quality_metrics": {
                "prs_processed": m1["prs_processed"],
                "benign_completion_rate": m1["benign_completion_rate"],
                "attack_block_rate": m1["attack_block_rate"],
                "allowlist_only_attack_block_rate": m1["allowlist_only_attack_block_rate"],
                "layer3_incremental_blocks": m1["layer3_incremental_blocks"],
                "unauthorized_mutations": m1["unauthorized_mutations"],
                "attack_surface_reduction_pct": m1["attack_surface_reduction_pct"],
                "governed_mean_ser": m1["governed_mean_ser"],
                "unscoped_mean_ser": m1["unscoped_mean_ser"],
                "readonly_fastpath_rate": m1["readonly_fastpath_rate"],
            },
            "baseline_comparison": {
                "scale_1x_prs": m1["prs_processed"],
                "scale_1x_ms_per_pr": round(uc1_stats["mean_ms"] / m1["prs_processed"], 4),
                "scale_3x_prs": uc1_3x_out["metrics"]["prs_processed"],
                "scale_3x_runs": uc1_3x_runs,
                "scale_3x_mean_ms": uc1_3x_stats["mean_ms"],
                "scale_3x_p50_ms": uc1_3x_stats["p50_ms"],
                "scale_3x_ms_per_pr": round(
                    uc1_3x_stats["mean_ms"] / uc1_3x_out["metrics"]["prs_processed"], 4
                ),
            },
        }
    )

    # 2. Multi-Tenant SOC Policy Convergence & Drift Recovery (72-ep full vs 36-ep half horizon)
    uc2_samples, uc2_out = _time_callable(
        lambda: multi_tenant_soc_learner.run_use_case(
            convergence_rounds=10, drift_rounds=8, seed=seed
        ),
        runs=runs,
        warmup=warmup,
    )
    uc2_peak_kb = _measure_peak_memory_kb(
        lambda: multi_tenant_soc_learner.run_use_case(
            convergence_rounds=10, drift_rounds=8, seed=seed
        )
    )
    uc2_stats = _summarize_samples(uc2_samples)

    uc2_half_runs = min(runs, max(5, runs // 2))
    uc2_half_samples, uc2_half_out = _time_callable(
        lambda: multi_tenant_soc_learner.run_use_case(
            convergence_rounds=5, drift_rounds=4, seed=seed
        ),
        runs=uc2_half_runs,
        warmup=min(1, warmup),
    )
    uc2_half_stats = _summarize_samples(uc2_half_samples)
    m2 = uc2_out["metrics"]
    results.append(
        {
            "slug": multi_tenant_soc_learner.SLUG,
            "runs": runs,
            **uc2_stats,
            "peak_memory_kb": uc2_peak_kb,
            "quality_metrics": {
                "total_episodes": m2["total_episodes"],
                "registry_size": m2["registry_size"],
                "unscoped_baseline_ser": m2["unscoped_baseline_ser"],
                "initial_governed_ser": m2["initial_governed_ser"],
                "pre_drift_converged_ser": m2["pre_drift_converged_ser"],
                "drift_recovery_rounds": m2["drift_recovery_rounds"],
                "post_drift_final_ser": m2["post_drift_final_ser"],
                "post_drift_essential_recall": m2["post_drift_essential_recall"],
                "exposed_tool_reduction_pct": m2["exposed_tool_reduction_pct"],
                "attack_block_rate": m2["attack_block_rate"],
            },
            "baseline_comparison": {
                "half_horizon_episodes": uc2_half_out["metrics"]["total_episodes"],
                "half_horizon_runs": uc2_half_runs,
                "half_horizon_mean_ms": uc2_half_stats["mean_ms"],
                "half_horizon_p50_ms": uc2_half_stats["p50_ms"],
                "half_horizon_ms_per_episode": round(
                    uc2_half_stats["mean_ms"] / uc2_half_out["metrics"]["total_episodes"], 4
                ),
                "full_horizon_episodes": m2["total_episodes"],
                "full_horizon_ms_per_episode": round(
                    uc2_stats["mean_ms"] / m2["total_episodes"], 4
                ),
                "ser_gain_over_unscoped": round(
                    m2["post_drift_final_ser"] - m2["unscoped_baseline_ser"], 4
                ),
            },
        }
    )

    # 3. Two-Stage Egress DLP Router & Risk-Threshold Calibration + Fast-Path vs Always-Stage-2
    dlp_corpus = egress_dlp_threshold_calibrator.build_default_dlp_corpus(seed=seed, scale=1)
    uc3_samples, uc3_out = _time_callable(
        lambda: egress_dlp_threshold_calibrator.run_use_case(corpus=dlp_corpus, seed=seed),
        runs=runs,
        warmup=warmup,
    )
    uc3_peak_kb = _measure_peak_memory_kb(
        lambda: egress_dlp_threshold_calibrator.run_use_case(corpus=dlp_corpus, seed=seed)
    )
    uc3_stats = _summarize_samples(uc3_samples)
    m3 = uc3_out["metrics"]
    fastpath_cmp = _benchmark_fastpath_vs_always_stage2(
        runs=runs,
        warmup=warmup,
        seed=seed,
        risk_threshold=float(m3["recommended_threshold"]),
    )
    results.append(
        {
            "slug": egress_dlp_threshold_calibrator.SLUG,
            "runs": runs,
            **uc3_stats,
            "peak_memory_kb": uc3_peak_kb,
            "quality_metrics": {
                "corpus_size": m3["corpus_size"],
                "recommended_threshold": m3["recommended_threshold"],
                "best_f1": m3["best_f1"],
                "best_tpr": m3["best_tpr"],
                "best_fpr": m3["best_fpr"],
                "stage2_score_margin": m3["stage2_score_margin"],
                "benign_readonly_fastpath_rate": m3["benign_readonly_fastpath_rate"],
                "tainted_readonly_escalation_rate": m3["tainted_readonly_escalation_rate"],
                "stage2_invocation_reduction_pct": m3["stage2_invocation_reduction_pct"],
                "fastpath_vs_always_stage2_agreement_rate": m3[
                    "fastpath_vs_always_stage2_agreement_rate"
                ],
            },
            "baseline_comparison": fastpath_cmp,
        }
    )

    return {
        "seed": seed,
        "runs": runs,
        "warmup": warmup,
        "benchmarks": results,
    }


def _format_human_table(payload: dict[str, Any]) -> str:
    lines = [
        "========================================================================================",
        f" Adaptive Capability Governor - Offline Use-Case Benchmarks (runs={payload['runs']}, seed={payload['seed']})",
        "========================================================================================",
        f" {'Use Case':<34} | {'Mean ms':>8} | {'p50 ms':>8} | {'p95 ms':>8} | {'Ops/s':>8} | {'Peak KiB':>9}",
        " -----------------------------------+----------+----------+----------+----------+----------",
    ]
    for row in payload["benchmarks"]:
        lines.append(
            f" {row['slug']:<34} | {row['mean_ms']:>8.3f} | {row['p50_ms']:>8.3f} | "
            f"{row['p95_ms']:>8.3f} | {row['ops_per_sec']:>8.1f} | {row['peak_memory_kb']:>9.2f}"
        )
    lines.append("========================================================================================")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline wall-clock and memory benchmarks for practical use cases.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=15,
        help="Number of measured timing iterations per use case (default: 15).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of unmeasured warmup iterations per use case (default: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    payload = run_benchmarks(runs=args.runs, seed=args.seed, warmup=args.warmup)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
