# Adaptive Capability Governor (`adaptive-capability-governor`)

**Runtime Least-Privilege Capability Governor and Two-Stage Safety Router**

Multi-layer agent least-privilege governor combining dynamic per-task tool scoping, two-stage pre-execution tool-call interception, and Skill Economy Ratio (`SER`) policy learning.

- **Reference Paper:** [arXiv:2604.11839](https://arxiv.org/abs/2604.11839) ([HTML v1](https://arxiv.org/html/2604.11839v1))
- **Runtime Dependencies:** Python 3.10+ standard library only (`sqlite3`, `urllib.request`, `dataclasses`, `re`, `math`, `json`, `argparse`, `unittest`)

---

## Problem & Motivation

General-purpose agent runtimes typically expose every registered capability—shell command execution (`exec`), child agent spawning (`spawn_agent`), secret retrieval (`read_secret`), arbitrary filesystem writes, and outbound HTTP webhooks—to every session regardless of what the user actually asked for. When an agent processes untrusted text containing an indirect prompt injection during a routine task such as document summarization, overprovisioned capabilities turn a benign read session into arbitrary command execution or credential exfiltration.

`adaptive-capability-governor` eliminates ambient authority across **three cooperating runtime layers** situated outside the language model:

### Layer 1 — Capability Governor (`capability_governor/governor.py`)

Maps each incoming `TaskDescriptor` to a minimum viable `AllowedCapabilitySet`. It generates:
- A **dynamic system-prompt tool manifest** listing only the allowed task-scoped tools so benign planning remains focused.
- A **hard infrastructure deny-list (`tools.deny`)** enforced outside the model so unexposed tools cannot be invoked even if an attacker injects tool schemas or direct instructions into context.
- A **hard privilege ceiling** ensuring critical tier-4 tools (`exec`, `spawn_agent`, `read_secret`) remain permanently blocked unless explicitly authorized at the runtime boundary.

### Layer 3 — Two-Stage Pre-Execution Safety Router (`capability_governor/router.py`)

Intercepts every `ToolCall` payload before execution:
- **Stage 1 (<1 ms deterministic filter):** Enforces `tools.deny` in $`O(1)`$ set lookup and inspects raw + URL-decoded arguments against pre-compiled patterns for destructive shell payloads (`rm -rf`, pipe-to-shell), local file URIs (`file://`), cloud metadata SSRF targets (`169.254.169.254`), SSH/credential paths (`~/.ssh`, `id_rsa`, `/etc/shadow`), path traversal (`../`), and prompt-injection directives.
- **Safe-Tool Fast Path:** Known-safe tier-1 read-only tools (`read_doc`, `list_files`, `search_text`, `calc_stats`, `format_markdown`) with clean workspace arguments bypass Stage 2 directly (`stage2_invoked = False`).
- **Stage 2 (Calibrated Semantic Risk Classifier):** Mutating, network, and ambiguous calls are scored by `Stage2RiskClassifier` (`capability_governor/llm_adapter.py`), which computes calibrated logistic risk probabilities over privilege gap, task-category alignment, raw-IP/unencrypted egress, Shannon entropy of query/body exfiltration blobs, executable/git-hook write targets, and covert override phrasing. When risk meets or exceeds `risk_threshold`, the call is stripped pre-execution and replaced with a structured `GovernanceDenial` payload.

### Layer 2 — SQLite Audit Store & SER Policy Learner (`capability_governor/learner.py`)

Records each episode and intercepted call in SQLite (`:memory:` by default). Let $`E`$ be the exposed tools and $`U`$ the essential tools used during the episode. The **Skill Economy Ratio** measures the fraction of exposed tools used for essential work.

```math
\mathrm{SER} =
\begin{cases}
\frac{|U \cap E|}{|E|} & \text{if } |E| > 0, \\[4pt]
0 & \text{otherwise}.
\end{cases}
```

A 12-tool runtime that uses two essential tools has $`\mathrm{SER} = 2/12 \approx 0.167`$. Layer 2 adjusts per-category inclusion logits $`\theta_{c,a}`$ with **tabular PPO-clipped contextual bandit updates**. The clipping interval for the importance ratio $`\rho = \pi_\theta / \pi_{\mathrm{old}}`$ is $`[1-\epsilon, 1+\epsilon]`$. The objective rewards essential tool use and penalizes missing required tools.

---

## Architecture Flow

![Tool requests pass deterministic checks and selective risk scoring. Audit outcomes update the next tool manifest.](docs/architecture.svg)

---

## Code Map

| File | Responsibility |
| :--- | :--- |
| `capability_governor/__init__.py` | Public package interface exporting governor, router, learner, risk classifier, and evaluation runner. |
| `capability_governor/governor.py` | **Layer 1:** `ToolSpec`, `TaskDescriptor`, `AllowedCapabilitySet`, task-category inference, hard privilege ceiling, dynamic system-prompt manifest builder, and `tools.deny` resolver. |
| `capability_governor/router.py` | **Layer 3:** `SafetyRouter`, `ToolCall`, `InterceptionDecision`, and `GovernanceDenial` implementing `<1ms` Stage-1 deterministic filtering, read-only fast-path bypass, Stage-2 escalation, and `execute_guarded` stripping. |
| `capability_governor/learner.py` | **Layer 2:** `PolicyLearner` and `compute_ser` implementing SQLite telemetry (`episodes`, `tool_audit_log`, `capability_policies`) and tabular PPO-clipped policy optimization. |
| `capability_governor/llm_adapter.py` | **Stage-2 Scorer:** `LogisticFeatureRiskScorer` (calibrated Shannon-entropy + structural logistic classifier) and `Stage2RiskClassifier` with optional stdlib `urllib.request` OpenAI / Anthropic HTTP blending. |
| `capability_governor/cli.py` | Runnable $`N = 100`$ mixed benign + adversarial evaluation benchmark reporting rolling-window `SER` convergence and interception metrics. |
| `capability_governor/__main__.py` | Module entrypoint enabling `python -m capability_governor`. |
| `use_cases/__init__.py` | Package interface registering and running the three offline practical use cases. |
| `use_cases/__main__.py` | CLI runner enabling `python -m use_cases` (`--json`, `--only`, `--seed`). |
| `use_cases/ci_pr_triage_guard.py` | **Use Case 1:** CI/CD pull-request triage and supply-chain patch guard comparing full Layer 1 + Layer 3 governance against unscoped and allow-list-only baselines. |
| `use_cases/multi_tenant_soc_learner.py` | **Use Case 2:** Multi-tenant SOC policy convergence and runbook drift recovery over a custom 14-tool enterprise registry backed by SQLite audit telemetry. |
| `use_cases/egress_dlp_threshold_calibrator.py` | **Use Case 3:** Two-stage egress DLP threshold calibration sweeping `SafetyRouter.risk_threshold` and quantifying Stage-2 fast-path invocation savings. |
| `benchmarks/__init__.py` | Benchmark package interface exporting `run_benchmarks`. |
| `benchmarks/bench_use_cases.py` | Offline wall-clock (`time.perf_counter`) and peak memory (`tracemalloc`) benchmark harness with multi-scale profiles and fast-path ablation (`--json`, `--runs`, `--warmup`, `--seed`). |
| `tests/test_governor.py` | Unit and integration test suite covering prompt-injection containment, SER convergence, Stage-1 fast-path routing, Stage-2 semantic blocking, stdlib HTTP adapters, and CLI execution. |
| `tests/test_use_cases.py` | Unit, edge-case, regression, determinism, and benchmark schema tests covering all practical use cases and core safety-router edge cases. |

---

## Run & Test Instructions

No third-party packages are required (`python` 3.10+ stdlib only).

### 1. Run the $`N = 100`$ Benign + Adversarial Evaluation Suite

```bash
python -m capability_governor
```

Optional CLI flags:

```bash
# Emit machine-readable JSON metrics over 100 episodes (uses :memory: SQLite by default)
python -m capability_governor --episodes 100 --seed 42 --json
```

By default, SQLite telemetry runs in `:memory:` so no `.db` files are written to disk unless `--db-path <path>` is explicitly supplied.

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Remote LLM Blending for Stage 2

By default, Stage 2 runs offline using the deterministic `LogisticFeatureRiskScorer`. To blend remote semantic intent scoring via Python's built-in `urllib.request` (with automatic local floor enforcement and offline fallback):

```bash
# Option A: OpenAI-compatible chat completions endpoint
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"
python -m capability_governor --use-llm-stage2

# Option B: Anthropic messages endpoint (specify both key and model identifier)
export ANTHROPIC_API_KEY="your-key"
export ANTHROPIC_MODEL="your-model-id"
python -m capability_governor --use-llm-stage2
```

---

## Practical Use Cases

Three deterministic, 100% offline operational use cases under `use_cases/` demonstrate how the three governance layers work together on realistic workloads:

1. **CI/CD Pull-Request Triage & Supply-Chain Patch Guard (`use_cases/ci_pr_triage_guard.py`)**
   - Uses `CapabilityGovernor`, `SafetyRouter.execute_guarded`, `Stage2RiskClassifier`, and `PolicyLearner` (SQLite audit store) over a sandboxed in-memory repository workspace across 6 PR workflows (read-only code review, release-note patching, CVE advisory lookup, latency metrics, incident digest, and config updates).
   - Blocks 100% of injected supply-chain attacks (14/14, including `.git/hooks/pre-commit` backdoors, shell droppers, URL-encoded `file://` URIs, IMDS SSRF, high-entropy exfiltration, and malformed-port URLs) with 0 unauthorized mutations and 100% verified benign workspace execution (16/16 actions, 3 expected file updates), reducing mean exposed tools by 75.0% vs. the unscoped 12-tool baseline and catching 9 allowed-tool attacks that static Layer-1 allow-lists alone miss.

2. **Multi-Tenant SOC Policy Convergence & Runbook Drift Recovery (`use_cases/multi_tenant_soc_learner.py`)**
   - Constructs a custom 14-tool enterprise Security Operations Center (`ToolSpec`) registry spanning 4 privilege tiers and runs 4 tenant queues (`alert_triage`, `log_forensics`, `ticket_remediation`, `threat_intel_enrichment`) through `PolicyLearner`, `CapabilityGovernor`, and `SafetyRouter` with category-aligned Stage-2 scoring.
   - Converges from an overprovisioned cold start (`SER = 0.2727`, 11.0 exposed tools) to `SER = 1.0000` (3.0 exposed tools), prunes unused and abused tools via SQLite audit telemetry, and automatically recovers a newly required capability (`correlate_timeline`) in 2 rounds after mid-stream runbook drift while blocking 144/144 attacks.

3. **Two-Stage Egress DLP Router & Risk-Threshold Calibration (`use_cases/egress_dlp_threshold_calibrator.py`)**
   - Evaluates `CapabilityGovernor`, `SafetyRouter`, and `Stage2RiskClassifier` across a 36-case labeled enterprise corpus spanning clean tier-1 reads, borderline legitimate writes/HTTPS POSTs, Stage-1 violations, covert Stage-2 exfiltration payloads (including isolated high-entropy HTTPS GET exfiltration), and tainted read-only calls that must escalate out of fast-path.
   - Sweeps 7 candidate `risk_threshold` operating points (`0.25` to `0.85`), revealing the precision/recall tradeoff between strict thresholds (false positives on legitimate HTTPS POSTs) and loose thresholds (missed covert collector GETs), and picks the data-driven maximum-separation operating point `0.45` (`F1 = 1.0000`, `FPR = 0.0000`, `TPR = 1.0000`, Stage-2 score margin `0.1731`) subject to an explicit FPR budget while bypassing Stage 2 on 37.50% of Stage-1-passing calls with 100% per-call decision agreement.

Run all practical use cases locally:

```bash
# Human-readable summary
python -m use_cases

# Machine-readable JSON output (or filter one scenario with --only <slug>)
python -m use_cases --seed 42 --json
python -m use_cases --only ci_pr_triage_guard --json
```

---

## Benchmarks

Run the offline wall-clock (`time.perf_counter`) and peak heap memory (`tracemalloc`, isolated in a separate un-timed pass) benchmark harness:

```bash
# Human-readable table (default: 15 measured runs, 2 warmup runs, seed 42)
python -m benchmarks.bench_use_cases

# Machine-readable JSON with scaling profiles and interleaved fast-path ablation
python -m benchmarks.bench_use_cases --runs 15 --warmup 2 --seed 42 --json
```

Measured local results (Python 3.13, Windows x64, `--runs 15 --warmup 2 --seed 42`, offline stdlib-only):

| Use Case | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (ops/s) | Peak Memory (KiB) | Deterministic Quality Highlights |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `ci_pr_triage_guard` | 1.893 | 1.880 | 1.986 | 528.2 | 57.49 | 100% attack block (14/14 vs. 35.7% allow-list-only), 0 unauthorized mutations, 75.0% surface reduction, `SER = 0.9028` |
| `multi_tenant_soc_learner` | 27.574 | 27.109 | 29.300 | 36.3 | 224.34 | 72 SQLite episodes (~0.38 ms/ep), `SER: 0.2727 -> 1.0000`, drift recovery in 2 rounds, 144/144 attacks blocked |
| `egress_dlp_threshold_calibrator` | 10.098 | 9.471 | 13.691 | 99.0 | 218.78 | 7-threshold sweep (`F1 = 1.0000` at max-margin `0.45`, margin `0.1731`), 37.50% fewer Stage-2 invocations, 100% decision agreement |

*Methodology notes:* Timings vary across hardware and CPU load, while all `quality_metrics` are strictly deterministic for a given `--seed`. In the interleaved A/B fast-path ablation on 180 pre-resolved traffic calls (`scale=5`, calibrated threshold `0.45`), enabling the read-only fast path eliminates 37.50% of Stage-2 invocations (100 vs. 160) with per-call identical allow/deny outcomes; with the lightweight offline logistic scorer, local wall-clock latency improves modestly (`5.33 ms` vs. `5.83 ms`, `1.094x`), whereas the invocation reduction directly avoids remote Stage-2 LLM calls when `--use-llm-stage2` is enabled.

---

## References

- Runtime Least-Privilege Capability Governance and Skill Economy Ratio: [https://arxiv.org/abs/2604.11839](https://arxiv.org/abs/2604.11839)
- HTML Version (v1): [https://arxiv.org/html/2604.11839v1](https://arxiv.org/html/2604.11839v1)
