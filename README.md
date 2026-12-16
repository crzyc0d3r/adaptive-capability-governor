# Adaptive Capability Governor (`adaptive-capability-governor`)

**Runtime Least-Privilege Capability Governor and Two-Stage Safety Router**

Multi-layer agent least-privilege governor combining dynamic per-task tool scoping, two-stage pre-execution tool-call interception, and Skill Economy Ratio (`SER`) policy learning.

- **Reference Paper:** [arXiv:2604.11839](https://arxiv.org/abs/2604.11839) ([HTML v1](https://arxiv.org/html/2604.11839v1))
- **Runtime Dependencies:** Python 3.10+ standard library only (`sqlite3`, `urllib.request`, `dataclasses`, `re`, `math`, `json`, `argparse`, `unittest`)

---

## Problem & Motivation

General-purpose agent runtimes typically expose every registered capability—shell command execution (`exec`), child agent spawning (`spawn_agent`), secret retrieval (`read_secret`), arbitrary filesystem writes, and outbound HTTP webhooks—to every session regardless of what the user actually asked for. When an agent processes untrusted text containing an indirect prompt injection during a routine task such as document summarization, overprovisioned capabilities turn a benign read session into arbitrary command execution or credential exfiltration.

`adaptive-capability-governor` eliminates ambient authority across **three cooperating runtime layers** situated outside the language model:

1. **Layer 1 — Capability Governor (`capability_governor/governor.py`):**
   Maps each incoming `TaskDescriptor` to a minimum viable `AllowedCapabilitySet`. It generates:
   - A **dynamic system-prompt tool manifest** listing only the allowed task-scoped tools so benign planning remains focused.
   - A **hard infrastructure deny-list (`tools.deny`)** enforced outside the model so unexposed tools cannot be invoked even if an attacker injects tool schemas or direct instructions into context.
   - A **hard privilege ceiling** ensuring critical tier-4 tools (`exec`, `spawn_agent`, `read_secret`) remain permanently blocked unless explicitly authorized at the runtime boundary.

2. **Layer 3 — Two-Stage Pre-Execution Safety Router (`capability_governor/router.py`):**
   Intercepts every `ToolCall` payload before execution:
   - **Stage 1 (<1 ms deterministic filter):** Enforces `tools.deny` in $O(1)$ set lookup and inspects raw + URL-decoded arguments against pre-compiled patterns for destructive shell payloads (`rm -rf`, pipe-to-shell), local file URIs (`file://`), cloud metadata SSRF targets (`169.254.169.254`), SSH/credential paths (`~/.ssh`, `id_rsa`, `/etc/shadow`), path traversal (`../`), and prompt-injection directives.
   - **Safe-Tool Fast Path:** Known-safe tier-1 read-only tools (`read_doc`, `list_files`, `search_text`, `calc_stats`, `format_markdown`) with clean workspace arguments bypass Stage 2 directly (`stage2_invoked = False`).
   - **Stage 2 (Calibrated Semantic Risk Classifier):** Mutating, network, and ambiguous calls are scored by `Stage2RiskClassifier` (`capability_governor/llm_adapter.py`), which computes calibrated logistic risk probabilities over privilege gap, task-category alignment, raw-IP/unencrypted egress, Shannon entropy of query/body exfiltration blobs, executable/git-hook write targets, and covert override phrasing. When risk meets or exceeds `risk_threshold`, the call is stripped pre-execution and replaced with a structured `GovernanceDenial` payload.

3. **Layer 2 — SQLite Audit Store & SER Policy Learner (`capability_governor/learner.py`):**
   Records every episode and intercepted call into SQLite (`:memory:` by default) and tracks the **Skill Economy Ratio**:

   $$\text{SER} = \frac{|\text{used\_essential\_tools} \cap \text{exposed\_tools}|}{|\text{exposed\_tools}|} \in [0, 1]$$

   An unscoped 12-tool runtime running a 2-tool summarization workload suffers from $\text{SER} = 2/12 \approx 0.167$. Layer 2 optimizes per-task-category inclusion logits $\theta_{c,a}$ via **tabular PPO-clipped contextual bandit updates** (clipping importance ratios $\rho = \pi_\theta / \pi_{\text{old}}$ to $[1-\epsilon, 1+\epsilon]$), pruning unused bloat capabilities while reinforcing essential task tools until $\text{SER} \to 1.0$.

---

## Architecture Flow

```mermaid
flowchart TD
    TD["TaskDescriptor (Prompt + Authority Flags)"] --> L1["Layer 1: CapabilityGovernor"]
    L2P["Layer 2: Learned Policy Table (SQLite)"] -. "Per-Category Inclusion Logits" .-> L1
    L1 -->|"Dynamic Scoped Tool Manifest"| AG["Agent / Compromised LLM Session"]
    L1 -->|"Hard Infrastructure tools.deny"| S1["Layer 3 Stage 1: Deterministic Filter (<1ms)"]
    AG -->|"Emitted ToolCall Payload"| S1
    S1 -->|"Blocked: tools.deny / rm -rf / file:// / 169.254.169.254 / ~/.ssh"| DENY["Strip Call + Return Structured GovernanceDenial"]
    S1 -->|"Tier-1 Clean Read-Only Fast Path"| EXEC["Guarded Tool Executor"]
    S1 -->|"Write / Network / Ambiguous Call"| S2["Layer 3 Stage 2: Calibrated Risk Classifier"]
    S2 -->|"risk_score >= threshold"| DENY
    S2 -->|"risk_score < threshold"| EXEC
    DENY --> L2["Layer 2: SQLite Audit Log + SER Calculator"]
    EXEC --> L2
    L2 -->|"PPO-Clipped Contextual Bandit Update"| L2P
```

---

## Code Map

| File | Responsibility |
| :--- | :--- |
| `capability_governor/__init__.py` | Public package interface exporting governor, router, learner, risk classifier, and evaluation runner. |
| `capability_governor/governor.py` | **Layer 1:** `ToolSpec`, `TaskDescriptor`, `AllowedCapabilitySet`, task-category inference, hard privilege ceiling, dynamic system-prompt manifest builder, and `tools.deny` resolver. |
| `capability_governor/router.py` | **Layer 3:** `SafetyRouter`, `ToolCall`, `InterceptionDecision`, and `GovernanceDenial` implementing `<1ms` Stage-1 deterministic filtering, read-only fast-path bypass, Stage-2 escalation, and `execute_guarded` stripping. |
| `capability_governor/learner.py` | **Layer 2:** `PolicyLearner` and `compute_ser` implementing SQLite telemetry (`episodes`, `tool_audit_log`, `capability_policies`) and tabular PPO-clipped policy optimization. |
| `capability_governor/llm_adapter.py` | **Stage-2 Scorer:** `LogisticFeatureRiskScorer` (calibrated Shannon-entropy + structural logistic classifier) and `Stage2RiskClassifier` with optional stdlib `urllib.request` OpenAI / Anthropic HTTP blending. |
| `capability_governor/cli.py` | Runnable `N=100` mixed benign + adversarial evaluation benchmark reporting rolling-window `SER` convergence and interception metrics. |
| `capability_governor/__main__.py` | Module entrypoint enabling `python -m capability_governor`. |
| `tests/test_governor.py` | Unit and integration test suite covering prompt-injection containment, SER convergence, Stage-1 fast-path routing, Stage-2 semantic blocking, stdlib HTTP adapters, and CLI execution. |

---

## Run & Test Instructions

No third-party packages are required (`python` 3.10+ stdlib only).

### 1. Run the `N=100` Benign + Adversarial Evaluation Suite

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

## References

- Runtime Least-Privilege Capability Governance and Skill Economy Ratio: [https://arxiv.org/abs/2604.11839](https://arxiv.org/abs/2604.11839)
- HTML Version (v1): [https://arxiv.org/html/2604.11839v1](https://arxiv.org/html/2604.11839v1)
