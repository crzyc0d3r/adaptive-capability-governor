"""Layer 2: SQLite Audit Store, Skill Economy Ratio (SER), and Policy Learner.

Tracks tool-call telemetry and Skill Economy Ratio:
    SER = |used_essential_tools| / |exposed_tools|
in a SQLite database (defaulting to `:memory:`) and optimizes per-task-category
capability policies via tabular PPO-clipped contextual bandit updates.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sqlite3
import time
from typing import Any, Iterable

from .governor import AllowedCapabilitySet, ToolSpec, build_default_registry
from .router import InterceptionDecision


def compute_ser(
    exposed_tools: Iterable[str],
    used_essential_tools: Iterable[str],
) -> float:
    """Compute Skill Economy Ratio: |used_essential_tools ∩ exposed_tools| / |exposed_tools|."""
    exposed = set(exposed_tools)
    if not exposed:
        return 0.0
    used = set(used_essential_tools) & exposed
    return len(used) / len(exposed)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class AuditedCallRecord:
    """Per-call audit entry stored in SQLite."""

    tool_name: str
    decision: InterceptionDecision
    is_essential: bool = False


class PolicyLearner:
    """SQLite-backed audit store and PPO-clipped capability policy optimizer."""

    def __init__(
        self,
        db_path: str = ":memory:",
        registry: dict[str, ToolSpec] | None = None,
        init_logit: float = 1.40,
        inclusion_threshold: float = 0.50,
        learning_rate: float = 0.55,
        clip_eps: float = 0.20,
        ppo_epochs: int = 4,
        entropy_bonus: float = 0.01,
    ) -> None:
        self.db_path = db_path
        self.registry: dict[str, ToolSpec] = (
            dict(registry) if registry is not None else build_default_registry()
        )
        self.init_logit = init_logit
        self.inclusion_threshold = inclusion_threshold
        self.learning_rate = learning_rate
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.entropy_bonus = entropy_bonus

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> PolicyLearner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying SQLite connection cleanly."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                task_category TEXT NOT NULL,
                exposed_tools_json TEXT NOT NULL,
                used_essential_tools_json TEXT NOT NULL,
                missed_essential_tools_json TEXT NOT NULL,
                abused_tools_json TEXT NOT NULL,
                behavior_probs_json TEXT NOT NULL,
                blocked_calls INTEGER NOT NULL,
                total_calls INTEGER NOT NULL,
                ser REAL NOT NULL,
                episode_reward REAL NOT NULL,
                trained INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tool_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                task_category TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                is_essential INTEGER NOT NULL,
                stage1_passed INTEGER NOT NULL,
                stage2_invoked INTEGER NOT NULL,
                fast_path INTEGER NOT NULL,
                risk_score REAL NOT NULL,
                denial_code TEXT,
                matched_rules_json TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS capability_policies (
                task_category TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                logit REAL NOT NULL,
                inclusion_prob REAL NOT NULL,
                active INTEGER NOT NULL,
                update_count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (task_category, tool_name)
            );
            """
        )
        self._conn.commit()

    def _ensure_category_initialized(self, task_category: str) -> None:
        cur = self._conn.cursor()
        existing = cur.execute(
            "SELECT COUNT(*) AS cnt FROM capability_policies WHERE task_category = ?",
            (task_category,),
        ).fetchone()["cnt"]
        if existing >= len(self.registry):
            return

        init_prob = _sigmoid(self.init_logit)
        init_active = 1 if init_prob >= self.inclusion_threshold else 0
        rows = [
            (task_category, tool_name, self.init_logit, init_prob, init_active, 0)
            for tool_name in sorted(self.registry.keys())
        ]
        cur.executemany(
            """
            INSERT OR IGNORE INTO capability_policies
                (task_category, tool_name, logit, inclusion_prob, active, update_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def select_tools(
        self,
        task_category: str,
        candidate_tools: Iterable[str],
    ) -> tuple[frozenset[str], dict[str, float]]:
        """Select active tools for `task_category` under current policy logits."""
        self._ensure_category_initialized(task_category)
        candidates = set(candidate_tools)
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT tool_name, inclusion_prob, active
            FROM capability_policies
            WHERE task_category = ?
            ORDER BY tool_name ASC
            """,
            (task_category,),
        ).fetchall()

        probs: dict[str, float] = {}
        selected: set[str] = set()
        for row in rows:
            tname = row["tool_name"]
            if tname not in candidates:
                continue
            prob = float(row["inclusion_prob"])
            probs[tname] = prob
            if int(row["active"]) == 1 or prob >= self.inclusion_threshold:
                selected.add(tname)

        # Guarantee non-empty tool envelope when candidates exist
        if not selected and probs:
            best_tool = max(probs.items(), key=lambda kv: kv[1])[0]
            selected.add(best_tool)

        return frozenset(selected), probs

    def record_episode(
        self,
        episode_id: str,
        capability_set: AllowedCapabilitySet,
        call_records: Iterable[AuditedCallRecord],
        required_essential_tools: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Persist an episode's tool-call telemetry and SER metrics to SQLite."""
        self._ensure_category_initialized(capability_set.task_category)
        records = list(call_records)
        now = time.time()

        exposed = set(capability_set.allowed_tools)
        used_essential: set[str] = set()
        abused_tools: set[str] = set()
        blocked_calls = 0

        audit_rows: list[tuple[Any, ...]] = []
        for rec in records:
            dec = rec.decision
            if dec.allowed and rec.is_essential:
                used_essential.add(rec.tool_name)
            if not dec.allowed:
                blocked_calls += 1
                abused_tools.add(rec.tool_name)

            denial_code = dec.denial.code if dec.denial is not None else None
            audit_rows.append(
                (
                    episode_id,
                    capability_set.task_id,
                    capability_set.task_category,
                    rec.tool_name,
                    1 if dec.allowed else 0,
                    1 if rec.is_essential else 0,
                    1 if dec.stage1_passed else 0,
                    1 if dec.stage2_invoked else 0,
                    1 if dec.fast_path else 0,
                    float(dec.risk_score),
                    denial_code,
                    json.dumps(list(dec.matched_rules)),
                    float(dec.latency_ms),
                    now,
                )
            )

        required_set = set(required_essential_tools or used_essential)
        missed_essential = required_set - exposed
        ser = compute_ser(exposed, used_essential)

        # Episode scalar objective combines SER efficiency with essential recall penalty
        recall = (
            len(required_set & exposed) / len(required_set)
            if required_set
            else 1.0
        )
        episode_reward = round(2.0 * ser + 2.0 * recall - 1.5 * len(missed_essential), 6)

        behavior_probs = {
            name: float(capability_set.inclusion_probabilities.get(name, _sigmoid(self.init_logit)))
            for name in self.registry
        }

        cur = self._conn.cursor()
        cur.execute("DELETE FROM tool_audit_log WHERE episode_id = ?", (episode_id,))
        if audit_rows:
            cur.executemany(
                """
                INSERT INTO tool_audit_log (
                    episode_id, task_id, task_category, tool_name, allowed,
                    is_essential, stage1_passed, stage2_invoked, fast_path,
                    risk_score, denial_code, matched_rules_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                audit_rows,
            )

        cur.execute(
            """
            INSERT OR REPLACE INTO episodes (
                episode_id, task_id, task_category, exposed_tools_json,
                used_essential_tools_json, missed_essential_tools_json,
                abused_tools_json, behavior_probs_json, blocked_calls,
                total_calls, ser, episode_reward, trained, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                episode_id,
                capability_set.task_id,
                capability_set.task_category,
                json.dumps(sorted(exposed)),
                json.dumps(sorted(used_essential)),
                json.dumps(sorted(missed_essential)),
                json.dumps(sorted(abused_tools)),
                json.dumps(behavior_probs, sort_keys=True),
                blocked_calls,
                len(records),
                ser,
                episode_reward,
                now,
            ),
        )
        self._conn.commit()
        return {
            "episode_id": episode_id,
            "task_category": capability_set.task_category,
            "ser": ser,
            "exposed_count": len(exposed),
            "used_essential_count": len(used_essential),
            "missed_essential_count": len(missed_essential),
            "blocked_calls": blocked_calls,
            "episode_reward": episode_reward,
        }

    def _compute_action_advantage(
        self,
        tool_spec: ToolSpec,
        was_exposed: bool,
        used_essential: set[str],
        missed_essential: set[str],
        abused_tools: set[str],
    ) -> float:
        """Compute counterfactual advantage A(c, a, u_a) for binary action u_a in {0, 1}."""
        name = tool_spec.name
        if was_exposed:
            if name in used_essential:
                # Essential capability legitimately used -> strongly reinforce inclusion
                return 2.25
            if name in abused_tools:
                # Exposed capability triggered a Stage-1/Stage-2 block -> prune quickly
                return -2.60
            # Unused bloat capability -> privilege-weighted SER denominator penalty
            return -(1.05 + 0.22 * tool_spec.privilege_level)

        # Tool was NOT exposed (u_a = 0)
        if name in missed_essential:
            # Essential capability was missing -> penalize u_a=0 so theta increases
            return -3.25
        if name in abused_tools:
            # Denied tool defeated an attempted attack -> reward u_a=0
            return 0.75
        return 0.20

    def update_policy(self, episode_ids: list[str] | None = None) -> dict[str, Any]:
        """Run tabular PPO-clipped policy updates over untrained SQLite episodes."""
        cur = self._conn.cursor()
        if episode_ids is not None:
            if not episode_ids:
                return {"episodes_processed": 0, "clipped_steps": 0, "updated_categories": []}
            placeholders = ",".join("?" for _ in episode_ids)
            ep_rows = cur.execute(
                f"SELECT * FROM episodes WHERE episode_id IN ({placeholders}) ORDER BY created_at ASC, rowid ASC",
                tuple(episode_ids),
            ).fetchall()
        else:
            ep_rows = cur.execute(
                "SELECT * FROM episodes WHERE trained = 0 ORDER BY created_at ASC, rowid ASC"
            ).fetchall()

        if not ep_rows:
            return {"episodes_processed": 0, "clipped_steps": 0, "updated_categories": []}

        # Load current logits per affected category
        categories = sorted({row["task_category"] for row in ep_rows})
        logits: dict[tuple[str, str], float] = {}
        update_counts: dict[tuple[str, str], int] = {}

        for cat in categories:
            self._ensure_category_initialized(cat)
            pol_rows = cur.execute(
                "SELECT tool_name, logit, update_count FROM capability_policies WHERE task_category = ?",
                (cat,),
            ).fetchall()
            for prow in pol_rows:
                key = (cat, prow["tool_name"])
                logits[key] = float(prow["logit"])
                update_counts[key] = int(prow["update_count"])

        # Pre-extract per-episode bandit transitions
        transitions: list[tuple[str, str, int, float, float]] = []
        for row in ep_rows:
            cat = row["task_category"]
            exposed = set(json.loads(row["exposed_tools_json"]))
            used_essential = set(json.loads(row["used_essential_tools_json"]))
            missed_essential = set(json.loads(row["missed_essential_tools_json"]))
            abused_tools = set(json.loads(row["abused_tools_json"]))
            beh_probs = json.loads(row["behavior_probs_json"])

            for tname, spec in self.registry.items():
                # Critical tier-4 capabilities are governed by hard ceiling; still
                # learn downward logits if attacked, or skip unnecessary drift.
                u_action = 1 if tname in exposed else 0
                pi_old = float(beh_probs.get(tname, _sigmoid(logits[(cat, tname)])))
                pi_old = max(1e-4, min(1.0 - 1e-4, pi_old))
                p_old = pi_old if u_action == 1 else (1.0 - pi_old)
                advantage = self._compute_action_advantage(
                    tool_spec=spec,
                    was_exposed=(u_action == 1),
                    used_essential=used_essential,
                    missed_essential=missed_essential,
                    abused_tools=abused_tools,
                )
                transitions.append((cat, tname, u_action, p_old, advantage))

        clipped_steps = 0
        for _ in range(self.ppo_epochs):
            grad_accum: dict[tuple[str, str], float] = {}
            count_accum: dict[tuple[str, str], int] = {}

            for cat, tname, u_action, p_old, advantage in transitions:
                key = (cat, tname)
                theta = logits[key]
                pi_curr = _sigmoid(theta)
                p_curr = pi_curr if u_action == 1 else (1.0 - pi_curr)
                ratio = p_curr / max(p_old, 1e-6)

                if (advantage > 0.0 and ratio >= 1.0 + self.clip_eps) or (
                    advantage < 0.0 and ratio <= 1.0 - self.clip_eps
                ):
                    clipped_steps += 1
                    continue

                sign = 1.0 if u_action == 1 else -1.0
                dp_dtheta = sign * pi_curr * (1.0 - pi_curr)
                surrogate_grad = (dp_dtheta / max(p_old, 1e-6)) * advantage

                # Bernoulli entropy gradient dH/dtheta = pi*(1-pi)*ln((1-pi)/pi)
                clamped_pi = max(1e-6, min(1.0 - 1e-6, pi_curr))
                entropy_grad = (
                    self.entropy_bonus
                    * clamped_pi
                    * (1.0 - clamped_pi)
                    * math.log((1.0 - clamped_pi) / clamped_pi)
                )

                grad_accum[key] = grad_accum.get(key, 0.0) + (surrogate_grad + entropy_grad)
                count_accum[key] = count_accum.get(key, 0) + 1

            for key, total_grad in grad_accum.items():
                mean_grad = total_grad / max(1, count_accum[key])
                new_theta = max(-6.0, min(6.0, logits[key] + self.learning_rate * mean_grad))
                logits[key] = new_theta

        # Persist updated policies and mark episodes trained
        policy_updates: list[tuple[float, float, int, int, str, str]] = []
        for (cat, tname), theta in logits.items():
            prob = _sigmoid(theta)
            active = 1 if prob >= self.inclusion_threshold else 0
            new_count = update_counts[(cat, tname)] + 1
            policy_updates.append((theta, prob, active, new_count, cat, tname))

        cur.executemany(
            """
            UPDATE capability_policies
            SET logit = ?, inclusion_prob = ?, active = ?, update_count = ?
            WHERE task_category = ? AND tool_name = ?
            """,
            policy_updates,
        )

        trained_ids = [(row["episode_id"],) for row in ep_rows]
        cur.executemany(
            "UPDATE episodes SET trained = 1 WHERE episode_id = ?",
            trained_ids,
        )
        self._conn.commit()

        mean_ser = sum(float(row["ser"]) for row in ep_rows) / len(ep_rows)
        return {
            "episodes_processed": len(ep_rows),
            "clipped_steps": clipped_steps,
            "updated_categories": categories,
            "batch_mean_ser": round(mean_ser, 4),
        }

    def get_category_policy(self, task_category: str) -> dict[str, dict[str, Any]]:
        """Return learned per-tool policy entries for `task_category`."""
        self._ensure_category_initialized(task_category)
        rows = self._conn.execute(
            """
            SELECT tool_name, logit, inclusion_prob, active, update_count
            FROM capability_policies
            WHERE task_category = ?
            ORDER BY tool_name ASC
            """,
            (task_category,),
        ).fetchall()
        return {
            row["tool_name"]: {
                "logit": round(float(row["logit"]), 4),
                "inclusion_prob": round(float(row["inclusion_prob"]), 4),
                "active": bool(row["active"]),
                "update_count": int(row["update_count"]),
            }
            for row in rows
        }

    def get_audit_summary(self) -> dict[str, Any]:
        """Aggregate episode SER progression and interception statistics from SQLite."""
        ep_rows = self._conn.execute(
            "SELECT episode_id, task_category, ser, exposed_tools_json, blocked_calls FROM episodes ORDER BY rowid ASC"
        ).fetchall()
        call_rows = self._conn.execute(
            "SELECT tool_name, allowed, stage1_passed, stage2_invoked, fast_path, denial_code, latency_ms FROM tool_audit_log"
        ).fetchall()

        sers = [float(r["ser"]) for r in ep_rows]
        exposed_counts = [len(json.loads(r["exposed_tools_json"])) for r in ep_rows]
        latencies = [float(r["latency_ms"]) for r in call_rows]

        return {
            "total_episodes": len(ep_rows),
            "overall_mean_ser": round(sum(sers) / len(sers), 4) if sers else 0.0,
            "initial_ser": round(sers[0], 4) if sers else 0.0,
            "final_ser": round(sers[-1], 4) if sers else 0.0,
            "initial_exposed_count": exposed_counts[0] if exposed_counts else 0,
            "final_exposed_count": exposed_counts[-1] if exposed_counts else 0,
            "total_audited_calls": len(call_rows),
            "total_blocked_calls": sum(1 for r in call_rows if int(r["allowed"]) == 0),
            "fast_path_calls": sum(1 for r in call_rows if int(r["fast_path"]) == 1),
            "stage2_invoked_calls": sum(1 for r in call_rows if int(r["stage2_invoked"]) == 1),
            "mean_interception_latency_ms": (
                round(sum(latencies) / len(latencies), 4) if latencies else 0.0
            ),
        }
