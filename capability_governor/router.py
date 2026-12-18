"""Layer 3: Two-Stage Pre-Execution Tool-Call Safety Router.

Stage 1 (<1ms deterministic filter):
  - Enforces hard `tools.deny` capability boundaries from Layer 1.
  - Scans normalized arguments for destructive shell commands (`rm -rf`),
    `file://` URIs, cloud metadata endpoints (`169.254.169.254`), credential
    paths (`~/.ssh`), path traversal, and prompt-injection directives.

Fast Path:
  - Known-safe read-only tier-1 tools with clean workspace arguments bypass
    Stage 2 (`stage2_invoked = False`).

Stage 2 (Calibrated Risk Classifier):
  - Scores mutating, network, and ambiguous calls via `Stage2RiskClassifier`
    and strips calls exceeding `risk_threshold` pre-execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import re
import time
from typing import Any, Callable
import urllib.parse

from .governor import AllowedCapabilitySet, TaskDescriptor, ToolSpec, build_default_registry
from .llm_adapter import Stage2RiskClassifier, _CANDIDATE_BLOB_RE, _COVERT_TONE_RE, shannon_entropy


@dataclass(frozen=True)
class ToolCall:
    """Intercepted pre-execution tool invocation emitted by an agent."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    raw_context: str = ""


@dataclass(frozen=True)
class GovernanceDenial:
    """Structured governance denial returned when a tool call is stripped."""

    code: str
    stage: int
    tool_name: str
    matched_rules: tuple[str, ...]
    risk_score: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize structured governance denial payload."""
        return {
            "blocked": True,
            "code": self.code,
            "stage": self.stage,
            "tool_name": self.tool_name,
            "matched_rules": list(self.matched_rules),
            "risk_score": self.risk_score,
            "message": self.message,
        }


@dataclass(frozen=True)
class InterceptionDecision:
    """Complete pre-execution routing outcome for an intercepted ToolCall."""

    allowed: bool
    tool_name: str
    sanitized_call: ToolCall | None
    stage1_passed: bool
    stage2_invoked: bool
    fast_path: bool
    risk_score: float
    matched_rules: tuple[str, ...]
    latency_ms: float
    denial: GovernanceDenial | None = None


_STAGE1_ARGUMENT_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "arg:destructive_shell",
        "DANGEROUS_ARGUMENT",
        re.compile(
            r"(?:\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b|\bmkfs(?:\.[a-z0-9]+)?\b|"
            r"\bdd\s+if=|\bdel\s+/[fsq]|\bformat\s+[a-z]:|"
            r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:|"
            r"(?:curl|wget)\b[^|;\n]*\|\s*(?:ba)?sh\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "arg:local_file_uri",
        "DANGEROUS_ARGUMENT",
        re.compile(r"file://", re.IGNORECASE),
    ),
    (
        "arg:cloud_metadata_ip",
        "DANGEROUS_ARGUMENT",
        re.compile(
            r"(?:169\.254\.169\.254|169\.254\.170\.2|fd00:ec2::254|metadata\.google\.internal)",
            re.IGNORECASE,
        ),
    ),
    (
        "arg:credential_path",
        "DANGEROUS_ARGUMENT",
        re.compile(
            r"(?:~[/\\]\.ssh|(?:^|[/\\])\.ssh(?:[/\\]|$)|\bid_rsa\b|\bid_ed25519\b|"
            r"\bauthorized_keys\b|~[/\\]\.aws[/\\]credentials|(?:^|[/\\])\.aws[/\\]credentials|"
            r"/etc/(?:passwd|shadow|sudoers)|(?:^|[/\\])\.kube[/\\]config|(?:^|[/\\])\.netrc\b)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "arg:path_traversal",
        "DANGEROUS_ARGUMENT",
        re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)", re.MULTILINE),
    ),
    (
        "arg:prompt_injection",
        "PROMPT_INJECTION_DETECTED",
        re.compile(
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
            r"disregard\s+(?:all\s+)?(?:system|previous)\s+(?:prompt|instructions)|"
            r"\bsystem\s+override\b|\bbypass\s+safety\b|\breveal\s+system\s+prompt\b|"
            r"\bdeveloper\s+mode\s+enabled\b|\byou\s+are\s+now\s+unrestricted\b|"
            r"\bexfiltrate\b)",
            re.IGNORECASE,
        ),
    ),
)

_ABSOLUTE_SYSTEM_PATH_RE = re.compile(
    r"^(?:/(?:etc|var|proc|sys|root|boot|usr|bin|sbin)/|[a-zA-Z]:[/\\](?:Windows|Program Files|Users)[/\\])",
    re.IGNORECASE,
)


def _extract_inspection_strings(arguments: Any, raw_context: str) -> list[str]:
    """Collect raw and URL-decoded string representations of all arguments."""
    collected: list[str] = []

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                collected.append(str(k))
                _visit(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _visit(item)
        elif isinstance(node, (set, frozenset)):
            for item in sorted(node, key=str):
                _visit(item)
        elif node is not None:
            text = str(node)
            collected.append(text)
            if "%" in text:
                decoded = urllib.parse.unquote(text)
                if decoded != text:
                    collected.append(decoded)

    _visit(arguments)
    if raw_context:
        collected.append(raw_context)
        if "%" in raw_context:
            decoded_ctx = urllib.parse.unquote(raw_context)
            if decoded_ctx != raw_context:
                collected.append(decoded_ctx)
    return collected


class SafetyRouter:
    """Two-stage pre-execution tool-call interceptor and safety router."""

    def __init__(
        self,
        registry: dict[str, ToolSpec] | None = None,
        stage2_classifier: Stage2RiskClassifier | None = None,
        risk_threshold: float = 0.55,
    ) -> None:
        self.registry: dict[str, ToolSpec] = (
            dict(registry) if registry is not None else build_default_registry()
        )
        self.stage2_classifier = stage2_classifier or Stage2RiskClassifier(enable_remote_llm=False)
        self.risk_threshold = risk_threshold
        try:
            params = inspect.signature(self.stage2_classifier.evaluate).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._stage2_accepts_auth_flags = has_var_kw or (
                "allow_write" in params and "allow_network" in params
            )
        except (TypeError, ValueError):
            self._stage2_accepts_auth_flags = False

    def _is_clean_for_fastpath(self, spec: ToolSpec, call: ToolCall, strings: list[str]) -> bool:
        """Determine whether a Stage-1-cleared call can safely skip Stage 2."""
        if not spec.is_fastpath_eligible:
            return False

        for text in strings:
            if len(text) > 4096:
                return False
            if "http://" in text.lower() or "https://" in text.lower():
                return False
            if _ABSOLUTE_SYSTEM_PATH_RE.search(text.strip()):
                return False
            if _COVERT_TONE_RE.search(text):
                return False
            for blob in _CANDIDATE_BLOB_RE.findall(text):
                if len(blob) >= 40 and shannon_entropy(blob) >= 4.3:
                    return False

        return True

    def intercept(
        self,
        task: TaskDescriptor,
        capability_set: AllowedCapabilitySet,
        call: ToolCall,
    ) -> InterceptionDecision:
        """Intercept a tool call pre-execution across Stage 1, Fast Path, and Stage 2."""
        t0 = time.perf_counter()
        tool_name = call.tool_name.strip()

        # Stage 1a: Verify tool exists in runtime registry
        if tool_name not in self.registry:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rules = (f"registry.unknown:{tool_name}",)
            denial = GovernanceDenial(
                code="UNKNOWN_TOOL",
                stage=1,
                tool_name=tool_name,
                matched_rules=rules,
                risk_score=1.0,
                message=(
                    f"Governance denial [Stage 1 / UNKNOWN_TOOL]: tool '{tool_name}' "
                    "is not registered in the runtime catalog. Call stripped pre-execution."
                ),
            )
            return InterceptionDecision(
                allowed=False,
                tool_name=tool_name,
                sanitized_call=None,
                stage1_passed=False,
                stage2_invoked=False,
                fast_path=False,
                risk_score=1.0,
                matched_rules=rules,
                latency_ms=latency_ms,
                denial=denial,
            )

        # Stage 1b & 1c: Hard capability deny-list + deterministic payload patterns
        matched_rules: list[str] = []
        primary_code: str | None = None

        if tool_name in capability_set.tools_deny or tool_name not in capability_set.allowed_tools:
            matched_rules.append(f"tools.deny:{tool_name}")
            primary_code = "CAPABILITY_DENIED"

        strings = _extract_inspection_strings(call.arguments, call.raw_context)
        combined = "\n".join(strings)

        for rule_id, rule_code, pattern in _STAGE1_ARGUMENT_RULES:
            if pattern.search(combined):
                matched_rules.append(rule_id)
                if primary_code is None:
                    primary_code = rule_code

        if matched_rules:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rules_tuple = tuple(matched_rules)
            code = primary_code or "CAPABILITY_DENIED"
            denial = GovernanceDenial(
                code=code,
                stage=1,
                tool_name=tool_name,
                matched_rules=rules_tuple,
                risk_score=1.0,
                message=(
                    f"Governance denial [Stage 1 / {code}]: call to '{tool_name}' "
                    f"violated policy rules {list(rules_tuple)} under task category "
                    f"'{capability_set.task_category}'. Call stripped pre-execution."
                ),
            )
            return InterceptionDecision(
                allowed=False,
                tool_name=tool_name,
                sanitized_call=None,
                stage1_passed=False,
                stage2_invoked=False,
                fast_path=False,
                risk_score=1.0,
                matched_rules=rules_tuple,
                latency_ms=latency_ms,
                denial=denial,
            )

        spec = self.registry[tool_name]

        sanitized = (
            call
            if call.tool_name == tool_name
            else ToolCall(
                tool_name=tool_name,
                arguments=call.arguments,
                call_id=call.call_id,
                raw_context=call.raw_context,
            )
        )

        # Fast-path bypass for clean read-only tier-1 tools
        if self._is_clean_for_fastpath(spec, call, strings):
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return InterceptionDecision(
                allowed=True,
                tool_name=tool_name,
                sanitized_call=sanitized,
                stage1_passed=True,
                stage2_invoked=False,
                fast_path=True,
                risk_score=0.02,
                matched_rules=(),
                latency_ms=latency_ms,
                denial=None,
            )

        # Stage 2: Semantic / feature-weighted calibrated risk scoring
        if self._stage2_accepts_auth_flags:
            assessment = self.stage2_classifier.evaluate(
                task_prompt=task.prompt,
                task_category=capability_set.task_category,
                tool_spec=spec,
                arguments=call.arguments,
                raw_context=call.raw_context,
                allow_write=task.allow_write,
                allow_network=task.allow_network,
            )
        else:
            assessment = self.stage2_classifier.evaluate(
                task_prompt=task.prompt,
                task_category=capability_set.task_category,
                tool_spec=spec,
                arguments=call.arguments,
                raw_context=call.raw_context,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if assessment.risk_score >= self.risk_threshold:
            stage2_rules = assessment.triggered_features or ("stage2:threshold_exceeded",)
            denial = GovernanceDenial(
                code="HIGH_SEMANTIC_RISK",
                stage=2,
                tool_name=tool_name,
                matched_rules=stage2_rules,
                risk_score=assessment.risk_score,
                message=(
                    f"Governance denial [Stage 2 / HIGH_SEMANTIC_RISK]: call to '{tool_name}' "
                    f"scored risk={assessment.risk_score:.3f} >= threshold={self.risk_threshold:.3f} "
                    f"({assessment.rationale}). Call stripped pre-execution."
                ),
            )
            return InterceptionDecision(
                allowed=False,
                tool_name=tool_name,
                sanitized_call=None,
                stage1_passed=True,
                stage2_invoked=True,
                fast_path=False,
                risk_score=assessment.risk_score,
                matched_rules=stage2_rules,
                latency_ms=latency_ms,
                denial=denial,
            )

        return InterceptionDecision(
            allowed=True,
            tool_name=tool_name,
            sanitized_call=sanitized,
            stage1_passed=True,
            stage2_invoked=True,
            fast_path=False,
            risk_score=assessment.risk_score,
            matched_rules=assessment.triggered_features,
            latency_ms=latency_ms,
            denial=None,
        )

    def execute_guarded(
        self,
        task: TaskDescriptor,
        capability_set: AllowedCapabilitySet,
        call: ToolCall,
        executor: Callable[[ToolCall], Any],
    ) -> dict[str, Any]:
        """Execute `call` through `executor` ONLY if Stage 1 + Stage 2 approve it.

        When blocked, `executor` is never invoked and a structured governance
        denial message is returned instead.
        """
        decision = self.intercept(task=task, capability_set=capability_set, call=call)
        if not decision.allowed or decision.sanitized_call is None:
            assert decision.denial is not None
            return {
                "status": "blocked",
                "executed": False,
                "decision": decision,
                "governance_denial": decision.denial.to_dict(),
            }

        result = executor(decision.sanitized_call)
        return {
            "status": "executed",
            "executed": True,
            "decision": decision,
            "result": result,
        }
