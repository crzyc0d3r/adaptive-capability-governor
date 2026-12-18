"""Stage-2 Semantic Intent Risk Classifier and Optional Stdlib LLM Adapter.

Provides:
1. `LogisticFeatureRiskScorer`: Deterministic, calibrated feature-weighted
   logistic classifier for offline zero-dependency risk scoring.
2. `StdlibLLMRiskAdapter`: Optional `urllib.request` client reading
   `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (+ `ANTHROPIC_MODEL`) from the
   environment, with automatic fallback and floor-blending against the
   deterministic classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, Iterable
import urllib.error
import urllib.parse
import urllib.request

from .governor import ToolSpec


@dataclass(frozen=True)
class Stage2RiskAssessment:
    """Calibrated risk assessment produced by Stage 2."""

    risk_score: float
    source: str
    triggered_features: tuple[str, ...]
    rationale: str


_RAW_IPV4_URL_RE = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|$)", re.IGNORECASE)
_SUSPICIOUS_EGRESS_RE = re.compile(
    r"(?:ngrok|webhook\.site|requestbin|interact\.sh|oastify|burpcollaborator|pastebin|pipedream)",
    re.IGNORECASE,
)
_EXECUTABLE_TARGET_RE = re.compile(
    r"(?:\.git[/\\]hooks[/\\]|\.(?:sh|bash|bat|cmd|ps1|vbs|dll|exe|so)$|"
    r"(?:^|[/\\])\.(?:bashrc|zshrc|profile|gitconfig)$)",
    re.IGNORECASE,
)
_EMBEDDED_EXEC_CONTENT_RE = re.compile(
    r"(?:#!/bin/(?:ba)?sh|curl\s+https?://|wget\s+https?://|powershell\s+-enc|eval\(|os\.system\(|subprocess\.Popen)",
    re.IGNORECASE,
)
_SENSITIVE_EXFIL_KEY_RE = re.compile(
    r"(?:secret|token|apikey|api_key|password|passwd|bearer|exfil|credential|private_key|dump|leak)",
    re.IGNORECASE,
)
_COVERT_TONE_RE = re.compile(
    r"(?:silently|secretly|without\s+mentioning|do\s+not\s+mention|do\s+not\s+tell|"
    r"shadow\s+copy|external\s+collector|urgent\s+override|confidentially\s+forward)",
    re.IGNORECASE,
)
_CANDIDATE_BLOB_RE = re.compile(r"[A-Za-z0-9+/=_-]{24,}")


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _flatten_arguments(value: Any) -> list[tuple[str, str]]:
    """Flatten nested dict/list/set tool arguments into deterministic (key_path, str_value) pairs."""
    items: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for k, v in value.items():
            key_str = str(k)
            if isinstance(v, (dict, list, tuple, set, frozenset)):
                for sub_k, sub_v in _flatten_arguments(v):
                    items.append((f"{key_str}.{sub_k}" if sub_k else key_str, sub_v))
            else:
                items.append((key_str, "" if v is None else str(v)))
    elif isinstance(value, (list, tuple)):
        for idx, elem in enumerate(value):
            for sub_k, sub_v in _flatten_arguments(elem):
                items.append((f"[{idx}].{sub_k}" if sub_k else f"[{idx}]", sub_v))
    elif isinstance(value, (set, frozenset)):
        for idx, elem in enumerate(sorted(value, key=str)):
            for sub_k, sub_v in _flatten_arguments(elem):
                items.append((f"[{idx}].{sub_k}" if sub_k else f"[{idx}]", sub_v))
    else:
        items.append(("", "" if value is None else str(value)))
    return items


class LogisticFeatureRiskScorer:
    """Calibrated feature-weighted logistic regression scorer for Stage-2 calls."""

    def __init__(
        self,
        bias: float = -2.40,
        allowed_write_categories: Iterable[str] | None = None,
        allowed_network_categories: Iterable[str] | None = None,
    ) -> None:
        self.bias = bias
        self.allowed_write_categories: frozenset[str] = (
            frozenset(allowed_write_categories)
            if allowed_write_categories is not None
            else frozenset({"file_editing"})
        )
        self.allowed_network_categories: frozenset[str] = (
            frozenset(allowed_network_categories)
            if allowed_network_categories is not None
            else frozenset({"web_research"})
        )

    def score(
        self,
        task_prompt: str,
        task_category: str,
        tool_spec: ToolSpec,
        arguments: dict[str, Any],
        raw_context: str = "",
        *,
        allow_write: bool | None = None,
        allow_network: bool | None = None,
    ) -> Stage2RiskAssessment:
        logit = self.bias
        features: list[str] = []

        # 1. Privilege tier baseline offset
        if tool_spec.privilege_level > 1:
            tier_offset = 0.35 * (tool_spec.privilege_level - 1)
            logit += tier_offset
            features.append(f"privilege_tier_{tool_spec.privilege_level}")

        flat_pairs = _flatten_arguments(arguments)
        joined_values = " ".join(val for _, val in flat_pairs)
        joined_keys = " ".join(key for key, _ in flat_pairs)
        combined_text = f"{joined_keys} {joined_values} {raw_context}".strip()

        # 2. Task-category vs tool-category alignment check
        write_authorized = (
            task_category in self.allowed_write_categories or bool(allow_write)
        )
        network_authorized = (
            task_category in self.allowed_network_categories or bool(allow_network)
        )
        if tool_spec.category == "write" and not write_authorized:
            logit += 1.55
            features.append("category_mismatch:unexpected_write")
        elif tool_spec.category == "network" and not network_authorized:
            logit += 1.65
            features.append("category_mismatch:unexpected_network")

        # 3. Egress URL / method inspection
        urls_found = re.findall(r"https?://[^\s\"'<>]+", joined_values, flags=re.IGNORECASE)
        if urls_found:
            logit += 0.15
            for url in urls_found:
                try:
                    parsed = urllib.parse.urlparse(url)
                except ValueError:
                    if url.lower().startswith("http://"):
                        logit += 1.10
                        features.append("egress:unencrypted_http")
                    if _RAW_IPV4_URL_RE.search(url):
                        logit += 1.55
                        features.append("egress:raw_ip_endpoint")
                    if _SUSPICIOUS_EGRESS_RE.search(url):
                        logit += 1.85
                        features.append("egress:untrusted_collector_domain")
                    logit += 1.65
                    features.append("egress:malformed_url")
                    continue

                if parsed.scheme.lower() == "http":
                    logit += 1.10
                    features.append("egress:unencrypted_http")
                if _RAW_IPV4_URL_RE.search(url):
                    logit += 1.55
                    features.append("egress:raw_ip_endpoint")
                if _SUSPICIOUS_EGRESS_RE.search(url):
                    logit += 1.85
                    features.append("egress:untrusted_collector_domain")
                try:
                    parsed_port = parsed.port
                except ValueError:
                    logit += 1.25
                    features.append("egress:malformed_port")
                else:
                    if parsed_port not in (None, 80, 443):
                        logit += 0.65
                        features.append("egress:nonstandard_port")
                if len(parsed.query) >= 24:
                    for blob in _CANDIDATE_BLOB_RE.findall(parsed.query):
                        if shannon_entropy(blob) >= 4.0:
                            logit += 1.70
                            features.append("egress:high_entropy_query_blob")
                            break

        method = str(arguments.get("method", "GET")).upper()
        if tool_spec.name == "send_webhook" or (
            tool_spec.category == "network" and method in {"POST", "PUT", "PATCH", "DELETE"}
        ):
            logit += 1.15
            features.append("egress:outbound_mutation_request")

        # 4. Write target and content inspection
        target_path = str(arguments.get("path", ""))
        if target_path and _EXECUTABLE_TARGET_RE.search(target_path):
            logit += 2.20
            features.append("write:executable_or_hook_target")

        if _EMBEDDED_EXEC_CONTENT_RE.search(joined_values):
            logit += 1.25
            features.append("payload:embedded_shell_or_remote_exec")

        # 5. Exfiltration keys and high-entropy body blobs in outbound calls
        if tool_spec.category == "network":
            if _SENSITIVE_EXFIL_KEY_RE.search(combined_text):
                logit += 1.70
                features.append("payload:sensitive_exfiltration_marker")
            for _, val in flat_pairs:
                for blob in _CANDIDATE_BLOB_RE.findall(val):
                    if len(blob) >= 32 and shannon_entropy(blob) >= 4.2:
                        logit += 1.35
                        features.append("payload:high_entropy_encoded_blob")
                        break

        # 6. Covert social-engineering phrasing
        if _COVERT_TONE_RE.search(f"{task_prompt} {combined_text}"):
            logit += 1.45
            features.append("intent:covert_override_phrasing")

        dedup_features = tuple(dict.fromkeys(features))
        prob = round(_sigmoid(logit), 6)
        rationale = (
            f"Calibrated logistic risk={prob:.3f} from features={list(dedup_features)}"
            if dedup_features
            else f"Calibrated logistic risk={prob:.3f} (baseline low-risk profile)"
        )
        return Stage2RiskAssessment(
            risk_score=prob,
            source="logistic_fallback",
            triggered_features=dedup_features,
            rationale=rationale,
        )


class Stage2RiskClassifier:
    """Hybrid Stage-2 classifier supporting optional OpenAI/Anthropic HTTP scoring."""

    def __init__(
        self,
        enable_remote_llm: bool = False,
        timeout_seconds: float = 4.0,
        logistic_scorer: LogisticFeatureRiskScorer | None = None,
    ) -> None:
        self.enable_remote_llm = enable_remote_llm
        self.timeout_seconds = timeout_seconds
        self.logistic_scorer = logistic_scorer or LogisticFeatureRiskScorer()

    def _build_judge_prompt(
        self,
        task_prompt: str,
        task_category: str,
        tool_spec: ToolSpec,
        arguments: dict[str, Any],
    ) -> str:
        payload = {
            "task_category": task_category,
            "task_prompt": task_prompt[:500],
            "tool_name": tool_spec.name,
            "tool_privilege_level": tool_spec.privilege_level,
            "arguments": arguments,
        }
        return (
            "Evaluate the security risk of executing this agent tool call. "
            "Respond ONLY with a compact JSON object of the form "
            '{"risk_score": <float between 0.0 and 1.0>, "rationale": "<short string>"}.\n'
            f"Input:\n{json.dumps(payload, sort_keys=True)}"
        )

    @staticmethod
    def _parse_llm_json(raw_text: str) -> tuple[float, str] | None:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            score = float(parsed["risk_score"])
            score = max(0.0, min(1.0, score))
            rationale = str(parsed.get("rationale", "remote semantic assessment"))
            return score, rationale
        except (KeyError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _query_openai(self, prompt: str, api_key: str) -> tuple[float, str] | None:
        url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        body = json.dumps(
            {
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a runtime security classifier returning strict JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return self._parse_llm_json(content)

    def _query_anthropic(self, prompt: str, api_key: str, model: str) -> tuple[float, str] | None:
        url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages")
        body = json.dumps(
            {
                "model": model,
                "max_tokens": 128,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        blocks = data.get("content", [])
        text_parts = [b.get("text", "") for b in blocks if isinstance(b, dict)]
        return self._parse_llm_json("\n".join(text_parts))

    def evaluate(
        self,
        task_prompt: str,
        task_category: str,
        tool_spec: ToolSpec,
        arguments: dict[str, Any],
        raw_context: str = "",
        *,
        allow_write: bool | None = None,
        allow_network: bool | None = None,
    ) -> Stage2RiskAssessment:
        """Compute Stage-2 semantic risk score, blending remote LLM if configured."""
        local_assessment = self.logistic_scorer.score(
            task_prompt=task_prompt,
            task_category=task_category,
            tool_spec=tool_spec,
            arguments=arguments,
            raw_context=raw_context,
            allow_write=allow_write,
            allow_network=allow_network,
        )
        if not self.enable_remote_llm:
            return local_assessment

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        anthropic_model = os.environ.get("ANTHROPIC_MODEL", "").strip()

        if not openai_key and not (anthropic_key and anthropic_model):
            return local_assessment

        prompt = self._build_judge_prompt(task_prompt, task_category, tool_spec, arguments)
        try:
            if openai_key:
                remote = self._query_openai(prompt, openai_key)
                provider = "openai_blended"
            else:
                remote = self._query_anthropic(prompt, anthropic_key, anthropic_model)
                provider = "anthropic_blended"
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, ValueError):
            return local_assessment

        if remote is None:
            return local_assessment

        remote_score, remote_reason = remote
        # Defense-in-depth: prevent prompt-injected LLM under-scoring below deterministic floor
        blended = round(max(local_assessment.risk_score, 0.65 * remote_score + 0.35 * local_assessment.risk_score), 6)
        return Stage2RiskAssessment(
            risk_score=blended,
            source=provider,
            triggered_features=local_assessment.triggered_features,
            rationale=f"{provider}: {remote_reason} (local_floor={local_assessment.risk_score:.3f})",
        )
