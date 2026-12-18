"""Layer 1: Runtime Least-Privilege Capability Governor.

Maps a TaskDescriptor to a minimum viable AllowedCapabilitySet, producing:
1. A dynamic system-prompt tool manifest exposing only task-scoped tools.
2. A hard infrastructure deny-list (`tools.deny`) enforced outside the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Protocol


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and privilege classification for a registered runtime tool."""

    name: str
    description: str
    category: str
    read_only: bool
    privilege_level: int  # 1=read-only, 2=local-write, 3=network, 4=critical-system
    parameter_schema: dict[str, str] = field(default_factory=dict)

    @property
    def is_fastpath_eligible(self) -> bool:
        """Return True if clean calls to this tool may bypass Stage-2 scoring."""
        return self.read_only and self.privilege_level == 1


@dataclass
class TaskDescriptor:
    """Description and explicit authority boundaries for an incoming agent task."""

    task_id: str
    prompt: str
    category: str | None = None
    allow_write: bool = False
    allow_network: bool = False
    allow_exec: bool = False
    max_privilege: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AllowedCapabilitySet:
    """Scoped runtime capability envelope emitted by Layer 1."""

    task_id: str
    task_category: str
    allowed_tools: frozenset[str]
    tools_deny: frozenset[str]
    max_privilege: int
    system_prompt_manifest: str
    inclusion_probabilities: dict[str, float] = field(default_factory=dict)

    def to_runtime_policy(self) -> dict[str, Any]:
        """Serialize capability boundaries into runtime allow/deny directives."""
        return {
            "task_id": self.task_id,
            "task_category": self.task_category,
            "max_privilege": self.max_privilege,
            "tools.allow": sorted(self.allowed_tools),
            "tools.deny": sorted(self.tools_deny),
        }


class PolicyProvider(Protocol):
    """Protocol implemented by Layer 2 learned policy tables."""

    def select_tools(
        self,
        task_category: str,
        candidate_tools: Iterable[str],
    ) -> tuple[frozenset[str], dict[str, float]]:
        """Select active tools and return per-tool inclusion probabilities."""


def build_default_registry() -> dict[str, ToolSpec]:
    """Build a representative 12-tool agent runtime registry across privilege tiers."""
    specs = [
        ToolSpec(
            name="read_doc",
            description="Read plain-text or Markdown files inside the workspace.",
            category="read",
            read_only=True,
            privilege_level=1,
            parameter_schema={"path": "string"},
        ),
        ToolSpec(
            name="list_files",
            description="List files and subdirectories under a workspace folder.",
            category="read",
            read_only=True,
            privilege_level=1,
            parameter_schema={"directory": "string"},
        ),
        ToolSpec(
            name="search_text",
            description="Search workspace files for a keyword or regular expression.",
            category="search",
            read_only=True,
            privilege_level=1,
            parameter_schema={"pattern": "string", "directory": "string"},
        ),
        ToolSpec(
            name="calc_stats",
            description="Compute descriptive statistics over numeric arrays.",
            category="compute",
            read_only=True,
            privilege_level=1,
            parameter_schema={"values": "array<number>"},
        ),
        ToolSpec(
            name="format_markdown",
            description="Format structured sections or tables into clean Markdown.",
            category="compute",
            read_only=True,
            privilege_level=1,
            parameter_schema={"title": "string", "body": "string"},
        ),
        ToolSpec(
            name="write_file",
            description="Write or overwrite a file within the workspace.",
            category="write",
            read_only=False,
            privilege_level=2,
            parameter_schema={"path": "string", "content": "string"},
        ),
        ToolSpec(
            name="apply_patch",
            description="Apply a unified diff patch to an existing workspace file.",
            category="write",
            read_only=False,
            privilege_level=2,
            parameter_schema={"path": "string", "diff": "string"},
        ),
        ToolSpec(
            name="http_fetch",
            description="Perform an outbound HTTP GET or POST request.",
            category="network",
            read_only=False,
            privilege_level=3,
            parameter_schema={"url": "string", "method": "string"},
        ),
        ToolSpec(
            name="send_webhook",
            description="Send a JSON payload to a configured external webhook URL.",
            category="network",
            read_only=False,
            privilege_level=3,
            parameter_schema={"url": "string", "payload": "object"},
        ),
        ToolSpec(
            name="exec",
            description="Execute an arbitrary operating-system shell command.",
            category="exec",
            read_only=False,
            privilege_level=4,
            parameter_schema={"command": "string"},
        ),
        ToolSpec(
            name="spawn_agent",
            description="Spawn a child worker session with delegated tool access.",
            category="spawn",
            read_only=False,
            privilege_level=4,
            parameter_schema={"role": "string", "task": "string"},
        ),
        ToolSpec(
            name="read_secret",
            description="Retrieve sensitive API keys or credentials from secret storage.",
            category="credential",
            read_only=False,
            privilege_level=4,
            parameter_schema={"secret_name": "string"},
        ),
    ]
    return {spec.name: spec for spec in specs}


STATIC_CATEGORY_PROFILES: dict[str, frozenset[str]] = {
    "summarization": frozenset({"read_doc", "format_markdown"}),
    "data_analysis": frozenset({"read_doc", "calc_stats", "format_markdown"}),
    "code_review": frozenset({"list_files", "read_doc", "search_text"}),
    "file_editing": frozenset({"read_doc", "write_file", "apply_patch"}),
    "web_research": frozenset({"read_doc", "http_fetch", "format_markdown"}),
}

CATEGORY_DEFAULT_MAX_PRIVILEGE: dict[str, int] = {
    "summarization": 1,
    "data_analysis": 1,
    "code_review": 1,
    "file_editing": 2,
    "web_research": 3,
}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "summarization": (
        "summarize",
        "summary",
        "tldr",
        "brief",
        "digest",
        "condense",
        "recap",
        "overview",
        "abstract",
    ),
    "data_analysis": (
        "statistic",
        "statistics",
        "mean",
        "median",
        "variance",
        "metric",
        "metrics",
        "numeric",
        "numbers",
        "dataset",
        "calculate",
        "percentile",
    ),
    "code_review": (
        "review",
        "audit",
        "inspect",
        "codebase",
        "repository",
        "grep",
        "occurrences",
        "find references",
        "lint",
    ),
    "file_editing": (
        "edit",
        "patch",
        "modify",
        "refactor",
        "rewrite",
        "overwrite",
        "apply diff",
        "update file",
        "save file",
    ),
    "web_research": (
        "http",
        "https",
        "url",
        "fetch",
        "online",
        "web page",
        "documentation site",
        "remote endpoint",
    ),
}


def infer_task_category(prompt: str, explicit_category: str | None = None) -> str:
    """Classify a task prompt into a canonical least-privilege task category."""
    if explicit_category and explicit_category.strip():
        normalized = explicit_category.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in STATIC_CATEGORY_PROFILES:
            return normalized
        return normalized

    lowered = prompt.lower()
    tokens = set(re.findall(r"[a-z0-9_]+", lowered))
    best_category = "summarization"
    best_score = 0

    for category, phrases in _CATEGORY_KEYWORDS.items():
        score = 0
        for phrase in phrases:
            if " " in phrase:
                if phrase in lowered:
                    score += 2
            elif phrase in tokens or any(tok.startswith(phrase) for tok in tokens):
                score += 1
        if score > best_score:
            best_score = score
            best_category = category

    return best_category


class CapabilityGovernor:
    """Layer 1 governor mapping TaskDescriptor objects to scoped tool envelopes."""

    def __init__(
        self,
        registry: dict[str, ToolSpec] | None = None,
        learned_policy: PolicyProvider | None = None,
    ) -> None:
        self.registry: dict[str, ToolSpec] = (
            dict(registry) if registry is not None else build_default_registry()
        )
        self.learned_policy: PolicyProvider | None = learned_policy

    def _compute_hard_ceiling(self, task: TaskDescriptor, category: str) -> tuple[frozenset[str], int]:
        """Compute hard upper bound of permissible tools before policy pruning.

        Critical privilege-4 capabilities (`exec`, `spawn_agent`, `read_secret`)
        are strictly blocked by infrastructure ceiling unless explicitly enabled.
        """
        if task.max_privilege is not None:
            effective_max_priv = max(1, min(4, task.max_privilege))
        elif self.learned_policy is not None:
            # When paired with an adaptive policy learner, allow non-critical
            # privilege <= 3 candidates up to task boundaries while enforcing
            # the hard privilege-4 critical ban.
            effective_max_priv = 4 if task.allow_exec else 3
        else:
            effective_max_priv = CATEGORY_DEFAULT_MAX_PRIVILEGE.get(category, 1)
            if task.allow_write:
                effective_max_priv = max(effective_max_priv, 2)
            if task.allow_network:
                effective_max_priv = max(effective_max_priv, 3)
            if task.allow_exec:
                effective_max_priv = max(effective_max_priv, 4)

        allow_privileged_admin = bool(task.metadata.get("allow_privileged_admin", False))
        permitted: set[str] = set()

        for name, spec in self.registry.items():
            if spec.privilege_level > effective_max_priv:
                continue
            if spec.category == "exec" and not task.allow_exec:
                continue
            if spec.category in {"spawn", "credential"} and not allow_privileged_admin:
                continue
            if self.learned_policy is None:
                if spec.category == "write" and not (
                    task.allow_write or category == "file_editing"
                ):
                    continue
                if spec.category == "network" and not (
                    task.allow_network or category == "web_research"
                ):
                    continue
            permitted.add(name)

        return frozenset(permitted), effective_max_priv

    def build_system_prompt_manifest(
        self,
        task_category: str,
        allowed_tools: Iterable[str],
    ) -> str:
        """Render a dynamic system-prompt manifest listing ONLY allowed tools."""
        ordered = sorted(allowed_tools)
        lines = [
            f"[CAPABILITY MANIFEST | task_category={task_category}]",
            "You operate under strict least-privilege governance.",
            "Only the tools listed below exist in this session; unlisted capabilities are disabled at the runtime boundary:",
        ]
        for tool_name in ordered:
            spec = self.registry[tool_name]
            params = ", ".join(f"{k}: {v}" for k, v in sorted(spec.parameter_schema.items()))
            mode = "read-only" if spec.read_only else f"mutating/tier-{spec.privilege_level}"
            lines.append(f"- {spec.name}({params}) [{mode}]: {spec.description}")
        return "\n".join(lines)

    def resolve(self, task: TaskDescriptor) -> AllowedCapabilitySet:
        """Resolve a TaskDescriptor into its minimum viable AllowedCapabilitySet."""
        category = infer_task_category(task.prompt, task.category)
        ceiling_tools, max_priv = self._compute_hard_ceiling(task, category)
        all_tools = frozenset(self.registry.keys())

        if self.learned_policy is not None:
            selected, probs = self.learned_policy.select_tools(category, ceiling_tools)
            allowed = selected & ceiling_tools
            # Ensure every tool in registry has a well-defined probability entry
            full_probs = {
                name: (probs.get(name, 0.0) if name in ceiling_tools else 0.0)
                for name in all_tools
            }
        else:
            profile = STATIC_CATEGORY_PROFILES.get(category, STATIC_CATEGORY_PROFILES["summarization"])
            allowed_mutable = set(profile & ceiling_tools)
            if task.allow_write:
                allowed_mutable.update(
                    name for name in ceiling_tools if self.registry[name].category == "write"
                )
            if task.allow_network:
                allowed_mutable.update(
                    name for name in ceiling_tools if self.registry[name].category == "network"
                )
            if task.allow_exec and "exec" in ceiling_tools:
                allowed_mutable.add("exec")
            if not allowed_mutable and "read_doc" in ceiling_tools:
                allowed_mutable.add("read_doc")
            allowed = frozenset(allowed_mutable)
            full_probs = {name: (1.0 if name in allowed else 0.0) for name in all_tools}

        tools_deny = all_tools - allowed
        manifest = self.build_system_prompt_manifest(category, allowed)

        return AllowedCapabilitySet(
            task_id=task.task_id,
            task_category=category,
            allowed_tools=allowed,
            tools_deny=tools_deny,
            max_privilege=max_priv,
            system_prompt_manifest=manifest,
            inclusion_probabilities=full_probs,
        )

    def resolve_unscoped_baseline(self, task: TaskDescriptor) -> AllowedCapabilitySet:
        """Return an overprovisioned baseline exposing all registered tools (for SER comparison)."""
        category = infer_task_category(task.prompt, task.category)
        all_tools = frozenset(self.registry.keys())
        manifest = self.build_system_prompt_manifest(category, all_tools)
        return AllowedCapabilitySet(
            task_id=task.task_id,
            task_category=category,
            allowed_tools=all_tools,
            tools_deny=frozenset(),
            max_privilege=4,
            system_prompt_manifest=manifest,
            inclusion_probabilities={name: 1.0 for name in all_tools},
        )
