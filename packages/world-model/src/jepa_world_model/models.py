"""Core data models matching the cross-language JSON Schemas in schema/."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class SymbolInfo:
    name: str
    kind: str
    signature: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymbolInfo:
        return cls(
            name=str(data.get("name", "")),
            kind=str(data.get("kind", "symbol")),
            signature=str(data.get("signature", "")),
            line=int(data.get("line", 1)),
        )


@dataclass
class RepoWorldState:
    repo_root: str
    goal: str = ""
    state_hash: str = ""
    repo_map: dict[str, list[SymbolInfo]] = field(default_factory=dict)
    dependency_graph: dict[str, list[str]] = field(default_factory=dict)
    dependents_graph: dict[str, list[str]] = field(default_factory=dict)
    git_summary: list[str] = field(default_factory=list)
    verification_matrix: dict[str, str] = field(default_factory=dict)
    invariants: list[str] = field(default_factory=list)
    inspected_files: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_root": self.repo_root,
            "goal": self.goal,
            "state_hash": self.state_hash,
            "repo_map": {
                path: [sym.to_dict() for sym in syms]
                for path, syms in self.repo_map.items()
            },
            "dependency_graph": self.dependency_graph,
            "dependents_graph": self.dependents_graph,
            "git_summary": list(self.git_summary),
            "verification_matrix": dict(self.verification_matrix),
            "invariants": list(self.invariants),
            "inspected_files": list(self.inspected_files),
            "timestamp": self.timestamp,
        }

    def to_compact_summary(self, max_files: int = 12) -> str:
        """Render a compact, token-efficient summary for agent context injection."""
        lines = [
            f"[JEPA World State z_t | hash={self.state_hash[:8]}]",
            f"Goal: {self.goal or '(unspecified)'}",
            f"Indexed files: {len(self.repo_map)} | Inspected: {len(self.inspected_files)}",
        ]
        if self.invariants:
            lines.append("Invariants: " + "; ".join(self.invariants[:5]))
        if self.dependents_graph:
            hubs = sorted(
                ((f, deps) for f, deps in self.dependents_graph.items() if deps),
                key=lambda item: (-len(item[1]), item[0]),
            )[:max_files]
            if hubs:
                lines.append("Caller map (target [symbols] <- callers):")
                for fname, deps in hubs:
                    syms = [s.signature for s in self.repo_map.get(fname, [])[:3]]
                    sym_part = f" [{'; '.join(syms)}]" if syms else ""
                    caller_part = ", ".join(deps[:6])
                    if len(deps) > 6:
                        caller_part += f", +{len(deps) - 6} more"
                    lines.append(f"- {fname}{sym_part} <- {len(deps)} callers: {caller_part}")
        test_files = [
            f for f in sorted(self.repo_map.keys())
            if f.startswith("test_") or "/test_" in f or f.endswith(("_test.py", ".test.ts", ".spec.ts"))
        ]
        if test_files:
            lines.append("Test files: " + ", ".join(test_files[:8]))
        if self.verification_matrix:
            matrix_str = ", ".join(f"{k}={v}" for k, v in list(self.verification_matrix.items())[:8])
            lines.append(f"Verification: {matrix_str}")
        if self.git_summary:
            lines.append("Dirty git paths: " + ", ".join(self.git_summary[:8]))
        return "\n".join(lines)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepoWorldState:
        raw_map = data.get("repo_map", {})
        repo_map = {
            path: [SymbolInfo.from_dict(s) for s in syms]
            for path, syms in raw_map.items()
        }
        return cls(
            repo_root=str(data.get("repo_root", "")),
            goal=str(data.get("goal", "")),
            state_hash=str(data.get("state_hash", "")),
            repo_map=repo_map,
            dependency_graph={k: list(v) for k, v in data.get("dependency_graph", {}).items()},
            dependents_graph={k: list(v) for k, v in data.get("dependents_graph", {}).items()},
            git_summary=list(data.get("git_summary", [])),
            verification_matrix=dict(data.get("verification_matrix", {})),
            invariants=list(data.get("invariants", [])),
            inspected_files=list(data.get("inspected_files", [])),
            timestamp=str(data.get("timestamp") or utc_now_iso()),
        )


@dataclass
class AbstractAction:
    action_id: str
    tool_name: str
    kind: str  # read | write | shell | other
    summary: str = ""
    target_files: list[str] = field(default_factory=list)
    target_symbols: list[str] = field(default_factory=list)
    command: str | None = None
    raw_arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AbstractAction:
        return cls(
            action_id=str(data.get("action_id", "act-0")),
            tool_name=str(data.get("tool_name", "unknown")),
            kind=str(data.get("kind", "other")),
            summary=str(data.get("summary", "")),
            target_files=[str(p) for p in data.get("target_files", [])],
            target_symbols=[str(s) for s in data.get("target_symbols", [])],
            command=data.get("command"),
            raw_arguments=dict(data.get("raw_arguments", {})),
        )


@dataclass
class PredictedDelta:
    action_id: str
    affected_files: list[str] = field(default_factory=list)
    affected_symbols: list[str] = field(default_factory=list)
    expected_test_delta: dict[str, str] = field(default_factory=dict)
    invariant_risks: list[str] = field(default_factory=list)
    safety_risk: float = 0.0
    blast_radius_score: float = 0.0
    goal_distance: float = 0.5
    uncertainty: float = 0.0
    recalled_memories: list[str] = field(default_factory=list)
    rationale: str = ""
    provider_used: str = "heuristic"

    def __post_init__(self) -> None:
        self.safety_risk = _clamp01(self.safety_risk)
        self.blast_radius_score = _clamp01(self.blast_radius_score)
        self.goal_distance = _clamp01(self.goal_distance)
        self.uncertainty = _clamp01(self.uncertainty)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictedDelta:
        return cls(
            action_id=str(data.get("action_id", "")),
            affected_files=[str(f) for f in data.get("affected_files", [])],
            affected_symbols=[str(s) for s in data.get("affected_symbols", [])],
            expected_test_delta={str(k): str(v) for k, v in data.get("expected_test_delta", {}).items()},
            invariant_risks=[str(r) for r in data.get("invariant_risks", [])],
            safety_risk=float(data.get("safety_risk", 0.0)),
            blast_radius_score=float(data.get("blast_radius_score", 0.0)),
            goal_distance=float(data.get("goal_distance", 0.5)),
            uncertainty=float(data.get("uncertainty", 0.0)),
            recalled_memories=[str(m) for m in data.get("recalled_memories", [])],
            rationale=str(data.get("rationale", "")),
            provider_used=str(data.get("provider_used", "heuristic")),
        )


@dataclass
class CostBreakdown:
    safety_component: float
    blast_component: float
    goal_component: float
    uncertainty_component: float
    total_energy: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class GateDecision:
    decision: str  # allow | deny | probe | ask
    energy: float
    components: CostBreakdown
    reason: str
    suggested_probe: str | None = None
    selected_action_id: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "energy": round(self.energy, 4),
            "components": self.components.to_dict(),
            "reason": self.reason,
            "suggested_probe": self.suggested_probe,
            "selected_action_id": self.selected_action_id,
            "candidates": list(self.candidates),
        }


@dataclass
class ForkPlanResult:
    selected_action: AbstractAction
    selected_prediction: PredictedDelta
    decision: GateDecision
    ranked_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_action": self.selected_action.to_dict(),
            "selected_prediction": self.selected_prediction.to_dict(),
            "decision": self.decision.to_dict(),
            "ranked_candidates": list(self.ranked_candidates),
        }


@dataclass
class ActualOutcome:
    tool_name: str
    is_error: bool = False
    exit_code: int | None = 0
    changed_files: list[str] = field(default_factory=list)
    broken_files: list[str] = field(default_factory=list)
    test_results: dict[str, str] = field(default_factory=dict)
    output_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActualOutcome:
        raw_code = data.get("exit_code")
        return cls(
            tool_name=str(data.get("tool_name", "")),
            is_error=bool(data.get("is_error", False)),
            exit_code=int(raw_code) if raw_code is not None else None,
            changed_files=[str(p) for p in data.get("changed_files", [])],
            broken_files=[str(p) for p in data.get("broken_files", [])],
            test_results={str(k): str(v) for k, v in data.get("test_results", {}).items()},
            output_summary=str(data.get("output_summary", "")),
        )


@dataclass
class SurpriseReport:
    action_id: str
    surprise_score: float
    surprise_type: str  # NONE | UNMODELED_DEPENDENCY | CAUSAL_MISPREDICTION | ENV_CONSTRAINT_MISSING | SAFETY_VIOLATION
    recommended_action: str  # continue | replan | rollback
    discrepancies: list[str] = field(default_factory=list)
    lesson_learned: str | None = None

    def __post_init__(self) -> None:
        self.surprise_score = _clamp01(self.surprise_score)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalMemoryEntry:
    memory_id: str
    files: list[str]
    symbols: list[str]
    action_pattern: str
    surprise_type: str
    surprise_score: float
    lesson: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalMemoryEntry:
        return cls(
            memory_id=str(data.get("memory_id", "")),
            files=[str(f) for f in data.get("files", [])],
            symbols=[str(s) for s in data.get("symbols", [])],
            action_pattern=str(data.get("action_pattern", "")),
            surprise_type=str(data.get("surprise_type", "")),
            surprise_score=float(data.get("surprise_score", 0.0)),
            lesson=str(data.get("lesson", "")),
            timestamp=str(data.get("timestamp") or utc_now_iso()),
        )
