"""H-JEPA Macro Planner: architectural target selection, contract extraction, and milestones."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .encoder import normalize_repo_path
from .llm.base import LLMProvider
from .models import RepoWorldState


@dataclass
class MacroMilestone:
    milestone_id: str
    description: str
    files: list[str] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MacroPlan:
    target_files: list[str] = field(default_factory=list)
    root_causes: list[str] = field(default_factory=list)
    contract_checklist: list[str] = field(default_factory=list)
    milestones: list[MacroMilestone] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_files": list(self.target_files),
            "root_causes": list(self.root_causes),
            "contract_checklist": list(self.contract_checklist),
            "milestones": [m.to_dict() for m in self.milestones],
            "elapsed_sec": self.elapsed_sec,
        }


def _is_test_path(path: str) -> bool:
    return path.startswith(("tests/", "test_")) or "/test_" in path or path.endswith(("_test.py", ".test.ts", ".spec.ts"))


def discover_active_core_files(
    world_state: RepoWorldState,
    max_files: int = 6,
) -> list[str]:
    """Deterministically find active non-test core files reachable from tests or high fan-in."""
    test_files = [p for p in world_state.repo_map if _is_test_path(p)]
    reachable: list[str] = []
    seen: set[str] = set()
    queue = list(test_files)
    while queue:
        cur = queue.pop(0)
        for dep in world_state.dependency_graph.get(cur, []):
            if dep in seen or dep not in world_state.repo_map:
                continue
            seen.add(dep)
            if not _is_test_path(dep) and not dep.endswith("__init__.py"):
                reachable.append(dep)
            queue.append(dep)

    # Also include non-test files imported by reachable modules or with non-zero fan-in
    if not reachable:
        ranked = sorted(
            (
                p
                for p in world_state.repo_map
                if not _is_test_path(p) and not p.endswith("__init__.py") and p.endswith(".py")
            ),
            key=lambda p: (
                -len(world_state.dependents_graph.get(p, [])),
                -len(world_state.repo_map.get(p, [])),
                p,
            ),
        )
        return ranked[:max_files]

    # Include sibling modules inside the same core package directory (e.g., rx/errors.py alongside rx/node.py)
    core_pkgs = {
        p.rsplit("/", 1)[0]
        for p in reachable
        if "/" in p and not p.startswith("services/")
    }
    for p in sorted(world_state.repo_map):
        if p in seen or _is_test_path(p) or p.endswith("__init__.py") or not p.endswith(".py"):
            continue
        if "/" in p and p.rsplit("/", 1)[0] in core_pkgs:
            seen.add(p)
            reachable.append(p)

    # Sort reachable: core modules (higher fan-in / more symbols) first, excluding pure pass-through facades last
    reachable.sort(
        key=lambda p: (
            p.startswith("services/"),
            -len(world_state.dependents_graph.get(p, [])),
            -len(world_state.repo_map.get(p, [])),
            p,
        )
    )
    return reachable[:max_files]


class MacroPlanner:
    """Upper-level H-JEPA planner working over repository topology and failure signatures."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    def build_plan(
        self,
        repo_root: str | Path,
        world_state: RepoWorldState,
        focused_brief: str,
        test_output: str,
        goal: str,
        invariants: list[str],
        active_files_content: dict[str, str] | None = None,
    ) -> MacroPlan:
        t0 = time.perf_counter()
        root = Path(repo_root).resolve()
        fallback_targets = discover_active_core_files(world_state, max_files=5)

        if not self.llm_provider.is_configured():
            return MacroPlan(
                target_files=fallback_targets,
                root_causes=["Fix failing verification tests while preserving all module contracts."],
                contract_checklist=list(invariants),
                milestones=[
                    MacroMilestone(
                        milestone_id="m1",
                        description="Fix core modules and preserve downstream caller invariants",
                        files=fallback_targets,
                        invariants=list(invariants),
                    )
                ],
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        system_prompt = (
            "You are the H-JEPA Macro Planner for a coding agent.\n"
            "Analyze the repository graph, failing tests, and core modules to produce a crisp "
            "architectural plan BEFORE any code is edited.\n\n"
            "Return strictly ONE JSON object with keys:\n"
            "{\n"
            '  "target_files": ["relative/path.py", ...],  // 1 to 5 existing NON-TEST core source files to edit\n'
            '  "root_causes": ["concise architectural defect 1", ...],\n'
            '  "contract_checklist": ["deep domain invariant / edge case to satisfy", ...],  // 5-8 items\n'
            '  "milestones": [{"milestone_id": "m1", "description": "...", "files": [...], "invariants": [...]}]\n'
            "}\n"
            "Rules:\n"
            "- Never include test files in target_files unless the goal explicitly asks to modify tests.\n"
            "- Include subtle unstated domain invariants (e.g., boundary values, idempotency, exception rollback, "
            "early cutoff, 3-valued logic, commit ordering, lexical closure sharing, cycle safety) in contract_checklist.\n"
            "- Output strict JSON only."
        )

        trimmed_active = {k: v[:4500] for k, v in list((active_files_content or {}).items())[:6]}
        user_payload = {
            "goal": goal,
            "invariants": invariants,
            "focused_brief": focused_brief[:3500],
            "initial_failing_test_output": test_output[-1200:],
            "candidate_core_files": fallback_targets,
            "active_source_files": trimmed_active,
        }

        raw = self.llm_provider.complete_json(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
        )
        if not isinstance(raw, dict):
            return MacroPlan(
                target_files=fallback_targets,
                root_causes=[],
                contract_checklist=list(invariants),
                milestones=[
                    MacroMilestone(
                        milestone_id="m1",
                        description="Repair core modules",
                        files=fallback_targets,
                        invariants=list(invariants),
                    )
                ],
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        raw_targets = raw.get("target_files") if isinstance(raw.get("target_files"), list) else []
        valid_targets: list[str] = []
        for item in raw_targets:
            norm = normalize_repo_path(str(item), root)
            if norm in world_state.repo_map and not _is_test_path(norm) and norm not in valid_targets:
                valid_targets.append(norm)
        if not valid_targets:
            valid_targets = fallback_targets

        root_causes = [str(x).strip() for x in (raw.get("root_causes") or []) if str(x).strip()][:6]
        checklist = [str(x).strip() for x in (raw.get("contract_checklist") or []) if str(x).strip()][:10]
        for inv in invariants:
            if inv and inv not in checklist:
                checklist.append(inv)

        milestones: list[MacroMilestone] = []
        for idx, m in enumerate(raw.get("milestones") or [], start=1):
            if not isinstance(m, dict):
                continue
            m_files = [
                normalize_repo_path(str(f), root)
                for f in (m.get("files") or valid_targets)
                if normalize_repo_path(str(f), root) in world_state.repo_map
            ]
            milestones.append(
                MacroMilestone(
                    milestone_id=str(m.get("milestone_id") or f"m{idx}"),
                    description=str(m.get("description") or ""),
                    files=m_files or list(valid_targets),
                    invariants=[str(x) for x in (m.get("invariants") or [])],
                )
            )
        if not milestones:
            milestones.append(
                MacroMilestone(
                    milestone_id="m1",
                    description="Implement full root-cause fix across target modules",
                    files=list(valid_targets),
                    invariants=list(checklist),
                )
            )

        return MacroPlan(
            target_files=valid_targets[:5],
            root_causes=root_causes,
            contract_checklist=checklist,
            milestones=milestones[:3],
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
