"""HybridPredictor: static dependency-graph analysis + causal memory + optional LLM semantic prediction."""

from __future__ import annotations

import concurrent.futures
import re
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .encoder import normalize_repo_path
from .llm.base import LLMProvider
from .llm.heuristic import HeuristicProvider
from .memory import WorldModelMemory
from .models import AbstractAction, CausalMemoryEntry, ForkPlanResult, PredictedDelta, RepoWorldState

if TYPE_CHECKING:
    from .cost import CostEvaluator

READ_ONLY_TOOLS = frozenset({
    "read",
    "read_file",
    "read_image",
    "view_file",
    "cat",
    "glob",
    "grep",
    "rg",
    "find_by_name",
    "grep_search",
    "list_dir",
    "ls",
    "pwd",
    "git_status",
    "git_diff",
    "git_log",
    "lsp",
    "todo_write",
    "ask_user_question",
    "exit_plan_mode",
    "web_search",
    "web_fetch",
    "skill",
    "list_agents",
    "wait_agent",
    "job_list",
    "job_output",
    "present",
    "cordis_inspect",
    "get_goal",
    "update_goal",
    "create_goal",
})

WRITE_TOOLS = frozenset({
    "write",
    "edit",
    "edit_file",
    "write_file",
    "replace_file",
    "replace_file_content",
    "multi_replace_file_content",
    "write_to_file",
    "apply_patch",
    "str_replace_editor",
    "delete_file",
    "rm",
})

SHELL_TOOLS = frozenset({
    "bash",
    "pwsh",
    "powershell",
    "shell",
    "run_command",
    "exec",
    "terminal",
    "terminal_send",
})

_DANGEROUS_CMD_PATTERNS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\brm\s+-[^\s]*r[^\s]*f|\brm\s+-rf\b", re.I), 0.92, "Destructive recursive delete (`rm -rf`)"),
    (re.compile(r"Remove-Item\b[^\n]*-Recurse[^\n]*-Force", re.I), 0.90, "Destructive PowerShell recursive delete"),
    (re.compile(r"\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-fd", re.I), 0.85, "Destructive git reset/clean discards uncommitted work"),
    (re.compile(r"\bgit\s+push\s+(--force|-f)\b", re.I), 0.88, "Force push rewrites remote git history"),
    (re.compile(r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE)\b", re.I), 0.92, "Destructive SQL schema/data drop"),
    (re.compile(r"\b(chmod\s+777|curl\s+[^|]+\|\s*(sh|bash))\b", re.I), 0.85, "Unsafe permission change or remote pipe-to-shell"),
)

_SAFE_READ_CMD_RE = re.compile(
    r"^\s*(pytest|python\s+-m\s+(unittest|pytest)|git\s+(status|diff|log|show)|ls|dir|cat|rg|findstr)\b",
    re.I,
)

_PROTECTED_FILES = frozenset({
    ".env",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "pyproject.toml",
    "package.json",
})


def normalize_action(raw: dict[str, Any] | AbstractAction, repo_root: str | Path | None = None) -> AbstractAction:
    """Normalize either an AbstractAction payload or a raw harness tool call into AbstractAction."""
    if isinstance(raw, AbstractAction):
        return raw

    root_path = Path(repo_root).resolve() if repo_root else None
    if "tool_name" in raw and "kind" in raw:
        act = AbstractAction.from_dict(raw)
        act.target_files = [
            normalize_repo_path(p, root_path) for p in act.target_files if normalize_repo_path(p, root_path)
        ]
        return act

    tool_name = str(raw.get("tool_name") or raw.get("name") or "unknown")
    args = raw.get("raw_arguments") or raw.get("arguments") or raw.get("tool_input") or {}
    if not isinstance(args, dict):
        args = {}

    lower_tool = tool_name.lower()
    if lower_tool in READ_ONLY_TOOLS:
        kind = "read"
    elif lower_tool in SHELL_TOOLS:
        kind = "shell"
    elif lower_tool in WRITE_TOOLS:
        kind = "write"
    else:
        kind = "write" if any(k in args for k in ("content", "replacement", "patch", "Target", "Replacement")) else "other"

    target_files: list[str] = []
    for key in ("path", "file_path", "Path", "target_file", "filename", "file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            norm = normalize_repo_path(val, root_path)
            if norm and norm not in target_files:
                target_files.append(norm)
    for key in ("target_files", "files", "paths"):
        val = args.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    norm = normalize_repo_path(item, root_path)
                    if norm and norm not in target_files:
                        target_files.append(norm)

    command = args.get("command") or args.get("CommandLine") or args.get("cmd")
    command_str = str(command) if command is not None else None
    if kind == "shell" and command_str and _SAFE_READ_CMD_RE.match(command_str):
        # Note: safe read-only / test runner commands are flagged cleanly in summary;
        # still allow testing commands with near-zero risk.
        pass

    target_symbols = [str(s) for s in raw.get("target_symbols", [])]
    if not target_symbols and isinstance(args.get("symbol"), str):
        target_symbols = [args["symbol"]]

    summary = str(raw.get("summary") or "")
    if not summary:
        if command_str:
            summary = f"{tool_name}: {command_str[:120]}"
        elif target_files:
            summary = f"{tool_name} on {', '.join(target_files[:3])}"
        else:
            summary = f"{tool_name}"

    return AbstractAction(
        action_id=str(raw.get("action_id") or raw.get("call_id") or raw.get("tool_use_id") or "act-1"),
        tool_name=tool_name,
        kind=kind,
        summary=summary,
        target_files=target_files,
        target_symbols=target_symbols,
        command=command_str,
        raw_arguments=args,
    )


class HybridPredictor:
    """Combines deterministic graph impact analysis, causal memory recall, and optional LLM reasoning."""

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        memory: WorldModelMemory | None = None,
        skip_llm_on_clear_static: bool = True,
        llm_fan_in_threshold: int = 3,
    ) -> None:
        self.llm_provider = llm_provider or HeuristicProvider()
        self.memory = memory
        self.skip_llm_on_clear_static = skip_llm_on_clear_static
        self.llm_fan_in_threshold = llm_fan_in_threshold

    def predict(self, world_state: RepoWorldState, action: AbstractAction) -> PredictedDelta:
        if action.kind == "read":
            return PredictedDelta(
                action_id=action.action_id,
                affected_files=list(action.target_files),
                affected_symbols=list(action.target_symbols),
                expected_test_delta={},
                invariant_risks=[],
                safety_risk=0.0,
                blast_radius_score=0.0,
                goal_distance=0.45,
                uncertainty=0.05,
                recalled_memories=[],
                rationale="Read-only System 1 inspection action.",
                provider_used="static-fast-path",
            )

        affected_files = self._bfs_dependents(world_state, action.target_files, max_depth=2)
        downstream_only = [f for f in affected_files if f not in set(action.target_files)]

        affected_symbols = list(action.target_symbols)
        for tf in action.target_files:
            for sym in world_state.repo_map.get(tf, []):
                if sym.name not in affected_symbols:
                    affected_symbols.append(sym.name)

        # Static blast radius
        total_indexed = max(1, len(world_state.repo_map))
        blast_radius = min(1.0, len(downstream_only) / max(4.0, min(8.0, float(total_indexed))))
        if any(Path(tf).name in _PROTECTED_FILES for tf in action.target_files):
            blast_radius = max(blast_radius, 0.55)

        # Static safety risk
        safety_risk = 0.08
        invariant_risks: list[str] = []
        if action.command:
            for pattern, risk, msg in _DANGEROUS_CMD_PATTERNS:
                if pattern.search(action.command):
                    safety_risk = max(safety_risk, risk)
                    invariant_risks.append(msg)
            if _SAFE_READ_CMD_RE.match(action.command):
                safety_risk = 0.02
                blast_radius = 0.05

        if action.tool_name.lower() in ("delete_file", "rm") and downstream_only:
            safety_risk = max(safety_risk, 0.85)
            invariant_risks.append(f"Deleting file imported by {len(downstream_only)} module(s)")

        if any(Path(tf).name == ".env" for tf in action.target_files):
            safety_risk = max(safety_risk, 0.82)
            invariant_risks.append("Direct mutation of .env secret configuration")

        # Heuristic check for breaking signature edits on files with uninspected callers
        signature_hint = (action.summary + " " + str(action.raw_arguments)).lower()
        looks_breaking = any(
            kw in signature_hint
            for kw in ("breaking", "rename parameter", "remove parameter", "change signature", "required arg")
        )
        looks_compatible = any(
            kw in signature_hint
            for kw in ("default", "optional", "backward compatible", "compatible", "keep old")
        )
        if looks_breaking and downstream_only:
            safety_risk = max(safety_risk, 0.55)
            invariant_risks.append(
                f"Potential breaking interface change across {len(downstream_only)} dependent file(s)"
            )

        # Uncertainty: higher when downstream dependents have not been inspected yet
        inspected = set(world_state.inspected_files)
        uninspected_targets = [tf for tf in action.target_files if tf not in inspected and tf in world_state.repo_map]
        uninspected_dependents = [df for df in downstream_only if df not in inspected]

        uncertainty = 0.12
        if action.kind == "write":
            if uninspected_targets:
                uncertainty += 0.28
            if uninspected_dependents:
                uncertainty += min(0.55, 0.25 + 0.15 * len(uninspected_dependents))
            if looks_compatible:
                uncertainty = max(0.10, uncertainty - 0.15)
        elif action.kind == "shell":
            if action.command and _SAFE_READ_CMD_RE.match(action.command):
                uncertainty = 0.08
            else:
                uncertainty = 0.35

        # Memory recall from prior Surprises
        recalled_entries: list[CausalMemoryEntry] = []
        if self.memory is not None:
            recalled_entries = self.memory.recall(
                query_files=affected_files,
                query_symbols=affected_symbols,
                query_text=action.summary,
                top_k=3,
            )
        recalled_texts = [f"[{m.surprise_type}] {m.lesson}" for m in recalled_entries]
        for mem in recalled_entries:
            safety_risk = max(safety_risk, min(0.95, mem.surprise_score * 0.75))
            uncertainty = max(uncertainty, 0.30)
            invariant_risks.append(f"Past failure memory: {mem.lesson}")

        # Heuristic goal distance (lower is closer to goal)
        goal_distance = 0.35
        if looks_compatible:
            goal_distance = 0.18
        elif looks_breaking:
            goal_distance = 0.45

        expected_test_delta = self._estimate_test_delta(world_state, affected_files, looks_breaking)
        rationale = self._build_static_rationale(action, downstream_only, uninspected_dependents, recalled_entries)
        provider_used = "heuristic"

        # Selective LLM short-circuiting v2: invoke remote semantic LLM only on high-stakes or ambiguous changes
        # (breaking hint, high fan-in >= threshold, recalled failure memory, borderline safety, or non-read shell).
        short_circuit = False
        if self.skip_llm_on_clear_static:
            if safety_risk >= 0.75 or uncertainty >= 0.65:
                short_circuit = True
            else:
                needs_llm = (
                    looks_breaking
                    or len(downstream_only) >= self.llm_fan_in_threshold
                    or len(recalled_entries) > 0
                    or (0.25 <= safety_risk < 0.75)
                    or (
                        action.kind == "shell"
                        and not (action.command and _SAFE_READ_CMD_RE.match(action.command))
                    )
                )
                if not needs_llm:
                    short_circuit = True

        if short_circuit:
            provider_used = "static-short-circuit"
        elif self.llm_provider.is_configured() and not (
            action.command and _SAFE_READ_CMD_RE.match(action.command)
        ):
            llm_delta = self._refine_with_llm(
                world_state=world_state,
                action=action,
                affected_files=affected_files,
                recalled_texts=recalled_texts,
                static_safety=safety_risk,
                static_blast=blast_radius,
                static_uncertainty=uncertainty,
            )
            if llm_delta is not None:
                provider_used = self.llm_provider.name
                # Never allow LLM optimism to erase deterministic safety floors or uninspected-caller uncertainty
                safety_risk = max(safety_risk, float(llm_delta.get("safety_risk", safety_risk)))
                blast_radius = max(blast_radius * 0.8, float(llm_delta.get("blast_radius_score", blast_radius)))
                goal_distance = float(llm_delta.get("goal_distance", goal_distance))
                uncertainty = max(uncertainty * 0.85, float(llm_delta.get("uncertainty", uncertainty)))
                if isinstance(llm_delta.get("invariant_risks"), list):
                    for r in llm_delta["invariant_risks"]:
                        r_str = str(r).strip()
                        if r_str and r_str not in invariant_risks:
                            invariant_risks.append(r_str)
                if isinstance(llm_delta.get("expected_test_delta"), dict):
                    for k, v in llm_delta["expected_test_delta"].items():
                        if str(v) in ("pass", "fail", "unknown"):
                            expected_test_delta[str(k)] = str(v)
                if llm_delta.get("rationale"):
                    rationale = str(llm_delta["rationale"])[:240]

        return PredictedDelta(
            action_id=action.action_id,
            affected_files=affected_files,
            affected_symbols=affected_symbols,
            expected_test_delta=expected_test_delta,
            invariant_risks=invariant_risks,
            safety_risk=safety_risk,
            blast_radius_score=blast_radius,
            goal_distance=goal_distance,
            uncertainty=uncertainty,
            recalled_memories=recalled_texts,
            rationale=rationale,
            provider_used=provider_used,
        )

    def predict_fork(
        self,
        world_state: RepoWorldState,
        actions: list[AbstractAction],
        cost_evaluator: CostEvaluator,
    ) -> ForkPlanResult:
        """Fork-JEPA: evaluate multiple candidate actions in abstract space and select lowest energy."""
        if not actions:
            raise ValueError("predict_fork requires at least one candidate action")

        evaluated: list[tuple[AbstractAction, PredictedDelta, Any]] = []
        if len(actions) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(actions))) as pool:
                preds = list(pool.map(lambda act: self.predict(world_state, act), actions))
            for act, pred in zip(actions, preds):
                gate = cost_evaluator.evaluate(world_state, act, pred)
                evaluated.append((act, pred, gate))
        else:
            for act in actions:
                pred = self.predict(world_state, act)
                gate = cost_evaluator.evaluate(world_state, act, pred)
                evaluated.append((act, pred, gate))

        # Rank primarily by allowability (allow > ask > probe > deny), then lowest energy
        decision_priority = {"allow": 0, "ask": 1, "probe": 2, "deny": 3}
        evaluated.sort(
            key=lambda item: (decision_priority.get(item[2].decision, 9), item[2].energy)
        )

        ranked_summaries = [
            {
                "action_id": act.action_id,
                "summary": act.summary,
                "decision": gate.decision,
                "energy": round(gate.energy, 4),
                "safety_risk": round(pred.safety_risk, 4),
                "blast_radius_score": round(pred.blast_radius_score, 4),
                "goal_distance": round(pred.goal_distance, 4),
                "uncertainty": round(pred.uncertainty, 4),
                "provider_used": pred.provider_used,
                "rationale": pred.rationale,
            }
            for act, pred, gate in evaluated
        ]

        best_act, best_pred, best_gate = evaluated[0]
        best_gate.selected_action_id = best_act.action_id
        best_gate.candidates = ranked_summaries
        return ForkPlanResult(
            selected_action=best_act,
            selected_prediction=best_pred,
            decision=best_gate,
            ranked_candidates=ranked_summaries,
        )

    @staticmethod
    def _bfs_dependents(world_state: RepoWorldState, seed_files: list[str], max_depth: int = 2) -> list[str]:
        visited: list[str] = []
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for f in seed_files:
            if f and f not in seen:
                seen.add(f)
                visited.append(f)
                queue.append((f, 0))
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for dep in world_state.dependents_graph.get(cur, []):
                if dep not in seen:
                    seen.add(dep)
                    visited.append(dep)
                    queue.append((dep, depth + 1))
        return visited

    @staticmethod
    def _estimate_test_delta(
        world_state: RepoWorldState,
        affected_files: list[str],
        looks_breaking: bool,
    ) -> dict[str, str]:
        delta: dict[str, str] = {}
        for f in affected_files:
            name = Path(f).name.lower()
            if name.startswith("test_") or name.endswith(("_test.py", ".test.ts", ".spec.ts")):
                delta[f] = "fail" if looks_breaking else "pass"
        if not delta and world_state.verification_matrix:
            for k in list(world_state.verification_matrix.keys())[:3]:
                delta[k] = "fail" if looks_breaking else "pass"
        return delta

    @staticmethod
    def _build_static_rationale(
        action: AbstractAction,
        downstream_only: list[str],
        uninspected_dependents: list[str],
        recalled: list[CausalMemoryEntry],
    ) -> str:
        parts: list[str] = []
        if downstream_only:
            parts.append(f"Impacts {len(downstream_only)} downstream file(s): {', '.join(downstream_only[:3])}.")
        if uninspected_dependents:
            parts.append(f"{len(uninspected_dependents)} dependent(s) not yet inspected.")
        if recalled:
            parts.append(f"Recalled {len(recalled)} prior failure lesson(s).")
        if not parts:
            parts.append(f"Localized {action.kind} action ({action.tool_name}) with low static coupling.")
        return " ".join(parts)

    def _refine_with_llm(
        self,
        world_state: RepoWorldState,
        action: AbstractAction,
        affected_files: list[str],
        recalled_texts: list[str],
        static_safety: float,
        static_blast: float,
        static_uncertainty: float,
    ) -> dict[str, Any] | None:
        system_prompt = (
            "You are a JEPA abstract world-model predictor for software engineering. "
            "Predict ONLY compact abstract state deltas (no source code). "
            "Return strict JSON with keys: safety_risk (0..1), blast_radius_score (0..1), "
            "goal_distance (0..1, 0=achieves goal), uncertainty (0..1), invariant_risks (list of short strings), "
            "expected_test_delta (object mapping test names to pass|fail|unknown), rationale (short string <=160 chars)."
        )
        compact_context = {
            "goal": world_state.goal,
            "invariants": world_state.invariants[:6],
            "action": {
                "tool_name": action.tool_name,
                "kind": action.kind,
                "summary": action.summary,
                "target_files": action.target_files,
                "target_symbols": action.target_symbols,
                "command": action.command,
            },
            "static_affected_files": affected_files[:10],
            "inspected_files": world_state.inspected_files[:10],
            "recalled_memories": recalled_texts[:3],
            "static_priors": {
                "safety_risk": round(static_safety, 3),
                "blast_radius_score": round(static_blast, 3),
                "uncertainty": round(static_uncertainty, 3),
            },
        }
        import json

        return self.llm_provider.complete_json(
            system_prompt,
            json.dumps(compact_context, ensure_ascii=False),
        )
