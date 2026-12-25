"""JEPAWorldModelEngine: orchestrates encode -> predict/gate -> calibrate per session."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import WorldModelConfig
from .cost import CostEvaluator
from .encoder import StateEncoder, normalize_repo_path
from .llm import HeuristicProvider, create_llm_provider
from .memory import WorldModelMemory
from .models import (
    AbstractAction,
    ActualOutcome,
    CausalMemoryEntry,
    ForkPlanResult,
    GateDecision,
    PredictedDelta,
    RepoWorldState,
    SurpriseReport,
)
from .predictor import HybridPredictor, normalize_action
from .shadow import ShadowCandidate, ShadowForkEvaluator, ShadowForkResult
from .surprise import SurpriseDetector

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class SessionContext:
    session_id: str
    world_state: RepoWorldState
    pending_predictions: dict[str, tuple[AbstractAction, PredictedDelta]] = field(default_factory=dict)
    last_surprise: SurpriseReport | None = None


class JEPAWorldModelEngine:
    """High-level facade coordinating StateEncoder, HybridPredictor, CostEvaluator, and SurpriseDetector."""

    def __init__(
        self,
        config: WorldModelConfig | None = None,
        state_dir: str | Path | None = None,
        persist_sessions: bool = False,
    ) -> None:
        self.config = config or WorldModelConfig.from_env()
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.persist_sessions = persist_sessions
        self.encoder = StateEncoder(max_files=self.config.max_indexed_files)
        self.llm_provider = create_llm_provider(self.config.llm)
        self.cost_evaluator = CostEvaluator(self.config.gate)
        self.surprise_detector = SurpriseDetector(self.config.gate)
        self._sessions: dict[str, SessionContext] = {}
        self._memories: dict[str, WorldModelMemory] = {}

    def _memory_for(self, repo_root: str | Path) -> WorldModelMemory:
        base = self.state_dir if self.state_dir is not None else (Path(repo_root).resolve() / ".jepa")
        key = base.as_posix()
        if key not in self._memories:
            self._memories[key] = WorldModelMemory(base)
        return self._memories[key]

    def _session_file(self, session_id: str, repo_root: str | Path) -> Path:
        base = self.state_dir if self.state_dir is not None else (Path(repo_root).resolve() / ".jepa")
        safe_id = _SAFE_SESSION_RE.sub("_", session_id or "default")[:64]
        return base / "sessions" / f"{safe_id}.json"

    def _save_session(self, ctx: SessionContext) -> None:
        if not self.persist_sessions:
            return
        sf = self._session_file(ctx.session_id, ctx.world_state.repo_root)
        sf.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": ctx.session_id,
            "world_state": ctx.world_state.to_dict(),
            "pending_predictions": {
                k: {"action": act.to_dict(), "prediction": pred.to_dict()}
                for k, (act, pred) in ctx.pending_predictions.items()
            },
            "last_surprise": ctx.last_surprise.to_dict() if ctx.last_surprise else None,
        }
        sf.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load_session(self, session_id: str, repo_root: str | Path) -> SessionContext | None:
        if session_id in self._sessions:
            return self._sessions[session_id]
        if not self.persist_sessions:
            return None
        sf = self._session_file(session_id, repo_root)
        if not sf.is_file():
            return None
        try:
            raw = json.loads(sf.read_text(encoding="utf-8"))
            ws = RepoWorldState.from_dict(raw["world_state"])
            pending: dict[str, tuple[AbstractAction, PredictedDelta]] = {}
            for k, item in raw.get("pending_predictions", {}).items():
                pending[k] = (
                    AbstractAction.from_dict(item["action"]),
                    PredictedDelta.from_dict(item["prediction"]),
                )
            ls_raw = raw.get("last_surprise")
            last_surprise = SurpriseReport(**ls_raw) if isinstance(ls_raw, dict) else None
            ctx = SessionContext(
                session_id=session_id,
                world_state=ws,
                pending_predictions=pending,
                last_surprise=last_surprise,
            )
            self._sessions[session_id] = ctx
            return ctx
        except Exception:
            return None

    def encode(
        self,
        session_id: str,
        repo_root: str | Path,
        goal: str = "",
        invariants: list[str] | None = None,
        verification_matrix: dict[str, str] | None = None,
        inspected_files: list[str] | None = None,
    ) -> RepoWorldState:
        existing = self._load_session(session_id, repo_root)
        merged_inspected = list(existing.world_state.inspected_files) if existing else []
        for f in inspected_files or []:
            norm = normalize_repo_path(f, Path(repo_root).resolve())
            if norm and norm not in merged_inspected:
                merged_inspected.append(norm)

        merged_goal = goal or (existing.world_state.goal if existing else "")
        merged_invariants = invariants if invariants is not None else (existing.world_state.invariants if existing else [])
        merged_matrix = dict(existing.world_state.verification_matrix) if existing else {}
        if verification_matrix:
            merged_matrix.update(verification_matrix)

        ws = self.encoder.encode(
            repo_root=repo_root,
            goal=merged_goal,
            invariants=merged_invariants,
            verification_matrix=merged_matrix,
            inspected_files=merged_inspected,
        )
        if existing:
            existing.world_state = ws
            ctx = existing
        else:
            ctx = SessionContext(session_id=session_id, world_state=ws)
            self._sessions[session_id] = ctx
        self._save_session(ctx)
        return ws

    def _ensure_session(self, session_id: str, repo_root: str | Path) -> SessionContext:
        ctx = self._load_session(session_id, repo_root)
        if ctx is None:
            self.encode(session_id=session_id, repo_root=repo_root)
            ctx = self._sessions[session_id]
        return ctx

    def mark_inspected(self, session_id: str, files: list[str], repo_root: str | Path) -> RepoWorldState:
        ctx = self._ensure_session(session_id, repo_root)
        root = Path(ctx.world_state.repo_root)
        for f in files:
            norm = normalize_repo_path(f, root)
            if norm and norm not in ctx.world_state.inspected_files:
                ctx.world_state.inspected_files.append(norm)
        ctx.world_state.inspected_files.sort()
        ctx.world_state.state_hash = self.encoder._compute_hash(ctx.world_state)
        self._save_session(ctx)
        return ctx.world_state

    def predict_and_gate(
        self,
        session_id: str,
        raw_action: dict[str, Any] | AbstractAction,
        repo_root: str | Path,
    ) -> tuple[AbstractAction, PredictedDelta, GateDecision]:
        ctx = self._ensure_session(session_id, repo_root)
        action = normalize_action(raw_action, ctx.world_state.repo_root)

        if action.kind == "read" and action.target_files:
            self.mark_inspected(session_id, action.target_files, ctx.world_state.repo_root)

        memory = self._memory_for(ctx.world_state.repo_root)
        pred_llm = self.llm_provider if self.config.use_llm_predictor else HeuristicProvider("local-fast-mode")
        predictor = HybridPredictor(llm_provider=pred_llm, memory=memory)
        prediction = predictor.predict(ctx.world_state, action)
        decision = self.cost_evaluator.evaluate(ctx.world_state, action, prediction)

        ctx.pending_predictions[action.action_id] = (action, prediction)
        self._save_session(ctx)
        return action, prediction, decision

    def cancel_prediction(self, session_id: str, action_id: str, repo_root: str = ".") -> bool:
        """Remove a pending prediction that was rejected pre-execution and will never be calibrated."""
        ctx = self._load_session(session_id, repo_root)
        if ctx is None:
            return False
        if action_id in ctx.pending_predictions:
            ctx.pending_predictions.pop(action_id, None)
            self._save_session(ctx)
            return True
        return False

    def plan_fork(
        self,
        session_id: str,
        raw_actions: list[dict[str, Any] | AbstractAction],
        repo_root: str | Path,
    ) -> ForkPlanResult:
        ctx = self._ensure_session(session_id, repo_root)
        actions = [normalize_action(a, ctx.world_state.repo_root) for a in raw_actions]
        memory = self._memory_for(ctx.world_state.repo_root)
        pred_llm = self.llm_provider if self.config.use_llm_predictor else HeuristicProvider("local-fast-mode")
        predictor = HybridPredictor(llm_provider=pred_llm, memory=memory)
        result = predictor.predict_fork(ctx.world_state, actions, self.cost_evaluator)
        ctx.pending_predictions[result.selected_action.action_id] = (
            result.selected_action,
            result.selected_prediction,
        )
        self._save_session(ctx)
        return result

    def calibrate(
        self,
        session_id: str,
        action_id: str,
        outcome_raw: dict[str, Any] | ActualOutcome,
        repo_root: str | Path,
    ) -> tuple[SurpriseReport, CausalMemoryEntry | None, RepoWorldState]:
        ctx = self._ensure_session(session_id, repo_root)
        outcome = (
            outcome_raw
            if isinstance(outcome_raw, ActualOutcome)
            else ActualOutcome.from_dict(outcome_raw)
        )

        if action_id in ctx.pending_predictions:
            action, prediction = ctx.pending_predictions.pop(action_id)
        else:
            action = AbstractAction(
                action_id=action_id,
                tool_name=outcome.tool_name,
                kind="other",
                summary=outcome.tool_name,
            )
            prediction = PredictedDelta(action_id=action_id)

        report, mem_entry = self.surprise_detector.compare(
            ctx.world_state, action, prediction, outcome
        )
        ctx.last_surprise = report

        memory = self._memory_for(ctx.world_state.repo_root)
        if mem_entry is not None:
            memory.record_lesson(mem_entry)
        memory.record_trajectory(
            {
                "session_id": session_id,
                "state_hash": ctx.world_state.state_hash,
                "action": action.to_dict(),
                "prediction": prediction.to_dict(),
                "outcome": outcome.to_dict(),
                "surprise": report.to_dict(),
            }
        )

        # Refresh verification matrix & state after mutating/shell action
        updated_matrix = dict(ctx.world_state.verification_matrix)
        updated_matrix.update(outcome.test_results)
        updated_ws = self.encode(
            session_id=session_id,
            repo_root=ctx.world_state.repo_root,
            verification_matrix=updated_matrix,
        )
        return report, mem_entry, updated_ws

    def get_last_surprise(self, session_id: str, repo_root: str | Path) -> SurpriseReport | None:
        ctx = self._load_session(session_id, repo_root)
        return ctx.last_surprise if ctx else None

    def list_memories(self, repo_root: str | Path) -> list[CausalMemoryEntry]:
        return self._memory_for(repo_root).load_lessons()

    def build_focused_brief(
        self,
        session_id: str,
        repo_root: str | Path,
        goal: str = "",
        test_output: str = "",
        max_files: int = 6,
        max_chars: int = 4500,
    ) -> tuple[str, list[str]]:
        ctx = self._ensure_session(session_id, repo_root)
        brief, surfaced = self.encoder.build_focused_brief(
            repo_root=ctx.world_state.repo_root,
            world_state=ctx.world_state,
            goal=goal or ctx.world_state.goal,
            test_output=test_output,
            max_files=max_files,
            max_chars=max_chars,
        )
        if surfaced:
            self.mark_inspected(session_id, surfaced, ctx.world_state.repo_root)
        memory = self._memory_for(ctx.world_state.repo_root)
        recalled = memory.recall(
            query_files=surfaced,
            query_symbols=[],
            query_text=goal or ctx.world_state.goal,
            top_k=3,
        )
        if recalled:
            mem_lines = [f"- [{m.surprise_type}] {m.lesson}" for m in recalled]
            brief = brief + "\n\n[Recalled Causal Lessons]\n" + "\n".join(mem_lines)
        return brief, surfaced

    def shadow_eval(
        self,
        session_id: str,
        repo_root: str | Path,
        candidates_raw: list[dict[str, Any] | ShadowCandidate],
        baseline_tests: dict[str, str] | None = None,
        auto_apply: bool = False,
    ) -> ShadowForkResult:
        ctx = self._ensure_session(session_id, repo_root)
        candidates = [
            c if isinstance(c, ShadowCandidate) else ShadowCandidate.from_dict(c)
            for c in candidates_raw
        ]
        evaluator = ShadowForkEvaluator()
        result = evaluator.evaluate_candidates(
            repo_root=ctx.world_state.repo_root,
            candidates=candidates,
            baseline_tests=baseline_tests or (ctx.world_state.verification_matrix or None),
            auto_apply=auto_apply,
        )

        memory = self._memory_for(ctx.world_state.repo_root)
        cand_map = {c.candidate_id: c for c in candidates}
        for outcome in result.outcomes:
            cand = cand_map.get(outcome.candidate_id)
            files = sorted(cand.file_edits.keys()) if cand else []
            memory.record_trajectory(
                {
                    "session_id": session_id,
                    "kind": "shadow_eval",
                    "state_hash": ctx.world_state.state_hash,
                    "candidate_id": outcome.candidate_id,
                    "summary": outcome.summary,
                    "files": files,
                    "syntax_ok": outcome.syntax_ok,
                    "all_passed": outcome.all_passed,
                    "regressed_tests": outcome.regressed_tests,
                    "energy": outcome.energy,
                    "applied": bool(result.applied and result.winner_id == outcome.candidate_id),
                }
            )
            if not outcome.syntax_ok or outcome.regressed_tests:
                lesson = (
                    f"Shadow evaluation caught regression in '{outcome.summary[:60]}' on {', '.join(files[:3])}: "
                    + (
                        f"broke {', '.join(outcome.regressed_tests[:3])}"
                        if outcome.regressed_tests
                        else outcome.error_summary[:120]
                    )
                )
                memory.record_lesson(
                    CausalMemoryEntry(
                        memory_id=f"shadow-{abs(hash((tuple(files), lesson))) % 10**10}",
                        files=files,
                        symbols=[],
                        action_pattern="shadow_eval",
                        surprise_type="CAUSAL_MISPREDICTION" if outcome.syntax_ok else "SAFETY_VIOLATION",
                        surprise_score=round(outcome.energy, 4),
                        lesson=lesson,
                    )
                )

        if result.applied and result.winner_id is not None:
            winner_out = next((o for o in result.outcomes if o.candidate_id == result.winner_id), None)
            new_matrix = {t: "pass" for t in winner_out.passed_tests} if winner_out else {}
            if winner_out:
                for t in winner_out.failed_tests:
                    new_matrix[t] = "fail"
            self.encode(
                session_id=session_id,
                repo_root=ctx.world_state.repo_root,
                verification_matrix=new_matrix,
            )

        return result
