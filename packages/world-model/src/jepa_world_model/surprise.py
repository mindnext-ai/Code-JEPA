"""SurpriseDetector: computes prediction error D(z_hat, z_real) and distills causal memory."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import GateConfig
from .encoder import normalize_repo_path
from .models import (
    AbstractAction,
    ActualOutcome,
    CausalMemoryEntry,
    PredictedDelta,
    RepoWorldState,
    SurpriseReport,
)


class SurpriseDetector:
    """Compares predicted abstract delta against actual execution outcome."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

    def compare(
        self,
        world_state: RepoWorldState,
        action: AbstractAction,
        prediction: PredictedDelta,
        outcome: ActualOutcome,
    ) -> tuple[SurpriseReport, CausalMemoryEntry | None]:
        root = Path(world_state.repo_root) if world_state.repo_root else None
        discrepancies: list[str] = []
        score = 0.0
        surprise_type = "NONE"

        expected_files = set(prediction.affected_files) | set(action.target_files)
        actual_changed = {normalize_repo_path(p, root) for p in outcome.changed_files if normalize_repo_path(p, root)}
        actual_broken = {normalize_repo_path(p, root) for p in outcome.broken_files if normalize_repo_path(p, root)}

        # 1. Check unmodeled broken or changed dependencies
        unexpected_broken = sorted(actual_broken - expected_files)
        if unexpected_broken:
            score += 0.50
            surprise_type = "UNMODELED_DEPENDENCY"
            discrepancies.append(f"Unexpected breakage outside predicted footprint: {', '.join(unexpected_broken)}")
        elif actual_broken:
            # Broken even inside predicted footprint when not expected
            score += 0.35
            surprise_type = "CAUSAL_MISPREDICTION"
            discrepancies.append(f"Breakage in predicted files: {', '.join(sorted(actual_broken))}")

        unexpected_changed = sorted(actual_changed - expected_files)
        if unexpected_changed:
            score += 0.25
            if surprise_type == "NONE":
                surprise_type = "UNMODELED_DEPENDENCY"
            discrepancies.append(f"Unexpected modified files: {', '.join(unexpected_changed)}")

        # 2. Check test regressions vs expected_test_delta
        for test_name, actual_status in outcome.test_results.items():
            expected_status = prediction.expected_test_delta.get(test_name)
            if actual_status == "fail" and expected_status != "fail":
                score += 0.45
                if surprise_type == "NONE":
                    surprise_type = "CAUSAL_MISPREDICTION"
                discrepancies.append(
                    f"Test '{test_name}' failed unexpectedly (predicted={expected_status or 'pass/unknown'})"
                )

        # 3. Check execution / environment errors
        if outcome.is_error or (outcome.exit_code is not None and outcome.exit_code != 0):
            summary_lower = outcome.output_summary.lower()
            if any(tok in summary_lower for tok in ("permission", "not found", "command not found", "missing env", "no module")):
                score += 0.45
                if surprise_type == "NONE":
                    surprise_type = "ENV_CONSTRAINT_MISSING"
            else:
                score += 0.30
                if surprise_type == "NONE":
                    surprise_type = "CAUSAL_MISPREDICTION"
            discrepancies.append(
                f"Tool '{outcome.tool_name}' returned error (exit_code={outcome.exit_code}): {outcome.output_summary[:140]}"
            )

        score = min(1.0, score)
        if score >= self.config.surprise_rollback:
            recommended_action = "rollback"
        elif score >= self.config.surprise_replan:
            recommended_action = "replan"
        else:
            recommended_action = "continue"

        lesson_learned: str | None = None
        memory_entry: CausalMemoryEntry | None = None
        if score >= self.config.surprise_replan:
            involved_files = sorted(expected_files | actual_changed | actual_broken)
            lesson_learned = (
                f"Action '{action.summary[:80]}' caused {surprise_type} (score={score:.2f}): "
                + "; ".join(discrepancies[:2])
            )
            mem_id = hashlib.sha1(
                f"{surprise_type}|{'|'.join(involved_files)}|{lesson_learned}".encode("utf-8")
            ).hexdigest()[:12]
            memory_entry = CausalMemoryEntry(
                memory_id=f"mem-{mem_id}",
                files=involved_files,
                symbols=list(prediction.affected_symbols[:8]),
                action_pattern=f"{action.tool_name}:{action.kind}",
                surprise_type=surprise_type,
                surprise_score=round(score, 4),
                lesson=lesson_learned,
            )

        report = SurpriseReport(
            action_id=action.action_id,
            surprise_score=round(score, 4),
            surprise_type=surprise_type,
            recommended_action=recommended_action,
            discrepancies=discrepancies,
            lesson_learned=lesson_learned,
        )
        return report, memory_entry
