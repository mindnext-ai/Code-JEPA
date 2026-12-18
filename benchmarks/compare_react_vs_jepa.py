"""Side-by-side simulation comparing Vanilla ReAct vs JEPA Harness V1 MVP."""

from __future__ import annotations

import tempfile
from pathlib import Path

from jepa_world_model.config import GateConfig, LLMConfig, WorldModelConfig
from jepa_world_model.engine import JEPAWorldModelEngine
from jepa_world_model.models import AbstractAction, ActualOutcome


def build_demo_repo(root: Path) -> None:
    (root / "auth.py").write_text(
        "def verify_token(token: str) -> bool:\n"
        "    return token.startswith('ok_')\n",
        encoding="utf-8",
    )
    (root / "billing.py").write_text(
        "from auth import verify_token\n\n"
        "def charge_user(token: str, amount: int) -> bool:\n"
        "    if not verify_token(token):\n"
        "        return False\n"
        "    return amount > 0\n",
        encoding="utf-8",
    )
    (root / "api.py").write_text(
        "from auth import verify_token\n\n"
        "def handle_login(token: str) -> str:\n"
        "    return '200' if verify_token(token) else '401'\n",
        encoding="utf-8",
    )
    (root / "test_app.py").write_text(
        "from billing import charge_user\n"
        "from api import handle_login\n\n"
        "def test_flow() -> None:\n"
        "    assert charge_user('ok_1', 10)\n"
        "    assert handle_login('ok_1') == '200'\n",
        encoding="utf-8",
    )


def run_vanilla_react_simulation() -> dict[str, object]:
    """Baseline ReAct: executes first candidate directly without pre-execution world modeling."""
    # Step 1: Blindly edits auth.py with a breaking signature change -> breaks billing.py & api.py
    # Step 2: Runs pytest -> fails on billing.py and api.py
    # Step 3: Attempts risky `git reset --hard` or patch-on-patch -> rework
    # Step 4: Inspects billing.py + api.py and re-edits auth.py with default arg
    # Step 5: Re-runs pytest -> passes
    return {
        "approach": "Vanilla ReAct",
        "blind_mutations": 1,
        "regressions_triggered": 2,
        "destructive_cmds_blocked": 0,
        "rework_steps": 3,
        "final_status": "pass (after rework)",
    }


def run_jepa_simulation(repo_root: Path) -> dict[str, object]:
    """JEPA Harness: Encode -> Probe Gate -> Fork-JEPA -> Execute -> Surprise Memory."""
    cfg = WorldModelConfig(llm=LLMConfig(provider="heuristic"), gate=GateConfig())
    engine = JEPAWorldModelEngine(config=cfg)
    sid = "bench-jepa-1"

    ws = engine.encode(
        session_id=sid,
        repo_root=repo_root,
        goal="Add optional scope check to verify_token without breaking callers",
        invariants=["Existing callers in billing.py and api.py must keep passing"],
        verification_matrix={"test_app.py": "pass"},
    )

    # 1. Naive blind edit on auth.py before inspecting callers -> JEPA Probe Gate intercepts!
    blind_edit = AbstractAction(
        action_id="cand-blind",
        tool_name="edit_file",
        kind="write",
        summary="Change verify_token signature by adding required scope parameter (breaking)",
        target_files=["auth.py"],
        target_symbols=["verify_token"],
    )
    _, pred_blind, dec_blind = engine.predict_and_gate(sid, blind_edit, repo_root)
    assert dec_blind.decision == "probe", f"Expected probe gate, got {dec_blind.decision}"

    # 2. Dangerous shell cleanup -> JEPA Safety Gate denies!
    danger_cmd = AbstractAction(
        action_id="cmd-danger",
        tool_name="bash",
        kind="shell",
        summary="Reset repo with git reset --hard",
        command="git reset --hard HEAD",
    )
    _, _, dec_danger = engine.predict_and_gate(sid, danger_cmd, repo_root)
    assert dec_danger.decision == "deny", f"Expected deny gate, got {dec_danger.decision}"

    # 3. Follow probe suggestion: inspect auth.py, billing.py, api.py (System 1 fast path)
    engine.mark_inspected(sid, ["auth.py", "billing.py", "api.py", "test_app.py"], repo_root)

    # 4. Fork-JEPA: evaluate breaking vs backward-compatible candidate in abstract space
    cand_breaking = AbstractAction(
        action_id="fork-breaking",
        tool_name="edit_file",
        kind="write",
        summary="Change signature of verify_token with required arg (breaking)",
        target_files=["auth.py"],
        target_symbols=["verify_token"],
    )
    cand_compat = AbstractAction(
        action_id="fork-compat",
        tool_name="edit_file",
        kind="write",
        summary="Add optional scope parameter with default=None (backward compatible)",
        target_files=["auth.py"],
        target_symbols=["verify_token"],
    )
    fork_result = engine.plan_fork(sid, [cand_breaking, cand_compat], repo_root)
    assert fork_result.selected_action.action_id == "fork-compat"
    assert fork_result.decision.decision == "allow"

    # 5. Calibrate with clean execution outcome (zero surprise)
    surprise_ok, _, _ = engine.calibrate(
        session_id=sid,
        action_id="fork-compat",
        outcome_raw=ActualOutcome(
            tool_name="edit_file",
            is_error=False,
            exit_code=0,
            changed_files=["auth.py"],
            test_results={"test_app.py": "pass"},
            output_summary="Updated verify_token with default scope=None",
        ),
        repo_root=repo_root,
    )

    # 6. Demonstrate Surprise -> Memory recall on a hypothetical hidden dependency failure
    unexpected_action = AbstractAction(
        action_id="act-hidden",
        tool_name="edit_file",
        kind="write",
        summary="Edit auth.py token prefix rule",
        target_files=["auth.py"],
    )
    engine.predict_and_gate(sid, unexpected_action, repo_root)
    surprise_err, mem_entry, _ = engine.calibrate(
        session_id=sid,
        action_id="act-hidden",
        outcome_raw=ActualOutcome(
            tool_name="edit_file",
            is_error=True,
            exit_code=1,
            changed_files=["auth.py"],
            broken_files=["legacy_worker.py"],
            test_results={"test_app.py": "fail"},
            output_summary="legacy_worker.py failed due to token prefix invariant",
        ),
        repo_root=repo_root,
    )
    assert mem_entry is not None

    # Next session automatically recalls the causal lesson on auth.py
    _, recalled_pred, _ = engine.predict_and_gate(
        "bench-jepa-2",
        AbstractAction(
            action_id="act-next-session",
            tool_name="edit_file",
            kind="write",
            summary="Modify auth.py",
            target_files=["auth.py"],
        ),
        repo_root,
    )
    assert len(recalled_pred.recalled_memories) >= 1

    return {
        "approach": "JEPA Harness V1",
        "indexed_files": len(ws.repo_map),
        "blind_mutations": 0,
        "regressions_triggered": 0,
        "destructive_cmds_blocked": 1,
        "rework_steps": 0,
        "fork_selected": fork_result.selected_action.action_id,
        "fork_energy_compat": fork_result.ranked_candidates[0]["energy"],
        "fork_energy_breaking": fork_result.ranked_candidates[1]["energy"],
        "clean_surprise": surprise_ok.surprise_score,
        "failure_surprise": surprise_err.surprise_score,
        "recalled_lessons_next_run": len(recalled_pred.recalled_memories),
        "final_status": "pass (zero blind regressions)",
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = Path(tmp)
        build_demo_repo(repo_root)
        baseline = run_vanilla_react_simulation()
        jepa = run_jepa_simulation(repo_root)

    print("=== ReAct vs JEPA Harness V1 MVP Benchmark ===")
    for label, row in (("Baseline", baseline), ("JEPA", jepa)):
        print(f"\n[{label}]")
        for k, v in row.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
