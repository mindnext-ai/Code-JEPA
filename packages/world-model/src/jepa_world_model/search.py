"""H-JEPA Parallel Shadow Tree Search with Counterfactual Probes & Snapshot Backtracking (Code-JEPA V3)."""

from __future__ import annotations

import concurrent.futures
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import WorldModelConfig
from .counterfactual import (
    CF_PROBE_DIR,
    CF_STRESS_REL_PATH,
    CounterfactualProbeSuite,
    CounterfactualProbeSynthesizer,
    extract_probe_method_sources,
)
from .encoder import normalize_repo_path
from .engine import JEPAWorldModelEngine
from .features import (
    V5_ACTION_DIM,
    V5_STATE_DIM,
    V5_STRUCT_ACTION_DIM,
    V5_STRUCT_STATE_DIM,
    V6_ACTION_DIM,
    V6_STATE_DIM,
    extract_action_features,
    extract_state_features,
    extract_v4_action_features,
    extract_v4_state_features,
    extract_v5_action_features,
    extract_v5_state_features,
    extract_v5_struct_action_features,
    extract_v5_struct_state_features,
    extract_v6_action_features,
    extract_v6_state_features,
)
from .llm.base import LLMProvider
from .models import CausalMemoryEntry
from .neural_jepa import CodeJEPAModel
from .planner import MacroPlan, MacroPlanner, _is_test_path, discover_active_core_files
from .shadow import ShadowCandidate, ShadowForkEvaluator, ShadowOutcome, _copy_repo_to_shadow, _resolve_jailed, run_shadow_tests


@dataclass
class SnapshotState:
    round_idx: int
    files_snapshot: dict[str, str]
    energy: float
    pub_passed: bool
    pub_pass_count: int
    pub_total: int
    cf_all_passed: bool
    cf_pass_count: int
    cf_total: int
    outcome: ShadowOutcome | None = None

    def rank_key(self) -> tuple[bool, bool, float, int]:
        """Lower is strictly better: public pass > cf all pass > lower energy > more cf passes."""
        return (
            not self.pub_passed,
            not self.cf_all_passed,
            self.energy,
            -self.cf_pass_count,
        )


def _normalize_single_fork_response(
    raw: Any,
    candidate_id: str,
    allowed_non_test_paths: set[str],
    root: Path,
) -> ShadowCandidate | None:
    """Parse one compact JSON fork proposal into a ShadowCandidate."""
    if not isinstance(raw, dict):
        return None

    summary = str(raw.get("summary") or raw.get("rationale") or candidate_id).strip()
    edits_raw = raw.get("edits")
    if not isinstance(edits_raw, dict):
        edits_raw = raw.get("file_edits")
    if not isinstance(edits_raw, dict):
        edits_raw = raw.get("files")

    edits: dict[str, str] = {}
    if isinstance(edits_raw, dict):
        for k, v in edits_raw.items():
            if not isinstance(v, str) or not v.strip():
                continue
            try:
                resolved = _resolve_jailed(root, str(k))
            except ValueError:
                continue
            rel = normalize_repo_path(str(resolved), root)
            # Protect existing test files unless explicitly allowed
            if rel.startswith("tests/") and rel not in allowed_non_test_paths:
                continue
            if rel.startswith(f"{CF_PROBE_DIR}/"):
                continue
            edits[rel] = v
    elif isinstance(raw.get("path"), str) and isinstance(raw.get("content"), str) and raw["content"].strip():
        try:
            resolved = _resolve_jailed(root, raw["path"])
            rel = normalize_repo_path(str(resolved), root)
            if not rel.startswith("tests/") or rel in allowed_non_test_paths:
                edits[rel] = raw["content"]
        except ValueError:
            pass

    if not edits:
        return None
    return ShadowCandidate(candidate_id=candidate_id, summary=summary, file_edits=edits)


class ShadowTreeSearcher:
    """Orchestrates Code-JEPA V3: Macro Plan + Counterfactual Probes + Parallel Fork Tree Search."""

    def __init__(
        self,
        coder_provider: LLMProvider,
        world_model_config: WorldModelConfig | None = None,
        state_dir: str | Path | None = None,
        max_rounds: int = 4,
        fork_width: int = 2,
        shadow_timeout_sec: float = 15.0,
        parallel_llm: bool = False,
        neural_jepa_weights: str | Path | None = None,
        latent_energy_weight: float = 0.15,
        latent_prune_top_k: int | None = None,
        enable_adversarial_stress_gate: bool = False,
        mode_name: str = "jepa_v3",
    ) -> None:
        self.coder_provider = coder_provider
        self.world_model_config = world_model_config or WorldModelConfig.from_env()
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.max_rounds = max(1, int(max_rounds))
        self.fork_width = max(1, min(3, int(fork_width)))
        self.shadow_timeout_sec = shadow_timeout_sec
        self.parallel_llm = parallel_llm
        self.neural_jepa_weights = Path(neural_jepa_weights) if neural_jepa_weights is not None else None
        self.latent_energy_weight = max(0.0, min(0.5, float(latent_energy_weight)))
        self.latent_prune_top_k = latent_prune_top_k
        self.enable_adversarial_stress_gate = bool(enable_adversarial_stress_gate)
        self.mode_name = mode_name
        self._neural_model: CodeJEPAModel | None = None
        if self.neural_jepa_weights is not None and self.neural_jepa_weights.is_file():
            self._neural_model = CodeJEPAModel.load(self.neural_jepa_weights)

    def _uses_v5_neural(self) -> bool:
        if self._neural_model is None:
            return False
        dims = (self._neural_model.cfg.state_dim, self._neural_model.cfg.action_dim)
        return dims in (
            (V5_STATE_DIM, V5_ACTION_DIM),
            (V5_STRUCT_STATE_DIM, V5_STRUCT_ACTION_DIM),
            (V6_STATE_DIM, V6_ACTION_DIM),
        )

    def _extract_neural_state(
        self,
        root: Path,
        ws: Any,
        pub_results: dict[str, str],
        focus_files: list[str],
    ) -> list[float]:
        if self._neural_model is not None:
            dims = (self._neural_model.cfg.state_dim, self._neural_model.cfg.action_dim)
            if dims == (V6_STATE_DIM, V6_ACTION_DIM):
                return extract_v6_state_features(root, ws, pub_results=pub_results, focus_files=focus_files)
            if dims == (V5_STATE_DIM, V5_ACTION_DIM):
                return extract_v5_state_features(root, ws, pub_results=pub_results, focus_files=focus_files)
            if dims == (V5_STRUCT_STATE_DIM, V5_STRUCT_ACTION_DIM):
                return extract_v5_struct_state_features(root, ws, pub_results=pub_results, focus_files=focus_files)
        return extract_v4_state_features(root, ws, pub_results=pub_results, focus_files=focus_files)

    def _extract_neural_action(
        self,
        root: Path,
        ws: Any,
        file_edits: dict[str, str],
        active_core: list[str],
    ) -> list[float]:
        if self._neural_model is not None:
            dims = (self._neural_model.cfg.state_dim, self._neural_model.cfg.action_dim)
            if dims == (V6_STATE_DIM, V6_ACTION_DIM):
                return extract_v6_action_features(root, ws, file_edits, active_core_files=active_core)
            if dims == (V5_STATE_DIM, V5_ACTION_DIM):
                return extract_v5_action_features(root, ws, file_edits, active_core_files=active_core)
            if dims == (V5_STRUCT_STATE_DIM, V5_STRUCT_ACTION_DIM):
                return extract_v5_struct_action_features(root, ws, file_edits, active_core_files=active_core)
        return extract_v4_action_features(root, ws, file_edits, active_core_files=active_core)

    def _read_files_map(self, root: Path, rel_paths: list[str], max_chars: int = 12000) -> dict[str, str]:
        out: dict[str, str] = {}
        for rel in rel_paths:
            fpath = root / rel
            if fpath.is_file():
                out[rel] = fpath.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return out

    def _apply_files(self, root: Path, files_map: dict[str, str]) -> None:
        for rel, content in files_map.items():
            target = _resolve_jailed(root, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def _append_paired_forks(
        self,
        memory_dir: Path,
        session_id: str,
        task_name: str,
        round_idx: int,
        state_features: list[float],
        candidates: list[ShadowCandidate],
        outcomes: list[ShadowOutcome],
        action_feats_by_id: dict[str, list[float]],
    ) -> int:
        """Persist paired (better, worse) fork transitions for R3/V4 Fork-JEPA Critic training."""
        memory_dir.mkdir(parents=True, exist_ok=True)
        out_path = memory_dir / "paired_forks.jsonl"
        cand_map = {c.candidate_id: c for c in candidates}
        written = 0
        # Outcomes are already sorted best -> worst
        with out_path.open("a", encoding="utf-8") as fh:
            for i in range(len(outcomes)):
                for j in range(i + 1, len(outcomes)):
                    pos = outcomes[i]
                    neg = outcomes[j]
                    # Only record informative pairs with distinct quality/energy
                    if (
                        pos.energy == neg.energy
                        and pos.all_passed == neg.all_passed
                        and pos.cf_all_passed == neg.cf_all_passed
                        and pos.syntax_ok == neg.syntax_ok
                    ):
                        continue
                    rec = {
                        "session_id": session_id,
                        "task_name": task_name,
                        "round": round_idx,
                        "state_features": state_features,
                        "pos_id": pos.candidate_id,
                        "neg_id": neg.candidate_id,
                        "pos_files": sorted(cand_map[pos.candidate_id].file_edits.keys()) if pos.candidate_id in cand_map else [],
                        "neg_files": sorted(cand_map[neg.candidate_id].file_edits.keys()) if neg.candidate_id in cand_map else [],
                        "action_pos_features": action_feats_by_id.get(pos.candidate_id, []),
                        "action_neg_features": action_feats_by_id.get(neg.candidate_id, []),
                        "energy_pos": pos.energy,
                        "energy_neg": neg.energy,
                        "pub_pos": pos.all_passed,
                        "pub_neg": neg.all_passed,
                        "cf_pos": pos.cf_all_passed,
                        "cf_neg": neg.cf_all_passed,
                        "cf_score_pos": [len(pos.cf_passed_tests), len(pos.cf_passed_tests) + len(pos.cf_failed_tests)],
                        "cf_score_neg": [len(neg.cf_passed_tests), len(neg.cf_passed_tests) + len(neg.cf_failed_tests)],
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
        return written

    def _propose_single_fork(
        self,
        angle: str,
        candidate_id: str,
        goal: str,
        invariants: list[str],
        macro_plan: MacroPlan,
        current_files: dict[str, str],
        caller_files: dict[str, str],
        public_test_files: dict[str, str],
        public_failure_output: str,
        cf_feedback_text: str,
        rejected_lessons: list[str],
        round_idx: int,
    ) -> tuple[ShadowCandidate | None, str | None]:
        angle_guidance = (
            "Angle A (Principled Architecture): Design a clean, mathematically sound, full-system "
            "implementation across the target files that satisfies every item in contract_checklist "
            "and eliminates the root causes cleanly."
            if angle == "architectural"
            else "Angle B (Adversarial Hardening): Design a maximally defensive implementation that "
            "explicitly guards subtle edge cases, exception/crash recovery (try/finally), ordering/commutativity, "
            "early cutoff, cycle safety, isolation, and every failing counterfactual probe."
        )

        system_prompt = (
            "You are a specialist Code-JEPA V3 software engineer proposing ONE complete, self-contained fix.\n"
            f"{angle_guidance}\n\n"
            "Return strictly ONE JSON object:\n"
            "{\n"
            '  "summary": "concise summary of your fix",\n'
            '  "edits": {\n'
            '    "relative/path.py": "COMPLETE VALID PYTHON FILE CONTENT"\n'
            "  }\n"
            "}\n"
            "Rules:\n"
            "- Only edit source files needed to solve the problem (do NOT modify files under tests/).\n"
            "- Every file in `edits` MUST contain complete, syntactically valid Python code (no ellipses or placeholders).\n"
            "- Preserve all public class/function/exception names and caller signatures.\n"
            "- If counterfactual_probe_feedback is present, treat those failing assertions as concrete "
            "bug counterexamples and make sure your code satisfies them alongside all public tests.\n"
            "- Output strict JSON only."
        )

        user_payload: dict[str, Any] = {
            "round": round_idx,
            "goal": goal,
            "invariants": invariants,
            "macro_plan": {
                "target_files": macro_plan.target_files,
                "root_causes": macro_plan.root_causes,
                "contract_checklist": macro_plan.contract_checklist,
            },
            "current_target_files": current_files,
            "downstream_caller_files": caller_files,
            "public_test_files": public_test_files,
        }
        if public_failure_output:
            user_payload["failing_public_test_output"] = public_failure_output[-1200:]
        if cf_feedback_text:
            user_payload["counterfactual_probe_feedback"] = cf_feedback_text[:3500]
        if rejected_lessons:
            user_payload["previous_failed_attempts_to_avoid"] = rejected_lessons[-4:]

        raw = self.coder_provider.complete_json(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
        )
        diag = getattr(self.coder_provider, "last_error", None)
        return raw, diag  # normalized by caller

    def run(
        self,
        repo_root: str | Path,
        task_name: str,
        goal: str,
        invariants: list[str] | None = None,
        session_id: str | None = None,
    ) -> Any:
        # Local import to avoid circular dependency with runner.RunMetrics
        from .runner import RunMetrics, run_repo_tests

        t0 = time.perf_counter()
        root = Path(repo_root).resolve()
        sid = session_id or f"jepa_v3-{task_name}"
        invs = list(invariants or [])

        engine = JEPAWorldModelEngine(
            config=self.world_model_config,
            state_dir=self.state_dir,
        )
        memory = engine._memory_for(root)

        # Baseline public test run
        base_pub_ok, _, baseline_tests, baseline_out = run_repo_tests(root)
        last_known_tests: dict[str, str] = dict(baseline_tests)

        ws = engine.encode(
            session_id=sid,
            repo_root=root,
            goal=goal,
            invariants=invs,
            verification_matrix=baseline_tests,
        )
        focused_brief, surfaced = engine.build_focused_brief(
            session_id=sid,
            repo_root=root,
            goal=goal,
            test_output=baseline_out,
            max_files=8,
            max_chars=6000,
        )

        # Discover active core source files & public test files (strictly excluding decoys)
        active_core = discover_active_core_files(ws, max_files=8)
        for sf in surfaced:
            if sf in ws.repo_map and not _is_test_path(sf) and not sf.endswith("__init__.py") and sf not in active_core:
                active_core.append(sf)
        active_core = active_core[:8]

        pub_test_paths = sorted(p for p in ws.repo_map if _is_test_path(p))[:3]
        active_files_content = self._read_files_map(root, active_core, max_chars=7000)
        pub_test_content = self._read_files_map(root, pub_test_paths, max_chars=3000)

        # Step 0: Run MacroPlanner and CounterfactualProbeSynthesizer
        # Sequential by default to prevent gateway/proxy concurrent TLS EOFs; parallel if explicitly enabled.
        planner = MacroPlanner(self.coder_provider)
        probe_synth = CounterfactualProbeSynthesizer(self.coder_provider, timeout_sec=self.shadow_timeout_sec)

        coder_calls = 0
        error_msg: str | None = None

        if self.parallel_llm:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as step0_pool:
                fut_plan = step0_pool.submit(
                    planner.build_plan,
                    root,
                    ws,
                    focused_brief,
                    baseline_out,
                    goal,
                    invs,
                    active_files_content,
                )
                fut_cf = step0_pool.submit(
                    probe_synth.synthesize,
                    root,
                    goal,
                    invs,
                    focused_brief,
                    active_files_content,
                    pub_test_content,
                )
                macro_plan: MacroPlan = fut_plan.result()
                cf_suite: CounterfactualProbeSuite = fut_cf.result()
            if self.coder_provider.is_configured():
                coder_calls += 2
        else:
            macro_plan = planner.build_plan(
                root,
                ws,
                focused_brief,
                baseline_out,
                goal,
                invs,
                active_files_content,
            )
            if self.coder_provider.is_configured():
                coder_calls += 1
            step0_plan_err = getattr(self.coder_provider, "last_error", None)
            if step0_plan_err and any(
                k in step0_plan_err.lower()
                for k in ("winerror 10060", "winerror 10061", "getaddrinfo", "connection refused")
            ):
                cf_suite = CounterfactualProbeSuite()
            else:
                cf_suite = probe_synth.synthesize(
                    root,
                    goal,
                    invs,
                    focused_brief,
                    active_files_content,
                    pub_test_content,
                )
                if self.coder_provider.is_configured():
                    coder_calls += 1

        if self.coder_provider.is_configured():
            # Detect hard API network unreachable immediately on Step 0
            step0_err = getattr(self.coder_provider, "last_error", None)
            if step0_err and (
                any(k in step0_err.lower() for k in ("winerror 10060", "winerror 10061", "getaddrinfo", "connection refused"))
                or (not cf_suite.is_valid and not macro_plan.root_causes)
            ):
                error_msg = f"Coder LLM failed repeatedly ({step0_err})"

        cf_shadow_files = cf_suite.to_shadow_files()
        combined_probe_code = cf_suite.probe_code
        base_target_files = dict(active_files_content)
        stress_gate_executed = False
        cf_total = len(cf_suite.method_names)
        cf_base_pass = sum(1 for st in cf_suite.baseline_results.values() if st == "pass")
        current_cf_results: dict[str, str] = dict(cf_suite.baseline_results)

        # Preload full contents of MacroPlan target_files + direct callers + same-package siblings (e.g. errors.py)
        target_files = list(macro_plan.target_files)
        target_pkgs = {tf.rsplit("/", 1)[0] for tf in target_files if "/" in tf}
        caller_paths: list[str] = []
        for sib in sorted(ws.repo_map):
            if (
                "/" in sib
                and sib.rsplit("/", 1)[0] in target_pkgs
                and not _is_test_path(sib)
                and not sib.endswith("__init__.py")
                and sib not in target_files
                and sib not in caller_paths
            ):
                caller_paths.append(sib)
        for tf in target_files:
            for caller in ws.dependents_graph.get(tf, []):
                if caller in ws.repo_map and not _is_test_path(caller) and caller not in target_files and caller not in caller_paths:
                    caller_paths.append(caller)
            for dep in ws.dependency_graph.get(tf, []):
                if dep in ws.repo_map and not _is_test_path(dep) and dep not in target_files and dep not in caller_paths:
                    caller_paths.append(dep)
        caller_paths = caller_paths[:6]

        allowed_targets = set(target_files) | set(active_core)
        initial_snapshot_files = self._read_files_map(root, sorted(allowed_targets), max_chars=200000)

        best_snapshot = SnapshotState(
            round_idx=0,
            files_snapshot=dict(initial_snapshot_files),
            energy=1.0,
            pub_passed=base_pub_ok,
            pub_pass_count=sum(1 for v in baseline_tests.values() if v == "pass"),
            pub_total=len(baseline_tests),
            cf_all_passed=(cf_total > 0 and cf_base_pass == cf_total),
            cf_pass_count=cf_base_pass,
            cf_total=cf_total,
            outcome=None,
        )
        snapshot_stack: list[SnapshotState] = [best_snapshot]

        shadow_eval = ShadowForkEvaluator(timeout_sec=self.shadow_timeout_sec)
        mutations = 0
        test_runs = 1
        test_failures = 0 if base_pub_ok else 1
        static_short_circuits = 0
        fork_calls = 0
        shadow_rejections = 0
        auto_rollbacks = 0
        steps = 1  # Step 0 counts as step 1
        rejected_lessons: list[str] = []
        cf_feedback_text = ""
        public_failure_output = baseline_out if not base_pub_ok else ""
        stagnant_rounds = 0
        consecutive_llm_errors = 0

        # If initial baseline already had failing CF probes, surface their summaries as initial guidance
        if cf_suite.is_valid:
            failing_init_cf = sorted(k for k, v in cf_suite.baseline_results.items() if v != "pass")
            if failing_init_cf:
                cf_feedback_text = (
                    f"Initial counterfactual probes failing ({len(failing_init_cf)}/{cf_total}): "
                    f"{', '.join(failing_init_cf)}\n"
                    + extract_probe_method_sources(cf_suite.probe_code, failing_init_cf[:4])
                )

        angles = ["architectural", "adversarial-hardening", "architectural"][: self.fork_width]

        if error_msg is None:
            for round_idx in range(1, self.max_rounds + 1):
                steps += 1
                current_target_contents = self._read_files_map(root, target_files, max_chars=8000)
                caller_contents = self._read_files_map(root, caller_paths, max_chars=2500)

                # Extract pre-action numerical state features for paired-fork dataset
                ws = engine.encode(
                    session_id=sid,
                    repo_root=root,
                    verification_matrix=last_known_tests,
                )
                pre_state_feats = extract_state_features(
                    repo_root=root,
                    world_state=ws,
                    pub_results=last_known_tests,
                    cf_results=current_cf_results,
                    focus_files=target_files,
                )

                # Diverse candidate generation (sequential LLM calls by default; parallel shadow eval below)
                round_angles = (
                    ["adversarial-hardening"]
                    if (stress_gate_executed and best_snapshot.pub_passed)
                    else angles
                )
                raw_proposals: list[tuple[str, Any, str | None]] = []
                if not self.parallel_llm or len(round_angles) == 1:
                    for idx, ang in enumerate(round_angles, start=1):
                        cid = f"r{round_idx}-c{idx}"
                        raw_obj, diag = self._propose_single_fork(
                            angle=ang,
                            candidate_id=cid,
                            goal=goal,
                            invariants=invs,
                            macro_plan=macro_plan,
                            current_files=current_target_contents,
                            caller_files=caller_contents,
                            public_test_files=pub_test_content,
                            public_failure_output=public_failure_output,
                            cf_feedback_text=cf_feedback_text,
                            rejected_lessons=rejected_lessons,
                            round_idx=round_idx,
                        )
                        raw_proposals.append((cid, raw_obj, diag))
                        coder_calls += 1
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_angles)) as fork_pool:
                        futs = []
                        for idx, ang in enumerate(round_angles, start=1):
                            cid = f"r{round_idx}-c{idx}"
                            futs.append(
                                (
                                    cid,
                                    fork_pool.submit(
                                        self._propose_single_fork,
                                        ang,
                                        cid,
                                        goal,
                                        invs,
                                        macro_plan,
                                        current_target_contents,
                                        caller_contents,
                                        pub_test_content,
                                        public_failure_output,
                                        cf_feedback_text,
                                        rejected_lessons,
                                        round_idx,
                                    ),
                                )
                            )
                        for cid, fut in futs:
                            raw_obj, diag = fut.result()
                            raw_proposals.append((cid, raw_obj, diag))
                            coder_calls += 1

                candidates: list[ShadowCandidate] = []
                last_diag: str | None = None
                for cid, raw_obj, diag in raw_proposals:
                    if diag:
                        last_diag = diag
                    cand = _normalize_single_fork_response(raw_obj, cid, allowed_targets, root)
                    if cand is not None:
                        candidates.append(cand)

                if not candidates:
                    consecutive_llm_errors += 1
                    shadow_rejections += 1
                    rejected_lessons.append(
                        f"Round {round_idx}: LLM returned no valid file edits ({last_diag or 'empty/invalid JSON'})."
                    )
                    if consecutive_llm_errors >= 2:
                        if not best_snapshot.pub_passed:
                            error_msg = f"Coder LLM failed repeatedly ({last_diag or 'no valid candidate edits'})"
                        break
                    continue

                consecutive_llm_errors = 0
                fork_calls += 1

                # Compute numerical action features for every proposed candidate BEFORE applying
                action_feats_by_id = {
                    c.candidate_id: extract_action_features(root, ws, c.file_edits)
                    for c in candidates
                }
                latent_scores: dict[str, float] = {}
                neural_state_vec: list[float] = []
                neural_action_vecs: dict[str, list[float]] = {}
                if self._neural_model is not None:
                    neural_state_vec = self._extract_neural_state(
                        root,
                        ws,
                        pub_results=last_known_tests,
                        focus_files=target_files,
                    )
                    for c in candidates:
                        xa_vec = self._extract_neural_action(
                            root,
                            ws,
                            c.file_edits,
                            active_core=active_core,
                        )
                        neural_action_vecs[c.candidate_id] = xa_vec
                        lat_e, _ = self._neural_model.predict_energy(neural_state_vec, xa_vec)
                        latent_scores[c.candidate_id] = lat_e
                    if (
                        self.latent_prune_top_k is not None
                        and self.latent_prune_top_k >= 1
                        and len(candidates) > self.latent_prune_top_k
                    ):
                        candidates.sort(key=lambda c: latent_scores.get(c.candidate_id, 0.5))
                        pruned_count = len(candidates) - self.latent_prune_top_k
                        candidates = candidates[: self.latent_prune_top_k]
                        static_short_circuits += pruned_count

                # Evaluate candidates in parallel isolated shadow sandboxes (public + counterfactual probes)
                shadow_res = shadow_eval.evaluate_candidates(
                    repo_root=root,
                    candidates=candidates,
                    baseline_tests=last_known_tests,
                    auto_apply=False,
                    counterfactual_files=cf_shadow_files or None,
                    baseline_cf_tests=current_cf_results if cf_shadow_files else None,
                    cf_start_dir=CF_PROBE_DIR,
                )
                test_runs += len(candidates)
                test_failures += sum(1 for o in shadow_res.outcomes if not o.all_passed)

                # V4 Tri-Term Composite Energy blending + Surprise logging
                if self._neural_model is not None and latent_scores:
                    w_lat = self.latent_energy_weight
                    v4_surprise_path = memory.state_dir / "v4_surprise.jsonl"
                    memory.state_dir.mkdir(parents=True, exist_ok=True)
                    with v4_surprise_path.open("a", encoding="utf-8") as sfh:
                        for o in shadow_res.outcomes:
                            lat_e = latent_scores.get(o.candidate_id, 0.5)
                            raw_shadow_e = o.energy
                            o.energy = min(1.0, round((1.0 - w_lat) * raw_shadow_e + w_lat * lat_e, 4))
                            sfh.write(
                                json.dumps(
                                    {
                                        "session_id": sid,
                                        "mode": self.mode_name,
                                        "task_name": task_name,
                                        "round": round_idx,
                                        "candidate_id": o.candidate_id,
                                        "pub_passed": o.all_passed,
                                        "cf_all_passed": o.cf_all_passed,
                                        "latent_energy": round(lat_e, 6),
                                        "shadow_energy": raw_shadow_e,
                                        "composite_energy": o.energy,
                                        "surprise_gap": round(abs(raw_shadow_e - lat_e), 6),
                                        "neural_state_dim": len(neural_state_vec),
                                        "x_s_neural": neural_state_vec,
                                        "x_a_neural": neural_action_vecs.get(o.candidate_id, []),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    shadow_res.outcomes.sort(
                        key=lambda o: (
                            not o.syntax_ok,
                            len(o.regressed_tests),
                            not o.all_passed,
                            not o.cf_all_passed,
                            o.energy,
                        )
                    )

                # Record trajectories & paired-fork transitions for R3/V4 neural training
                cand_map = {c.candidate_id: c for c in candidates}
                for o in shadow_res.outcomes:
                    c = cand_map.get(o.candidate_id)
                    memory.record_trajectory(
                        {
                            "session_id": sid,
                            "kind": "v3_shadow_fork",
                            "round": round_idx,
                            "state_hash": ws.state_hash,
                            "candidate_id": o.candidate_id,
                            "summary": o.summary,
                            "files": sorted(c.file_edits.keys()) if c else [],
                            "syntax_ok": o.syntax_ok,
                            "all_passed": o.all_passed,
                            "cf_all_passed": o.cf_all_passed,
                            "cf_passed": len(o.cf_passed_tests),
                            "cf_failed": len(o.cf_failed_tests),
                            "regressed_tests": o.regressed_tests,
                            "energy": o.energy,
                        }
                    )
                self._append_paired_forks(
                    memory_dir=memory.state_dir,
                    session_id=sid,
                    task_name=task_name,
                    round_idx=round_idx,
                    state_features=pre_state_feats,
                    candidates=candidates,
                    outcomes=shadow_res.outcomes,
                    action_feats_by_id=action_feats_by_id,
                )
                # Always log per-candidate numeric transitions for R3/V4 LeJEPA+SIGReg training
                trans_path = memory.state_dir / "v3_transitions.jsonl"
                memory.state_dir.mkdir(parents=True, exist_ok=True)
                with trans_path.open("a", encoding="utf-8") as tfh:
                    for o in shadow_res.outcomes:
                        tot_cf = len(o.cf_passed_tests) + len(o.cf_failed_tests)
                        tfh.write(
                            json.dumps(
                                {
                                    "session_id": sid,
                                    "task_name": task_name,
                                    "round": round_idx,
                                    "candidate_id": o.candidate_id,
                                    "state_features": pre_state_feats,
                                    "action_features": action_feats_by_id.get(o.candidate_id, []),
                                    "energy": o.energy,
                                    "syntax_ok": o.syntax_ok,
                                    "pub_passed": o.all_passed,
                                    "cf_passed": o.cf_all_passed,
                                    "cf_ratio": (len(o.cf_passed_tests) / tot_cf) if tot_cf > 0 else 1.0,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                top_out = shadow_res.outcomes[0]
                top_cand = cand_map[top_out.candidate_id]
                top_cf_pass = len(top_out.cf_passed_tests)
                top_cf_tot = len(top_out.cf_passed_tests) + len(top_out.cf_failed_tests)
                print(
                    f"   [{task_name}] round={round_idx} forks={len(candidates)} pub={top_out.all_passed} "
                    f"cf={top_cf_pass}/{top_cf_tot} energy={top_out.energy}",
                    flush=True,
                )
                top_snap_rank = (
                    not top_out.all_passed,
                    not top_out.cf_all_passed,
                    top_out.energy,
                    -top_cf_pass,
                )

                # Accept winner if syntax_ok, zero public regressions, and improves on best_snapshot
                can_accept = (
                    shadow_res.winner_id is not None
                    and top_out.syntax_ok
                    and len(top_out.regressed_tests) == 0
                    and (top_snap_rank < best_snapshot.rank_key() or (round_idx == 1 and top_out.all_passed))
                )

                if can_accept:
                    self._apply_files(root, top_cand.file_edits)
                    mutations += len(top_cand.file_edits)
                    for edited_rel in top_cand.file_edits:
                        if edited_rel not in target_files and not edited_rel.startswith("tests/"):
                            target_files.append(edited_rel)
                        allowed_targets.add(edited_rel)

                    for t in top_out.passed_tests:
                        last_known_tests[t] = "pass"
                    for t in top_out.failed_tests:
                        last_known_tests[t] = "fail"
                    for t in top_out.cf_passed_tests:
                        current_cf_results[t] = "pass"
                    for t in top_out.cf_failed_tests:
                        current_cf_results[t] = "fail"

                    new_files_snap = dict(best_snapshot.files_snapshot)
                    new_files_snap.update(top_cand.file_edits)
                    best_snapshot = SnapshotState(
                        round_idx=round_idx,
                        files_snapshot=new_files_snap,
                        energy=top_out.energy,
                        pub_passed=top_out.all_passed,
                        pub_pass_count=len(top_out.passed_tests),
                        pub_total=len(top_out.passed_tests) + len(top_out.failed_tests),
                        cf_all_passed=top_out.cf_all_passed,
                        cf_pass_count=top_cf_pass,
                        cf_total=top_cf_tot,
                        outcome=top_out,
                    )
                    snapshot_stack.append(best_snapshot)
                    stagnant_rounds = 0

                    # Early convergence (with optional V6 Anti-Circular Adversarial Stress-Probe Gate)
                    if top_out.all_passed and top_out.cf_all_passed:
                        if (
                            self.enable_adversarial_stress_gate
                            and not stress_gate_executed
                            and round_idx < self.max_rounds
                            and self.coder_provider.is_configured()
                        ):
                            stress_gate_executed = True
                            stress_suite = probe_synth.synthesize_stress_probes(
                                root,
                                goal,
                                invs,
                                focused_brief,
                                base_target_files,
                                pub_test_content,
                                existing_probe_names=cf_suite.method_names,
                            )
                            coder_calls += 1
                            if stress_suite.is_valid:
                                import sys as _sys
                                import tempfile as _tempfile

                                with _tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as _stmp:
                                    _sdir = Path(_stmp)
                                    _copy_repo_to_shadow(root, _sdir)
                                    for _sp_rel, _sp_src in stress_suite.to_shadow_files().items():
                                        _sp_tgt = _resolve_jailed(_sdir, _sp_rel)
                                        _sp_tgt.parent.mkdir(parents=True, exist_ok=True)
                                        _sp_tgt.write_text(_sp_src, encoding="utf-8")
                                    _stress_mod = CF_STRESS_REL_PATH[:-3].replace("/", ".")
                                    _s_ok, _, _s_parsed, _s_out = run_shadow_tests(
                                        _sdir,
                                        verify_cmd=[_sys.executable, "-B", "-m", "unittest", _stress_mod, "-v"],
                                        timeout_sec=self.shadow_timeout_sec,
                                    )
                                test_runs += 1
                                cf_shadow_files[f"{CF_PROBE_DIR}/__init__.py"] = ""
                                cf_shadow_files[CF_STRESS_REL_PATH] = stress_suite.probe_code
                                combined_probe_code = "\n\n".join(
                                    part for part in (combined_probe_code, stress_suite.probe_code) if part
                                )
                                current_cf_results.update(_s_parsed)
                                cf_total += len(stress_suite.method_names)
                                failing_preview = sorted(k for k, v in _s_parsed.items() if v != "pass") if not _s_ok else []
                                print(f"   [{task_name}] stress_gate ok={_s_ok} failing={failing_preview}", flush=True)

                                if _s_ok:
                                    break

                                # Stress gate caught a post-pass Mirage: keep pub_passed snapshot intact, trigger repair round!
                                best_snapshot.cf_all_passed = False
                                best_snapshot.cf_pass_count += sum(1 for v in _s_parsed.values() if v == "pass")
                                best_snapshot.cf_total = cf_total
                                failing_stress = sorted(k for k, v in _s_parsed.items() if v != "pass")
                                if not failing_stress:
                                    failing_stress = list(stress_suite.method_names[:4])
                                memory.record_trajectory(
                                    {
                                        "session_id": sid,
                                        "kind": "v6_stress_gate_mirage_caught",
                                        "round": round_idx,
                                        "failing_stress_probes": failing_stress,
                                    }
                                )
                                public_failure_output = ""
                                cf_feedback_text = (
                                    f"ADVERSARIAL STRESS GATE MIRAGE DETECTED: Your patch passed public tests and Step-0 probes, "
                                    f"but FAILED {len(failing_stress)}/{len(stress_suite.method_names)} adversarial 2nd-order stress probes: "
                                    f"{', '.join(failing_stress)}.\n\n"
                                    f"Failing stress probe tracebacks:\n{_s_out[-1600:]}\n\n"
                                    f"Failing stress probe test code:\n"
                                    + extract_probe_method_sources(combined_probe_code, failing_stress[:4])
                                )
                                continue
                        break

                    # Otherwise prepare targeted counterexample feedback for next refinement round
                    public_failure_output = "" if top_out.all_passed else top_out.error_summary
                    if top_out.cf_failed_tests and combined_probe_code:
                        cf_feedback_text = (
                            f"PUBLIC MIRAGE WARNING: Your patch passed public tests={top_out.all_passed}, "
                            f"but FAILED {len(top_out.cf_failed_tests)}/{top_cf_tot} independent counterfactual probes: "
                            f"{', '.join(top_out.cf_failed_tests)}.\n\n"
                            f"Failing probe tracebacks:\n{top_out.cf_error_summary[-1400:]}\n\n"
                            f"Failing probe test code:\n"
                            + extract_probe_method_sources(combined_probe_code, top_out.cf_failed_tests[:4])
                        )
                    elif not top_out.all_passed:
                        cf_feedback_text = ""
                else:
                    # Backtrack / keep best_snapshot intact and record high-surprise lesson
                    shadow_rejections += 1
                    stagnant_rounds += 1
                    self._apply_files(root, best_snapshot.files_snapshot)
                    auto_rollbacks += 1

                    lesson = (
                        f"Round {round_idx} rejected (best candidate energy={top_out.energy}, "
                        f"syntax_ok={top_out.syntax_ok}, pub_passed={top_out.all_passed}, "
                        f"cf_failed={top_out.cf_failed_tests[:4]}): "
                        + (top_out.error_summary or top_out.cf_error_summary)[:240]
                    )
                    rejected_lessons.append(lesson)
                    memory.record_lesson(
                        CausalMemoryEntry(
                            memory_id=f"v3-rej-{abs(hash((sid, round_idx, lesson))) % 10**10}",
                            files=sorted(top_cand.file_edits.keys()),
                            symbols=[],
                            action_pattern="v3_tree_search",
                            surprise_type="CAUSAL_MISPREDICTION" if top_out.syntax_ok else "SAFETY_VIOLATION",
                            surprise_score=round(top_out.energy, 4),
                            lesson=lesson,
                        )
                    )

                    if not top_out.all_passed and top_out.error_summary:
                        public_failure_output = top_out.error_summary
                    if top_out.cf_failed_tests and cf_suite.is_valid:
                        cf_feedback_text = (
                            f"Counterfactual probes still failing ({', '.join(top_out.cf_failed_tests)}):\n"
                            f"{top_out.cf_error_summary[-1000:]}\n\n"
                            + extract_probe_method_sources(cf_suite.probe_code, top_out.cf_failed_tests[:4])
                        )

                    # Stop cleanly if public tests already pass and 2 refinement rounds cannot improve CF probes further
                    if best_snapshot.pub_passed and stagnant_rounds >= 2:
                        break

        # Final real-repo public verification (never touches _jepa_cf_probes)
        final_passed, _, final_parsed, _ = run_repo_tests(root)
        trajectories_logged = 0
        traj_file = memory.trajectory_path
        if traj_file.is_file():
            trajectories_logged = len(
                [ln for ln in traj_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            )

        summary = (
            f"{self.mode_name.upper()} H-JEPA TreeSearch: rounds={steps - 1}, targets={target_files}, "
            f"pub_passed={final_passed}, cf={best_snapshot.cf_pass_count}/{best_snapshot.cf_total} "
            f"(pruned={len(cf_suite.pruned_methods)}), energy={best_snapshot.energy}, "
            f"snapshots={len(snapshot_stack)}"
        )

        return RunMetrics(
            mode=self.mode_name,
            task_name=task_name,
            passed=final_passed,
            steps=steps,
            coder_llm_calls=coder_calls,
            predictor_llm_calls=0,
            static_short_circuits=static_short_circuits,
            mutations=mutations,
            test_runs=test_runs,
            test_failures=test_failures,
            gate_interceptions=0,
            fork_calls=fork_calls,
            auto_rollbacks=auto_rollbacks,
            shadow_rejections=shadow_rejections,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            trajectories_logged=trajectories_logged,
            final_summary=summary,
            error=error_msg,
        )
