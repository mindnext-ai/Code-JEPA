"""Code-JEPA V8'' Layers 2-4: Explicit-Ambiguity Forking, Mutation-Killed Behavioral Critic, and Multi-Tier Safety Gate.

Zero external dependencies (stdlib only). Enforces the external-review mathematical corrections:
1. Fork axis is explicit mutually exclusive clause hypotheses `H1 != H2` citing spec + repo evidence
   (never persona/temperature-only pseudo-independence).
2. Cross-world probes must pass 6-field admission + Mutation-Kill verification (non-trivial public-contract
   assertions that FAIL on unfixed `s_base` and PASS on their author world) — rubber-stamp probes are rejected.
3. Replaces broken uncalibrated scalar energy sums with 4-tier lexicographic ranking (strictly a candidate
   ranking filter, never a correctness metric).
4. Enforces a 4-tier monotonic safety gate before accepting any Layer-4 targeted patch over `W_best`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_PRIVATE_INSPECT_RE = re.compile(
    r"(\b_[a-zA-Z0-9_]+\s*\(|getattr\s*\([^,]+,\s*['\"]_|__dict__|locals\s*\(\)|globals\s*\(\))",
)
_ASSERTION_RE = re.compile(
    r"(\bassert\b|assertEqual|assertTrue|assertFalse|assertIn|assertRaises|\braise\s+(?:SystemExit|Exception|\w*Error)\b|(?:sys|os|process)\._?exit\s*\(|\bexit\s*\(|pytest\.raises|expect\s*\(|check\s*=\s*True|returncode\s*[!=]=\s*0)",
)
_SYNTAX_OR_ENV_EXIT_CODES: frozenset[int] = frozenset({2, 126, 127})


@dataclass
class ForkHypothesis:
    """Explicit mutually exclusive semantic interpretation driving a Layer-2 Lazy Semantic Fork."""

    world_id: str
    clause_id: str
    hypothesis: str
    spec_quote: str
    repo_evidence: str

    def is_valid(self) -> bool:
        return bool(
            self.world_id.strip()
            and self.clause_id.strip()
            and len(self.hypothesis.strip()) >= 12
        )


@dataclass
class ProbeRecord:
    """6-field Layer-3 behavioral probe admission metadata + mutation-kill result."""

    probe_id: str
    author_world: str
    clause_id: str
    public_contract_target: str
    scope: str  # "public_cli" | "public_api" | "artifact_schema"
    probe_path: str
    run_command: str
    baseline_exit_code: int
    author_exit_code: int
    peer_exit_code: int
    author_score: float = 0.0
    peer_score: float = 0.0
    static_ok: bool = True
    static_reject_reason: str = ""
    mutation_kill_passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_probe_static_hygiene(probe_source: str) -> tuple[bool, str]:
    """Reject trivial rubber-stamp probes or probes coupled to private internal symbols."""
    src = (probe_source or "").strip()
    if len(src) < 40:
        return False, "probe_too_short"
    if not _ASSERTION_RE.search(src):
        return False, "no_executable_assertions"
    if _PRIVATE_INSPECT_RE.search(src):
        return False, "inspects_private_internals"
    return True, ""


def admit_cross_probe(
    *,
    probe_id: str,
    author_world: str,
    clause_id: str,
    public_contract_target: str,
    scope: str,
    probe_path: str,
    run_command: str,
    probe_source: str,
    baseline_exit_code: int,
    author_exit_code: int,
    peer_exit_code: int,
    author_score: float = 0.0,
    peer_score: float = 0.0,
) -> ProbeRecord:
    """Apply Layer-3 static hygiene + baseline mutation-kill admission to a candidate probe.

    A probe is admitted (`mutation_kill_passed = True`) ONLY IF:
    1. It passes static public-contract hygiene (contains real assertions, zero private internals);
    2. It PASSES on its author world (`author_exit_code == 0`);
    3. It FAILS cleanly on the unfixed base snapshot `s_base` (`baseline_exit_code != 0` and not a
       missing-file/command-not-found environment error `126/127`).
    """
    static_ok, reject_reason = check_probe_static_hygiene(probe_source)
    baseline_killed = baseline_exit_code != 0 and baseline_exit_code not in (126, 127)
    author_passed = author_exit_code == 0
    admitted = bool(static_ok and author_passed and baseline_killed)
    if not static_ok:
        reason = reject_reason
    elif not author_passed:
        reason = f"author_failed_exit_{author_exit_code}"
    elif not baseline_killed:
        reason = "passed_on_unfixed_baseline_rubber_stamp" if baseline_exit_code == 0 else f"baseline_env_exit_{baseline_exit_code}"
    else:
        reason = ""

    return ProbeRecord(
        probe_id=probe_id,
        author_world=author_world,
        clause_id=clause_id,
        public_contract_target=public_contract_target,
        scope=scope,
        probe_path=probe_path,
        run_command=run_command,
        baseline_exit_code=baseline_exit_code,
        author_exit_code=author_exit_code,
        peer_exit_code=peer_exit_code,
        author_score=author_score,
        peer_score=peer_score,
        static_ok=static_ok,
        static_reject_reason=reason,
        mutation_kill_passed=admitted,
    )


@dataclass
class CandidateMetrics:
    """Normalized multi-tier evaluation summary for one candidate world (strictly for ranking)."""

    world_id: str
    checkpoint_image: str
    admitted_probes_passed: int = 0
    admitted_probes_total: int = 0
    own_probe_assertions: float = 0.0
    cross_probes_passed: int = 0
    cross_probes_total: int = 0
    mutation_killed_regressions: int = 0
    latent_energy: float = 0.0
    timed_out: bool = False
    net_tokens_used: int = 0
    steps_used: int = 0
    failed_cross_probe_ids: list[str] = field(default_factory=list)

    @property
    def admitted_pass_rate(self) -> float:
        return round(self.admitted_probes_passed / self.admitted_probes_total, 4) if self.admitted_probes_total else 0.0

    @property
    def cross_pass_rate(self) -> float:
        return round(self.cross_probes_passed / self.cross_probes_total, 4) if self.cross_probes_total else 0.0

    def lexicographic_key(self) -> tuple[float, float, float, float, float]:
        """4-tier V8'' ranking key (higher is better):
        1. Admitted baseline-killing public probe pass count
        2. Cross-world valid probe pass rate
        3. Negative mutation-killed regressions
        4. Own executable probe assertion depth (tie-breaker when cross probes tie)
        5. Negative latent risk energy (from Stage 3 P1/P2 predictor; 0.0 when disabled)
        """
        return (
            float(self.admitted_probes_passed),
            float(self.cross_pass_rate),
            float(-self.mutation_killed_regressions),
            float(self.own_probe_assertions),
            float(-self.latent_energy),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["admitted_pass_rate"] = self.admitted_pass_rate
        d["cross_pass_rate"] = self.cross_pass_rate
        return d


def rank_candidates_lexicographic(candidates: list[CandidateMetrics]) -> list[CandidateMetrics]:
    """Sort candidate worlds from best to worst using the 4-tier V8'' lexicographic key."""
    return sorted(candidates, key=lambda c: c.lexicographic_key(), reverse=True)


def evaluate_monotonic_safety_gate(
    best_before: CandidateMetrics,
    patched_after: CandidateMetrics,
    *,
    min_gain: int = 1,
) -> dict[str, Any]:
    """Layer-4 4-tier monotonic safety gate governing whether a targeted patch replaces `W_best`.

    Accepts `patched_after` ONLY IF ALL FOUR conditions hold:
    1. Admitted public probe pass count does not decrease (`>= best_before.admitted_probes_passed`);
    2. Zero regressions on any previously passing admitted probe (`mutation_killed_regressions == 0`);
    3. Strictly resolves at least `min_gain` additional admitted probes (`gain >= min_gain`);
    4. No catastrophic timeout/execution failure (`not patched_after.timed_out`).
    """
    reasons: list[str] = []
    gain = patched_after.admitted_probes_passed - best_before.admitted_probes_passed

    if patched_after.admitted_probes_passed < best_before.admitted_probes_passed:
        reasons.append(
            f"coverage_regressed:{best_before.admitted_probes_passed}->{patched_after.admitted_probes_passed}"
        )
    if patched_after.mutation_killed_regressions > 0:
        reasons.append(f"probe_regressions:{patched_after.mutation_killed_regressions}")
    if gain < min_gain:
        reasons.append(f"insufficient_gain:{gain}<{min_gain}")
    if patched_after.timed_out:
        reasons.append("patched_candidate_timed_out")

    return {
        "accepted": len(reasons) == 0,
        "admitted_probe_gain": gain,
        "reasons": reasons,
    }


def build_hypothesis_generator_prompt(
    task_id: str,
    instruction: str,
    ledger_block: str,
    repo_snapshot: str,
) -> tuple[str, str]:
    """Build single-model prompt generating 2 mutually exclusive semantic hypotheses `H1 != H2`."""
    sys_msg = (
        "You are Code-JEPA V8'' Layer 2 Semantic Fork Planner. Your job is to identify the SINGLE most dangerous "
        "coupled invariant, subtle semantic ambiguity, or hidden edge-case risk in this engineering specification, "
        "and propose TWO genuinely distinct, mutually exclusive implementation hypotheses (`H1` and `H2`) so two "
        "independent branches can test both interpretations against executable public-contract probes.\n"
        "Strict rules:\n"
        "- Do NOT propose superficial style/persona differences; `H1` and `H2` MUST differ on concrete specification "
        "semantics, dataflow coupling, edge-case rules, or algorithmic strategy.\n"
        "- Cite exact `clause_id` (`R_i`), verbatim spec wording, and concrete repo file/function evidence.\n"
        "- Return ONLY valid JSON with key `hypotheses` containing exactly 2 objects, each with keys: "
        "`world_id` ('W1'/'W2'), `clause_id`, `hypothesis`, `spec_quote`, `repo_evidence`."
    )
    usr_msg = (
        f"## Task: {task_id}\n\n"
        f"### Problem Specification\n{instruction[:6000]}\n\n"
        f"### Extracted Spec Clause Ledger\n{ledger_block[:2800]}\n\n"
        f"### Initial Repository Snapshot\n{repo_snapshot[:9000]}\n\n"
        "Return JSON with exactly 2 mutually exclusive hypotheses (`W1` and `W2`) now:"
    )
    return sys_msg, usr_msg


def parse_fork_hypotheses(raw: dict[str, Any] | None, task_id: str) -> list[ForkHypothesis]:
    """Parse LLM JSON output into 2 validated `ForkHypothesis` objects with deterministic fallback."""
    out: list[ForkHypothesis] = []
    if isinstance(raw, dict) and isinstance(raw.get("hypotheses"), list):
        for idx, item in enumerate(raw["hypotheses"][:2], 1):
            if not isinstance(item, dict):
                continue
            fh = ForkHypothesis(
                world_id=str(item.get("world_id") or f"W{idx}").strip(),
                clause_id=str(item.get("clause_id") or f"R{idx}").strip().upper(),
                hypothesis=str(item.get("hypothesis") or "").strip()[:360],
                spec_quote=str(item.get("spec_quote") or "").strip()[:260],
                repo_evidence=str(item.get("repo_evidence") or "").strip()[:260],
            )
            if fh.is_valid():
                out.append(fh)

    if len(out) < 2:
        out = [
            ForkHypothesis(
                world_id="W1",
                clause_id="R1",
                hypothesis=(
                    f"Strict Spec-First Contract Implementation for {task_id}: audit every [MUST]/[SCHEMA] clause "
                    "top-down, enforce exact closed-loop input-to-output dataflows, and reject any buggy Tier-4 "
                    "assumptions in existing repo code."
                ),
                spec_quote="All [MUST] and [SCHEMA] requirements take strict precedence over existing repo code.",
                repo_evidence="/app source deliverables and configuration schemas",
            ),
            ForkHypothesis(
                world_id="W2",
                clause_id="R2",
                hypothesis=(
                    f"End-to-End Coupled Edge-Case & Temporal/Physical Invariant Implementation for {task_id}: "
                    "build failing adversarial public-contract probes first for coupled multi-field/multi-step "
                    "interactions, provenance/redaction leaks, and cross-file reference consistency before patching."
                ),
                spec_quote="Coupled edge cases, provenance/temporal invariants, and public CLI outputs must all pass.",
                repo_evidence="/app coupled modules and end-to-end execution entrypoints",
            ),
        ]
    return out[:2]
