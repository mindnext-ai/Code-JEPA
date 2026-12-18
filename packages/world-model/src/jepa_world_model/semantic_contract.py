"""Code-JEPA V8'' Layer 1: Semantic Contract Ledger, Closed-Loop Dataflow Audit, and Persistent Project State.

Zero external dependencies (stdlib only). Provides:
1. Deterministic extraction of `[MUST]`, `[SCHEMA]`, and `[EXAMPLE]` clauses from `instruction.md`
   so every task begins Turn 1 with a numbered `R_i -> I_i -> T_i` spec ledger (0 LLM tokens).
2. Explicit 5-Tier Evidence Hierarchy preventing buggy existing repo code from overriding the spec.
3. `PersistentProjectState` surviving message compaction cleanly (replacing fragile 3-line summaries)
   and auditing mandatory clause coverage + closed-loop input-to-output dataflows before `finish`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

EVIDENCE_HIERARCHY: tuple[str, ...] = (
    "Tier 1: Explicit mandatory specification text ([MUST] in instruction.md)",
    "Tier 2: Interface, CLI, file path, and input/output schema ([SCHEMA])",
    "Tier 3: Specification examples and explicit edge-case notes ([EXAMPLE])",
    "Tier 4: Existing repository code, comments, and tests (CAUTION: existing code may contain the bug to fix!)",
    "Tier 5: Model inference (lowest priority; never override Tiers 1-3)",
)

_MUST_RE = re.compile(
    r"\b(must|shall|required|require|never|always|exactly|ensure|preserve|do not|don't|cannot|can't|only if|at least|at most|no more than|strictly)\b",
    re.IGNORECASE,
)
_SCHEMA_RE = re.compile(
    r"(/[a-zA-Z0-9_.\-/]+|`[^`]+`|--[a-zA-Z0-9_-]+|\b(json|csv|yaml|toml|schema|cli|stdout|stderr|exit code|format|column|field|key|output|artifact|path|endpoint|function|class)\b)",
    re.IGNORECASE,
)
_EXAMPLE_RE = re.compile(
    r"\b(for example|e\.g\.|example:|such as|hint:|note:|background|context|for instance|illustration)\b",
    re.IGNORECASE,
)
_METAMORPHIC_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("order_invariance", re.compile(r"\b(order[- ]independent|regardless of (?:\w+\s+){0,3}order|any order|permutation|unsorted|sorted)\b", re.IGNORECASE)),
    ("idempotency_or_determinism", re.compile(r"\b(deterministic|reproducible|idempotent|same seed|seed)\b", re.IGNORECASE)),
    ("duplicate_or_missing_handling", re.compile(r"\b(duplicate|dedup|missing|null|empty|nan|absent|fallback)\b", re.IGNORECASE)),
    ("conservation_or_bounds", re.compile(r"(?:\b(sum|total|exceed|conservation|monotonic|non-negative|within limit|bound|capacity|coupling|budget|limit)\b|total_|max_|min_)", re.IGNORECASE)),
    ("path_or_cwd_independence", re.compile(r"\b(relative path|working directory|cwd|absolute path|symlink|provenance|leak)\b", re.IGNORECASE)),
)


@dataclass
class SpecClause:
    clause_id: str
    tier: str  # "MUST" | "SCHEMA" | "EXAMPLE"
    text: str
    impl_locus: str = ""
    probe_name: str = ""
    status: str = "pending"  # "pending" | "implemented" | "verified"
    evidence_tier: int = 1


@dataclass
class DataflowEntry:
    field_name: str
    source: str
    transform_locus: str = ""
    observable_output: str = ""
    status: str = "pending"  # "pending" | "verified" | "intentionally_unused"
    notes: str = ""


@dataclass
class AmbiguityEntry:
    clause_id: str
    hypothesis_a: str
    hypothesis_b: str
    evidence_cited: str = ""
    resolution: str = "unresolved"  # "unresolved" | "resolved_a" | "resolved_b" | "needs_fork"


def _clean_line(line: str) -> str:
    s = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "", line.strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_spec_clauses(instruction: str, *, max_clauses: int = 24) -> list[SpecClause]:
    """Deterministically parse `instruction.md` into tiered `R_i` clauses (MUST / SCHEMA / EXAMPLE)."""
    if not instruction or not instruction.strip():
        return []

    raw_candidates: list[tuple[str, str]] = []
    in_code_block = False
    current_heading = ""
    seen_norm: set[str] = set()

    for raw_line in instruction.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or not stripped:
            continue
        if stripped.startswith("#"):
            current_heading = stripped.lstrip("#").strip()
            continue

        cleaned = _clean_line(stripped)
        if len(cleaned) < 16:
            continue

        # Split dense prose paragraphs into sentences while keeping bullet items atomic
        is_bullet = bool(re.match(r"^\s*([-*+]|\d+[.)])\s+", raw_line))
        segments = [cleaned] if is_bullet else [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 16]

        for seg in segments:
            norm = re.sub(r"\W+", "", seg.lower())[:90]
            if not norm or norm in seen_norm:
                continue
            has_example = bool(_EXAMPLE_RE.search(seg)) or ("example" in current_heading.lower()) or ("background" in current_heading.lower())
            has_must = bool(_MUST_RE.search(seg))
            has_schema = bool(_SCHEMA_RE.search(seg))

            if has_example and not has_must:
                tier = "EXAMPLE"
            elif has_must:
                tier = "MUST"
            elif has_schema:
                tier = "SCHEMA"
            else:
                continue

            seen_norm.add(norm)
            prefix = f"[{current_heading}] " if current_heading and len(current_heading) <= 40 else ""
            raw_candidates.append((tier, f"{prefix}{seg}"[:220]))

    # Prioritize MUST -> SCHEMA -> EXAMPLE within max_clauses budget
    priority_order = {"MUST": 0, "SCHEMA": 1, "EXAMPLE": 2}
    must_items = [c for c in raw_candidates if c[0] == "MUST"]
    schema_items = [c for c in raw_candidates if c[0] == "SCHEMA"]
    example_items = [c for c in raw_candidates if c[0] == "EXAMPLE"]

    chosen: list[tuple[str, str]] = []
    chosen.extend(must_items[: max(8, max_clauses // 2 + 2)])
    rem = max_clauses - len(chosen)
    if rem > 0:
        chosen.extend(schema_items[: max(4, rem - 2)])
    rem = max_clauses - len(chosen)
    if rem > 0:
        chosen.extend(example_items[:rem])
    chosen.sort(key=lambda item: priority_order[item[0]])

    clauses: list[SpecClause] = []
    for idx, (tier, text) in enumerate(chosen[:max_clauses], 1):
        ev_tier = 1 if tier == "MUST" else (2 if tier == "SCHEMA" else 3)
        clauses.append(SpecClause(clause_id=f"R{idx}", tier=tier, text=text, evidence_tier=ev_tier))
    return clauses


def detect_grounded_metamorphic_hooks(clauses: list[SpecClause]) -> list[dict[str, str]]:
    """Return ONLY metamorphic probe categories explicitly grounded in one or more `R_i` clauses."""
    grounded: list[dict[str, str]] = []
    for prop_name, pat in _METAMORPHIC_HINTS:
        matched_ids = [c.clause_id for c in clauses if c.tier in ("MUST", "SCHEMA") and pat.search(c.text)]
        if matched_ids:
            grounded.append({"property": prop_name, "grounded_clauses": ", ".join(matched_ids[:5])})
    return grounded


@dataclass
class PersistentProjectState:
    """Structured Layer-1 project state surviving message compaction across long trajectories."""

    task_id: str
    clauses: list[SpecClause] = field(default_factory=list)
    input_dataflows: list[DataflowEntry] = field(default_factory=list)
    unresolved_ambiguities: list[AmbiguityEntry] = field(default_factory=list)
    file_index: dict[str, str] = field(default_factory=dict)
    invariants: list[str] = field(default_factory=list)
    best_checkpoint_id: str = ""
    best_probe_score: float = -1.0
    updates_count: int = 0

    @classmethod
    def from_instruction(cls, task_id: str, instruction: str, *, max_clauses: int = 20) -> PersistentProjectState:
        return cls(task_id=task_id, clauses=extract_spec_clauses(instruction, max_clauses=max_clauses))

    def _clause_map(self) -> dict[str, SpecClause]:
        return {c.clause_id: c for c in self.clauses}

    def apply_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Merge incremental structured updates from the `update_project_state` tool."""
        if not isinstance(payload, dict):
            return {"ok": False, "error": "payload must be a dict"}

        cmap = self._clause_map()
        updated_clauses = 0
        for item in payload.get("clauses_update") or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("clause_id") or "").strip().upper()
            if not cid:
                continue
            clause = cmap.get(cid)
            if clause is None:
                tier = str(item.get("tier") or "MUST").strip().upper()
                if tier not in ("MUST", "SCHEMA", "EXAMPLE"):
                    tier = "MUST"
                clause = SpecClause(
                    clause_id=cid,
                    tier=tier,
                    text=str(item.get("text") or cid)[:220],
                    evidence_tier=1 if tier == "MUST" else (2 if tier == "SCHEMA" else 3),
                )
                self.clauses.append(clause)
                cmap[cid] = clause
            if item.get("impl_locus") is not None:
                clause.impl_locus = str(item["impl_locus"]).strip()[:160]
            if item.get("probe_name") is not None:
                clause.probe_name = str(item["probe_name"]).strip()[:120]
            status = str(item.get("status") or "").strip().lower()
            if status in ("pending", "implemented", "verified"):
                clause.status = status
            updated_clauses += 1

        df_by_name = {d.field_name: d for d in self.input_dataflows}
        updated_flows = 0
        for item in payload.get("dataflows_update") or []:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("field_name") or item.get("field") or "").strip()[:100]
            if not fname:
                continue
            entry = df_by_name.get(fname)
            if entry is None:
                entry = DataflowEntry(
                    field_name=fname,
                    source=str(item.get("source") or "")[:120],
                )
                self.input_dataflows.append(entry)
                df_by_name[fname] = entry
            if item.get("source"):
                entry.source = str(item["source"]).strip()[:120]
            if item.get("transform_locus") is not None:
                entry.transform_locus = str(item["transform_locus"]).strip()[:140]
            if item.get("observable_output") is not None:
                entry.observable_output = str(item["observable_output"]).strip()[:140]
            st = str(item.get("status") or "").strip().lower()
            if st in ("pending", "verified", "intentionally_unused"):
                entry.status = st
            if item.get("notes") is not None:
                entry.notes = str(item["notes"]).strip()[:160]
            updated_flows += 1

        amb_by_cid = {a.clause_id: a for a in self.unresolved_ambiguities}
        updated_amb = 0
        for item in payload.get("ambiguities_update") or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("clause_id") or "").strip().upper()
            if not cid:
                continue
            entry = amb_by_cid.get(cid)
            if entry is None:
                entry = AmbiguityEntry(
                    clause_id=cid,
                    hypothesis_a=str(item.get("hypothesis_a") or "")[:180],
                    hypothesis_b=str(item.get("hypothesis_b") or "")[:180],
                )
                self.unresolved_ambiguities.append(entry)
                amb_by_cid[cid] = entry
            if item.get("hypothesis_a"):
                entry.hypothesis_a = str(item["hypothesis_a"]).strip()[:180]
            if item.get("hypothesis_b"):
                entry.hypothesis_b = str(item["hypothesis_b"]).strip()[:180]
            if item.get("evidence_cited") is not None:
                entry.evidence_cited = str(item["evidence_cited"]).strip()[:220]
            res = str(item.get("resolution") or "").strip().lower()
            if res in ("unresolved", "resolved_a", "resolved_b", "needs_fork"):
                entry.resolution = res
            updated_amb += 1

        file_updates = payload.get("file_index_update") or {}
        if isinstance(file_updates, dict):
            for k, v in list(file_updates.items())[:20]:
                ks = str(k).strip()[:140]
                if ks:
                    self.file_index[ks] = str(v).strip()[:180]

        for inv in payload.get("invariants_add") or []:
            s = str(inv).strip()[:200]
            if s and s not in self.invariants:
                self.invariants.append(s)
        if len(self.invariants) > 20:
            self.invariants = self.invariants[-20:]

        self.updates_count += 1
        return {
            "ok": True,
            "updated_clauses": updated_clauses,
            "updated_dataflows": updated_flows,
            "updated_ambiguities": updated_amb,
            "readiness": self.audit_completion_readiness(),
        }

    def audit_completion_readiness(self) -> dict[str, Any]:
        """Audit mandatory `[MUST]`/`[SCHEMA]` coverage, closed-loop dataflows, and open ambiguities."""
        mandatory = [c for c in self.clauses if c.tier in ("MUST", "SCHEMA")]
        verified = [c for c in mandatory if c.status == "verified"]
        implemented = [c for c in mandatory if c.status in ("implemented", "verified")]
        missing_impl = [c.clause_id for c in mandatory if not c.impl_locus and c.status == "pending"]
        missing_probe = [c.clause_id for c in mandatory if c.status != "verified" and not c.probe_name]
        pending_flows = [d.field_name for d in self.input_dataflows if d.status == "pending"]
        open_ambiguities = [
            a.clause_id for a in self.unresolved_ambiguities if a.resolution in ("unresolved", "needs_fork")
        ]
        total_m = len(mandatory)
        cov_ratio = round(len(verified) / total_m, 4) if total_m else 1.0
        impl_ratio = round(len(implemented) / total_m, 4) if total_m else 1.0
        ready = (
            len(pending_flows) == 0
            and len(open_ambiguities) == 0
            and (total_m == 0 or (len(missing_impl) == 0 and cov_ratio >= 0.75))
        )
        return {
            "ready": ready,
            "mandatory_total": total_m,
            "implemented_count": len(implemented),
            "verified_count": len(verified),
            "implemented_ratio": impl_ratio,
            "verified_ratio": cov_ratio,
            "missing_impl_clauses": missing_impl[:10],
            "missing_probe_clauses": missing_probe[:10],
            "pending_dataflows": pending_flows[:10],
            "open_ambiguities": open_ambiguities[:10],
        }

    def render_compact_block(self, max_chars: int = 3800) -> str:
        """Render a compact, high-signal project state block safe to pin across context compactions."""
        r = self.audit_completion_readiness()
        lines: list[str] = [
            f"### Persistent Project State (`{self.task_id}`, updates={self.updates_count})",
            (
                f"- Mandatory Clauses (`[MUST]`/`[SCHEMA]`): "
                f"verified={r['verified_count']}/{r['mandatory_total']} ({r['verified_ratio']*100:.0f}%), "
                f"implemented={r['implemented_count']}/{r['mandatory_total']}"
            ),
        ]
        if self.best_checkpoint_id:
            lines.append(f"- Best Checkpoint: `{self.best_checkpoint_id}` (probe_score={self.best_probe_score})")

        lines.append("- Spec Clause Ledger (`R_i -> I_i -> T_i`):")
        for c in self.clauses[:20]:
            locus = c.impl_locus or "-"
            probe = c.probe_name or "-"
            lines.append(f"  - `{c.clause_id}` [{c.tier}|{c.status}] {c.text[:135]} | I=`{locus}` | T=`{probe}`")

        if self.input_dataflows:
            lines.append("- Mandatory Input-to-Output Dataflows:")
            for d in self.input_dataflows[:12]:
                lines.append(
                    f"  - `{d.field_name}` [{d.status}] src=`{d.source}` -> `{d.transform_locus or '?'}` -> out=`{d.observable_output or '?'}`"
                )

        if self.unresolved_ambiguities:
            lines.append("- Spec Ambiguities:")
            for a in self.unresolved_ambiguities[:8]:
                lines.append(
                    f"  - `{a.clause_id}` [{a.resolution}] H1={a.hypothesis_a[:80]} | H2={a.hypothesis_b[:80]} | ev={a.evidence_cited[:80]}"
                )

        if self.file_index:
            lines.append("- Key File Index:")
            for fp, desc in list(self.file_index.items())[:12]:
                lines.append(f"  - `{fp}`: {desc[:120]}")

        if self.invariants:
            lines.append("- Locked Invariants:")
            for inv in self.invariants[-8:]:
                lines.append(f"  - {inv[:140]}")

        grounded_meta = detect_grounded_metamorphic_hooks(self.clauses)
        if grounded_meta:
            hooks_txt = "; ".join(f"{g['property']} ({g['grounded_clauses']})" for g in grounded_meta)
            lines.append(f"- Spec-Grounded Metamorphic Candidates (ONLY test grounded ones): {hooks_txt}")

        out = "\n".join(lines)
        if len(out) > max_chars:
            out = out[: max_chars - 32] + "\n... [state truncated] ..."
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "updates_count": self.updates_count,
            "best_checkpoint_id": self.best_checkpoint_id,
            "best_probe_score": self.best_probe_score,
            "readiness": self.audit_completion_readiness(),
            "clauses": [asdict(c) for c in self.clauses],
            "input_dataflows": [asdict(d) for d in self.input_dataflows],
            "unresolved_ambiguities": [asdict(a) for a in self.unresolved_ambiguities],
            "file_index": dict(self.file_index),
            "invariants": list(self.invariants),
        }


def build_v8_l1_system_prompt() -> str:
    """System prompt for Code-JEPA V8'' Layer 1 (Semantic Contract + Persistent State)."""
    hierarchy = "\n".join(f"  {tier}" for tier in EVIDENCE_HIERARCHY)
    return (
        "You are Code-JEPA V8'' (Layer 1: Semantic Contract & Persistent Project State), an autonomous "
        "systems/software engineer inside an isolated Linux Docker container.\n"
        "Execute with strict specification discipline:\n"
        "1. Spec Clause Ledger (`R_i -> I_i -> T_i`): You receive an extracted ledger distinguishing `[MUST]` "
        "(mandatory rules), `[SCHEMA]` (interfaces/paths/formats), and `[EXAMPLE]` (illustrative hints — do NOT "
        "treat examples as exclusive rules). Map every `[MUST]` and `[SCHEMA]` clause to its implementation locus `I_i` "
        "and a public-contract test `T_i` via `update_project_state`.\n"
        "2. Closed-Loop Input-to-Output Dataflow Audit: For every spec-mandated input file, CLI flag, config field, or "
        "record attribute, verify a real dataflow `input -> computation -> observable output`. Ignore genuinely optional "
        "metadata fields, but flag any spec-mandated field that is silently dropped or bypassed.\n"
        "3. 5-Tier Evidence Hierarchy (resolve EVERY conflict strictly in this order):\n"
        f"{hierarchy}\n"
        "   CRITICAL: Existing repo code/comments may contain the exact bug you must fix — NEVER let Tier 4 override Tiers 1-3!\n"
        "4. Public-Contract & Spec-Grounded Metamorphic Probes: Build `/tmp/jepa_spec_probe.py` early via `write_spec_probe` "
        "testing public CLI/API/output artifacts (NEVER assert internal private helper names). Verify probes FAIL on "
        "unfixed/buggy behavior before passing on fixed code. ONLY add metamorphic tests (order invariance, duplicates, "
        "conservation, bounds, cwd independence) when explicitly grounded in a cited `R_i` clause.\n"
        "5. Persistent Project State: Call `update_project_state` after major exploration, fixes, and probe runs to lock "
        "verified clauses, dataflows, file indices, and invariants so context compaction never loses critical details.\n"
        "6. Verify & Finish: Before calling `finish`, ensure all `[MUST]`/`[SCHEMA]` clauses and mandatory input dataflows "
        "are verified and your latest `run_spec_probe` passes cleanly."
    )


def format_v8_l1_adversarial_audit_prompt(
    task_id: str,
    instruction: str,
    state: PersistentProjectState,
    candidate_summary: str,
    probe_source: str,
    code_snapshot: str,
) -> str:
    """Build single-model V8'' Layer 1 contract-grounded adversarial audit prompt."""
    return (
        f"## Task: {task_id}\n\n"
        f"### 1. Authoritative Specification (Tiers 1-3)\n{instruction[:6000]}\n\n"
        f"### 2. Current Persistent Project State (`R_i -> I_i -> T_i` & Dataflows)\n"
        f"{state.render_compact_block(max_chars=3000)}\n\n"
        f"### 3. Candidate Finish Summary\n{candidate_summary[:1200]}\n\n"
        f"### 4. Current Spec Probe Source\n{probe_source[:3500] or '(no probe source)'}\n\n"
        f"### 5. Workspace Code Snapshot\n{code_snapshot[:9000] or '(no code snapshot)'}\n\n"
        "Audit strictly under the 5-Tier Evidence Hierarchy (Explicit Spec > IO Schema > Examples > Existing Code [may be buggy!]):\n"
        "1. Check EVERY `[MUST]` and `[SCHEMA]` clause: did the code silently omit, relax, or misinterpret any formula, edge case, unit, coupling rule, or provenance/format requirement?\n"
        "2. Check Mandatory Input-to-Output Dataflows: is any spec-mandated input field/column/flag unread or dropped before affecting the output?\n"
        "3. Check Self-Probe Mirage: is the spec probe only mirroring the code's own assumptions instead of testing external public contracts and grounded boundary conditions?\n"
        "If ANY concrete defect or missing mandatory clause exists, list each defect with exact `clause_id` (`R_i`), exact file/function, and a concrete public-contract test case that would FAIL on the current code.\n"
        "Only if you have verified EVERY `[MUST]`/`[SCHEMA]` clause and dataflow has zero defects, reply starting with `NO_CRITICAL_DEFECTS`."
    )
