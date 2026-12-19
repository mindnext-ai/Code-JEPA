"""RTX 4060 Code-JEPA Patch Guard & Multi-Candidate Patch Ranker CLI.

Runs inside `.venv-torch/Scripts/python.exe` with ~10 ms GPU inference latency and ZERO LLM API calls.

Usage examples:
  1. Audit current uncommitted git diff of any local repo:
       .venv-torch/Scripts/python.exe scripts/jepa_patch_guard.py --repo e:/path/to/repo
  2. Audit a specific unified diff / patch file:
       .venv-torch/Scripts/python.exe scripts/jepa_patch_guard.py --patch fix.diff
  3. Rank multiple candidate patch files (safest -> riskiest) BEFORE running slow test suites:
       .venv-torch/Scripts/python.exe scripts/jepa_patch_guard.py --rank cand_a.patch cand_b.patch cand_c.patch
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harvest_github_commits import _TEST_PATH_RE, _diff_structural_features  # noqa: E402
from jepa_world_model.e2e_hunk_jepa import EndToEndHunkJEPA, load_unixcoder_tokenizer  # noqa: E402
from jepa_world_model.hunk_jepa import FINE_HUNK_NUM_DIM, HunkCodeJEPA, extract_hunk_views  # noqa: E402
from jepa_world_model.omni_code_jepa import (  # noqa: E402
    OMNI_HEAD_NAMES,
    OmniCodeJEPAV4,
    compute_omni_numeric_features,
)
from jepa_world_model.terminal_features import TERMINAL_ACTION_DIM, TERMINAL_STATE_DIM  # noqa: E402
from jepa_world_model.torch_terminal_jepa import TerminalProjectStateJEPA  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_e2e_unixcoder_1tok import split_raw_hunks  # noqa: E402


_EXT_TO_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".yml": "infra",
    ".yaml": "infra",
    ".toml": "infra",
    ".sql": "infra",
    ".conf": "infra",
    ".dockerfile": "infra",
}


_PREPROC_OR_ATTR_RE = re.compile(r"^#(?:\[|include\b|define\b|if\b|ifdef\b|ifndef\b|elif\b|else\b|endif\b|pragma\b|error\b|warning\b|undef\b|!)")


def _is_pure_comment_or_blank(code_line: str) -> bool:
    s = code_line.strip()
    if not s:
        return True
    if s.startswith(("//", "/*", "*/", "* ", "-- ", "///", "//!")):
        return True
    if s == "*":
        return True
    if s.startswith("#") and not _PREPROC_OR_ATTR_RE.match(s):
        return True
    return False


def _strip_comment_camouflage(diff_text: str) -> tuple[str, int, int, int]:
    """Strip pure comment/whitespace +/- lines only when they disproportionately dilute code edits.

    Returns (effective_diff, code_added, code_deleted, stripped_comment_lines).
    Normal commits with proportional comments keep full context (zero AUC loss), while
    comment-camouflage attacks (many added comments masking small code/guard edits) are stripped.
    """
    kept_lines: list[str] = []
    code_added = 0
    code_deleted = 0
    cmt_added = 0
    cmt_deleted = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            if _is_pure_comment_or_blank(ln[1:]):
                cmt_added += 1
                continue
            code_added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            if _is_pure_comment_or_blank(ln[1:]):
                cmt_deleted += 1
                continue
            code_deleted += 1
        kept_lines.append(ln)
    if code_added == 0 and code_deleted == 0:
        return diff_text, 0, 0, 0
    # Only strip when added comments/blanks disproportionately outweigh real code additions
    # (the exact signature of comment-camouflage dilution, avoiding harm to normal documented PRs).
    if cmt_added >= 2 and cmt_added > code_added:
        return "\n".join(kept_lines) + "\n", code_added, code_deleted, cmt_added
    return diff_text, code_added, code_deleted, 0


def _parse_diff_meta(diff_text: str) -> tuple[str, list[str], int, int, list[float]]:
    files: list[str] = []
    added = 0
    deleted = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            files.append(ln[6:].strip())
        elif ln.startswith("+++ ") and not ln.startswith("+++ /dev/null"):
            files.append(ln[4:].strip())
        elif ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            deleted += 1
    if not files:
        files = ["patch.py"]
    ext = Path(files[0]).suffix.lower()
    lang = "infra" if "dockerfile" in Path(files[0]).name.lower() else _EXT_TO_LANG.get(ext, "code")
    feats = _diff_structural_features(diff_text, files, added, deleted)
    return lang, files, added, deleted, feats


class CodeJEPAPatchGuard:
    """Dual-Expert RTX 4060 Patch Regression Predictor & Multi-Candidate Ranker (V1 23M + V2.1 17.8M Hunk)."""

    def __init__(
        self,
        ckpt_path: Path = REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt",
        hunk_ckpt_path: Path | None = REPO_ROOT / "data" / "hunk_code_jepa_v2_unixcoder.pt",
        e2e_v3_ckpt_path: Path | None = None,
        omni_v4_ckpt_path: Path | None = REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt",
        encoder_name: str = "microsoft/unixcoder-base",
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = FrozenCodeEncoder(encoder_name, device=self.device, max_length=320)
        self.model, self.meta = TerminalProjectStateJEPA.load_checkpoint(ckpt_path, map_location=self.device)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.e2e_v3_model: EndToEndHunkJEPA | None = None
        self.e2e_v3_tokenizer: Any = None
        self.shared_unixcoder_layers: int = 0
        if e2e_v3_ckpt_path is not None and Path(e2e_v3_ckpt_path).exists():
            vm, _ = EndToEndHunkJEPA.load_checkpoint(e2e_v3_ckpt_path, map_location=self.device)
            self.e2e_v3_model = vm.to(self.device).eval()
            self.e2e_v3_tokenizer = load_unixcoder_tokenizer(encoder_name)
            # Share frozen embeddings & bottom Transformer layers with `self.encoder.model` to eliminate
            # redundant UniXcoder VRAM on RTX 4060 8 GB without altering V3's unfrozen top layers.
            if self.device.type == "cuda":
                try:
                    self.e2e_v3_model.encoder.to(dtype=torch.float16)
                    base_enc = self.encoder.model
                    v3_enc = self.e2e_v3_model.encoder
                    n_total = len(v3_enc.encoder.layer)
                    n_unfrozen = max(0, min(int(self.e2e_v3_model.cfg.unfreeze_layers), n_total))
                    n_shared = n_total - n_unfrozen
                    if n_shared > 0 and len(base_enc.encoder.layer) == n_total:
                        v3_enc.embeddings = base_enc.embeddings
                        for i in range(n_shared):
                            v3_enc.encoder.layer[i] = base_enc.encoder.layer[i]
                        self.shared_unixcoder_layers = n_shared
                        torch.cuda.empty_cache()
                except Exception:
                    self.shared_unixcoder_layers = 0

        self.hunk_model: HunkCodeJEPA | None = None
        if self.e2e_v3_model is None and hunk_ckpt_path is not None and Path(hunk_ckpt_path).exists():
            hm, _ = HunkCodeJEPA.load_checkpoint(hunk_ckpt_path, map_location=self.device)
            self.hunk_model = hm.to(self.device).eval()

        self.omni_v4_model: OmniCodeJEPAV4 | None = None
        if omni_v4_ckpt_path is not None and Path(omni_v4_ckpt_path).exists():
            om, _ = OmniCodeJEPAV4.load_checkpoint(omni_v4_ckpt_path, map_location=self.device)
            self.omni_v4_model = om.to(self.device).eval()

    @torch.no_grad()
    def _score_e2e_v3(self, diff_text: str) -> float:
        if self.e2e_v3_model is None or self.e2e_v3_tokenizer is None:
            return 0.0
        hunks = split_raw_hunks(diff_text, max_hunks=12)
        if not hunks:
            return 0.5
        toks = self.e2e_v3_tokenizer(hunks, padding=True, truncation=True, max_length=192, return_tensors="pt").to(self.device)
        amp_dtype = torch.float16 if self.shared_unixcoder_layers > 0 else torch.bfloat16
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(self.device.type == "cuda")):
            out = self.e2e_v3_model.encode_hunk(toks["input_ids"], toks["attention_mask"])
        probs = torch.sigmoid(out["logit"].float()).cpu().numpy()
        return float(0.45 * np.mean(probs) + 0.55 * np.max(probs))

    @torch.no_grad()
    def _score_hunk_sem(self, diff_text: str) -> float:
        if self.hunk_model is None:
            return 0.0
        mh = int(self.hunk_model.cfg.max_hunks)
        hunks = extract_hunk_views(diff_text, max_hunks=mh)
        texts = [x for hk in hunks for x in (hk["ctx_text"], hk["del_text"], hk["add_text"])]
        embs = self.encoder.encode_texts(texts, batch_size=len(texts)).astype(np.float32)
        ec = np.zeros((1, mh, self.encoder.dim), dtype=np.float32)
        ed = np.zeros((1, mh, self.encoder.dim), dtype=np.float32)
        ea = np.zeros((1, mh, self.encoder.dim), dtype=np.float32)
        hn = np.zeros((1, mh, FINE_HUNK_NUM_DIM), dtype=np.float32)
        hm = np.zeros((1, mh), dtype=bool)
        for i, hk in enumerate(hunks[:mh]):
            ec[0, i] = embs[3 * i]
            ed[0, i] = embs[3 * i + 1]
            ea[0, i] = embs[3 * i + 2]
            hn[0, i] = hk["num"]
            hm[0, i] = True
        out = self.hunk_model.forward(
            torch.tensor(ec, device=self.device),
            torch.tensor(ed, device=self.device),
            torch.tensor(ea, device=self.device),
            torch.tensor(hn, device=self.device),
            torch.tensor(hm, device=self.device),
        )
        return float(torch.sigmoid(out["sem_logit"][0]).item())

    @torch.no_grad()
    def score_diff(self, diff_text: str, *, name: str = "diff") -> dict[str, Any]:
        t0 = time.time()
        eff_diff, code_added, code_deleted, stripped_comments = _strip_comment_camouflage(diff_text)
        lang, files, added, deleted, nf = _parse_diff_meta(eff_diff)
        files_s = ", ".join(files[:5])
        t_before = f"{lang} | {files_s} | before"
        t_act = f"{lang} | {files_s}\n{eff_diff[:1500]}"
        embs = self.encoder.encode_texts([t_before, t_act], batch_size=2).astype(np.float32)

        s_num = np.zeros((1, 1, TERMINAL_STATE_DIM), dtype=np.float32)
        a_num = np.zeros((1, 1, TERMINAL_ACTION_DIM), dtype=np.float32)
        a_num[0, 0, :16] = np.asarray(nf[:16], dtype=np.float32)
        a_num[0, 0, 16] = 1.0 if any(_TEST_PATH_RE.search(f) for f in files) else 0.0

        out = self.model.forward_sequence(
            torch.tensor(embs[0:1], dtype=torch.float32, device=self.device).unsqueeze(1),
            torch.tensor(s_num, dtype=torch.float32, device=self.device),
            torch.tensor(embs[1:2], dtype=torch.float32, device=self.device).unsqueeze(1),
            torch.tensor(a_num, dtype=torch.float32, device=self.device),
        )
        struct_risk = float(torch.sigmoid(out["step_logits"][0, -1]).item())
        is_micro_edit = (
            code_added > 0
            and code_added == code_deleted
            and code_added <= 2
        )
        if self.e2e_v3_model is not None:
            sem_1tok_risk = self._score_e2e_v3(eff_diff)
            w_v3 = 0.20 if is_micro_edit else 0.15
            risk = (1.0 - w_v3) * struct_risk + w_v3 * sem_1tok_risk
        elif self.hunk_model is not None:
            sem_1tok_risk = self._score_hunk_sem(eff_diff)
            w_v2 = 0.18 if is_micro_edit else 0.12
            risk = (1.0 - w_v2) * struct_risk + w_v2 * sem_1tok_risk
        else:
            sem_1tok_risk = struct_risk
            risk = struct_risk
        delta_norm = float(torch.linalg.norm(out["delta_hat"][0, -1]).item())

        # Code-JEPA V4 5-Head Multi-Domain Diagnostic Radar (<1 ms, reuses UniXcoder embedding!)
        omni_radar: dict[str, float] | None = None
        if self.omni_v4_model is not None:
            num20 = compute_omni_numeric_features(nf, eff_diff, files, bool(a_num[0, 0, 16] > 0.5))
            v4_out = self.omni_v4_model(
                torch.tensor(embs[1:2], dtype=torch.float32, device=self.device),
                torch.tensor(num20[None, :], dtype=torch.float32, device=self.device),
            )
            v4_probs = torch.sigmoid(v4_out["logits"][0]).cpu().numpy()
            omni_radar = {name: round(float(v4_probs[i]), 4) for i, name in enumerate(OMNI_HEAD_NAMES)}

            # Specialist escalation for high-confidence Security / Perf / Breaking-Infra risks
            max_spec = max(omni_radar["security_vuln"], omni_radar["perf_resource"], omni_radar["breaking_api_infra"])
            if lang == "infra":
                risk = 0.45 * risk + 0.55 * max(omni_radar["logic_regression"], omni_radar["breaking_api_infra"])
            elif max_spec >= 0.72:
                risk = max(risk, 0.78 * max_spec)
            # Benign-refactor false-positive suppression when all specialist hazards are very low
            elif (
                omni_radar["benign_refactor"] >= 0.55
                and omni_radar["security_vuln"] < 0.15
                and omni_radar["perf_resource"] < 0.15
                and omni_radar["breaking_api_infra"] < 0.15
                and sem_1tok_risk < 0.45
            ):
                risk = float(risk * (1.0 - 0.35 * omni_radar["benign_refactor"]))

        # Explainable structural & multi-head risk signals alongside latent JEPA energy
        reasons: list[str] = []
        if nf[10] < -0.15:
            reasons.append("net_guard_removal")
        if nf[13] < -0.15:
            reasons.append("signature_or_export_removal")
        if deleted > added * 2 and deleted >= 6:
            reasons.append("heavy_deletion_ratio")
        if a_num[0, 0, 16] < 0.5 and (added + deleted) >= 15:
            reasons.append("no_accompanied_test_update")
        if is_micro_edit and sem_1tok_risk >= 0.45:
            reasons.append("subtle_1tok_or_logic_edit")
        if stripped_comments >= 2 and is_micro_edit:
            reasons.append("comment_camouflage_stripped")
        if omni_radar is not None:
            if omni_radar["security_vuln"] >= 0.65:
                reasons.append("SECURITY:high_vulnerability_risk")
            if omni_radar["perf_resource"] >= 0.65:
                reasons.append("PERF:concurrency_or_resource_leak_risk")
            if omni_radar["breaking_api_infra"] >= 0.65:
                reasons.append("BREAKING:api_or_infra_config_risk")
            if omni_radar["benign_refactor"] >= 0.65 and max(omni_radar["security_vuln"], omni_radar["perf_resource"]) < 0.35:
                reasons.append("BENIGN_REFACTOR:safe_simplification")

        verdict = "HIGH_RISK" if risk >= 0.65 else ("MEDIUM_RISK" if risk >= 0.35 else "SAFE")
        return {
            "name": name,
            "verdict": verdict,
            "regression_risk": round(risk, 4),
            "struct_risk": round(struct_risk, 4),
            "semantic_1tok_risk": round(sem_1tok_risk, 4),
            "omni_radar": omni_radar,
            "latent_delta_norm": round(delta_norm, 3),
            "language": lang,
            "files": files[:6],
            "added": added,
            "deleted": deleted,
            "comment_lines_stripped": stripped_comments,
            "structural_flags": reasons,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def rank_patches(self, patches: list[tuple[str, str]]) -> list[dict[str, Any]]:
        scored = [self.score_diff(diff_txt, name=name) for name, diff_txt in patches]
        scored.sort(key=lambda d: d["regression_risk"])
        for idx, item in enumerate(scored, 1):
            item["rank"] = idx
        return scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4060 Code-JEPA Patch Guard & Multi-Candidate Ranker.")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt")
    parser.add_argument("--e2e-v3", action="store_true", help="Enable V3 End-to-End Unfrozen UniXcoder 1-token expert.")
    parser.add_argument("--encoder", type=str, default="microsoft/unixcoder-base")
    parser.add_argument("--repo", type=Path, default=None, help="Score uncommitted git diff of this repository.")
    parser.add_argument("--patch", type=Path, default=None, help="Score a single unified diff file.")
    parser.add_argument("--rank", type=Path, nargs="*", default=None, help="Rank multiple candidate patch files.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    v3_path = (REPO_ROOT / "data" / "e2e_unixcoder_v3_1tok.pt") if args.e2e_v3 else None
    guard = CodeJEPAPatchGuard(ckpt_path=args.ckpt, e2e_v3_ckpt_path=v3_path, encoder_name=args.encoder)
    items: list[tuple[str, str]] = []
    if args.repo is not None:
        proc = subprocess.run(["git", "diff", "-U1"], cwd=str(args.repo), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        diff_txt = proc.stdout.decode("utf-8", errors="replace")
        if not diff_txt.strip():
            print("No uncommitted git diff found.")
            return 0
        items.append((f"git-diff:{args.repo.name}", diff_txt))
    if args.patch is not None:
        items.append((args.patch.name, args.patch.read_text(encoding="utf-8", errors="replace")))
    if args.rank:
        for p in args.rank:
            items.append((p.name, p.read_text(encoding="utf-8", errors="replace")))
    if not items:
        print("Provide --repo, --patch, or --rank <files...>.")
        return 2

    ranked = guard.rank_patches(items)
    if args.json:
        print(json.dumps(ranked, indent=2, ensure_ascii=False))
    else:
        for r in ranked:
            print(
                f"[Rank #{r['rank']}] {r['verdict']:11s} risk={r['regression_risk']:.4f} "
                f"(struct={r['struct_risk']:.4f}, sem1tok={r['semantic_1tok_risk']:.4f}, {r['latency_ms']}ms) | "
                f"{r['name']} ({r['language']}, +{r['added']}/-{r['deleted']}) flags={r['structural_flags']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
