"""Harvest & Assemble Multi-Domain Omni-JEPA V4 Dataset (C++, Web Security, Infra/CI/Docker/YAML,
and Multi-Head Supervised Labels) with STRICT Zero-Leakage Repo Split.

Sources (100% free, local git + cached open-source repos, ZERO overlap with Terminal-Bench 4.1):
  1. New shallow clones (direct git, proxy-stripped):
       - fmtlib/fmt (C++ memory/bounds/format safety)
       - pallets/werkzeug (Python Web security: XSS/header injection/traversal/auth — HELD OUT for Security OOD!)
  2. Already cached repos in data/_git_cache/ (zero network wait):
       - fastapi/fastapi, BurntSushi/ripgrep, pytest-dev/pytest (code commits if not yet harvested)
       - Infra / Config commits (Dockerfile, *.yml, *.yaml, *.toml, *.sql) across all cached repos
  3. Existing 13 JSONLs in data/github_commits_corpus/ (27,395 commits)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from harvest_github_commits import (  # noqa: E402
    _COMMIT_SEP,
    _FEAT_RE,
    _FIX_RE,
    _REFACTOR_RE,
    _REVERT_RE,
    _TEST_PATH_RE,
    RepoTarget,
    _diff_structural_features,
    _run_git,
    invert_unified_diff,
)

CORPUS_DIR = REPO_ROOT / "data" / "github_commits_corpus"
CACHE_DIR = REPO_ROOT / "data" / "_git_cache"
OMNI_DIR = REPO_ROOT / "data" / "omni_v4_corpus"
OMNI_DIR.mkdir(parents=True, exist_ok=True)

NEW_REPOS: tuple[RepoTarget, ...] = (
    RepoTarget("fmtlib__fmt", "https://github.com/fmtlib/fmt.git", "cpp", 1200),
    RepoTarget("pallets__werkzeug", "https://github.com/pallets/werkzeug.git", "python", 1400),
)

_INFRA_EXTS = frozenset({".yml", ".yaml", ".toml", ".sql", ".conf", ".ini"})
_CODE_AND_CPP_EXTS = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp",
})
_INFRA_FIX_RE = re.compile(
    r"(^|\b)(fix|fixes|fixed|broken|fail|error|crash|docker|ci|workflow|build|dep|pin|security|permission|timeout)(\b|:|\()",
    re.IGNORECASE,
)


def _filter_diff_by_exts(
    raw_diff: str,
    allowed_exts: frozenset[str],
    *,
    allow_dockerfile: bool = False,
    max_chars: int = 3200,
) -> tuple[str, list[str], int, int]:
    chunks = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    kept: list[str] = []
    files: list[str] = []
    added = 0
    deleted = 0
    for ch in chunks:
        if not ch.startswith("diff --git "):
            continue
        m = re.match(r"^diff --git a/(.+?) b/(.+?)$", ch.splitlines()[0])
        if not m:
            continue
        rel = m.group(2).strip()
        low = rel.lower()
        if any(x in low for x in ("lock.json", "lock.yaml", "yarn.lock", "cargo.lock", "go.sum", "changelog", "license")):
            continue
        p = Path(rel)
        is_df = allow_dockerfile and ("dockerfile" in p.name.lower() or "compose" in p.name.lower())
        if not is_df and p.suffix.lower() not in allowed_exts:
            continue
        files.append(rel)
        for ln in ch.splitlines():
            if ln.startswith("+") and not ln.startswith("+++"):
                added += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                deleted += 1
        kept.append(ch)
    joined = "\n".join(kept).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n... [truncated]"
    return joined, files, added, deleted


def clone_if_needed(target: RepoTarget) -> Path | None:
    repo_dir = CACHE_DIR / target.slug
    if repo_dir.exists():
        return repo_dir
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    variants = [
        (["git", "-c", "http.proxy=", "-c", "https.proxy=", "clone", "--no-checkout", "--single-branch", f"--depth={target.max_commits}", target.url, str(repo_dir)], True),
        (["git", "clone", "--no-checkout", "--single-branch", f"--depth={target.max_commits}", target.url, str(repo_dir)], False),
    ]
    for cmd, direct in variants:
        shutil.rmtree(repo_dir, ignore_errors=True)
        proc = _run_git(cmd, timeout=240.0, direct=direct)
        if proc.returncode == 0:
            return repo_dir
        time.sleep(2.0)
    return None


def harvest_code_repo(target: RepoTarget, out_path: Path) -> dict[str, Any]:
    t0 = time.time()
    repo_dir = clone_if_needed(target)
    if repo_dir is None:
        return {"slug": target.slug, "ok": False, "records": 0}

    pathspecs = ["*.py", "*.ts", "*.tsx", "*.js", "*.go", "*.rs", "*.h", "*.hpp", "*.cc", "*.cpp", "*.c"]
    cmd = [
        "git", "-c", "core.quotepath=false", "log", "--no-merges",
        "-n", str(target.max_commits), "--reverse",
        f"--pretty=format:{_COMMIT_SEP}%n%H%x09%P%x09%ct%x09%s",
        "-p", "-U1", "--no-color", "--", *pathspecs,
    ]
    proc = _run_git(cmd, cwd=repo_dir, timeout=300.0)
    if proc.returncode != 0:
        return {"slug": target.slug, "ok": False, "records": 0}

    blocks = proc.stdout.decode("utf-8", errors="replace").split(_COMMIT_SEP)
    n_fwd = n_rev = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for blk in blocks:
            blk = blk.strip()
            if not blk:
                continue
            lines = blk.splitlines()
            hdr = lines[0].split("\t")
            if len(hdr) < 4:
                continue
            sha, parents, ts_s, subj = hdr[0], hdr[1], hdr[2], hdr[3]
            if not parents:
                continue
            raw_diff = "\n".join(lines[1:])
            diff_txt, files, added, deleted = _filter_diff_by_exts(raw_diff, _CODE_AND_CPP_EXTS)
            if not diff_txt or (added + deleted) < 2 or (added + deleted) > 220:
                continue
            is_fix = bool(_FIX_RE.search(subj))
            is_revert = bool(_REVERT_RE.search(subj))
            is_ref = bool(_REFACTOR_RE.search(subj))
            is_feat = bool(_FEAT_RE.search(subj))
            has_test = any(_TEST_PATH_RE.search(f) for f in files)
            nf = _diff_structural_features(diff_txt, files, added, deleted)
            pid = f"{target.slug}:{sha[:12]}" if (is_fix and not is_revert) else ""
            rec = {
                "repo": target.slug,
                "language": target.language,
                "commit_sha": sha[:12],
                "timestamp": int(ts_s) if ts_s.isdigit() else 0,
                "direction": "forward",
                "pair_id": pid,
                "subject": subj[:240],
                "files": files[:10],
                "added": added,
                "deleted": deleted,
                "has_test": has_test,
                "is_revert": is_revert,
                "is_bugfix": is_fix,
                "is_feat": is_feat,
                "is_refactor": is_ref,
                "y_risk": 1 if is_revert else 0,
                "num_features": nf,
                "text_action": f"[FILES:{', '.join(files[:5])}] [DIFF]\n{diff_txt}",
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_fwd += 1
            if is_fix and not is_revert:
                inv = invert_unified_diff(diff_txt)
                inv_nf = _diff_structural_features(inv, files, deleted, added)
                rrec = {
                    **rec,
                    "direction": "reverse_bug",
                    "added": deleted,
                    "deleted": added,
                    "y_risk": 1,
                    "num_features": inv_nf,
                    "text_action": f"[FILES:{', '.join(files[:5])}] [DIFF]\n{inv}",
                }
                fout.write(json.dumps(rrec, ensure_ascii=False) + "\n")
                n_rev += 1
    return {"slug": target.slug, "ok": True, "fwd": n_fwd, "rev": n_rev, "sec": round(time.time() - t0, 1)}


def harvest_infra_configs(out_path: Path) -> dict[str, Any]:
    """Harvest real Dockerfile / GitHub Actions YAML / Compose / TOML / SQL config commits from cached repos."""
    t0 = time.time()
    n_fwd = n_rev = 0
    repos_used = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for repo_dir in sorted(CACHE_DIR.iterdir()):
            if not repo_dir.is_dir():
                continue
            slug = repo_dir.name
            cmd = [
                "git", "-c", "core.quotepath=false", "log", "--no-merges",
                "-n", "600", "--reverse",
                f"--pretty=format:{_COMMIT_SEP}%n%H%x09%P%x09%ct%x09%s",
                "-p", "-U1", "--no-color", "--",
                "*Dockerfile*", "*docker-compose*", "*.yml", "*.yaml", "*.toml", "*.sql",
            ]
            proc = _run_git(cmd, cwd=repo_dir, timeout=120.0)
            if proc.returncode != 0:
                continue
            blocks = proc.stdout.decode("utf-8", errors="replace").split(_COMMIT_SEP)
            repo_got = 0
            for blk in blocks:
                blk = blk.strip()
                if not blk:
                    continue
                lines = blk.splitlines()
                hdr = lines[0].split("\t")
                if len(hdr) < 4:
                    continue
                sha, parents, ts_s, subj = hdr[0], hdr[1], hdr[2], hdr[3]
                if not parents:
                    continue
                raw_diff = "\n".join(lines[1:])
                diff_txt, files, added, deleted = _filter_diff_by_exts(
                    raw_diff, _INFRA_EXTS, allow_dockerfile=True, max_chars=2800
                )
                if not diff_txt or (added + deleted) < 2 or (added + deleted) > 150:
                    continue
                is_fix = bool(_INFRA_FIX_RE.search(subj))
                is_revert = bool(_REVERT_RE.search(subj))
                nf = _diff_structural_features(diff_txt, files, added, deleted)
                rec = {
                    "repo": slug,
                    "language": "infra",
                    "commit_sha": sha[:12],
                    "timestamp": int(ts_s) if ts_s.isdigit() else 0,
                    "direction": "forward",
                    "pair_id": f"infra:{slug}:{sha[:12]}" if (is_fix and not is_revert) else "",
                    "subject": subj[:240],
                    "files": files[:10],
                    "added": added,
                    "deleted": deleted,
                    "has_test": False,
                    "is_revert": is_revert,
                    "is_bugfix": is_fix,
                    "is_feat": False,
                    "is_refactor": bool(_REFACTOR_RE.search(subj)),
                    "y_risk": 1 if is_revert else 0,
                    "num_features": nf,
                    "text_action": f"[FILES:{', '.join(files[:5])}] [DIFF]\n{diff_txt}",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_fwd += 1
                repo_got += 1
                if is_fix and not is_revert:
                    inv = invert_unified_diff(diff_txt)
                    inv_nf = _diff_structural_features(inv, files, deleted, added)
                    rrec = {
                        **rec,
                        "direction": "reverse_bug",
                        "added": deleted,
                        "deleted": added,
                        "y_risk": 1,
                        "num_features": inv_nf,
                        "text_action": f"[FILES:{', '.join(files[:5])}] [DIFF]\n{inv}",
                    }
                    fout.write(json.dumps(rrec, ensure_ascii=False) + "\n")
                    n_rev += 1
            if repo_got:
                repos_used += 1
    return {"repos_used": repos_used, "fwd": n_fwd, "rev": n_rev, "sec": round(time.time() - t0, 1)}


def main() -> None:
    print("=== [1/3] Cloning & Harvesting C++ (fmtlib/fmt) + Web Security (pallets/werkzeug) ===", flush=True)
    for t in NEW_REPOS:
        out_p = OMNI_DIR / f"{t.slug}.jsonl"
        res = harvest_code_repo(t, out_p)
        print(" ", res, flush=True)

    # Also harvest already-cached fastapi & ripgrep if missing from corpus
    print("=== [2/3] Harvesting already-cached fastapi & ripgrep ===", flush=True)
    for slug, lang in (("fastapi__fastapi", "python"), ("BurntSushi__ripgrep", "rust")):
        if (CACHE_DIR / slug).exists() and not (CORPUS_DIR / f"{slug}.jsonl").exists():
            res = harvest_code_repo(RepoTarget(slug, "", lang, 1500), OMNI_DIR / f"{slug}.jsonl")
            print(" ", res, flush=True)

    print("=== [3/3] Harvesting Infra/Config (Dockerfile/YAML/TOML/SQL) across all cached repos ===", flush=True)
    infra_res = harvest_infra_configs(OMNI_DIR / "_infra_configs.jsonl")
    print(" ", infra_res, flush=True)


if __name__ == "__main__":
    main()
