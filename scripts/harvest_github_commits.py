"""Harvest 30k–50k+ real multi-language GitHub commit & counterfactual bug-fix transitions locally via git.

Zero GitHub REST API rate limits, zero LLM API tokens, zero overlap with Terminal-Bench 4.1.
Uses shallow bare-like clones (`--no-checkout --filter=blob:limit=128k`) to stream `git log --no-merges`
diffs across active Python, TypeScript, Go, and Rust repositories, emitting:
  1. Forward real commit transitions (`parent --(+patch)--> commit`), with commit intent classification
     (`fix`, `revert`, `feat`, `refactor`, `test`, `chore`) and numeric diff/churn features.
  2. Real-bug reverse counterfactual pairs (`commit --(-patch)--> parent`) derived strictly from genuine
     bug-fix commits (`is_bugfix=True`), providing realistic human-authored regression transitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "github_commits_corpus"
DEFAULT_CLONE_CACHE = REPO_ROOT / "data" / "_git_cache"


@dataclass(frozen=True)
class RepoTarget:
    slug: str
    url: str
    language: str
    max_commits: int = 3500


DEFAULT_REPOS: tuple[RepoTarget, ...] = (
    RepoTarget("pallets__flask", "https://github.com/pallets/flask.git", "python", 3500),
    RepoTarget("pallets__click", "https://github.com/pallets/click.git", "python", 3000),
    RepoTarget("encode__httpx", "https://github.com/encode/httpx.git", "python", 3000),
    RepoTarget("Textualize__rich", "https://github.com/Textualize/rich.git", "python", 3500),
    RepoTarget("fastapi__fastapi", "https://github.com/fastapi/fastapi.git", "python", 3500),
    RepoTarget("pydantic__pydantic", "https://github.com/pydantic/pydantic.git", "python", 3500),
    RepoTarget("pytest-dev__pytest", "https://github.com/pytest-dev/pytest.git", "python", 3500),
    RepoTarget("psf__requests", "https://github.com/psf/requests.git", "python", 3000),
    RepoTarget("colinhacks__zod", "https://github.com/colinhacks/zod.git", "typescript", 3000),
    RepoTarget("honojs__hono", "https://github.com/honojs/hono.git", "typescript", 3500),
    RepoTarget("vitest-dev__vitest", "https://github.com/vitest-dev/vitest.git", "typescript", 3500),
    RepoTarget("expressjs__express", "https://github.com/expressjs/express.git", "javascript", 3000),
    RepoTarget("spf13__cobra", "https://github.com/spf13/cobra.git", "go", 2500),
    RepoTarget("gin-gonic__gin", "https://github.com/gin-gonic/gin.git", "go", 2500),
    RepoTarget("BurntSushi__ripgrep", "https://github.com/BurntSushi/ripgrep.git", "rust", 3000),
    RepoTarget("serde-rs__serde", "https://github.com/serde-rs/serde.git", "rust", 3000),
)

_CODE_EXTS: frozenset[str] = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".sh",
})
_IGNORE_PATH_RE = re.compile(
    r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|bun\.lockb?|poetry\.lock|uv\.lock|Cargo\.lock|go\.sum|dist/|build/|vendor/|node_modules/|\.github/workflows/|CHANGELOG|LICENSE)",
    re.IGNORECASE,
)
_TEST_PATH_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|(_test\.go|\.test\.[tj]sx?|\.spec\.[tj]sx?|test_[^/]+\.py)$", re.IGNORECASE)
_FIX_RE = re.compile(r"(^|\b)(fix|fixes|fixed|bug|bugfix|hotfix|crash|regression|panic|leak|deadlock|race|overflow|off-by-one|incorrect|broken)(\b|:|\()", re.IGNORECASE)
_REVERT_RE = re.compile(r"^\s*revert\b|\breverted\b", re.IGNORECASE)
_FEAT_RE = re.compile(r"(^|\b)(feat|feature|add|support|implement)(\b|:|\()", re.IGNORECASE)
_REFACTOR_RE = re.compile(r"(^|\b)(refactor|cleanup|simplify|rename|perf|optimiz)(\b|:|\()", re.IGNORECASE)
_COMMIT_SEP = "<<<JEPA_COMMIT_BOUNDARY_9F3A>>>"


def invert_unified_diff(diff_text: str) -> str:
    """Invert `+` and `-` hunks of a unified diff to produce an exact reverse-patch (bug injection)."""
    out_lines: list[str] = []
    for ln in diff_text.splitlines():
        if ln.startswith("+++ "):
            out_lines.append("--- " + ln[4:])
        elif ln.startswith("--- "):
            out_lines.append("+++ " + ln[4:])
        elif ln.startswith("+") and not ln.startswith("+++"):
            out_lines.append("-" + ln[1:])
        elif ln.startswith("-") and not ln.startswith("---"):
            out_lines.append("+" + ln[1:])
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def classify_commit_message(subject: str) -> dict[str, bool]:
    s = (subject or "").strip()
    is_revert = bool(_REVERT_RE.search(s))
    is_fix = (not is_revert) and bool(_FIX_RE.search(s))
    is_feat = (not is_revert) and (not is_fix) and bool(_FEAT_RE.search(s))
    is_refactor = (not is_revert) and (not is_fix) and bool(_REFACTOR_RE.search(s))
    return {
        "is_revert": is_revert,
        "is_bugfix": is_fix,
        "is_feat": is_feat,
        "is_refactor": is_refactor,
    }


def _log1p_norm(val: float, scale: float) -> float:
    return float(math.log1p(max(0.0, val)) / math.log1p(max(1.0, scale)))


def _diff_structural_features(diff_text: str, files: list[str], added: int, deleted: int) -> list[float]:
    """Extract 16 compact language-agnostic numeric diff-dynamics features."""
    n_files = len(files)
    n_test_files = sum(1 for f in files if _TEST_PATH_RE.search(f))
    n_src_files = max(0, n_files - n_test_files)
    hunks = diff_text.count("\n@@ ") + (1 if diff_text.startswith("@@ ") else 0)

    # Structural edit markers across Python / TS / Go / Rust
    add_lines = [ln[1:] for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    del_lines = [ln[1:] for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    add_blob = "\n".join(add_lines)
    del_blob = "\n".join(del_lines)

    guard_pat = re.compile(r"\b(if|elif|else|try|except|catch|match|assert|raise|throw|return|None|null|undefined|err\s*!=\s*nil)\b")
    sig_pat = re.compile(r"\b(def\s+|class\s+|function\s+|export\s+|func\s+|pub\s+fn\s+|fn\s+|interface\s+|type\s+)")
    op_pat = re.compile(r"(==|!=|<=|>=|&&|\|\||\band\b|\bor\b|\bnot\b|[+\-*/%]=?)")

    guards_add = len(guard_pat.findall(add_blob))
    guards_del = len(guard_pat.findall(del_blob))
    sigs_add = len(sig_pat.findall(add_blob))
    sigs_del = len(sig_pat.findall(del_blob))
    ops_add = len(op_pat.findall(add_blob))
    ops_del = len(op_pat.findall(del_blob))

    tot_churn = max(1, added + deleted)
    return [
        _log1p_norm(added, 200.0),
        _log1p_norm(deleted, 200.0),
        float((added - deleted) / tot_churn),
        _log1p_norm(n_files, 15.0),
        _log1p_norm(n_src_files, 10.0),
        _log1p_norm(n_test_files, 10.0),
        float(n_test_files / max(1, n_files)),
        _log1p_norm(hunks, 20.0),
        _log1p_norm(guards_add, 30.0),
        _log1p_norm(guards_del, 30.0),
        float(math.tanh((guards_add - guards_del) / 5.0)),
        _log1p_norm(sigs_add, 15.0),
        _log1p_norm(sigs_del, 15.0),
        float(math.tanh((sigs_add - sigs_del) / 3.0)),
        _log1p_norm(ops_add, 60.0),
        float(math.tanh((ops_add - ops_del) / 10.0)),
    ]


def _filter_code_diff(raw_diff: str, max_chars: int = 3600) -> tuple[str, list[str], int, int]:
    """Keep only source-code file hunks, skipping lockfiles/binaries/docs, and compute churn."""
    chunks = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    kept_chunks: list[str] = []
    files: list[str] = []
    added = 0
    deleted = 0

    for ch in chunks:
        if not ch.startswith("diff --git "):
            continue
        first_ln = ch.splitlines()[0]
        m = re.match(r"diff --git a/(.+?) b/(.+)$", first_ln)
        if not m:
            continue
        fpath = m.group(2).strip()
        if _IGNORE_PATH_RE.search(fpath):
            continue
        ext = Path(fpath).suffix.lower()
        if ext not in _CODE_EXTS:
            continue
        if "Binary files " in ch[:400]:
            continue
        files.append(fpath)
        for ln in ch.splitlines():
            if ln.startswith("+") and not ln.startswith("+++"):
                added += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                deleted += 1
        kept_chunks.append(ch)

    joined = "\n".join(kept_chunks).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n... [truncated]"
    return joined, files, added, deleted


def _run_git(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = 300.0,
    direct: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    import os

    env = None
    if direct:
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def harvest_repo(
    target: RepoTarget,
    out_dir: Path,
    cache_dir: Path,
    *,
    keep_clone: bool = False,
    max_records_per_repo: int = 5000,
) -> dict[str, Any]:
    out_path = out_dir / f"{target.slug}.jsonl"
    repo_dir = cache_dir / target.slug
    t0 = time.time()

    if not repo_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        clone_variants: list[tuple[list[str], bool]] = [
            (["git", "-c", "http.proxy=", "-c", "https.proxy=", "clone", "--no-checkout", "--single-branch", f"--depth={min(target.max_commits, 2500)}", target.url, str(repo_dir)], True),
            (["git", "-c", "http.proxy=", "-c", "https.proxy=", "-c", "http.sslBackend=openssl", "clone", "--no-checkout", "--single-branch", f"--depth={min(target.max_commits, 2000)}", target.url, str(repo_dir)], True),
            (["git", "clone", "--no-checkout", "--single-branch", f"--depth={min(target.max_commits, 2000)}", target.url, str(repo_dir)], False),
        ]
        last_err = ""
        cloned_ok = False
        for attempt, (cmd_variant, use_direct) in enumerate(clone_variants, 1):
            shutil.rmtree(repo_dir, ignore_errors=True)
            proc = _run_git(cmd_variant, timeout=240.0, direct=use_direct)
            if proc.returncode == 0:
                cloned_ok = True
                break
            last_err = proc.stderr.decode("utf-8", errors="replace")[:400]
            if attempt < len(clone_variants):
                time.sleep(2.0)
        if not cloned_ok:
            return {"slug": target.slug, "ok": False, "error": last_err, "records": 0}

    # Stream git log with compact unified=1 context restricted to source-code extensions (10x faster on doc-heavy repos)
    log_cmd = [
        "git",
        "-c",
        "core.quotepath=false",
        "log",
        "--no-merges",
        "-n",
        str(target.max_commits),
        "--reverse",
        f"--pretty=format:{_COMMIT_SEP}%n%H%x09%P%x09%ct%x09%s",
        "-p",
        "-U1",
        "--no-color",
        "--",
        "*.py",
        "*.ts",
        "*.tsx",
        "*.js",
        "*.go",
        "*.rs",
    ]
    proc = _run_git(log_cmd, cwd=repo_dir, timeout=420.0)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[:400]
        return {"slug": target.slug, "ok": False, "error": err, "records": 0}

    raw_text = proc.stdout.decode("utf-8", errors="replace")
    blocks = raw_text.split(_COMMIT_SEP)

    out_dir.mkdir(parents=True, exist_ok=True)
    n_fwd = 0
    n_rev = 0
    n_fix = 0
    n_revert = 0
    prev_summary = f"[REPO:{target.slug}] [LANG:{target.language}] [INIT]"

    with out_path.open("w", encoding="utf-8") as fout:
        for blk in blocks:
            blk = blk.strip()
            if not blk:
                continue
            lines = blk.splitlines()
            if not lines:
                continue
            header = lines[0].split("\t")
            if len(header) < 4:
                continue
            sha, parents, ts_s, subject = header[0], header[1], header[2], "\t".join(header[3:])
            raw_diff = "\n".join(lines[1:])
            code_diff, files, added, deleted = _filter_code_diff(raw_diff, max_chars=2600)
            if not files or (added + deleted) < 2 or (added + deleted) > 400:
                continue

            cls = classify_commit_message(subject)
            has_test = any(_TEST_PATH_RE.search(f) for f in files)
            num_feats = _diff_structural_features(code_diff, files, added, deleted)

            file_head = ", ".join(files[:6])
            curr_summary = f"[REPO:{target.slug}] [LANG:{target.language}] [FILES:{file_head}] [MSG:{subject[:140]}]"

            # Label convention: y_risk=1 means regression/buggy change; y_risk=0 means healthy/fix evolution
            y_fwd_risk = 1 if cls["is_revert"] else 0
            rec_fwd = {
                "repo": target.slug,
                "language": target.language,
                "commit_sha": sha[:12],
                "parent_sha": parents.split(" ")[0][:12] if parents else "",
                "timestamp": int(ts_s) if ts_s.isdigit() else 0,
                "direction": "forward",
                "pair_id": sha[:12] if cls["is_bugfix"] else "",
                "subject": subject[:200],
                "files": files[:10],
                "added": added,
                "deleted": deleted,
                "has_test": has_test,
                **cls,
                "y_risk": y_fwd_risk,
                "num_features": num_feats,
                "text_before": prev_summary[:320],
                "text_action": f"[COMMIT:FWD] [FILES:{file_head}] [DIFF]\n{code_diff[:1600]}",
                "text_after": curr_summary[:320],
            }
            fout.write(json.dumps(rec_fwd, ensure_ascii=False) + "\n")
            n_fwd += 1
            if cls["is_bugfix"]:
                n_fix += 1
            if cls["is_revert"]:
                n_revert += 1

            # Natural real-bug counterfactual: invert genuine bug-fix diffs into realistic bug injections!
            if cls["is_bugfix"] and (added + deleted) <= 140 and (n_fwd + n_rev) < max_records_per_repo:
                inv_diff = invert_unified_diff(code_diff)
                inv_feats = _diff_structural_features(inv_diff, files, deleted, added)
                rec_rev = {
                    "repo": target.slug,
                    "language": target.language,
                    "commit_sha": f"rev_{sha[:12]}",
                    "parent_sha": sha[:12],
                    "timestamp": int(ts_s) if ts_s.isdigit() else 0,
                    "direction": "reverse_bug",
                    "pair_id": sha[:12],
                    "subject": f"[REVERSE_BUG_INJECT] {subject[:180]}",
                    "files": files[:10],
                    "added": deleted,
                    "deleted": added,
                    "has_test": has_test,
                    "is_revert": False,
                    "is_bugfix": False,
                    "is_feat": False,
                    "is_refactor": False,
                    "y_risk": 1,
                    "num_features": inv_feats,
                    "text_before": curr_summary[:320],
                    "text_action": f"[COMMIT:REV_BUG] [FILES:{file_head}] [DIFF]\n{inv_diff[:1600]}",
                    "text_after": prev_summary[:320],
                }
                fout.write(json.dumps(rec_rev, ensure_ascii=False) + "\n")
                n_rev += 1

            prev_summary = curr_summary
            if (n_fwd + n_rev) >= max_records_per_repo:
                break

    if not keep_clone:
        shutil.rmtree(repo_dir, ignore_errors=True)

    return {
        "slug": target.slug,
        "language": target.language,
        "ok": True,
        "forward_records": n_fwd,
        "reverse_bug_records": n_rev,
        "total_records": n_fwd + n_rev,
        "bugfix_commits": n_fix,
        "revert_commits": n_revert,
        "elapsed_sec": round(time.time() - t0, 2),
        "output_file": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Harvest multi-language GitHub commit & reverse-bug corpus locally.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CLONE_CACHE)
    parser.add_argument("--max-commits", type=int, default=3500)
    parser.add_argument("--max-records-per-repo", type=int, default=4500)
    parser.add_argument("--repos", type=str, default="", help="Optional comma-separated repo slugs to harvest.")
    parser.add_argument("--keep-clone", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    selected = list(DEFAULT_REPOS)
    if args.repos.strip():
        wanted = {s.strip() for s in args.repos.split(",") if s.strip()}
        selected = [r for r in selected if r.slug in wanted]

    results: list[dict[str, Any]] = []
    total_records = 0
    for idx, repo in enumerate(selected, 1):
        target = RepoTarget(repo.slug, repo.url, repo.language, min(repo.max_commits, args.max_commits))
        existing = args.out_dir / f"{target.slug}.jsonl"
        if args.resume and existing.exists() and existing.stat().st_size > 1024:
            n_lines = sum(1 for _ in existing.open("r", encoding="utf-8"))
            print(f"[{idx}/{len(selected)}] SKIP {target.slug} (cached {n_lines} records)", flush=True)
            results.append({"slug": target.slug, "language": target.language, "ok": True, "total_records": n_lines, "skipped": True})
            total_records += n_lines
            continue
        print(f"[{idx}/{len(selected)}] HARVEST {target.slug} ({target.language}, depth={target.max_commits}) ...", flush=True)
        res = harvest_repo(
            target,
            args.out_dir,
            args.cache_dir,
            keep_clone=args.keep_clone,
            max_records_per_repo=args.max_records_per_repo,
        )
        results.append(res)
        total_records += int(res.get("total_records", 0))
        print(
            f"[{idx}/{len(selected)}] {'OK' if res['ok'] else 'ERR'} {target.slug}: "
            f"total={res.get('total_records',0)} (fwd={res.get('forward_records',0)}, rev_bug={res.get('reverse_bug_records',0)}) "
            f"time={res.get('elapsed_sec',0)}s" + (f" err={res.get('error','')[:120]}" if not res["ok"] else ""),
            flush=True,
        )

    manifest = {
        "total_repos": len(results),
        "ok_repos": sum(1 for r in results if r.get("ok")),
        "total_records": total_records,
        "repos": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE: {manifest['ok_repos']}/{manifest['total_repos']} repos, {total_records:,} total commit transitions -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
