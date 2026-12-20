"""V2.8 Broad Full-Stack Repo Harvester (12 Train Expansion + 7 Sealed OOD Reserve).

Strictly enforces **0% overlap**:
  - Train pool -> `data/v28_train_repos/` (12 repos: Full-Stack, FE/UI, Python BE/ORM/Auth, TS/Go BE)
  - Sealed pool -> `data/sealed_external/` (7 NEW repos added to existing 4 = 11 total sealed external repos!)
  - Uses **single batched `git log -p` per repo** (fast with `--filter=blob:none`, avoids N HTTPS round-trips).
  - Never includes commit subjects/SHAs in model input text (`zero label leakage`).

Saves:
  - `data/v28_train_diffs.jsonl` (gitignored, raw full-stack train diffs up to 16 KB, multi-file!)
  - `data/v28_sealed_diffs.jsonl` (gitignored, raw diffs from ALL 11 sealed external repos!)
  - `docs/v28/harvest_manifest.json` (tracked summary: repos, SHAs, domains, counts, 0%-overlap check)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = REPO_ROOT / "data" / "v28_train_repos"
SEALED_DIR = REPO_ROOT / "data" / "sealed_external"
OUT_TRAIN_JSONL = REPO_ROOT / "data" / "v28_train_diffs.jsonl"
OUT_SEALED_JSONL = REPO_ROOT / "data" / "v28_sealed_diffs.jsonl"
OUT_MANIFEST = REPO_ROOT / "docs" / "v28" / "harvest_manifest.json"
SEALED_MANIFEST = REPO_ROOT / "docs" / "v27" / "sealed_manifest.json"

TRAIN_REPOS: list[dict[str, str]] = [
    # Full-Stack (API + DB + UI)
    {"repo": "simonw/datasette", "domain": "fullstack", "url": "https://github.com/simonw/datasette.git"},
    {"repo": "trpc/trpc", "domain": "fullstack_contract", "url": "https://github.com/trpc/trpc.git"},
    {"repo": "louislam/uptime-kuma", "domain": "fullstack_ui", "url": "https://github.com/louislam/uptime-kuma.git"},
    # Frontend / DOM / Interactive UI
    {"repo": "preactjs/preact", "domain": "frontend", "url": "https://github.com/preactjs/preact.git"},
    {"repo": "tanstack/table", "domain": "frontend_table", "url": "https://github.com/tanstack/table.git"},
    {"repo": "sveltejs/svelte", "domain": "frontend_reactivity", "url": "https://github.com/sveltejs/svelte.git"},
    # Python Backend / ORM / Auth / Validation
    {"repo": "sqlalchemy/sqlalchemy", "domain": "python_orm", "url": "https://github.com/sqlalchemy/sqlalchemy.git"},
    {"repo": "jpadilla/pyjwt", "domain": "python_auth", "url": "https://github.com/jpadilla/pyjwt.git"},
    {"repo": "marshmallow-code/marshmallow", "domain": "python_schema", "url": "https://github.com/marshmallow-code/marshmallow.git"},
    # TS / Node / Go Backend
    {"repo": "fastify/fastify", "domain": "node_backend", "url": "https://github.com/fastify/fastify.git"},
    {"repo": "drizzle-team/drizzle-orm", "domain": "ts_orm", "url": "https://github.com/drizzle-team/drizzle-orm.git"},
    {"repo": "go-chi/chi", "domain": "go_backend", "url": "https://github.com/go-chi/chi.git"},
]

NEW_SEALED_REPOS: list[dict[str, str]] = [
    # Class A (Frontend DOM / UI / Layout / XSS)
    {"repo": "floating-ui/floating-ui", "domain": "class_a_frontend", "url": "https://github.com/floating-ui/floating-ui.git"},
    {"repo": "radix-ui/primitives", "domain": "class_a_frontend", "url": "https://github.com/radix-ui/primitives.git"},
    {"repo": "markedjs/marked", "domain": "class_a_frontend", "url": "https://github.com/markedjs/marked.git"},
    # Class B (Full-Stack / Async API / Schema / Rust Web)
    {"repo": "usememos/memos", "domain": "class_b_fullstack", "url": "https://github.com/usememos/memos.git"},
    {"repo": "litestar-org/litestar", "domain": "class_b_backend", "url": "https://github.com/litestar-org/litestar.git"},
    {"repo": "fabian-hiller/valibot", "domain": "class_b_backend", "url": "https://github.com/fabian-hiller/valibot.git"},
    {"repo": "tokio-rs/axum", "domain": "class_b_backend", "url": "https://github.com/tokio-rs/axum.git"},
]

# Include previously cloned 4 sealed repos in sealed evaluation harvest
EXISTING_SEALED_REPOS: list[dict[str, str]] = [
    {"repo": "alpinejs/alpine", "domain": "class_a_frontend", "url": "https://github.com/alpinejs/alpine.git"},
    {"repo": "simonw/sqlite-utils", "domain": "class_b_backend", "url": "https://github.com/simonw/sqlite-utils.git"},
    {"repo": "tiangolo/typer", "domain": "class_b_backend", "url": "https://github.com/tiangolo/typer.git"},
    {"repo": "more-itertools/more-itertools", "domain": "class_b_backend", "url": "https://github.com/more-itertools/more-itertools.git"},
]

_CODE_PATTERNS = [
    "*.py", "*.js", "*.ts", "*.tsx", "*.jsx", "*.mjs", "*.vue", "*.svelte",
    "*.html", "*.css", "*.go", "*.rs", "*.sql", "*.yaml", "*.yml",
]


def _slug(repo: str) -> str:
    return repo.replace("/", "__")


def _invert_diff(diff: str) -> str:
    out: list[str] = []
    for ln in diff.splitlines():
        if ln.startswith(("--- ", "+++ ", "@@ ", "diff --git ", "index ")):
            out.append(ln)
        elif ln.startswith("+"):
            out.append("-" + ln[1:])
        elif ln.startswith("-"):
            out.append("+" + ln[1:])
        else:
            out.append(ln)
    return "\n".join(out)


def _clone_and_harvest_one(
    item: dict[str, str],
    base_dir: Path,
    *,
    depth: int,
    max_pairs: int,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    slug = _slug(item["repo"])
    dst = base_dir / slug
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    t0 = time.time()

    if not (dst / ".git").exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "git", "clone", "--depth", str(depth), "--single-branch", "--no-tags",
            item["url"], str(dst),
        ]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
            if r.returncode != 0:
                print(f"  [FAIL  ] {item['repo']:30s} clone error: {r.stderr.strip()[-100:]}", flush=True)
                return (
                    {"repo": item["repo"], "domain": item["domain"], "split": split, "ok": False, "error": r.stderr.strip()[-180:]},
                    [],
                )
        except Exception as e:
            print(f"  [FAIL  ] {item['repo']:30s} clone timeout/err", flush=True)
            return (
                {"repo": item["repo"], "domain": item["domain"], "split": split, "ok": False, "error": str(e)[:180]},
                [],
            )

    try:
        head_sha = subprocess.check_output(
            ["git", "-C", str(dst), "rev-parse", "HEAD"], env=env, text=True, timeout=15
        ).strip()
        raw_log = subprocess.check_output(
            ["git", "-C", str(dst), "log", "--no-merges", "-n", str(depth),
             "--format=@@@COMMIT@@@%H", "-p", "--unified=2", "--", *_CODE_PATTERNS],
            env=env, text=True, encoding="utf-8", errors="replace", timeout=75,
        )
    except Exception as e:
        print(f"  [FAIL  ] {item['repo']:30s} log timeout/err: {str(e)[:80]}", flush=True)
        return (
            {"repo": item["repo"], "domain": item["domain"], "split": split, "ok": False, "error": str(e)[:180]},
            [],
        )

    rows: list[dict[str, Any]] = []
    n_pairs = 0
    n_multi = 0
    n_long = 0
    for chunk in raw_log.split("@@@COMMIT@@@"):
        if n_pairs >= max_pairs or not chunk.strip():
            continue
        lines = chunk.splitlines()
        sha = lines[0].strip()
        diff = "\n".join(lines[1:]).strip()
        if not diff or len(diff) < 80 or len(diff) > 20000:
            continue
        n_add = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        n_rem = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        if n_add == 0 or n_rem == 0 or (n_add + n_rem) < 4:
            continue
        nf = diff.count("diff --git ")
        if nf > 1:
            n_multi += 1
        if len(diff) > 1600:
            n_long += 1
        rows.append({
            "repo": slug,
            "domain": item["domain"],
            "split": split,
            "pair_id": f"{slug}:{sha[:12]}",
            "n_files": nf,
            "diff_len": len(diff),
            "direction": "forward",
            "y_risk": 0,
            "diff": diff,
        })
        rows.append({
            "repo": slug,
            "domain": item["domain"],
            "split": split,
            "pair_id": f"{slug}:{sha[:12]}",
            "n_files": nf,
            "diff_len": len(diff),
            "direction": "reverse_bug",
            "y_risk": 1,
            "diff": _invert_diff(diff),
        })
        n_pairs += 1

    info = {
        "repo": item["repo"],
        "slug": slug,
        "domain": item["domain"],
        "split": split,
        "ok": True,
        "head_sha": head_sha,
        "pairs": n_pairs,
        "multi_file_pairs": n_multi,
        "long_diff_gt1600_pairs": n_long,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"  [{split:6s}] {item['repo']:30s} pairs={n_pairs:3d} multi={n_multi:3d} >1600c={n_long:3d} ({info['elapsed_sec']}s)",
        flush=True,
    )
    return info, rows


def _update_sealed_manifest(sealed_infos: list[dict[str, Any]]) -> None:
    if not SEALED_MANIFEST.exists():
        return
    mf = json.loads(SEALED_MANIFEST.read_text(encoding="utf-8"))
    slots = mf.setdefault("sealed_ood_external_slots", {})
    class_a = []
    class_b = []
    for info in sealed_infos:
        if not info.get("ok"):
            continue
        entry = {
            "repo": info["repo"],
            "local_dir": f"data/sealed_external/{info['slug']}",
            "head_sha": info["head_sha"],
            "harvested_pairs": info["pairs"],
        }
        if info["domain"].startswith("class_a"):
            class_a.append(entry)
        else:
            class_b.append(entry)
    slots["class_a_frontend_dom_interaction"]["collected_count"] = len(class_a)
    slots["class_a_frontend_dom_interaction"]["repos"] = class_a
    slots["class_a_frontend_dom_interaction"]["status"] = "populated_zero_overlap"
    slots["class_b_nonvisual_backend_cli"]["collected_count"] = len(class_b)
    slots["class_b_nonvisual_backend_cli"]["repos"] = class_b
    slots["class_b_nonvisual_backend_cli"]["status"] = "populated_zero_overlap"
    SEALED_MANIFEST.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)

    # Verify strict 0% overlap with previous 30 excluded repos
    mf = json.loads(SEALED_MANIFEST.read_text(encoding="utf-8"))
    old_excl = set(mf.get("excluded_existing_train_or_eval_ui_repos", [])) | set(
        mf.get("excluded_existing_git_cache_repos", [])
    )
    train_slugs = {_slug(x["repo"]) for x in TRAIN_REPOS}
    sealed_slugs = {_slug(x["repo"]) for x in NEW_SEALED_REPOS + EXISTING_SEALED_REPOS}
    assert len(train_slugs & sealed_slugs) == 0, f"Train/Sealed overlap: {train_slugs & sealed_slugs}"
    assert len(train_slugs & old_excl) == 0, f"Train/OldExcluded overlap: {train_slugs & old_excl}"
    assert len(sealed_slugs & old_excl) == 0, f"Sealed/OldExcluded overlap: {sealed_slugs & old_excl}"

    train_infos: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    sealed_infos: list[dict[str, Any]] = []
    sealed_rows: list[dict[str, Any]] = []

    print(f"[V2.8 Harvester] Cloning & harvesting 12 TRAIN + 11 SEALED repos (4 workers, batched git log -p) ...", flush=True)
    jobs = [(it, TRAIN_DIR, 60, 50, "train") for it in TRAIN_REPOS] + [
        (it, SEALED_DIR, 40, 28, "sealed") for it in NEW_SEALED_REPOS + EXISTING_SEALED_REPOS
    ]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_clone_and_harvest_one, it, bd, depth=dp, max_pairs=mp, split=sp) for it, bd, dp, mp, sp in jobs]
        for fut in as_completed(futs):
            info, rows = fut.result()
            if info["split"] == "train":
                train_infos.append(info)
                train_rows.extend(rows)
            else:
                sealed_infos.append(info)
                sealed_rows.extend(rows)

    train_infos.sort(key=lambda x: x["repo"])
    sealed_infos.sort(key=lambda x: x["repo"])

    with OUT_TRAIN_JSONL.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with OUT_SEALED_JSONL.open("w", encoding="utf-8") as f:
        for r in sealed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _update_sealed_manifest(sealed_infos)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "zero_overlap_verified": True,
        "train_repos_ok": sum(1 for x in train_infos if x.get("ok")),
        "train_repos_total": len(train_infos),
        "train_pairs": sum(x.get("pairs", 0) for x in train_infos),
        "train_multi_file_pairs": sum(x.get("multi_file_pairs", 0) for x in train_infos),
        "train_long_gt1600_pairs": sum(x.get("long_diff_gt1600_pairs", 0) for x in train_infos),
        "sealed_repos_ok": sum(1 for x in sealed_infos if x.get("ok")),
        "sealed_repos_total": len(sealed_infos),
        "sealed_pairs": sum(x.get("pairs", 0) for x in sealed_infos),
        "sealed_multi_file_pairs": sum(x.get("multi_file_pairs", 0) for x in sealed_infos),
        "sealed_long_gt1600_pairs": sum(x.get("long_diff_gt1600_pairs", 0) for x in sealed_infos),
        "train_repos": train_infos,
        "sealed_repos": sealed_infos,
    }
    OUT_MANIFEST.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.8 HARVEST SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("train_repos", "sealed_repos")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
