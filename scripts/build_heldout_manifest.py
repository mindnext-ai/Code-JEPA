"""Deterministic stratified builder for the frozen 12-task Terminal-Bench 4.1 held-out set.

Zero test leakage: reads ONLY `task.toml` and `environment/Dockerfile` (never touches
`tests/` or `solution/`). Excludes the 5 `fast-5` dev tasks, GPU tasks, compose tasks,
heavy Conda/CAD/browser builds, and tasks with `build_timeout_sec > 600`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_ROOT = REPO_ROOT / "vendor" / "terminal-bench-4.1" / "tasks"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "terminal_bench_v41_heldout12.json"

DEV_FAST5_IDS: frozenset[str] = frozenset(
    {
        "bun-sourcemap-leak",
        "batched-eval-parity",
        "cargo-flight-dispatch",
        "embedding-drift-monitor",
        "data-anonymization",
    }
)

HEAVY_DOCKERFILE_KEYWORDS: tuple[str, ...] = (
    "conda",
    "mamba",
    "sagemath",
    "texlive",
    "cuda",
    "torch",
    "openfoam",
    "freecad",
    "blender",
    "chromium",
    "playwright",
)

SELECTION_RULE = (
    "deterministic stratified round-robin over eligible fast-build single-container CPU tasks "
    "(excluding Dev fast-5, GPU, compose, heavy Dockerfile keywords, and build_timeout_sec > 600) "
    "sorted by (-category_count, category_name) and alphabetical task_id"
)


def scan_eligible_heldout_pool(
    tasks_root: Path,
    *,
    exclude_ids: set[str] | frozenset[str] = DEV_FAST5_IDS,
    max_build_timeout_sec: float = 600.0,
) -> list[dict[str, Any]]:
    """Return all eligible fast-build single-container CPU tasks outside `exclude_ids`."""
    eligible: list[dict[str, Any]] = []
    for task_dir in sorted(tasks_root.iterdir()):
        if not task_dir.is_dir():
            continue
        toml_path = task_dir / "task.toml"
        if not toml_path.exists():
            continue
        if task_dir.name in exclude_ids:
            continue
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        env = cfg.get("environment", {})
        if int(env.get("gpus", 0) or 0) > 0:
            continue
        env_dir = task_dir / "environment"
        if env_dir.exists() and list(env_dir.glob("docker-compose*.y*ml")):
            continue
        build_timeout = float(env.get("build_timeout_sec", 600.0) or 600.0)
        if build_timeout > max_build_timeout_sec:
            continue
        dockerfile = env_dir / "Dockerfile"
        df_text = dockerfile.read_text(encoding="utf-8", errors="replace").lower() if dockerfile.exists() else ""
        if any(kw in df_text for kw in HEAVY_DOCKERFILE_KEYWORDS):
            continue
        meta = cfg.get("metadata", {})
        ver = cfg.get("verifier", {})
        eligible.append(
            {
                "task_id": task_dir.name,
                "category": str(meta.get("category") or "unknown"),
                "subcategory": str(meta.get("subcategory") or ""),
                "expert_time_estimate_hours": meta.get("expert_time_estimate_hours"),
                "artifacts": [str(a) for a in cfg.get("artifacts", [])],
                "build_timeout_sec": build_timeout,
                "verifier_timeout_sec": float(ver.get("timeout_sec", 600.0) or 600.0),
            }
        )
    return eligible


def select_stratified_tasks(pool: list[dict[str, Any]], count: int = 12) -> list[dict[str, Any]]:
    """Select `count` tasks deterministically by stratified round-robin across categories."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        by_cat.setdefault(row["category"], []).append(row)
    for rows in by_cat.values():
        rows.sort(key=lambda r: r["task_id"])

    ordered_cats = sorted(by_cat.keys(), key=lambda c: (-len(by_cat[c]), c))
    selected: list[dict[str, Any]] = []
    idx_by_cat = {c: 0 for c in ordered_cats}
    while len(selected) < count:
        progressed = False
        for cat in ordered_cats:
            pos = idx_by_cat[cat]
            rows = by_cat[cat]
            if pos < len(rows):
                selected.append(rows[pos])
                idx_by_cat[cat] = pos + 1
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    return selected


def compute_manifest_sha256(task_ids: list[str], selection_rule: str = SELECTION_RULE) -> str:
    """Compute canonical SHA-256 fingerprint over ordered task IDs and selection rule."""
    canonical = json.dumps({"selection_rule": selection_rule, "task_ids": task_ids}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_heldout_manifest(
    tasks_root: Path = DEFAULT_TASKS_ROOT,
    *,
    count: int = 12,
    max_build_timeout_sec: float = 600.0,
) -> dict[str, Any]:
    pool = scan_eligible_heldout_pool(tasks_root, max_build_timeout_sec=max_build_timeout_sec)
    selected = select_stratified_tasks(pool, count=count)
    task_ids = [t["task_id"] for t in selected]
    cat_counts: dict[str, int] = {}
    for t in selected:
        cat_counts[t["category"]] = cat_counts.get(t["category"], 0) + 1
    return {
        "benchmark": "terminal-bench-4.1",
        "tag": "v4.1.0",
        "split": "frozen_heldout_test",
        "dev_pool_excluded": sorted(DEV_FAST5_IDS),
        "selection_rule": SELECTION_RULE,
        "eligible_fast_pool_size": len(pool),
        "selected_count": len(selected),
        "category_distribution": dict(sorted(cat_counts.items())),
        "manifest_sha256": compute_manifest_sha256(task_ids, SELECTION_RULE),
        "tasks": selected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build frozen 12-task Terminal-Bench 4.1 held-out manifest.")
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args(argv)

    payload = build_heldout_manifest(args.tasks_root, count=args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Frozen held-out manifest written: {args.out}\n"
        f"Selected={payload['selected_count']}/{payload['eligible_fast_pool_size']} "
        f"Categories={payload['category_distribution']}\n"
        f"SHA256={payload['manifest_sha256']}"
    )
    for t in payload["tasks"]:
        print(f"  - [{t['category']:10s}] {t['task_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
