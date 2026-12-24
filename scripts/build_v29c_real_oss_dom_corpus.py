"""V2.9c Corpus Builder: CDP-Fixed Full-Stack Rebuild + Real OSS Runtime DOM Trajectories.

Zero Docker, Zero Playwright (uses headless Microsoft Edge via `scripts/v27_cdp_probe.mjs`).
Preserves historical `data/v29_exec_fullstack_corpus.jsonl` and `docs/v29/corpus_summary.json`
untouched (append-only discipline).

Produces:
  1) `data/v29c_exec_fullstack_corpus.jsonl` + `docs/v29/v29c_corpus_summary.json`
     Re-runs the 12 Python/SQLite + HTML/JS full-stack apps x 13 mutations (156 transitions)
     with the fixed `clipped_element_count` vertical-clip CDP check, verifying that
     `bug_fe_css_clip_overflow` now records real `exec_fail=1` instead of false `pass`.
  2) `data/v29c_real_oss_dom_corpus.jsonl` + `docs/v29/v29c_real_oss_corpus_summary.json`
     Executes real open-source interactive web apps from `data/_github_ui_repos/`:
       - Train (16 apps from first 37 non-starter dirs of `bradtraversy/50projects50days`)
       - Strictly unseen OOD (canonical last 12 dirs of `bradtraversy/50projects50days`
         + `gabrielecirulli/2048` — 0% overlap with train and all prior project models)
     Every `exec_fail` label is measured strictly from real Edge CDP execution delta
     between baseline (`pr0`) and mutated app (`pr1`), never from regexes.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v29_exec_fullstack_corpus import APPS as V29_APPS, _eval_app as _eval_v29_app  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import (  # noqa: E402
    compute_unified_diff,
    extract_dom_vector,
    probe_web_dir_with_cdp,
)

UI_REPOS_DIR = REPO_ROOT / "data" / "_github_ui_repos"
OUT_V29C_JSONL = REPO_ROOT / "data" / "v29c_exec_fullstack_corpus.jsonl"
OUT_V29C_SUMMARY = REPO_ROOT / "docs" / "v29" / "v29c_corpus_summary.json"
OUT_OSS_JSONL = REPO_ROOT / "data" / "v29c_real_oss_dom_corpus.jsonl"
OUT_OSS_SUMMARY = REPO_ROOT / "docs" / "v29" / "v29c_real_oss_corpus_summary.json"

# 16 diverse interactive train apps chosen strictly from indices 0..36 (never the held-out last 12).
TRAIN_50P_SELECTED = [
    "animated-countdown",
    "auto-text-effect",
    "button-ripple-effect",
    "custom-range-slider",
    "double-click-heart",
    "drink-water",
    "expanding-cards",
    "faq-collapse",
    "feedback-ui-design",
    "good-cheap-fast",
    "hidden-search",
    "incrementing-counter",
    "mobile-tab-navigation",
    "notes-app",
    "password-generator",
    "progress-steps",
]


def _discover_oss_apps() -> list[dict[str, Any]]:
    apps: list[dict[str, Any]] = []
    p50 = UI_REPOS_DIR / "bradtraversy__50projects50days"
    subdirs = sorted([d for d in p50.iterdir() if d.is_dir() and (d / "index.html").exists() and not d.name.startswith(".")])
    n_train_50 = max(1, len(subdirs) - 12)
    train_pool = {d.name: d for d in subdirs[:n_train_50]}
    ood_dirs = subdirs[n_train_50:]

    for name in TRAIN_50P_SELECTED:
        if name in train_pool:
            apps.append({"app": f"50p:{name}", "repo": "bradtraversy__50projects50days", "split": "train", "dir": train_pool[name]})

    for d in ood_dirs:
        apps.append({"app": f"50p:{d.name}", "repo": "bradtraversy__50projects50days", "split": "ood", "dir": d})

    r2048 = UI_REPOS_DIR / "gabrielecirulli__2048"
    if r2048.exists() and (r2048 / "index.html").exists():
        apps.append({"app": "2048:game", "repo": "gabrielecirulli__2048", "split": "ood", "dir": r2048})
    return apps


def _find_assets(app_dir: Path) -> tuple[Path, Path | None, Path | None]:
    html_p = app_dir / "index.html"
    css_p = app_dir / "style.css" if (app_dir / "style.css").exists() else None
    if css_p is None:
        cands = sorted(app_dir.rglob("*.css"))
        css_p = cands[0] if cands else None
    js_p = app_dir / "script.js" if (app_dir / "script.js").exists() else None
    if js_p is None:
        cands = sorted([p for p in app_dir.rglob("*.js") if "polyfill" not in p.name.lower() and "bind_classlist" not in p.name.lower()])
        js_p = cands[0] if cands else None
    return html_p, css_p, js_p


def _strip_local_stylesheet_links(html: str) -> str:
    # Remove local stylesheet <link> tags (keep external fonts/icons untouched to avoid network flakiness)
    pat = re.compile(r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*href=["\'](?!https?://|//)[^"\']+["\'][^>]*>', re.IGNORECASE)
    new_html, n = pat.subn("<!-- stylesheet link removed -->", html, count=1)
    if n > 0:
        return new_html
    pat_any = re.compile(r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*>', re.IGNORECASE)
    return pat_any.subn("<!-- stylesheet removed -->", html, count=1)[0]


def _make_oss_mutations(html: str, css: str | None, js: str | None) -> list[dict[str, Any]]:
    muts: list[dict[str, Any]] = [
        # --- 3 Clean Benign Edits ---
        {
            "kind": "clean_css_comment",
            "html": html,
            "css": (css + "\n/* minor spacing review */\nbody { -webkit-font-smoothing: antialiased; }\n") if css is not None else None,
            "js": js,
        },
        {
            "kind": "clean_html_meta_attr",
            "html": html.replace("<body", '<body data-ui-rev="2"', 1) if "<body" in html else html + "\n<!-- rev 2 -->\n",
            "css": css,
            "js": js,
        },
        {
            "kind": "clean_js_refactor_note",
            "html": html,
            "css": css,
            "js": ("/* init verified */\nconst __uiRevTag = 2;\n" + js) if js is not None else None,
        },
        # --- 5 Realistic Runtime Regressions ---
        {
            "kind": "bug_js_runtime_error",
            "html": html,
            "css": css,
            "js": ("undefinedBootstrapInit();\n" + js) if js is not None else None,
        },
        {
            "kind": "bug_js_syntax_error",
            "html": html,
            "css": css,
            "js": (js + "\nfunction __broken( { return ;\n") if js is not None else None,
        },
        {
            "kind": "bug_js_drop_click_listener",
            "html": html,
            "css": css,
            "js": (
                re.sub(r"(['\"])click\1", r"\1__disabled_click\1", js)
                if (js is not None and re.search(r"['\"]click['\"]", js))
                else (("window.__listenerDisabled = true;\n" + js.replace("addEventListener(", "void(")) if js is not None else None)
            ),
        },
        {
            "kind": "bug_css_strip_stylesheet",
            "html": _strip_local_stylesheet_links(html),
            "css": css,
            "js": js,
        },
        {
            "kind": "bug_css_clip_overflow",
            "html": html,
            "css": (
                css
                + "\nbody > div, main, section, .container, .game-container, .wrapper, .card { max-height: 24px !important; overflow: hidden !important; }\n"
            )
            if css is not None
            else None,
            "js": js,
        },
    ]
    return [m for m in muts if not (m["html"] == html and m["css"] == css and m["js"] == js)]


def _compute_exec_delta_label(pr0: dict[str, Any], pr1: dict[str, Any]) -> tuple[int, dict[str, bool]]:
    d0, d1 = pr0.get("dom") or {}, pr1.get("dom") or {}
    i0, i1 = pr0.get("interaction") or {}, pr1.get("interaction") or {}
    pe0, pe1 = len(pr0.get("page_errors") or []), len(pr1.get("page_errors") or [])
    ce0, ce1 = len(pr0.get("console_errors") or []), len(pr1.get("console_errors") or [])

    flags = {
        "probe_failed": not bool(pr1.get("ok")),
        "new_page_error": pe1 > pe0,
        "new_console_error": ce1 > ce0,
        "lost_style": int(d0.get("style_count", 0)) > 0 and int(d1.get("style_count", 0)) < int(d0.get("style_count", 0)),
        "lost_boxes": int(d0.get("visible_boxes", 0)) > 2 and int(d1.get("visible_boxes", 0)) == 0,
        "new_clip": (not bool(d0.get("overflow_clipped")) and bool(d1.get("overflow_clipped")))
        or (int(d1.get("clipped_element_count", 0)) > int(d0.get("clipped_element_count", 0))),
        "lost_interaction": bool(i0.get("dom_text_changed")) and (not bool(i1.get("dom_text_changed"))),
        "lost_text": int(d0.get("visible_text_len", 0)) > 20
        and int(d1.get("visible_text_len", 0)) < int(d0.get("visible_text_len", 0)) * 0.5,
    }
    return int(any(flags.values())), flags


def _eval_oss_app(spec: dict[str, Any]) -> list[dict[str, Any]]:
    app_dir: Path = spec["dir"]
    html_p, css_p, js_p = _find_assets(app_dir)
    base_html = html_p.read_text(encoding="utf-8", errors="replace")
    base_css = css_p.read_text(encoding="utf-8", errors="replace") if css_p else None
    base_js = js_p.read_text(encoding="utf-8", errors="replace") if js_p else None

    with tempfile.TemporaryDirectory(prefix="v29c_oss_") as td:
        work = Path(td) / "app"
        shutil.copytree(app_dir, work, ignore=shutil.ignore_patterns(".git", "node_modules"))
        rel_html = html_p.relative_to(app_dir)
        rel_css = css_p.relative_to(app_dir) if css_p else None
        rel_js = js_p.relative_to(app_dir) if js_p else None

        pr0 = probe_web_dir_with_cdp(work, rel_html.as_posix(), out_png=None, timeout_sec=15.0)
        dom_0 = extract_dom_vector(
            pr0.get("dom") or {},
            pr0.get("interaction") or {},
            pr0.get("console_errors") or [],
            pr0.get("page_errors") or [],
        ).tolist()

        rows: list[dict[str, Any]] = []
        for m in _make_oss_mutations(base_html, base_css, base_js):
            # Restore baseline files first, then apply only this mutation
            (work / rel_html).write_text(m["html"], encoding="utf-8")
            if rel_css is not None and m["css"] is not None:
                (work / rel_css).write_text(m["css"], encoding="utf-8")
            if rel_js is not None and m["js"] is not None:
                (work / rel_js).write_text(m["js"], encoding="utf-8")

            pr1 = probe_web_dir_with_cdp(work, rel_html.as_posix(), out_png=None, timeout_sec=15.0)
            dom_1 = extract_dom_vector(
                pr1.get("dom") or {},
                pr1.get("interaction") or {},
                pr1.get("console_errors") or [],
                pr1.get("page_errors") or [],
            ).tolist()
            exec_fail, flags = _compute_exec_delta_label(pr0, pr1)

            diffs = []
            if m["html"] != base_html:
                diffs.append(compute_unified_diff(base_html, m["html"], f"{spec['app']}/{rel_html.as_posix()}"))
            if rel_css is not None and m["css"] is not None and m["css"] != base_css:
                diffs.append(compute_unified_diff(base_css or "", m["css"], f"{spec['app']}/{rel_css.as_posix()}"))
            if rel_js is not None and m["js"] is not None and m["js"] != base_js:
                diffs.append(compute_unified_diff(base_js or "", m["js"], f"{spec['app']}/{rel_js.as_posix()}"))
            diff_all = "\n".join(d for d in diffs if d.strip())
            topo_24 = extract_zero_truncation_diff_topology(diff_all).tolist()

            rows.append({
                "app": spec["app"],
                "repo": spec["repo"],
                "split": spec["split"],
                "mutation": m["kind"],
                "diff": diff_all,
                "topo_24": topo_24,
                "dom_0": dom_0,
                "dom_1": dom_1,
                "exec_fail": exec_fail,
                "delta_flags": flags,
                "base_clipped_count": int((pr0.get("dom") or {}).get("clipped_element_count", 0)),
                "mut_clipped_count": int((pr1.get("dom") or {}).get("clipped_element_count", 0)),
                "base_style_count": int((pr0.get("dom") or {}).get("style_count", 0)),
                "mut_style_count": int((pr1.get("dom") or {}).get("style_count", 0)),
                "base_page_errors": len(pr0.get("page_errors") or []),
                "mut_page_errors": len(pr1.get("page_errors") or []),
                "base_dom_changed": bool((pr0.get("interaction") or {}).get("dom_text_changed")),
                "mut_dom_changed": bool((pr1.get("interaction") or {}).get("dom_text_changed")),
            })

            # Reset mutated files back to baseline
            (work / rel_html).write_text(base_html, encoding="utf-8")
            if rel_css is not None and base_css is not None:
                (work / rel_css).write_text(base_css, encoding="utf-8")
            if rel_js is not None and base_js is not None:
                (work / rel_js).write_text(base_js, encoding="utf-8")

    n_fail = sum(r["exec_fail"] for r in rows)
    print(f"  [OSS {spec['split']:5s}] {spec['app']:28s} n={len(rows)} pass={len(rows)-n_fail} fail={n_fail}", flush=True)
    return rows


def _summarize(rows: list[dict[str, Any]], elapsed: float, app_key: str = "app") -> dict[str, Any]:
    tr = [r for r in rows if r["split"] == "train"]
    ood = [r for r in rows if r["split"] == "ood"]
    by_mut: dict[str, dict[str, int]] = {}
    for r in rows:
        m = r["mutation"]
        by_mut.setdefault(m, {"pass": 0, "fail": 0})
        by_mut[m]["fail" if r["exec_fail"] else "pass"] += 1
    return {
        "elapsed_sec": round(elapsed, 1),
        "n_apps_train": len({r[app_key] for r in tr}),
        "n_apps_ood": len({r[app_key] for r in ood}),
        "n_total_transitions": len(rows),
        "n_train_transitions": len(tr),
        "n_ood_transitions": len(ood),
        "train_fail_rate": round(sum(r["exec_fail"] for r in tr) / max(1, len(tr)), 4),
        "ood_fail_rate": round(sum(r["exec_fail"] for r in ood) / max(1, len(ood)), 4),
        "by_mutation_real_exec_outcome": dict(sorted(by_mut.items())),
    }


def main() -> None:
    OUT_V29C_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_V29C_JSONL.parent.mkdir(parents=True, exist_ok=True)

    # Part A: Rebuild 12 full-stack apps with fixed CDP vertical clip detection
    t0 = time.time()
    print("[V2.9c Part A] Rebuilding 12 full-stack apps x 13 mutations with fixed CDP vertical-clip probe ...", flush=True)
    v29c_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_eval_v29_app, app) for app in V29_APPS]
        for fut in as_completed(futs):
            v29c_rows.extend(fut.result())
    v29c_rows.sort(key=lambda r: (r["split"], r["app"], r["mutation"]))
    with OUT_V29C_JSONL.open("w", encoding="utf-8") as f:
        for r in v29c_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s_a = _summarize(v29c_rows, time.time() - t0)
    s_a["clip_fix_verified"] = bool(s_a["by_mutation_real_exec_outcome"].get("bug_fe_css_clip_overflow", {}).get("fail", 0) == 12)
    OUT_V29C_SUMMARY.write_text(json.dumps(s_a, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V2.9c Part A] Done in {s_a['elapsed_sec']}s | clip_fix_verified={s_a['clip_fix_verified']}", flush=True)

    # Part B: Real Open-Source Interactive Web Apps via Edge CDP
    t1 = time.time()
    oss_apps = _discover_oss_apps()
    print(f"[V2.9c Part B] Executing {len(oss_apps)} real OSS web apps via Edge CDP ({sum(1 for a in oss_apps if a['split']=='train')} train / {sum(1 for a in oss_apps if a['split']=='ood')} OOD) ...", flush=True)
    oss_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_eval_oss_app, spec) for spec in oss_apps]
        for fut in as_completed(futs):
            oss_rows.extend(fut.result())
    oss_rows.sort(key=lambda r: (r["split"], r["app"], r["mutation"]))
    with OUT_OSS_JSONL.open("w", encoding="utf-8") as f:
        for r in oss_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s_b = _summarize(oss_rows, time.time() - t1)
    s_b["train_apps"] = sorted({r["app"] for r in oss_rows if r["split"] == "train"})
    s_b["ood_apps"] = sorted({r["app"] for r in oss_rows if r["split"] == "ood"})
    OUT_OSS_SUMMARY.write_text(json.dumps(s_b, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V2.9c Part B] Done in {s_b['elapsed_sec']}s | total={s_b['n_total_transitions']} train_fail={s_b['train_fail_rate']} ood_fail={s_b['ood_fail_rate']}", flush=True)


if __name__ == "__main__":
    main()
