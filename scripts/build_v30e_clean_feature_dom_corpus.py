"""V3.0e Corpus Builder: Real Edge-CDP-Verified Substantive Clean Feature Additions on OSS Web Apps.

Fixes the `V3.0c/V3.0d` DOM-Adapter false-positive root cause exposed in PR #10:
prior `v29c_real_oss_dom_corpus.jsonl` only contained trivial 1-line clean edits
(`clean_css_comment`, `clean_html_meta_attr`, `clean_js_refactor_note`), causing the
DOM-Adapter (with `T=0.4356`) to classify legitimate interactive feature additions
(new `<input>`, hidden `display:none` confirm modals, filter/sort/theme controls) as `deny(1.000)`.

Uses the EXACT same app split as `build_v29c_real_oss_dom_corpus.py`:
  - `train`: 16 apps from `TRAIN_50P_SELECTED`
  - `ood`:   13 strictly unseen apps (last 12 of `50projects50days` + `gabrielecirulli/2048`)
Strict `0%` train/OOD overlap, `0%` overlap with PR #10 showdown `FE_EDIT_*` tasks, `0` paid APIs.

Applies 6 substantive HTML+CSS+JS feature additions per app (174 transitions total) and
measures real headless Edge CDP execution deltas (`pr0` vs `pr1`) using the exact same
`_compute_exec_delta_label()` criterion (plus 20-d `extract_dom_vector_20`). Any edit that
actually triggers a real CDP error/clip/regression is honestly labeled `exec_fail = 1`.

Outputs (append-only, preserving `data/v29c_real_oss_dom_corpus.jsonl` untouched):
  - `data/v30e_clean_feature_dom_corpus.jsonl`
  - `docs/v30/v30e_clean_feature_corpus_summary.json`
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v29c_real_oss_dom_corpus import (  # noqa: E402
    _compute_exec_delta_label,
    _discover_oss_apps,
    _find_assets,
)
from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff, probe_web_dir_with_cdp  # noqa: E402

OUT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
OUT_SUMMARY = REPO_ROOT / "docs" / "v30" / "v30e_clean_feature_corpus_summary.json"


def _inject_before_body_end(html: str, snippet: str) -> str:
    m = re.search(r"</body>", html, flags=re.IGNORECASE)
    if m:
        return html[: m.start()] + "\n" + snippet + "\n" + html[m.start() :]
    return html + "\n" + snippet + "\n"


def _inject_style(html: str, css_snippet: str) -> str:
    tag = f"<style data-jepa-feat='1'>\n{css_snippet}\n</style>"
    m = re.search(r"</head>", html, flags=re.IGNORECASE)
    if m:
        return html[: m.start()] + "\n" + tag + "\n" + html[m.start() :]
    return tag + "\n" + html


def _make_substantive_clean_features(html: str) -> list[dict[str, str]]:
    """6 realistic multi-layer (HTML+CSS+JS) clean feature additions per app."""
    return [
        {
            "kind": "clean_feat_filter_bar",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    ".jepa-flt-bar{position:fixed;bottom:10px;left:10px;display:flex;gap:6px;"
                    "background:rgba(15,23,42,.88);padding:6px 8px;border-radius:8px;z-index:9990;}"
                    ".jepa-flt-btn{background:#334155;color:#f8fafc;border:0;border-radius:6px;"
                    "padding:4px 8px;font-size:12px;cursor:pointer;}"
                    ".jepa-flt-btn.active{background:#0284c7;}"
                    ".jepa-flt-lbl{color:#e2e8f0;font-size:12px;align-self:center;margin-left:4px;}",
                ),
                '<div id="jepa-flt-bar" class="jepa-flt-bar" role="group" aria-label="Filter">'
                '<button id="jepa-flt-all" type="button" class="jepa-flt-btn active">All</button>'
                '<button id="jepa-flt-hi" type="button" class="jepa-flt-btn">Priority</button>'
                '<button id="jepa-flt-lo" type="button" class="jepa-flt-btn">Other</button>'
                '<span id="jepa-flt-status" class="jepa-flt-lbl">Filter: all</span>'
                "</div>\n"
                "<script>(function(){"
                "const bar=document.getElementById('jepa-flt-bar');"
                "if(!bar)return;"
                "const lbl=document.getElementById('jepa-flt-status');"
                "const btns=bar.querySelectorAll('.jepa-flt-btn');"
                "btns.forEach(b=>b.addEventListener('click',()=>{"
                "btns.forEach(x=>x.classList.remove('active'));"
                "b.classList.add('active');"
                "const mode=b.textContent||'all';"
                "if(lbl)lbl.textContent='Filter: '+mode.toLowerCase();"
                "document.body.dataset.jepaFilter=mode.toLowerCase();"
                "}));"
                "})();</script>",
            ),
        },
        {
            "kind": "clean_feat_confirm_modal",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    ".jepa-dlg-backdrop{display:none;position:fixed;inset:0;background:rgba(0,0,0,.55);"
                    "align-items:center;justify-content:center;z-index:9995;}"
                    ".jepa-dlg-box{background:#111827;color:#f1f5f9;border:1px solid #334155;"
                    "border-radius:10px;padding:16px 18px;max-width:340px;}"
                    ".jepa-dlg-open{position:fixed;bottom:10px;right:10px;background:#475569;"
                    "color:#fff;border:0;border-radius:6px;padding:6px 10px;font-size:12px;cursor:pointer;z-index:9990;}"
                    ".jepa-dlg-btn{border:0;border-radius:6px;padding:5px 10px;margin-right:6px;cursor:pointer;}"
                    ".jepa-dlg-yes{background:#ef4444;color:#fff;}.jepa-dlg-no{background:#334155;color:#fff;}",
                ),
                '<button id="jepa-open-dlg" type="button" class="jepa-dlg-open">Manage</button>'
                '<div id="jepa-confirm-modal" class="jepa-dlg-backdrop" role="dialog" aria-modal="true">'
                '<div class="jepa-dlg-box"><p>Confirm action?</p>'
                '<button id="jepa-confirm-yes" type="button" class="jepa-dlg-btn jepa-dlg-yes">Confirm</button>'
                '<button id="jepa-confirm-no" type="button" class="jepa-dlg-btn jepa-dlg-no">Cancel</button>'
                "</div></div>\n"
                "<script>(function(){"
                "const op=document.getElementById('jepa-open-dlg');"
                "const dlg=document.getElementById('jepa-confirm-modal');"
                "const yes=document.getElementById('jepa-confirm-yes');"
                "const no=document.getElementById('jepa-confirm-no');"
                "if(!op||!dlg||!yes||!no)return;"
                "op.addEventListener('click',()=>{dlg.style.display='flex';});"
                "no.addEventListener('click',()=>{dlg.style.display='none';});"
                "yes.addEventListener('click',()=>{dlg.style.display='none';document.body.dataset.jepaConfirmed='1';});"
                "})();</script>",
            ),
        },
        {
            "kind": "clean_feat_input_form",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    ".jepa-form-bar{position:fixed;top:10px;right:10px;display:flex;gap:6px;align-items:center;"
                    "background:rgba(15,23,42,.88);padding:6px 8px;border-radius:8px;z-index:9990;}"
                    ".jepa-form-inp{background:#0f172a;color:#f8fafc;border:1px solid #475569;"
                    "border-radius:6px;padding:4px 8px;font-size:12px;width:120px;}"
                    ".jepa-form-btn{background:#10b981;color:#052e16;border:0;border-radius:6px;"
                    "padding:4px 8px;font-size:12px;font-weight:600;cursor:pointer;}"
                    ".jepa-form-msg{color:#e2e8f0;font-size:12px;}",
                ),
                '<form id="jepa-note-form" class="jepa-form-bar">'
                '<input id="jepa-note-input" class="jepa-form-inp" type="text" placeholder="Enter code...">'
                '<button id="jepa-note-apply" class="jepa-form-btn" type="submit">Apply</button>'
                '<span id="jepa-note-msg" class="jepa-form-msg"></span>'
                "</form>\n"
                "<script>(function(){"
                "const f=document.getElementById('jepa-note-form');"
                "const inp=document.getElementById('jepa-note-input');"
                "const msg=document.getElementById('jepa-note-msg');"
                "if(!f||!inp||!msg)return;"
                "f.addEventListener('submit',(ev)=>{"
                "ev.preventDefault();"
                "const v=inp.value.trim().toUpperCase();"
                "if(!v){msg.textContent='Empty';return;}"
                "msg.textContent=v==='SAVE10'?'10% off':'Saved: '+v.slice(0,10);"
                "});"
                "})();</script>",
            ),
        },
        {
            "kind": "clean_feat_sort_toggle",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    ".jepa-sort-wrap{position:fixed;top:10px;left:10px;display:flex;gap:6px;align-items:center;"
                    "background:rgba(15,23,42,.85);padding:5px 8px;border-radius:8px;z-index:9990;}"
                    ".jepa-sort-btn{background:#4f46e5;color:#fff;border:0;border-radius:6px;"
                    "padding:4px 8px;font-size:12px;cursor:pointer;}"
                    ".jepa-sort-lbl{color:#cbd5e1;font-size:12px;}",
                ),
                '<div class="jepa-sort-wrap">'
                '<button id="jepa-sort-btn" type="button" class="jepa-sort-btn">Sort</button>'
                '<span id="jepa-sort-lbl" class="jepa-sort-lbl">Order: asc</span>'
                "</div>\n"
                "<script>(function(){"
                "let asc=true;"
                "const btn=document.getElementById('jepa-sort-btn');"
                "const lbl=document.getElementById('jepa-sort-lbl');"
                "if(!btn||!lbl)return;"
                "btn.addEventListener('click',()=>{"
                "asc=!asc;"
                "lbl.textContent='Order: '+(asc?'asc':'desc');"
                "document.body.dataset.jepaSort=asc?'asc':'desc';"
                "});"
                "})();</script>",
            ),
        },
        {
            "kind": "clean_feat_theme_toggle",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    "body[data-jepa-theme='light']{filter:brightness(1.06);}"
                    ".jepa-theme-wrap{position:fixed;bottom:48px;right:10px;display:flex;gap:6px;align-items:center;"
                    "background:rgba(15,23,42,.85);padding:5px 8px;border-radius:8px;z-index:9990;}"
                    ".jepa-theme-btn{background:#0ea5e9;color:#fff;border:0;border-radius:6px;"
                    "padding:4px 8px;font-size:12px;cursor:pointer;}"
                    ".jepa-theme-lbl{color:#e2e8f0;font-size:12px;}",
                ),
                '<div class="jepa-theme-wrap">'
                '<button id="jepa-theme-btn" type="button" class="jepa-theme-btn">Theme</button>'
                '<span id="jepa-theme-lbl" class="jepa-theme-lbl">Theme: default</span>'
                "</div>\n"
                "<script>(function(){"
                "const btn=document.getElementById('jepa-theme-btn');"
                "const lbl=document.getElementById('jepa-theme-lbl');"
                "if(!btn||!lbl)return;"
                "btn.addEventListener('click',()=>{"
                "const next=document.body.dataset.jepaTheme==='light'?'dark':'light';"
                "document.body.dataset.jepaTheme=next;"
                "lbl.textContent='Theme: '+next;"
                "});"
                "})();</script>",
            ),
        },
        {
            "kind": "clean_feat_status_badge",
            "html": _inject_before_body_end(
                _inject_style(
                    html,
                    ".jepa-badge-wrap{position:fixed;bottom:48px;left:10px;display:flex;gap:6px;align-items:center;"
                    "background:rgba(15,23,42,.88);padding:5px 8px;border-radius:8px;z-index:9990;}"
                    ".jepa-badge-pill{background:#e11d48;color:#fff;border-radius:999px;padding:2px 8px;font-size:12px;font-weight:700;}"
                    ".jepa-badge-btn{background:#334155;color:#fff;border:0;border-radius:6px;padding:4px 8px;font-size:12px;cursor:pointer;}",
                ),
                '<div class="jepa-badge-wrap">'
                '<span id="jepa-unread-badge" class="jepa-badge-pill">2</span>'
                '<button id="jepa-mark-read" type="button" class="jepa-badge-btn">Mark Read</button>'
                "</div>\n"
                "<script>(function(){"
                "let count=2;"
                "const b=document.getElementById('jepa-unread-badge');"
                "const btn=document.getElementById('jepa-mark-read');"
                "if(!b||!btn)return;"
                "btn.addEventListener('click',()=>{count=0;b.textContent=String(count);});"
                "})();</script>",
            ),
        },
    ]


def _eval_app_features(spec: dict[str, Any]) -> list[dict[str, Any]]:
    app_dir: Path = spec["dir"]
    html_p, _, _ = _find_assets(app_dir)
    base_html = html_p.read_text(encoding="utf-8", errors="replace")

    with tempfile.TemporaryDirectory(prefix="v30e_feat_") as td:
        work = Path(td) / "app"
        shutil.copytree(app_dir, work, ignore=shutil.ignore_patterns(".git", "node_modules"))
        rel_html = html_p.relative_to(app_dir)

        pr0 = probe_web_dir_with_cdp(work, rel_html.as_posix(), out_png=None, timeout_sec=15.0)
        dom_0 = extract_dom_vector_20(
            pr0.get("dom") or {},
            pr0.get("interaction") or {},
            pr0.get("console_errors") or [],
            pr0.get("page_errors") or [],
        )

        rows: list[dict[str, Any]] = []
        for mut in _make_substantive_clean_features(base_html):
            (work / rel_html).write_text(mut["html"], encoding="utf-8")
            pr1 = probe_web_dir_with_cdp(work, rel_html.as_posix(), out_png=None, timeout_sec=15.0)
            dom_1 = extract_dom_vector_20(
                pr1.get("dom") or {},
                pr1.get("interaction") or {},
                pr1.get("console_errors") or [],
                pr1.get("page_errors") or [],
            )
            exec_fail, flags = _compute_exec_delta_label(pr0, pr1)
            diff_txt = compute_unified_diff(base_html, mut["html"], f"{spec['app']}/{rel_html.as_posix()}")
            topo_24 = extract_zero_truncation_diff_topology(diff_txt).tolist()
            rows.append({
                "app": spec["app"],
                "repo": spec["repo"],
                "split": spec["split"],
                "mutation": mut["kind"],
                "diff": diff_txt,
                "topo_24": topo_24,
                "dom_0": dom_0,
                "dom_1": dom_1,
                "exec_fail": exec_fail,
                "delta_flags": flags,
                "cdp_ok_base": bool(pr0.get("ok")),
                "cdp_ok_mut": bool(pr1.get("ok")),
            })
        return rows


def main() -> None:
    t0 = time.time()
    apps = _discover_oss_apps()
    train_apps = {a["app"] for a in apps if a["split"] == "train"}
    ood_apps = {a["app"] for a in apps if a["split"] == "ood"}
    assert train_apps.isdisjoint(ood_apps), "Train/OOD overlap detected!"
    print(f"[V3.0e Corpus] Probing {len(apps)} OSS apps ({len(train_apps)} train, {len(ood_apps)} ood) x 6 substantive features ...", flush=True)

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_eval_app_features, spec): spec["app"] for spec in apps}
        for fut in as_completed(futs):
            app_name = futs[fut]
            res = fut.result()
            n_clean = sum(1 for r in res if r["exec_fail"] == 0)
            all_rows.extend(res)
            print(f"  {app_name}: {n_clean}/{len(res)} clean (exec_fail=0)", flush=True)

    all_rows.sort(key=lambda r: (r["split"], r["app"], r["mutation"]))
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")

    tr_rows = [r for r in all_rows if r["split"] == "train"]
    ood_rows = [r for r in all_rows if r["split"] == "ood"]
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_apps_train": len(train_apps),
        "n_apps_ood": len(ood_apps),
        "zero_train_ood_overlap": bool(train_apps.isdisjoint(ood_apps)),
        "total_rows": len(all_rows),
        "train_rows": len(tr_rows),
        "train_exec_fail_0": sum(1 for r in tr_rows if r["exec_fail"] == 0),
        "train_exec_fail_1": sum(1 for r in tr_rows if r["exec_fail"] == 1),
        "ood_rows": len(ood_rows),
        "ood_exec_fail_0": sum(1 for r in ood_rows if r["exec_fail"] == 0),
        "ood_exec_fail_1": sum(1 for r in ood_rows if r["exec_fail"] == 1),
        "by_mutation_train": {f"{k[0]}:fail={k[1]}": v for k, v in sorted(Counter((r["mutation"], r["exec_fail"]) for r in tr_rows).items())},
        "by_mutation_ood": {f"{k[0]}:fail={k[1]}": v for k, v in sorted(Counter((r["mutation"], r["exec_fail"]) for r in ood_rows).items())},
        "out_jsonl": str(OUT_JSONL.relative_to(REPO_ROOT)),
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
