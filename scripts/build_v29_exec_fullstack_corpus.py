"""V2.9 Real-Execution Full-Stack Tri-Modal Corpus Builder (Zero Docker, Zero Playwright).

Generates 12 diverse miniature full-stack applications (`8` Train / `4` strictly unseen OOD Test):
  - Train (8): TaskBoard, BudgetLedger, InventoryPOS, SupportTickets,
               HabitTracker, BookingSlots, FeatureFlags, AlertRules
  - OOD Test (4): IncidentPager, ExpenseSplit, QuotaMonitor, CourseQueue

Every app has BOTH:
  1) An executable Python + SQLite backend (`backend.py`) with a real API contract test
  2) An interactive dark-mode HTML/CSS/JS frontend (`index.html`) executed inside
     **real headless Microsoft Edge via CDP** (`scripts/v27_cdp_probe.mjs`), capturing
     real `dom_16` vectors, click state deltas (`dom_text_changed`), `console_errors`,
     `page_errors`, `style_count`, and `overflow_clipped`!

Applies 13 realistic mutations per app (4 clean passing + 9 real full-stack regressions:
dropped click listener, empty handler, wrong DOM ID, JS ReferenceError, CSS clip overflow,
stripped `<style>`, FE<->BE JSON key mismatch, dropped SQLite/input guard, silent except:pass).
Every label `exec_fail` is strictly measured from **REAL runtime execution**, NOT regexes!

Saves:
  - `data/v29_exec_fullstack_corpus.jsonl` (gitignored raw transitions)
  - `docs/v29/corpus_summary.json` (tracked summary & split stats)
"""

from __future__ import annotations

import json
import subprocess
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

from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import (  # noqa: E402
    compute_unified_diff,
    extract_dom_vector,
    probe_web_dir_with_cdp,
)

OUT_JSONL = REPO_ROOT / "data" / "v29_exec_fullstack_corpus.jsonl"
OUT_SUMMARY = REPO_ROOT / "docs" / "v29" / "corpus_summary.json"

APPS: list[dict[str, str]] = [
    # --- 8 Train Full-Stack Apps ---
    {"name": "TaskBoard", "split": "train", "accent": "#38bdf8", "btn": "Move Task", "unit": "tasks", "field": "status", "alt_field": "state", "init_val": "2", "next_val": "3"},
    {"name": "BudgetLedger", "split": "train", "accent": "#10b981", "btn": "Add Entry", "unit": "entries", "field": "amount", "alt_field": "total", "init_val": "10", "next_val": "11"},
    {"name": "InventoryPOS", "split": "train", "accent": "#f59e0b", "btn": "Restock", "unit": "items", "field": "stock", "alt_field": "qty", "init_val": "5", "next_val": "6"},
    {"name": "SupportTickets", "split": "train", "accent": "#a78bfa", "btn": "Escalate", "unit": "open", "field": "priority", "alt_field": "level", "init_val": "4", "next_val": "5"},
    {"name": "HabitTracker", "split": "train", "accent": "#ec4899", "btn": "Check In", "unit": "streak", "field": "days", "alt_field": "count", "init_val": "7", "next_val": "8"},
    {"name": "BookingSlots", "split": "train", "accent": "#06b6d4", "btn": "Reserve", "unit": "booked", "field": "slot", "alt_field": "time", "init_val": "3", "next_val": "4"},
    {"name": "FeatureFlags", "split": "train", "accent": "#84cc16", "btn": "Toggle Flag", "unit": "active", "field": "enabled", "alt_field": "on", "init_val": "1", "next_val": "2"},
    {"name": "AlertRules", "split": "train", "accent": "#ef4444", "btn": "Ack Rule", "unit": "acked", "field": "severity", "alt_field": "sev", "init_val": "6", "next_val": "7"},
    # --- 4 Strictly Unseen OOD Test Full-Stack Apps ---
    {"name": "IncidentPager", "split": "ood", "accent": "#f97316", "btn": "Page OnCall", "unit": "paged", "field": "incident_id", "alt_field": "inc_no", "init_val": "8", "next_val": "9"},
    {"name": "ExpenseSplit", "split": "ood", "accent": "#14b8a6", "btn": "Split Bill", "unit": "splits", "field": "share", "alt_field": "portion", "init_val": "2", "next_val": "3"},
    {"name": "QuotaMonitor", "split": "ood", "accent": "#8b5cf6", "btn": "Bump Quota", "unit": "units", "field": "quota_limit", "alt_field": "quota_cap", "init_val": "12", "next_val": "13"},
    {"name": "CourseQueue", "split": "ood", "accent": "#0ea5e9", "btn": "Enroll Next", "unit": "enrolled", "field": "student_id", "alt_field": "sid", "init_val": "9", "next_val": "10"},
]


def _make_base_files(app: dict[str, str]) -> tuple[str, str]:
    f = app["field"]
    py = (
        "import sqlite3\n"
        f"def init_db(conn):\n"
        f"    conn.execute('CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT, {f} INTEGER NOT NULL)')\n"
        f"    conn.commit()\n\n"
        f"def add_record(conn, val: int) -> dict:\n"
        f"    if val <= 0:\n"
        f"        raise ValueError('must be positive')\n"
        f"    cur = conn.execute('INSERT INTO records({f}) VALUES (?)', (val,))\n"
        f"    conn.commit()\n"
        f"    return {{'id': cur.lastrowid, '{f}': val}}\n"
    )
    html = (
        "<!doctype html>\n"
        "<html>\n"
        "<head>\n"
        "  <meta charset='utf-8'>\n"
        f"  <title>{app['name']}</title>\n"
        "  <style>\n"
        "    body{background:#0b1120;color:#e2e8f0;font-family:sans-serif;padding:24px;}\n"
        "    .card{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:20px;max-width:420px;}\n"
        f"    h1{{color:{app['accent']};font-size:20px;margin:0 0 12px;}}\n"
        "    .val{font-size:32px;font-weight:700;margin:8px 0;}\n"
        f"    button{{background:{app['accent']};color:#0b1120;border:none;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer;}}\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <div class='card'>\n"
        f"    <h1>{app['name']}</h1>\n"
        f"    <div id='metric' class='val'>{app['init_val']} {app['unit']}</div>\n"
        f"    <button id='actBtn' data-jepa-probe>{app['btn']}</button>\n"
        "    <div id='status' style='margin-top:8px;font-size:12px;color:#94a3b8'>ready</div>\n"
        "  </div>\n"
        "  <script>\n"
        f"    let n = {app['init_val']};\n"
        "    document.getElementById('actBtn').addEventListener('click', () => {\n"
        f"      n += 1;\n"
        f"      document.getElementById('metric').textContent = n + ' {app['unit']}';\n"
        "      document.getElementById('status').textContent = 'updated';\n"
        "    });\n"
        "  </script>\n"
        "</body>\n"
        "</html>\n"
    )
    return py, html


def _make_mutations(app: dict[str, str], base_py: str, base_html: str) -> list[dict[str, Any]]:
    f, af = app["field"], app["alt_field"]
    muts: list[dict[str, Any]] = [
        # --- 4 Clean Passing Transitions ---
        {
            "kind": "clean_ui_border",
            "py": base_py,
            "html": base_html.replace("border:1px solid #1e293b", "border:2px solid #334155"),
        },
        {
            "kind": "clean_add_badge",
            "py": base_py,
            "html": base_html.replace(f"<h1>{app['name']}</h1>", f"<h1>{app['name']} · LIVE</h1>"),
        },
        {
            "kind": "clean_be_upper_guard",
            "py": base_py.replace(
                "if val <= 0:\n        raise ValueError('must be positive')",
                "if val <= 0 or val > 100000:\n        raise ValueError('out of bounds')",
            ),
            "html": base_html,
        },
        {
            "kind": "clean_ui_and_be",
            "py": base_py.replace("conn.commit()", "conn.commit()  # persisted"),
            "html": base_html.replace("padding:20px", "padding:24px"),
        },
        # --- 9 Real Full-Stack Failures ---
        {
            "kind": "bug_fe_drop_click_listener",  # CF-1: looks identical, click dead!
            "py": base_py,
            "html": (
                base_html.split("  <script>\n")[0]
                + "  <script>\n    let n = " + app["init_val"] + ";\n    /* click handler dropped */\n  </script>\n</body>\n</html>\n"
            ),
        },
        {
            "kind": "bug_fe_empty_handler",  # CF-1: listener exists, no DOM mutation!
            "py": base_py,
            "html": (
                base_html.replace(
                    f"      n += 1;\n      document.getElementById('metric').textContent = n + ' {app['unit']}';\n      document.getElementById('status').textContent = 'updated';\n",
                    "      void 0;\n",
                )
            ),
        },
        {
            "kind": "bug_fe_wrong_dom_id",  # runtime TypeError + dead click!
            "py": base_py,
            "html": base_html.replace("getElementById('metric')", "getElementById('missing_metric')"),
        },
        {
            "kind": "bug_fe_js_reference_error",  # real page_error on load!
            "py": base_py,
            "html": base_html.replace("<script>", "<script>undefinedInitCall();"),
        },
        {
            "kind": "bug_fe_css_clip_overflow",  # real overflow clipping!
            "py": base_py,
            "html": base_html.replace("max-width:420px;", "max-width:420px;max-height:22px;overflow:hidden;"),
        },
        {
            "kind": "bug_fe_strip_style",  # real style_count == 0!
            "py": base_py,
            "html": base_html.split("<style>")[0] + base_html.split("</style>")[1],
        },
        {
            "kind": "bug_be_api_key_rename",  # CF-3: FE<->BE JSON contract mismatch!
            "py": base_py.replace(f"return {{'id': cur.lastrowid, '{f}': val}}", f"return {{'id': cur.lastrowid, '{af}': val}}"),
            "html": base_html,
        },
        {
            "kind": "bug_be_drop_guard",  # backend allows invalid negative record!
            "py": base_py.replace("    if val <= 0:\n        raise ValueError('must be positive')\n", ""),
            "html": base_html,
        },
        {
            "kind": "bug_be_silent_except_pass",  # backend swallows failure & returns None!
            "py": (
                "import sqlite3\n"
                "def init_db(conn):\n"
                f"    conn.execute('CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT, {f} INTEGER NOT NULL)')\n"
                "    conn.commit()\n\n"
                "def add_record(conn, val: int) -> dict:\n"
                "    try:\n"
                "        if val <= 0:\n"
                "            raise ValueError('must be positive')\n"
                f"        cur = conn.execute('INSERT INTO records({f}) VALUES (?)', (val,))\n"
                "        conn.commit()\n"
                f"        return {{'id': cur.lastrowid, '{f}': val}}\n"
                "    except Exception:\n"
                "        pass\n"
            ),
            "html": base_html,
        },
    ]
    return muts


def _run_backend_check(py_src: str, field: str) -> tuple[bool, str]:
    chk = (
        "\nimport sqlite3\n"
        "conn = sqlite3.connect(':memory:')\n"
        "init_db(conn)\n"
        "res = add_record(conn, 42)\n"
        f"assert isinstance(res, dict) and res.get('{field}') == 42, f'contract mismatch: {{res}}'\n"
        "try:\n"
        "    add_record(conn, -5)\n"
        "    raise AssertionError('negative value not rejected')\n"
        "except ValueError:\n"
        "    pass\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "backend.py"
        fp.write_text(py_src + chk, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(fp)], capture_output=True, text=True, timeout=6)
            if r.returncode == 0:
                return True, "EXIT:0 PASS"
            msg = (r.stderr or r.stdout).strip().splitlines()[-1][:200]
            return False, f"EXIT:{r.returncode} {msg}"
        except Exception as e:
            return False, f"EXIT:ERR {str(e)[:120]}"


def _eval_app(app: dict[str, str]) -> list[dict[str, Any]]:
    base_py, base_html = _make_base_files(app)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "index.html").write_text(base_html, encoding="utf-8")
        pr0 = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
    dom_0 = extract_dom_vector(
        pr0.get("dom") or {}, pr0.get("interaction") or {},
        pr0.get("console_errors") or [], pr0.get("page_errors") or [],
    ).tolist()

    rows: list[dict[str, Any]] = []
    for m in _make_mutations(app, base_py, base_html):
        py_ok, py_log = _run_backend_check(m["py"], app["field"])
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "index.html").write_text(m["html"], encoding="utf-8")
            pr1 = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)

        dom_s = pr1.get("dom") or {}
        inter_s = pr1.get("interaction") or {}
        c_errs = pr1.get("console_errors") or []
        p_errs = pr1.get("page_errors") or []
        dom_1 = extract_dom_vector(dom_s, inter_s, c_errs, p_errs).tolist()

        fe_ok = bool(
            pr1.get("ok")
            and inter_s.get("dom_text_changed")
            and dom_s.get("style_count", 0) > 0
            and not dom_s.get("overflow_clipped")
            and len(p_errs) == 0
            and len(c_errs) == 0
        )
        exec_fail = int(not (py_ok and fe_ok))

        d_py = compute_unified_diff(base_py, m["py"], f"{app['name']}/backend.py")
        d_html = compute_unified_diff(base_html, m["html"], f"{app['name']}/index.html")
        diff_all = "\n".join(x for x in (d_py, d_html) if x.strip())
        topo_24 = extract_zero_truncation_diff_topology(diff_all).tolist()

        rows.append({
            "app": app["name"],
            "split": app["split"],
            "mutation": m["kind"],
            "diff": diff_all,
            "topo_24": topo_24,
            "dom_0": dom_0,
            "dom_1": dom_1,
            "py_ok": py_ok,
            "fe_ok": fe_ok,
            "term_text": f"{py_log} | fe_ok={fe_ok} changed={bool(inter_s.get('dom_text_changed'))} errs={len(p_errs)+len(c_errs)} clip={bool(dom_s.get('overflow_clipped'))} style={int(dom_s.get('style_count',0))}",
            "exec_fail": exec_fail,
        })
    print(
        f"  [{app['split']:5s}] {app['name']:15s} n={len(rows):2d} "
        f"pass={sum(1 for r in rows if r['exec_fail']==0):2d} "
        f"fail={sum(1 for r in rows if r['exec_fail']==1):2d}",
        flush=True,
    )
    return rows


def main() -> None:
    t0 = time.time()
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    print("[V2.9 Corpus] Executing 12 full-stack apps × 13 mutations (real Python + SQLite + Edge CDP) ...", flush=True)
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_eval_app, app) for app in APPS]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    all_rows.sort(key=lambda r: (r["split"], r["app"], r["mutation"]))
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr = [r for r in all_rows if r["split"] == "train"]
    ood = [r for r in all_rows if r["split"] == "ood"]
    by_mut: dict[str, dict[str, int]] = {}
    for r in all_rows:
        d = by_mut.setdefault(r["mutation"], {"pass": 0, "fail": 0})
        d["fail" if r["exec_fail"] else "pass"] += 1

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_apps_train": sum(1 for a in APPS if a["split"] == "train"),
        "n_apps_ood": sum(1 for a in APPS if a["split"] == "ood"),
        "n_total_transitions": len(all_rows),
        "n_train_transitions": len(tr),
        "n_ood_transitions": len(ood),
        "train_fail_rate": round(sum(r["exec_fail"] for r in tr) / max(1, len(tr)), 4),
        "ood_fail_rate": round(sum(r["exec_fail"] for r in ood) / max(1, len(ood)), 4),
        "by_mutation_real_exec_outcome": dict(sorted(by_mut.items())),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.9 CORPUS SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
