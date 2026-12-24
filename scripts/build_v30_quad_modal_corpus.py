"""V3.0-M1 Synchronized 4-Modal Full-Stack Corpus Builder (Code + DOM-20 + Visual PNG + Terminal).

Upgrades V2.9 (`build_v29_exec_fullstack_corpus.py`) to capture TRUE synchronized 4-modal
transitions `(code_diff, dom_0->1 [20d], png_0->1 [Edge CDP 1280x800], term_0->1 [SQLite+CDP])`
with ZERO Docker and ZERO Playwright:
  1. Fixes `bug_fe_css_clip_overflow` ground-truth labels using the updated `v27_cdp_probe.mjs`
     (`clipped_element_count` + `overflow_clipped`).
  2. Expands DOM state from 16d to 20d (explicit vertical clip count, overflow flag, page/console
     error flags) matching `OmniWorldV3Config.dom_dim = 20`.
  3. Expands from 12 single-card apps to 16 apps (10 Train / 6 strictly unseen OOD Test), adding
     4 structurally distinct multi-panel/table/input apps (`ReleasePipeline`, `MetricAlerts` in Train;
     `DeployQueue`, `AuditLog` in OOD) to break single-template homogeneity.
  4. Adds `H=2` two-step chained trajectories per app (`clean->clean`, `clean->bug`, `bug->repair`)
     to supervise multi-step pushforward rollout and TD-MPC2 value bootstrapping.

Outputs:
  - `data/v30_quad_modal_corpus.jsonl` (single-step + H=2 synchronized 4-modal records)
  - `data/v30_quad_modal_pngs/<app>/*.png` (aligned Edge CDP screenshots)
  - `docs/v30/quad_modal_corpus_summary.json` (tracked audit summary)
"""

from __future__ import annotations

import json
import math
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

OUT_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
OUT_PNG_DIR = REPO_ROOT / "data" / "v30_quad_modal_pngs"
OUT_SUMMARY = REPO_ROOT / "docs" / "v30" / "quad_modal_corpus_summary.json"

APPS: list[dict[str, str]] = [
    # --- 8 Train Single-Card Full-Stack Apps ---
    {"name": "TaskBoard", "split": "train", "layout": "card", "accent": "#38bdf8", "btn": "Move Task", "unit": "tasks", "field": "status", "alt_field": "state", "init_val": "2"},
    {"name": "BudgetLedger", "split": "train", "layout": "card", "accent": "#10b981", "btn": "Add Entry", "unit": "entries", "field": "amount", "alt_field": "total", "init_val": "10"},
    {"name": "InventoryPOS", "split": "train", "layout": "card", "accent": "#f59e0b", "btn": "Restock", "unit": "items", "field": "stock", "alt_field": "qty", "init_val": "5"},
    {"name": "SupportTickets", "split": "train", "layout": "card", "accent": "#a78bfa", "btn": "Escalate", "unit": "open", "field": "priority", "alt_field": "level", "init_val": "4"},
    {"name": "HabitTracker", "split": "train", "layout": "card", "accent": "#ec4899", "btn": "Check In", "unit": "streak", "field": "days", "alt_field": "count", "init_val": "7"},
    {"name": "BookingSlots", "split": "train", "layout": "card", "accent": "#06b6d4", "btn": "Reserve", "unit": "booked", "field": "slot", "alt_field": "time", "init_val": "3"},
    {"name": "FeatureFlags", "split": "train", "layout": "card", "accent": "#84cc16", "btn": "Toggle Flag", "unit": "active", "field": "enabled", "alt_field": "on", "init_val": "1"},
    {"name": "AlertRules", "split": "train", "layout": "card", "accent": "#ef4444", "btn": "Ack Rule", "unit": "acked", "field": "severity", "alt_field": "sev", "init_val": "6"},
    # --- 2 Train Multi-Panel / Table Full-Stack Apps (non-card layout!) ---
    {"name": "ReleasePipeline", "split": "train", "layout": "grid", "accent": "#22d3ee", "btn": "Promote Build", "unit": "releases", "field": "build_num", "alt_field": "rev_id", "init_val": "14"},
    {"name": "MetricAlerts", "split": "train", "layout": "grid", "accent": "#f43f5e", "btn": "Mute Alert", "unit": "alerts", "field": "threshold", "alt_field": "limit_val", "init_val": "18"},
    # --- 4 Strictly Unseen OOD Single-Card Full-Stack Apps ---
    {"name": "IncidentPager", "split": "ood", "layout": "card", "accent": "#f97316", "btn": "Page OnCall", "unit": "paged", "field": "incident_id", "alt_field": "inc_no", "init_val": "8"},
    {"name": "ExpenseSplit", "split": "ood", "layout": "card", "accent": "#14b8a6", "btn": "Split Bill", "unit": "splits", "field": "share", "alt_field": "portion", "init_val": "2"},
    {"name": "QuotaMonitor", "split": "ood", "layout": "card", "accent": "#8b5cf6", "btn": "Bump Quota", "unit": "units", "field": "quota_limit", "alt_field": "quota_cap", "init_val": "12"},
    {"name": "CourseQueue", "split": "ood", "layout": "card", "accent": "#0ea5e9", "btn": "Enroll Next", "unit": "enrolled", "field": "student_id", "alt_field": "sid", "init_val": "9"},
    # --- 2 Strictly Unseen OOD Multi-Panel / Table Full-Stack Apps ---
    {"name": "DeployQueue", "split": "ood", "layout": "grid", "accent": "#34d399", "btn": "Approve Job", "unit": "jobs", "field": "job_id", "alt_field": "task_no", "init_val": "21"},
    {"name": "AuditLog", "split": "ood", "layout": "grid", "accent": "#fbbf24", "btn": "Verify Entry", "unit": "events", "field": "event_seq", "alt_field": "seq_num", "init_val": "33"},
]


def extract_dom_vector_20(
    dom: dict[str, Any],
    interaction: dict[str, Any],
    console_errors: list[str],
    page_errors: list[str],
) -> list[float]:
    """20-dim runtime DOM vector: 16d legacy `extract_dom_vector` + 4 explicit V3.0 clip/error dims."""
    base16 = extract_dom_vector(dom, interaction, console_errors, page_errors).tolist()
    clipped_c = float(dom.get("clipped_element_count") or 0)
    extra4 = [
        min(1.0, math.log1p(clipped_c) / 3.0),
        1.0 if bool(dom.get("overflow_clipped")) else 0.0,
        1.0 if len(page_errors) > 0 else 0.0,
        1.0 if len(console_errors) > 0 else 0.0,
    ]
    return [round(float(x), 5) for x in (base16 + extra4)]


def _make_base_files(app: dict[str, str]) -> tuple[str, str]:
    f = app["field"]
    py = (
        "import sqlite3\n"
        "def init_db(conn):\n"
        f"    conn.execute('CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT, {f} INTEGER NOT NULL)')\n"
        "    conn.commit()\n\n"
        "def add_record(conn, val: int) -> dict:\n"
        "    if val <= 0:\n"
        "        raise ValueError('must be positive')\n"
        f"    cur = conn.execute('INSERT INTO records({f}) VALUES (?)', (val,))\n"
        "    conn.commit()\n"
        f"    return {{'id': cur.lastrowid, '{f}': val}}\n"
    )
    if app["layout"] == "grid":
        html = (
            "<!doctype html>\n"
            "<html>\n"
            "<head>\n"
            "  <meta charset='utf-8'>\n"
            f"  <title>{app['name']}</title>\n"
            "  <style>\n"
            "    body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}\n"
            "    .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;max-width:780px;}\n"
            "    .card{background:#111827;border:1px solid #1e293b;border-radius:12px;padding:20px;max-width:420px;}\n"
            f"    h1{{color:{app['accent']};font-size:20px;margin:0 0 12px;}}\n"
            "    .val{font-size:28px;font-weight:700;margin:8px 0;}\n"
            "    table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px;}\n"
            "    th,td{padding:6px 8px;border-bottom:1px solid #1f2937;text-align:left;}\n"
            f"    button{{background:{app['accent']};color:#090d16;border:none;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer;}}\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <div class='grid'>\n"
            "    <div class='card'>\n"
            f"      <h1>{app['name']}</h1>\n"
            f"      <div id='metric' class='val'>{app['init_val']} {app['unit']}</div>\n"
            f"      <button id='actBtn' data-jepa-probe>{app['btn']}</button>\n"
            "      <div id='status' style='margin-top:8px;font-size:12px;color:#94a3b8'>ready</div>\n"
            "    </div>\n"
            "    <div class='card'>\n"
            f"      <div style='font-size:13px;color:#94a3b8'>Recent {app['unit']}</div>\n"
            "      <table><thead><tr><th>#</th><th>Field</th><th>State</th></tr></thead>\n"
            f"      <tbody id='rows'><tr><td>1</td><td>{f}</td><td>ok</td></tr></tbody></table>\n"
            "    </div>\n"
            "  </div>\n"
            "  <script>\n"
            f"    let n = {app['init_val']};\n"
            "    document.getElementById('actBtn').addEventListener('click', () => {\n"
            "      n += 1;\n"
            f"      document.getElementById('metric').textContent = n + ' {app['unit']}';\n"
            "      document.getElementById('status').textContent = 'updated';\n"
            "      const tr = document.createElement('tr');\n"
            f"      tr.innerHTML = '<td>' + n + '</td><td>{f}</td><td>synced</td>';\n"
            "      document.getElementById('rows').appendChild(tr);\n"
            "    });\n"
            "  </script>\n"
            "</body>\n"
            "</html>\n"
        )
    else:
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
            "      n += 1;\n"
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
    return [
        # --- 4 Clean Passing Transitions ---
        {"kind": "clean_ui_border", "py": base_py, "html": base_html.replace("border:1px solid #1e293b", "border:2px solid #334155")},
        {"kind": "clean_add_badge", "py": base_py, "html": base_html.replace(f"<h1>{app['name']}</h1>", f"<h1>{app['name']} · LIVE</h1>")},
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
            "kind": "bug_fe_drop_click_listener",
            "py": base_py,
            "html": base_html.split("  <script>\n")[0] + f"  <script>\n    let n = {app['init_val']};\n    /* click handler dropped */\n  </script>\n</body>\n</html>\n",
        },
        {
            "kind": "bug_fe_empty_handler",
            "py": base_py,
            "html": base_html.replace(
                f"      n += 1;\n      document.getElementById('metric').textContent = n + ' {app['unit']}';\n      document.getElementById('status').textContent = 'updated';\n",
                "      void 0;\n",
            ),
        },
        {"kind": "bug_fe_wrong_dom_id", "py": base_py, "html": base_html.replace("getElementById('metric')", "getElementById('missing_metric')")},
        {"kind": "bug_fe_js_reference_error", "py": base_py, "html": base_html.replace("<script>", "<script>undefinedInitCall();")},
        {"kind": "bug_fe_css_clip_overflow", "py": base_py, "html": base_html.replace("max-width:420px;", "max-width:420px;max-height:22px;overflow:hidden;")},
        {"kind": "bug_fe_strip_style", "py": base_py, "html": base_html.split("<style>")[0] + base_html.split("</style>")[1]},
        {"kind": "bug_be_api_key_rename", "py": base_py.replace(f"return {{'id': cur.lastrowid, '{f}': val}}", f"return {{'id': cur.lastrowid, '{af}': val}}"), "html": base_html},
        {"kind": "bug_be_drop_guard", "py": base_py.replace("    if val <= 0:\n        raise ValueError('must be positive')\n", ""), "html": base_html},
        {
            "kind": "bug_be_silent_except_pass",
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


def _probe_state(py_src: str, html_src: str, field: str, png_path: Path) -> dict[str, Any]:
    py_ok, py_log = _run_backend_check(py_src, field)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "index.html").write_text(html_src, encoding="utf-8")
        pr = probe_web_dir_with_cdp(d, "index.html", out_png=png_path, timeout_sec=15.0)
    dom_s = pr.get("dom") or {}
    inter_s = pr.get("interaction") or {}
    c_errs = pr.get("console_errors") or []
    p_errs = pr.get("page_errors") or []
    dom_20 = extract_dom_vector_20(dom_s, inter_s, c_errs, p_errs)
    fe_ok = bool(
        pr.get("ok")
        and inter_s.get("dom_text_changed")
        and dom_s.get("style_count", 0) > 0
        and not dom_s.get("overflow_clipped")
        and len(p_errs) == 0
        and len(c_errs) == 0
    )
    exec_fail = int(not (py_ok and fe_ok))
    term_text = (
        f"{py_log} | fe_ok={fe_ok} changed={bool(inter_s.get('dom_text_changed'))} "
        f"errs={len(p_errs)+len(c_errs)} clip={bool(dom_s.get('overflow_clipped'))} "
        f"clipped_el={int(dom_s.get('clipped_element_count', 0))} style={int(dom_s.get('style_count', 0))}"
    )
    return {
        "py_ok": py_ok,
        "fe_ok": fe_ok,
        "exec_fail": exec_fail,
        "dom_20": dom_20,
        "term_text": term_text,
        "png_rel": png_path.relative_to(REPO_ROOT).as_posix() if png_path.exists() else "",
        "clipped_element_count": int(dom_s.get("clipped_element_count", 0)),
        "overflow_clipped": bool(dom_s.get("overflow_clipped")),
    }


def _eval_app(app: dict[str, str]) -> list[dict[str, Any]]:
    app_dir = OUT_PNG_DIR / app["name"]
    app_dir.mkdir(parents=True, exist_ok=True)
    base_py, base_html = _make_base_files(app)
    st0 = _probe_state(base_py, base_html, app["field"], app_dir / "base.png")

    muts = _make_mutations(app, base_py, base_html)
    rows: list[dict[str, Any]] = []
    mut_states: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    for m in muts:
        st1 = _probe_state(m["py"], m["html"], app["field"], app_dir / f"{m['kind']}.png")
        mut_states[m["kind"]] = (m, st1)
        d_py = compute_unified_diff(base_py, m["py"], f"{app['name']}/backend.py")
        d_html = compute_unified_diff(base_html, m["html"], f"{app['name']}/index.html")
        diff_all = "\n".join(x for x in (d_py, d_html) if x.strip())
        rows.append({
            "app": app["name"],
            "split": app["split"],
            "layout": app["layout"],
            "horizon": 1,
            "mutation": m["kind"],
            "diff": diff_all,
            "topo_24": extract_zero_truncation_diff_topology(diff_all).tolist(),
            "dom_0": st0["dom_20"],
            "dom_1": st1["dom_20"],
            "png_0": st0["png_rel"],
            "png_1": st1["png_rel"],
            "term_0": st0["term_text"],
            "term_1": st1["term_text"],
            "py_ok": st1["py_ok"],
            "fe_ok": st1["fe_ok"],
            "exec_fail": st1["exec_fail"],
            "reward": 1.0 if st1["exec_fail"] == 0 else 0.0,
        })

    # --- 3 H=2 Multi-Step Chained Transitions per App ---
    # 1) clean_ui_border -> clean_add_badge (clean -> clean, reward=1.0)
    m_c1, st_c1 = mut_states["clean_ui_border"]
    html_c2 = m_c1["html"].replace(f"<h1>{app['name']}</h1>", f"<h1>{app['name']} · LIVE</h1>")
    st_c2 = _probe_state(m_c1["py"], html_c2, app["field"], app_dir / "h2_clean_to_clean.png")
    d2_cc = compute_unified_diff(m_c1["html"], html_c2, f"{app['name']}/index.html")
    rows.append({
        "app": app["name"], "split": app["split"], "layout": app["layout"], "horizon": 2,
        "mutation": "h2_clean_to_clean",
        "step0_mutation": "clean_ui_border",
        "diff_0": rows[0]["diff"], "topo_0": rows[0]["topo_24"],
        "diff": d2_cc, "topo_24": extract_zero_truncation_diff_topology(d2_cc).tolist(),
        "dom_0": st0["dom_20"], "dom_mid": st_c1["dom_20"], "dom_1": st_c2["dom_20"],
        "png_0": st0["png_rel"], "png_mid": st_c1["png_rel"], "png_1": st_c2["png_rel"],
        "term_0": st0["term_text"], "term_mid": st_c1["term_text"], "term_1": st_c2["term_text"],
        "py_ok": st_c2["py_ok"], "fe_ok": st_c2["fe_ok"], "exec_fail": st_c2["exec_fail"],
        "reward": 1.0 if st_c2["exec_fail"] == 0 else 0.0,
    })

    # 2) clean_ui_border -> bug_fe_css_clip_overflow (clean -> visual/DOM regression, reward=0.0)
    html_cb = m_c1["html"].replace("max-width:420px;", "max-width:420px;max-height:22px;overflow:hidden;")
    st_cb = _probe_state(m_c1["py"], html_cb, app["field"], app_dir / "h2_clean_to_clip_bug.png")
    d2_cb = compute_unified_diff(m_c1["html"], html_cb, f"{app['name']}/index.html")
    rows.append({
        "app": app["name"], "split": app["split"], "layout": app["layout"], "horizon": 2,
        "mutation": "h2_clean_to_clip_bug",
        "step0_mutation": "clean_ui_border",
        "diff_0": rows[0]["diff"], "topo_0": rows[0]["topo_24"],
        "diff": d2_cb, "topo_24": extract_zero_truncation_diff_topology(d2_cb).tolist(),
        "dom_0": st0["dom_20"], "dom_mid": st_c1["dom_20"], "dom_1": st_cb["dom_20"],
        "png_0": st0["png_rel"], "png_mid": st_c1["png_rel"], "png_1": st_cb["png_rel"],
        "term_0": st0["term_text"], "term_mid": st_c1["term_text"], "term_1": st_cb["term_text"],
        "py_ok": st_cb["py_ok"], "fe_ok": st_cb["fe_ok"], "exec_fail": st_cb["exec_fail"],
        "reward": 1.0 if st_cb["exec_fail"] == 0 else 0.0,
    })

    # 3) bug_fe_css_clip_overflow -> repair back to base_html (bug -> clean repair, reward=1.0)
    m_b1, st_b1 = mut_states["bug_fe_css_clip_overflow"]
    d_b0 = compute_unified_diff(base_html, m_b1["html"], f"{app['name']}/index.html")
    d2_rep = compute_unified_diff(m_b1["html"], base_html, f"{app['name']}/index.html")
    rows.append({
        "app": app["name"], "split": app["split"], "layout": app["layout"], "horizon": 2,
        "mutation": "h2_clip_bug_to_repair",
        "step0_mutation": "bug_fe_css_clip_overflow",
        "diff_0": d_b0, "topo_0": extract_zero_truncation_diff_topology(d_b0).tolist(),
        "diff": d2_rep, "topo_24": extract_zero_truncation_diff_topology(d2_rep).tolist(),
        "dom_0": st0["dom_20"], "dom_mid": st_b1["dom_20"], "dom_1": st0["dom_20"],
        "png_0": st0["png_rel"], "png_mid": st_b1["png_rel"], "png_1": st0["png_rel"],
        "term_0": st0["term_text"], "term_mid": st_b1["term_text"], "term_1": st0["term_text"],
        "py_ok": st0["py_ok"], "fe_ok": st0["fe_ok"], "exec_fail": st0["exec_fail"],
        "reward": 1.0 if st0["exec_fail"] == 0 else 0.0,
    })

    n_h1 = sum(1 for r in rows if r["horizon"] == 1)
    n_h2 = sum(1 for r in rows if r["horizon"] == 2)
    clip_fail = next(r["exec_fail"] for r in rows if r["mutation"] == "bug_fe_css_clip_overflow")
    print(
        f"  [{app['split']:5s}|{app['layout']:4s}] {app['name']:15s} "
        f"H1={n_h1:2d} H2={n_h2} clip_bug_detected={bool(clip_fail)}",
        flush=True,
    )
    return rows


def main() -> None:
    t0 = time.time()
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[V3.0-M1] Building synchronized 4-modal corpus across {len(APPS)} full-stack apps (10 train / 6 OOD) ...", flush=True)
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_eval_app, app) for app in APPS]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    all_rows.sort(key=lambda r: (r["split"], r["app"], r["horizon"], r["mutation"]))
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_apps = sorted({r["app"] for r in all_rows if r["split"] == "train"})
    ood_apps = sorted({r["app"] for r in all_rows if r["split"] == "ood"})
    overlap = sorted(set(train_apps) & set(ood_apps))
    aligned = sum(
        1 for r in all_rows
        if r["diff"] and len(r["dom_0"]) == 20 and len(r["dom_1"]) == 20
        and r["png_0"] and r["png_1"] and r["term_0"] and r["term_1"]
    )
    clip_rows = [r for r in all_rows if r["mutation"] == "bug_fe_css_clip_overflow"]
    clip_fail_rate = sum(r["exec_fail"] for r in clip_rows) / max(1, len(clip_rows))

    by_mut: dict[str, dict[str, int]] = {}
    for r in all_rows:
        d = by_mut.setdefault(r["mutation"], {"pass": 0, "fail": 0})
        d["fail" if r["exec_fail"] else "pass"] += 1

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_records": len(all_rows),
        "h1_records": sum(1 for r in all_rows if r["horizon"] == 1),
        "h2_records": sum(1 for r in all_rows if r["horizon"] == 2),
        "train_apps": train_apps,
        "ood_apps": ood_apps,
        "train_ood_overlap": overlap,
        "quad_modal_alignment_rate": round(aligned / max(1, len(all_rows)), 4),
        "dom_dim": 20,
        "clip_bug_exec_fail_rate": round(clip_fail_rate, 4),
        "train_fail_rate": round(sum(r["exec_fail"] for r in all_rows if r["split"] == "train") / max(1, sum(1 for r in all_rows if r["split"] == "train")), 4),
        "ood_fail_rate": round(sum(r["exec_fail"] for r in all_rows if r["split"] == "ood") / max(1, sum(1 for r in all_rows if r["split"] == "ood")), 4),
        "by_mutation": by_mut,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V3.0-M1] Done in {summary['elapsed_sec']}s: {summary['total_records']} records (H1={summary['h1_records']}, H2={summary['h2_records']}), alignment={summary['quad_modal_alignment_rate']}, clip_fail_rate={summary['clip_bug_exec_fail_rate']}", flush=True)


if __name__ == "__main__":
    main()
