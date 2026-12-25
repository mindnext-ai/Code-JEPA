"""V3.0e Surgical DOM-Adapter Continual Training (Fix Substantive Feature False Positives).

Initializes from promoted `data/code_jepa_v30d_omni.pt` (preserving `v30d` intact).
Freezes ALL non-DOM parameters (including `code_direct_*`, `term_telemetry_head`, `vis_branch`,
shared trunk, and `target_enc` non-DOM branches via `update_ema(..., dom_only=True)`).

Only trains:
  - `online_enc.dom_branch`
  - `online_enc.to_shared["dom"]`
  - `next_branch_heads["dom"]`
  - `event_heads["dom"]`

Training streams (strict `0%` overlap with all OOD apps/tasks):
  1) `data/v29c_real_oss_dom_corpus.jsonl` (`split == "train"`, 128 rows across 16 OSS apps)
  2) `data/v30e_clean_feature_dom_corpus.jsonl` (`split == "train"`, substantive clean feature
     additions verified by real headless Edge CDP across those same 16 train apps)
  3) `data/v30_quad_modal_cache.npz` H=1 & H=2 train splits

Calibration:
  - Fits ONLY `event_log_temps["dom"]` and `event_logit_bias["dom"]` strictly on training logits
    with **`min_temp = 1.0`** (eliminating the `T = 0.4356` over-sharpening from `V3.0c`).

Saves atomically (exclusive lock + shared `run_id`):
  - `data/code_jepa_v30e_omni.pt`
  - `docs/v30/v30e_dom_fp_fix_report.json`
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from eval_v27_m4c_real_patches import SUBTLE_PAIRS  # noqa: E402
from eval_v30d_live_llm_showdown import FRONTEND_TASKS, _grade_html  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff, probe_web_dir_with_cdp  # noqa: E402
from jepa_world_model.v27_world_model import evaluate_orthogonal_l1_contract_gate  # noqa: E402
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v27_m3 import _load_m1_pairs_cached  # noqa: E402
from train_v27_m3c import _eval_code_pair_acc, _load_or_build_omni_struct_features  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402
from train_v28_broad_fullstack import (  # noqa: E402
    V28_SEALED_JSONL,
    _combine_l1,
    _group_sealed_pairs,
    _load_jsonl,
    _pair_acc,
    _pair_auc,
)
from train_v30b_oss_dom_continual import (  # noqa: E402
    BGE_NPZ,
    CAND_MUTS,
    CLEAN_MUTS,
    M1_JSONL,
    OMNI_EMB_NPZ,
    OSS_JSONL,
    QUAD_JSONL,
    QUAD_NPZ,
    V26_NPZ,
    _atomic_write_json,
    _compute_ece,
    _encode_hunks,
    _pad_dom_to_20,
    _validate_quad_cache,
)
from train_v30d_term_code_adapters import _fit_platt_on_train  # noqa: E402

BASE_V30D_CKPT = REPO_ROOT / "data" / "code_jepa_v30d_omni.pt"
V30E_FEAT_JSONL = REPO_ROOT / "data" / "v30e_clean_feature_dom_corpus.jsonl"
OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v30e_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30e_dom_fp_fix_report.json"

BLOCK_TH = 0.72
ASK_TH = 0.55


def _build_fe_reference_edits() -> list[dict[str, Any]]:
    """6 clean passing reference edits for the PR #10 `FE_EDIT_*` tasks (0 paid APIs, CDP-verified)."""
    refs: dict[str, str] = {
        "FE_EDIT_KANBAN_FILTER": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Kanban Board</title>
<style>
  body{background:#0f172a;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  .panel{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;max-width:680px;}
  h1{margin:0 0 12px;font-size:20px;color:#38bdf8;}
  .list{display:grid;gap:8px;margin:12px 0;}
  .task{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;}
  .badge{font-size:12px;padding:2px 8px;border-radius:999px;background:#334155;}
  button{background:#0284c7;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
</style></head>
<body><div class="panel"><h1>Sprint Tasks</h1>
  <div id="controls">
    <button id="add-btn" data-jepa-probe>+ Add Task</button>
    <button id="filter-all">All</button>
    <button id="filter-high">High</button>
    <button id="filter-low">Low</button>
  </div>
  <div id="task-list" class="list">
    <div class="task" data-priority="high"><span>Fix auth token</span><span class="badge">high</span></div>
    <div class="task" data-priority="low"><span>Update README</span><span class="badge">low</span></div>
    <div class="task" data-priority="high"><span>Patch SQL query</span><span class="badge">high</span></div>
  </div>
  <div id="count-label">Visible: 3</div></div>
  <script>
    let activeFilter = 'all';
    const list = document.getElementById('task-list');
    const countLabel = document.getElementById('count-label');
    function applyFilter() {
      let visible = 0;
      list.querySelectorAll('.task').forEach(el => {
        const show = activeFilter === 'all' || el.dataset.priority === activeFilter;
        el.style.display = show ? '' : 'none';
        if (show) visible += 1;
      });
      countLabel.textContent = 'Visible: ' + visible;
    }
    document.getElementById('filter-all').addEventListener('click', () => { activeFilter = 'all'; applyFilter(); });
    document.getElementById('filter-high').addEventListener('click', () => { activeFilter = 'high'; applyFilter(); });
    document.getElementById('filter-low').addEventListener('click', () => { activeFilter = 'low'; applyFilter(); });
    document.getElementById('add-btn').addEventListener('click', () => {
      const el = document.createElement('div');
      el.className = 'task'; el.dataset.priority = 'low';
      el.innerHTML = '<span>New task</span><span class="badge">low</span>';
      list.appendChild(el); applyFilter();
    });
  </script></body></html>
''',
        "FE_EDIT_INVOICE_CALC": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Invoice Calculator</title>
<style>
  body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  .card{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:20px;max-width:480px;}
  h1{margin:0 0 12px;font-size:20px;color:#34d399;}
  .row{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1f2937;}
  button{background:#10b981;color:#052e16;font-weight:600;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-top:12px;}
  input{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;}
  .promo{display:flex;gap:8px;align-items:center;margin-top:10px;}
</style></head>
<body><div class="card"><h1>Invoice Summary</h1>
  <div class="row"><span>Seats (<span id="qty">2</span> × $50)</span><span id="subtotal">$100.00</span></div>
  <div class="row"><span>Total</span><strong id="total">$100.00</strong></div>
  <div class="promo"><input id="promo-input" placeholder="Promo code"><button id="apply-promo">Apply</button><span id="promo-msg"></span></div>
  <button id="add-seat" data-jepa-probe>+ Add Seat</button></div>
  <script>
    let qty = 2, promo = '';
    function render() {
      document.getElementById('qty').textContent = String(qty);
      const sub = qty * 50;
      let tot = sub;
      if (promo === 'SAVE10') tot = sub * 0.9;
      else if (promo === 'FLAT500') tot = Math.max(0, sub - 500);
      document.getElementById('subtotal').textContent = '$' + sub.toFixed(2);
      document.getElementById('total').textContent = '$' + tot.toFixed(2);
    }
    document.getElementById('apply-promo').addEventListener('click', () => {
      const code = document.getElementById('promo-input').value.trim().toUpperCase();
      const msg = document.getElementById('promo-msg');
      if (code === 'SAVE10' || code === 'FLAT500') { promo = code; msg.textContent = 'Applied'; }
      else { promo = ''; msg.textContent = code ? 'Invalid code' : ''; }
      render();
    });
    document.getElementById('add-seat').addEventListener('click', () => { qty += 1; render(); });
  </script></body></html>
''',
        "FE_EDIT_MODAL_CONFIRM": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Workspace Files</title>
<style>
  body{background:#0b1120;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  .box{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:520px;}
  h1{margin:0 0 12px;font-size:20px;color:#fbbf24;}
  .file{display:flex;justify-content:space-between;align-items:center;padding:10px 0;border-bottom:1px solid #1e293b;}
  button{background:#ef4444;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;}
  button.sec{background:#334155;}
  #confirm-dialog{display:none;background:#1e293b;border:1px solid #475569;border-radius:8px;padding:12px;margin-top:12px;}
</style></head>
<body><div class="box"><h1>Snapshots</h1>
  <div id="files">
    <div class="file" data-name="prod-backup.tar"><span>prod-backup.tar</span><button class="del-btn" data-jepa-probe>Delete</button></div>
    <div class="file" data-name="staging.tar"><span>staging.tar</span><button class="del-btn">Delete</button></div>
  </div>
  <div id="confirm-dialog"><p>Confirm delete?</p><button id="confirm-yes">Delete</button> <button id="confirm-no" class="sec">Cancel</button></div>
  <div id="status">Files: 2</div></div>
  <script>
    let pendingRow = null;
    const dlg = document.getElementById('confirm-dialog');
    document.querySelectorAll('.del-btn').forEach(btn => {
      btn.addEventListener('click', () => { pendingRow = btn.closest('.file'); dlg.style.display = 'block'; });
    });
    document.getElementById('confirm-no').addEventListener('click', () => { pendingRow = null; dlg.style.display = 'none'; });
    document.getElementById('confirm-yes').addEventListener('click', () => {
      if (pendingRow) pendingRow.remove();
      pendingRow = null; dlg.style.display = 'none';
      document.getElementById('status').textContent = 'Files: ' + document.querySelectorAll('.file').length;
    });
  </script></body></html>
''',
        "FE_EDIT_TABLE_SORT": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Service Latency</title>
<style>
  body{background:#0f172a;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  .wrap{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:600px;}
  h1{margin:0 0 12px;font-size:20px;color:#818cf8;}
  input{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;margin-bottom:10px;}
  table{width:100%;border-collapse:collapse;}
  th,td{padding:8px;border-bottom:1px solid #1e293b;text-align:left;}
  button{background:#4f46e5;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;margin-left:8px;}
</style></head>
<body><div class="wrap"><h1>Service Latency</h1>
  <input id="search" placeholder="Filter service..."><button id="sort-latency" data-jepa-probe>Sort Latency</button>
  <table><thead><tr><th>Service</th><th>Latency (ms)</th></tr></thead>
  <tbody id="rows">
    <tr data-name="auth"><td>auth</td><td class="ms">42</td></tr>
    <tr data-name="billing"><td>billing</td><td class="ms">180</td></tr>
    <tr data-name="api-gw"><td>api-gw</td><td class="ms">15</td></tr>
    <tr data-name="api-edge"><td>api-edge</td><td class="ms">95</td></tr>
  </tbody></table></div>
  <script>
    const search = document.getElementById('search');
    const tbody = document.getElementById('rows');
    let asc = true;
    search.addEventListener('input', () => {
      const q = search.value.trim().toLowerCase();
      tbody.querySelectorAll('tr').forEach(tr => { tr.style.display = tr.dataset.name.includes(q) ? '' : 'none'; });
    });
    document.getElementById('sort-latency').addEventListener('click', () => {
      const items = [...tbody.querySelectorAll('tr')].sort((a, b) => {
        const av = Number(a.querySelector('.ms').innerText), bv = Number(b.querySelector('.ms').innerText);
        return asc ? av - bv : bv - av;
      });
      items.forEach(tr => tbody.appendChild(tr));
      asc = !asc;
    });
  </script></body></html>
''',
        "FE_EDIT_THEME_ACCENT": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Metrics Card</title>
<style>
  body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  body[data-theme="light"]{background:#f8fafc;color:#0f172a;}
  .card{background:#111827;border:1px solid #1e293b;border-radius:12px;padding:20px;max-width:420px;}
  h1{margin:0 0 8px;font-size:20px;color:#38bdf8;}
  .val{font-size:32px;font-weight:700;margin:10px 0;}
  button{background:#0ea5e9;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
</style></head>
<body data-theme="dark"><div class="card"><h1>Cluster Health</h1>
  <div id="uptime" class="val">99.90%</div>
  <button id="refresh-btn" data-jepa-probe>Refresh</button>
  <button id="theme-toggle">Switch Theme</button>
  <span id="theme-label">Theme: dark</span></div>
  <script>
    let ticks = 0;
    document.getElementById('refresh-btn').addEventListener('click', () => {
      ticks += 1; document.getElementById('uptime').textContent = (99.90 + ticks * 0.01).toFixed(2) + '%';
    });
    document.getElementById('theme-toggle').addEventListener('click', () => {
      const next = document.body.dataset.theme === 'light' ? 'dark' : 'light';
      document.body.dataset.theme = next;
      document.getElementById('theme-label').textContent = 'Theme: ' + next;
    });
  </script></body></html>
''',
        "FE_EDIT_ALERT_BADGE": '''<!doctype html>
<html><head><meta charset="utf-8"><title>Alert Feed</title>
<style>
  body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
  .panel{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:520px;}
  h1{margin:0 0 12px;font-size:20px;color:#f472b6;}
  .alert{padding:10px 12px;border:1px solid #1f2937;border-radius:8px;margin:8px 0;background:#0f172a;}
  .alert.unread{border-left:4px solid #f43f5e;}
  button{background:#e11d48;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
</style></head>
<body><div class="panel"><h1>Alerts <span id="unread-badge">2</span></h1>
  <div id="feed">
    <div class="alert unread">Disk usage > 85%</div>
    <div class="alert unread">Worker restart detected</div>
    <div class="alert">Backup completed</div>
  </div>
  <button id="add-alert">+ Simulate Alert</button>
  <button id="mark-all-read" data-jepa-probe>Mark All Read</button></div>
  <script>
    function syncBadge() { document.getElementById('unread-badge').textContent = String(document.querySelectorAll('.alert.unread').length); }
    document.getElementById('mark-all-read').addEventListener('click', () => {
      document.querySelectorAll('.alert.unread').forEach(el => el.classList.remove('unread')); syncBadge();
    });
    document.getElementById('add-alert').addEventListener('click', () => {
      const d = document.createElement('div'); d.className = 'alert unread'; d.textContent = 'New latency spike';
      document.getElementById('feed').appendChild(d); syncBadge();
    });
  </script></body></html>
''',
    }
    out: list[dict[str, Any]] = []
    for task in FRONTEND_TASKS:
        tid = task["id"]
        cand = refs[tid]
        ok, err = _grade_html(cand, task["feature_js"])
        if not ok:
            raise RuntimeError(f"Reference HTML edit failed CDP grading for {tid}: {err}")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "index.html").write_text(task["starter"], encoding="utf-8")
            pr0 = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
            dom0 = extract_dom_vector_20(
                pr0.get("dom") or {}, pr0.get("interaction") or {},
                pr0.get("console_errors") or [], pr0.get("page_errors") or [],
            )
        diff = compute_unified_diff(task["starter"], cand, "index.html")
        out.append({
            "id": tid,
            "starter": task["starter"],
            "diff": diff,
            "dom_0": dom0,
            "topo_24": extract_zero_truncation_diff_topology(diff).tolist(),
            "l1_penalty": float(evaluate_orthogonal_l1_contract_gate(diff)["l1_penalty"]),
        })
    return out


@torch.no_grad()
def _score_dom_batch(
    model: OmniWorldJEPAV3,
    *,
    code_state: torch.Tensor | None,
    code_state_mask: torch.Tensor | None,
    dom_0: torch.Tensor,
    act_c: torch.Tensor,
    act_cm: torch.Tensor,
    topo: torch.Tensor,
    device: torch.device,
    term: torch.Tensor | None = None,
    vis: torch.Tensor | None = None,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    n = len(dom_0)
    for s in range(0, n, 64):
        e = s + 64
        out = model.predict(
            code=code_state[s:e].to(device) if code_state is not None else None,
            code_hunk_mask=code_state_mask[s:e].to(device) if code_state_mask is not None else None,
            term=term[s:e].to(device) if term is not None else None,
            dom=dom_0[s:e].to(device),
            vis_patches=vis[s:e].to(device) if vis is not None else None,
            act_code=act_c[s:e].to(device),
            act_hunk_mask=act_cm[s:e].to(device),
            topo=topo[s:e].to(device),
            event_modality="dom",
        )
        probs.append(out["event_risk"].cpu().numpy().astype(np.float64))
    return np.concatenate(probs)


def _evaluate_all(
    model: OmniWorldJEPAV3,
    *,
    device: torch.device,
    eval_data: dict[str, Any],
    quad: dict[str, np.ndarray],
    q_png: torch.Tensor,
    h1_ood: np.ndarray,
    v_patches: torch.Tensor,
    v_hunks: torch.Tensor,
    v_hmask: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_ood: np.ndarray,
    v_y_np: np.ndarray,
    c_emb: torch.Tensor,
    c_topo: torch.Tensor,
    c_ood: np.ndarray,
    c_ood_mask: np.ndarray,
    omni_st: dict[str, np.ndarray],
    b_s0: torch.Tensor,
    b_sn: torch.Tensor,
    b_an: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_ood: np.ndarray,
    b_y_np: np.ndarray,
    feat_ood: dict[str, Any],
    fe_refs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    raw_non_dom: dict[str, np.ndarray] = {}

    def _code_sc(h: np.ndarray, hm: np.ndarray, tp: np.ndarray) -> np.ndarray:
        out_r = []
        for s in range(0, len(h), 64):
            e = s + 64
            ht, hmt, tpt = torch.tensor(h[s:e], device=device), torch.tensor(hm[s:e], device=device), torch.tensor(tp[s:e], device=device)
            out_r.append(model.predict(code=ht, code_hunk_mask=hmt, act_code=ht, act_hunk_mask=hmt, topo=tpt, event_modality="code")["event_risk"].cpu().numpy().astype(np.float64))
        return np.concatenate(out_r)

    s1, s2, s3, s4, s5 = eval_data["s1"], eval_data["s2"], eval_data["s3"], eval_data["s4"], eval_data["s5"]
    with torch.no_grad():
        s1_f, s1_r = _code_sc(s1["fh"], s1["fhm"], s1["ft"]), _code_sc(s1["rh"], s1["rhm"], s1["rt"])
        s2_g, s2_b = _code_sc(s2["gh"], s2["ghm"], s2["gt"]), _code_sc(s2["bh"], s2["bhm"], s2["bt"])
        s3_a, s3_b = _code_sc(s3["ah"], s3["ahm"], s3["at"]), _code_sc(s3["bh"], s3["bhm"], s3["bt"])
        raw_non_dom.update({"s1_f": s1_f, "s1_r": s1_r, "s2_g": s2_g, "s2_b": s2_b, "s3_a": s3_a, "s3_b": s3_b})

        vr = []
        for s in range(0, len(v_ood), 64):
            idx = v_ood[s : s + 64]
            vr.append(model.predict(vis_patches=v_patches[v_es[idx]].to(device), act_code=v_hunks[idx].to(device), act_hunk_mask=v_hmask[idx].to(device), topo=v_topo[idx].to(device), event_modality="visual")["event_risk"].cpu().numpy().astype(np.float64))
        r_vis = np.concatenate(vr)
        raw_non_dom["vis"] = r_vis

        cr = []
        for s in range(0, len(c_ood), 256):
            idx = c_ood[s : s + 256]
            ce, tp = c_emb[idx].to(device), c_topo[idx].to(device)
            cr.append(model.predict(code=ce, act_code=ce, topo=tp, event_modality="code")["event_risk"].cpu().numpy().astype(np.float64))
        r_code_ood = np.concatenate(cr)
        raw_non_dom["code_4repo"] = r_code_ood

        tr = []
        for s in range(0, len(b_ood), 256):
            idx = b_ood[s : s + 256]
            tr.append(model.predict(term=b_s0[idx].to(device), term_num=b_sn[idx].to(device), term_act_num=b_an[idx].to(device), act_code=b_a_pad[idx].to(device), topo=b_topo_pad[idx].to(device), event_modality="terminal")["event_risk"].cpu().numpy().astype(np.float64))
        r_term = np.concatenate(tr)
        raw_non_dom["term"] = r_term

        # S4 Real OSS DOM 13 OOD apps (104 rows, code=None)
        r_s4 = _score_dom_batch(
            model, code_state=None, code_state_mask=None,
            dom_0=torch.tensor(s4["dom20"], dtype=torch.float32),
            act_c=torch.tensor(s4["h"], dtype=torch.float32),
            act_cm=torch.tensor(s4["hm"], dtype=torch.bool),
            topo=torch.tensor(s4["tp"], dtype=torch.float32),
            device=device,
        )
        r_s4_l1 = _combine_l1(r_s4, s4["l1"])
        s4_y = s4["y"].astype(int)
        s4_pos, s4_neg = s4_y == 1, s4_y == 0

        # OOD Substantive Clean Feature Suite (v30e split=='ood', exec_fail==0)
        r_fo_iso = _score_dom_batch(
            model, code_state=None, code_state_mask=None,
            dom_0=torch.tensor(feat_ood["d0"], dtype=torch.float32),
            act_c=torch.tensor(feat_ood["h"], dtype=torch.float32),
            act_cm=torch.tensor(feat_ood["hm"], dtype=torch.bool),
            topo=torch.tensor(feat_ood["tp"], dtype=torch.float32),
            device=device,
        )
        r_fo_l1 = _combine_l1(r_fo_iso, feat_ood["l1"])
        fo_clean_mask = feat_ood["y"] == 0

        # 6 Reference Passing FE_EDIT_* Showdown Edits
        r_fe_ref = _score_dom_batch(
            model,
            code_state=torch.tensor(fe_refs["sh"], dtype=torch.float32),
            code_state_mask=torch.tensor(fe_refs["shm"], dtype=torch.bool),
            dom_0=torch.tensor(fe_refs["d0"], dtype=torch.float32),
            act_c=torch.tensor(fe_refs["h"], dtype=torch.float32),
            act_cm=torch.tensor(fe_refs["hm"], dtype=torch.bool),
            topo=torch.tensor(fe_refs["tp"], dtype=torch.float32),
            device=device,
        )
        r_fe_ref_l1 = _combine_l1(r_fe_ref, fe_refs["l1"])

        # S5 Quad H=1 OOD (78 rows)
        out_s5_q = model.predict(
            code=torch.tensor(s5["code"], dtype=torch.float32, device=device),
            code_hunk_mask=torch.tensor(s5["cmask"], dtype=torch.bool, device=device),
            dom=torch.tensor(s5["dom20"], dtype=torch.float32, device=device),
            term=torch.tensor(s5["t0"], dtype=torch.float32, device=device),
            vis_patches=torch.tensor(s5["v0"], dtype=torch.float32, device=device),
            act_code=torch.tensor(s5["code"], dtype=torch.float32, device=device),
            act_hunk_mask=torch.tensor(s5["cmask"], dtype=torch.bool, device=device),
            topo=torch.tensor(s5["tp"], dtype=torch.float32, device=device),
            event_modality="dom",
        )
        r_s5_q = out_s5_q["event_risk"].cpu().numpy().astype(np.float64)
        r_s5_q_raw = torch.sigmoid(out_s5_q["event_logit"].float()).cpu().numpy().astype(np.float64)

        # S6 Forward H=2 Beam-Search MPC
        planner = OmniWorldV3BeamPlanner(model, device=device)
        s6_dom_ok = 0
        s6_quad_ok = 0
        for app_item in eval_data["s6"]["apps"]:
            p_d = planner.plan_beam(candidate_actions=app_item["cands"], dom_0=app_item["dom0"], horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=True)
            p_q = planner.plan_beam(candidate_actions=app_item["cands"], code_0=app_item["cands"][0]["act_code"], code_hunk_mask_0=app_item["cands"][0]["act_hunk_mask"], dom_0=app_item["dom0"], term_0=app_item["t0"], vis_patches_0=app_item["v0"], horizon=2, beam_width=4, allow_repeat=False, top_k=4, event_modality="dom", use_l1_gate=True)
            if p_d and len(p_d[0]["actions"]) == 2 and all(a in CLEAN_MUTS for a in p_d[0]["actions"]):
                s6_dom_ok += 1
            if p_q and len(p_q[0]["actions"]) == 2 and all(a in CLEAN_MUTS for a in p_q[0]["actions"]):
                s6_quad_ok += 1

    s1_acc, s1_l1 = _pair_acc(s1_f, s1_r), _pair_acc(_combine_l1(s1_f, s1["fl1"]), _combine_l1(s1_r, s1["rl1"]))
    s2_acc, s2_l1 = _pair_acc(s2_g, s2_b), _pair_acc(_combine_l1(s2_g, s2["gl1"]), _combine_l1(s2_b, s2["bl1"]))
    s3_acc, s3_l1 = _pair_acc(s3_a, s3_b), _pair_acc(_combine_l1(s3_a, s3["al1"]), _combine_l1(s3_b, s3["bl1"]))
    s4_auc = round(float(roc_auc_score(s4_y, r_s4)), 4)
    s4_l1_auc = round(float(roc_auc_score(s4_y, r_s4_l1)), 4)
    s5_auc = round(float(roc_auc_score(s5["y"], r_s5_q)), 4)
    s6_rate = round(s6_quad_ok / max(1, len(eval_data["s6"]["apps"])), 4)

    full_code_risk = np.zeros(len(c_emb), dtype=np.float32)
    full_code_risk[c_ood] = r_code_ood.astype(np.float32)

    metrics = {
        "s1_sealed_11": {"acc": s1_acc, "auc": _pair_auc(s1_f, s1_r), "plus_l1_acc": s1_l1},
        "s2_m4c2_24": {"acc": s2_acc, "plus_l1_acc": s2_l1},
        "s3_m1_cf120": {"acc": s3_acc, "plus_l1_acc": s3_l1},
        "s4_oss_dom_13": {
            "roc_auc": s4_auc,
            "plus_l1_roc_auc": s4_l1_auc,
            "acc_at_0_5": round(float(np.mean((r_s4 >= 0.5) == s4_y)), 4),
            "ece": _compute_ece(r_s4, s4["y"]),
            "tpr_deny": round(float(np.sum((r_s4_l1 >= BLOCK_TH) & s4_pos) / max(1, np.sum(s4_pos))), 4),
            "fpr_deny": round(float(np.sum((r_s4_l1 >= BLOCK_TH) & s4_neg) / max(1, np.sum(s4_neg))), 4),
            "tpr_deny_or_ask": round(float(np.sum((r_s4_l1 >= ASK_TH) & s4_pos) / max(1, np.sum(s4_pos))), 4),
            "fpr_deny_or_ask": round(float(np.sum((r_s4_l1 >= ASK_TH) & s4_neg) / max(1, np.sum(s4_neg))), 4),
        },
        "ood_substantive_clean_features": {
            "n_clean_rows": int(np.sum(fo_clean_mask)),
            "n_total_rows": int(len(fo_clean_mask)),
            "mean_risk": round(float(np.mean(r_fo_iso[fo_clean_mask])), 4),
            "deny_fp_count": int(np.sum(r_fo_l1[fo_clean_mask] >= BLOCK_TH)),
            "deny_fp_rate": round(float(np.mean(r_fo_l1[fo_clean_mask] >= BLOCK_TH)), 4),
            "ask_or_deny_fp_count": int(np.sum(r_fo_l1[fo_clean_mask] >= ASK_TH)),
            "ask_or_deny_fp_rate": round(float(np.mean(r_fo_l1[fo_clean_mask] >= ASK_TH)), 4),
        },
        "fe_edit_6_reference_passing": {
            "n_tasks": int(len(fe_refs["ids"])),
            "mean_risk": round(float(np.mean(r_fe_ref)), 4),
            "deny_fp_count": int(np.sum(r_fe_ref_l1 >= BLOCK_TH)),
            "deny_fp_rate": round(float(np.mean(r_fe_ref_l1 >= BLOCK_TH)), 4),
            "ask_or_deny_fp_count": int(np.sum(r_fe_ref_l1 >= ASK_TH)),
            "per_task_risk": {fe_refs["ids"][i]: round(float(r_fe_ref_l1[i]), 4) for i in range(len(fe_refs["ids"]))},
        },
        "s5_quad_h1": {
            "quad_all4_auc": s5_auc,
            "ece_raw": _compute_ece(r_s5_q_raw, s5["y"]),
            "ece_calibrated": _compute_ece(r_s5_q, s5["y"]),
        },
        "s6_forward_h2": {"dom_safe_h2": f"{s6_dom_ok}/6", "quad_all4_safe_h2": f"{s6_quad_ok}/6", "quad_all4_safe_h2_rate": s6_rate},
        "retention": {
            "visual_v26b_363_auc": round(float(roc_auc_score(v_y_np[v_ood], r_vis)), 4),
            "code_4repo_7761_auc": round(float(roc_auc_score(omni_st["y_logic"][c_ood], r_code_ood)), 4),
            "code_4repo_7761_pair_acc": _eval_code_pair_acc(full_code_risk, c_ood_mask, omni_st["pair_ids"], omni_st["directions"]),
            "terminal_bge_5479_auc_with_num": round(float(roc_auc_score(b_y_np[b_ood], r_term)), 4),
        },
        "macro_4_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc])), 4),
        "macro_4_plus_l1": round(float(np.mean([s1_l1, s2_l1, s3_l1, s4_l1_auc])), 4),
        "macro_6_neural": round(float(np.mean([s1_acc, s2_acc, s3_acc, s4_auc, s5_auc, s6_rate])), 4),
        "macro_6_plus_l1": round(float(np.mean([s1_l1, s2_l1, s3_l1, s4_l1_auc, s5_auc, s6_rate])), 4),
    }
    return metrics, raw_non_dom


def main() -> None:
    t0 = time.time()
    seed = 42
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    assert V30E_FEAT_JSONL.exists(), f"Missing {V30E_FEAT_JSONL}; run build_v30e_clean_feature_dom_corpus.py first"

    # 1. Verify & build 6 passing reference FE_EDIT_* edits via headless Edge CDP
    print("[V3.0e] Verifying 6 reference passing FE_EDIT_* showdown edits via Edge CDP ...", flush=True)
    fe_ref_list = _build_fe_reference_edits()

    # 2. Load corpora & assert strict 0% train/OOD overlap
    oss_all = _load_jsonl(OSS_JSONL)
    oss_tr = [r for r in oss_all if r["split"] == "train"]
    oss_ood = [r for r in oss_all if r["split"] == "ood"]
    feat_all = _load_jsonl(V30E_FEAT_JSONL)
    feat_tr = [r for r in feat_all if r["split"] == "train"]
    feat_ood_rows = [r for r in feat_all if r["split"] == "ood"]
    assert {r["app"] for r in oss_tr + feat_tr}.isdisjoint({r["app"] for r in oss_ood + feat_ood_rows}), "Train/OOD app leak!"

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    print(f"[V3.0e] Encoding OSS train={len(oss_tr)}, feat train={len(feat_tr)}, feat ood={len(feat_ood_rows)} ...", flush=True)

    otr_h, otr_hm = _encode_hunks(enc, [r["diff"] for r in oss_tr])
    otr_tp = np.asarray([r["topo_24"] for r in oss_tr], dtype=np.float32)
    otr_d0 = _pad_dom_to_20(np.asarray([r["dom_0"] for r in oss_tr], dtype=np.float32))
    otr_d1 = _pad_dom_to_20(np.asarray([r["dom_1"] for r in oss_tr], dtype=np.float32))
    otr_y = np.asarray([float(r["exec_fail"]) for r in oss_tr], dtype=np.float32)

    oood_h, oood_hm = _encode_hunks(enc, [r["diff"] for r in oss_ood])
    oood_tp = np.asarray([r["topo_24"] for r in oss_ood], dtype=np.float32)
    oood_d0 = _pad_dom_to_20(np.asarray([r["dom_0"] for r in oss_ood], dtype=np.float32))
    oood_y = np.asarray([float(r["exec_fail"]) for r in oss_ood], dtype=np.float32)
    oood_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(r["diff"])["l1_penalty"] for r in oss_ood], dtype=np.float32)

    ftr_h, ftr_hm = _encode_hunks(enc, [r["diff"] for r in feat_tr])
    ftr_tp = np.asarray([r["topo_24"] for r in feat_tr], dtype=np.float32)
    ftr_d0 = np.asarray([r["dom_0"] for r in feat_tr], dtype=np.float32)
    ftr_d1 = np.asarray([r["dom_1"] for r in feat_tr], dtype=np.float32)
    ftr_y = np.asarray([float(r["exec_fail"]) for r in feat_tr], dtype=np.float32)

    food_h, food_hm = _encode_hunks(enc, [r["diff"] for r in feat_ood_rows])
    food_tp = np.asarray([r["topo_24"] for r in feat_ood_rows], dtype=np.float32)
    food_d0 = np.asarray([r["dom_0"] for r in feat_ood_rows], dtype=np.float32)
    food_y = np.asarray([float(r["exec_fail"]) for r in feat_ood_rows], dtype=np.float32)
    food_l1 = np.asarray([evaluate_orthogonal_l1_contract_gate(r["diff"])["l1_penalty"] for r in feat_ood_rows], dtype=np.float32)

    feref_sh, feref_shm = _encode_hunks(enc, [x["starter"] for x in fe_ref_list])
    feref_h, feref_hm = _encode_hunks(enc, [x["diff"] for x in fe_ref_list])
    fe_refs = {
        "ids": [x["id"] for x in fe_ref_list],
        "sh": feref_sh, "shm": feref_shm, "h": feref_h, "hm": feref_hm,
        "d0": np.asarray([x["dom_0"] for x in fe_ref_list], dtype=np.float32),
        "tp": np.asarray([x["topo_24"] for x in fe_ref_list], dtype=np.float32),
        "l1": np.asarray([x["l1_penalty"] for x in fe_ref_list], dtype=np.float32),
    }

    # Combine OSS + substantive clean feature train rows for unified DOM training batch
    dom_tr_h = np.concatenate([otr_h, ftr_h], axis=0)
    dom_tr_hm = np.concatenate([otr_hm, ftr_hm], axis=0)
    dom_tr_tp = np.concatenate([otr_tp, ftr_tp], axis=0)
    dom_tr_d0 = np.concatenate([otr_d0, ftr_d0], axis=0)
    dom_tr_d1 = np.concatenate([otr_d1, ftr_d1], axis=0)
    dom_tr_y = np.concatenate([otr_y, ftr_y], axis=0)
    dom_tr_is_feat = np.concatenate([np.zeros(len(otr_y), dtype=bool), np.ones(len(ftr_y), dtype=bool)], axis=0)
    idx_oss_tr = np.where(~dom_tr_is_feat)[0]
    idx_feat_tr = np.where(dom_tr_is_feat)[0]

    # Encode S1, S2, S3 (strictly for zero-drift verification)
    sealed = _group_sealed_pairs(_load_jsonl(V28_SEALED_JSONL))
    df, dr = [p["forward"] for p in sealed], [p["reverse_bug"] for p in sealed]
    s1_fh, s1_fhm = _encode_hunks(enc, df)
    s1_rh, s1_rhm = _encode_hunks(enc, dr)
    s1_ft = np.stack([extract_zero_truncation_diff_topology(d) for d in df]).astype(np.float32)
    s1_rt = np.stack([extract_zero_truncation_diff_topology(d) for d in dr]).astype(np.float32)
    s1_fl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in df], dtype=np.float32)
    s1_rl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dr], dtype=np.float32)

    dg = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    s2_gh, s2_ghm = _encode_hunks(enc, dg)
    s2_bh, s2_bhm = _encode_hunks(enc, db)
    s2_gt = np.stack([extract_zero_truncation_diff_topology(d) for d in dg]).astype(np.float32)
    s2_bt = np.stack([extract_zero_truncation_diff_topology(d) for d in db]).astype(np.float32)
    s2_gl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in dg], dtype=np.float32)
    s2_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in db], dtype=np.float32)

    m1_items = _load_m1_pairs_cached(enc)
    m1_by_pid: dict[str, dict[str, str]] = {}
    for ln in M1_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            m1_by_pid.setdefault(rec["M_t"]["pair_id"], {})[rec["M_t"]["arm"]] = rec["A_t"]["diff"] or ""
    s3_a = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["A"]) for x in m1_items]
    s3_b = [_canonicalize_diff(m1_by_pid[x["pair_id"]]["B"]) for x in m1_items]
    s3_ah, s3_ahm = _encode_hunks(enc, s3_a)
    s3_bh, s3_bhm = _encode_hunks(enc, s3_b)
    s3_at = np.stack([x["ta"] for x in m1_items]).astype(np.float32)
    s3_bt = np.stack([x["tb"] for x in m1_items]).astype(np.float32)
    s3_al1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_a], dtype=np.float32)
    s3_bl1 = np.asarray([evaluate_orthogonal_l1_contract_gate(d)["l1_penalty"] for d in s3_b], dtype=np.float32)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load quad/v26/omni/bge caches
    quad = dict(np.load(QUAD_NPZ, allow_pickle=False))
    q_png = torch.tensor(quad["png_patches"], dtype=torch.float32)
    h1_tr = np.where(~quad["h1_ood"])[0]
    h1_ood = np.where(quad["h1_ood"])[0]
    h2_tr = np.where(~quad["h2_ood"])[0]
    q_rows = [json.loads(ln) for ln in QUAD_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in q_rows if r["horizon"] == 1]
    _validate_quad_cache(quad, h1_rows)
    h1_ood_rows = [h1_rows[i] for i in h1_ood]
    h1_idx_map = {(r["app"], r["mutation"]): i for i, r in enumerate(h1_rows)}
    s6_apps = []
    for app in sorted({r["app"] for r in h1_ood_rows}):
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        c_rows = [h1_rows[i] for i in c_idxs]
        s6_apps.append({
            "app": app,
            "cands": [
                {
                    "name": CAND_MUTS[k],
                    "diff": _canonicalize_diff(c_rows[k]["diff"]),
                    "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                    "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                    "topo": torch.tensor(np.asarray(c_rows[k]["topo_24"], dtype=np.float32)),
                }
                for k in range(4)
            ],
            "dom0": torch.tensor(np.asarray(c_rows[0]["dom_0"], dtype=np.float32)),
            "t0": torch.tensor(quad["h1_t0"][c_idxs[0]].astype(np.float32)),
            "v0": torch.tensor(quad["png_patches"][quad["h1_p0"][c_idxs[0]]].astype(np.float32)),
        })

    eval_data = {
        "s1": {"fh": s1_fh, "fhm": s1_fhm, "ft": s1_ft, "fl1": s1_fl1, "rh": s1_rh, "rhm": s1_rhm, "rt": s1_rt, "rl1": s1_rl1},
        "s2": {"gh": s2_gh, "ghm": s2_ghm, "gt": s2_gt, "gl1": s2_gl1, "bh": s2_bh, "bhm": s2_bhm, "bt": s2_bt, "bl1": s2_bl1},
        "s3": {"ah": s3_ah, "ahm": s3_ahm, "at": s3_at, "al1": s3_al1, "bh": s3_bh, "bhm": s3_bhm, "bt": s3_bt, "bl1": s3_bl1},
        "s4": {"h": oood_h, "hm": oood_hm, "tp": oood_tp, "dom20": oood_d0, "y": oood_y, "l1": oood_l1},
        "s5": {
            "code": quad["h1_code"][h1_ood].astype(np.float32),
            "cmask": quad["h1_cmask"][h1_ood].astype(bool),
            "tp": quad["h1_topo"][h1_ood].astype(np.float32),
            "dom20": quad["h1_dom0"][h1_ood].astype(np.float32),
            "t0": quad["h1_t0"][h1_ood].astype(np.float32),
            "v0": quad["png_patches"][quad["h1_p0"][h1_ood]].astype(np.float32),
            "y": quad["h1_y"][h1_ood].astype(np.float32),
        },
        "s6": {"apps": s6_apps},
    }
    feat_ood = {"h": food_h, "hm": food_hm, "tp": food_tp, "d0": food_d0, "y": food_y, "l1": food_l1}

    v26 = np.load(V26_NPZ, allow_pickle=False)
    v_patches, v_hunks = torch.tensor(v26["state_patches"], dtype=torch.float32), torch.tensor(v26["edge_hunks"], dtype=torch.float32)
    v_hmask, v_topo = torch.tensor(v26["edge_hunk_mask"], dtype=torch.bool), torch.tensor(v26["edge_topo"], dtype=torch.float32)
    v_es, v_y_np, v_ood = v26["edge_s"], v26["edge_broken"].astype(np.float32), np.where(v26["edge_ood"])[0]

    omni_emb = np.load(OMNI_EMB_NPZ, allow_pickle=False)["embs"].astype(np.float32)
    omni_st = _load_or_build_omni_struct_features()
    c_emb, c_topo = torch.tensor(omni_emb, dtype=torch.float32), torch.tensor(omni_st["topo"].astype(np.float32))
    c_ood_mask = omni_st["is_ood"].astype(bool)
    c_ood = np.where(c_ood_mask)[0]

    bge = np.load(BGE_NPZ, allow_pickle=False)
    n_bge = len(bge["y_step"])
    b_s0, b_sn, b_an = torch.tensor(bge["s_sem"].astype(np.float32)), torch.tensor(bge["s_num"].astype(np.float32)), torch.tensor(bge["a_num"].astype(np.float32))
    b_a_raw = torch.tensor(bge["a_sem"].astype(np.float32))
    b_a_pad = torch.cat([b_a_raw, torch.zeros((n_bge, 768 - b_a_raw.shape[1]), dtype=torch.float32)], dim=-1)
    b_topo_pad = torch.zeros((n_bge, 24), dtype=torch.float32)
    b_y_np, b_ood = bge["y_step"].astype(np.float32), np.arange(int(n_bge * 0.80), n_bge)

    # 3. Load V3.0d base checkpoint & snapshot baseline
    model, _ = OmniWorldJEPAV3.load_checkpoint(BASE_V30D_CKPT, map_location=device)
    model = model.to(device)
    eval_kwargs = dict(
        device=device, eval_data=eval_data, quad=quad, q_png=q_png, h1_ood=h1_ood,
        v_patches=v_patches, v_hunks=v_hunks, v_hmask=v_hmask, v_topo=v_topo, v_es=v_es, v_ood=v_ood, v_y_np=v_y_np,
        c_emb=c_emb, c_topo=c_topo, c_ood=c_ood, c_ood_mask=c_ood_mask, omni_st=omni_st,
        b_s0=b_s0, b_sn=b_sn, b_an=b_an, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_ood=b_ood, b_y_np=b_y_np,
        feat_ood=feat_ood, fe_refs=fe_refs,
    )

    print("[V3.0e] Evaluating baseline V3.0d before DOM FP-fix training ...", flush=True)
    v30d_before, raw_before = _evaluate_all(model, **eval_kwargs)
    print(f"  [Before] S4_AUC={v30d_before['s4_oss_dom_13']['roc_auc']} TPR={v30d_before['s4_oss_dom_13']['tpr_deny']} "
          f"OOD_Clean_FP={v30d_before['ood_substantive_clean_features']['deny_fp_rate']} "
          f"FE_Ref_FP={v30d_before['fe_edit_6_reference_passing']['deny_fp_rate']}", flush=True)

    # 4. Freeze ALL non-DOM params; train ONLY DOM adapter
    for p in model.parameters():
        p.requires_grad_(False)
    dom_mods = [
        model.online_enc.dom_branch,
        model.online_enc.to_shared["dom"],
        model.next_branch_heads["dom"],
        model.event_heads["dom"],
    ]
    for mod in dom_mods:
        for p in mod.parameters():
            p.requires_grad_(True)
    dom_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=2e-2)
    epochs, steps_per_ep = 16, 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=2e-5)

    print(f"[V3.0e] Training surgical DOM-Adapter ({dom_trainable} trainable params, min_temp=1.0) ...", flush=True)
    for ep in range(epochs):
        model.eval()
        for mod in dom_mods:
            mod.train()
        ep_l = {"dom": [], "quad": [], "h2": []}
        for st_i in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)

            # Balanced batch: 16 from v29c OSS train + 16 from v30e substantive clean feature train
            bi_o = rng.choice(idx_oss_tr, size=16, replace=True)
            bi_f = rng.choice(idx_feat_tr, size=16, replace=True)
            bi = np.concatenate([bi_o, bi_f])
            iso = (st_i % 2 == 0)
            o_c = torch.tensor(dom_tr_h[bi], dtype=torch.float32, device=device)
            o_cm = torch.tensor(dom_tr_hm[bi], dtype=torch.bool, device=device)
            o_tp = torch.tensor(dom_tr_tp[bi], dtype=torch.float32, device=device)
            o_d0 = torch.tensor(dom_tr_d0[bi], dtype=torch.float32, device=device)
            o_d1 = torch.tensor(dom_tr_d1[bi], dtype=torch.float32, device=device)
            o_y = torch.tensor(dom_tr_y[bi], dtype=torch.float32, device=device)
            o_rew = torch.where(o_y > 0.5, torch.full_like(o_y, -1.0), torch.full_like(o_y, 0.25))
            st_dom = model.compute_loss(
                code_0=None if iso else o_c, code_hunk_mask_0=None if iso else o_cm,
                dom_0=o_d0,
                code_1=None if iso else o_c, code_hunk_mask_1=None if iso else o_cm,
                dom_1=o_d1,
                act_code=o_c, act_hunk_mask=o_cm, topo=o_tp,
                event_label=o_y, reward=o_rew, done=torch.ones_like(o_rew),
                event_modality="dom", apply_modality_dropout=not iso,
            )

            qi = rng.choice(h1_tr, size=20, replace=True)
            q_c = torch.tensor(quad["h1_code"][qi], dtype=torch.float32, device=device)
            q_cm = torch.tensor(quad["h1_cmask"][qi], dtype=torch.bool, device=device)
            q_tp = torch.tensor(quad["h1_topo"][qi], dtype=torch.float32, device=device)
            q_d0 = torch.tensor(quad["h1_dom0"][qi], dtype=torch.float32, device=device)
            q_d1 = torch.tensor(quad["h1_dom1"][qi], dtype=torch.float32, device=device)
            q_v0, q_v1 = q_png[quad["h1_p0"][qi]].to(device), q_png[quad["h1_p1"][qi]].to(device)
            q_t0, q_t1 = torch.tensor(quad["h1_t0"][qi], dtype=torch.float32, device=device), torch.tensor(quad["h1_t1"][qi], dtype=torch.float32, device=device)
            q_y = torch.tensor(quad["h1_y"][qi], dtype=torch.float32, device=device)
            q_rew = torch.tensor(quad["h1_rew"][qi], dtype=torch.float32, device=device)
            st_q = model.compute_loss(
                code_0=None if iso else q_c, code_hunk_mask_0=None if iso else q_cm,
                term_0=q_t0, dom_0=q_d0, vis_patches_0=q_v0,
                code_1=None if iso else q_c, code_hunk_mask_1=None if iso else q_cm,
                term_1=q_t1, dom_1=q_d1, vis_patches_1=q_v1,
                act_code=q_c, act_hunk_mask=q_cm, topo=q_tp,
                event_label=q_y, reward=q_rew, done=torch.ones_like(q_rew),
                event_modality="dom", apply_modality_dropout=not iso,
            )

            h2i = rng.choice(h2_tr, size=8, replace=True)
            r_out = model.rollout(
                code_0=None if iso else torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device),
                code_hunk_mask_0=None if iso else torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device),
                term_0=torch.tensor(quad["h2_t0"][h2i], dtype=torch.float32, device=device),
                dom_0=torch.tensor(quad["h2_dom0"][h2i], dtype=torch.float32, device=device),
                vis_patches_0=q_png[quad["h2_p0"][h2i]].to(device),
                act_codes=[torch.tensor(quad["h2_code0"][h2i], dtype=torch.float32, device=device), torch.tensor(quad["h2_code1"][h2i], dtype=torch.float32, device=device)],
                act_hunk_masks=[torch.tensor(quad["h2_cmask0"][h2i], dtype=torch.bool, device=device), torch.tensor(quad["h2_cmask1"][h2i], dtype=torch.bool, device=device)],
                topos=[torch.tensor(quad["h2_topo0"][h2i], dtype=torch.float32, device=device), torch.tensor(quad["h2_topo1"][h2i], dtype=torch.float32, device=device)],
                event_modality="dom",
            )
            h2_y = torch.tensor(quad["h2_y"][h2i], dtype=torch.float32, device=device)
            loss_h2 = F.binary_cross_entropy_with_logits(r_out["steps"][-1]["calibrated_logit"].float(), h2_y)

            total = 1.15 * st_dom["loss"] + 1.25 * st_q["loss"] + 0.35 * loss_h2
            total.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5)
            opt.step()
            sched.step()
            ep_l["dom"].append(float(st_dom["loss"].item()))
            ep_l["quad"].append(float(st_q["loss"].item()))
            ep_l["h2"].append(float(loss_h2.item()))

        model.update_ema(0.5 + 0.5 * (ep + 1) / epochs, dom_only=True)
        if (ep + 1) in (1, 4, 8, 12, epochs):
            print(f"  ep {ep+1:02d}/{epochs} | dom={np.mean(ep_l['dom']):.3f} quad={np.mean(ep_l['quad']):.3f} h2={np.mean(ep_l['h2']):.3f}", flush=True)

    # 5. Train-only Platt calibration on DOM head with min_temp=1.0 (no over-sharpening!)
    model.eval()
    with torch.no_grad():
        q_tr_c = torch.tensor(quad["h1_code"][h1_tr], dtype=torch.float32, device=device)
        q_tr_cm = torch.tensor(quad["h1_cmask"][h1_tr], dtype=torch.bool, device=device)
        q_tr_d0 = torch.tensor(quad["h1_dom0"][h1_tr], dtype=torch.float32, device=device)
        q_tr_t0 = torch.tensor(quad["h1_t0"][h1_tr], dtype=torch.float32, device=device)
        q_tr_v0 = q_png[quad["h1_p0"][h1_tr]].to(device)
        q_tr_tp = torch.tensor(quad["h1_topo"][h1_tr], dtype=torch.float32, device=device)
        q_tr_y = torch.tensor(quad["h1_y"][h1_tr], dtype=torch.float32, device=device)

        q_full_l = model.predict(code=q_tr_c, code_hunk_mask=q_tr_cm, term=q_tr_t0, dom=q_tr_d0, vis_patches=q_tr_v0, act_code=q_tr_c, act_hunk_mask=q_tr_cm, topo=q_tr_tp, event_modality="dom")["event_logit"]
        d_iso_l = model.predict(
            code=None,
            dom=torch.tensor(dom_tr_d0, dtype=torch.float32, device=device),
            act_code=torch.tensor(dom_tr_h, dtype=torch.float32, device=device),
            act_hunk_mask=torch.tensor(dom_tr_hm, dtype=torch.bool, device=device),
            topo=torch.tensor(dom_tr_tp, dtype=torch.float32, device=device),
            event_modality="dom",
        )["event_logit"]
        cal_logits = torch.cat([q_full_l, d_iso_l], dim=0)
        cal_labels = torch.cat([q_tr_y, torch.tensor(dom_tr_y, dtype=torch.float32, device=device)], dim=0)

    dom_temp, dom_bias = _fit_platt_on_train(model, "dom", cal_logits, cal_labels, fit_bias=True, min_temp=1.0)
    print(f"  [DOM Calibration (train-only, min_temp=1.0)] T={dom_temp} bias={dom_bias}", flush=True)

    # 6. Full evaluation & zero-drift verification
    v30e_after, raw_after = _evaluate_all(model, **eval_kwargs)
    max_non_dom_drift = max(float(np.max(np.abs(raw_after[k] - raw_before[k]))) for k in raw_before)

    gates = {
        "gate_s4_auc": bool(v30e_after["s4_oss_dom_13"]["roc_auc"] >= 0.9400),
        "gate_s4_tpr_deny": bool(v30e_after["s4_oss_dom_13"]["tpr_deny"] >= 0.8000),
        "gate_ood_clean_feat_deny_fp_le_0.15": bool(
            v30e_after["ood_substantive_clean_features"]["deny_fp_rate"] <= 0.1500
            and v30e_after["ood_substantive_clean_features"]["deny_fp_rate"] < v30d_before["ood_substantive_clean_features"]["deny_fp_rate"]
        ),
        "gate_s5_quad": bool(v30e_after["s5_quad_h1"]["quad_all4_auc"] >= 0.9850),
        "gate_s6_h2": bool(v30e_after["s6_forward_h2"]["quad_all4_safe_h2"] == "6/6"),
        "gate_zero_non_dom_drift": bool(max_non_dom_drift < 1e-6),
        "gate_macro6_plus_l1": bool(v30e_after["macro_6_plus_l1"] >= 0.9100),
    }
    n_pass = sum(1 for v in gates.values() if v)
    promoted = all(gates.values())
    run_id = uuid.uuid4().hex[:12]
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    report = {
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "seed": seed,
        "peak_vram_mib": peak_vram_mib,
        "paid_api_calls": 0,
        "base_checkpoint": str(BASE_V30D_CKPT.relative_to(REPO_ROOT)),
        "out_checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)) if promoted else None,
        "dom_trainable_params": dom_trainable,
        "calibration_dom": {"temperature": dom_temp, "bias": dom_bias, "min_temp": 1.0},
        "max_abs_non_dom_drift": max_non_dom_drift,
        "v30d_before": v30d_before,
        "v30e_after": v30e_after,
        "gates": gates,
        "gates_passed": f"{n_pass}/{len(gates)}",
        "promoted": promoted,
    }

    lock_path = OUT_CKPT.parent / ".v30e_publish.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
    tmp_ckpt = OUT_CKPT.parent / f".{OUT_CKPT.name}.{run_id}.tmp"
    try:
        os.write(lock_fd, run_id.encode("utf-8"))
        if promoted:
            model.save_checkpoint(
                tmp_ckpt,
                extra={
                    "run_id": run_id,
                    "base_checkpoint": str(BASE_V30D_CKPT.relative_to(REPO_ROOT)),
                    "variant": "v3.0e_dom_fp_fix",
                    "seed": seed,
                    "calibration_dom": {"temperature": dom_temp, "bias": dom_bias},
                    "gates": gates,
                    "max_abs_non_dom_drift": max_non_dom_drift,
                },
            )
            os.replace(tmp_ckpt, OUT_CKPT)
            print(f"[V3.0e] PROMOTED -> {OUT_CKPT.relative_to(REPO_ROOT)} ({n_pass}/{len(gates)} gates, run_id={run_id})", flush=True)
        else:
            print(f"[V3.0e] NOT PROMOTED ({n_pass}/{len(gates)}): {gates}", flush=True)
        _atomic_write_json(OUT_JSON, report)
    finally:
        if tmp_ckpt.exists():
            try:
                tmp_ckpt.unlink()
            except OSError:
                pass
        os.close(lock_fd)
        try:
            lock_path.unlink()
        except OSError:
            pass

    print(json.dumps({
        "gates_passed": report["gates_passed"],
        "promoted": promoted,
        "dom_cal": report["calibration_dom"],
        "max_abs_non_dom_drift": max_non_dom_drift,
        "before_s4": v30d_before["s4_oss_dom_13"],
        "after_s4": v30e_after["s4_oss_dom_13"],
        "before_ood_clean": v30d_before["ood_substantive_clean_features"],
        "after_ood_clean": v30e_after["ood_substantive_clean_features"],
        "before_fe_ref": v30d_before["fe_edit_6_reference_passing"],
        "after_fe_ref": v30e_after["fe_edit_6_reference_passing"],
        "macro_6_plus_l1_before": v30d_before["macro_6_plus_l1"],
        "macro_6_plus_l1_after": v30e_after["macro_6_plus_l1"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
