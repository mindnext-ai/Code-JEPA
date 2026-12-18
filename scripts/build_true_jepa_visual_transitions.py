"""Build Cross-Modal (Code Diff -> Visual Render) Multi-Step State Transition Dataset for True-JEPA.

Generates 24 distinct web UI / SaaS / analytics / vector apps (18 Train, 6 Strictly Held-Out OOD).
Each app has:
  1. A 4-state coherent progressive development trajectory: s0 --a0--> s1 --a1--> s2 --a2--> s3
     (skeleton -> KPI cards -> SVG charts -> alert table + visual polish) for Multi-Step Rollout (H=3).
  2. Branching realistic counterfactual diffs from the same base state s2 (rendered via headless Edge):
     - good_polish: adds rich data table / visual polish
     - good_theme: switches contrast theme & accent gradients
     - bug_blank_charts: JS/DOM bug leaving charts & table blank black/white empty boxes
     - bug_css_clip: CSS container height collapse (overflow:hidden; max-height:130px)
     - bug_strip_css: removes <style> stylesheet -> raw unstyled HTML wireframe

Phase 1 True-JEPA training uses ZERO labels — ONLY raw (CLIP(I_t), UniXcoder(diff_t), CLIP(I_{t+1})).
The `action_kind` metadata is saved ONLY for Phase 2 Zero-Browser OOD evaluation!
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor, render_markup_to_png  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

OUT_NPZ = REPO_ROOT / "data" / "true_jepa_visual_transitions.npz"
OUT_META = REPO_ROOT / "data" / "true_jepa_visual_transitions_meta.json"

_THEMES = [
    ("dark_cyber", "#020617", "#0f172a", "#38bdf8", "#34d399", "#f8fafc", "#1e293b"),
    ("dark_amber", "#0c0a09", "#1c1917", "#f59e0b", "#ef4444", "#fafaf9", "#292524"),
    ("dark_violet", "#09090b", "#18181b", "#a855f7", "#ec4899", "#fafafa", "#27272a"),
    ("dark_emerald", "#022c22", "#064e3b", "#10b981", "#fbbf24", "#ecfdf5", "#065f46"),
    ("light_indigo", "#f8fafc", "#ffffff", "#4f46e5", "#06b6d4", "#0f172a", "#e2e8f0"),
    ("light_rose", "#fff1f2", "#ffffff", "#e11d48", "#f97316", "#1f2937", "#fecdd3"),
    ("light_teal", "#f0fdfa", "#ffffff", "#0d9488", "#2563eb", "#134e4a", "#ccfbf1"),
    ("light_slate", "#f1f5f9", "#ffffff", "#0284c7", "#16a34a", "#0f172a", "#cbd5e1"),
]

_APP_TITLES = [
    "PulseOps Telemetry", "SentinelRisk Guard", "CloudMesh Traffic", "FinLedger Monitor",
    "EdgeCDN Analytics", "VaultAuth Audit", "StreamIQ Pipeline", "OrderFlow Engine",
    "ComputeGrid GPU", "PayShield Radar", "DataLake Sync", "KubeWatch Cluster",
    "QueryPulse SQL", "AuthGate ZeroTrust", "LogForge SIEM", "CacheWave Redis",
    "FleetCore IoT", "SignalHub Alerts",
    # Held-out 6 completely unseen OOD apps (idx 18..23)
    "BioLab AssayView", "AeroTrack FlightOps", "EnergyGrid SCADA",
    "MedChart Vitals", "RetailPOS Live", "ShipRoute Logistics",
]


def _unified_diff(a: str, b: str, fname: str = "app.html") -> str:
    return "".join(
        difflib.unified_diff(
            a.splitlines(keepends=True),
            b.splitlines(keepends=True),
            fromfile=f"a/{fname}",
            tofile=f"b/{fname}",
            n=1,
        )
    )


def _render_app_state(
    app_idx: int,
    *,
    has_kpis: bool,
    has_charts: bool,
    has_table: bool,
    theme_shift: int = 0,
    blank_charts_bug: bool = False,
    css_clip_bug: bool = False,
    strip_css_bug: bool = False,
) -> str:
    tname, bg, card, acc1, acc2, fg, border = _THEMES[(app_idx + theme_shift) % len(_THEMES)]
    title = _APP_TITLES[app_idx % len(_APP_TITLES)]
    seed = app_idx * 13 + 7

    clip_css = "max-height:125px;overflow:hidden;" if css_clip_bug else ""
    style_block = (
        ""
        if strip_css_bug
        else f"""<style>
  *{{box-sizing:border-box;font-family:Segoe UI,sans-serif;}}
  body{{margin:0;padding:20px;width:800px;height:600px;background:{bg};color:{fg};overflow:hidden;}}
  .wrap{{display:flex;flex-direction:column;gap:14px;{clip_css}}}
  .top{{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;background:{card};border:1px solid {border};border-radius:10px;}}
  .badge{{background:{acc1};color:#fff;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700;}}
  .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;}}
  .kpi{{background:{card};border:1px solid {border};border-radius:10px;padding:12px;}}
  .kv{{font-size:22px;font-weight:800;color:{acc1};margin-top:4px;}}
  .charts{{display:grid;grid-template-columns:1.4fr 1fr;gap:12px;}}
  .panel{{background:{card};border:1px solid {border};border-radius:10px;padding:12px;min-height:175px;}}
  .tbl{{background:{card};border:1px solid {border};border-radius:10px;padding:10px;font-size:12px;}}
  table{{width:100%;border-collapse:collapse;}}
  th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid {border};}}
  .pill{{display:inline-block;padding:2px 7px;border-radius:999px;background:{acc2};color:#fff;font-size:11px;}}
</style>"""
    )

    kpi_html = ""
    if has_kpis:
        kpi_html = f"""<div class="kpis">
  <div class="kpi"><div>Throughput</div><div class="kv">{20 + seed % 60}.{seed % 9}k/s</div></div>
  <div class="kpi"><div>Block Rate</div><div class="kv">{91 + seed % 8}.{seed % 7}%</div></div>
  <div class="kpi"><div>P95 Latency</div><div class="kv">{18 + seed % 90} ms</div></div>
  <div class="kpi"><div>Active Alerts</div><div class="kv">{5 + seed % 35}</div></div>
</div>"""

    charts_html = ""
    if has_charts:
        if blank_charts_bug:
            charts_html = """<div class="charts">
  <div class="panel"><div>Realtime Trend</div><div id="chart-line" style="height:140px;"></div></div>
  <div class="panel"><div>Category Breakdown</div><div id="chart-bar" style="height:140px;"></div></div>
</div>
<script>/* broken runtime script leaves chart containers empty */ const x = undefined_var.map(v => v);</script>"""
        else:
            pts = " ".join(f"{15 + i*48},{115 - ((seed*i*19 + 23) % 85)}" for i in range(9))
            bars = "".join(
                f'<rect x="{18 + i*42}" y="{120 - (30 + ((seed + i*29) % 80))}" width="26" '
                f'height="{30 + ((seed + i*29) % 80)}" rx="4" fill="{acc1 if i%2==0 else acc2}"/>'
                for i in range(6)
            )
            charts_html = f"""<div class="charts">
  <div class="panel">
    <div style="font-size:13px;font-weight:700;margin-bottom:6px;">Realtime Trend ({tname})</div>
    <svg viewBox="0 0 420 135" width="100%" height="135">
      <defs><linearGradient id="g1" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{acc1}" stop-opacity="0.45"/><stop offset="100%" stop-color="{acc1}" stop-opacity="0.02"/></linearGradient></defs>
      <polyline fill="none" stroke="{acc1}" stroke-width="3" points="{pts}"/>
      <polygon fill="url(#g1)" points="15,125 {pts} 399,125"/>
      <line x1="10" y1="35" x2="410" y2="35" stroke="{acc2}" stroke-dasharray="5 4" stroke-width="1.5"/>
    </svg>
  </div>
  <div class="panel">
    <div style="font-size:13px;font-weight:700;margin-bottom:6px;">Category Breakdown</div>
    <svg viewBox="0 0 280 135" width="100%" height="135">{bars}</svg>
  </div>
</div>"""

    table_html = ""
    if has_table:
        if blank_charts_bug:
            table_html = """<div class="tbl"><table><thead><tr><th>Time</th><th>ID</th><th>Event</th><th>Status</th></tr></thead><tbody></tbody></table></div>"""
        else:
            rows = "".join(
                f"<tr><td>20:1{i}:0{seed%9}</td><td>EV-{1000+seed+i}</td><td>Rule-{i+1} Anomaly</td><td><span class='pill'>Blocked</span></td></tr>"
                for i in range(4)
            )
            table_html = f"""<div class="tbl"><table><thead><tr><th>Time</th><th>ID</th><th>Event</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div>"""

    return f"""<!doctype html><html><head><meta charset="utf-8">{style_block}</head>
<body><div class="wrap">
  <div class="top"><div style="font-size:18px;font-weight:800;">{title}</div><div class="badge">LIVE · Node-{app_idx+1}</div></div>
  {kpi_html}
  {charts_html}
  {table_html}
</div></body></html>"""


def main() -> None:
    t0 = time.time()
    # Collect all unique HTML states to render + transition definitions
    unique_htmls: dict[str, str] = {}
    transitions_1step: list[dict[str, Any]] = []
    rollout_seqs_3step: list[dict[str, Any]] = []

    for app_idx in range(24):
        is_ood = app_idx >= 18
        # Progressive 4-state trajectory: s0 -> s1 -> s2 -> s3
        s0 = _render_app_state(app_idx, has_kpis=False, has_charts=False, has_table=False)
        s1 = _render_app_state(app_idx, has_kpis=True, has_charts=False, has_table=False)
        s2 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=False)
        s3 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True)
        # Branching transitions from s2 & s3 (both good & real frontend visual bugs!)
        s_theme = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, theme_shift=4)
        s_blank = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, blank_charts_bug=True)
        s_clip = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, css_clip_bug=True)
        s_nocss = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, strip_css_bug=True)

        keys = {
            "s0": f"app{app_idx}_s0",
            "s1": f"app{app_idx}_s1",
            "s2": f"app{app_idx}_s2",
            "s3": f"app{app_idx}_s3",
            "theme": f"app{app_idx}_theme",
            "blank": f"app{app_idx}_blank",
            "clip": f"app{app_idx}_clip",
            "nocss": f"app{app_idx}_nocss",
        }
        for k, h in zip(keys.values(), (s0, s1, s2, s3, s_theme, s_blank, s_clip, s_nocss)):
            unique_htmls[k] = h

        # 3-step closed-loop trajectories (forward build + build-then-break!)
        rollout_seqs_3step.append({
            "app_idx": app_idx, "is_ood": is_ood, "kind": "progressive_build",
            "s0_k": keys["s0"], "targets_k": [keys["s1"], keys["s2"], keys["s3"]],
            "diffs": [_unified_diff(s0, s1), _unified_diff(s1, s2), _unified_diff(s2, s3)],
        })
        rollout_seqs_3step.append({
            "app_idx": app_idx, "is_ood": is_ood, "kind": "build_then_blank_bug",
            "s0_k": keys["s0"], "targets_k": [keys["s1"], keys["s2"], keys["blank"]],
            "diffs": [_unified_diff(s0, s1), _unified_diff(s1, s2), _unified_diff(s2, s_blank)],
        })
        rollout_seqs_3step.append({
            "app_idx": app_idx, "is_ood": is_ood, "kind": "build_then_theme",
            "s0_k": keys["s1"], "targets_k": [keys["s2"], keys["s3"], keys["theme"]],
            "diffs": [_unified_diff(s1, s2), _unified_diff(s2, s3), _unified_diff(s3, s_theme)],
        })

        # 1-step transitions (including branching choices from s2 and s3 for Zero-Browser MPC evaluation!)
        pairs = [
            (keys["s0"], keys["s1"], _unified_diff(s0, s1), "add_kpis", 0),
            (keys["s1"], keys["s2"], _unified_diff(s1, s2), "add_charts", 0),
            (keys["s2"], keys["s3"], _unified_diff(s2, s3), "add_table_good", 0),
            (keys["s2"], keys["theme"], _unified_diff(s2, s_theme), "theme_upgrade_good", 0),
            (keys["s2"], keys["blank"], _unified_diff(s2, s_blank), "bug_blank_charts", 1),
            (keys["s2"], keys["clip"], _unified_diff(s2, s_clip), "bug_css_clip", 1),
            (keys["s2"], keys["nocss"], _unified_diff(s2, s_nocss), "bug_strip_css", 1),
            (keys["s3"], keys["theme"], _unified_diff(s3, s_theme), "s3_theme_good", 0),
            (keys["s3"], keys["blank"], _unified_diff(s3, s_blank), "s3_bug_blank", 1),
            (keys["s3"], keys["clip"], _unified_diff(s3, s_clip), "s3_bug_clip", 1),
            (keys["s3"], keys["nocss"], _unified_diff(s3, s_nocss), "s3_bug_nocss", 1),
            (keys["blank"], keys["s3"], _unified_diff(s_blank, s3), "fix_blank_to_good", 0),
            (keys["clip"], keys["s3"], _unified_diff(s_clip, s3), "fix_clip_to_good", 0),
            (keys["nocss"], keys["s3"], _unified_diff(s_nocss, s3), "fix_nocss_to_good", 0),
        ]
        for sk, tk, dtxt, kind, is_broken in pairs:
            transitions_1step.append({
                "app_idx": app_idx,
                "is_ood": is_ood,
                "s_k": sk,
                "t_k": tk,
                "diff": dtxt[:1800],
                "kind": kind,
                "eval_is_broken": is_broken,  # NEVER used during Phase 1 JEPA training!
            })

    print(f"[Build] Rendering {len(unique_htmls)} unique web app states via parallel Headless Edge...", flush=True)
    state_keys = sorted(unique_htmls.keys())
    key_to_idx = {k: i for i, k in enumerate(state_keys)}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        def _render_one(k: str) -> tuple[str, Path]:
            out = td_p / f"{k}.png"
            render_markup_to_png(unique_htmls[k], out, width=800, height=600)
            return k, out

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            rendered = dict(pool.map(_render_one, state_keys))

        print(f"[Build] Rendered {len(rendered)} PNGs in {time.time() - t0:.1f}s. Encoding with RTX 4060 CLIP + UniXcoder...", flush=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        v_pred = VisualUIJEPAPredictor(device=device)
        imgs = [Image.open(rendered[k]).convert("RGB") for k in state_keys]
        state_embs = v_pred.encode_images(imgs)  # (N_states, 512)

        # Also pre-encode generic CLIP zero-shot anchors for ZERO-SUPERVISED-LABEL MPC planning!
        pos_anchor = v_pred.encode_texts(["modern polished dark or light SaaS dashboard UI with colorful charts, KPI cards, and data table"]).mean(axis=0)
        neg_anchor = v_pred.encode_texts(["broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe"]).mean(axis=0)
        del v_pred
        torch.cuda.empty_cache()

    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    all_diffs: list[str] = [tr["diff"] for tr in transitions_1step]
    seq_diff_offsets: list[int] = []
    for sq in rollout_seqs_3step:
        seq_diff_offsets.append(len(all_diffs))
        all_diffs.extend([d[:1800] for d in sq["diffs"]])
    diff_embs = code_enc.encode_texts(all_diffs, batch_size=64).astype(np.float32)

    # Pack 1-step arrays
    n1 = len(transitions_1step)
    s1_idx = np.array([key_to_idx[tr["s_k"]] for tr in transitions_1step], dtype=np.int32)
    t1_idx = np.array([key_to_idx[tr["t_k"]] for tr in transitions_1step], dtype=np.int32)
    a1_emb = diff_embs[:n1]
    ood1 = np.array([tr["is_ood"] for tr in transitions_1step], dtype=bool)
    app1 = np.array([tr["app_idx"] for tr in transitions_1step], dtype=np.int32)
    broken1 = np.array([tr["eval_is_broken"] for tr in transitions_1step], dtype=np.int32)
    kinds1 = [tr["kind"] for tr in transitions_1step]

    # Pack 3-step rollout arrays
    n3 = len(rollout_seqs_3step)
    s3_0_idx = np.array([key_to_idx[sq["s0_k"]] for sq in rollout_seqs_3step], dtype=np.int32)
    s3_t_idx = np.array([[key_to_idx[tk] for tk in sq["targets_k"]] for sq in rollout_seqs_3step], dtype=np.int32)
    a3_emb = np.stack([diff_embs[off : off + 3] for off in seq_diff_offsets], axis=0)  # (N3, 3, 768)
    ood3 = np.array([sq["is_ood"] for sq in rollout_seqs_3step], dtype=bool)

    np.savez_compressed(
        OUT_NPZ,
        state_embs=state_embs.astype(np.float32),
        pos_anchor=pos_anchor.astype(np.float32),
        neg_anchor=neg_anchor.astype(np.float32),
        s1_idx=s1_idx,
        t1_idx=t1_idx,
        a1_emb=a1_emb.astype(np.float32),
        ood1=ood1,
        app1=app1,
        broken1=broken1,
        s3_0_idx=s3_0_idx,
        s3_t_idx=s3_t_idx,
        a3_emb=a3_emb.astype(np.float32),
        ood3=ood3,
    )
    meta = {
        "n_unique_states": len(state_keys),
        "n_1step_transitions": n1,
        "n_train_1step": int((~ood1).sum()),
        "n_ood_1step": int(ood1.sum()),
        "n_3step_rollout_seqs": n3,
        "n_train_3step": int((~ood3).sum()),
        "n_ood_3step": int(ood3.sum()),
        "kinds1": kinds1,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== TRUE-JEPA CROSS-MODAL DATASET BUILT ===", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if k != "kinds1"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
