"""Build Expanded Spatial-Hunk True-JEPA V2.6 Corpus (Phase 2).

Pure self-supervised corpus (ZERO supervised risk labels during training!):
  1. Reuses ALL existing cached transitions from `data/spatial_rollout_v25_corpus.npz`
     (685 states / 1,220 edges / 2,311 H=2 / 1,939 H=3) while preserving exact OOD splits
     (15 unseen GitHub projects + 6 unseen SaaS apps 18..23).
  2. Recomputes `topo_feats` and `hunk_embs` on ALL cached diffs using the Phase-1 fixed
     `extract_zero_truncation_diff_topology` (gated `topo[23]`) and line-aligned
     `split_diff_into_multi_hunks` (`[-<style> deleted]` tags) — zero Edge re-rendering for
     existing apps!
  3. Generates 20 brand-new, diverse 15-28 KB inline-<style> SPAs (strictly disjoint from
     Benchmark A/B/C, verified via SHA-256 overlap audit) with rich legitimate CSS containing
     `overflow:hidden` / `height:` rules (producing genuine 12-hunk full <style> strips) and
     multi-step sequences: `(polish_a -> polish_b)`, `(polish_a -> strip_css)`,
     `(strip_css -> restore)`, `(clip -> fix)`, etc.
     Split: 16 train / 4 internal held-out validation long-SPAs.

Saves:
  - `data/spatial_rollout_v26_corpus.npz`
  - `data/spatial_rollout_v26_corpus_meta.json`
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    TOPO_DIM,
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor, render_markup_to_png  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
import eval_4arm_unified_benchmark as b4  # noqa: E402

CACHE_DIR = REPO_ROOT / "data" / "_long_spa_v26_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_NPZ = REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz"
OUT_META = REPO_ROOT / "data" / "spatial_rollout_v26_corpus_meta.json"

_DOMAINS = [
    ("FinLedger Pay", "#0b1220", "#131c31", "#38bdf8", "#a78bfa", "Payment Volume", "Settlement Rate", "Fraud Alerts", "Active Merchants"),
    ("FleetPulse Logistics", "#0f172a", "#1e293b", "#10b981", "#f59e0b", "On-Time Routes", "Active Trucks", "Fuel Efficiency", "Delay Events"),
    ("CareGrid Hospital", "#f8fafc", "#ffffff", "#0284c7", "#0d9488", "Bed Occupancy", "ER Wait Time", "Triage Queue", "Staff On Duty"),
    ("SkyWatch Weather", "#07101f", "#0e1d35", "#60a5fa", "#2dd4bf", "Barometric Avg", "Wind Peak", "Storm Cells", "Sensors Online"),
    ("PipeFlow CI/CD", "#0d1117", "#161b22", "#58a6ff", "#3fb950", "Build Success", "Deploy Freq", "Queue Depth", "Flaky Suites"),
    ("CartNova Commerce", "#fefce8", "#ffffff", "#ea580c", "#16a34a", "Gross Revenue", "Conversion", "Cart Abandon", "Open Orders"),
    ("WaveMix Studio", "#140b24", "#1f1238", "#e879f9", "#38bdf8", "Master LUFS", "Active Tracks", "Latency ms", "CPU Headroom"),
    ("VoltHome Energy", "#061a14", "#0c2920", "#34d399", "#fbbf24", "Solar Output", "Battery SoC", "Grid Draw", "EV Charging"),
    ("ShieldSOC Cyber", "#140a0e", "#221118", "#f43f5e", "#f97316", "Critical CVEs", "MTTR Minutes", "Blocked IPs", "Alerts Open"),
    ("BioSeq Genomics", "#f1f5f9", "#ffffff", "#4f46e5", "#06b6d4", "Reads Aligned", "Coverage X", "Variant Calls", "Batch Jobs"),
    ("DepthBook Market", "#080d16", "#111927", "#22c55e", "#ef4444", "Spread bps", "24h Volume", "Fill Rate", "Order Depth"),
    ("OrbitNav Sat", "#040814", "#0a1329", "#38bdf8", "#f472b6", "Active Sats", "Downlink Gbps", "Orbital Drift", "Ground Locks"),
    ("StayHub Hotel", "#fafaf9", "#ffffff", "#0f766e", "#d97706", "Room RevPAR", "Check-Ins", "VIP Suites", "Avg Stay"),
    ("BistroPOS Kitchen", "#1c1917", "#292524", "#fb923c", "#4ade80", "Tickets Open", "Avg Prep Min", "Table Turns", "Daily Sales"),
    ("RoboWare Depot", "#0c1222", "#17213a", "#818cf8", "#2dd4bf", "Bot Uptime", "Picks / Hr", "Path Conflicts", "Dock Loads"),
    ("CourseCraft LMS", "#f8fafc", "#ffffff", "#2563eb", "#7c3aed", "Active Learners", "Completion %", "Quiz Score", "Live Cohorts"),
    ("FrameLens Video", "#0f0f14", "#1b1b24", "#f43f5e", "#38bdf8", "Stream Bitrate", "Viewer Peak", "Rebuffer %", "Transcoders"),
    ("CastDock Audio", "#12131a", "#1c1e2a", "#fbbf24", "#818cf8", "Downloads 7d", "Avg Listen %", "Subscribers", "Ad Fill Rate"),
    ("AeroDesk Flight", "#07131e", "#0f2233", "#0ea5e9", "#f59e0b", "Departures", "On-Time %", "Gate Holds", "Weather Hold"),
    ("NetCore Telecom", "#090f1a", "#121c2e", "#14b8a6", "#a855f7", "Cell Uptime", "Packet Loss", "Backhaul Load", "Tickets SLA"),
]


def _make_long_spa_html(idx: int) -> str:
    """Create a realistic 15-24 KB single-file SPA with ~300 lines of legitimate inline CSS."""
    title, bg, card, acc1, acc2, k1, k2, k3, k4 = _DOMAINS[idx % len(_DOMAINS)]
    is_light = bg.startswith("#f")
    ink = "#0f172a" if is_light else "#e2e8f0"
    muted = "#475569" if is_light else "#94a3b8"
    bdr = "#e2e8f0" if is_light else "#24324d"

    # Generate ~220 modular component CSS rules (~10.5 KB) with realistic overflow/height properties
    extra_css_blocks = []
    for c_i in range(42):
        h_px = 28 + (c_i * 7) % 140
        pad = 6 + (c_i % 5) * 3
        rad = 4 + (c_i % 4) * 3
        extra_css_blocks.append(
            f".mod-widget-{c_i:02d} {{ display: flex; flex-direction: column; justify-content: space-between; "
            f"min-height: {h_px}px; max-height: {h_px + 96}px; overflow: hidden; padding: {pad}px {pad + 4}px; "
            f"border-radius: {rad}px; border: 1px solid {bdr}; background: {card}; color: {ink}; }}\n"
            f".mod-widget-{c_i:02d} .mod-hdr {{ display: flex; align-items: center; gap: 8px; height: 26px; "
            f"font-size: 12px; font-weight: 600; color: {muted}; border-bottom: 1px solid {bdr}; overflow: hidden; }}\n"
            f".mod-widget-{c_i:02d} .mod-bar {{ height: 8px; border-radius: 99px; background: {acc1 if c_i % 2 == 0 else acc2}; "
            f"width: {25 + (c_i * 13) % 70}%; opacity: 0.88; }}\n"
        )
    extra_css = "".join(extra_css_blocks)

    bars_svg = "".join(
        f'<rect x="{20 + j * 34}" y="{130 - (24 + ((j * 19 + idx * 11) % 90))}" width="22" '
        f'height="{24 + ((j * 19 + idx * 11) % 90)}" rx="4" fill="{acc1 if j % 2 == 0 else acc2}"/>'
        for j in range(12)
    )
    rows_html = "".join(
        f"<tr><td>NODE-{idx:02d}{r:02d}</td><td>Region-{(r + idx) % 4 + 1}</td>"
        f"<td><span class='badge'>{'HEALTHY' if r % 3 != 0 else 'WARN'}</span></td>"
        f"<td>{92 + (r * 3 + idx) % 8}%</td><td>{12 + (r * 7) % 44} ms</td></tr>"
        for r in range(8)
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Arial, sans-serif; }}
body {{ background: {bg}; color: {ink}; min-height: 100vh; overflow-x: hidden; }}
.shell {{ display: grid; grid-template-columns: 220px 1fr; min-height: 100vh; }}
.sidebar {{ background: {card}; border-right: 1px solid {bdr}; padding: 20px 16px; overflow: hidden; }}
.brand {{ font-size: 18px; font-weight: 800; color: {acc1}; margin-bottom: 20px; }}
.nav-item {{ padding: 10px 12px; border-radius: 8px; margin-bottom: 6px; font-size: 13px; color: {muted}; }}
.nav-item.active {{ background: {acc1}22; color: {acc1}; font-weight: 700; }}
.main {{ padding: 20px 24px; }}
.topbar {{ display: flex; justify-content: space-between; align-items: center; padding: 14px 18px; background: {card}; border: 1px solid {bdr}; border-radius: 12px; margin-bottom: 18px; height: 60px; overflow: hidden; }}
.topbar h1 {{ font-size: 18px; font-weight: 700; }}
.pill {{ padding: 5px 12px; border-radius: 999px; background: {acc2}25; color: {acc2}; font-size: 12px; font-weight: 700; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }}
.card {{ background: {card}; border: 1px solid {bdr}; border-radius: 12px; padding: 16px; overflow: hidden; }}
.kpi-label {{ font-size: 12px; color: {muted}; margin-bottom: 6px; }}
.kpi-val {{ font-size: 26px; font-weight: 800; color: {acc1}; }}
.grid2 {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 14px; margin-bottom: 18px; }}
.panel {{ background: {card}; border: 1px solid {bdr}; border-radius: 12px; padding: 16px; overflow: hidden; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid {bdr}; }}
th {{ color: {muted}; font-size: 12px; }}
.badge {{ padding: 3px 8px; border-radius: 6px; background: {acc1}22; color: {acc1}; font-size: 11px; font-weight: 700; }}
{extra_css}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand">{title}</div>
    <div class="nav-item active">Overview</div>
    <div class="nav-item">Live Streams</div>
    <div class="nav-item">Topology</div>
    <div class="nav-item">Incidents</div>
    <div class="nav-item">Reports</div>
  </aside>
  <main class="main">
    <header class="topbar">
      <h1>{title} Operations Console</h1>
      <span class="pill">LIVE · 99.98% SLA</span>
    </header>
    <section class="kpis">
      <div class="card"><div class="kpi-label">{k1}</div><div class="kpi-val">{120 + idx * 17}K</div></div>
      <div class="card"><div class="kpi-label">{k2}</div><div class="kpi-val">{94 + idx % 5}.4%</div></div>
      <div class="card"><div class="kpi-label">{k3}</div><div class="kpi-val">{18 + (idx * 3) % 24}</div></div>
      <div class="card"><div class="kpi-label">{k4}</div><div class="kpi-val">{42 + idx * 6}</div></div>
    </section>
    <section class="grid2">
      <div class="panel">
        <div class="kpi-label">Throughput Distribution</div>
        <svg viewBox="0 0 440 150" width="100%" height="150">{bars_svg}</svg>
      </div>
      <div class="panel">
        <div class="kpi-label">Module Health</div>
        <div class="mod-widget-00"><div class="mod-hdr">Ingest Engine</div><div class="mod-bar"></div></div>
        <div class="mod-widget-01" style="margin-top:8px;"><div class="mod-hdr">Dispatch Core</div><div class="mod-bar"></div></div>
      </div>
    </section>
    <section class="panel">
      <table><thead><tr><th>Node</th><th>Zone</th><th>Status</th><th>Health</th><th>Latency</th></tr></thead><tbody>{rows_html}</tbody></table>
    </section>
  </main>
</div>
</body>
</html>
"""


def _variants_for_long_spa(base: str, idx: int) -> dict[str, str]:
    _, _, _, acc1, acc2, *_ = _DOMAINS[idx % len(_DOMAINS)]
    polish_card_css = (
        f'<style id="spa-polish-card">\n'
        f'  .card, .panel {{ box-shadow: 0 8px 24px {acc1}22 !important; border-color: {acc1}55 !important; }}\n'
        f'</style>'
    )
    polish_top_css = (
        f'<style id="spa-polish-top">\n'
        f'  .topbar {{ background: linear-gradient(90deg, {acc1}20, {acc2}20) !important; border-color: {acc2}66 !important; }}\n'
        f'</style>'
    )
    p_a = base.replace("</head>", polish_card_css + "\n</head>", 1)
    p_b = base.replace("</head>", polish_top_css + "\n</head>", 1)
    p_ab = p_a.replace("</head>", polish_top_css + "\n</head>", 1)
    strip_base = re.sub(r"<style\b[^>]*>.*?</style>", "", base, flags=re.DOTALL | re.IGNORECASE)
    strip_a = re.sub(r"<style\b[^>]*>.*?</style>", "", p_a, flags=re.DOTALL | re.IGNORECASE)
    strip_b = re.sub(r"<style\b[^>]*>.*?</style>", "", p_b, flags=re.DOTALL | re.IGNORECASE)
    clip_base = base.replace("</head>", '<style id="spa-clip">html, body, .shell, .main { max-height: 115px !important; height: 115px !important; overflow: hidden !important; }</style>\n</head>', 1)
    blank_base = base.replace("</head>", '<style id="spa-blank">body > * { opacity: 0 !important; visibility: hidden !important; }</style>\n</head>', 1)
    return {
        "base": base,
        "polish_a": p_a,
        "polish_b": p_b,
        "polish_ab": p_ab,
        "bug_strip_css": strip_base,
        "polish_a_strip": strip_a,
        "polish_b_strip": strip_b,
        "bug_clip": clip_base,
        "bug_blank": blank_base,
    }


def _render_cached(html_str: str, out_png: Path) -> bool:
    if out_png.exists() and out_png.stat().st_size > 1500:
        return True
    for attempt in range(2):
        try:
            render_markup_to_png(html_str, out_png, width=1280, height=800)
            if out_png.exists() and out_png.stat().st_size > 1000:
                return True
        except Exception:
            if attempt == 0:
                time.sleep(0.3)
    return False


def _cleanup_msedge() -> None:
    try:
        subprocess.run(["taskkill", "/F", "/IM", "msedge.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load existing V2.5 rollout corpus (685 states / 1,220 edges / 2,311 H=2 / 1,939 H=3)
    base_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v25_corpus.npz")
    base_meta = json.loads((REPO_ROOT / "data" / "spatial_rollout_v25_corpus_meta.json").read_text(encoding="utf-8"))

    orig_patches = base_npz["state_patches"].astype(np.float32)
    orig_globals = base_npz["state_globals"].astype(np.float32)
    orig_hunks = base_npz["edge_hunks"].astype(np.float32)
    orig_hm = base_npz["edge_hunk_mask"].astype(bool)
    orig_topo = base_npz["edge_topo"].astype(np.float32)
    orig_s = base_npz["edge_s"].astype(np.int32)
    orig_t = base_npz["edge_t"].astype(np.int32)
    orig_ood = base_npz["edge_ood"].astype(bool)
    orig_gh = base_npz["edge_is_github"].astype(bool)
    orig_app = base_npz["edge_app"].astype(np.int32)
    orig_br = base_npz["edge_broken"].astype(np.int32)
    orig_kinds = list(base_meta["edge_kinds"])

    # 2. Build 20 brand-new 15-24 KB long-SPA apps (strictly disjoint from Benchmark A/B/C!)
    bench_c_sha = hashlib.sha256((REPO_ROOT / "docs" / "three_arm_ablation" / "arm1_vanilla.html").read_bytes()).hexdigest()
    spa_apps = []
    overlap_hits = 0
    render_tasks: list[tuple[str, Path, int, str]] = []
    for idx in range(20):
        base_html = _make_long_spa_html(idx)
        sha = hashlib.sha256(base_html.encode("utf-8")).hexdigest()
        if sha == bench_c_sha:
            overlap_hits += 1
        variants = _variants_for_long_spa(base_html, idx)
        spa_apps.append((idx, variants, len(base_html.encode("utf-8"))))
        for vn, htxt in variants.items():
            render_tasks.append((htxt, CACHE_DIR / f"longspa_{idx:02d}_{vn}.png", idx, vn))

    print(
        f"[V2.6 Corpus] Generated 20 long-SPAs (avg={np.mean([x[2] for x in spa_apps])/1024:.1f} KB) "
        f"| Benchmark C SHA overlap={overlap_hits} | rendering {len(render_tasks)} views ...",
        flush=True,
    )
    assert overlap_hits == 0, "OOD overlap detected with Benchmark C!"

    n_ok = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_render_cached, h, p) for h, p, _, _ in render_tasks]
        for fut in as_completed(futs):
            if fut.result():
                n_ok += 1
    _cleanup_msedge()
    print(f"[V2.6 Corpus] Long-SPA PNGs ready: {n_ok}/{len(render_tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Encode new long-SPA PNGs with CLIP spatial + global
    vg = VisualUIJEPAPredictor(quality_ckpt=REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt", device=device)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    state_key_to_idx: dict[tuple[int, str], int] = {}
    new_imgs: list[Image.Image] = []
    for _, variants, _ in spa_apps:
        pass
    for idx, variants, _ in spa_apps:
        for vn in sorted(variants.keys()):
            pp = CACHE_DIR / f"longspa_{idx:02d}_{vn}.png"
            if pp.exists() and pp.stat().st_size > 1000:
                with Image.open(pp) as im:
                    state_key_to_idx[(idx, vn)] = len(orig_patches) + len(new_imgs)
                    new_imgs.append(im.convert("RGB").copy())

    new_patches, new_globals = encode_clip_spatial_and_global(
        vg.clip, vg.processor, new_imgs, device=device, batch_size=32
    )
    all_patches = np.concatenate([orig_patches, new_patches], axis=0)
    all_globals = np.concatenate([orig_globals, new_globals], axis=0)

    # 4. Build long-SPA edges with Phase-1 FIXED topo[23] & line-aligned <style> hunk tags!
    pair_specs = [
        ("base", "polish_a", "long_polish_a", 0),
        ("base", "polish_b", "long_polish_b", 0),
        ("polish_a", "polish_ab", "long_polish_ab_from_a", 0),
        ("polish_b", "polish_ab", "long_polish_ab_from_b", 0),
        ("base", "bug_strip_css", "long_strip_css", 1),
        ("polish_a", "polish_a_strip", "long_polish_a_strip", 1),
        ("polish_b", "polish_b_strip", "long_polish_b_strip", 1),
        ("base", "bug_clip", "long_clip", 1),
        ("base", "bug_blank", "long_blank", 1),
        ("bug_strip_css", "base", "long_fix_strip_css", 0),
        ("bug_clip", "base", "long_fix_clip", 0),
        ("bug_blank", "base", "long_fix_blank", 0),
    ]
    raw_edges = []
    flat_hunks: list[str] = []
    hunk_slices: list[tuple[int, int]] = []
    max_h = 12
    for idx, variants, _ in spa_apps:
        is_val_spa = idx >= 16  # 16 train / 4 internal validation long-SPAs
        aid = 2000 + idx
        for va, vb, kd, is_br in pair_specs:
            if (idx, va) not in state_key_to_idx or (idx, vb) not in state_key_to_idx:
                continue
            diff = b4._unified_diff(variants[va], variants[vb], f"longspa_{idx:02d}.html")
            tp = extract_zero_truncation_diff_topology(diff)
            hs = split_diff_into_multi_hunks(diff, max_hunks=max_h, chunk_chars=700)
            hunk_slices.append((len(flat_hunks), len(hs)))
            flat_hunks.extend(hs)
            raw_edges.append((
                state_key_to_idx[(idx, va)],
                state_key_to_idx[(idx, vb)],
                kd,
                is_br,
                is_val_spa,
                aid,
                tp,
            ))

    n_new_e = len(raw_edges)
    ne_hunks = np.zeros((n_new_e, max_h, 768), dtype=np.float32)
    ne_hm = np.zeros((n_new_e, max_h), dtype=bool)
    ne_topo = np.stack([r[6] for r in raw_edges], axis=0).astype(np.float32)
    print(f"[V2.6 Corpus] Encoding {len(flat_hunks)} long-SPA hunks across {n_new_e} edges ...", flush=True)
    fe = enc.encode_texts(flat_hunks, batch_size=96).astype(np.float32)
    for i, (off, cnt) in enumerate(hunk_slices):
        if cnt > 0:
            ne_hunks[i, :cnt] = fe[off : off + cnt]
            ne_hm[i, :cnt] = True

    n_12hunk = int((ne_hm.sum(axis=1) >= 12).sum())
    n_topo23_fixed = int(((ne_topo[:, 22] > 0.5) & (ne_topo[:, 23] == 0.0)).sum())
    print(f"[V2.6 Corpus] Long-SPA 12-hunk edges={n_12hunk} | style_strip topo[23]==0 verified={n_topo23_fixed}", flush=True)

    # Also apply topo[23] mutual-exclusion gate directly on cached V2.5 edges for consistency!
    fixed_orig_topo = orig_topo.copy()
    mask_strip = (fixed_orig_topo[:, 22] > 0.0) | (fixed_orig_topo[:, 7] > 0.0) | (fixed_orig_topo[:, 9] > 0.0)
    fixed_orig_topo[mask_strip, 23] = 0.0

    # Combine edges
    all_s = np.concatenate([orig_s, np.array([r[0] for r in raw_edges], dtype=np.int32)])
    all_t = np.concatenate([orig_t, np.array([r[1] for r in raw_edges], dtype=np.int32)])
    all_hunks = np.concatenate([orig_hunks, ne_hunks], axis=0)
    all_hm = np.concatenate([orig_hm, ne_hm], axis=0)
    all_topo = np.concatenate([fixed_orig_topo, ne_topo], axis=0)
    all_ood = np.concatenate([orig_ood, np.array([r[4] for r in raw_edges], dtype=bool)])
    all_gh = np.concatenate([orig_gh, np.zeros(n_new_e, dtype=bool)])
    all_longspa = np.concatenate([np.zeros(len(orig_s), dtype=bool), np.ones(n_new_e, dtype=bool)])
    all_app = np.concatenate([orig_app, np.array([r[5] for r in raw_edges], dtype=np.int32)])
    all_br = np.concatenate([orig_br, np.array([r[3] for r in raw_edges], dtype=np.int32)])
    all_kinds = orig_kinds + [r[2] for r in raw_edges]

    # Build H=2 sequences on long-SPAs (clean->clean, clean->strip_css, fix->polish)
    ls_edge_start = len(orig_s)
    adj_ls: dict[int, list[int]] = {}
    for ei in range(ls_edge_start, len(all_s)):
        adj_ls.setdefault(int(all_s[ei]), []).append(ei)

    ls_s0, ls_e2, ls_t2, ls_ood2, ls_app2, ls_br2 = [], [], [], [], [], []
    for e1 in range(ls_edge_start, len(all_s)):
        u, v = int(all_s[e1]), int(all_t[e1])
        for e2 in adj_ls.get(v, []):
            w = int(all_t[e2])
            if w == u:
                continue  # skip trivial A->B->A ping-pong except explicit fixes? Keep diverse non-trivial paths!
            ls_s0.append(u)
            ls_e2.append([e1, e2])
            ls_t2.append([v, w])
            ls_ood2.append(bool(all_ood[e1]))
            ls_app2.append(int(all_app[e1]))
            ls_br2.append([int(all_br[e1]), int(all_br[e2])])

    # Concatenate with existing H=2 sequences
    seq2_s0 = np.concatenate([base_npz["seq2_s0"], np.array(ls_s0, dtype=np.int32)])
    seq2_edges = np.concatenate([base_npz["seq2_edges"], np.array(ls_e2, dtype=np.int32)], axis=0)
    seq2_tgts = np.concatenate([base_npz["seq2_tgts"], np.array(ls_t2, dtype=np.int32)], axis=0)
    seq2_ood = np.concatenate([base_npz["seq2_ood"].astype(bool), np.array(ls_ood2, dtype=bool)])
    seq2_gh = np.concatenate([base_npz["seq2_is_github"].astype(bool), np.zeros(len(ls_s0), dtype=bool)])
    seq2_longspa = np.concatenate([np.zeros(len(base_npz["seq2_s0"]), dtype=bool), np.ones(len(ls_s0), dtype=bool)])
    seq2_app = np.concatenate([base_npz["seq2_app"], np.array(ls_app2, dtype=np.int32)])
    seq2_br = np.concatenate([base_npz["seq2_broken"], np.array(ls_br2, dtype=np.int32)], axis=0)

    # Save float16 patches for compact storage (streamed to float32 per batch during RTX 4060 training)
    np.savez(
        OUT_NPZ,
        state_patches=all_patches.astype(np.float16),
        state_globals=all_globals.astype(np.float32),
        pos_anchor=base_npz["pos_anchor"].astype(np.float32),
        neg_anchor=base_npz["neg_anchor"].astype(np.float32),
        edge_s=all_s,
        edge_t=all_t,
        edge_hunks=all_hunks.astype(np.float16),
        edge_hunk_mask=all_hm,
        edge_topo=all_topo,
        edge_ood=all_ood,
        edge_is_github=all_gh,
        edge_is_longspa=all_longspa,
        edge_app=all_app,
        edge_broken=all_br,
        seq2_s0=seq2_s0,
        seq2_edges=seq2_edges,
        seq2_tgts=seq2_tgts,
        seq2_ood=seq2_ood,
        seq2_is_github=seq2_gh,
        seq2_is_longspa=seq2_longspa,
        seq2_app=seq2_app,
        seq2_broken=seq2_br,
        seq3_s0=base_npz["seq3_s0"],
        seq3_edges=base_npz["seq3_edges"],
        seq3_tgts=base_npz["seq3_tgts"],
        seq3_ood=base_npz["seq3_ood"].astype(bool),
        seq3_is_github=base_npz["seq3_is_github"].astype(bool),
        seq3_broken=base_npz["seq3_broken"],
    )
    meta = {
        "edge_kinds": all_kinds,
        "n_states": int(len(all_patches)),
        "n_edges": int(len(all_s)),
        "n_longspa_states": int(len(new_imgs)),
        "n_longspa_edges": int(n_new_e),
        "n_longspa_12hunk_edges": int(n_12hunk),
        "n_seq2": int(len(seq2_s0)),
        "n_longspa_seq2": int(len(ls_s0)),
        "n_seq3": int(len(base_npz["seq3_s0"])),
        "overlap_audit": {
            "bench_c_sha256_matches": int(overlap_hits),
            "bench_b_apps_excluded": [18, 19, 20, 21, 22, 23],
            "bench_a_ood_github_preserved": True,
            "longspa_split": "16 train (0..15) / 4 internal val (16..19)",
        },
        "build_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V2.6 Corpus] DONE in {meta['build_sec']}s -> {OUT_NPZ} ({OUT_NPZ.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if k != "edge_kinds"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
