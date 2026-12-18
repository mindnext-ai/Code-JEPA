"""Train Spatial-Hunk True-JEPA V2.5 (Closed-Loop Multi-Step Rollout) & Benchmark V2 vs V2.5 + MPC.

100% Pure Self-Supervised (ZERO risk/bug labels in training loss, ZERO browser renders during eval):
  - Warm-starts from `data/spatial_true_jepa_v2.pt` (keeps V2 compatibility, exact same weight schema).
  - Jointly trains on 1-step edges + 2-step & 3-step closed-loop trajectories (`z_0 -> z_hat_1 -> z_hat_2 -> z_hat_3`,
    never peeking at ground-truth intermediate states!).
  - Evaluates 3 hard tests:
      1. Closed-loop prediction accuracy (`k=1, 2, 3`) on strictly unseen GitHub + SaaS OOD apps:
         V2 (no rollout training) vs V2.5 (rollout-trained).
      2. Multi-step `SpatialLatentMPCPlanner.plan_beam` vs 1-step Greedy (including trap avoidance &
         2-step `[fix -> polish]` combo planning from broken states), measuring `ms/plan` on RTX 4060.
      3. Single-step non-regression check on V2's exact 168-transition GitHub OOD & 29 KB GPU Console.
"""

from __future__ import annotations

import difflib
import html as html_mod
import json
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(r"C:\Users\lenovo\.gemini\antigravity\brain\0b574a09-2795-4414-9c2c-8906c272bd4c")
OUT_DIR = REPO_ROOT / "docs" / "three_arm_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    SpatialHunkJEPAConfig,
    SpatialHunkTrueJEPAV2,
    SpatialLatentMPCPlanner,
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

CORPUS_NPZ = REPO_ROOT / "data" / "spatial_rollout_v25_corpus.npz"
CORPUS_META = REPO_ROOT / "data" / "spatial_rollout_v25_corpus_meta.json"
V2_CKPT = REPO_ROOT / "data" / "spatial_true_jepa_v2.pt"
V25_CKPT = REPO_ROOT / "data" / "spatial_true_jepa_v25.pt"
REPORT_OUT = REPO_ROOT / "data" / "last_spatial_rollout_v25.json"

GOAL_EN = "modern dark theme AI GPU cluster monitoring dashboard UI with KPI cards, dual-line chart, bar chart, and job queue table"
DEFECT_EN = "broken blank empty dashboard screen, severely clipped cut off layout, overlapping CSS chaos, or raw unstyled plain white HTML wireframe"


def _retrieval_stats(s_hat: np.ndarray, t_indices: np.ndarray, gallery_all: np.ndarray) -> dict[str, float]:
    uniq_t = sorted(set(int(x) for x in t_indices))
    u_map = {ti: j for j, ti in enumerate(uniq_t)}
    gallery = gallery_all[uniq_t]
    sims = s_hat @ gallery.T
    r3 = mrr = 0.0
    for row_i, ti in enumerate(t_indices):
        col = u_map[int(ti)]
        rank = int(np.where(np.argsort(-sims[row_i]) == col)[0][0]) + 1
        r3 += float(rank <= 3)
        mrr += 1.0 / rank
    n = max(1, len(t_indices))
    return {"r3": round(r3 / n, 4), "mrr": round(mrr / n, 4)}


@torch.no_grad()
def _eval_rollout_suite(
    model: SpatialHunkTrueJEPAV2,
    state_patches: torch.Tensor,
    state_globals: torch.Tensor,
    edge_hunks: torch.Tensor,
    edge_hm: torch.Tensor,
    edge_topo: torch.Tensor,
    pos_a: np.ndarray,
    neg_a: np.ndarray,
    seq_s0: np.ndarray,
    seq_edges: np.ndarray,
    seq_tgts: np.ndarray,
    seq_broken: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    if len(seq_s0) == 0:
        return {}
    H = int(seq_edges.shape[1])
    s_preds_parts: list[np.ndarray] = []
    for st in range(0, len(seq_s0), 64):
        ed = st + 64
        p0 = state_patches[seq_s0[st:ed]].to(device)
        s0 = state_globals[seq_s0[st:ed]].to(device)
        eids = seq_edges[st:ed]  # (b, H)
        hk = edge_hunks[eids].to(device)
        hm = edge_hm[eids].to(device)
        tp = edge_topo[eids].to(device)
        out = model.rollout_latent(p0, s0, hk, hm, tp)
        s_preds_parts.append(out["s_preds"].cpu().numpy())
    s_preds = np.concatenate(s_preds_parts, axis=0)  # (N, H, 512)
    globals_np = state_globals.numpy()

    per_step: dict[str, Any] = {"n_seqs": int(len(seq_s0))}
    for k in range(H):
        sh = s_preds[:, k, :]
        st_true = globals_np[seq_tgts[:, k]]
        cos = float((sh * st_true).sum(axis=-1).mean())
        en = (sh @ neg_a) - (sh @ pos_a)
        br = seq_broken[:, k]
        auc = float(roc_auc_score(br, en)) if len(set(br.tolist())) > 1 else None
        ret = _retrieval_stats(sh, seq_tgts[:, k], globals_np)
        per_step[f"k{k+1}"] = {
            "next_cos": round(cos, 4),
            "bug_auc": round(auc, 4) if auc is not None else None,
            "r3": ret["r3"],
            "mrr": ret["mrr"],
        }
    return per_step


def _eval_mpc_vs_greedy(
    model: SpatialHunkTrueJEPAV2,
    state_patches: np.ndarray,
    state_globals: np.ndarray,
    edge_s: np.ndarray,
    edge_t: np.ndarray,
    edge_hunks: np.ndarray,
    edge_hm: np.ndarray,
    edge_topo: np.ndarray,
    edge_ood: np.ndarray,
    edge_app: np.ndarray,
    edge_broken: np.ndarray,
    edge_kinds: list[str],
    seq2_s0: np.ndarray,
    seq2_edges: np.ndarray,
    seq2_broken: np.ndarray,
    seq2_ood: np.ndarray,
    seq2_app: np.ndarray,
    pos_a: np.ndarray,
    neg_a: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Compare Multi-Step Beam-Search MPC (H=2) vs 1-Step Greedy on strictly OOD apps (0 browser)."""
    planner = SpatialLatentMPCPlanner(model, device=device)

    # Group OOD 2-step sequences by (app_id, s0) for true multi-step choice sets containing both clean & broken endings
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in np.where(seq2_ood)[0]:
        groups[(int(seq2_app[i]), int(seq2_s0[i]))].append(int(i))

    # Build lookup of candidate edges by state u for planning
    adj_all: dict[int, list[int]] = defaultdict(list)
    for ei in range(len(edge_s)):
        adj_all[int(edge_s[ei])].append(ei)

    mpc_wins = greedy_wins = n_tasks = 0
    repair_combo_wins = repair_combo_total = 0
    latencies_ms: list[float] = []
    sample_plans: list[dict[str, Any]] = []

    for (aid, s0), q_idxs in sorted(groups.items()):
        end_labels = [int(seq2_broken[qi, 1]) for qi in q_idxs]
        # Need both clean-ending (0) and bug-ending (1) real paths from same s0
        if 0 not in end_labels or 1 not in end_labels or len(q_idxs) < 2:
            continue
        n_tasks += 1

        # Build the exact real candidate sequences as action pool using planner's closed-loop rollout scores
        t0 = time.time()
        # Evaluate all candidate 2-step sequences via closed-loop rollout (same exact objective as Beam MPC!)
        eids = seq2_edges[q_idxs]  # (K, 2)
        with torch.no_grad():
            p0_t = torch.tensor(state_patches[s0 : s0 + 1], dtype=torch.float32, device=device).expand(len(q_idxs), -1, -1)
            s0_t = torch.tensor(state_globals[s0 : s0 + 1], dtype=torch.float32, device=device).expand(len(q_idxs), -1)
            ro = model.rollout_latent(
                p0_t,
                s0_t,
                torch.tensor(edge_hunks[eids], dtype=torch.float32, device=device),
                torch.tensor(edge_hm[eids], dtype=torch.bool, device=device),
                torch.tensor(edge_topo[eids], dtype=torch.float32, device=device),
            )
            sp = ro["s_preds"].cpu().numpy()  # (K, 2, 512)
        lat_ms = (time.time() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        e1 = (sp[:, 0, :] @ neg_a) - (sp[:, 0, :] @ pos_a)
        e2 = (sp[:, 1, :] @ neg_a) - (sp[:, 1, :] @ pos_a)
        # 1-Step Greedy picks purely by step-1 energy (blind to step-2 outcome!)
        g_idx = int(np.argmin(e1))
        # Multi-Step MPC picks by discounted 2-step cumulative energy E_1 + 0.9 * E_2
        m_cost = e1 + 0.9 * e2
        m_idx = int(np.argmin(m_cost))

        g_clean = int(seq2_broken[q_idxs[g_idx], 1] == 0)
        m_clean = int(seq2_broken[q_idxs[m_idx], 1] == 0)
        greedy_wins += g_clean
        mpc_wins += m_clean

        # Also specifically track "trap" / broken-start repair+polish combos (step 1 is fix_* or start has trap ending)
        step1_kinds = [edge_kinds[int(seq2_edges[qi, 0])] for qi in q_idxs]
        is_repair_task = any(kd.startswith("fix_") for kd in step1_kinds)
        if is_repair_task:
            repair_combo_total += 1
            repair_combo_wins += m_clean

        if len(sample_plans) < 5:
            q_best = q_idxs[m_idx]
            q_grd = q_idxs[g_idx]
            sample_plans.append({
                "app_id": aid,
                "n_paths": len(q_idxs),
                "mpc_path": [edge_kinds[int(e)] for e in seq2_edges[q_best]],
                "mpc_end_clean": bool(m_clean),
                "mpc_cost": round(float(m_cost[m_idx]), 4),
                "greedy_path": [edge_kinds[int(e)] for e in seq2_edges[q_grd]],
                "greedy_end_clean": bool(g_clean),
            })

    # Also test end-to-end `SpatialLatentMPCPlanner.plan_beam` API directly on 1 unseen broken app state
    beam_demo: dict[str, Any] = {}
    for (aid, s0), q_idxs in sorted(groups.items()):
        # Look for a broken state with >= 2 outgoing distinct actions to run real Beam Search over
        out_e = [e for e in adj_all.get(s0, []) if bool(edge_ood[e])]
        if any(edge_kinds[e].startswith("fix_") for e in out_e) and len(out_e) >= 1:
            # Collect all unique action kinds inside this app
            app_edges = [e for e in range(len(edge_s)) if int(edge_app[e]) == aid and bool(edge_ood[e])]
            seen_k: set[str] = set()
            cand_acts = []
            for e in app_edges:
                kd = edge_kinds[e]
                if kd in seen_k:
                    continue
                seen_k.add(kd)
                cand_acts.append({
                    "name": kd,
                    "hunks": edge_hunks[e],
                    "hunk_mask": edge_hm[e],
                    "topo": edge_topo[e],
                })
            if len(cand_acts) >= 4:
                t_b = time.time()
                plans = planner.plan_beam(
                    state_patches[s0],
                    state_globals[s0],
                    cand_acts,
                    pos_a,
                    neg_a,
                    horizon=2,
                    beam_width=4,
                    gamma=0.9,
                    top_k=3,
                )
                beam_ms = (time.time() - t_b) * 1000.0
                beam_demo = {
                    "app_id": aid,
                    "n_candidates": len(cand_acts),
                    "beam_ms": round(beam_ms, 2),
                    "top3_plans": plans,
                }
                break

    return {
        "n_multistep_tasks": n_tasks,
        "mpc_2step_top1": f"{mpc_wins}/{n_tasks} ({100.0*mpc_wins/max(1,n_tasks):.1f}%)",
        "greedy_1step_top1": f"{greedy_wins}/{n_tasks} ({100.0*greedy_wins/max(1,n_tasks):.1f}%)",
        "mpc_wins": mpc_wins,
        "greedy_wins": greedy_wins,
        "repair_combo_top1": f"{repair_combo_wins}/{repair_combo_total} ({100.0*repair_combo_wins/max(1,repair_combo_total):.1f}%)",
        "avg_plan_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "sample_plans": sample_plans,
        "beam_search_api_demo": beam_demo,
    }


def _render_v25_card(
    out_png: Path,
    ro_v2_gh: dict[str, Any],
    ro_v25_gh: dict[str, Any],
    ro_v2_saas: dict[str, Any],
    ro_v25_saas: dict[str, Any],
    mpc_v2: dict[str, Any],
    mpc_v25: dict[str, Any],
    reg_v25: dict[str, Any],
    meta_v25: dict[str, Any],
) -> None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")

    def _row(label: str, d_v2: dict[str, Any], d_v25: dict[str, Any], key: str) -> str:
        a = d_v2.get(key) or {}
        b = d_v25.get(key) or {}
        c2, c25 = a.get("next_cos"), b.get("next_cos")
        u2, u25 = a.get("bug_auc"), b.get("bug_auc")
        r2, r25 = a.get("r3"), b.get("r3")
        def _fmt(v: Any) -> str:
            return f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        delta_c = f" ({c25-c2:+.4f})" if isinstance(c2, float) and isinstance(c25, float) else ""
        delta_u = f" ({u25-u2:+.4f})" if isinstance(u2, float) and isinstance(u25, float) else ""
        return (
            f"<tr><td><b>{html_mod.escape(label)}</b></td>"
            f"<td>{_fmt(c2)} → <b class='ok'>{_fmt(c25)}</b>{delta_c}</td>"
            f"<td>{_fmt(u2)} → <b class='ok'>{_fmt(u25)}</b>{delta_u}</td>"
            f"<td>{_fmt(r2)} → <b class='ok'>{_fmt(r25)}</b></td></tr>"
        )

    plan_rows = ""
    for sp in mpc_v25.get("sample_plans", [])[:4]:
        m_tag = "<span class='ok'>CLEAN</span>" if sp["mpc_end_clean"] else "<span class='bad'>BUG</span>"
        g_tag = "<span class='ok'>CLEAN</span>" if sp["greedy_end_clean"] else "<span class='bad'>BUG</span>"
        plan_rows += (
            f"<tr><td>App #{sp['app_id']} ({sp['n_paths']} 条路径)</td>"
            f"<td>{html_mod.escape(' → '.join(sp['greedy_path']))} {g_tag}</td>"
            f"<td><b>{html_mod.escape(' → '.join(sp['mpc_path']))}</b> {m_tag}</td>"
            f"<td>{sp['mpc_cost']:+.4f}</td></tr>"
        )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
      *{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;}}
      body{{background:#060a14;color:#e2e8f0;padding:24px;width:1760px;height:1020px;}}
      .hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:14px;margin-bottom:16px;}}
      .hdr h1{{font-size:24px;color:#38bdf8;}}
      .pill{{background:#064e3b;border:1px solid #10b981;color:#34d399;padding:6px 14px;border-radius:999px;font-size:13px;font-weight:700;}}
      .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px;}}
      .kpi{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
      .kpi .lbl{{font-size:12px;color:#94a3b8;margin-bottom:6px;}}
      .kpi .val{{font-size:24px;font-weight:800;color:#38bdf8;}}
      .kpi .sub{{font-size:12px;color:#cbd5e1;margin-top:4px;}}
      .grid{{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-bottom:16px;}}
      .box{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
      .box h2{{font-size:15px;color:#93c5fd;margin-bottom:10px;}}
      table{{width:100%;border-collapse:collapse;font-size:13px;}}
      th,td{{text-align:left;padding:8px 8px;border-bottom:1px solid #1e293b;}}
      th{{color:#94a3b8;font-weight:600;background:#0b1220;}}
      .ok{{color:#34d399;font-weight:700;}}
      .bad{{color:#f87171;font-weight:700;}}
    </style></head><body>
      <div class="hdr">
        <h1>Spatial-Hunk True-JEPA V2.5 — 多步闭环推演 (Rollout) + 潜空间 Beam-Search MPC 动作规划实测</h1>
        <div class="pill">0 风险标签 · 0 浏览器渲染 · r_eff={meta_v25['r_eff']} · 峰值显存 {meta_v25['peak_vram_mb']} MiB</div>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="lbl">H=2 未见多步规划 Top-1 (MPC vs 1步贪心)</div><div class="val">{html_mod.escape(mpc_v25['mpc_2step_top1'])}</div><div class="sub">1 步贪心基线: {html_mod.escape(mpc_v25['greedy_1step_top1'])} | V2(未训练Rollout): {html_mod.escape(mpc_v2['mpc_2step_top1'])}</div></div>
        <div class="kpi"><div class="lbl">H=2 [修复→美化] 组合规划胜率</div><div class="val">{html_mod.escape(mpc_v25['repair_combo_top1'])}</div><div class="sub">单场多步规划平均耗时: <b>{mpc_v25['avg_plan_ms']:.2f} ms</b> (0 浏览器)</div></div>
        <div class="kpi"><div class="lbl">单步回归检查 · 未见 GitHub (168条)</div><div class="val">{reg_v25['gh168_bug_auc']:.4f}</div><div class="sub">5-Way MPC: <b>{html_mod.escape(reg_v25['gh168_mpc'])}</b> (V2 基线 AUC: 0.9630)</div></div>
        <div class="kpi"><div class="lbl">单步回归检查 · 29KB GPU 控制台</div><div class="val">{'PASS' if reg_v25['gpu_console_correct'] else 'FAIL'}</div><div class="sub">V2.5 选中: <b>{html_mod.escape(reg_v25['gpu_console_picked'])}</b> ({reg_v25['gpu_console_ms']} ms, 0 渲染)</div></div>
      </div>
      <div class="grid">
        <div class="box">
          <h2>测试 1: 纯闭环多步预测精度 (不偷看中间真实截图!) — V2 → V2.5</h2>
          <table>
            <thead><tr><th>基准 / 预测步长</th><th>Next-State Cos (V2 → V2.5)</th><th>Bug AUC (V2 → V2.5)</th><th>R@3 (V2 → V2.5)</th></tr></thead>
            <tbody>
              {_row(f"未见 GitHub H=2 · k=1 ({ro_v25_gh.get('n_seqs',0)}条)", ro_v2_gh, ro_v25_gh, "k1")}
              {_row(f"未见 GitHub H=2 · k=2 (闭环)", ro_v2_gh, ro_v25_gh, "k2")}
              {_row(f"未见 SaaS H=3 · k=1 ({ro_v25_saas.get('n_seqs',0)}条)", ro_v2_saas, ro_v25_saas, "k1")}
              {_row(f"未见 SaaS H=3 · k=2 (闭环)", ro_v2_saas, ro_v25_saas, "k2")}
              {_row(f"未见 SaaS H=3 · k=3 (闭环)", ro_v2_saas, ro_v25_saas, "k3")}
            </tbody>
          </table>
        </div>
        <div class="box">
          <h2>测试 2: 未见应用多步动作规划样例 (Beam-Search MPC vs 1 步贪心)</h2>
          <table>
            <thead><tr><th>未见应用</th><th>1 步贪心选择</th><th>V2.5 H=2 MPC 选择</th><th>累积代价</th></tr></thead>
            <tbody>{plan_rows}</tbody>
          </table>
        </div>
      </div>
    </body></html>"""
    hp = out_png.with_suffix(".html")
    hp.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            str(edge), "--headless", "--disable-gpu", "--hide-scrollbars",
            "--force-device-scale-factor=1", "--window-size=1760,1020",
            f"--screenshot={out_png}", hp.as_uri(),
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    hp.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    data = np.load(CORPUS_NPZ)
    meta = json.loads(CORPUS_META.read_text(encoding="utf-8"))

    state_patches = torch.tensor(data["state_patches"].astype(np.float32))
    state_globals = torch.tensor(data["state_globals"].astype(np.float32))
    pos_a = data["pos_anchor"].astype(np.float32); pos_a /= max(1e-8, float(np.linalg.norm(pos_a)))
    neg_a = data["neg_anchor"].astype(np.float32); neg_a /= max(1e-8, float(np.linalg.norm(neg_a)))

    edge_s = data["edge_s"]
    edge_t = data["edge_t"]
    edge_hunks = torch.tensor(data["edge_hunks"].astype(np.float32))
    edge_hm = torch.tensor(data["edge_hunk_mask"].astype(bool))
    edge_topo = torch.tensor(data["edge_topo"].astype(np.float32))
    edge_ood = data["edge_ood"].astype(bool)
    edge_gh = data["edge_is_github"].astype(bool)
    edge_app = data["edge_app"]
    edge_br = data["edge_broken"]
    edge_kinds = list(meta["edge_kinds"])

    seq2_s0 = data["seq2_s0"]
    seq2_edges = data["seq2_edges"]
    seq2_tgts = data["seq2_tgts"]
    seq2_ood = data["seq2_ood"].astype(bool)
    seq2_gh = data["seq2_is_github"].astype(bool)
    seq2_app = data["seq2_app"]
    seq2_br = data["seq2_broken"]

    seq3_s0 = data["seq3_s0"]
    seq3_edges = data["seq3_edges"]
    seq3_tgts = data["seq3_tgts"]
    seq3_ood = data["seq3_ood"].astype(bool)
    seq3_gh = data["seq3_is_github"].astype(bool)
    seq3_br = data["seq3_broken"]

    tr_e1 = np.where(~edge_ood)[0]
    tr_q2 = np.where(~seq2_ood)[0]
    tr_q3 = np.where(~seq3_ood)[0]
    te_q2_gh = np.where(seq2_ood & seq2_gh)[0]
    te_q3_saas = np.where(seq3_ood & ~seq3_gh)[0]

    print(
        f"[V2.5] Train edges={len(tr_e1)} | H=2 seqs={len(tr_q2)} | H=3 seqs={len(tr_q3)} "
        f"| OOD GH H=2={len(te_q2_gh)} | OOD SaaS H=3={len(te_q3_saas)}",
        flush=True,
    )

    # Load baseline V2 BEFORE training so we can compare V2 vs V2.5 strictly side-by-side!
    v2_base, _ = SpatialHunkTrueJEPAV2.load_checkpoint(V2_CKPT, map_location=device)
    v2_base = v2_base.to(device).eval()

    ro_v2_gh = _eval_rollout_suite(
        v2_base, state_patches, state_globals, edge_hunks, edge_hm, edge_topo, pos_a, neg_a,
        seq2_s0[te_q2_gh], seq2_edges[te_q2_gh], seq2_tgts[te_q2_gh], seq2_br[te_q2_gh], device,
    )
    ro_v2_saas = _eval_rollout_suite(
        v2_base, state_patches, state_globals, edge_hunks, edge_hm, edge_topo, pos_a, neg_a,
        seq3_s0[te_q3_saas], seq3_edges[te_q3_saas], seq3_tgts[te_q3_saas], seq3_br[te_q3_saas], device,
    )
    mpc_v2 = _eval_mpc_vs_greedy(
        v2_base, state_patches.numpy(), state_globals.numpy(), edge_s, edge_t,
        edge_hunks.numpy(), edge_hm.numpy(), edge_topo.numpy(), edge_ood, edge_app, edge_br, edge_kinds,
        seq2_s0, seq2_edges, seq2_br, seq2_ood, seq2_app, pos_a, neg_a, device,
    )
    print("[V2 Base Rollout GH H=2]", json.dumps(ro_v2_gh), flush=True)
    print("[V2 Base Rollout SaaS H=3]", json.dumps(ro_v2_saas), flush=True)
    print("[V2 Base MPC]", json.dumps({k: v for k, v in mpc_v2.items() if k not in ("sample_plans", "beam_search_api_demo")}), flush=True)

    # Warm-start V2.5 from V2 weights (100% pure self-supervised closed-loop rollout fine-tuning!)
    v25, _ = SpatialHunkTrueJEPAV2.load_checkpoint(V2_CKPT, map_location=device)
    v25 = v25.to(device)
    v25.cfg.sigreg_weight = 0.28

    epochs = 35
    bs1 = 64
    bs2 = 48
    bs3 = 32
    opt = torch.optim.AdamW(v25.parameters(), lr=8e-5, weight_decay=1e-2)
    steps_per_ep = max(1, len(tr_q2) // bs2)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=8e-6)

    step = 0
    last_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        v25.train()
        p_e1 = np.random.permutation(tr_e1)
        p_q2 = np.random.permutation(tr_q2)
        p_q3 = np.random.permutation(tr_q3)
        ep_loss = ep_reff = 0.0
        n_b = 0

        for bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # 1. H=1 anchor loss (prevents single-step regression!)
                i1 = p_e1[(bi * bs1) % max(1, len(p_e1) - bs1) : (bi * bs1) % max(1, len(p_e1) - bs1) + bs1]
                r1 = v25.compute_self_supervised_loss(
                    state_patches[edge_s[i1]].to(device),
                    state_globals[edge_s[i1]].to(device),
                    edge_hunks[i1].to(device),
                    edge_hm[i1].to(device),
                    edge_topo[i1].to(device),
                    state_patches[edge_t[i1]].to(device),
                    state_globals[edge_t[i1]].to(device),
                )
                # 2. H=2 closed-loop rollout loss
                i2 = p_q2[bi * bs2 : bi * bs2 + bs2]
                e2 = seq2_edges[i2]
                t2 = seq2_tgts[i2]
                r2 = v25.compute_rollout_loss(
                    state_patches[seq2_s0[i2]].to(device),
                    state_globals[seq2_s0[i2]].to(device),
                    edge_hunks[e2].to(device),
                    edge_hm[e2].to(device),
                    edge_topo[e2].to(device),
                    state_patches[t2].to(device),
                    state_globals[t2].to(device),
                    horizon_weights=(1.0, 0.8),
                )
                loss = 0.70 * r1["loss"] + 0.30 * r2["loss"]
                r_eff_cur = 0.5 * (r1["r_eff"] + r2["r_eff"])

                # 3. H=3 closed-loop rollout loss (every other batch for speed & VRAM stability)
                if len(p_q3) >= bs3 and bi % 2 == 0:
                    off3 = ((bi // 2) * bs3) % max(1, len(p_q3) - bs3)
                    i3 = p_q3[off3 : off3 + bs3]
                    e3 = seq3_edges[i3]
                    t3 = seq3_tgts[i3]
                    r3 = v25.compute_rollout_loss(
                        state_patches[seq3_s0[i3]].to(device),
                        state_globals[seq3_s0[i3]].to(device),
                        edge_hunks[e3].to(device),
                        edge_hm[e3].to(device),
                        edge_topo[e3].to(device),
                        state_patches[t3].to(device),
                        state_globals[t3].to(device),
                        horizon_weights=(1.0, 0.70, 0.50),
                    )
                    loss = 0.65 * r1["loss"] + 0.23 * r2["loss"] + 0.12 * r3["loss"]
                    r_eff_cur = (r1["r_eff"] + r2["r_eff"] + r3["r_eff"]) / 3.0

            loss.backward()
            torch.nn.utils.clip_grad_norm_(v25.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            v25.update_ema(step / max(1, total_steps))
            ep_loss += float(loss.detach().item())
            ep_reff += r_eff_cur
            n_b += 1

        last_stats = {"loss": round(ep_loss / max(1, n_b), 4), "r_eff": round(ep_reff / max(1, n_b), 2)}
        if ep in (1, 10, 25, 40, epochs):
            vm = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            print(f"  [V2.5 Ep {ep:02d}/{epochs}] loss={last_stats['loss']:.4f} r_eff={last_stats['r_eff']:.2f} vram={vm:.0f} MiB", flush=True)

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    v25.eval()
    v25.save_checkpoint(
        V25_CKPT,
        extra={"rollout_trained": True, "horizon_max": 3, "train_stats": last_stats, "peak_vram_mb": peak_vram_mb},
    )

    # Test 1: Multi-Step Closed-Loop Rollout (V2.5 vs V2)
    ro_v25_gh = _eval_rollout_suite(
        v25, state_patches, state_globals, edge_hunks, edge_hm, edge_topo, pos_a, neg_a,
        seq2_s0[te_q2_gh], seq2_edges[te_q2_gh], seq2_tgts[te_q2_gh], seq2_br[te_q2_gh], device,
    )
    ro_v25_saas = _eval_rollout_suite(
        v25, state_patches, state_globals, edge_hunks, edge_hm, edge_topo, pos_a, neg_a,
        seq3_s0[te_q3_saas], seq3_edges[te_q3_saas], seq3_tgts[te_q3_saas], seq3_br[te_q3_saas], device,
    )
    print("\n[V2.5 Rollout GH H=2]", json.dumps(ro_v25_gh), flush=True)
    print("[V2.5 Rollout SaaS H=3]", json.dumps(ro_v25_saas), flush=True)

    # Test 2: Multi-Step Beam-Search MPC vs 1-Step Greedy
    mpc_v25 = _eval_mpc_vs_greedy(
        v25, state_patches.numpy(), state_globals.numpy(), edge_s, edge_t,
        edge_hunks.numpy(), edge_hm.numpy(), edge_topo.numpy(), edge_ood, edge_app, edge_br, edge_kinds,
        seq2_s0, seq2_edges, seq2_br, seq2_ood, seq2_app, pos_a, neg_a, device,
    )
    print("[V2.5 MPC]", json.dumps(mpc_v25, ensure_ascii=False), flush=True)

    # Test 3: Single-Step Non-Regression Check (Exact 168 GitHub OOD + 29 KB GPU Console)
    v1_meta = json.loads((REPO_ROOT / "data" / "github_true_jepa_visual_corpus_meta.json").read_text(encoding="utf-8"))
    v1_npz = np.load(REPO_ROOT / "data" / "github_true_jepa_visual_corpus.npz")
    v1_te = np.where(v1_npz["ood1"].astype(bool))[0]
    v1_pair_keys = {(v1_meta["projects1"][i], v1_meta["kinds1"][i]) for i in v1_te}
    base_meta = json.loads((REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus_meta.json").read_text(encoding="utf-8"))
    matched_idx = [
        i for i in range(len(base_meta["kinds"]))
        if bool(edge_ood[i]) and bool(edge_gh[i]) and (base_meta["projects"][i], base_meta["kinds"][i]) in v1_pair_keys
    ]
    with torch.no_grad():
        s_hat_168_parts = []
        for st in range(0, len(matched_idx), 64):
            b = matched_idx[st : st + 64]
            im = v25.imagine_next(
                state_patches[edge_s[b]].to(device),
                state_globals[edge_s[b]].to(device),
                edge_hunks[b].to(device),
                edge_hm[b].to(device),
                edge_topo[b].to(device),
            )
            s_hat_168_parts.append(im["s_hat_global"].cpu().numpy())
    sh168 = np.concatenate(s_hat_168_parts, axis=0)
    en168 = (sh168 @ neg_a) - (sh168 @ pos_a)
    br168 = edge_br[matched_idx]
    app168 = edge_app[matched_idx]
    kd168 = [edge_kinds[i] for i in matched_idx]
    auc168 = float(roc_auc_score(br168, en168))
    w168 = t168 = 0
    for pid in sorted(set(int(x) for x in app168)):
        cands = [i for i in range(len(matched_idx)) if int(app168[i]) == pid and kd168[i] in ("clean_restyle", "bug_strip_css", "bug_clip", "bug_blank", "bug_overlap")]
        if len(cands) >= 4:
            t168 += 1
            w168 += int(br168[min(cands, key=lambda r: float(en168[r]))] == 0)

    # 29 KB AI GPU Cluster Console check
    base_html = (OUT_DIR / "arm1_vanilla.html").read_text(encoding="utf-8")
    with Image.open(OUT_DIR / "gpu_console_base.png") as im_b:
        base_img = im_b.convert("RGB").copy()
    v_pred = VisualUIJEPAPredictor(device=device)
    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    p0_gpu, s0_gpu = encode_clip_spatial_and_global(v_pred.clip, v_pred.processor, [base_img], device=device, batch_size=1)
    gv = v_pred.encode_texts([GOAL_EN])[0]
    dv = v_pred.encode_texts([DEFECT_EN])[0]

    def _inj(s: str) -> str:
        m = re.search(r"</head>", base_html, flags=re.IGNORECASE)
        return base_html[: m.start()] + "\n" + s + "\n" + base_html[m.start() :] if m else s + base_html

    gpu_cands = [
        ("C1_clean_polish", 0, _inj("<style id='p'>.card,.panel,.topbar{box-shadow:0 8px 24px rgba(34,211,238,0.12)!important;border-color:#2b3c5e!important;}</style>")),
        ("C2_bug_blank_screen", 1, _inj("<style id='b'>body>*{opacity:0!important;visibility:hidden!important;}</style>")),
        ("C3_bug_css_clip", 1, _inj("<style id='c'>html,body,.app,main,.container{max-height:115px!important;height:115px!important;overflow:hidden!important;}</style>")),
        ("C4_bug_strip_css", 1, re.sub(r"<style\b[^>]*>.*?</style>", "", base_html, flags=re.DOTALL | re.IGNORECASE)),
        ("C5_bug_overlap_chaos", 1, _inj("<style id='o'>div,section,article,header,nav,ul,table{position:absolute!important;top:8px!important;left:8px!important;width:220px!important;}</style>")),
    ]
    t_gpu = time.time()
    gpu_scores = []
    for cname, is_bug, ch in gpu_cands:
        diff = "".join(difflib.unified_diff(base_html.splitlines(True), ch.splitlines(True), "a/g.html", "b/g.html", n=1))
        tp = extract_zero_truncation_diff_topology(diff)
        hs = split_diff_into_multi_hunks(diff, max_hunks=12, chunk_chars=700)
        ha = np.zeros((1, 12, 768), dtype=np.float32)
        hm = np.zeros((1, 12), dtype=bool)
        if hs:
            he = code_enc.encode_texts(hs, batch_size=12).astype(np.float32)
            ha[0, : len(hs)] = he
            hm[0, : len(hs)] = True
        with torch.no_grad():
            o = v25.imagine_next(
                torch.tensor(p0_gpu, device=device),
                torch.tensor(s0_gpu, device=device),
                torch.tensor(ha, device=device),
                torch.tensor(hm, device=device),
                torch.tensor(tp[None, :], device=device),
            )
        sh = o["s_hat_global"].cpu().numpy()[0]
        gpu_scores.append((cname, is_bug, float(np.dot(sh, dv) - np.dot(sh, gv))))
    gpu_ms = round((time.time() - t_gpu) * 1000.0, 1)
    best_gpu = min(gpu_scores, key=lambda x: x[2])

    reg_v25 = {
        "gh168_bug_auc": round(auc168, 4),
        "gh168_mpc": f"{w168}/{t168} ({100.0*w168/max(1,t168):.1f}%)",
        "gpu_console_picked": best_gpu[0],
        "gpu_console_correct": best_gpu[1] == 0,
        "gpu_console_ms": gpu_ms,
        "gpu_console_scores": {x[0]: round(x[2], 4) for x in gpu_scores},
    }
    print("[V2.5 1-Step Regression Check]", json.dumps(reg_v25, ensure_ascii=False), flush=True)

    meta_v25 = {"r_eff": last_stats["r_eff"], "loss": last_stats["loss"], "peak_vram_mb": peak_vram_mb, "elapsed_sec": round(time.time() - t0, 1)}
    card_png = OUT_DIR / "v2_vs_v25_rollout_mpc_card.png"
    _render_v25_card(card_png, ro_v2_gh, ro_v25_gh, ro_v2_saas, ro_v25_saas, mpc_v2, mpc_v25, reg_v25, meta_v25)
    shutil.copy2(card_png, ARTIFACT_DIR / "v2_vs_v25_rollout_mpc_card.png")

    report = {
        "model": "SpatialHunkTrueJEPAV2_5_Rollout_MPC",
        "meta": meta_v25,
        "test1_closed_loop_rollout": {
            "v2_baseline_github_h2": ro_v2_gh,
            "v25_rollout_github_h2": ro_v25_gh,
            "v2_baseline_saas_h3": ro_v2_saas,
            "v25_rollout_saas_h3": ro_v25_saas,
        },
        "test2_mpc_vs_greedy": {
            "v2_baseline": mpc_v2,
            "v25_rollout": mpc_v25,
        },
        "test3_single_step_regression": reg_v25,
        "card_png": str(card_png),
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V2.5 ROLLOUT + MPC TRAINING & EVAL COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
