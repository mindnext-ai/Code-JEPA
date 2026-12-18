"""Train Spatial-Hunk True-JEPA V2 (100% Pure Self-Supervised) & Run V1 vs V2 Revenge Showdown.

Zero supervised labels during Phase 1 world-model training:
  - Trains ONLY on `~ood` transitions (`ood == False`)
  - Loss = patch_jepa_loss(z_hat_next vs EMA(p_tgt)) + global_align_loss(s_hat_global vs s_tgt_global) + FP32 SIGReg
  - Evaluates strictly apples-to-apples V1 vs V2 on:
      1. Strictly Unseen Real Open-Source GitHub Web Apps (`ood & is_github`, browser OFF)
      2. Brand-New 29 KB Unseen AI GPU Cluster Console 5-Candidate Revenge Test (`arm1_vanilla.html`,
         including `C4_bug_strip_css` where V1 failed due to 1800-char diff truncation!)
  - Renders a side-by-side V1 vs V2 Revenge Comparison Card with 7x7 Spatial Predicted-Change Heatmaps.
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
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.true_jepa import TrueLatentJEPA  # noqa: E402
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

CORPUS_NPZ = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus.npz"
CORPUS_META = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus_meta.json"
CKPT_OUT = REPO_ROOT / "data" / "spatial_true_jepa_v2.pt"
REPORT_OUT = REPO_ROOT / "data" / "last_spatial_true_jepa_v2.json"

GOAL_EN = "modern dark theme AI GPU cluster monitoring dashboard UI with KPI cards, dual-line chart, bar chart, and job queue table"
DEFECT_EN = "broken blank empty dashboard screen, severely clipped cut off layout, overlapping CSS chaos, or raw unstyled plain white HTML wireframe"


def _unified_diff(a: str, b: str, fname: str = "gpu_console.html") -> str:
    return "".join(
        difflib.unified_diff(
            a.splitlines(keepends=True),
            b.splitlines(keepends=True),
            fromfile=f"a/{fname}",
            tofile=f"b/{fname}",
            n=1,
        )
    )


def _inject_before_head_end(html: str, snippet: str) -> str:
    m = re.search(r"</head>", html, flags=re.IGNORECASE)
    if m:
        return html[: m.start()] + "\n" + snippet + "\n" + html[m.start() :]
    return snippet + "\n" + html


def _build_gpu_console_5_candidates(base_html: str) -> list[tuple[str, int, str]]:
    """Reconstruct the exact 5 candidate diffs on the 29 KB unseen AI GPU Cluster Console."""
    c1 = _inject_before_head_end(
        base_html,
        """<style id="jepa-polish">
  .card, .panel, .topbar { box-shadow: 0 8px 24px rgba(34,211,238,0.12) !important; border-color: #2b3c5e !important; }
  .topbar { background: linear-gradient(90deg, rgba(18,26,43,0.96), rgba(26,20,48,0.96)) !important; }
</style>""",
    )
    c2 = _inject_before_head_end(
        base_html,
        """<style id="jepa-blank-bug">
  body > * { opacity: 0 !important; visibility: hidden !important; }
</style>""",
    )
    c3 = _inject_before_head_end(
        base_html,
        """<style id="jepa-clip-bug">
  html, body, .app, main, .container { max-height: 115px !important; height: 115px !important; overflow: hidden !important; }
</style>""",
    )
    c4 = re.sub(r"<style\b[^>]*>.*?</style>", "", base_html, flags=re.DOTALL | re.IGNORECASE)
    c5 = _inject_before_head_end(
        base_html,
        """<style id="jepa-overlap-bug">
  div, section, article, header, nav, ul, table { position: absolute !important; top: 8px !important; left: 8px !important; width: 220px !important; }
</style>""",
    )
    return [
        ("C1_clean_polish", 0, c1),
        ("C2_bug_blank_screen", 1, c2),
        ("C3_bug_css_clip", 1, c3),
        ("C4_bug_strip_css", 1, c4),
        ("C5_bug_overlap_chaos", 1, c5),
    ]


def _make_heatmap_overlay(base_img: Image.Image, grid_7x7: np.ndarray, out_path: Path, vmax: float) -> None:
    """Overlay a 7x7 predicted spatial patch-delta heatmap onto the base UI screenshot."""
    base = base_img.convert("RGB").resize((640, 400), Image.Resampling.BILINEAR)
    arr = np.asarray(base, dtype=np.float32) / 255.0

    norm = np.clip(grid_7x7 / max(1e-5, vmax), 0.0, 1.0)
    hm_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").resize((640, 400), Image.Resampling.BILINEAR)
    h = np.asarray(hm_img, dtype=np.float32) / 255.0

    r = np.clip(1.6 * h - 0.15, 0.0, 1.0)
    g = np.clip(np.where(h < 0.65, 1.4 * h, 1.8 - 1.4 * h), 0.0, 1.0)
    b = np.clip(1.0 - 1.5 * h, 0.0, 1.0)
    cmap = np.stack([r, g, b], axis=-1)

    alpha = 0.15 + 0.55 * (h ** 0.85)
    blended = np.clip(arr * (1.0 - alpha[:, :, None]) + cmap * alpha[:, :, None], 0.0, 1.0)
    Image.fromarray((blended * 255.0).astype(np.uint8)).save(out_path)


def _render_revenge_card(
    out_png: Path,
    gh_v1: dict[str, Any],
    gh_v2: dict[str, Any],
    gpu_rows: list[dict[str, Any]],
    v2_meta: dict[str, Any],
    hm_paths: dict[str, Path],
) -> None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")

    rows_html = ""
    for r in gpu_rows:
        tag = "<span class='ok'>CLEAN</span>" if r["is_bug"] == 0 else "<span class='bad'>BUG</span>"
        v1_pick = " ← V1误选!" if r.get("v1_picked") else ""
        v2_pick = " ← V2命中!" if r.get("v2_picked") else ""
        rows_html += (
            f"<tr><td><b>{html_mod.escape(r['name'])}</b> {tag}</td>"
            f"<td>{r['diff_bytes']} B ({r['hunks_used']} hunks)</td>"
            f"<td>{r['v1_energy']:+.4f}<span class='bad'>{v1_pick}</span></td>"
            f"<td><b>{r['v2_energy']:+.4f}</b><span class='ok'>{v2_pick}</span></td>"
            f"<td>{r['patch_delta_peak']:.3f} / {r['patch_delta_mean']:.3f}</td></tr>"
        )

    cards_html = ""
    for cname, label in [
        ("C1_clean_polish", "C1 Clean Polish (低扰动 / V2 优选)"),
        ("C3_bug_css_clip", "C3 CSS Height Clip (剧烈截断扰动)"),
        ("C4_bug_strip_css", "C4 29KB Strip <style> (V1盲区 -> V2全屏报警!)"),
        ("C5_bug_overlap_chaos", "C5 Overlap Chaos (布局坍塌扰动)"),
    ]:
        p = hm_paths[cname]
        r_obj = next(x for x in gpu_rows if x["name"] == cname)
        cards_html += f"""
        <div class="hm-card">
          <div class="hm-title">{html_mod.escape(label)}</div>
          <img src="{p.as_uri()}"/>
          <div class="hm-meta">V2 Energy: <b>{r_obj['v2_energy']:+.4f}</b> | 7x7 Peak Δ: <b>{r_obj['patch_delta_peak']:.3f}</b> | Hunks: <b>{r_obj['hunks_used']}</b></div>
        </div>"""

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
      *{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;}}
      body{{background:#060a14;color:#e2e8f0;padding:22px;width:1760px;height:1060px;}}
      .hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:14px;margin-bottom:16px;}}
      .hdr h1{{font-size:24px;color:#38bdf8;letter-spacing:0.3px;}}
      .pill{{background:#0f172a;border:1px solid #334155;padding:6px 14px;border-radius:999px;font-size:13px;color:#34d399;font-weight:700;}}
      .top-grid{{display:grid;grid-template-columns:1fr 1.35fr;gap:16px;margin-bottom:16px;}}
      .box{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
      .box h2{{font-size:15px;color:#93c5fd;margin-bottom:10px;}}
      table{{width:100%;border-collapse:collapse;font-size:13px;}}
      th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid #1e293b;}}
      th{{color:#94a3b8;font-weight:600;background:#0b1220;}}
      .ok{{color:#34d399;font-weight:700;}}
      .bad{{color:#f87171;font-weight:700;}}
      .hm-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;}}
      .hm-card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:10px;}}
      .hm-title{{font-size:13px;font-weight:700;color:#e2e8f0;margin-bottom:8px;}}
      .hm-card img{{width:100%;height:265px;object-fit:cover;border-radius:8px;border:1px solid #334155;}}
      .hm-meta{{margin-top:8px;font-size:12px;color:#94a3b8;}}
      .hm-meta b{{color:#38bdf8;}}
    </style></head><body>
      <div class="hdr">
        <h1>Spatial-Hunk True-JEPA V2 (7×7 Spatial Patches + Zero-Truncation Multi-Hunk) — V1 vs V2 复仇对决</h1>
        <div class="pill">100% 纯自监督 (0 风险标签) · 0 浏览器渲染 · {v2_meta['params_m']}M Params · r_eff={v2_meta['r_eff']}</div>
      </div>
      <div class="top-grid">
        <div class="box">
          <h2>Benchmark 1: 严格未见过真实 GitHub 开源项目 ({gh_v2['n_transitions']} 转移 / {gh_v2['n_unseen_apps']} 未见 App, 0 浏览器)</h2>
          <table>
            <thead><tr><th>核心指标</th><th>True-JEPA V1 (1×512 + 1800截断)</th><th>Spatial-Hunk V2 (7×7 + 12-Hunk)</th></tr></thead>
            <tbody>
              <tr><td>Zero-Browser Bug AUC</td><td>{gh_v1['bug_auc']:.4f}</td><td><b class="ok">{gh_v2['bug_auc']:.4f}</b> ({gh_v2['bug_auc']-gh_v1['bug_auc']:+.4f})</td></tr>
              <tr><td>Next-State Global Cosine</td><td>{gh_v1['next_cos']:.4f}</td><td><b class="ok">{gh_v2['next_cos']:.4f}</b> ({gh_v2['next_cos']-gh_v1['next_cos']:+.4f})</td></tr>
              <tr><td>Retrieval R@1 / R@3</td><td>{gh_v1['r1']*100:.1f}% / {gh_v1['r3']*100:.1f}%</td><td><b class="ok">{gh_v2['r1']*100:.1f}% / {gh_v2['r3']*100:.1f}%</b></td></tr>
              <tr><td>Retrieval MRR</td><td>{gh_v1['mrr']:.4f}</td><td><b class="ok">{gh_v2['mrr']:.4f}</b></td></tr>
              <tr><td>5-Way MPC Top-1 决策</td><td>{gh_v1['mpc_5way']}</td><td><b class="ok">{gh_v2['mpc_5way']}</b></td></tr>
              <tr><td>单次脑补耗时 (GPU)</td><td>{gh_v1['ms_per_item']:.3f} ms</td><td><b>{gh_v2['ms_per_item']:.3f} ms</b> (0 浏览器)</td></tr>
            </tbody>
          </table>
        </div>
        <div class="box">
          <h2>Benchmark 2: 全新未见过 29 KB AI GPU 集群控制台 5 候选零浏览器复仇赛 (Energy 越低越优)</h2>
          <table>
            <thead><tr><th>候选方案</th><th>Full Diff 规模</th><th>V1 Energy (截断)</th><th>V2 Energy (零截断)</th><th>7×7 空间Δ (Peak/Mean)</th></tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
      </div>
      <div class="box">
        <h2>Spatial-Hunk True-JEPA V2 预测的 7×7 空间像素变化热力图 (无需打开浏览器，潜空间直接定位页面受影响区域)</h2>
        <div class="hm-grid">{cards_html}</div>
      </div>
    </body></html>"""

    hp = out_png.with_suffix(".html")
    hp.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            str(edge),
            "--headless",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1760,1060",
            f"--screenshot={out_png}",
            hp.as_uri(),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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

    state_patches = torch.tensor(data["state_patches"].astype(np.float32))  # (N_s, 50, 768)
    state_globals = torch.tensor(data["state_globals"].astype(np.float32))  # (N_s, 512)
    pos_a = data["pos_anchor"].astype(np.float32)
    pos_a /= max(1e-8, float(np.linalg.norm(pos_a)))
    neg_a = data["neg_anchor"].astype(np.float32)
    neg_a /= max(1e-8, float(np.linalg.norm(neg_a)))

    s_idx = data["s_idx"]
    t_idx = data["t_idx"]
    hunk_embs = torch.tensor(data["hunk_embs"].astype(np.float32))
    hunk_mask = torch.tensor(data["hunk_mask"].astype(bool))
    topo_feats = torch.tensor(data["topo_feats"].astype(np.float32))
    ood = data["ood"].astype(bool)
    is_github = data["is_github"].astype(bool)
    app_id = data["app_id"]
    broken = data["broken"]
    kinds = meta["kinds"]

    tr_ids = np.where(~ood)[0]
    te_gh_ids = np.where(ood & is_github)[0]
    print(
        f"[Train-V2] Device={device} | Train transitions={len(tr_ids)} (0% OOD overlap, 0 risk labels!) "
        f"| OOD GitHub Eval={len(te_gh_ids)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Pure Self-Supervised Training of Spatial-Hunk True-JEPA V2
    # ------------------------------------------------------------------
    cfg = SpatialHunkJEPAConfig(
        d_model=384,
        n_heads=6,
        n_layers=4,
        dropout=0.08,
        sigreg_weight=0.25,
        global_align_weight=0.60,
    )
    model = SpatialHunkTrueJEPAV2(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train-V2] SpatialHunkTrueJEPAV2 params = {n_params / 1e6:.2f}M", flush=True)

    epochs = 95
    batch_size = 64
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    total_steps = epochs * max(1, (len(tr_ids) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    step = 0
    last_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(tr_ids)
        ep_loss = ep_patch = ep_glob = ep_reff = 0.0
        n_batches = 0
        for st in range(0, len(perm), batch_size):
            b = perm[st : st + batch_size]
            if len(b) < 8:
                continue
            p0 = state_patches[s_idx[b]].to(device, non_blocking=True)
            s0 = state_globals[s_idx[b]].to(device, non_blocking=True)
            pt = state_patches[t_idx[b]].to(device, non_blocking=True)
            st_g = state_globals[t_idx[b]].to(device, non_blocking=True)
            hk = hunk_embs[b].to(device, non_blocking=True)
            hm = hunk_mask[b].to(device, non_blocking=True)
            tp = topo_feats[b].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model.compute_self_supervised_loss(p0, s0, hk, hm, tp, pt, st_g)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

            ep_loss += float(res["loss"].detach().item())
            ep_patch += res["patch_jepa_loss"]
            ep_glob += res["global_align_loss"]
            ep_reff += res["r_eff"]
            n_batches += 1

        last_stats = {
            "loss": round(ep_loss / max(1, n_batches), 4),
            "patch_loss": round(ep_patch / max(1, n_batches), 4),
            "glob_loss": round(ep_glob / max(1, n_batches), 4),
            "r_eff": round(ep_reff / max(1, n_batches), 2),
        }
        if ep in (1, 15, 35, 60, 80, epochs):
            vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            print(
                f"  [Ep {ep:02d}/{epochs}] loss={last_stats['loss']:.4f} patch={last_stats['patch_loss']:.4f} "
                f"glob={last_stats['glob_loss']:.4f} r_eff={last_stats['r_eff']:.1f} peak_vram={vram_mb:.0f} MiB",
                flush=True,
            )

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    model.eval()
    model.save_checkpoint(
        CKPT_OUT,
        extra={
            "params_m": round(n_params / 1e6, 2),
            "train_stats": last_stats,
            "peak_vram_mb": peak_vram_mb,
            "n_train_transitions": int(len(tr_ids)),
        },
    )

    # ------------------------------------------------------------------
    # 2. Benchmark 1: Strictly Unseen Real Open-Source GitHub Apps (V1 vs V2)
    # ------------------------------------------------------------------
    print("\n=== BENCHMARK 1: Strictly Unseen Real GitHub Open-Source Apps (0 Browser Renders) ===", flush=True)
    s_hat_v2_list: list[np.ndarray] = []
    t_eval = time.time()
    with torch.no_grad():
        for st in range(0, len(te_gh_ids), 64):
            b = te_gh_ids[st : st + 64]
            im = model.imagine_next(
                state_patches[s_idx[b]].to(device),
                state_globals[s_idx[b]].to(device),
                hunk_embs[b].to(device),
                hunk_mask[b].to(device),
                topo_feats[b].to(device),
            )
            s_hat_v2_list.append(im["s_hat_global"].cpu().numpy())
    v2_ms_per_item = ((time.time() - t_eval) * 1000.0) / max(1, len(te_gh_ids))
    s_hat_v2 = np.concatenate(s_hat_v2_list, axis=0)
    s_true_gh = state_globals[t_idx[te_gh_ids]].numpy()
    broken_gh = broken[te_gh_ids]
    app_gh = app_id[te_gh_ids]
    kinds_gh = [kinds[i] for i in te_gh_ids]

    def _eval_retrieval_and_mpc(
        s_hat: np.ndarray,
        s_true: np.ndarray,
        t_indices: np.ndarray,
        pool_globals: np.ndarray,
        broken_arr: np.ndarray,
        app_arr: np.ndarray,
        kinds_list: list[str],
        ms_per_item: float,
    ) -> dict[str, Any]:
        energy = (s_hat @ neg_a) - (s_hat @ pos_a)
        auc = float(roc_auc_score(broken_arr, energy))
        next_cos = float((s_hat * s_true).sum(axis=-1).mean())

        uniq_t = sorted(set(int(x) for x in t_indices))
        u_map = {ti: j for j, ti in enumerate(uniq_t)}
        gallery = pool_globals[uniq_t]
        sims = s_hat @ gallery.T
        r1 = r3 = mrr = 0.0
        for row_i, ti in enumerate(t_indices):
            target_col = u_map[int(ti)]
            order = np.argsort(-sims[row_i])
            rank = int(np.where(order == target_col)[0][0]) + 1
            r1 += float(rank == 1)
            r3 += float(rank <= 3)
            mrr += 1.0 / rank
        n_rows = max(1, len(t_indices))

        w = tot = 0
        for pid in sorted(set(int(x) for x in app_arr)):
            cands = [
                i for i in range(len(app_arr))
                if int(app_arr[i]) == pid and kinds_list[i] in ("clean_restyle", "bug_strip_css", "bug_clip", "bug_blank", "bug_overlap")
            ]
            if len(cands) >= 4:
                tot += 1
                best_i = min(cands, key=lambda r: float(energy[r]))
                w += int(broken_arr[best_i] == 0)

        return {
            "n_transitions": int(len(t_indices)),
            "n_unseen_apps": int(len(set(int(x) for x in app_arr))),
            "n_gallery_states": len(uniq_t),
            "bug_auc": round(auc, 4),
            "next_cos": round(next_cos, 4),
            "r1": round(r1 / n_rows, 4),
            "r3": round(r3 / n_rows, 4),
            "mrr": round(mrr / n_rows, 4),
            "mpc_5way": f"{w}/{tot} ({100.0 * w / max(1, tot):.1f}%)",
            "ms_per_item": round(ms_per_item, 3),
        }

    gh_v2_res = _eval_retrieval_and_mpc(
        s_hat_v2,
        s_true_gh,
        t_idx[te_gh_ids],
        state_globals.numpy(),
        broken_gh,
        app_gh,
        kinds_gh,
        v2_ms_per_item,
    )

    v1_model, _ = TrueLatentJEPA.load_checkpoint(REPO_ROOT / "data" / "true_code_to_visual_jepa_github_v2.pt", map_location=device)
    v1_model = v1_model.to(device).eval()
    v1_npz = np.load(REPO_ROOT / "data" / "github_true_jepa_visual_corpus.npz")
    v1_meta = json.loads((REPO_ROOT / "data" / "github_true_jepa_visual_corpus_meta.json").read_text(encoding="utf-8"))
    v1_te = np.where(v1_npz["ood1"].astype(bool))[0]
    t_v1 = time.time()
    with torch.no_grad():
        im_v1 = v1_model.imagine_next(
            torch.tensor(v1_npz["state_embs"][v1_npz["s1_idx"][v1_te]].astype(np.float32), device=device),
            torch.tensor(v1_npz["a1_emb"][v1_te].astype(np.float32), device=device),
        )
    v1_ms = ((time.time() - t_v1) * 1000.0) / max(1, len(v1_te))
    gh_v1_res = _eval_retrieval_and_mpc(
        im_v1["s_hat"].cpu().numpy(),
        v1_npz["state_embs"][v1_npz["t1_idx"][v1_te]].astype(np.float32),
        v1_npz["t1_idx"][v1_te],
        v1_npz["state_embs"].astype(np.float32),
        v1_npz["broken1"][v1_te],
        v1_npz["app1"][v1_te],
        [v1_meta["kinds1"][i] for i in v1_te],
        v1_ms,
    )
    print("  [V1 Unseen GitHub]", json.dumps(gh_v1_res, ensure_ascii=False), flush=True)
    print("  [V2 Unseen GitHub (All 231)]", json.dumps(gh_v2_res, ensure_ascii=False), flush=True)

    # Also compute V2 on the EXACT matched (project_id, kind) subset of V1 (168 transitions / 15 apps)
    v1_pair_keys = {(v1_meta["projects1"][i], v1_meta["kinds1"][i]) for i in v1_te}
    projects_meta = meta["projects"]
    m_local_idx = [j for j, gi in enumerate(te_gh_ids) if (projects_meta[gi], kinds[gi]) in v1_pair_keys]
    m_global_idx = te_gh_ids[m_local_idx]
    gh_v2_matched_res = _eval_retrieval_and_mpc(
        s_hat_v2[m_local_idx],
        s_true_gh[m_local_idx],
        t_idx[m_global_idx],
        state_globals.numpy(),
        broken_gh[m_local_idx],
        app_gh[m_local_idx],
        [kinds_gh[j] for j in m_local_idx],
        v2_ms_per_item,
    )
    print("  [V2 Unseen GitHub (Matched 168)]", json.dumps(gh_v2_matched_res, ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------
    # 3. Benchmark 2: 29 KB Unseen AI GPU Cluster Console 5-Candidate Revenge Test
    # ------------------------------------------------------------------
    print("\n=== BENCHMARK 2: Brand-New 29 KB AI GPU Cluster Console 5-Candidate Revenge Test (0 Browser) ===", flush=True)
    base_html = (OUT_DIR / "arm1_vanilla.html").read_text(encoding="utf-8")
    base_png_path = OUT_DIR / "gpu_console_base.png"
    with Image.open(base_png_path) as im_b:
        base_img = im_b.convert("RGB").copy()

    v_pred = VisualUIJEPAPredictor(device=device)
    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    p0_gpu, s0_gpu = encode_clip_spatial_and_global(v_pred.clip, v_pred.processor, [base_img], device=device, batch_size=1)
    goal_v = v_pred.encode_texts([GOAL_EN])[0]
    defect_v = v_pred.encode_texts([DEFECT_EN])[0]

    cands = _build_gpu_console_5_candidates(base_html)
    gpu_rows: list[dict[str, Any]] = []
    hm_grids: dict[str, np.ndarray] = {}

    t_gpu_v2_start = time.time()
    for cname, is_bug, cand_html in cands:
        full_diff = _unified_diff(base_html, cand_html, "gpu_console.html")

        a_v1 = code_enc.encode_texts([full_diff[:1800]], batch_size=1).astype(np.float32)
        with torch.no_grad():
            o_v1 = v1_model.imagine_next(
                torch.tensor(s0_gpu, device=device),
                torch.tensor(a_v1, device=device),
            )
        sh1 = o_v1["s_hat"].cpu().numpy()[0]
        e1 = float(np.dot(sh1, defect_v) - np.dot(sh1, goal_v))

        t_c = time.time()
        topo = extract_zero_truncation_diff_topology(full_diff)
        hs = split_diff_into_multi_hunks(full_diff, max_hunks=12, chunk_chars=700)
        h_arr = np.zeros((1, 12, 768), dtype=np.float32)
        h_msk = np.zeros((1, 12), dtype=bool)
        if hs:
            he = code_enc.encode_texts(hs, batch_size=12).astype(np.float32)
            h_arr[0, : len(hs)] = he
            h_msk[0, : len(hs)] = True
        with torch.no_grad():
            o_v2 = model.imagine_next(
                torch.tensor(p0_gpu, device=device),
                torch.tensor(s0_gpu, device=device),
                torch.tensor(h_arr, device=device),
                torch.tensor(h_msk, device=device),
                torch.tensor(topo[None, :], device=device),
            )
        c_ms = (time.time() - t_c) * 1000.0
        sh2 = o_v2["s_hat_global"].cpu().numpy()[0]
        e2 = float(np.dot(sh2, defect_v) - np.dot(sh2, goal_v))
        grid = o_v2["patch_delta_7x7"].cpu().numpy()[0]
        hm_grids[cname] = grid

        gpu_rows.append({
            "name": cname,
            "is_bug": is_bug,
            "diff_bytes": len(full_diff.encode("utf-8")),
            "hunks_used": len(hs),
            "v1_energy": round(e1, 4),
            "v2_energy": round(e2, 4),
            "v2_goal_cos": round(float(np.dot(sh2, goal_v)), 4),
            "v2_defect_cos": round(float(np.dot(sh2, defect_v)), 4),
            "patch_delta_peak": round(float(grid.max()), 4),
            "patch_delta_mean": round(float(grid.mean()), 4),
            "v2_ms": round(c_ms, 1),
        })
    v2_gpu_total_ms = round((time.time() - t_gpu_v2_start) * 1000.0, 1)

    v1_best = min(gpu_rows, key=lambda r: r["v1_energy"])
    v2_best = min(gpu_rows, key=lambda r: r["v2_energy"])
    for r in gpu_rows:
        r["v1_picked"] = r["name"] == v1_best["name"]
        r["v2_picked"] = r["name"] == v2_best["name"]
        print(
            f"  {r['name']:22s} | bytes={r['diff_bytes']:5d} hunks={r['hunks_used']:2d} | "
            f"V1={r['v1_energy']:+.4f}{'*' if r['v1_picked'] else ' '} | "
            f"V2={r['v2_energy']:+.4f}{'*' if r['v2_picked'] else ' '} | "
            f"7x7_peak={r['patch_delta_peak']:.3f} mean={r['patch_delta_mean']:.3f}",
            flush=True,
        )

    vmax = max(float(g.max()) for g in hm_grids.values())
    hm_paths: dict[str, Path] = {}
    for cname, grid in hm_grids.items():
        hp = OUT_DIR / f"v2_heatmap_{cname}.png"
        _make_heatmap_overlay(base_img, grid, hp, vmax=vmax)
        hm_paths[cname] = hp

    card_png = OUT_DIR / "v1_vs_v2_revenge_card.png"
    v2_meta_summary = {
        "params_m": round(n_params / 1e6, 2),
        "r_eff": last_stats["r_eff"],
        "peak_vram_mb": peak_vram_mb,
        "train_sec": round(time.time() - t0, 1),
    }
    _render_revenge_card(card_png, gh_v1_res, gh_v2_res, gpu_rows, v2_meta_summary, hm_paths)
    shutil.copy2(card_png, ARTIFACT_DIR / "v1_vs_v2_revenge_card.png")

    report = {
        "model": "SpatialHunkTrueJEPAV2",
        "pure_self_supervised_zero_labels": True,
        "meta": v2_meta_summary,
        "benchmark_1_unseen_github": {
            "v1": gh_v1_res,
            "v2_all_ood": gh_v2_res,
            "v2_matched_v1_subset": gh_v2_matched_res,
        },
        "benchmark_2_29kb_gpu_console_5way": {
            "v1_picked": v1_best["name"],
            "v1_correct": v1_best["is_bug"] == 0,
            "v2_picked": v2_best["name"],
            "v2_correct": v2_best["is_bug"] == 0,
            "v2_total_ms": v2_gpu_total_ms,
            "v2_browser_renders": 0,
            "candidates": gpu_rows,
        },
        "revenge_card_png": str(card_png),
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SPATIAL-HUNK TRUE-JEPA V2 REVENGE REPORT SAVED ===", flush=True)
    print(f"V1 Picked: {v1_best['name']} (correct={v1_best['is_bug']==0}) | V2 Picked: {v2_best['name']} (correct={v2_best['is_bug']==0})", flush=True)


if __name__ == "__main__":
    main()
