"""V2.7 M3: Train & Ablate Decomposable `CodeJEPAV27` + Latent kNN/Mahalanobis OOD Detector.

Strict Zero-Leakage Discipline:
  - Trains ONLY on:
      1) `spatial_rollout_v26_corpus.npz` train split (`~edge_ood`, 1,097 Visual+Code transitions)
      2) `github_commits_bge_clean_v2.npz` first 80% (`21,916` Terminal+Code transitions w/ `a_num`)
  - NEVER touches ANY row of `data/v27_trajectories/m1_counterfactual_120pairs.jsonl` during training!
  - Evaluates ALL 5 ablations identically across 3 held-out OOD benchmarks:
      A. Unseen Visual+Code OOD (363 edges) — AUC, next-state cos, kNN+Mahalanobis OOD AUROC (vs M2 0.5535!)
      B. Unseen Terminal+Code BGE OOD (last 20% = 5,479 commits) — AUC (vs Phase 3 bare BGE 0.5094!)
      C. Locked 120-pair M1 Counterfactual Diagnostic (strict zero-shot blind transfer!)

Saves:
  - `data/code_jepa_v27.pt`
  - `docs/v27/m3_decomposable_v27_ablation.json`
  - `docs/v27/m3_v27_report_card.png`
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.torch_terminal_jepa import sigreg_loss_torch  # noqa: E402
from jepa_world_model.uncertainty import compute_ood_uncertainty_auroc  # noqa: E402
from jepa_world_model.v27_observer import extract_dom_vector  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    CodeJEPAV27Config,
    LatentKNNOODDetector,
    extract_cross_contract_action_features,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

OUT_CKPT = REPO_ROOT / "data" / "code_jepa_v27.pt"
OUT_JSON = REPO_ROOT / "docs" / "v27" / "m3_decomposable_v27_ablation.json"
OUT_PNG = REPO_ROOT / "docs" / "v27" / "m3_v27_report_card.png"


def _load_m1_pairs_cached(enc: FrozenCodeEncoder) -> list[dict[str, Any]]:
    """Load the locked 120 M1 counterfactual pairs strictly for blind zero-shot evaluation."""
    path = REPO_ROOT / "data" / "v27_trajectories" / "m1_counterfactual_120pairs.jsonl"
    by_pair: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec["M_t"]["pair_id"]
        arm = rec["M_t"]["arm"]
        by_pair.setdefault(pid, {"category": rec["M_t"]["category"], "domain": rec["M_t"]["domain"]})[arm] = rec

    # Batch encode diffs
    pids = sorted(by_pair.keys())
    diffs_a = [(by_pair[p]["A"]["A_t"]["diff"] or "noop")[:1600] for p in pids]
    diffs_b = [(by_pair[p]["B"]["A_t"]["diff"] or "noop")[:1600] for p in pids]
    ea = enc.encode_texts(diffs_a, batch_size=64).astype(np.float32)
    eb = enc.encode_texts(diffs_b, batch_size=64).astype(np.float32)

    items = []
    for i, pid in enumerate(pids):
        ra, rb = by_pair[pid]["A"], by_pair[pid]["B"]
        da_txt = ra["A_t"]["diff"] or ""
        db_txt = rb["A_t"]["diff"] or ""
        da_dom = extract_dom_vector(
            ra["S_t1"].get("dom_summary") or {},
            ra["S_t1"].get("interaction_summary") or {},
            ra["E_t"].get("console_errors") or [],
            ra["E_t"].get("page_errors") or [],
        )
        db_dom = extract_dom_vector(
            rb["S_t1"].get("dom_summary") or {},
            rb["S_t1"].get("interaction_summary") or {},
            rb["E_t"].get("console_errors") or [],
            rb["E_t"].get("page_errors") or [],
        )
        items.append({
            "pair_id": pid,
            "category": by_pair[pid]["category"],
            "ea": ea[i], "eb": eb[i],
            "ta": np.asarray(ra["A_t"]["topo_24"], dtype=np.float32),
            "tb": np.asarray(rb["A_t"]["topo_24"], dtype=np.float32),
            "ca": extract_cross_contract_action_features(da_txt),
            "cb": extract_cross_contract_action_features(db_txt),
            "dom_a": da_dom, "dom_b": db_dom,
        })
    return items


def _train_and_eval_variant(
    name: str,
    cfg: CodeJEPAV27Config,
    *,
    use_visual: bool,
    use_terminal: bool,
    v_sg: torch.Tensor,
    v_act: torch.Tensor,
    v_topo: torch.Tensor,
    v_es: np.ndarray,
    v_et: np.ndarray,
    v_br: np.ndarray,
    v_ood: np.ndarray,
    b_s0: torch.Tensor,
    b_s1: torch.Tensor,
    b_a_pad: torch.Tensor,
    b_topo_pad: torch.Tensor,
    b_y: torch.Tensor,
    m1_items: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 24,
) -> tuple[CodeJEPAV27, dict[str, Any]]:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = CodeJEPAV27(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

    v_tr = np.where(~v_ood)[0]
    rng.shuffle(v_tr)
    v_split = int(len(v_tr) * 0.8)
    v_fit = v_tr[:v_split]
    v_cal = v_tr[v_split:]
    v_te = np.where(v_ood)[0]

    n_b_tr = int(len(b_s0) * 0.8)
    b_fit = np.arange(n_b_tr)
    b_te = np.arange(n_b_tr, len(b_s0))

    zero_c_v = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)
    steps_per_ep = max(20, len(v_fit) // 64)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    step = 0
    for _ep in range(epochs):
        model.train()
        for bi in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            loss_terms = []
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if use_visual:
                    iv = rng.choice(v_fit, size=64, replace=False if len(v_fit) >= 64 else True)
                    res_v = model.compute_loss(
                        vis_0=v_sg[v_es[iv]].to(device),
                        vis_1=v_sg[v_et[iv]].to(device),
                        act_text=v_act[iv].to(device),
                        topo=v_topo[iv].to(device),
                        contract=zero_c_v.expand(len(iv), -1).to(device),
                        event_label=torch.tensor(v_br[iv], dtype=torch.float32, device=device),
                    )
                    loss_terms.append(res_v["loss"])
                if use_terminal:
                    ib = rng.integers(0, n_b_tr, size=96)
                    res_b = model.compute_loss(
                        term_0=b_s0[ib].to(device),
                        term_1=b_s1[ib].to(device),
                        act_text=b_a_pad[ib].to(device),
                        topo=b_topo_pad[ib].to(device),
                        contract=zero_c_v.expand(len(ib), -1).to(device),
                        event_label=b_y[ib].to(device),
                    )
                    loss_terms.append(res_b["loss"])
                loss = sum(loss_terms) / len(loss_terms)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            model.update_ema(step / max(1, total_steps))

    model.eval()
    metrics: dict[str, Any] = {
        "trainable_params_m": round(model.count_trainable_parameters() / 1e6, 2),
    }

    # Benchmark A: Unseen Visual+Code OOD (363 edges) + kNN/Mahalanobis OOD AUROC!
    if use_visual:
        with torch.no_grad():
            o_fit = model.predict(
                vis=v_sg[v_es[v_fit]].to(device),
                act_text=v_act[v_fit].to(device),
                topo=v_topo[v_fit].to(device),
                contract=zero_c_v.expand(len(v_fit), -1).to(device),
            )
            o_cal = model.predict(
                vis=v_sg[v_es[v_cal]].to(device),
                act_text=v_act[v_cal].to(device),
                topo=v_topo[v_cal].to(device),
                contract=zero_c_v.expand(len(v_cal), -1).to(device),
            )
            o_te = model.predict(
                vis=v_sg[v_es[v_te]].to(device),
                act_text=v_act[v_te].to(device),
                topo=v_topo[v_te].to(device),
                contract=zero_c_v.expand(len(v_te), -1).to(device),
            )
            z_tgt_te = model.target_enc(vis=v_sg[v_et[v_te]].to(device))["z_shared"]
        vis_auc = float(roc_auc_score(v_br[v_te], o_te["event_risk"].cpu().numpy()))
        vis_cos = float(F.cosine_similarity(o_te["z_hat_next"], z_tgt_te, dim=-1).mean().item())
        _, s_raw = sigreg_loss_torch(o_te["z_shared"].float())
        det = LatentKNNOODDetector(k=5)
        det.fit(o_fit["z_shared"].cpu().numpy())
        u_cal_knn = det.score_ood(o_cal["z_shared"].cpu().numpy())
        u_te_knn = det.score_ood(o_te["z_shared"].cpu().numpy())
        ood_auroc_knn = compute_ood_uncertainty_auroc(u_cal_knn, u_te_knn)
        ood_auroc_epi = compute_ood_uncertainty_auroc(o_cal["epi_std"].cpu().numpy(), o_te["epi_std"].cpu().numpy())
        metrics["bench_a_visual_ood_auc"] = round(vis_auc, 4)
        metrics["bench_a_visual_ood_cos"] = round(vis_cos, 4)
        metrics["bench_a_r_eff"] = round(float(s_raw.get("eff_rank", 0.0)), 2)
        metrics["bench_a_ood_auroc_knn_maha"] = round(ood_auroc_knn, 4)
        metrics["bench_a_ood_auroc_epi"] = round(ood_auroc_epi, 4)

    # Benchmark B: Unseen Terminal+Code BGE OOD (last 20% = 5,479 real commits)
    if use_terminal:
        with torch.no_grad():
            bs_sub = b_te[: min(2048, len(b_te))]
            o_bt = model.predict(
                term=b_s0[bs_sub].to(device),
                act_text=b_a_pad[bs_sub].to(device),
                topo=b_topo_pad[bs_sub].to(device),
                contract=zero_c_v.expand(len(bs_sub), -1).to(device),
            )
            z_bt_tgt = model.target_enc(term=b_s1[bs_sub].to(device))["z_shared"]
        term_auc = float(roc_auc_score(b_y[bs_sub].numpy(), o_bt["event_risk"].cpu().numpy()))
        term_cos = float(F.cosine_similarity(o_bt["z_hat_next"], z_bt_tgt, dim=-1).mean().item())
        metrics["bench_b_terminal_ood_auc"] = round(term_auc, 4)
        metrics["bench_b_terminal_ood_cos"] = round(term_cos, 4)

    # Benchmark C: Locked 120-pair M1 Counterfactual Diagnostic (STRICT ZERO-SHOT!)
    with torch.no_grad():
        ea_t = torch.tensor(np.stack([x["ea"] for x in m1_items]), device=device)
        eb_t = torch.tensor(np.stack([x["eb"] for x in m1_items]), device=device)
        ta_t = torch.tensor(np.stack([x["ta"] for x in m1_items]), device=device)
        tb_t = torch.tensor(np.stack([x["tb"] for x in m1_items]), device=device)
        ca_t = torch.tensor(np.stack([x["ca"] for x in m1_items]), device=device)
        cb_t = torch.tensor(np.stack([x["cb"] for x in m1_items]), device=device)
        da_t = torch.tensor(np.stack([x["dom_a"] for x in m1_items]), device=device)
        db_t = torch.tensor(np.stack([x["dom_b"] for x in m1_items]), device=device)
        oa = model.predict(code=ea_t, dom=da_t, act_text=ea_t, topo=ta_t, contract=ca_t)["event_risk"].cpu().numpy()
        ob = model.predict(code=eb_t, dom=db_t, act_text=eb_t, topo=tb_t, contract=cb_t)["event_risk"].cpu().numpy()
    wins_all = []
    per_cat: dict[str, list[float]] = {}
    for i, item in enumerate(m1_items):
        w = 1.0 if oa[i] < ob[i] else (0.5 if abs(oa[i] - ob[i]) < 1e-7 else 0.0)
        wins_all.append(w)
        per_cat.setdefault(item["category"], []).append(w)
    metrics["bench_c_m1_cf120_zeroshot_acc"] = round(float(np.mean(wins_all)), 4)
    metrics["bench_c_m1_per_cat"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(per_cat.items())}

    print(f"  [{name:16s}] {json.dumps({k: v for k, v in metrics.items() if k != 'bench_c_m1_per_cat'})}", flush=True)
    return model, metrics


def _render_m3_card(report: dict[str, Any], out_png: Path) -> None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    abl = report["ablations"]
    full = abl["full_v27"]

    rows = ""
    for k, lbl in (
        ("full_v27", "Full Decomposable V2.7"),
        ("no_delta_loss", "Ablation: w/o L_delta"),
        ("no_sigreg", "Ablation: w/o SIGReg"),
        ("visual_only", "Unimodal: Visual+Code Only"),
        ("terminal_only", "Unimodal: Terminal+Code Only"),
    ):
        d = abl[k]
        def _f(val: Any) -> str:
            return f"{val:.4f}" if isinstance(val, (int, float)) else "—"
        rows += (
            f"<tr class='{'hi' if k=='full_v27' else ''}'><td><b>{lbl}</b></td>"
            f"<td>{_f(d.get('bench_a_visual_ood_auc'))}</td>"
            f"<td>{_f(d.get('bench_b_terminal_ood_auc'))}</td>"
            f"<td>{_f(d.get('bench_a_ood_auroc_knn_maha'))}</td>"
            f"<td>{_f(d.get('bench_a_r_eff'))}</td>"
            f"<td><b>{_f(d.get('bench_c_m1_cf120_zeroshot_acc'))}</b></td></tr>"
        )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;}}
    body{{background:#060a14;color:#e2e8f0;padding:26px;width:1680px;height:780px;}}
    .hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:16px;}}
    h1{{font-size:23px;color:#38bdf8;}}
    .pill{{background:#064e3b;border:1px solid #10b981;color:#34d399;padding:6px 14px;border-radius:999px;font-size:12px;font-weight:700;}}
    .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:16px;}}
    .kpi{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px;}}
    .lbl{{font-size:12px;color:#94a3b8;margin-bottom:5px;}}
    .val{{font-size:25px;font-weight:800;color:#34d399;}}
    .sub{{font-size:12px;color:#cbd5e1;margin-top:4px;}}
    table{{width:100%;border-collapse:collapse;font-size:13.5px;background:#0f172a;border:1px solid #1e293b;border-radius:12px;overflow:hidden;margin-bottom:14px;}}
    th,td{{padding:12px 10px;text-align:left;border-bottom:1px solid #1e293b;}}
    th{{background:#0b1220;color:#93c5fd;}}
    .hi{{background:#0c2233;}}
    .note{{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px;font-size:13px;color:#cbd5e1;line-height:1.6;}}
    </style></head><body>
      <div class="hdr"><h1>Code-JEPA V2.7 M3 — 可分解五分支世界模型 &amp; 逐项消融验证</h1><div class="pill">0% M1 泄漏 · 5 分支解耦 · kNN+Mahalanobis OOD</div></div>
      <div class="kpis">
        <div class="kpi"><div class="lbl">Terminal BGE+a_num OOD AUC</div><div class="val">{full['bench_b_terminal_ood_auc']:.4f}</div><div class="sub">对比 Phase 3 裸 BGE 0.5094</div></div>
        <div class="kpi"><div class="lbl">Visual+Code OOD AUC</div><div class="val">{full['bench_a_visual_ood_auc']:.4f}</div><div class="sub">Cos {full['bench_a_visual_ood_cos']:.4f} · r_eff {full['bench_a_r_eff']:.2f}</div></div>
        <div class="kpi"><div class="lbl">kNN+Mahalanobis OOD AUROC</div><div class="val">{full['bench_a_ood_auroc_knn_maha']:.4f}</div><div class="sub">对比 M2 集成 0.5535 (红线 0.60)</div></div>
        <div class="kpi"><div class="lbl">M1 120 对反事实零样本迁移</div><div class="val">{full['bench_c_m1_cf120_zeroshot_acc']:.4f}</div><div class="sub">训练集 0 条 M1 样本 (纯零样本盲测)</div></div>
      </div>
      <table>
        <thead><tr><th>变体 / 消融组</th><th>Visual OOD AUC</th><th>Terminal OOD AUC</th><th>OOD 不确定性 AUROC (kNN)</th><th>r_eff</th><th>M1 CF-120 零样本</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
      <div class="note">
        <b>诚实科学说明：</b>全部 5 组变体在严格相同种子（42）、轮数与零泄漏切分下训练。M1 反事实 120 对（<code>m1_counterfactual_120pairs.jsonl</code>）<b>零条进入训练</b>，用于检验纯结构 <code>contract_12</code> 与多模态表征的零样本泛化边界。
      </div>
    </body></html>"""
    hp = out_png.with_suffix(".html")
    hp.write_text(html, encoding="utf-8")
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=1680,780", f"--screenshot={out_png}", hp.resolve().as_uri()], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    hp.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Load Visual+Code V2.6 corpus (strict OOD split)
    v_npz = np.load(REPO_ROOT / "data" / "spatial_rollout_v26_corpus.npz")
    v_sg = torch.tensor(v_npz["state_globals"].astype(np.float32))
    eh = v_npz["edge_hunks"].astype(np.float32)
    ehm = v_npz["edge_hunk_mask"].astype(bool)
    hm_f = ehm.astype(np.float32)[:, :, None]
    v_act = torch.tensor((eh * hm_f).sum(axis=1) / np.maximum(1.0, hm_f.sum(axis=1)))
    v_topo = torch.tensor(v_npz["edge_topo"].astype(np.float32))
    v_es = v_npz["edge_s"]
    v_et = v_npz["edge_t"]
    v_br = v_npz["edge_broken"].astype(np.float32)
    v_ood = v_npz["edge_ood"].astype(bool)

    # Load Terminal+Code BGE corpus (with a_num structural features!)
    b_npz = np.load(REPO_ROOT / "data" / "github_commits_bge_clean_v2.npz")
    b_s0 = torch.tensor(b_npz["s_sem"].astype(np.float32))
    b_s1 = torch.tensor(b_npz["s_next_sem"].astype(np.float32))
    b_a_pad = torch.zeros((len(b_s0), 768), dtype=torch.float32)
    b_a_pad[:, :384] = torch.tensor(b_npz["a_sem"].astype(np.float32))
    b_topo_pad = torch.zeros((len(b_s0), 24), dtype=torch.float32)
    b_topo_pad[:, :20] = torch.tensor(b_npz["a_num"].astype(np.float32))
    b_y = torch.tensor(b_npz["y_step"].astype(np.float32))

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    m1_items = _load_m1_pairs_cached(enc)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[V2.7 M3] Running 5-variant strict ablation on {device} (0% M1 leakage) ...", flush=True)
    common = dict(
        v_sg=v_sg, v_act=v_act, v_topo=v_topo, v_es=v_es, v_et=v_et, v_br=v_br, v_ood=v_ood,
        b_s0=b_s0, b_s1=b_s1, b_a_pad=b_a_pad, b_topo_pad=b_topo_pad, b_y=b_y,
        m1_items=m1_items, device=device, epochs=24,
    )
    ablations: dict[str, Any] = {}
    full_m, ablations["full_v27"] = _train_and_eval_variant("full_v27", CodeJEPAV27Config(), use_visual=True, use_terminal=True, **common)
    _, ablations["no_delta_loss"] = _train_and_eval_variant("no_delta_loss", CodeJEPAV27Config(use_delta_loss=False), use_visual=True, use_terminal=True, **common)
    _, ablations["no_sigreg"] = _train_and_eval_variant("no_sigreg", CodeJEPAV27Config(use_sigreg=False), use_visual=True, use_terminal=True, **common)
    _, ablations["visual_only"] = _train_and_eval_variant("visual_only", CodeJEPAV27Config(), use_visual=True, use_terminal=False, **common)
    _, ablations["terminal_only"] = _train_and_eval_variant("terminal_only", CodeJEPAV27Config(), use_visual=False, use_terminal=True, **common)

    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    full_m.save_checkpoint(OUT_CKPT, extra={"version": "v2.7_m3_decomposable", "peak_vram_mb": peak_vram_mb})

    full = ablations["full_v27"]
    vis_uni = ablations["visual_only"]["bench_a_visual_ood_auc"]
    term_uni = ablations["terminal_only"]["bench_b_terminal_ood_auc"]
    report = {
        "preregistration_ref": "docs/v27/preregistration.yaml (commit 831642c)",
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(OUT_CKPT.relative_to(REPO_ROOT)),
        "ablations": ablations,
        "preregistered_m3_checks": {
            "visual_multimodal_delta_vs_unimodal": round(full["bench_a_visual_ood_auc"] - vis_uni, 4),
            "terminal_multimodal_delta_vs_unimodal": round(full["bench_b_terminal_ood_auc"] - term_uni, 4),
            "knn_ood_auroc_beats_m2_05535": bool(full["bench_a_ood_auroc_knn_maha"] > 0.5535),
            "knn_ood_auroc_clears_060_gate": bool(full["bench_a_ood_auroc_knn_maha"] >= 0.60),
            "terminal_auc_beats_phase3_bare_bge_05094": bool(full["bench_b_terminal_ood_auc"] > 0.5094),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _render_m3_card(report, OUT_PNG)
    print("\n=== V2.7 M3 SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
