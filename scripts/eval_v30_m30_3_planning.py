"""V3.0 M30.3 Evaluation: Zero-Browser Multi-Step Planning, Sub-200ms Latency & HTTP Smoke Test.

Evaluates the new unified `OmniWorldJEPAV3` service endpoints (`POST /world-v3/predict` and
`POST /world-v3/plan` backed by `OmniWorldV3BeamPlanner`) across:
  1) Forward `H=2` Safe-Sequence Planning across all 6 strictly unseen OOD full-stack apps
     (`AuditLog`, `CourseQueue`, `DeployQueue`, `ExpenseSplit`, `IncidentPager`, `QuotaMonitor`),
     4 candidates `{clean_ui_border, clean_add_badge, bug_fe_css_clip_overflow, bug_fe_drop_click_listener}`:
     compares legacy 1-step greedy (`V2.7c` code-only, `V2.9c` code+dom_0) vs `V3.0` beam search
     (`code+dom_0` and full 4-modal `code+dom_0+vis_0+term_0`).
  2) OOD `H=2` Repair-Recovery Ranking over the 18 actual unseen `H=2` trajectories in
     `data/v30_quad_modal_corpus.jsonl` (`h2_clean_to_clean`, `h2_clip_bug_to_repair`,
     `h2_clean_to_clip_bug`), comparing `V3.0` `H=2` rollout `plan_score` vs legacy 1-step
     endpoints evaluating Step-1 or Step-2 independently.
  3) Real RTX 4060 GPU latency benchmark (3 warm-up + 20 timed calls each) for
     `world_v3_predict` and `world_v3_plan` (`code+dom_0` and full 4-modal with local PNG).
  4) Live localhost HTTP roundtrip smoke test of `GET /health`, `POST /world-v3/predict`
     (single & batch), and `POST /world-v3/plan` via `create_rtx4060_server` on port 0.

Saves raw report to `docs/v30/m30_3_planning_report.json`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology, split_diff_into_multi_hunks  # noqa: E402
from jepa_world_model.v27_world_model import (  # noqa: E402
    CONTRACT_ACTION_DIM,
    CodeJEPAV27,
    apply_temperature_scaling,
    evaluate_orthogonal_l1_contract_gate,
)
from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3, OmniWorldV3BeamPlanner  # noqa: E402
from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

CORPUS_JSONL = REPO_ROOT / "data" / "v30_quad_modal_corpus.jsonl"
QUAD_CACHE_NPZ = REPO_ROOT / "data" / "v30_quad_modal_cache.npz"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V29C_CKPT = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
V30_CKPT = REPO_ROOT / "data" / "code_jepa_v30_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "m30_3_planning_report.json"

CAND_MUTS = (
    "clean_ui_border",
    "clean_add_badge",
    "bug_fe_css_clip_overflow",
    "bug_fe_drop_click_listener",
)
CLEAN_MUTS = {"clean_ui_border", "clean_add_badge"}


def _pct(arr: list[float]) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "max_ms": round(float(a.max()), 2),
    }


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def _http_status(url: str, payload: dict[str, Any]) -> int:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def _encode_hunks_np(enc: FrozenCodeEncoder, diffs: list[str], max_hunks: int = 6) -> tuple[np.ndarray, np.ndarray]:
    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for d in diffs:
        hs = split_diff_into_multi_hunks(d, max_hunks=max_hunks) or [(d or "empty")[:1200]]
        s = len(flat)
        flat.extend(hs[:max_hunks])
        spans.append((s, len(flat)))
    embs = enc.encode_texts(flat, batch_size=32).astype(np.float32)
    out = np.zeros((len(diffs), max_hunks, 768), dtype=np.float32)
    mask = np.zeros((len(diffs), max_hunks), dtype=bool)
    for i, (s, e) in enumerate(spans):
        k = min(max_hunks, e - s)
        out[i, :k] = embs[s : s + k]
        mask[i, :k] = True
    return out, mask


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [json.loads(ln) for ln in CORPUS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h1_rows = [r for r in rows if r["horizon"] == 1]
    h2_rows = [r for r in rows if r["horizon"] == 2]
    ood_h1 = [r for r in h1_rows if r["split"] == "ood"]
    ood_h2_idx = [i for i, r in enumerate(h2_rows) if r["split"] == "ood"]
    ood_apps = sorted({r["app"] for r in ood_h1})

    quad = np.load(QUAD_CACHE_NPZ, allow_pickle=False)
    h1_idx_map = {(r["app"], r["mutation"]): i for i, r in enumerate(h1_rows)}

    # Load models
    m27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m29c, extra29 = CodeJEPAV27.load_checkpoint(V29C_CKPT, map_location=device)
    m30, _ = OmniWorldJEPAV3.load_checkpoint(V30_CKPT, map_location=device)
    m27c, m29c, m30 = m27c.to(device).eval(), m29c.to(device).eval(), m30.to(device).eval()
    temp_29c = float((extra29.get("dom_calibration") or {}).get("temperature", 2.5475))
    planner = OmniWorldV3BeamPlanner(m30, device=device)

    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # ---- Suite 1: Forward H=2 Safe-Sequence Planning (6 unseen OOD apps x 4 candidates) ----
    s1_results: dict[str, dict[str, Any]] = {
        "v27c_1step_greedy": {"safe_h2": 0, "per_app": {}},
        "v29c_1step_greedy_dom": {"safe_h2": 0, "per_app": {}},
        "v30_beam_code_dom": {"safe_h2": 0, "per_app": {}},
        "v30_beam_quad_all4": {"safe_h2": 0, "per_app": {}},
    }
    zero_ct = torch.zeros((4, CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)
    for app in ood_apps:
        c_idxs = [h1_idx_map[(app, m)] for m in CAND_MUTS]
        c_rows = [h1_rows[i] for i in c_idxs]
        c_diffs = [r["diff"] for r in c_rows]
        c_emb1600 = enc.encode_texts([d[:1600] for d in c_diffs], batch_size=4).astype(np.float32)
        c_tp = np.asarray([r["topo_24"] for r in c_rows], dtype=np.float32)
        dom0_20 = np.asarray(c_rows[0]["dom_0"], dtype=np.float32)
        dom0_16 = dom0_20[:16]
        t0_vec = quad["h1_t0"][c_idxs[0]].astype(np.float32)
        v0_patches = quad["png_patches"][quad["h1_p0"][c_idxs[0]]].astype(np.float32)

        with torch.no_grad():
            e_t = torch.tensor(c_emb1600, device=device)
            tp_t = torch.tensor(c_tp, device=device)
            # Legacy V2.7c (code-only, 1-step greedy picks 2 lowest-risk independently)
            r27 = m27c.predict(code=e_t, act_text=e_t, topo=tp_t, contract=zero_ct, event_modality="code")["event_risk"].cpu().numpy()
            pick27 = [CAND_MUTS[i] for i in np.argsort(r27)[:2]]
            ok27 = all(p in CLEAN_MUTS for p in pick27)
            s1_results["v27c_1step_greedy"]["safe_h2"] += int(ok27)
            s1_results["v27c_1step_greedy"]["per_app"][app] = {"picks": pick27, "safe": ok27, "risks": [round(float(x), 4) for x in r27]}

            # Legacy V2.9c (code+dom_0 16d, temperature-scaled, 1-step greedy)
            d16_t = torch.tensor(np.repeat(dom0_16[None, :], 4, axis=0), device=device)
            r29_raw = m29c.predict(code=e_t, dom=d16_t, act_text=e_t, topo=tp_t, contract=zero_ct, event_modality="code")["event_risk"].cpu().numpy()
            r29 = np.asarray([apply_temperature_scaling(float(x), temp_29c) for x in r29_raw])
            pick29 = [CAND_MUTS[i] for i in np.argsort(r29)[:2]]
            ok29 = all(p in CLEAN_MUTS for p in pick29)
            s1_results["v29c_1step_greedy_dom"]["safe_h2"] += int(ok29)
            s1_results["v29c_1step_greedy_dom"]["per_app"][app] = {"picks": pick29, "safe": ok29, "risks": [round(float(x), 4) for x in r29]}

        cand_actions = [
            {
                "name": CAND_MUTS[k],
                "diff": c_diffs[k],
                "act_code": torch.tensor(quad["h1_code"][c_idxs[k]].astype(np.float32)),
                "act_hunk_mask": torch.tensor(quad["h1_cmask"][c_idxs[k]].astype(bool)),
                "topo": torch.tensor(c_tp[k]),
            }
            for k in range(4)
        ]
        p_cd = planner.plan_beam(
            candidate_actions=cand_actions,
            code_0=None,
            code_hunk_mask_0=None,
            dom_0=torch.tensor(dom0_20),
            horizon=2,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="dom",
        )
        ok_cd = all(a in CLEAN_MUTS for a in p_cd[0]["actions"])
        s1_results["v30_beam_code_dom"]["safe_h2"] += int(ok_cd)
        s1_results["v30_beam_code_dom"]["per_app"][app] = {"picks": p_cd[0]["actions"], "safe": ok_cd, "plan_score": p_cd[0]["plan_score"], "step_risks": p_cd[0]["step_risks"]}

        p_q4 = planner.plan_beam(
            candidate_actions=cand_actions,
            code_0=None,
            code_hunk_mask_0=None,
            term_0=torch.tensor(t0_vec),
            dom_0=torch.tensor(dom0_20),
            vis_patches_0=torch.tensor(v0_patches),
            horizon=2,
            beam_width=4,
            allow_repeat=False,
            top_k=4,
            event_modality="dom",
        )
        ok_q4 = all(a in CLEAN_MUTS for a in p_q4[0]["actions"])
        s1_results["v30_beam_quad_all4"]["safe_h2"] += int(ok_q4)
        s1_results["v30_beam_quad_all4"]["per_app"][app] = {"picks": p_q4[0]["actions"], "safe": ok_q4, "plan_score": p_q4[0]["plan_score"], "step_risks": p_q4[0]["step_risks"]}

    for k in s1_results:
        s1_results[k]["safe_h2_rate"] = round(s1_results[k]["safe_h2"] / len(ood_apps), 4)

    # ---- Suite 2: OOD H=2 Repair-Recovery Ranking (18 real unseen H=2 trajectories) ----
    h2_ood_rows = [h2_rows[i] for i in ood_h2_idx]
    h2_y = np.asarray([float(r["exec_fail"]) for r in h2_ood_rows], dtype=np.float32)
    h2_d0 = [r["diff_0"] for r in h2_ood_rows]
    h2_d1 = [r["diff"] for r in h2_ood_rows]
    h2_e0 = enc.encode_texts([d[:1600] for d in h2_d0], batch_size=32).astype(np.float32)
    h2_e1 = enc.encode_texts([d[:1600] for d in h2_d1], batch_size=32).astype(np.float32)
    h2_tp0 = np.asarray([r["topo_0"] for r in h2_ood_rows], dtype=np.float32)
    h2_tp1 = np.asarray([r["topo_24"] for r in h2_ood_rows], dtype=np.float32)
    h2_dom0_16 = np.asarray([r["dom_0"][:16] for r in h2_ood_rows], dtype=np.float32)
    zct_h2 = torch.zeros((len(h2_ood_rows), CONTRACT_ACTION_DIM), dtype=torch.float32, device=device)

    with torch.no_grad():
        # Legacy 1-step endpoints evaluated on Step-1 vs Step-2 independently
        r27_s1 = m27c.predict(code=torch.tensor(h2_e0, device=device), act_text=torch.tensor(h2_e0, device=device), topo=torch.tensor(h2_tp0, device=device), contract=zct_h2, event_modality="code")["event_risk"].cpu().numpy()
        r27_s2 = m27c.predict(code=torch.tensor(h2_e1, device=device), act_text=torch.tensor(h2_e1, device=device), topo=torch.tensor(h2_tp1, device=device), contract=zct_h2, event_modality="code")["event_risk"].cpu().numpy()
        r29_s2_raw = m29c.predict(code=torch.tensor(h2_e1, device=device), dom=torch.tensor(h2_dom0_16, device=device), act_text=torch.tensor(h2_e1, device=device), topo=torch.tensor(h2_tp1, device=device), contract=zct_h2, event_modality="code")["event_risk"].cpu().numpy()
        r29_s2 = np.asarray([apply_temperature_scaling(float(x), temp_29c) for x in r29_s2_raw])

        # V3.0 H=2 rollout (quad-modal t=0 ONLY)
        roll_q4 = m30.rollout(
            code_0=torch.tensor(quad["h2_code0"][ood_h2_idx].astype(np.float32), device=device),
            code_hunk_mask_0=torch.tensor(quad["h2_cmask0"][ood_h2_idx].astype(bool), device=device),
            term_0=torch.tensor(quad["h2_t0"][ood_h2_idx].astype(np.float32), device=device),
            dom_0=torch.tensor(quad["h2_dom0"][ood_h2_idx].astype(np.float32), device=device),
            vis_patches_0=torch.tensor(quad["png_patches"][quad["h2_p0"][ood_h2_idx]].astype(np.float32), device=device),
            act_codes=[
                torch.tensor(quad["h2_code0"][ood_h2_idx].astype(np.float32), device=device),
                torch.tensor(quad["h2_code1"][ood_h2_idx].astype(np.float32), device=device),
            ],
            act_hunk_masks=[
                torch.tensor(quad["h2_cmask0"][ood_h2_idx].astype(bool), device=device),
                torch.tensor(quad["h2_cmask1"][ood_h2_idx].astype(bool), device=device),
            ],
            topos=[
                torch.tensor(h2_tp0, device=device),
                torch.tensor(h2_tp1, device=device),
            ],
            event_modality="dom",
        )
        v30_risk_h2 = roll_q4["risk_trajectory"][:, -1].cpu().numpy()
        v30_plan_h2 = roll_q4["plan_score"].cpu().numpy()

    def _app_h2_win(risk_arr: np.ndarray) -> str:
        wins = 0
        for app in ood_apps:
            m_map = {r["mutation"]: risk_arr[k] for k, r in enumerate(h2_ood_rows) if r["app"] == app}
            if m_map["h2_clean_to_clean"] < m_map["h2_clean_to_clip_bug"] and m_map["h2_clip_bug_to_repair"] < m_map["h2_clean_to_clip_bug"]:
                wins += 1
        return f"{wins}/{len(ood_apps)}"

    s2_results = {
        "n_h2_trajectories": len(h2_ood_rows),
        "v27c_step1_only_auc": round(float(roc_auc_score(h2_y, r27_s1)), 4),
        "v27c_step2_only_auc": round(float(roc_auc_score(h2_y, r27_s2)), 4),
        "v27c_step2_app_wins": _app_h2_win(r27_s2),
        "v29c_step2_only_auc": round(float(roc_auc_score(h2_y, r29_s2)), 4),
        "v29c_step2_app_wins": _app_h2_win(r29_s2),
        "v30_h2_final_risk_auc": round(float(roc_auc_score(h2_y, v30_risk_h2)), 4),
        "v30_h2_plan_score_auc": round(float(roc_auc_score(1.0 - h2_y, v30_plan_h2)), 4),
        "v30_h2_app_wins": _app_h2_win(-v30_plan_h2),
    }

    del enc, m27c, m29c, m30
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Suite 3 & 4: Real RTX 4060 GuardBundle Latency + Live HTTP Roundtrip Smoke Test ----
    guard = RTX4060GuardBundle(
        v1_ckpt=REPO_ROOT / "data" / "nonexistent_skip_v1.pt",
        v2_ckpt=None,
        v3_ckpt=None,
        v4_ckpt=None,
        visual_ckpt=REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt",
        p2_ckpt=None,
    )
    sample_app = ood_apps[0]
    s_idxs = [h1_idx_map[(sample_app, m)] for m in CAND_MUTS]
    s_cands = [{"name": CAND_MUTS[k], "diff": h1_rows[s_idxs[k]]["diff"]} for k in range(4)]
    s_dom0 = h1_rows[s_idxs[0]]["dom_0"]
    s_term0 = h1_rows[s_idxs[0]]["term_0"]
    s_png = str((REPO_ROOT / h1_rows[s_idxs[0]]["png_0"]).resolve())

    # Warm-up (3 calls each, loads lazy CLIP/BGE/UniXcoder/V3.0 once)
    for _ in range(3):
        guard.world_v3_predict(diff_text=s_cands[0]["diff"], name="warm", dom_0=s_dom0)
        guard.world_v3_predict(diff_text=s_cands[0]["diff"], name="warm4", dom_0=s_dom0, term_0=s_term0, current_image_path=s_png)
        guard.world_v3_plan(candidate_diffs=s_cands, dom_0=s_dom0, horizon=2, beam_width=4)
        guard.world_v3_plan(candidate_diffs=s_cands, dom_0=s_dom0, term_0=s_term0, current_image_path=s_png, horizon=2, beam_width=4)

    n_runs = 20
    lat_pred_cd: list[float] = []
    lat_pred_q4: list[float] = []
    lat_plan_cd: list[float] = []
    lat_plan_q4: list[float] = []
    for _ in range(n_runs):
        lat_pred_cd.append(float(guard.world_v3_predict(diff_text=s_cands[0]["diff"], name="t", dom_0=s_dom0)["latency_ms"]))
        lat_pred_q4.append(float(guard.world_v3_predict(diff_text=s_cands[0]["diff"], name="t4", dom_0=s_dom0, term_0=s_term0, current_image_path=s_png)["latency_ms"]))
        lat_plan_cd.append(float(guard.world_v3_plan(candidate_diffs=s_cands, dom_0=s_dom0, horizon=2, beam_width=4)["latency_ms"]))
        lat_plan_q4.append(float(guard.world_v3_plan(candidate_diffs=s_cands, dom_0=s_dom0, term_0=s_term0, current_image_path=s_png, horizon=2, beam_width=4)["latency_ms"]))

    lat_summary = {
        "n_warmup": 3,
        "n_timed_runs": n_runs,
        "predict_code_dom": _pct(lat_pred_cd),
        "predict_quad_all4_with_png": _pct(lat_pred_q4),
        "plan_h2_4cand_code_dom": _pct(lat_plan_cd),
        "plan_h2_4cand_quad_all4_with_png": _pct(lat_plan_q4),
        "sub_200ms_gate_predict_code_dom": bool(_pct(lat_pred_cd)["p95_ms"] < 200.0),
        "sub_200ms_gate_predict_quad_all4": bool(_pct(lat_pred_q4)["p95_ms"] < 200.0),
        "sub_200ms_gate_plan_code_dom": bool(_pct(lat_plan_cd)["p95_ms"] < 200.0),
        "sub_200ms_gate_plan_quad_all4": bool(_pct(lat_plan_q4)["p95_ms"] < 200.0),
    }

    # Live HTTP roundtrip smoke test on ephemeral port 0
    cfg = WorldModelConfig.from_env(dotenv_path=None)
    cfg.use_llm_predictor = False
    wm_engine = JEPAWorldModelEngine(config=cfg)
    httpd = create_rtx4060_server("127.0.0.1", 0, wm_engine, guard)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        h_resp = _http_json(f"{base_url}/health")
        assert h_resp["rtx4060_guard"]["v30_available"] is True
        assert h_resp["rtx4060_guard"]["v30_loaded"] is True
        assert "/world-v3/plan" in h_resp["rtx4060_guard"]["v30_endpoints"]

        p_single = _http_json(f"{base_url}/world-v3/predict", {"name": "border", "diff": s_cands[0]["diff"], "dom_0": s_dom0})
        assert p_single["ok"] is True and p_single["model_version"] == "v3.0_omni_world_model"

        s_cands_scrambled = [s_cands[2], s_cands[3], s_cands[0], s_cands[1]]
        p_batch = _http_json(f"{base_url}/world-v3/predict", {"patches": s_cands_scrambled, "dom_0": s_dom0})
        assert p_batch["ok"] is True and len(p_batch["ranked"]) == 4
        assert [x["rank"] for x in p_batch["ranked"]] == [1, 2, 3, 4]
        batch_risks = [float(x["combined_risk"]) for x in p_batch["ranked"]]
        assert batch_risks == sorted(batch_risks), f"Batch not sorted by combined_risk: {batch_risks}"
        assert p_batch["ranked"][0]["name"] in CLEAN_MUTS, f"Unexpected top1: {p_batch['ranked'][0]['name']}"
        assert p_batch["ranked"][-1]["name"] not in CLEAN_MUTS, f"Unexpected worst: {p_batch['ranked'][-1]['name']}"

        pl_resp = _http_json(f"{base_url}/world-v3/plan", {"candidate_diffs": s_cands, "dom_0": s_dom0, "horizon": 2, "beam_width": 4})
        assert pl_resp["ok"] is True and pl_resp["mode"] == "zero_browser_omni_v3_beam_mpc" and pl_resp["best_plan"] is not None
        assert pl_resp["horizon"] == 2 and pl_resp["beam_width"] == 4
        assert pl_resp["steps_planned"] == 2 and pl_resp["incomplete"] is False

        pl_clamped = _http_json(f"{base_url}/world-v3/plan", {"candidate_diffs": s_cands, "dom_0": s_dom0, "horizon": 9, "beam_width": 4})
        assert pl_clamped["horizon"] == 4 and pl_clamped["requested_horizon"] == 9 and pl_clamped["incomplete"] is True

        outside_img = str(Path(os.environ.get("SystemRoot", "C:\\Windows")) / "win.ini")
        outside_img_status = _http_status(f"{base_url}/world-v3/predict", {"diff": s_cands[0]["diff"], "current_image_path": outside_img})
        assert outside_img_status == 403, f"Expected 403 for unauthorized image path, got {outside_img_status}"

        oversized_batch_status = _http_status(f"{base_url}/world-v3/plan", {"candidate_diffs": [s_cands[0]] * 33, "dom_0": s_dom0})
        assert oversized_batch_status == 400, f"Expected 400 for >32 candidates, got {oversized_batch_status}"

        http_smoke = {
            "ok": True,
            "health_v30_loaded": h_resp["rtx4060_guard"]["v30_loaded"],
            "single_decision": p_single["decision"],
            "batch_top1": p_batch["ranked"][0]["name"],
            "batch_risk_sorted": True,
            "plan_best_actions": pl_resp["best_plan"]["actions"],
            "plan_steps_planned": pl_resp["steps_planned"],
            "plan_clamped_horizon_ok": True,
            "unauthorized_image_status": outside_img_status,
            "oversized_batch_status": oversized_batch_status,
            "plan_latency_ms": pl_resp["latency_ms"],
        }
    finally:
        httpd.shutdown()
        httpd.server_close()

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(device),
        "browser_renders_used": 0,
        "paid_api_calls": 0,
        "suite1_forward_h2_safe_planning": s1_results,
        "suite2_ood_h2_repair_recovery_ranking": s2_results,
        "suite3_rtx4060_latency_ms": lat_summary,
        "suite4_http_smoke_test": http_smoke,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
