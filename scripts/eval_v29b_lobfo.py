"""V2.9b: 3-Part Honest Stress Audit:
  1) **CDP Vertical-Clip Fix Verification**: Real headless Edge probe on clean card vs
     `.card { max-height: 22px; overflow: hidden }` (caught blind in V2.9!).
  2) **5-Fold Leave-One-Bug-Family-Out (LOBFO)**: True hard zero-overlap test where EVERY
     fold holds out BOTH the 4 unseen OOD apps (`0%` app overlap) AND an ENTIRE unseen
     bug family (`0%` bug-family overlap!). Warm-starts cleanly from `code_jepa_v27c.pt`
     each fold to measure real unseen-family generalization without any leakage!
  3) **Real OSS `unittest` Replay (`more-itertools`)**: Executes the actual sealed repo's
     real stdlib unit-test suite in-place (read-only) to verify zero-Docker real execution.

Saves (additive):
  - `docs/v29/v29b_lobfo_audit.json`
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v27_m4c_real_patches import _static_rule_diff_risk  # noqa: E402
from jepa_world_model.v27_observer import probe_web_dir_with_cdp  # noqa: E402
from jepa_world_model.v27_world_model import CONTRACT_ACTION_DIM, CodeJEPAV27  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402
from train_v28_broad_fullstack import OMNI_EMB_CACHE, OMNI_STRUCT_CACHE, _load_jsonl  # noqa: E402

CORPUS_JSONL = REPO_ROOT / "data" / "v29_exec_fullstack_corpus.jsonl"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
OUT_JSON = REPO_ROOT / "docs" / "v29" / "v29b_lobfo_audit.json"

LOBFO_FAMILIES = [
    "bug_fe_drop_click_listener",
    "bug_fe_empty_handler",
    "bug_fe_wrong_dom_id",
    "bug_be_api_key_rename",
    "bug_be_silent_except_pass",
]


def _verify_vertical_clip_probe() -> dict[str, Any]:
    clean_html = (
        "<!doctype html><html><head><style>"
        "body{background:#0b1120;color:#fff;padding:24px}"
        ".card{background:#0f172a;padding:20px;max-width:420px;}"
        "</style></head><body><div class='card'><h1>OK</h1><p>Line 1</p><p>Line 2</p><button data-jepa-probe>Go</button></div></body></html>"
    )
    clip_html = clean_html.replace("max-width:420px;", "max-width:420px;max-height:22px;overflow:hidden;")
    res = {}
    for k, h in (("clean_card", clean_html), ("vertical_clipped_card", clip_html)):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "index.html").write_text(h, encoding="utf-8")
            pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
        dm = pr.get("dom") or {}
        res[k] = {
            "overflow_clipped": bool(dm.get("overflow_clipped")),
            "clipped_element_count": int(dm.get("clipped_element_count", 0)),
        }
    res["fix_verified"] = (not res["clean_card"]["overflow_clipped"]) and res["vertical_clipped_card"]["overflow_clipped"]
    return res


def _run_real_oss_unittest() -> dict[str, Any]:
    repo = REPO_ROOT / "data" / "sealed_external" / "more-itertools__more-itertools"
    if not (repo / "tests").exists():
        return {"skipped": True}
    t0 = time.time()
    try:
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_more.py"],
            cwd=str(repo), capture_output=True, text=True, timeout=45,
        )
        tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
        return {
            "repo": "more-itertools/more-itertools",
            "returncode": r.returncode,
            "elapsed_sec": round(time.time() - t0, 2),
            "summary_tail": tail,
        }
    except Exception as e:
        return {"repo": "more-itertools/more-itertools", "returncode": -1, "error": str(e)[:120]}


def main() -> None:
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[V2.9b 1/3] Verifying Edge CDP element-level vertical clip probe ...", flush=True)
    clip_check = _verify_vertical_clip_probe()
    print(f"  {json.dumps(clip_check)}", flush=True)

    print("[V2.9b 2/3] Running 5-fold Leave-One-Bug-Family-Out (0% app & 0% bug-family overlap) ...", flush=True)
    rows = _load_jsonl(CORPUS_JSONL)
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    embs = enc.encode_texts([r["diff"][:1600] for r in rows], batch_size=64).astype(np.float32)
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    d0s = np.asarray([r["dom_0"] for r in rows], dtype=np.float32)
    d1s = np.asarray([r["dom_1"] for r in rows], dtype=np.float32)
    tps = np.asarray([r["topo_24"] for r in rows], dtype=np.float32)
    ys = np.asarray([float(r["exec_fail"]) for r in rows], dtype=np.float32)
    rls = np.asarray([_static_rule_diff_risk(r["diff"]) for r in rows], dtype=np.float32)

    c_struct = np.load(OMNI_STRUCT_CACHE, allow_pickle=False)
    c_old_emb = torch.tensor(np.load(OMNI_EMB_CACHE)["embs"].astype(np.float32))
    c_old_tp = torch.tensor(c_struct["topo"].astype(np.float32))
    c_old_y = torch.tensor(c_struct["y_logic"].astype(np.float32))
    old_tr = np.where(~c_struct["is_ood"].astype(bool))[0]
    zero_c = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32)

    m_base, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_base = m_base.to(device).eval()

    fold_results: list[dict[str, Any]] = []
    for fam in LOBFO_FAMILIES:
        # Train ONLY on `train` split apps AND exclude ENTIRE `fam`!
        tr_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train" and r["mutation"] != fam], dtype=int)
        # Test on `ood` split apps: ONLY clean edits (y==0) vs HELD-OUT unseen bug family `fam` (y==1)!
        te_clean = np.asarray([i for i, r in enumerate(rows) if r["split"] == "ood" and r["exec_fail"] == 0], dtype=int)
        te_fam = np.asarray([i for i, r in enumerate(rows) if r["split"] == "ood" and r["mutation"] == fam], dtype=int)
        te_all = np.concatenate([te_clean, te_fam])
        te_y = np.concatenate([np.zeros(len(te_clean)), np.ones(len(te_fam))])

        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2)
        steps = 220
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

        e_t_all = torch.tensor(embs)
        d0_t_all = torch.tensor(d0s)
        d1_t_all = torch.tensor(d1s)
        tp_t_all = torch.tensor(tps)
        y_t_all = torch.tensor(ys)

        model.train()
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ifs = rng.choice(tr_idx, size=48, replace=False)
                res_fs = model.compute_loss(
                    code_0=e_t_all[ifs].to(device), dom_0=d0_t_all[ifs].to(device),
                    code_1=e_t_all[ifs].to(device), dom_1=d1_t_all[ifs].to(device),
                    act_text=e_t_all[ifs].to(device), topo=tp_t_all[ifs].to(device),
                    contract=zero_c.expand(len(ifs), -1).to(device),
                    event_label=y_t_all[ifs].to(device), event_modality="code", compute_state_loss=True,
                )
                ic = rng.choice(old_tr, size=128, replace=False)
                res_c = model.compute_loss(
                    code_0=c_old_emb[ic].to(device), act_text=c_old_emb[ic].to(device),
                    topo=c_old_tp[ic].to(device), contract=zero_c.expand(len(ic), -1).to(device),
                    event_label=c_old_y[ic].to(device), event_modality="code", compute_state_loss=False,
                )
                loss = 0.5 * res_fs["loss"] + 0.5 * res_c["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema((st + 1) / steps)

        model.eval()
        with torch.no_grad():
            p_v29 = model.predict(
                code=e_t_all[te_all].to(device), dom=d0_t_all[te_all].to(device),
                act_text=e_t_all[te_all].to(device), topo=tp_t_all[te_all].to(device),
                contract=zero_c.expand(len(te_all), -1).to(device), event_modality="code",
            )["event_risk"].cpu().numpy()
            p_v27c = m_base.predict(
                code=e_t_all[te_all].to(device), act_text=e_t_all[te_all].to(device),
                topo=tp_t_all[te_all].to(device), contract=zero_c.expand(len(te_all), -1).to(device),
                event_modality="code",
            )["event_risk"].cpu().numpy()

        auc_29 = round(float(roc_auc_score(te_y, p_v29)), 4)
        auc_27 = round(float(roc_auc_score(te_y, p_v27c)), 4)
        auc_rl = round(float(roc_auc_score(te_y, rls[te_all])), 4)
        clean_m = round(float(p_v29[: len(te_clean)].mean()), 4)
        fam_m = round(float(p_v29[len(te_clean) :].mean()), 4)
        rec = {
            "held_out_family": fam,
            "n_clean": int(len(te_clean)),
            "n_bug": int(len(te_fam)),
            "static_rule_auc": auc_rl,
            "v27c_auc": auc_27,
            "v29_lobfo_auc": auc_29,
            "v29_clean_mean_risk": clean_m,
            "v29_unseen_bug_mean_risk": fam_m,
            "risk_margin": round(fam_m - clean_m, 4),
        }
        fold_results.append(rec)
        print(
            f"  [LOBFO {fam:28s}] rule={auc_rl:.4f} v27c={auc_27:.4f} v29={auc_29:.4f} "
            f"(clean={clean_m:.3f} vs bug={fam_m:.3f})",
            flush=True,
        )

    print("[V2.9b 3/3] Executing real OSS stdlib unittest suite (more-itertools) ...", flush=True)
    oss_exec = _run_real_oss_unittest()
    print(f"  {json.dumps(oss_exec)}", flush=True)

    mean_29 = round(float(np.mean([f["v29_lobfo_auc"] for f in fold_results])), 4)
    mean_27 = round(float(np.mean([f["v27c_auc"] for f in fold_results])), 4)
    mean_rl = round(float(np.mean([f["static_rule_auc"] for f in fold_results])), 4)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "cdp_vertical_clip_fix_verification": clip_check,
        "lobfo_5fold_summary": {
            "mean_static_rule_auc": mean_rl,
            "mean_v27c_auc": mean_27,
            "mean_v29_lobfo_auc": mean_29,
            "lift_vs_v27c": round(mean_29 - mean_27, 4),
            "lift_vs_static_rule": round(mean_29 - mean_rl, 4),
        },
        "lobfo_folds": fold_results,
        "real_oss_unittest_replay": oss_exec,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.9b LOBFO & REAL EXEC AUDIT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
