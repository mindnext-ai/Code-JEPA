"""Build Zero-Truncation Spatial-Hunk Visual-Code Corpus for Spatial-Hunk True-JEPA V2.

Zero waste / zero leakage design:
  1. Reuses ALL cached real GitHub page PNGs in `data/_github_ui_png_cache/` (zero Edge re-rendering!)
     with the EXACT same 0%-overlap OOD split (17 unseen OOD apps vs 52 train apps).
  2. Adds 18 training-only inline-`<style>` SaaS dashboard SPAs (`app_idx` 0..17, rendered once into
     `data/_saas_ui_png_cache/`) so the world model natively observes long inline `<style>` additions/
     deletions as well as external `<link rel="stylesheet">` edits. Apps 18..23 and the brand-new
     29 KB `arm1_vanilla.html` GPU Cluster Console remain 100% unseen!
  3. Encodes every rendered image into:
       - `state_patches`: `(N_states, 50, 768)` float16 (`[CLS]` + 7x7 spatial tokens)
       - `state_globals`: `(N_states, 512)` float32 (CLIP projection space)
  4. Keeps 100% FULL UN-TRUNCATED unified diffs (no `[:1800]` cutoff!):
       - Extracts 24-dim structural topology `topo_feats` from 100% of the diff
       - Splits arbitrarily large diffs into up to `M=12` head/mid/tail hunks encoded by UniXcoder-768
  5. Reuses the exact `pos_anchor` and `neg_anchor` vectors from `data/github_true_jepa_visual_corpus.npz`
     for strictly apples-to-apples V1 vs V2 evaluation.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import sys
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

from build_github_true_jepa_visual_corpus import (  # noqa: E402
    _make_variants as _make_github_variants,
    _unified_diff,
    discover_github_pages,
)
from build_true_jepa_visual_transitions import _render_app_state  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor, render_markup_to_png  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

GH_PNG_CACHE = REPO_ROOT / "data" / "_github_ui_png_cache"
SAAS_PNG_CACHE = REPO_ROOT / "data" / "_saas_ui_png_cache"
OUT_NPZ = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus.npz"
OUT_META = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus_meta.json"
MAX_HUNKS = 12


def _safe_gh_name(skey: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", skey)[:110] + ".png"


def main() -> None:
    t0 = time.time()
    SAAS_PNG_CACHE.mkdir(parents=True, exist_ok=True)

    rendered_imgs: dict[str, Image.Image] = {}
    transitions: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Load cached Real GitHub Open-Source Apps (preserving exact OOD split!)
    # ------------------------------------------------------------------
    gh_pages = discover_github_pages()
    gh_loaded = 0
    for p_idx, p in enumerate(gh_pages):
        try:
            raw = p["html_path"].read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if len(raw) < 120:
            continue
        pid = p["project_id"]
        vd = _make_github_variants(raw, pid)
        fname = p["html_path"].name
        is_ood = bool(p["is_ood"])

        avail: set[str] = set()
        for vn in vd:
            skey = f"{pid}::{vn}"
            png_p = GH_PNG_CACHE / _safe_gh_name(skey)
            if png_p.exists() and png_p.stat().st_size > 1000:
                full_key = f"gh::{skey}"
                if full_key not in rendered_imgs:
                    with Image.open(png_p) as im:
                        rendered_imgs[full_key] = im.convert("RGB").copy()
                avail.add(vn)
        gh_loaded += 1

        pair_defs = [
            ("orig", "restyle", "clean_restyle", 0),
            ("orig", "header", "clean_header", 0),
            ("header", "both_good", "clean_accent", 0),
            ("orig", "bug_strip_css", "bug_strip_css", 1),
            ("orig", "bug_clip", "bug_clip", 1),
            ("orig", "bug_blank", "bug_blank", 1),
            ("orig", "bug_overlap", "bug_overlap", 1),
            ("header", "bug_clip", "header_to_clip", 1),
            ("header", "bug_blank", "header_to_blank", 1),
            ("restyle", "bug_strip_css", "restyle_to_strip", 1),
            ("bug_strip_css", "orig", "fix_strip_css", 0),
            ("bug_clip", "orig", "fix_clip", 0),
            ("bug_blank", "orig", "fix_blank", 0),
            ("bug_overlap", "orig", "fix_overlap", 0),
        ]
        for a_n, b_n, kind, is_broken in pair_defs:
            if a_n in avail and b_n in avail:
                full_diff = _unified_diff(vd[a_n], vd[b_n], fname)
                if len(full_diff) >= 20:
                    transitions.append({
                        "source": "github",
                        "project_id": pid,
                        "app_id": p_idx,
                        "is_ood": is_ood,
                        "s_k": f"gh::{pid}::{a_n}",
                        "t_k": f"gh::{pid}::{b_n}",
                        "diff": full_diff,
                        "kind": kind,
                        "eval_is_broken": is_broken,
                    })

    print(
        f"[SpatialCorpus] Loaded {gh_loaded} GitHub apps ({len(rendered_imgs)} cached PNGs, "
        f"{sum(1 for t in transitions if t['is_ood'])} strictly OOD transitions)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Add 18 Train-Only Inline-<style> SaaS Dashboard SPAs (apps 0..17 only!)
    # ------------------------------------------------------------------
    saas_jobs: list[tuple[str, str, Path]] = []
    saas_states: dict[int, dict[str, str]] = {}
    for app_idx in range(18):  # Strictly exclude 18..23 (OOD) and arm1_vanilla.html!
        s1 = _render_app_state(app_idx, has_kpis=True, has_charts=False, has_table=False)
        s2 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=False)
        s3 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True)
        s_theme = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, theme_shift=4)
        s_blank = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, blank_charts_bug=True)
        s_clip = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, css_clip_bug=True)
        s_nocss = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, strip_css_bug=True)
        # Also include position:absolute overlap variant on inline-style SPA
        s_overlap = s3.replace(
            "</style>",
            "\ndiv, section, table { position: absolute !important; top: 8px !important; left: 8px !important; width: 220px !important; }\n</style>",
        )
        sd = {
            "s1": s1,
            "s2": s2,
            "s3": s3,
            "theme": s_theme,
            "blank": s_blank,
            "clip": s_clip,
            "nocss": s_nocss,
            "overlap": s_overlap,
        }
        saas_states[app_idx] = sd
        for vn, html in sd.items():
            full_key = f"saas::app{app_idx}::{vn}"
            png_p = SAAS_PNG_CACHE / f"saas_app{app_idx}_{vn}.png"
            saas_jobs.append((full_key, html, png_p))

    def _render_saas(job: tuple[str, str, Path]) -> tuple[str, Path]:
        fk, html, out_p = job
        if out_p.exists() and out_p.stat().st_size > 1000:
            return fk, out_p
        for _attempt in range(2):
            try:
                render_markup_to_png(html, out_p, width=800, height=600)
                if out_p.exists() and out_p.stat().st_size > 1000:
                    return fk, out_p
            except Exception:
                continue
        return fk, out_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fk, out_p in pool.map(_render_saas, saas_jobs):
            if out_p.exists() and out_p.stat().st_size > 1000:
                with Image.open(out_p) as im:
                    rendered_imgs[fk] = im.convert("RGB").copy()

    for app_idx, sd in saas_states.items():
        saas_pairs = [
            ("s1", "s2", "add_charts", 0),
            ("s2", "s3", "add_table", 0),
            ("s2", "theme", "theme_upgrade", 0),
            ("s3", "theme", "theme_upgrade", 0),
            ("s2", "blank", "bug_blank_charts", 1),
            ("s2", "clip", "bug_css_clip", 1),
            ("s2", "nocss", "bug_inline_strip_css", 1),
            ("s3", "blank", "bug_blank_charts", 1),
            ("s3", "clip", "bug_css_clip", 1),
            ("s3", "nocss", "bug_inline_strip_css", 1),
            ("s3", "overlap", "bug_overlap", 1),
            ("blank", "s3", "fix_blank", 0),
            ("clip", "s3", "fix_clip", 0),
            ("nocss", "s3", "fix_inline_strip_css", 0),
            ("overlap", "s3", "fix_overlap", 0),
        ]
        for a_n, b_n, kind, is_broken in saas_pairs:
            fa, fb = f"saas::app{app_idx}::{a_n}", f"saas::app{app_idx}::{b_n}"
            if fa in rendered_imgs and fb in rendered_imgs:
                full_diff = _unified_diff(sd[a_n], sd[b_n], f"saas_app{app_idx}.html")
                if len(full_diff) >= 20:
                    transitions.append({
                        "source": "saas_inline_train",
                        "project_id": f"saas:app{app_idx}",
                        "app_id": 1000 + app_idx,
                        "is_ood": False,
                        "s_k": fa,
                        "t_k": fb,
                        "diff": full_diff,
                        "kind": kind,
                        "eval_is_broken": is_broken,
                    })

    state_keys = sorted(rendered_imgs.keys())
    key_to_idx = {k: i for i, k in enumerate(state_keys)}
    print(f"[SpatialCorpus] Total states={len(state_keys)} | Total transitions={len(transitions)}", flush=True)

    # ------------------------------------------------------------------
    # 3. Extract CLIP ViT-B/32 (50x768) Spatial Patches + (512) Globals
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v_pred = VisualUIJEPAPredictor(device=device)
    img_list = [rendered_imgs[k] for k in state_keys]
    state_patches, state_globals = encode_clip_spatial_and_global(
        v_pred.clip,
        v_pred.processor,
        img_list,
        device=device,
        batch_size=32,
    )
    del v_pred
    torch.cuda.empty_cache()

    # Reuse exact anchors from github_true_jepa_visual_corpus.npz for strict apples-to-apples comparison
    gh_npz = np.load(REPO_ROOT / "data" / "github_true_jepa_visual_corpus.npz")
    pos_anchor = gh_npz["pos_anchor"].astype(np.float32)
    neg_anchor = gh_npz["neg_anchor"].astype(np.float32)

    # ------------------------------------------------------------------
    # 4. Zero-Truncation Topology + Multi-Hunk UniXcoder-768 Encoding
    # ------------------------------------------------------------------
    n_tr = len(transitions)
    topo_feats = np.zeros((n_tr, 24), dtype=np.float32)
    hunks_per_tr: list[list[str]] = []
    unique_hunk_texts: list[str] = []
    hunk_text_to_id: dict[str, int] = {}

    for i, tr in enumerate(transitions):
        dtxt = tr["diff"]
        topo_feats[i] = extract_zero_truncation_diff_topology(dtxt)
        hs = split_diff_into_multi_hunks(dtxt, max_hunks=MAX_HUNKS, chunk_chars=700)
        hunks_per_tr.append(hs)
        for h in hs:
            if h not in hunk_text_to_id:
                hunk_text_to_id[h] = len(unique_hunk_texts)
                unique_hunk_texts.append(h)

    print(
        f"[SpatialCorpus] Encoding {len(unique_hunk_texts)} unique hunks across {n_tr} full diffs on RTX 4060 UniXcoder...",
        flush=True,
    )
    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    uniq_embs = code_enc.encode_texts(unique_hunk_texts, batch_size=96).astype(np.float16)

    hunk_embs = np.zeros((n_tr, MAX_HUNKS, 768), dtype=np.float16)
    hunk_mask = np.zeros((n_tr, MAX_HUNKS), dtype=bool)
    for i, hs in enumerate(hunks_per_tr):
        for j, h in enumerate(hs[:MAX_HUNKS]):
            hunk_embs[i, j] = uniq_embs[hunk_text_to_id[h]]
            hunk_mask[i, j] = True

    s_idx = np.array([key_to_idx[tr["s_k"]] for tr in transitions], dtype=np.int32)
    t_idx = np.array([key_to_idx[tr["t_k"]] for tr in transitions], dtype=np.int32)
    ood = np.array([bool(tr["is_ood"]) for tr in transitions], dtype=bool)
    is_github = np.array([tr["source"] == "github" for tr in transitions], dtype=bool)
    app_id = np.array([int(tr["app_id"]) for tr in transitions], dtype=np.int32)
    broken = np.array([int(tr["eval_is_broken"]) for tr in transitions], dtype=np.int32)

    np.savez_compressed(
        OUT_NPZ,
        state_patches=state_patches.astype(np.float16),
        state_globals=state_globals.astype(np.float32),
        pos_anchor=pos_anchor,
        neg_anchor=neg_anchor,
        s_idx=s_idx,
        t_idx=t_idx,
        hunk_embs=hunk_embs,
        hunk_mask=hunk_mask,
        topo_feats=topo_feats,
        ood=ood,
        is_github=is_github,
        app_id=app_id,
        broken=broken,
    )

    meta = {
        "n_states": len(state_keys),
        "n_transitions": n_tr,
        "n_train_transitions": int((~ood).sum()),
        "n_ood_github_transitions": int((ood & is_github).sum()),
        "n_unique_hunks": len(unique_hunk_texts),
        "avg_hunks_per_diff": round(float(hunk_mask.sum(axis=1).mean()), 2),
        "max_hunks_per_diff": int(hunk_mask.sum(axis=1).max()),
        "npz_size_mb": round(OUT_NPZ.stat().st_size / (1024 * 1024), 2),
        "kinds": [tr["kind"] for tr in transitions],
        "sources": [tr["source"] for tr in transitions],
        "projects": [tr["project_id"] for tr in transitions],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps({k: v for k, v in meta.items() if k not in ("kinds", "sources", "projects")}, indent=2), encoding="utf-8")
    # Save full per-transition metadata separately alongside kinds inside same json (concise)
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SPATIAL-HUNK V2 CORPUS BUILT ===", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("kinds", "sources", "projects")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
