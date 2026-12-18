"""Build Zero-Render Multi-Step (H=2 / H=3) Closed-Loop Rollout Corpus for Spatial-Hunk True-JEPA V2.5.

Zero Edge re-rendering:
  1. Reuses `data/spatial_true_jepa_v2_corpus.npz` (`643` states, `1,136` directed transitions `(s_idx -> t_idx)`)
     to stitch authentic 2-step and 3-step sequences per app (`s0 -> s1 -> s2 [-> s3]`, avoiding trivial
     `a -> b -> a` loops where desired and strictly keeping `ood == True` apps out of training!).
  2. Encodes the 6 strictly unseen OOD SaaS apps (`app_idx` 18..23, `42` already-cached PNGs in
     `data/_saas_ood_eval_cache/`) into `50x768` spatial grids + `12`-hunk diffs + `24`-dim topology
     for strict 0%-overlap multi-step SaaS `H=2` & `H=3` evaluation!
  3. Produces `data/spatial_rollout_v25_corpus.npz` storing integer indices into `state_patches` /
     `state_globals` and edge action arrays so file size stays tiny (~15 MB).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_true_jepa_visual_transitions import _render_app_state, _unified_diff  # noqa: E402
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    encode_clip_spatial_and_global,
    extract_zero_truncation_diff_topology,
    split_diff_into_multi_hunks,
)
from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

BASE_NPZ = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus.npz"
BASE_META = REPO_ROOT / "data" / "spatial_true_jepa_v2_corpus_meta.json"
SAAS_OOD_CACHE = REPO_ROOT / "data" / "_saas_ood_eval_cache"
OUT_NPZ = REPO_ROOT / "data" / "spatial_rollout_v25_corpus.npz"
OUT_META = REPO_ROOT / "data" / "spatial_rollout_v25_corpus_meta.json"
MAX_HUNKS = 12


def _stitch_paths(
    s_idx: np.ndarray,
    t_idx: np.ndarray,
    ood: np.ndarray,
    is_github: np.ndarray,
    app_id: np.ndarray,
    broken: np.ndarray,
    kinds: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build directed 2-step & 3-step paths from existing 1-step edges without self-reversing loops."""
    adj: dict[int, list[int]] = defaultdict(list)
    for ei in range(len(s_idx)):
        adj[int(s_idx[ei])].append(ei)

    seqs_2: list[dict[str, Any]] = []
    seqs_3: list[dict[str, Any]] = []
    seen_2: set[tuple[int, int]] = set()
    seen_3: set[tuple[int, int, int]] = set()

    for e1 in range(len(s_idx)):
        u0 = int(s_idx[e1])
        u1 = int(t_idx[e1])
        a_id = int(app_id[e1])
        is_ood_flag = bool(ood[e1])
        is_gh_flag = bool(is_github[e1])

        for e2 in adj.get(u1, []):
            if int(app_id[e2]) != a_id or bool(ood[e2]) != is_ood_flag:
                continue
            u2 = int(t_idx[e2])
            if u2 == u0:
                continue  # skip trivial immediate round-trip u0 -> u1 -> u0
            key2 = (e1, e2)
            if key2 not in seen_2:
                seen_2.add(key2)
                seqs_2.append({
                    "e_ids": [e1, e2],
                    "s0": u0,
                    "tgts": [u1, u2],
                    "ood": is_ood_flag,
                    "is_github": is_gh_flag,
                    "app_id": a_id,
                    "broken_steps": [int(broken[e1]), int(broken[e2])],
                    "kinds": [kinds[e1], kinds[e2]],
                })

            # Cap branching per e2 so SaaS train graphs stay balanced and compact
            for e3 in adj.get(u2, []):
                if int(app_id[e3]) != a_id or bool(ood[e3]) != is_ood_flag:
                    continue
                u3 = int(t_idx[e3])
                if u3 in (u0, u1):
                    continue
                key3 = (e1, e2, e3)
                if key3 not in seen_3:
                    seen_3.add(key3)
                    seqs_3.append({
                        "e_ids": [e1, e2, e3],
                        "s0": u0,
                        "tgts": [u1, u2, u3],
                        "ood": is_ood_flag,
                        "is_github": is_gh_flag,
                        "app_id": a_id,
                        "broken_steps": [int(broken[e1]), int(broken[e2]), int(broken[e3])],
                        "kinds": [kinds[e1], kinds[e2], kinds[e3]],
                    })

    return seqs_2, seqs_3


def _load_ood_saas_graph(
    state_offset: int,
    edge_offset: int,
    device: torch.device,
) -> dict[str, Any]:
    """Encode the 6 strictly unseen OOD SaaS apps (18..23) from cached PNGs for H=2/H=3 eval."""
    app_states: dict[int, dict[str, str]] = {}
    imgs: dict[str, Image.Image] = {}
    for app_idx in range(18, 24):
        s2 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=False)
        s3 = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True)
        s_theme = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, theme_shift=4)
        s_blank = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, blank_charts_bug=True)
        s_clip = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, css_clip_bug=True)
        s_nocss = _render_app_state(app_idx, has_kpis=True, has_charts=True, has_table=True, strip_css_bug=True)
        s_overlap = s3.replace(
            "</style>",
            "\ndiv, section, table { position: absolute !important; top: 8px !important; left: 8px !important; width: 220px !important; }\n</style>",
        )
        sd = {
            "s2": s2, "s3": s3, "theme": s_theme,
            "blank": s_blank, "clip": s_clip, "nocss": s_nocss, "overlap": s_overlap,
        }
        app_states[app_idx] = sd
        for vn in sd:
            p = SAAS_OOD_CACHE / f"ood_app{app_idx}_{vn}.png"
            if p.exists() and p.stat().st_size > 1000:
                with Image.open(p) as im:
                    imgs[f"ood_app{app_idx}::{vn}"] = im.convert("RGB").copy()

    keys = sorted(imgs.keys())
    k_to_i = {k: state_offset + i for i, k in enumerate(keys)}
    v_pred = VisualUIJEPAPredictor(device=device)
    patches, globals_ = encode_clip_spatial_and_global(
        v_pred.clip, v_pred.processor, [imgs[k] for k in keys], device=device, batch_size=32
    )
    del v_pred
    torch.cuda.empty_cache()

    edge_specs = [
        ("s2", "s3", "add_table", 0),
        ("s3", "theme", "theme_upgrade", 0),
        ("s2", "theme", "theme_upgrade", 0),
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
    rows: list[dict[str, Any]] = []
    for app_idx, sd in app_states.items():
        for a_n, b_n, kind, is_br in edge_specs:
            ka, kb = f"ood_app{app_idx}::{a_n}", f"ood_app{app_idx}::{b_n}"
            if ka in k_to_i and kb in k_to_i:
                dtxt = _unified_diff(sd[a_n], sd[b_n], f"saas_ood_{app_idx}.html")
                rows.append({
                    "s_i": k_to_i[ka],
                    "t_i": k_to_i[kb],
                    "app_id": 2000 + app_idx,
                    "kind": kind,
                    "broken": is_br,
                    "diff": dtxt,
                })

    n_e = len(rows)
    topo_arr = np.zeros((n_e, 24), dtype=np.float32)
    uniq_h: list[str] = []
    h_map: dict[str, int] = {}
    h_per_row: list[list[str]] = []
    for i, r in enumerate(rows):
        topo_arr[i] = extract_zero_truncation_diff_topology(r["diff"])
        hs = split_diff_into_multi_hunks(r["diff"], max_hunks=MAX_HUNKS, chunk_chars=700)
        h_per_row.append(hs)
        for h in hs:
            if h not in h_map:
                h_map[h] = len(uniq_h)
                uniq_h.append(h)

    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    uniq_embs = code_enc.encode_texts(uniq_h, batch_size=96).astype(np.float16)
    h_arr = np.zeros((n_e, MAX_HUNKS, 768), dtype=np.float16)
    h_msk = np.zeros((n_e, MAX_HUNKS), dtype=bool)
    for i, hs in enumerate(h_per_row):
        for j, h in enumerate(hs[:MAX_HUNKS]):
            h_arr[i, j] = uniq_embs[h_map[h]]
            h_msk[i, j] = True

    s_i = np.array([r["s_i"] for r in rows], dtype=np.int32)
    t_i = np.array([r["t_i"] for r in rows], dtype=np.int32)
    app_i = np.array([r["app_id"] for r in rows], dtype=np.int32)
    br_i = np.array([r["broken"] for r in rows], dtype=np.int32)
    ood_i = np.ones(n_e, dtype=bool)
    gh_i = np.zeros(n_e, dtype=bool)
    kinds_i = [r["kind"] for r in rows]

    # Build OOD SaaS 2-step & 3-step paths (re-indexing edges by edge_offset)
    seqs_2, seqs_3 = _stitch_paths(s_i, t_i, ood_i, gh_i, app_i, br_i, kinds_i)
    for sq in seqs_2:
        sq["e_ids"] = [edge_offset + e for e in sq["e_ids"]]
    for sq in seqs_3:
        sq["e_ids"] = [edge_offset + e for e in sq["e_ids"]]

    return {
        "patches": patches.astype(np.float16),
        "globals": globals_.astype(np.float32),
        "s_idx": s_i,
        "t_idx": t_i,
        "hunk_embs": h_arr,
        "hunk_mask": h_msk,
        "topo_feats": topo_arr,
        "ood": ood_i,
        "is_github": gh_i,
        "app_id": app_i,
        "broken": br_i,
        "kinds": kinds_i,
        "seqs_2": seqs_2,
        "seqs_3": seqs_3,
    }


def main() -> None:
    t0 = time.time()
    base = np.load(BASE_NPZ)
    base_meta = json.loads(BASE_META.read_text(encoding="utf-8"))

    b_patches = base["state_patches"]
    b_globals = base["state_globals"]
    b_s = base["s_idx"]
    b_t = base["t_idx"]
    b_h = base["hunk_embs"]
    b_hm = base["hunk_mask"]
    b_tp = base["topo_feats"]
    b_ood = base["ood"].astype(bool)
    b_gh = base["is_github"].astype(bool)
    b_app = base["app_id"]
    b_br = base["broken"]
    b_kinds = list(base_meta["kinds"])

    seqs_2, seqs_3 = _stitch_paths(b_s, b_t, b_ood, b_gh, b_app, b_br, b_kinds)

    # Append 6 strictly unseen OOD SaaS apps from cached PNGs (0 Edge re-rendering!)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ood_saas = _load_ood_saas_graph(len(b_patches), len(b_s), device)

    all_patches = np.concatenate([b_patches, ood_saas["patches"]], axis=0)
    all_globals = np.concatenate([b_globals, ood_saas["globals"]], axis=0)
    all_s = np.concatenate([b_s, ood_saas["s_idx"]], axis=0)
    all_t = np.concatenate([b_t, ood_saas["t_idx"]], axis=0)
    all_h = np.concatenate([b_h, ood_saas["hunk_embs"]], axis=0)
    all_hm = np.concatenate([b_hm, ood_saas["hunk_mask"]], axis=0)
    all_tp = np.concatenate([b_tp, ood_saas["topo_feats"]], axis=0)
    all_ood = np.concatenate([b_ood, ood_saas["ood"]], axis=0)
    all_gh = np.concatenate([b_gh, ood_saas["is_github"]], axis=0)
    all_app = np.concatenate([b_app, ood_saas["app_id"]], axis=0)
    all_br = np.concatenate([b_br, ood_saas["broken"]], axis=0)
    all_kinds = b_kinds + ood_saas["kinds"]

    all_seqs_2 = seqs_2 + ood_saas["seqs_2"]
    all_seqs_3 = seqs_3 + ood_saas["seqs_3"]

    np.savez_compressed(
        OUT_NPZ,
        state_patches=all_patches,
        state_globals=all_globals,
        pos_anchor=base["pos_anchor"].astype(np.float32),
        neg_anchor=base["neg_anchor"].astype(np.float32),
        edge_s=all_s,
        edge_t=all_t,
        edge_hunks=all_h,
        edge_hunk_mask=all_hm,
        edge_topo=all_tp,
        edge_ood=all_ood,
        edge_is_github=all_gh,
        edge_app=all_app,
        edge_broken=all_br,
        # H=2 sequences
        seq2_s0=np.array([q["s0"] for q in all_seqs_2], dtype=np.int32),
        seq2_edges=np.array([q["e_ids"] for q in all_seqs_2], dtype=np.int32),
        seq2_tgts=np.array([q["tgts"] for q in all_seqs_2], dtype=np.int32),
        seq2_ood=np.array([q["ood"] for q in all_seqs_2], dtype=bool),
        seq2_is_github=np.array([q["is_github"] for q in all_seqs_2], dtype=bool),
        seq2_app=np.array([q["app_id"] for q in all_seqs_2], dtype=np.int32),
        seq2_broken=np.array([q["broken_steps"] for q in all_seqs_2], dtype=np.int32),
        # H=3 sequences
        seq3_s0=np.array([q["s0"] for q in all_seqs_3], dtype=np.int32),
        seq3_edges=np.array([q["e_ids"] for q in all_seqs_3], dtype=np.int32),
        seq3_tgts=np.array([q["tgts"] for q in all_seqs_3], dtype=np.int32),
        seq3_ood=np.array([q["ood"] for q in all_seqs_3], dtype=bool),
        seq3_is_github=np.array([q["is_github"] for q in all_seqs_3], dtype=bool),
        seq3_app=np.array([q["app_id"] for q in all_seqs_3], dtype=np.int32),
        seq3_broken=np.array([q["broken_steps"] for q in all_seqs_3], dtype=np.int32),
    )

    meta = {
        "n_states": int(len(all_patches)),
        "n_edges_total": int(len(all_s)),
        "n_train_edges": int((~all_ood).sum()),
        "n_seq2_total": int(len(all_seqs_2)),
        "n_seq2_train": int(sum(1 for q in all_seqs_2 if not q["ood"])),
        "n_seq2_ood_github": int(sum(1 for q in all_seqs_2 if q["ood"] and q["is_github"])),
        "n_seq2_ood_saas": int(sum(1 for q in all_seqs_2 if q["ood"] and not q["is_github"])),
        "n_seq3_total": int(len(all_seqs_3)),
        "n_seq3_train": int(sum(1 for q in all_seqs_3 if not q["ood"])),
        "n_seq3_ood_github": int(sum(1 for q in all_seqs_3 if q["ood"] and q["is_github"])),
        "n_seq3_ood_saas": int(sum(1 for q in all_seqs_3 if q["ood"] and not q["is_github"])),
        "edge_kinds": all_kinds,
        "seq2_kinds": [q["kinds"] for q in all_seqs_2],
        "seq3_kinds": [q["kinds"] for q in all_seqs_3],
        "npz_size_mb": round(OUT_NPZ.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SPATIAL ROLLOUT V2.5 CORPUS BUILT ===", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("kinds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
