"""Build Large-Scale Real Open-Source GitHub Cross-Modal Visual-Code Transition Corpus for True-JEPA.

Harvests 60+ genuinely distinct real-world GitHub web apps from `data/_github_ui_repos/`:
  - bradtraversy/50projects50days (50 distinct real mini-apps: cards, navs, clocks, forms, drawing, etc.)
  - StartBootstrap/startbootstrap-sb-admin-2 (enterprise multi-page admin dashboard)
  - StartBootstrap/startbootstrap-agency     (marketing landing page)
  - StartBootstrap/startbootstrap-freelancer (portfolio grid)
  - StartBootstrap/startbootstrap-clean-blog (editorial blog — 100% HELD OUT FOR OOD!)
  - gabrielecirulli/2048                     (web game UI — 100% HELD OUT FOR OOD!)

Renders every state faithfully inside its own repo directory (preserving relative CSS/JS/images!) via
parallel Headless Edge, encodes all rendered PNGs with RTX 4060 CLIP ViT-B/32 and all unified diffs
with UniXcoder-768, and produces ~1,000+ real cross-modal transitions + multi-step closed-loop sequences.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

UI_CACHE_DIR = REPO_ROOT / "data" / "_github_ui_repos"
OUT_NPZ = REPO_ROOT / "data" / "github_true_jepa_visual_corpus.npz"
OUT_META = REPO_ROOT / "data" / "github_true_jepa_visual_corpus_meta.json"

_EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


def _find_edge() -> Path:
    for p in _EDGE_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Microsoft Edge executable not found")


def _unified_diff(a: str, b: str, fname: str) -> str:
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


def _inject_after_body_start(html: str, snippet: str) -> str:
    m = re.search(r"<body\b[^>]*>", html, flags=re.IGNORECASE)
    if m:
        return html[: m.end()] + "\n" + snippet + "\n" + html[m.end() :]
    return snippet + "\n" + html


def _make_variants(html: str, project_name: str) -> dict[str, str]:
    """Generate realistic frontend engineering evolutions & realistic visual regression bugs."""
    # 1. Clean visual restyle (dark glass accent polish)
    s_restyle = _inject_before_head_end(
        html,
        """<style id="jepa-restyle">
  body { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%) !important; color: #f8fafc !important; }
  a, h1, h2, h3 { color: #38bdf8 !important; }
  .card, .container, section, main { box-shadow: 0 10px 28px rgba(0,0,0,0.32) !important; border-radius: 12px; }
</style>""",
    )

    # 2. Clean additive feature (sticky top status bar)
    s_header = _inject_after_body_start(
        html,
        f"""<div id="jepa-topbar" style="position:fixed;top:0;left:0;right:0;z-index:9999;background:rgba(15,23,42,0.92);color:#f8fafc;padding:8px 18px;display:flex;justify-content:space-between;align-items:center;font-family:Segoe UI,sans-serif;font-size:13px;border-bottom:1px solid #334155;">
  <strong style="color:#38bdf8;">{project_name}</strong>
  <span style="background:#059669;color:#fff;padding:2px 10px;border-radius:999px;font-size:11px;">Production v2.1</span>
</div>""",
    )

    # 3. Clean 2-hop polish (header + restyle)
    s_both_good = _inject_before_head_end(
        s_header,
        """<style id="jepa-accent">
  body { background: linear-gradient(160deg, #020617 0%, #0f172a 100%) !important; color: #e2e8f0 !important; }
  button, .btn { background: #2563eb !important; color: #ffffff !important; border-radius: 8px !important; }
</style>""",
    )

    # 4. Bug: Strip all CSS links and <style> blocks -> raw unstyled wireframe
    s_strip_css = re.sub(r"<link\b[^>]*rel=[\"']?stylesheet[\"']?[^>]*>", "", html, flags=re.IGNORECASE)
    s_strip_css = re.sub(r"<style\b[^>]*>.*?</style>", "", s_strip_css, flags=re.DOTALL | re.IGNORECASE)
    if s_strip_css == html:
        s_strip_css = _inject_before_head_end(
            html,
            "<style>*{all:unset !important;display:block !important;color:#000 !important;background:#fff !important;}</style>",
        )

    # 5. Bug: CSS height collapse & overflow clipping
    s_clip = _inject_before_head_end(
        html,
        """<style id="jepa-clip-bug">
  html, body, main, #wrapper, .container { max-height: 115px !important; height: 115px !important; overflow: hidden !important; }
</style>""",
    )

    # 6. Bug: Silent blank/invisible render (e.g., broken hydration / opacity:0 trap)
    s_blank = _inject_before_head_end(
        html,
        """<style id="jepa-blank-bug">
  body > * { opacity: 0 !important; visibility: hidden !important; }
</style>""",
    )

    # 7. Bug: Layout collision / position:absolute overlap chaos
    s_overlap = _inject_before_head_end(
        html,
        """<style id="jepa-overlap-bug">
  div, section, article, header, nav, ul, table { position: absolute !important; top: 8px !important; left: 8px !important; width: 220px !important; }
</style>""",
    )

    return {
        "orig": html,
        "restyle": s_restyle,
        "header": s_header,
        "both_good": s_both_good,
        "bug_strip_css": s_strip_css,
        "bug_clip": s_clip,
        "bug_blank": s_blank,
        "bug_overlap": s_overlap,
    }


def discover_github_pages() -> list[dict[str, Any]]:
    """Discover distinct real open-source HTML pages across all cloned GitHub UI repos."""
    pages: list[dict[str, Any]] = []

    # 1. 50projects50days (50 distinct real mini-apps!)
    p50 = UI_CACHE_DIR / "bradtraversy__50projects50days"
    if p50.exists():
        subdirs = sorted([d for d in p50.iterdir() if d.is_dir() and (d / "index.html").exists() and not d.name.startswith(".")])
        # Hold out last 12 completely unseen apps from 50projects50days for strict OOD!
        n_train_50 = max(1, len(subdirs) - 12)
        for idx, sd in enumerate(subdirs):
            pages.append({
                "project_id": f"50p:{sd.name}",
                "repo": "bradtraversy__50projects50days",
                "html_path": sd / "index.html",
                "is_ood": idx >= n_train_50,
            })

    # 2. StartBootstrap repos & 2048 game
    extra_repos = [
        ("startbootstrap__sb-admin-2", False, 10),
        ("startbootstrap__agency", False, 3),
        ("startbootstrap__freelancer", False, 3),
        ("mdn__css-examples", False, 20),
        ("startbootstrap__clean-blog", True, 6),   # 100% HELD OUT OOD REPO!
        ("gabrielecirulli__2048", True, 3),         # 100% HELD OUT OOD REPO!
    ]
    for slug, is_ood, limit in extra_repos:
        rdir = UI_CACHE_DIR / slug
        if not rdir.exists():
            continue
        htmls = sorted(
            [
                p for p in rdir.rglob("*.html")
                if "node_modules" not in str(p) and "vendor" not in str(p) and not p.name.startswith("_jepa_tmp_")
            ]
        )
        # Prefer dist/ or root index.html first
        htmls.sort(key=lambda p: (0 if ("dist" in p.parts or p.parent == rdir) else 1, len(p.parts), p.name))
        for hp in htmls[:limit]:
            rel = hp.relative_to(rdir).as_posix()
            pages.append({
                "project_id": f"{slug}:{rel}",
                "repo": slug,
                "html_path": hp,
                "is_ood": is_ood,
            })
    return pages


def render_html_in_repo_dir(edge: Path, base_dir: Path, html_content: str, out_png: Path) -> bool:
    """Write a temporary HTML inside the project's own directory so local CSS/JS/assets resolve cleanly."""
    if out_png.exists() and out_png.stat().st_size > 1000:
        return True
    tmp_html = base_dir / f"_jepa_tmp_{uuid.uuid4().hex[:10]}.html"
    try:
        # Strip slow external Google Fonts/CDN scripts so headless Edge renders in ~0.8s offline!
        clean_html = re.sub(
            r"<link\b[^>]*href=[\"']https?://[^\"']*(?:fonts\.googleapis|cdnjs|unpkg|jsdelivr)[^\"']*[\"'][^>]*>",
            "",
            html_content,
            flags=re.IGNORECASE,
        )
        tmp_html.write_text(clean_html, encoding="utf-8")
        proc = subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                "--disable-background-networking",
                "--virtual-time-budget=1500",
                "--force-device-scale-factor=1",
                "--window-size=800,600",
                f"--screenshot={out_png}",
                tmp_html.as_uri(),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15.0,
            check=False,
        )
        return proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 1000
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        tmp_html.unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    edge = _find_edge()
    pages = discover_github_pages()
    n_tr_p = sum(1 for p in pages if not p["is_ood"])
    n_te_p = sum(1 for p in pages if p["is_ood"])
    print(f"[GitHub-Visual] Discovered {len(pages)} real open-source HTML apps (Train={n_tr_p}, Strictly Unseen OOD={n_te_p})", flush=True)

    # Build render jobs
    render_jobs: list[tuple[str, Path, str]] = []
    page_variants: dict[str, dict[str, str]] = {}
    valid_pages: list[dict[str, Any]] = []
    for p in pages:
        try:
            raw = p["html_path"].read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if len(raw) < 120:
            continue
        vars_d = _make_variants(raw, p["project_id"])
        page_variants[p["project_id"]] = vars_d
        valid_pages.append(p)
        for vname, html in vars_d.items():
            skey = f"{p['project_id']}::{vname}"
            render_jobs.append((skey, p["html_path"].parent, html))

    print(f"[GitHub-Visual] Rendering {len(render_jobs)} real GitHub page states via 10 parallel Edge workers...", flush=True)
    rendered_imgs: dict[str, Image.Image] = {}
    png_cache_dir = REPO_ROOT / "data" / "_github_ui_png_cache"
    png_cache_dir.mkdir(parents=True, exist_ok=True)

    def _safe_name(skey: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_.-]+", "_", skey)[:110] + ".png"

    def _worker(job: tuple[str, Path, str]) -> tuple[str, Path | None]:
        skey, bdir, html = job
        out_png = png_cache_dir / _safe_name(skey)
        ok = render_html_in_repo_dir(edge, bdir, html, out_png)
        return skey, (out_png if ok else None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for idx, (skey, png_p) in enumerate(pool.map(_worker, render_jobs), 1):
            if png_p is not None:
                try:
                    with Image.open(png_p) as im:
                        rendered_imgs[skey] = im.convert("RGB").copy()
                except Exception:
                    pass
            if idx % 100 == 0 or idx == len(render_jobs):
                print(f"  Rendered {idx}/{len(render_jobs)} ({len(rendered_imgs)} ok, {time.time() - t0:.1f}s)", flush=True)

    state_keys = sorted(rendered_imgs.keys())
    key_to_idx = {k: i for i, k in enumerate(state_keys)}

    # Encode ALL rendered GitHub screenshots with RTX 4060 CLIP ViT-B/32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v_pred = VisualUIJEPAPredictor(device=device)
    img_list = [rendered_imgs[k] for k in state_keys]
    state_embs_parts: list[np.ndarray] = []
    for s in range(0, len(img_list), 64):
        state_embs_parts.append(v_pred.encode_images(img_list[s : s + 64]))
    state_embs = np.concatenate(state_embs_parts, axis=0).astype(np.float32)

    pos_anchor = v_pred.encode_texts([
        "clean polished modern styled website or web app UI with balanced layout and readable content",
        "well-designed interactive web interface with coherent colors and visual hierarchy",
    ]).mean(axis=0)
    neg_anchor = v_pred.encode_texts([
        "broken blank empty screen, severely clipped cut off webpage, or overlapping CSS layout glitch",
        "raw unstyled plain white HTML wireframe with missing stylesheet",
    ]).mean(axis=0)
    del v_pred
    torch.cuda.empty_cache()

    # Build 1-step & 2-step real transitions
    transitions_1: list[dict[str, Any]] = []
    rollouts_2: list[dict[str, Any]] = []
    for p_idx, p in enumerate(valid_pages):
        pid = p["project_id"]
        is_ood = bool(p["is_ood"])
        vd = page_variants[pid]
        fname = p["html_path"].name

        def _has(vn: str) -> bool:
            return f"{pid}::{vn}" in key_to_idx

        # 1-step pairs (both forward clean edits, visual bugs, and bug->fix repairs!)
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
            if _has(a_n) and _has(b_n):
                dtxt = _unified_diff(vd[a_n], vd[b_n], fname)[:1800]
                if len(dtxt) >= 20:
                    transitions_1.append({
                        "p_idx": p_idx,
                        "project_id": pid,
                        "repo": p["repo"],
                        "is_ood": is_ood,
                        "s_i": key_to_idx[f"{pid}::{a_n}"],
                        "t_i": key_to_idx[f"{pid}::{b_n}"],
                        "diff": dtxt,
                        "kind": kind,
                        "eval_is_broken": is_broken,
                    })

        # 2-step closed-loop trajectories
        seq_defs = [
            ("orig", "header", "both_good", "clean_2step"),
            ("orig", "header", "bug_clip", "build_then_clip"),
            ("orig", "header", "bug_blank", "build_then_blank"),
            ("bug_strip_css", "orig", "restyle", "fix_then_restyle"),
        ]
        for s0_n, s1_n, s2_n, skind in seq_defs:
            if _has(s0_n) and _has(s1_n) and _has(s2_n):
                d1 = _unified_diff(vd[s0_n], vd[s1_n], fname)[:1800]
                d2 = _unified_diff(vd[s1_n], vd[s2_n], fname)[:1800]
                if len(d1) >= 20 and len(d2) >= 20:
                    rollouts_2.append({
                        "p_idx": p_idx,
                        "is_ood": is_ood,
                        "s0_i": key_to_idx[f"{pid}::{s0_n}"],
                        "t1_i": key_to_idx[f"{pid}::{s1_n}"],
                        "t2_i": key_to_idx[f"{pid}::{s2_n}"],
                        "d1": d1,
                        "d2": d2,
                        "kind": skind,
                    })

    # Encode ALL diffs with UniXcoder-768 on RTX 4060
    code_enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)
    all_diffs = [tr["diff"] for tr in transitions_1]
    off2 = len(all_diffs)
    for sq in rollouts_2:
        all_diffs.append(sq["d1"])
        all_diffs.append(sq["d2"])
    diff_embs = code_enc.encode_texts(all_diffs, batch_size=96).astype(np.float32)

    a1_emb = diff_embs[:off2]
    a2_emb = diff_embs[off2:].reshape(len(rollouts_2), 2, -1)

    np.savez_compressed(
        OUT_NPZ,
        state_embs=state_embs,
        pos_anchor=pos_anchor.astype(np.float32),
        neg_anchor=neg_anchor.astype(np.float32),
        s1_idx=np.array([tr["s_i"] for tr in transitions_1], dtype=np.int32),
        t1_idx=np.array([tr["t_i"] for tr in transitions_1], dtype=np.int32),
        a1_emb=a1_emb,
        ood1=np.array([tr["is_ood"] for tr in transitions_1], dtype=bool),
        app1=np.array([tr["p_idx"] for tr in transitions_1], dtype=np.int32),
        broken1=np.array([tr["eval_is_broken"] for tr in transitions_1], dtype=np.int32),
        s2_0_idx=np.array([sq["s0_i"] for sq in rollouts_2], dtype=np.int32),
        s2_t_idx=np.array([[sq["t1_i"], sq["t2_i"]] for sq in rollouts_2], dtype=np.int32),
        a2_emb=a2_emb,
        ood2=np.array([sq["is_ood"] for sq in rollouts_2], dtype=bool),
    )
    meta = {
        "n_github_apps": len(valid_pages),
        "n_train_apps": sum(1 for p in valid_pages if not p["is_ood"]),
        "n_ood_apps": sum(1 for p in valid_pages if p["is_ood"]),
        "n_rendered_states": len(state_keys),
        "n_1step_transitions": len(transitions_1),
        "n_train_1step": int(sum(1 for tr in transitions_1 if not tr["is_ood"])),
        "n_ood_1step": int(sum(1 for tr in transitions_1 if tr["is_ood"])),
        "n_2step_rollouts": len(rollouts_2),
        "kinds1": [tr["kind"] for tr in transitions_1],
        "repos1": [tr["repo"] for tr in transitions_1],
        "projects1": [tr["project_id"] for tr in transitions_1],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== GITHUB REAL OPEN-SOURCE VISUAL-CODE CORPUS BUILT ===", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("1")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
