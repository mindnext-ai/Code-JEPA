"""Unified RTX 4060 JEPA World Model + Dual-Expert Patch Guard HTTP Server.

Drop-in GPU-accelerated replacement for `python -m jepa_world_model.server` running inside
`.venv-torch/Scripts/python.exe` (default `http://127.0.0.1:8765`).

Serves ALL standard `dsh-jepa-plugin` endpoints (`/health`, `/models`, `/memory`, `/encode`,
`/inspect`, `/predict`, `/plan-fork`, `/shadow-eval`, `/calibrate`) PLUS GPU-accelerated neural
code & terminal gating:
  1. `V1 (23.1M UniXcoder)` + `V3 (23.8M E2E Unfrozen UniXcoder)` Dual-Expert Patch Guard:
       - Automatically scores diffs/patches inside `POST /predict` (`write`/`apply_patch`)
       - Exposes `POST /guard-diff` for ~25 ms `git pre-commit` hooks & multi-candidate patch ranking
  2. `P2 (9.3M BGE-384)` Terminal Action Risk Predictor:
       - Automatically scores shell commands inside `POST /predict` (`shell`/`exec`) in ~10 ms
       - Flags high-risk commands before execution (`Rec@20% = 71.6%`, `3.58x` lift on 17 TB tasks)
"""

from __future__ import annotations

import argparse
import base64
import difflib
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jepa_patch_guard import CodeJEPAPatchGuard  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from jepa_world_model.terminal_features import (  # noqa: E402
    TERMINAL_ACTION_DIM,
    TERMINAL_STATE_DIM,
    _EpisodeFeatureTracker,
    build_action_text,
)
from jepa_world_model.torch_terminal_jepa import TerminalProjectStateJEPA  # noqa: E402
from train_code_world_model import FrozenCodeEncoder  # noqa: E402


def _extract_diff_from_raw_action(raw_action: dict[str, Any], repo_root: str | Path | None = None) -> str:
    """Extract unified diff text from `dsh-jepa-plugin` write/apply_patch/edit_file/write_file tool args.

    Also computes a real unified diff against disk for full-file write tools (`content`/`CodeContent`/`file_text`).
    """
    args = raw_action.get("raw_arguments") if isinstance(raw_action.get("raw_arguments"), dict) else {}
    for key in ("diff", "patch", "input"):
        val = args.get(key)
        if isinstance(val, str) and ("@@" in val or "\n+" in val or "\n-" in val):
            return val
    files = raw_action.get("target_files") or []
    fname = str(files[0]) if files else str(
        args.get("path") or args.get("Path") or args.get("TargetFile") or args.get("file_path") or "patch.py"
    )
    old_s = args.get("old_str") or args.get("Target") or args.get("TargetContent") or ""
    new_s = args.get("new_str") or args.get("Replacement") or args.get("ReplacementContent") or ""
    if isinstance(old_s, str) and isinstance(new_s, str) and (old_s or new_s) and old_s != new_s:
        return "".join(
            difflib.unified_diff(
                old_s.splitlines(keepends=True),
                new_s.splitlines(keepends=True),
                fromfile=f"a/{fname}",
                tofile=f"b/{fname}",
                n=1,
            )
        )
    # Full-file write tool fallback: compute diff against existing file on disk (or /dev/null for new file)
    full_content = args.get("content")
    if not isinstance(full_content, str):
        full_content = args.get("CodeContent") if isinstance(args.get("CodeContent"), str) else args.get("file_text")
    if isinstance(full_content, str):
        prev_content = ""
        existed = False
        candidate_path = Path(fname)
        if not candidate_path.is_absolute() and repo_root is not None:
            candidate_path = Path(repo_root) / candidate_path
        if candidate_path.is_file():
            try:
                if candidate_path.stat().st_size <= 2 * 1024 * 1024:
                    prev_content = candidate_path.read_text(encoding="utf-8", errors="replace")
                    existed = True
            except OSError:
                prev_content = ""
        if prev_content == full_content:
            return ""
        return "".join(
            difflib.unified_diff(
                prev_content.splitlines(keepends=True),
                full_content.splitlines(keepends=True),
                fromfile=f"a/{fname}" if existed else "/dev/null",
                tofile=f"b/{fname}",
                n=2,
            )
        )
    return ""


MAX_JSON_BODY_BYTES = 2 * 1024 * 1024
MAX_V30_BATCH_SIZE = 32
MAX_V30_DIFF_CHARS = 100_000
MAX_V30_BEAM_WIDTH = 16
MAX_V30_TOP_K = 16
MAX_IMAGE_FILE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class _HTTPRequestError(ValueError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class RTX4060GuardBundle:
    """Thread-safe holder for RTX 4060 Patch Guard (V1+V3) + Terminal Action Guard (P2)."""

    def __init__(
        self,
        *,
        v1_ckpt: Path,
        v2_ckpt: Path | None,
        v3_ckpt: Path | None,
        v4_ckpt: Path | None = REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt",
        visual_ckpt: Path | None = REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt",
        p2_ckpt: Path | None = None,
        patch_block_threshold: float = 0.72,
        patch_ask_threshold: float = 0.55,
        shell_ask_threshold: float = 0.82,
        allowed_image_roots: list[Path] | None = None,
        v30_ckpt: Path | None = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_block_threshold = patch_block_threshold
        self.patch_ask_threshold = patch_ask_threshold
        self.shell_ask_threshold = shell_ask_threshold
        if allowed_image_roots is None:
            env_roots = os.environ.get("JEPA_ALLOWED_IMAGE_ROOTS", "")
            raw_roots = [Path(p) for p in env_roots.split(os.pathsep) if p.strip()] if env_roots.strip() else [REPO_ROOT]
        else:
            raw_roots = list(allowed_image_roots)
        self._allowed_image_roots = [Path(p).resolve() for p in raw_roots if str(p).strip()]
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.patch_scores = 0
        self.shell_scores = 0
        self.visual_scores = 0
        self.imaginations = 0
        self._visual_ckpt = visual_ckpt
        self._true_visual_jepa_ckpt = REPO_ROOT / "data" / "true_code_to_visual_jepa.pt"
        self._spatial_true_jepa_v2_ckpt = REPO_ROOT / "data" / "spatial_true_jepa_v2.pt"
        self._spatial_true_jepa_v25_ckpt = REPO_ROOT / "data" / "spatial_true_jepa_v25.pt"
        self._spatial_true_jepa_v26_ckpt = REPO_ROOT / "data" / "spatial_true_jepa_v26b.pt"
        self._v27c_ckpt = REPO_ROOT / "data" / "code_jepa_v27c.pt"
        self._v28b_ckpt = REPO_ROOT / "data" / "code_jepa_v28b.pt"
        self._v29c_ckpt = REPO_ROOT / "data" / "code_jepa_v29c_dom.pt"
        self._v35_ckpt = REPO_ROOT / "data" / "code_jepa_v35_omni.pt"
        self._v34_ckpt = REPO_ROOT / "data" / "code_jepa_v34_omni.pt"
        self._v33_ckpt = REPO_ROOT / "data" / "code_jepa_v33_omni.pt"
        self._v32_ckpt = REPO_ROOT / "data" / "code_jepa_v32_omni.pt"
        self._v31_ckpt = REPO_ROOT / "data" / "code_jepa_v31_omni.pt"
        self._v30e_ckpt = REPO_ROOT / "data" / "code_jepa_v30e_omni.pt"
        self._v30d_ckpt = REPO_ROOT / "data" / "code_jepa_v30d_omni.pt"
        self._v30c_ckpt = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
        self._v30_ckpt = Path(v30_ckpt) if v30_ckpt is not None else (REPO_ROOT / "data" / "code_jepa_v30_omni.pt")
        self._v30_ckpt_explicit = v30_ckpt is not None
        self._v30_checkpoint_version = "v3.0_omni_world_model"
        self._spatial_model_version = "v1_global"
        self.visual_guard: Any = None
        self.true_visual_jepa: Any = None
        self.spatial_true_jepa_v2: Any = None
        self.v27c_model: Any = None
        self.v28b_model: Any = None
        self.v29c_model: Any = None
        self._v29c_extra: dict[str, Any] = {}
        self.v30_model: Any = None
        self._v30_extra: dict[str, Any] = {}
        self._fallback_term_encoder: FrozenCodeEncoder | None = None
        self._fallback_code_encoder: FrozenCodeEncoder | None = None

        print(f"[RTX4060-OmniGuard] Initializing on {self.device} ...", flush=True)
        self.patch_guard: CodeJEPAPatchGuard | None = None
        if v1_ckpt.exists():
            self.patch_guard = CodeJEPAPatchGuard(
                ckpt_path=v1_ckpt,
                hunk_ckpt_path=v2_ckpt if (v2_ckpt and v2_ckpt.exists()) else None,
                e2e_v3_ckpt_path=v3_ckpt if (v3_ckpt and v3_ckpt.exists()) else None,
                omni_v4_ckpt_path=v4_ckpt if (v4_ckpt and v4_ckpt.exists()) else None,
                encoder_name="microsoft/unixcoder-base",
            )
            tags = ["V1"]
            if self.patch_guard.e2e_v3_model is not None:
                tags.append("V3(E2E)")
            elif self.patch_guard.hunk_model is not None:
                tags.append("V2.1(Hunk)")
            if self.patch_guard.omni_v4_model is not None:
                tags.append("V4(5-Head)")
            print(f"[RTX4060-OmniGuard] Code Patch Guard READY ({'+'.join(tags)})", flush=True)

        self.p2_model: TerminalProjectStateJEPA | None = None
        self.p2_encoder: FrozenCodeEncoder | None = None
        self._session_trackers: dict[str, tuple[_EpisodeFeatureTracker, np.ndarray, str]] = {}
        if p2_ckpt is not None and p2_ckpt.exists():
            self.p2_encoder = FrozenCodeEncoder("BAAI/bge-small-en-v1.5", device=self.device, max_length=256)
            pm, _ = TerminalProjectStateJEPA.load_checkpoint(p2_ckpt, map_location=self.device)
            self.p2_model = pm.to(self.device).eval()
            print("[RTX4060-OmniGuard] Terminal Action Guard READY (P2 BGE-384 9.3M)", flush=True)

    def _ensure_visual_guard(self) -> Any:
        if self.visual_guard is None:
            from jepa_world_model.visual_ui_jepa import VisualUIJEPAPredictor

            self.visual_guard = VisualUIJEPAPredictor(
                quality_ckpt=self._visual_ckpt if (self._visual_ckpt and self._visual_ckpt.exists()) else None,
                device=self.device,
            )
        return self.visual_guard

    def _ensure_true_visual_jepa(self) -> Any:
        if self.true_visual_jepa is None:
            from jepa_world_model.true_jepa import TrueLatentJEPA

            if not self._true_visual_jepa_ckpt.exists():
                raise FileNotFoundError(f"True Code-to-Visual JEPA checkpoint missing: {self._true_visual_jepa_ckpt}")
            tm, _ = TrueLatentJEPA.load_checkpoint(self._true_visual_jepa_ckpt, map_location=self.device)
            self.true_visual_jepa = tm.to(self.device).eval()
        return self.true_visual_jepa

    def _select_spatial_ckpt(self) -> tuple[Path | None, str]:
        if self._spatial_true_jepa_v26_ckpt.exists():
            return self._spatial_true_jepa_v26_ckpt, "v2.6b_topk_pushforward"
        if self._spatial_true_jepa_v25_ckpt.exists():
            return self._spatial_true_jepa_v25_ckpt, "v2.5_rollout_mpc"
        if self._spatial_true_jepa_v2_ckpt.exists():
            return self._spatial_true_jepa_v2_ckpt, "v2_spatial_hunk"
        return None, "v1_global"

    def _ensure_spatial_true_jepa_v2(self) -> Any:
        if self.spatial_true_jepa_v2 is None:
            from jepa_world_model.spatial_true_jepa import SpatialHunkTrueJEPAV2

            ckpt, ver = self._select_spatial_ckpt()
            if ckpt is None:
                raise FileNotFoundError("Spatial-Hunk True-JEPA checkpoint missing (checked v26b, v25, v2)")
            tm, _ = SpatialHunkTrueJEPAV2.load_checkpoint(ckpt, map_location=self.device)
            self.spatial_true_jepa_v2 = tm.to(self.device).eval()
            self._spatial_model_version = ver
        return self.spatial_true_jepa_v2

    def _ensure_v27c(self) -> Any:
        if self.v27c_model is None:
            from jepa_world_model.v27_world_model import CodeJEPAV27

            if not self._v27c_ckpt.exists():
                raise FileNotFoundError(f"Code-JEPA V2.7c checkpoint missing: {self._v27c_ckpt}")
            m, _ = CodeJEPAV27.load_checkpoint(self._v27c_ckpt, map_location=self.device)
            self.v27c_model = m.to(self.device).eval()
        return self.v27c_model

    def _ensure_v28b(self) -> Any:
        if self.v28b_model is None:
            from jepa_world_model.v27_world_model import CodeJEPAV27

            if not self._v28b_ckpt.exists():
                raise FileNotFoundError(f"Code-JEPA V2.8b checkpoint missing: {self._v28b_ckpt}")
            m, _ = CodeJEPAV27.load_checkpoint(self._v28b_ckpt, map_location=self.device)
            self.v28b_model = m.to(self.device).eval()
        return self.v28b_model

    def _ensure_v29c(self) -> tuple[Any, dict[str, Any]]:
        if self.v29c_model is None:
            from jepa_world_model.v27_world_model import CodeJEPAV27

            if not self._v29c_ckpt.exists():
                raise FileNotFoundError(f"Code-JEPA V2.9c checkpoint missing: {self._v29c_ckpt}")
            m, extra = CodeJEPAV27.load_checkpoint(self._v29c_ckpt, map_location=self.device)
            self.v29c_model = m.to(self.device).eval()
            self._v29c_extra = dict(extra or {})
        return self.v29c_model, self._v29c_extra

    def _candidate_v30_ckpts(self) -> list[tuple[Path, str]]:
        known_pairs = (
            (self._v35_ckpt, "v3.5_spec_contract_aware"),
            (self._v34_ckpt, "v3.4_delta_ast_multifile"),
            (self._v33_ckpt, "v3.3_ast_ctx_cal"),
            (self._v32_ckpt, "v3.2_ctx_greenfield_cal"),
            (self._v31_ckpt, "v3.1_code_cal_noisy_or"),
            (self._v30e_ckpt, "v3.0e_dom_fp_fix"),
            (self._v30d_ckpt, "v3.0d_term_code_adapters"),
            (self._v30c_ckpt, "v3.0c_dom_adapter"),
            (self._v30_ckpt, "v3.0_omni_base"),
        )
        if self._v30_ckpt_explicit:
            if not self._v30_ckpt.exists():
                return []
            target = self._v30_ckpt.resolve()
            for p, tag in known_pairs:
                if p.resolve() == target:
                    return [(self._v30_ckpt, tag)]
            return [(self._v30_ckpt, self._v30_ckpt.stem)]
        return [(p, tag) for p, tag in known_pairs if p.exists()]

    def _active_v30_checkpoint_version(self) -> str:
        if self.v30_model is not None:
            return self._v30_checkpoint_version
        cands = self._candidate_v30_ckpts()
        return cands[0][1] if cands else "unavailable"

    def _ensure_v30(self) -> tuple[Any, dict[str, Any]]:
        if self.v30_model is None:
            from jepa_world_model.v30_omni_world_model import OmniWorldJEPAV3

            cands = self._candidate_v30_ckpts()
            if not cands:
                raise FileNotFoundError(
                    f"OmniWorldJEPAV3 checkpoint missing (checked {self._v30d_ckpt}, {self._v30c_ckpt}, {self._v30_ckpt})"
                )
            last_err: Exception | None = None
            for ckpt, ver in cands:
                try:
                    m, extra = OmniWorldJEPAV3.load_checkpoint(ckpt, map_location=self.device)
                    self.v30_model = m.to(self.device).eval()
                    self._v30_extra = dict(extra or {})
                    self._v30_checkpoint_version = ver
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[RTX4060-OmniGuard] Warning: failed to load V3.0 checkpoint {ckpt} ({ver}): {exc}", flush=True)
            if self.v30_model is None and last_err is not None:
                raise last_err
        return self.v30_model, self._v30_extra

    def _ensure_term_encoder(self) -> FrozenCodeEncoder:
        if self.p2_encoder is not None:
            return self.p2_encoder
        if self._fallback_term_encoder is None:
            self._fallback_term_encoder = FrozenCodeEncoder("BAAI/bge-small-en-v1.5", device=self.device, max_length=256)
        return self._fallback_term_encoder

    def _encode_v30_hunks(
        self,
        code_enc: FrozenCodeEncoder,
        diffs: list[str],
        *,
        max_hunks: int = 6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from jepa_world_model.spatial_true_jepa import split_diff_into_multi_hunks

        flat_texts: list[str] = []
        spans: list[tuple[int, int]] = []
        for d in diffs:
            hs = split_diff_into_multi_hunks(d, max_hunks=max_hunks)
            if not hs:
                hs = [(d or "empty")[:1200]]
            s = len(flat_texts)
            flat_texts.extend(hs[:max_hunks])
            spans.append((s, len(flat_texts)))
        flat_embs = code_enc.encode_texts(flat_texts, batch_size=min(32, max(1, len(flat_texts)))).astype(np.float32)
        n = len(diffs)
        out = np.zeros((n, max_hunks, 768), dtype=np.float32)
        mask = np.zeros((n, max_hunks), dtype=bool)
        for i, (s, e) in enumerate(spans):
            k = min(max_hunks, e - s)
            out[i, :k] = flat_embs[s : s + k]
            mask[i, :k] = True
        return torch.tensor(out, device=self.device), torch.tensor(mask, device=self.device)

    def _resolve_authorized_image_path(self, raw_path: str) -> Path:
        p = Path(raw_path).resolve()
        if not any(p.is_relative_to(root) for root in self._allowed_image_roots):
            raise PermissionError("current_image_path is outside allowed image directories")
        if p.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            raise PermissionError("current_image_path must point to a supported image file")
        if not p.is_file():
            raise FileNotFoundError("Authorized image file not found")
        if p.stat().st_size > MAX_IMAGE_FILE_BYTES:
            raise _HTTPRequestError(413, "Image file exceeds maximum allowed size")
        return p

    def _encode_v30_context(
        self,
        *,
        dom_0: list[float] | np.ndarray | None = None,
        term_0: str = "",
        term_num: list[float] | np.ndarray | None = None,
        current_image_path: str = "",
        current_image_base64: str = "",
        vis_global: list[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        dom_t: torch.Tensor | None = None
        if dom_0 is not None:
            cand = np.asarray(dom_0, dtype=np.float32).reshape(-1)
            if cand.size >= 1 and np.all(np.isfinite(cand)):
                dom_t = torch.tensor(cand[None, :], device=self.device)

        term_t: torch.Tensor | None = None
        if term_0 and term_0.strip():
            term_enc = self._ensure_term_encoder()
            t_arr = term_enc.encode_texts([term_0.strip()], batch_size=1).astype(np.float32)
            term_t = torch.tensor(t_arr, device=self.device)

        vis_p: torch.Tensor | None = None
        vis_g: torch.Tensor | None = None
        if current_image_base64 and current_image_base64.strip():
            from PIL import Image
            from jepa_world_model.spatial_true_jepa import encode_clip_spatial_and_global

            b64_payload = current_image_base64.strip()
            if "," in b64_payload and b64_payload.lower().startswith("data:"):
                b64_payload = b64_payload.split(",", 1)[1].strip()
            if len(b64_payload) > (MAX_IMAGE_FILE_BYTES * 4 // 3) + 16:
                raise _HTTPRequestError(413, "Uploaded image exceeds maximum allowed size")
            try:
                raw_bytes = base64.b64decode(b64_payload, validate=True)
            except Exception as exc:
                raise _HTTPRequestError(400, "Invalid base64 image payload") from exc
            if len(raw_bytes) > MAX_IMAGE_FILE_BYTES:
                raise _HTTPRequestError(413, "Uploaded image exceeds maximum allowed size")
            vg = self._ensure_visual_guard()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                p0, _ = encode_clip_spatial_and_global(
                    vg.clip, vg.processor, [im.convert("RGB")], device=self.device, batch_size=1
                )
            vis_p = torch.tensor(p0.astype(np.float32), device=self.device)
        elif current_image_path and current_image_path.strip():
            from PIL import Image
            from jepa_world_model.spatial_true_jepa import encode_clip_spatial_and_global

            safe_path = self._resolve_authorized_image_path(current_image_path.strip())
            vg = self._ensure_visual_guard()
            with Image.open(safe_path) as im:
                p0, _ = encode_clip_spatial_and_global(
                    vg.clip, vg.processor, [im.convert("RGB")], device=self.device, batch_size=1
                )
            vis_p = torch.tensor(p0.astype(np.float32), device=self.device)
        elif vis_global is not None:
            vg_arr = np.asarray(vis_global, dtype=np.float32).reshape(-1)
            if vg_arr.size == 512 and np.all(np.isfinite(vg_arr)):
                vis_g = torch.tensor(vg_arr[None, :], device=self.device)

        return {"dom_t": dom_t, "term_t": term_t, "vis_p": vis_p, "vis_g": vis_g}

    def _parse_optional_numeric_vec(
        self,
        raw_vec: Any,
        field_name: str,
        expected_dim: int,
    ) -> torch.Tensor | None:
        if raw_vec is None:
            return None
        if isinstance(raw_vec, (str, bytes, dict, bool)) or not isinstance(raw_vec, (list, tuple, np.ndarray)):
            raise _HTTPRequestError(400, f"{field_name} must be a non-empty 1D list of finite numbers")
        if isinstance(raw_vec, (list, tuple)) and any(isinstance(v, bool) for v in raw_vec):
            raise _HTTPRequestError(400, f"{field_name} must contain numeric values only (no booleans)")
        try:
            arr = np.asarray(raw_vec, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise _HTTPRequestError(400, f"{field_name} must be a non-empty 1D list of finite numbers") from exc
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise _HTTPRequestError(400, f"{field_name} must be a non-empty 1D list of finite numbers")
        padded = np.zeros((1, expected_dim), dtype=np.float32)
        k = min(expected_dim, arr.size)
        padded[0, :k] = arr[:k]
        return torch.tensor(padded, device=self.device)

    def _encode_terminal_action_bge_padded(self, texts: list[str], target_dim: int = 768) -> torch.Tensor:
        """Encode terminal action text with BGE (384-d) and zero-pad to `target_dim` to match training."""
        term_enc = self._ensure_term_encoder()
        cleaned = [(t or "").strip() or "empty" for t in texts]
        raw = term_enc.encode_texts(cleaned, batch_size=min(32, max(1, len(cleaned)))).astype(np.float32)
        out = np.zeros((len(cleaned), target_dim), dtype=np.float32)
        k = min(target_dim, raw.shape[1])
        out[:, :k] = raw[:, :k]
        return torch.tensor(out, device=self.device)

    @torch.no_grad()
    def world_v3_predict(
        self,
        *,
        diff_text: str,
        current_code: str = "",
        name: str = "patch",
        dom_0: list[float] | np.ndarray | None = None,
        term_0: str = "",
        term_num: list[float] | np.ndarray | None = None,
        term_act_num: list[float] | np.ndarray | None = None,
        current_image_path: str = "",
        current_image_base64: str = "",
        vis_global: list[float] | np.ndarray | None = None,
        event_modality: str = "auto",
        spec_text: str = "",
    ) -> dict[str, Any] | None:
        """Unified 4-modal prediction via `OmniWorldJEPAV3` + outer orthogonal L1 gate."""
        from jepa_world_model.spatial_true_jepa import (
            extract_code_ast_telemetry,
            extract_code_delta_ast_telemetry,
            extract_code_spec_contract_telemetry,
            extract_structured_violation_attribution,
            extract_zero_truncation_diff_topology,
        )
        from jepa_world_model.v30_omni_world_model import score_with_orthogonal_l1

        if len(diff_text or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"diff exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
        if len(current_code or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"current_code exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
        if len(spec_text or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"spec_text exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
        if len(term_0 or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"term_0 exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")

        txt = (diff_text or "").strip()
        cur_code = (current_code or "").strip()
        if (
            not txt
            and not cur_code
            and not (term_0 and term_0.strip())
            and term_num is None
            and term_act_num is None
            and dom_0 is None
            and not (current_image_path and current_image_path.strip())
            and not (current_image_base64 and current_image_base64.strip())
            and vis_global is None
        ):
            return None

        t0 = time.time()
        with self._lock:
            model, _ = self._ensure_v30()
            term_num_t = self._parse_optional_numeric_vec(term_num, "term_num", int(getattr(model.cfg, "term_num_dim", 36)))
            term_act_num_t = self._parse_optional_numeric_vec(
                term_act_num, "term_act_num", int(getattr(model.cfg, "term_act_num_dim", 20))
            )
            ctx = self._encode_v30_context(
                dom_0=dom_0,
                term_0=term_0,
                current_image_path=current_image_path,
                current_image_base64=current_image_base64,
                vis_global=vis_global,
            )

            modalities_present: list[str] = []
            if cur_code:
                modalities_present.append("code")
            if ctx["dom_t"] is not None:
                modalities_present.append("dom")
            if ctx["vis_p"] is not None or ctx["vis_g"] is not None:
                modalities_present.append("visual")
            if ctx["term_t"] is not None or term_num_t is not None or term_act_num_t is not None:
                modalities_present.append("terminal")

            ev_mod = (event_modality or "auto").lower()
            if ev_mod == "auto" or not ev_mod:
                if ctx["dom_t"] is not None:
                    ev_mod = "dom"
                elif ctx["vis_p"] is not None or ctx["vis_g"] is not None:
                    ev_mod = "visual"
                elif (term_num_t is not None or term_act_num_t is not None) or (ctx["term_t"] is not None and not txt):
                    ev_mod = "terminal"
                else:
                    ev_mod = "code"

            if not txt and ev_mod != "terminal":
                return {
                    "name": name,
                    "model_version": "v3.0_omni_world_model",
                    "checkpoint_version": self._v30_checkpoint_version,
                    "event_modality": ev_mod,
                    "modalities_present": modalities_present,
                    "neural_risk": 0.0,
                    "combined_risk": 0.0,
                    "value_cur": 0.5,
                    "value_next": 0.5,
                    "epi_std": 0.0,
                    "pred_err": 0.0,
                    "event_temp": 1.0,
                    "l1_penalty": 0.0,
                    "l1_flags": [],
                    "hard_block": False,
                    "decision": "allow",
                    "is_noop": True,
                    "attribution": {
                        "n_violations": 0,
                        "n_critical": 0,
                        "severity": "none",
                        "attribution_risk": 0.0,
                        "attributed_combined_risk": 0.0,
                        "attributed_decision": "allow",
                        "violation_codes": [],
                        "violated_items": {},
                        "violations": [],
                        "repair_directives": [],
                        "repair_prompt": "",
                    },
                    "latency_ms": round((time.time() - t0) * 1000.0, 2),
                }

            c0_t: torch.Tensor | None = None
            c0_hm: torch.Tensor | None = None
            code_ast_t: torch.Tensor | None = None
            code_spec_t: torch.Tensor | None = None
            spec_emb_t: torch.Tensor | None = None
            if ev_mod == "terminal":
                h_t = self._encode_terminal_action_bge_padded([txt or "empty"], target_dim=int(getattr(model.cfg, "code_dim", 768)))
                hm_t = None
                topo_t = torch.zeros((1, 24), dtype=torch.float32, device=self.device)
            else:
                code_enc = self._ensure_code_encoder()
                if cur_code:
                    c0_t, c0_hm = self._encode_v30_hunks(code_enc, [cur_code], max_hunks=6)
                h_t, hm_t = self._encode_v30_hunks(code_enc, [txt or "empty"], max_hunks=6)
                topo_t = torch.tensor(extract_zero_truncation_diff_topology(txt)[None, :].astype(np.float32), device=self.device)
                if ev_mod == "code" and getattr(model, "code_ast_head", None) is not None:
                    use_delta_ast = getattr(model, "code_fe_ast_head", None) is not None or int(getattr(model.cfg, "code_ast_dim", 24)) >= 48
                    ast_vec = (
                        extract_code_delta_ast_telemetry(txt, current_code=cur_code)
                        if use_delta_ast
                        else extract_code_ast_telemetry(txt, current_code=cur_code)
                    )
                    code_ast_t = torch.tensor(ast_vec[None, :], dtype=torch.float32, device=self.device)
                if ev_mod in ("code", "dom") and getattr(model, "code_spec_head", None) is not None and (spec_text or "").strip():
                    spec_vec = extract_code_spec_contract_telemetry(spec_text, txt, current_code=cur_code)
                    code_spec_t = torch.tensor(spec_vec[None, :], dtype=torch.float32, device=self.device)
                    sp_h, _ = self._encode_v30_hunks(code_enc, [spec_text], max_hunks=1)
                    spec_emb_t = sp_h[:, 0, :]

            out = model.predict(
                code=c0_t,
                code_hunk_mask=c0_hm,
                term=ctx["term_t"],
                term_num=term_num_t,
                term_act_num=term_act_num_t,
                dom=ctx["dom_t"],
                vis_patches=ctx["vis_p"],
                vis_global=ctx["vis_g"],
                act_code=h_t,
                act_hunk_mask=hm_t,
                topo=topo_t,
                code_ast=code_ast_t,
                code_spec=code_spec_t,
                spec_emb=spec_emb_t,
                event_modality=ev_mod,
            )
            neural_risk = float(out["event_risk"].item())
            value_cur = float(out["value_cur"].item())
            value_next = float(out["value_next"].item())
            epi_std = float(out["epi_std"].item())
            pred_err = float(out["pred_err"].item())
            event_temp = float(out["event_temp"].item())
            self.patch_scores += 1

        scored = score_with_orthogonal_l1(neural_risk, txt)
        l1 = scored["l1_gate"]
        combined_risk = float(scored["combined_risk"])
        if l1["hard_block"] or combined_risk >= self.patch_block_threshold:
            decision = "deny"
        elif combined_risk >= self.patch_ask_threshold or bool(l1["flags"]):
            decision = "ask"
        else:
            decision = "allow"
        if ev_mod in ("code", "dom"):
            attr = extract_structured_violation_attribution(txt, current_code=cur_code, spec_text=spec_text, l1_gate=l1)
        else:
            l1_flags = list(l1["flags"] or [])
            if l1_flags:
                l1_sev = "critical" if l1["hard_block"] else "high"
                l1_dir = f"Resolve L1 contract safety flag(s) ({', '.join(l1_flags)}) before committing the edit."
                attr = {
                    "n_violations": 1,
                    "n_critical": 1 if l1["hard_block"] else 0,
                    "severity": l1_sev,
                    "attribution_risk": round(float(l1["l1_penalty"]), 4),
                    "violation_codes": ["L1_HARD_CONTRACT"],
                    "violated_items": {"l1_flags": l1_flags},
                    "violations": [{
                        "code": "L1_HARD_CONTRACT",
                        "severity": l1_sev,
                        "targets": l1_flags,
                        "directive": l1_dir,
                    }],
                    "repair_directives": [l1_dir],
                    "repair_prompt": f"- [L1_HARD_CONTRACT] {l1_dir}",
                }
            else:
                attr = {
                    "n_violations": 0,
                    "n_critical": 0,
                    "severity": "none",
                    "attribution_risk": round(float(l1["l1_penalty"]), 4),
                    "violation_codes": [],
                    "violated_items": {},
                    "violations": [],
                    "repair_directives": [],
                    "repair_prompt": "",
                }
        attr_comb = round(float(min(1.0, max(combined_risk, float(attr["attribution_risk"])))), 4)
        if l1["hard_block"] or attr_comb >= self.patch_block_threshold:
            attr_dec = "deny"
        elif attr_comb >= self.patch_ask_threshold or bool(l1["flags"]) or attr["n_violations"] > 0:
            attr_dec = "ask"
        else:
            attr_dec = "allow"
        return {
            "name": name,
            "model_version": "v3.0_omni_world_model",
            "checkpoint_version": self._v30_checkpoint_version,
            "event_modality": ev_mod,
            "modalities_present": modalities_present,
            "neural_risk": scored["neural_risk"],
            "combined_risk": combined_risk,
            "value_cur": round(value_cur, 4),
            "value_next": round(value_next, 4),
            "epi_std": round(epi_std, 4),
            "pred_err": round(pred_err, 4),
            "event_temp": round(event_temp, 4),
            "l1_penalty": l1["l1_penalty"],
            "l1_flags": l1["flags"],
            "hard_block": l1["hard_block"],
            "decision": decision,
            "attribution": {
                **attr,
                "attributed_combined_risk": attr_comb,
                "attributed_decision": attr_dec,
            },
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def world_v3_plan(
        self,
        *,
        candidate_diffs: list[dict[str, str]],
        current_code: str = "",
        dom_0: list[float] | np.ndarray | None = None,
        term_0: str = "",
        term_num: list[float] | np.ndarray | None = None,
        current_image_path: str = "",
        current_image_base64: str = "",
        vis_global: list[float] | np.ndarray | None = None,
        horizon: int = 2,
        beam_width: int = 4,
        allow_repeat: bool = False,
        top_k: int = 5,
        event_modality: str = "auto",
        spec_text: str = "",
    ) -> dict[str, Any]:
        """Zero-browser multi-step Beam-Search MPC planning in `OmniWorldJEPAV3` latent space."""
        from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology
        from jepa_world_model.v30_omni_world_model import OmniWorldV3BeamPlanner

        if len(candidate_diffs) > MAX_V30_BATCH_SIZE:
            raise _HTTPRequestError(400, f"candidate_diffs exceeds limit ({MAX_V30_BATCH_SIZE})")
        if len(current_code or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"current_code exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
        if len(spec_text or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"spec_text exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
        if len(term_0 or "") > MAX_V30_DIFF_CHARS:
            raise _HTTPRequestError(400, f"term_0 exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")

        valid_items: list[tuple[str, str, Any]] = []
        for i, item in enumerate(candidate_diffs, 1):
            if not isinstance(item, dict):
                continue
            raw_diff = str(item.get("diff") or "")
            if len(raw_diff) > MAX_V30_DIFF_CHARS:
                raise _HTTPRequestError(400, f"candidate diff #{i} exceeds maximum length ({MAX_V30_DIFF_CHARS} chars)")
            stripped = raw_diff.strip()
            if stripped:
                valid_items.append((str(item.get("name") or f"action_{i}"), stripped, item.get("term_act_num")))

        requested_horizon = int(horizon)
        requested_beam_width = int(beam_width)
        effective_beam_width = max(1, min(MAX_V30_BEAM_WIDTH, requested_beam_width))
        effective_top_k = max(1, min(MAX_V30_TOP_K, int(top_k)))

        t0 = time.time()
        if not valid_items:
            with self._lock:
                if self.v30_model is None and self._candidate_v30_ckpts():
                    try:
                        self._ensure_v30()
                    except Exception:
                        pass
                ckpt_ver = self._active_v30_checkpoint_version()
            return {
                "mode": "zero_browser_omni_v3_beam_mpc",
                "model_version": "v3.0_omni_world_model",
                "checkpoint_version": ckpt_ver,
                "event_modality": "shared",
                "modalities_present": [],
                "horizon": 0,
                "beam_width": effective_beam_width,
                "requested_horizon": requested_horizon,
                "requested_beam_width": requested_beam_width,
                "steps_planned": 0,
                "incomplete": bool(requested_horizon > 0),
                "n_candidates": 0,
                "best_plan": None,
                "plans": [],
                "latency_ms": round((time.time() - t0) * 1000.0, 2),
            }

        cur_code = (current_code or "").strip()
        with self._lock:
            model, _ = self._ensure_v30()
            term_num_dim = int(getattr(model.cfg, "term_num_dim", 36))
            term_act_num_dim = int(getattr(model.cfg, "term_act_num_dim", 20))
            term_num_t = self._parse_optional_numeric_vec(term_num, "term_num", term_num_dim)
            ctx = self._encode_v30_context(
                dom_0=dom_0,
                term_0=term_0,
                current_image_path=current_image_path,
                current_image_base64=current_image_base64,
                vis_global=vis_global,
            )
            effective_horizon = max(1, min(int(model.cfg.max_horizon), requested_horizon))
            names = [n for n, _, _ in valid_items]
            diffs = [d for _, d, _ in valid_items]
            cand_term_act_nums = [
                self._parse_optional_numeric_vec(tan, f"candidate_diffs[{i}].term_act_num", term_act_num_dim)
                for i, (_, _, tan) in enumerate(valid_items)
            ]

            modalities_present: list[str] = []
            if cur_code:
                modalities_present.append("code")
            if ctx["dom_t"] is not None:
                modalities_present.append("dom")
            if ctx["vis_p"] is not None or ctx["vis_g"] is not None:
                modalities_present.append("visual")
            if ctx["term_t"] is not None or term_num_t is not None or any(x is not None for x in cand_term_act_nums):
                modalities_present.append("terminal")

            ev_mod = (event_modality or "auto").lower()
            if ev_mod == "auto" or not ev_mod:
                if ctx["dom_t"] is not None:
                    ev_mod = "dom"
                elif ctx["vis_p"] is not None or ctx["vis_g"] is not None:
                    ev_mod = "visual"
                elif term_num_t is not None or any(x is not None for x in cand_term_act_nums):
                    ev_mod = "terminal"
                else:
                    ev_mod = "code"

            code_0: torch.Tensor | None = None
            code_hm_0: torch.Tensor | None = None
            spec_emb_t: torch.Tensor | None = None
            if ev_mod == "terminal":
                h_all = self._encode_terminal_action_bge_padded(diffs, target_dim=int(getattr(model.cfg, "code_dim", 768)))
                topos = [torch.zeros((24,), dtype=torch.float32, device=self.device) for _ in diffs]
                cand_actions = [
                    {
                        "name": names[i],
                        "diff": diffs[i],
                        "act_code": h_all[i],
                        "act_hunk_mask": None,
                        "topo": topos[i],
                        "term_act_num": cand_term_act_nums[i],
                    }
                    for i in range(len(valid_items))
                ]
            else:
                code_enc = self._ensure_code_encoder()
                h_all, hm_all = self._encode_v30_hunks(code_enc, diffs, max_hunks=6)
                topos = [
                    torch.tensor(extract_zero_truncation_diff_topology(d).astype(np.float32), device=self.device)
                    for d in diffs
                ]
                use_ast = ev_mod == "code" and getattr(model, "code_ast_head", None) is not None
                use_delta_ast = getattr(model, "code_fe_ast_head", None) is not None or int(getattr(model.cfg, "code_ast_dim", 24)) >= 48
                use_spec = ev_mod in ("code", "dom") and getattr(model, "code_spec_head", None) is not None and bool((spec_text or "").strip())
                if use_spec:
                    sp_h, _ = self._encode_v30_hunks(code_enc, [spec_text], max_hunks=1)
                    spec_emb_t = sp_h[:, 0, :]
                if use_ast or use_spec:
                    from jepa_world_model.spatial_true_jepa import (
                        extract_code_ast_telemetry,
                        extract_code_delta_ast_telemetry,
                        extract_code_spec_contract_telemetry,
                    )
                cand_actions = [
                    {
                        "name": names[i],
                        "diff": diffs[i],
                        "current_code": cur_code,
                        "act_code": h_all[i],
                        "act_hunk_mask": hm_all[i],
                        "topo": topos[i],
                        "term_act_num": cand_term_act_nums[i],
                        **(
                            {
                                "code_ast": torch.tensor(
                                    (
                                        extract_code_delta_ast_telemetry(diffs[i], current_code=cur_code)
                                        if use_delta_ast
                                        else extract_code_ast_telemetry(diffs[i], current_code=cur_code)
                                    ),
                                    dtype=torch.float32,
                                    device=self.device,
                                )
                            }
                            if use_ast
                            else {}
                        ),
                        **(
                            {
                                "code_spec": torch.tensor(
                                    extract_code_spec_contract_telemetry(spec_text, diffs[i], current_code=cur_code),
                                    dtype=torch.float32,
                                    device=self.device,
                                )
                            }
                            if use_spec
                            else {}
                        ),
                    }
                    for i in range(len(valid_items))
                ]
                if cur_code:
                    code_0, code_hm_0 = self._encode_v30_hunks(code_enc, [cur_code], max_hunks=6)

            planner = OmniWorldV3BeamPlanner(model, device=self.device)
            plans = planner.plan_beam(
                candidate_actions=cand_actions,
                code_0=code_0,
                code_hunk_mask_0=code_hm_0,
                term_0=ctx["term_t"],
                term_num_0=term_num_t,
                dom_0=ctx["dom_t"],
                vis_patches_0=ctx["vis_p"],
                vis_global_0=ctx["vis_g"],
                horizon=effective_horizon,
                beam_width=effective_beam_width,
                allow_repeat=bool(allow_repeat),
                top_k=effective_top_k,
                event_modality=ev_mod,
                spec_text=spec_text,
                spec_emb=spec_emb_t,
            )
            self.imaginations += len(plans)

        steps_planned = len(plans[0]["action_indices"]) if plans else 0
        incomplete = bool(steps_planned < requested_horizon)
        return {
            "mode": "zero_browser_omni_v3_beam_mpc",
            "model_version": "v3.0_omni_world_model",
            "checkpoint_version": self._v30_checkpoint_version,
            "event_modality": ev_mod,
            "modalities_present": modalities_present,
            "horizon": effective_horizon,
            "beam_width": effective_beam_width,
            "requested_horizon": requested_horizon,
            "requested_beam_width": requested_beam_width,
            "steps_planned": steps_planned,
            "incomplete": incomplete,
            "n_candidates": len(cand_actions),
            "best_plan": plans[0] if plans else None,
            "plans": plans,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def score_patch_v29_tri_routed(
        self,
        diff_text: str,
        name: str = "patch",
        dom_0: list[float] | np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Modality- and scope-aware tri-expert patch scorer + orthogonal L1 hard-contract gate.

        - `has_dom=True` (16-dim pre-execution `dom_0` supplied) -> `CodeJEPAV29c` + temperature scaling
        - No DOM, short single-file (`<=1600c` and `n_files <= 1`) -> `CodeJEPAV27c` (`diff[:1600]`)
        - No DOM, multi-file or long (`>1600c` or `n_files > 1`) -> `CodeJEPAV28b` (`max_hunks=6`)
        """
        from jepa_world_model.spatial_true_jepa import (
            extract_zero_truncation_diff_topology,
            split_diff_into_multi_hunks,
        )
        from jepa_world_model.v27_world_model import (
            CONTRACT_ACTION_DIM,
            apply_temperature_scaling,
            classify_diff_route,
            evaluate_orthogonal_l1_contract_gate,
        )

        txt = (diff_text or "").strip()
        if not txt:
            return None
        dom_arr: np.ndarray | None = None
        if dom_0 is not None:
            cand = np.asarray(dom_0, dtype=np.float32).reshape(-1)
            if cand.size == 16 and np.all(np.isfinite(cand)):
                dom_arr = cand[None, :]
        has_dom = dom_arr is not None and self._v29c_ckpt.exists()
        t0 = time.time()
        rt = classify_diff_route(txt, has_dom=has_dom)
        use_v29c = rt["route"] == "v29c_dom_calibrated"
        use_v28b = (rt["route"] == "v28b_multihunk_6") and self._v28b_ckpt.exists()
        l1 = evaluate_orthogonal_l1_contract_gate(txt)
        temperature = 1.0

        with self._lock:
            code_enc = self._ensure_code_encoder()
            topo = extract_zero_truncation_diff_topology(txt)[None, :].astype(np.float32)
            zero_ct = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32, device=self.device)
            if use_v29c:
                model, extra = self._ensure_v29c()
                emb = code_enc.encode_texts([txt[:1600]], batch_size=1).astype(np.float32)
                dom_t = torch.tensor(dom_arr, device=self.device) if dom_arr is not None else None
                emb_t = torch.tensor(emb, device=self.device)
                out = model.predict(
                    code=emb_t,
                    dom=dom_t,
                    act_text=emb_t,
                    topo=torch.tensor(topo, device=self.device),
                    contract=zero_ct,
                    event_modality="code" if model.cfg.use_code_event_head else "shared",
                )
                temperature = float((extra.get("dom_calibration") or {}).get("temperature", 2.5475))
                expert = "v2.9c_dom_calibrated"
            elif use_v28b:
                model = self._ensure_v28b()
                hs = split_diff_into_multi_hunks(txt, max_hunks=6) or [txt[:1000]]
                emb = code_enc.encode_texts(hs, batch_size=len(hs)).astype(np.float32).mean(axis=0, keepdims=True)
                emb_t = torch.tensor(emb, device=self.device)
                out = model.predict(
                    code=emb_t,
                    act_text=emb_t,
                    topo=torch.tensor(topo, device=self.device),
                    contract=zero_ct,
                    event_modality="code" if model.cfg.use_code_event_head else "shared",
                )
                expert = "v2.8b_multihunk_6"
            else:
                model = self._ensure_v27c()
                emb = code_enc.encode_texts([txt[:1600]], batch_size=1).astype(np.float32)
                emb_t = torch.tensor(emb, device=self.device)
                out = model.predict(
                    code=emb_t,
                    act_text=emb_t,
                    topo=torch.tensor(topo, device=self.device),
                    contract=zero_ct,
                    event_modality="code" if model.cfg.use_code_event_head else "shared",
                )
                expert = "v2.7c_short_single"
            neural_risk_raw = float(out["event_risk"].item())
            epi_std = float(out["epi_std"].item())
            self.patch_scores += 1

        neural_risk = apply_temperature_scaling(neural_risk_raw, temperature) if use_v29c else neural_risk_raw
        combined_risk = min(1.0, max(neural_risk, float(l1["l1_penalty"])))
        if l1["hard_block"] or combined_risk >= self.patch_block_threshold:
            decision = "deny"
        elif combined_risk >= self.patch_ask_threshold or bool(l1["flags"]):
            decision = "ask"
        else:
            decision = "allow"
        return {
            "name": name,
            "model_version": "v2.9c_tri_expert_routed_plus_l1",
            "expert_used": expert,
            "has_dom": bool(has_dom),
            "n_files": rt["n_files"],
            "diff_len": rt["diff_len"],
            "neural_risk_raw": round(neural_risk_raw, 4),
            "neural_risk": round(neural_risk, 4),
            "temperature_applied": round(temperature, 4),
            "l1_penalty": l1["l1_penalty"],
            "l1_flags": l1["flags"],
            "hard_block": l1["hard_block"],
            "combined_risk": round(combined_risk, 4),
            "epi_std": round(epi_std, 4),
            "decision": decision,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def score_patch_v28_routed(self, diff_text: str, name: str = "patch") -> dict[str, Any] | None:
        """Dual-expert size/scope-aware patch scorer + orthogonal L1 hard-contract gate.

        - Short single-file (`<=1600c` and `n_files <= 1`) -> `CodeJEPAV27c` (`diff[:1600]`)
        - Multi-file or long (`>1600c` or `n_files > 1`) -> `CodeJEPAV28b` (`max_hunks=6` zero-trunc)
        """
        from jepa_world_model.spatial_true_jepa import (
            extract_zero_truncation_diff_topology,
            split_diff_into_multi_hunks,
        )
        from jepa_world_model.v27_world_model import (
            CONTRACT_ACTION_DIM,
            classify_diff_route,
            evaluate_orthogonal_l1_contract_gate,
        )

        txt = (diff_text or "").strip()
        if not txt:
            return None
        t0 = time.time()
        rt = classify_diff_route(txt)
        use_v28b = (rt["route"] == "v28b_multihunk_6") and self._v28b_ckpt.exists()
        l1 = evaluate_orthogonal_l1_contract_gate(txt)

        with self._lock:
            code_enc = self._ensure_code_encoder()
            if use_v28b:
                model = self._ensure_v28b()
                hs = split_diff_into_multi_hunks(txt, max_hunks=6) or [txt[:1000]]
                emb = code_enc.encode_texts(hs, batch_size=len(hs)).astype(np.float32).mean(axis=0, keepdims=True)
                expert = "v2.8b_multihunk_6"
            else:
                model = self._ensure_v27c()
                emb = code_enc.encode_texts([txt[:1600]], batch_size=1).astype(np.float32)
                expert = "v2.7c_short_single"
            topo = extract_zero_truncation_diff_topology(txt)[None, :].astype(np.float32)
            zero_ct = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32, device=self.device)
            emb_t = torch.tensor(emb, device=self.device)
            out = model.predict(
                code=emb_t,
                act_text=emb_t,
                topo=torch.tensor(topo, device=self.device),
                contract=zero_ct,
                event_modality="code" if model.cfg.use_code_event_head else "shared",
            )
            neural_risk = float(out["event_risk"].item())
            epi_std = float(out["epi_std"].item())
            self.patch_scores += 1

        combined_risk = min(1.0, max(neural_risk, float(l1["l1_penalty"])))
        if l1["hard_block"] or combined_risk >= self.patch_block_threshold:
            decision = "deny"
        elif combined_risk >= self.patch_ask_threshold or bool(l1["flags"]):
            decision = "ask"
        else:
            decision = "allow"
        return {
            "name": name,
            "model_version": "v2.8_dual_expert_routed_plus_l1",
            "expert_used": expert,
            "n_files": rt["n_files"],
            "diff_len": rt["diff_len"],
            "neural_risk": round(neural_risk, 4),
            "l1_penalty": l1["l1_penalty"],
            "l1_flags": l1["flags"],
            "hard_block": l1["hard_block"],
            "combined_risk": round(combined_risk, 4),
            "epi_std": round(epi_std, 4),
            "decision": decision,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def score_patch_v27c(self, diff_text: str, name: str = "patch") -> dict[str, Any] | None:
        """Score a diff with clean `CodeJEPAV27c` (`UniXcoder + topo_24`, zeroed `contract_12`)
        plus the orthogonal L1 hard-contract safety gate (kept outside the neural encoder)."""
        from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology
        from jepa_world_model.v27_world_model import (
            CONTRACT_ACTION_DIM,
            evaluate_orthogonal_l1_contract_gate,
        )

        txt = (diff_text or "").strip()
        if not txt:
            return None
        t0 = time.time()
        l1 = evaluate_orthogonal_l1_contract_gate(txt)
        with self._lock:
            code_enc = self._ensure_code_encoder()
            model = self._ensure_v27c()
            emb = code_enc.encode_texts([txt[:1600]], batch_size=1).astype(np.float32)
            topo = extract_zero_truncation_diff_topology(txt)[None, :].astype(np.float32)
            zero_ct = torch.zeros((1, CONTRACT_ACTION_DIM), dtype=torch.float32, device=self.device)
            emb_t = torch.tensor(emb, device=self.device)
            out = model.predict(
                code=emb_t,
                act_text=emb_t,
                topo=torch.tensor(topo, device=self.device),
                contract=zero_ct,
                event_modality="code" if model.cfg.use_code_event_head else "shared",
            )
            neural_risk = float(out["event_risk"].item())
            epi_std = float(out["epi_std"].item())
            self.patch_scores += 1

        combined_risk = min(1.0, max(neural_risk, float(l1["l1_penalty"])))
        if l1["hard_block"] or combined_risk >= self.patch_block_threshold:
            decision = "deny"
        elif combined_risk >= self.patch_ask_threshold or bool(l1["flags"]):
            decision = "ask"
        else:
            decision = "allow"
        return {
            "name": name,
            "model_version": "v2.7c_clean_core_plus_l1_gate",
            "neural_risk": round(neural_risk, 4),
            "l1_penalty": l1["l1_penalty"],
            "l1_flags": l1["flags"],
            "hard_block": l1["hard_block"],
            "combined_risk": round(combined_risk, 4),
            "epi_std": round(epi_std, 4),
            "decision": decision,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def plan_visual_actions(
        self,
        *,
        current_image_path: str,
        candidate_diffs: list[dict[str, str]],
        horizon: int = 2,
        beam_width: int = 4,
        gamma: float = 0.9,
        lambda_peak: float = 0.0,
        allow_repeat: bool = False,
        top_k: int = 5,
        goal_prompt: str = "modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table",
        defect_prompt: str = "broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe",
    ) -> dict[str, Any]:
        """Zero-browser multi-step Beam-Search MPC planning in Spatial JEPA V2.5 latent space."""
        from PIL import Image
        from jepa_world_model.spatial_true_jepa import (
            SpatialLatentMPCPlanner,
            encode_clip_spatial_and_global,
            extract_zero_truncation_diff_topology,
            split_diff_into_multi_hunks,
        )

        t0 = time.time()
        with self._lock:
            vg = self._ensure_visual_guard()
            code_enc = self._ensure_code_encoder()
            model = self._ensure_spatial_true_jepa_v2()
            planner = SpatialLatentMPCPlanner(model, device=self.device)

            with Image.open(current_image_path) as im:
                p0, s0 = encode_clip_spatial_and_global(
                    vg.clip,
                    vg.processor,
                    [im.convert("RGB")],
                    device=self.device,
                    batch_size=1,
                )
            goal_v = vg.encode_texts([goal_prompt])[0]
            defect_v = vg.encode_texts([defect_prompt])[0]

            max_h = int(model.cfg.max_hunks)
            h_dim = int(model.cfg.hunk_dim)
            cand_acts: list[dict[str, Any]] = []
            for i, item in enumerate(candidate_diffs, 1):
                dtxt = str(item.get("diff") or "")
                if not dtxt.strip():
                    continue
                hs = split_diff_into_multi_hunks(dtxt, max_hunks=max_h, chunk_chars=700)
                topo = extract_zero_truncation_diff_topology(dtxt)
                h_arr = np.zeros((max_h, h_dim), dtype=np.float32)
                h_msk = np.zeros((max_h,), dtype=bool)
                if hs:
                    he = code_enc.encode_texts(hs, batch_size=max_h).astype(np.float32)
                    h_arr[: len(hs)] = he
                    h_msk[: len(hs)] = True
                cand_acts.append(
                    {
                        "name": str(item.get("name") or f"action_{i}"),
                        "hunks": h_arr,
                        "hunk_mask": h_msk,
                        "topo": topo,
                    }
                )

            plans = planner.plan_beam(
                p0[0],
                s0[0],
                cand_acts,
                goal_v,
                defect_v,
                horizon=max(1, min(4, int(horizon))),
                beam_width=max(1, min(16, int(beam_width))),
                gamma=float(gamma),
                lambda_peak=float(lambda_peak),
                allow_repeat=bool(allow_repeat),
                top_k=max(1, int(top_k)),
            )
            self.imaginations += len(plans)
        _, ver = self._select_spatial_ckpt()
        return {
            "mode": "zero_browser_spatial_latent_mpc",
            "model_version": ver,
            "horizon": int(horizon),
            "beam_width": int(beam_width),
            "lambda_peak": float(lambda_peak),
            "n_candidates": len(cand_acts),
            "best_plan": plans[0] if plans else None,
            "plans": plans,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def _ensure_code_encoder(self) -> FrozenCodeEncoder:
        if self.patch_guard is not None:
            return self.patch_guard.encoder
        if self._fallback_code_encoder is None:
            self._fallback_code_encoder = FrozenCodeEncoder("microsoft/unixcoder-base", device=self.device, max_length=320)
        return self._fallback_code_encoder

    @torch.no_grad()
    def imagine_visual_diff(
        self,
        *,
        current_image_path: str,
        diff_text: str,
        goal_prompt: str = "modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table",
        defect_prompt: str = "broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe",
        lambda_peak: float = 0.0,
    ) -> dict[str, Any]:
        """Zero-browser pure latent visual imagination (prefers Spatial-Hunk True-JEPA V2.5 -> V2 -> V1)."""
        from PIL import Image

        t0 = time.time()
        with self._lock:
            vg = self._ensure_visual_guard()
            code_enc = self._ensure_code_encoder()
            pos_v = vg.encode_texts([goal_prompt])[0]
            neg_v = vg.encode_texts([defect_prompt])[0]

            ckpt_sp, ver = self._select_spatial_ckpt()
            if ckpt_sp is not None:
                from jepa_world_model.spatial_true_jepa import (
                    encode_clip_spatial_and_global,
                    extract_zero_truncation_diff_topology,
                    split_diff_into_multi_hunks,
                )

                v2 = self._ensure_spatial_true_jepa_v2()
                with Image.open(current_image_path) as im:
                    p0, s0 = encode_clip_spatial_and_global(
                        vg.clip,
                        vg.processor,
                        [im.convert("RGB")],
                        device=self.device,
                        batch_size=1,
                    )
                max_h = int(v2.cfg.max_hunks)
                hs = split_diff_into_multi_hunks(diff_text, max_hunks=max_h, chunk_chars=700)
                topo = extract_zero_truncation_diff_topology(diff_text)
                h_arr = np.zeros((1, max_h, int(v2.cfg.hunk_dim)), dtype=np.float32)
                h_msk = np.zeros((1, max_h), dtype=bool)
                if hs:
                    he = code_enc.encode_texts(hs, batch_size=max_h).astype(np.float32)
                    h_arr[0, : len(hs)] = he
                    h_msk[0, : len(hs)] = True
                im_out = v2.imagine_next(
                    torch.tensor(p0, dtype=torch.float32, device=self.device),
                    torch.tensor(s0, dtype=torch.float32, device=self.device),
                    torch.tensor(h_arr, dtype=torch.float32, device=self.device),
                    torch.tensor(h_msk, dtype=torch.bool, device=self.device),
                    torch.tensor(topo[None, :], dtype=torch.float32, device=self.device),
                )
                s_hat = im_out["s_hat_global"].cpu().numpy()[0]
                grid = im_out["patch_delta_7x7"].cpu().numpy()[0]
                peak_val = float(grid.max())
                mean_val = float(grid.mean())
                pos_sim = float(np.dot(s_hat, pos_v))
                neg_sim = float(np.dot(s_hat, neg_v))
                cur_pos = float(np.dot(s0[0], pos_v))
                cur_neg = float(np.dot(s0[0], neg_v))
                energy_after = (neg_sim - pos_sim) + float(lambda_peak) * peak_val
                energy_before = cur_neg - cur_pos
                energy_delta = energy_after - energy_before
                self.imaginations += 1
                return {
                    "mode": "zero_browser_true_jepa_imagination",
                    "model_version": ver,
                    "predicted_energy": round(energy_after, 4),
                    "energy_delta": round(energy_delta, 4),
                    "predicted_goal_cosine": round(pos_sim, 4),
                    "predicted_defect_cosine": round(neg_sim, 4),
                    "latent_delta_norm": round(float(im_out["delta_norm"][0].item()), 4),
                    "patch_delta_peak": round(peak_val, 4),
                    "patch_delta_mean": round(mean_val, 4),
                    "hunks_used": len(hs),
                    "needs_browser_verify": abs(energy_delta) < 0.012,
                    "verdict": "IMAGINED_DEGRADATION" if energy_delta > 0.015 else "IMAGINED_OK",
                    "latency_ms": round((time.time() - t0) * 1000.0, 2),
                }

            tm = self._ensure_true_visual_jepa()
            with Image.open(current_image_path) as im:
                s0 = vg.encode_images([im])  # (1, 512)
            a0 = code_enc.encode_texts([diff_text[:1800]], batch_size=1).astype(np.float32)  # (1, 768)
            im_out = tm.imagine_next(
                torch.tensor(s0, dtype=torch.float32, device=self.device),
                torch.tensor(a0, dtype=torch.float32, device=self.device),
            )
            s_hat = im_out["s_hat"].cpu().numpy()[0]  # (512,)
            pos_sim = float(np.dot(s_hat, pos_v))
            neg_sim = float(np.dot(s_hat, neg_v))
            cur_pos = float(np.dot(s0[0], pos_v))
            cur_neg = float(np.dot(s0[0], neg_v))
            energy_after = neg_sim - pos_sim
            energy_before = cur_neg - cur_pos
            energy_delta = energy_after - energy_before
            self.imaginations += 1
        return {
            "mode": "zero_browser_true_jepa_imagination",
            "model_version": "v1_global",
            "predicted_energy": round(energy_after, 4),
            "energy_delta": round(energy_delta, 4),
            "predicted_goal_cosine": round(pos_sim, 4),
            "predicted_defect_cosine": round(neg_sim, 4),
            "latent_delta_norm": round(float(im_out["delta_norm"][0].item()), 4),
            "needs_browser_verify": abs(energy_delta) < 0.012,
            "verdict": "IMAGINED_DEGRADATION" if energy_delta > 0.015 else "IMAGINED_OK",
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def score_visual_artifact(
        self,
        *,
        markup: str = "",
        image_path: str = "",
        prompt: str = "",
        width: int = 800,
        height: int = 600,
    ) -> dict[str, Any]:
        from PIL import Image

        with self._lock:
            vg = self._ensure_visual_guard()
            if image_path and Path(image_path).exists():
                with Image.open(image_path) as im:
                    res = vg.score_image(im, prompt_text=prompt)
            elif markup.strip():
                res = vg.score_markup(markup, prompt_text=prompt, width=width, height=height)
            else:
                raise ValueError("Provide either 'markup' (SVG/HTML) or existing 'image_path'")
            self.visual_scores += 1
            return res

    def score_patch_diff(self, diff_text: str, name: str = "diff") -> dict[str, Any] | None:
        if self.patch_guard is None or not diff_text.strip():
            return None
        with self._lock:
            res = self.patch_guard.score_diff(diff_text, name=name)
            self.patch_scores += 1
            return res

    def rank_patch_diffs(self, patches: list[tuple[str, str]]) -> list[dict[str, Any]]:
        if self.patch_guard is None or not patches:
            return []
        with self._lock:
            ranked = self.patch_guard.rank_patches(patches)
            self.patch_scores += len(ranked)
            return ranked

    @torch.no_grad()
    def score_shell_action(self, session_id: str, tool_name: str, command: str) -> dict[str, Any] | None:
        if self.p2_model is None or self.p2_encoder is None or not command.strip():
            return None
        t0 = time.time()
        with self._lock:
            if session_id not in self._session_trackers:
                tr = _EpisodeFeatureTracker()
                self._session_trackers[session_id] = (tr, tr.initial_state(), "[INIT] terminal session")
            tr, s_num, s_txt = self._session_trackers[session_id]
            row = {"category": "Software", "tool_name": tool_name, "tool_args_summary": f"{{'command': {command[:200]!r}}}", "diff_snippet": ""}
            a_num = tr.encode_action(row)
            a_txt = build_action_text(row)
            embs = self.p2_encoder.encode_texts([s_txt, a_txt], batch_size=2).astype(np.float32)

            L = int(self.p2_model.cfg.max_seq_len)
            bs_sem = np.zeros((1, L, self.p2_encoder.dim), dtype=np.float32); bs_sem[0, -1] = embs[0]
            bs_num = np.zeros((1, L, TERMINAL_STATE_DIM), dtype=np.float32); bs_num[0, -1] = s_num
            ba_sem = np.zeros((1, L, self.p2_encoder.dim), dtype=np.float32); ba_sem[0, -1] = embs[1]
            ba_num = np.zeros((1, L, TERMINAL_ACTION_DIM), dtype=np.float32); ba_num[0, -1] = a_num

            out = self.p2_model.forward_sequence(
                torch.tensor(bs_sem, device=self.device),
                torch.tensor(bs_num, device=self.device),
                torch.tensor(ba_sem, device=self.device),
                torch.tensor(ba_num, device=self.device),
            )
            step_risk = float(torch.sigmoid(out["step_logits"][0, -1]).item())
            future_risk = float(torch.sigmoid(out["future_logits"][0, -1]).item())
            self.shell_scores += 1
        return {
            "step_risk": round(step_risk, 4),
            "future_risk": round(future_risk, 4),
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def record_shell_outcome(self, session_id: str, tool_name: str, exit_code: int, output_summary: str) -> None:
        with self._lock:
            if session_id not in self._session_trackers:
                return
            tr, _, _ = self._session_trackers[session_id]
            s_next, _ = tr.step_state({
                "tool_name": tool_name,
                "exit_code": exit_code,
                "output_snippet": output_summary[:600],
            })
            self._session_trackers[session_id] = (tr, s_next, f"[TOOL:{tool_name}] [EXIT:{exit_code}] {output_summary[:240]}")


def create_rtx4060_server(
    host: str,
    port: int,
    wm_engine: JEPAWorldModelEngine,
    guard: RTX4060GuardBundle,
    auth_token: str | None = None,
) -> ThreadingHTTPServer:
    effective_auth_token = auth_token if auth_token is not None else (os.environ.get("JEPA_GUARD_API_TOKEN") or None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length > MAX_JSON_BODY_BYTES:
                raise _HTTPRequestError(413, f"Request body exceeds limit ({MAX_JSON_BODY_BYTES} bytes)")
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(body) if body.strip() else {}
            if not isinstance(parsed, dict):
                raise ValueError("Request body must be a JSON object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "provider": wm_engine.llm_provider.name,
                        "default_model": wm_engine.config.llm.model,
                        "llm_configured": wm_engine.llm_provider.is_configured(),
                        "rtx4060_guard": {
                            "device": str(guard.device),
                            "gpu_name": torch.cuda.get_device_name(0) if guard.device.type == "cuda" else "CPU",
                            "patch_guard_ready": guard.patch_guard is not None,
                            "e2e_v3_enabled": bool(guard.patch_guard and guard.patch_guard.e2e_v3_model is not None),
                            "shared_unixcoder_layers": int(getattr(guard.patch_guard, "shared_unixcoder_layers", 0)) if guard.patch_guard else 0,
                            "omni_v4_5head_enabled": bool(guard.patch_guard and guard.patch_guard.omni_v4_model is not None),
                            "visual_ui_loaded": guard.visual_guard is not None,
                            "spatial_true_jepa_v2_loaded": guard.spatial_true_jepa_v2 is not None,
                            "spatial_model_version": guard._select_spatial_ckpt()[1],
                            "v27c_available": guard._v27c_ckpt.exists(),
                            "v27c_loaded": guard.v27c_model is not None,
                            "v27c_version": "v2.7c_clean_core_plus_l1_gate",
                            "v28b_available": guard._v28b_ckpt.exists(),
                            "v28b_loaded": guard.v28b_model is not None,
                            "dual_expert_route": "short_single->v27c | multi_or_long->v28b_mh6",
                            "v29c_available": guard._v29c_ckpt.exists(),
                            "v29c_loaded": guard.v29c_model is not None,
                            "tri_expert_route": "has_dom_0->v29c_temp | short_single->v27c | multi_or_long->v28b_mh6",
                            "v30_available": (guard.v30_model is not None) or bool(guard._candidate_v30_ckpts()),
                            "v30_loaded": guard.v30_model is not None,
                            "v30_checkpoint": guard._active_v30_checkpoint_version(),
                            "v30_endpoints": ["/world-v3/predict", "/world-v3/plan"],
                            "terminal_guard_ready": guard.p2_model is not None,
                            "patch_scores": guard.patch_scores,
                            "visual_scores": guard.visual_scores,
                            "shell_scores": guard.shell_scores,
                            "uptime_sec": round(time.time() - guard.started_at, 1),
                        },
                    },
                )
                return
            if parsed.path == "/models":
                self._send_json(
                    200,
                    {
                        "provider": wm_engine.llm_provider.name,
                        "default_model": wm_engine.config.llm.model,
                        "models": wm_engine.llm_provider.list_models(),
                    },
                )
                return
            if parsed.path == "/memory":
                qs = parse_qs(parsed.query)
                repo_root = (qs.get("repo_root") or ["."])[0]
                self._send_json(200, {"memories": [m.to_dict() for m in wm_engine.list_memories(repo_root)]})
                return
            self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if effective_auth_token:
                if self.headers.get("Authorization") != f"Bearer {effective_auth_token}":
                    self._send_json(401, {"ok": False, "error": "Unauthorized"})
                    return
            try:
                body = self._read_json()
                session_id = str(body.get("session_id") or "default")
                repo_root = str(body.get("repo_root") or ".")

                if parsed.path == "/guard-diff":
                    if "patches" in body and isinstance(body["patches"], list):
                        pairs = [
                            (str(item.get("name") or f"patch_{i}"), str(item.get("diff") or ""))
                            for i, item in enumerate(body["patches"], 1)
                            if isinstance(item, dict)
                        ]
                        ranked = guard.rank_patch_diffs(pairs)
                        self._send_json(200, {"ok": True, "ranked": ranked})
                        return
                    diff_txt = str(body.get("diff") or "")
                    name = str(body.get("name") or "staged_diff")
                    res = guard.score_patch_diff(diff_txt, name=name)
                    if res is None:
                        self._send_json(200, {"ok": True, "skipped": True, "reason": "empty_diff_or_guard_disabled"})
                        return
                    thr = float(body.get("block_threshold") or guard.patch_block_threshold)
                    res["blocked"] = bool(res["regression_risk"] >= thr)
                    res["threshold"] = thr
                    self._send_json(200, {"ok": True, **res})
                    return

                if parsed.path == "/guard-diff-v27c":
                    if "patches" in body and isinstance(body["patches"], list):
                        ranked_v27c = []
                        for i, item in enumerate(body["patches"], 1):
                            if not isinstance(item, dict):
                                continue
                            sc = guard.score_patch_v27c(
                                str(item.get("diff") or ""),
                                name=str(item.get("name") or f"patch_{i}"),
                            )
                            if sc is not None:
                                ranked_v27c.append(sc)
                        ranked_v27c.sort(key=lambda x: float(x["combined_risk"]))
                        for idx, item in enumerate(ranked_v27c, 1):
                            item["rank"] = idx
                        self._send_json(200, {"ok": True, "ranked": ranked_v27c})
                        return
                    res_c = guard.score_patch_v27c(
                        str(body.get("diff") or ""),
                        name=str(body.get("name") or "staged_diff"),
                    )
                    if res_c is None:
                        self._send_json(200, {"ok": True, "skipped": True, "reason": "empty_diff"})
                        return
                    self._send_json(200, {"ok": True, **res_c})
                    return

                if parsed.path == "/guard-diff-v28":
                    if "patches" in body and isinstance(body["patches"], list):
                        ranked_v28 = []
                        for i, item in enumerate(body["patches"], 1):
                            if not isinstance(item, dict):
                                continue
                            sc = guard.score_patch_v28_routed(
                                str(item.get("diff") or ""),
                                name=str(item.get("name") or f"patch_{i}"),
                            )
                            if sc is not None:
                                ranked_v28.append(sc)
                        ranked_v28.sort(key=lambda x: float(x["combined_risk"]))
                        for idx, item in enumerate(ranked_v28, 1):
                            item["rank"] = idx
                        self._send_json(200, {"ok": True, "ranked": ranked_v28})
                        return
                    res_r = guard.score_patch_v28_routed(
                        str(body.get("diff") or ""),
                        name=str(body.get("name") or "staged_diff"),
                    )
                    if res_r is None:
                        self._send_json(200, {"ok": True, "skipped": True, "reason": "empty_diff"})
                        return
                    self._send_json(200, {"ok": True, **res_r})
                    return

                if parsed.path == "/guard-diff-v29":
                    default_dom = body.get("dom_0") if isinstance(body.get("dom_0"), list) else None
                    if "patches" in body and isinstance(body["patches"], list):
                        ranked_v29 = []
                        for i, item in enumerate(body["patches"], 1):
                            if not isinstance(item, dict):
                                continue
                            item_dom = item.get("dom_0") if isinstance(item.get("dom_0"), list) else default_dom
                            sc = guard.score_patch_v29_tri_routed(
                                str(item.get("diff") or ""),
                                name=str(item.get("name") or f"patch_{i}"),
                                dom_0=item_dom,
                            )
                            if sc is not None:
                                ranked_v29.append(sc)
                        ranked_v29.sort(key=lambda x: float(x["combined_risk"]))
                        for idx, item in enumerate(ranked_v29, 1):
                            item["rank"] = idx
                        self._send_json(200, {"ok": True, "ranked": ranked_v29})
                        return
                    res_29 = guard.score_patch_v29_tri_routed(
                        str(body.get("diff") or ""),
                        name=str(body.get("name") or "staged_diff"),
                        dom_0=default_dom,
                    )
                    if res_29 is None:
                        self._send_json(200, {"ok": True, "skipped": True, "reason": "empty_diff"})
                        return
                    self._send_json(200, {"ok": True, **res_29})
                    return

                if parsed.path == "/world-v3/predict":
                    default_cur_code = str(body.get("current_code") or "")
                    default_dom = body.get("dom_0") if isinstance(body.get("dom_0"), list) else None
                    default_term = str(body.get("term_0") or "")
                    default_term_num = body.get("term_num")
                    default_term_act_num = body.get("term_act_num")
                    default_img = str(body.get("current_image_path") or "")
                    default_img_b64 = str(body.get("current_image_base64") or "")
                    default_vg = body.get("vis_global") if isinstance(body.get("vis_global"), list) else None
                    default_mod = str(body.get("event_modality") or "auto")
                    default_spec = str(body.get("spec_text") or "")
                    if "patches" in body and isinstance(body["patches"], list):
                        if len(body["patches"]) > MAX_V30_BATCH_SIZE:
                            raise _HTTPRequestError(400, f"patches exceeds limit ({MAX_V30_BATCH_SIZE})")
                        ranked_v30 = []
                        for i, item in enumerate(body["patches"], 1):
                            if not isinstance(item, dict):
                                continue
                            sc = guard.world_v3_predict(
                                diff_text=str(item.get("diff") or ""),
                                current_code=str(item["current_code"]) if item.get("current_code") is not None else default_cur_code,
                                name=str(item.get("name") or f"patch_{i}"),
                                dom_0=item.get("dom_0") if isinstance(item.get("dom_0"), list) else default_dom,
                                term_0=str(item["term_0"]) if item.get("term_0") is not None else default_term,
                                term_num=item["term_num"] if "term_num" in item else default_term_num,
                                term_act_num=item["term_act_num"] if "term_act_num" in item else default_term_act_num,
                                current_image_path=str(item["current_image_path"]) if item.get("current_image_path") is not None else default_img,
                                current_image_base64=str(item["current_image_base64"]) if item.get("current_image_base64") is not None else default_img_b64,
                                vis_global=item.get("vis_global") if isinstance(item.get("vis_global"), list) else default_vg,
                                event_modality=str(item["event_modality"]) if item.get("event_modality") is not None else default_mod,
                                spec_text=str(item["spec_text"]) if item.get("spec_text") is not None else default_spec,
                            )
                            if sc is not None:
                                ranked_v30.append(sc)
                        ranked_v30.sort(key=lambda x: float(x["combined_risk"]))
                        for idx, item in enumerate(ranked_v30, 1):
                            item["rank"] = idx
                        self._send_json(200, {"ok": True, "ranked": ranked_v30})
                        return
                    res_v30 = guard.world_v3_predict(
                        diff_text=str(body.get("diff") or ""),
                        current_code=default_cur_code,
                        name=str(body.get("name") or "staged_diff"),
                        dom_0=default_dom,
                        term_0=default_term,
                        term_num=default_term_num,
                        term_act_num=default_term_act_num,
                        current_image_path=default_img,
                        current_image_base64=default_img_b64,
                        vis_global=default_vg,
                        event_modality=default_mod,
                        spec_text=default_spec,
                    )
                    if res_v30 is None:
                        self._send_json(200, {"ok": True, "skipped": True, "reason": "empty_inputs"})
                        return
                    self._send_json(200, {"ok": True, **res_v30})
                    return

                if parsed.path == "/world-v3/plan":
                    raw_cands = body.get("candidate_diffs")
                    if raw_cands is None:
                        raw_cands = []
                    if not isinstance(raw_cands, list):
                        raise _HTTPRequestError(400, "candidate_diffs must be a list")
                    res_v30p = guard.world_v3_plan(
                        candidate_diffs=raw_cands,
                        current_code=str(body.get("current_code") or ""),
                        dom_0=body.get("dom_0") if isinstance(body.get("dom_0"), list) else None,
                        term_0=str(body.get("term_0") or ""),
                        term_num=body.get("term_num"),
                        current_image_path=str(body.get("current_image_path") or ""),
                        current_image_base64=str(body.get("current_image_base64") or ""),
                        vis_global=body.get("vis_global") if isinstance(body.get("vis_global"), list) else None,
                        horizon=int(body.get("horizon") or 2),
                        beam_width=int(body.get("beam_width") or 4),
                        allow_repeat=bool(body.get("allow_repeat") or False),
                        top_k=int(body.get("top_k") or 5),
                        event_modality=str(body.get("event_modality") or "auto"),
                        spec_text=str(body.get("spec_text") or ""),
                    )
                    self._send_json(200, {"ok": True, **res_v30p})
                    return

                if parsed.path == "/imagine-visual":
                    res_im = guard.imagine_visual_diff(
                        current_image_path=str(body.get("current_image_path") or ""),
                        diff_text=str(body.get("diff") or ""),
                        goal_prompt=str(body.get("goal_prompt") or "modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table"),
                        defect_prompt=str(body.get("defect_prompt") or "broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe"),
                        lambda_peak=float(body.get("lambda_peak") or 0.0),
                    )
                    self._send_json(200, {"ok": True, **res_im})
                    return

                if parsed.path == "/plan-visual":
                    res_pl = guard.plan_visual_actions(
                        current_image_path=str(body.get("current_image_path") or ""),
                        candidate_diffs=list(body.get("candidate_diffs") or []),
                        horizon=int(body.get("horizon") or 2),
                        beam_width=int(body.get("beam_width") or 4),
                        gamma=float(body.get("gamma") if body.get("gamma") is not None else 0.9),
                        lambda_peak=float(body.get("lambda_peak") or 0.0),
                        allow_repeat=bool(body.get("allow_repeat") or False),
                        top_k=int(body.get("top_k") or 5),
                        goal_prompt=str(body.get("goal_prompt") or "modern polished SaaS dashboard UI with colorful charts, KPI cards, and data table"),
                        defect_prompt=str(body.get("defect_prompt") or "broken blank empty dashboard box, clipped cut off page, or raw unstyled plain white HTML wireframe"),
                    )
                    self._send_json(200, {"ok": True, **res_pl})
                    return

                if parsed.path == "/guard-visual":
                    prompt = str(body.get("prompt") or "")
                    width = int(body.get("width") or 800)
                    height = int(body.get("height") or 600)
                    if "candidates" in body and isinstance(body["candidates"], list):
                        ranked_v: list[dict[str, Any]] = []
                        for i, c in enumerate(body["candidates"], 1):
                            if not isinstance(c, dict):
                                continue
                            sc = guard.score_visual_artifact(
                                markup=str(c.get("markup") or ""),
                                image_path=str(c.get("image_path") or ""),
                                prompt=prompt,
                                width=width,
                                height=height,
                            )
                            ranked_v.append({"name": str(c.get("name") or f"cand_{i}"), **sc})
                        ranked_v.sort(key=lambda x: -float(x["visual_score"]))
                        for idx, item in enumerate(ranked_v, 1):
                            item["rank"] = idx
                        self._send_json(200, {"ok": True, "ranked": ranked_v})
                        return
                    res_v = guard.score_visual_artifact(
                        markup=str(body.get("markup") or ""),
                        image_path=str(body.get("image_path") or ""),
                        prompt=prompt,
                        width=width,
                        height=height,
                    )
                    self._send_json(200, {"ok": True, **res_v})
                    return

                if parsed.path == "/guard-omni":
                    modality = str(body.get("modality") or "auto").lower()
                    if modality == "visual" or (modality == "auto" and (body.get("markup") or body.get("image_path"))):
                        res_v = guard.score_visual_artifact(
                            markup=str(body.get("markup") or ""),
                            image_path=str(body.get("image_path") or ""),
                            prompt=str(body.get("prompt") or ""),
                            width=int(body.get("width") or 800),
                            height=int(body.get("height") or 600),
                        )
                        self._send_json(200, {"ok": True, "routed_modality": "visual_ui_jepa", **res_v})
                        return
                    if modality == "terminal" or (modality == "auto" and body.get("command") and not body.get("diff")):
                        res_t = guard.score_shell_action(session_id, str(body.get("tool_name") or "bash"), str(body.get("command") or ""))
                        self._send_json(200, {"ok": True, "routed_modality": "terminal_jepa_p2", **(res_t or {})})
                        return
                    res_c = guard.score_patch_diff(str(body.get("diff") or ""), name=str(body.get("name") or "omni_diff"))
                    self._send_json(200, {"ok": True, "routed_modality": "code_jepa_v4_omni", **(res_c or {})})
                    return

                if parsed.path == "/encode":
                    ws = wm_engine.encode(
                        session_id=session_id,
                        repo_root=repo_root,
                        goal=str(body.get("goal") or ""),
                        invariants=body.get("invariants"),
                        verification_matrix=body.get("verification_matrix"),
                        inspected_files=body.get("inspected_files"),
                    )
                    resp_payload: dict[str, Any] = {"world_state": ws.to_dict(), "summary": ws.to_compact_summary()}
                    if body.get("include_brief"):
                        brief, surfaced = wm_engine.build_focused_brief(
                            session_id=session_id,
                            repo_root=repo_root,
                            goal=str(body.get("goal") or ""),
                            test_output=str(body.get("test_output") or ""),
                        )
                        resp_payload["focused_brief"] = brief
                        resp_payload["surfaced_files"] = surfaced
                    self._send_json(200, resp_payload)
                    return

                if parsed.path == "/inspect":
                    files = [str(f) for f in body.get("files", [])]
                    ws = wm_engine.mark_inspected(session_id=session_id, files=files, repo_root=repo_root)
                    self._send_json(200, {"world_state": ws.to_dict()})
                    return

                if parsed.path == "/predict":
                    raw_action = body.get("action") or body
                    skip_legacy_patch_guard = bool(body.get("skip_legacy_patch_guard", False))
                    action, prediction, decision = wm_engine.predict_and_gate(
                        session_id=session_id,
                        raw_action=raw_action,
                        repo_root=repo_root,
                    )
                    dec_dict = decision.to_dict()
                    neural_guard: dict[str, Any] | None = None

                    # 1. RTX 4060 Dual-Expert Patch Guard on write/edit/apply_patch actions
                    if action.kind == "write" and not skip_legacy_patch_guard:
                        diff_txt = _extract_diff_from_raw_action(raw_action, repo_root=repo_root)
                        if diff_txt:
                            pg = guard.score_patch_diff(diff_txt, name=action.tool_name)
                            if pg is not None:
                                neural_guard = {"kind": "code_patch_v1_v3", **pg}
                                r = float(pg["regression_risk"])
                                flags = pg.get("structural_flags") or []
                                if dec_dict["decision"] == "allow":
                                    if r >= guard.patch_block_threshold:
                                        dec_dict["decision"] = "deny"
                                        dec_dict["reason"] = (
                                            f"[RTX4060 Code-JEPA BLOCK risk={r:.3f} (struct={pg['struct_risk']:.3f}, "
                                            f"sem1tok={pg['semantic_1tok_risk']:.3f}, {pg['latency_ms']}ms)] "
                                            f"High regression risk detected (flags={flags}). Review or add tests before applying."
                                        )
                                    elif r >= guard.patch_ask_threshold or ("net_guard_removal" in flags and r >= 0.42):
                                        dec_dict["decision"] = "ask"
                                        dec_dict["reason"] = (
                                            f"[RTX4060 Code-JEPA CONFIRM risk={r:.3f} (struct={pg['struct_risk']:.3f}, "
                                            f"sem1tok={pg['semantic_1tok_risk']:.3f}, {pg['latency_ms']}ms)] "
                                            f"Elevated patch regression risk (flags={flags}). Confirm edit?"
                                        )

                    # 2. RTX 4060 Terminal Action Guard on shell/exec commands
                    elif action.kind == "shell" and action.command:
                        sg = guard.score_shell_action(session_id, action.tool_name, action.command)
                        if sg is not None:
                            neural_guard = {"kind": "terminal_p2", **sg}
                            sr = float(sg["step_risk"])
                            if dec_dict["decision"] == "allow" and sr >= guard.shell_ask_threshold:
                                dec_dict["decision"] = "ask"
                                dec_dict["reason"] = (
                                    f"[RTX4060 Terminal-JEPA CONFIRM step_risk={sr:.3f} future_risk={sg['future_risk']:.3f} "
                                    f"({sg['latency_ms']}ms)] Command predicted high failure/regression risk. Confirm?"
                                )

                    if neural_guard is not None:
                        dec_dict["neural_guard"] = neural_guard
                    self._send_json(
                        200,
                        {"action": action.to_dict(), "prediction": prediction.to_dict(), "decision": dec_dict},
                    )
                    return

                if parsed.path == "/cancel-prediction":
                    action_id = str(body.get("action_id") or "")
                    cancelled = (
                        wm_engine.cancel_prediction(
                            session_id=session_id,
                            action_id=action_id,
                            repo_root=repo_root,
                        )
                        if action_id
                        else False
                    )
                    self._send_json(200, {"ok": True, "cancelled": cancelled, "action_id": action_id})
                    return

                if parsed.path == "/plan-fork":
                    fork_res = wm_engine.plan_fork(session_id=session_id, raw_actions=body.get("actions") or [], repo_root=repo_root)
                    self._send_json(200, fork_res.to_dict())
                    return

                if parsed.path == "/shadow-eval":
                    shadow_res = wm_engine.shadow_eval(
                        session_id=session_id,
                        repo_root=repo_root,
                        candidates_raw=body.get("candidates") or [],
                        baseline_tests=body.get("baseline_tests"),
                        auto_apply=bool(body.get("auto_apply", False)),
                    )
                    self._send_json(200, shadow_res.to_dict())
                    return

                if parsed.path == "/calibrate":
                    outcome = body.get("outcome") or {}
                    guard.record_shell_outcome(
                        session_id,
                        str(outcome.get("tool_name") or "exec"),
                        int(outcome.get("exit_code") or (1 if outcome.get("is_error") else 0)),
                        str(outcome.get("output_summary") or ""),
                    )
                    report, mem_entry, ws = wm_engine.calibrate(
                        session_id=session_id,
                        action_id=str(body.get("action_id") or "act-1"),
                        outcome_raw=outcome,
                        repo_root=repo_root,
                    )
                    self._send_json(
                        200,
                        {
                            "surprise": report.to_dict(),
                            "memory_entry": mem_entry.to_dict() if mem_entry else None,
                            "world_state": ws.to_dict(),
                        },
                    )
                    return

                self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})
            except _HTTPRequestError as exc:
                self._send_json(exc.status_code, {"ok": False, "error": str(exc)})
            except PermissionError as exc:
                self._send_json(403, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified RTX 4060 JEPA World Model + Patch Guard Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--v1-ckpt", type=Path, default=REPO_ROOT / "data" / "code_jepa_unixcoder_21M_best.pt")
    parser.add_argument("--v2-ckpt", type=Path, default=REPO_ROOT / "data" / "hunk_code_jepa_v2_unixcoder.pt")
    parser.add_argument("--v3-ckpt", type=Path, default=REPO_ROOT / "data" / "e2e_unixcoder_v3_1tok.pt")
    parser.add_argument("--v4-ckpt", type=Path, default=REPO_ROOT / "data" / "omni_code_jepa_v4_5head.pt")
    parser.add_argument("--visual-ckpt", type=Path, default=REPO_ROOT / "data" / "visual_ui_jepa_clip_head.pt")
    parser.add_argument("--p2-ckpt", type=Path, default=REPO_ROOT / "data" / "p2_terminal_jepa_final.pt")
    parser.add_argument("--patch-block-threshold", type=float, default=0.72)
    parser.add_argument("--patch-ask-threshold", type=float, default=0.55)
    parser.add_argument("--shell-ask-threshold", type=float, default=0.82)
    args = parser.parse_args(argv)

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file if args.env_file.exists() else None)
    cfg.use_llm_predictor = False
    wm_engine = JEPAWorldModelEngine(config=cfg)
    guard = RTX4060GuardBundle(
        v1_ckpt=args.v1_ckpt,
        v2_ckpt=args.v2_ckpt,
        v3_ckpt=args.v3_ckpt,
        v4_ckpt=args.v4_ckpt,
        visual_ckpt=args.visual_ckpt,
        p2_ckpt=args.p2_ckpt,
        patch_block_threshold=args.patch_block_threshold,
        patch_ask_threshold=args.patch_ask_threshold,
        shell_ask_threshold=args.shell_ask_threshold,
    )
    srv = create_rtx4060_server(args.host, args.port, wm_engine, guard)
    print(f"[RTX4060-Guard] Unified World Model Server listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
