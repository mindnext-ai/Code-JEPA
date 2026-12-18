"""Visual-UI JEPA Predictor (RTX 4060 Multimodal Vision-Language World Model).

Gives pure-text coding/SVG agents (such as DeepSeek-V4.1-Flash) real local "eyes" (~350 MB VRAM, ~25 ms/image):
  1. Renders SVG / HTML artifacts cleanly via headless Edge to PNG.
  2. Encodes rendered pixels with CLIP ViT-B/32 on RTX 4060 (FP16) + 16-dim pixel-geometry telemetry
     (coverage, edge-clipping, color entropy, saturation richness, spatial balance, contrast).
  3. Runs a locally trained `VisualUIQualityHead` (with FP32 SIGReg) predicting:
       - `visual_integrity`: layout intact (not blank, not clipped, not broken DOM)
       - `visual_aesthetics`: visual polish, color depth, composition balance vs flat wireframe
       - `prompt_alignment`: neural image-to-prompt semantic fidelity (zero task-specific hardcoding!)
  4. Emits 100% task-agnostic, actionable visual critique & multi-candidate ranking so the Harness can
     select the visually strongest candidate and guide iterative refinement without external VLM APIs.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .torch_terminal_jepa import sigreg_loss_torch

VISUAL_PIXEL_DIM = 16


def extract_pixel_geometry_features(img: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    """Compute 16-dim deterministic, 100% task-agnostic visual telemetry from an RGB image."""
    rgb = np.asarray(img.convert("RGB").resize((256, 192), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    # Estimate dominant background color from corners
    corners = np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3)], axis=0)
    bg_color = np.median(corners, axis=0)
    dist_bg = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)
    fg_mask = dist_bg > 0.08
    fg_ratio = float(fg_mask.mean())

    # Border clipping: measure high-frequency cut-off ink at margins (avoids penalizing smooth full-bleed sky/road scenery!)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    grad_x = np.abs(lum[:, 1:] - lum[:, :-1])
    grad_y = np.abs(lum[1:, :] - lum[:-1, :])
    edge_density = float(grad_x.mean() + grad_y.mean())
    lum_std = float(lum.std())

    top_clip = float((grad_x[:3, :] > 0.12).mean())
    bot_clip = float((grad_x[-3:, :] > 0.12).mean())
    left_clip = float((grad_y[:, :3] > 0.12).mean())
    right_clip = float((grad_y[:, -3:] > 0.12).mean())
    border_clip_max = max(top_clip, bot_clip, left_clip, right_clip)

    # Saturation & color diversity (HSV approximation)
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    sat_mean = float(sat.mean())
    sat_high_ratio = float((sat > 0.35).mean())

    # Quantized RGB color entropy (16^3 -> 8^3 bins)
    q = (rgb * 7.999).astype(np.int32)
    codes = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
    counts = np.bincount(codes.ravel(), minlength=512).astype(np.float32)
    probs = counts[counts > 0] / counts.sum()
    color_entropy = float(-(probs * np.log2(probs)).sum() / 9.0)  # normalized [0, 1]

    # Spatial center-of-mass balance & quadrant occupancy
    if fg_mask.any():
        ys, xs = np.nonzero(fg_mask)
        cx_norm = float(xs.mean() / max(1, w - 1))
        cy_norm = float(ys.mean() / max(1, h - 1))
        center_offset = float(math.hypot(cx_norm - 0.5, cy_norm - 0.5))
    else:
        cx_norm = cy_norm = 0.5
        center_offset = 0.5

    q1 = float(fg_mask[: h // 2, : w // 2].mean())
    q2 = float(fg_mask[: h // 2, w // 2 :].mean())
    q3 = float(fg_mask[h // 2 :, : w // 2].mean())
    q4 = float(fg_mask[h // 2 :, w // 2 :].mean())
    quad_std = float(np.std([q1, q2, q3, q4]))

    # Dark heavy outline ratio (captures flat black-stroke cartoon vs soft shaded illustration)
    dark_ink_ratio = float((lum < 0.12).mean())

    vec = np.asarray(
        [
            fg_ratio,
            top_clip,
            bot_clip,
            left_clip,
            right_clip,
            border_clip_max,
            min(1.0, edge_density * 5.0),
            lum_std,
            sat_mean,
            sat_high_ratio,
            color_entropy,
            cx_norm,
            cy_norm,
            center_offset,
            quad_std,
            dark_ink_ratio,
        ],
        dtype=np.float32,
    )
    info = {
        "fg_coverage": round(fg_ratio, 4),
        "border_clip_max": round(border_clip_max, 4),
        "edge_density": round(edge_density, 4),
        "color_entropy": round(color_entropy, 4),
        "saturation_mean": round(sat_mean, 4),
        "center_offset": round(center_offset, 4),
        "dark_ink_ratio": round(dark_ink_ratio, 4),
    }
    return vec, info


@dataclass
class VisualUIJEPAConfig:
    clip_dim: int = 512
    pixel_dim: int = VISUAL_PIXEL_DIM
    d_hidden: int = 256
    d_latent: int = 128
    dropout: float = 0.10
    sigreg_weight: float = 0.05


class VisualUIQualityHead(nn.Module):
    """Lightweight Neural Visual-UI Critic (predicts integrity & aesthetic quality from CLIP + pixel telemetry)."""

    def __init__(self, cfg: VisualUIJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.clip_proj = nn.Sequential(
            nn.LayerNorm(cfg.clip_dim),
            nn.Linear(cfg.clip_dim, cfg.d_hidden),
            nn.GELU(),
        )
        self.pix_proj = nn.Sequential(
            nn.LayerNorm(cfg.pixel_dim),
            nn.Linear(cfg.pixel_dim, 64),
            nn.GELU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(cfg.d_hidden + 64, cfg.d_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.d_hidden),
            nn.Linear(cfg.d_hidden, cfg.d_latent),
            nn.GELU(),
        )
        # 2 outputs: [visual_integrity_logit, visual_aesthetics_logit]
        self.head = nn.Linear(cfg.d_latent + 64, 2)

    def forward(self, clip_emb: torch.Tensor, pix_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        hc = self.clip_proj(clip_emb)
        hp = self.pix_proj(pix_feat)
        z = self.trunk(torch.cat([hc, hp], dim=-1))
        logits = self.head(torch.cat([z, hp], dim=-1))
        return {"z": z, "logits": logits}

    def compute_loss(self, clip_emb: torch.Tensor, pix_feat: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.forward(clip_emb, pix_feat)
        bce = F.binary_cross_entropy_with_logits(out["logits"], targets)
        sigreg, sr_stats = sigreg_loss_torch(out["z"])
        return {
            "loss": bce + self.cfg.sigreg_weight * sigreg,
            "bce": bce.detach(),
            "r_eff": float(sr_stats["eff_rank"]),
        }

    def save_checkpoint(self, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), "meta": extra_meta or {}}, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str | torch.device = "cpu") -> tuple["VisualUIQualityHead", dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(VisualUIJEPAConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("meta") or {})


def render_markup_to_png(
    markup: str,
    out_png: Path,
    *,
    width: int = 800,
    height: int = 600,
) -> Path:
    """Render raw SVG or HTML markup to a PNG file via local headless Edge."""
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        raise FileNotFoundError("Microsoft Edge not found for headless rendering")

    txt = markup.strip()
    is_full_html = "<html" in txt[:300].lower() or "<!doctype" in txt[:300].lower()
    if not is_full_html:
        if "<svg" in txt[:300].lower() and "xmlns=" not in txt[:300].lower():
            txt = txt.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        html = (
            f'<!doctype html><html><head><meta charset="utf-8"><style>'
            f'html,body{{margin:0;padding:0;width:{width}px;height:{height}px;overflow:hidden;background:#ffffff;}}'
            f'svg{{display:block;width:{width}px;height:{height}px;}}'
            f'</style></head><body>{txt}</body></html>'
        )
    else:
        html = txt

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = Path(tf.name)
    try:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={out_png}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
        )
    finally:
        html_path.unlink(missing_ok=True)
    return out_png


class VisualUIJEPAPredictor:
    """RTX 4060 Visual-UI JEPA World Model (CLIP ViT-B/32 + Trained VisualUIQualityHead)."""

    _POS_QUALITY_PROMPTS = (
        "polished colorful vector illustration with rich gradients, clean shading, and cohesive composition",
        "well-designed modern visual graphic with balanced proportions and connected coherent elements",
    )
    _NEG_DEFECT_PROMPTS = (
        "broken blank empty canvas or corrupted overlapping glitch layout",
        "crude rough black outline stick figure sketch with flat colors and disconnected parts",
    )

    def __init__(
        self,
        *,
        clip_model_name: str | Path | None = None,
        quality_ckpt: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if clip_model_name is None:
            local_clip = Path(__file__).resolve().parents[4] / "data" / "clip_vit_b32"
            clip_model_name = str(local_clip) if (local_clip / "pytorch_model.bin").exists() else "openai/clip-vit-base-patch32"
        self.model_name = str(clip_model_name)
        print(f"[Visual-JEPA] Loading {self.model_name} on {self.device} ...", flush=True)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.clip = CLIPModel.from_pretrained(
            self.model_name,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device)
        self.clip.eval()

        self.quality_head: VisualUIQualityHead | None = None
        if quality_ckpt is not None and Path(quality_ckpt).exists():
            qh, _ = VisualUIQualityHead.load_checkpoint(quality_ckpt, map_location=self.device)
            self.quality_head = qh.to(self.device).eval()
            print(f"[Visual-JEPA] Loaded trained VisualUIQualityHead from {Path(quality_ckpt).name}", flush=True)

        # Pre-encode generic task-agnostic quality anchor prompts
        self._pos_anchor = self.encode_texts(list(self._POS_QUALITY_PROMPTS)).mean(axis=0, keepdims=True)
        self._pos_anchor /= max(1e-6, float(np.linalg.norm(self._pos_anchor)))
        self._neg_anchor = self.encode_texts(list(self._NEG_DEFECT_PROMPTS)).mean(axis=0, keepdims=True)
        self._neg_anchor /= max(1e-6, float(np.linalg.norm(self._neg_anchor)))

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        if self.device.type == "cuda":
            pixel_values = pixel_values.to(torch.float16)
        feats = self.clip.get_image_features(pixel_values=pixel_values)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = F.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
        input_ids = inputs["input_ids"].to(self.device)
        attn = inputs["attention_mask"].to(self.device)
        feats = self.clip.get_text_features(input_ids=input_ids, attention_mask=attn)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = F.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def score_image(self, image: Image.Image, prompt_text: str = "") -> dict[str, Any]:
        t0 = time.time()
        img_emb = self.encode_images([image])  # (1, 512)
        pix_vec, pix_info = extract_pixel_geometry_features(image)

        # 1. Zero-shot neural aesthetic/coherence margin (generic, 0% task-specific!)
        pos_sim = float((img_emb @ self._pos_anchor.T)[0, 0])
        neg_sim = float((img_emb @ self._neg_anchor.T)[0, 0])
        clip_quality = float(1.0 / (1.0 + math.exp(-18.0 * (pos_sim - neg_sim))))

        # 2. Prompt semantic alignment (if user prompt provided)
        prompt_sim = 0.0
        prompt_score = 0.5
        if prompt_text.strip():
            # CLIP handles English best, keep concise 77-token window
            txt_emb = self.encode_texts([prompt_text[:280]])
            prompt_sim = float((img_emb @ txt_emb.T)[0, 0])
            # Typical CLIP cosine similarity for strong match is 0.24-0.36; map smoothly to [0, 1]
            prompt_score = float(1.0 / (1.0 + math.exp(-16.0 * (prompt_sim - 0.22))))

        # 3. Trained VisualUIQualityHead (integrity + aesthetics)
        if self.quality_head is not None:
            out = self.quality_head(
                torch.tensor(img_emb, dtype=torch.float32, device=self.device),
                torch.tensor(pix_vec[None, :], dtype=torch.float32, device=self.device),
            )
            probs = torch.sigmoid(out["logits"][0]).cpu().numpy()
            # Gate integrity cleanly: if pixel coverage & luminance variance are healthy, blend gently
            pixel_healthy = 1.0 if (pix_info["fg_coverage"] >= 0.08 and pix_info["edge_density"] >= 0.008) else 0.15
            integrity = float(0.65 * probs[0] + 0.35 * pixel_healthy)
            aesthetics = float(0.40 * probs[1] + 0.60 * clip_quality)
        else:
            integrity = float(np.clip(1.0 if (0.06 <= pix_info["fg_coverage"] <= 0.96) else 0.15, 0.0, 1.0))
            if pix_info["border_clip_max"] > 0.35:
                integrity *= 0.7
            aesthetics = clip_quality

        # Overall visual score [0, 1]
        if prompt_text.strip():
            overall = 0.45 * prompt_score + 0.35 * aesthetics + 0.20 * integrity
        else:
            overall = 0.55 * aesthetics + 0.45 * integrity

        # Actionable, 100% task-agnostic visual diagnostics
        critiques: list[str] = []
        if pix_info["fg_coverage"] < 0.05:
            critiques.append("blank_or_nearly_empty_canvas")
        if pix_info["border_clip_max"] > 0.30:
            critiques.append("subject_or_element_clipped_at_border")
        if pix_info["dark_ink_ratio"] > 0.06 and aesthetics < 0.60:
            critiques.append("heavy_black_outline_or_sketchy_styling")
        if pix_info["color_entropy"] < 0.30 or pix_info["saturation_mean"] < 0.12:
            critiques.append("low_color_depth_or_flat_shading")
        if pix_info["center_offset"] > 0.24:
            critiques.append("off_center_composition_imbalance")
        if prompt_text.strip() and prompt_score < 0.55:
            critiques.append("weak_visual_semantic_alignment_with_prompt")

        verdict = "STRONG" if overall >= 0.72 else ("ACCEPTABLE" if overall >= 0.50 else "POOR_VISUAL")
        return {
            "verdict": verdict,
            "visual_score": round(overall, 4),
            "visual_risk": round(1.0 - overall, 4),
            "prompt_alignment": round(prompt_score, 4),
            "prompt_cosine": round(prompt_sim, 4),
            "visual_aesthetics": round(aesthetics, 4),
            "visual_integrity": round(integrity, 4),
            "clip_quality_margin": round(pos_sim - neg_sim, 4),
            "pixel_stats": pix_info,
            "visual_critiques": critiques,
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def score_markup(
        self,
        markup: str,
        prompt_text: str = "",
        *,
        width: int = 800,
        height: int = 600,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "render.png"
            render_markup_to_png(markup, png_path, width=width, height=height)
            with Image.open(png_path) as im:
                return self.score_image(im, prompt_text=prompt_text)
