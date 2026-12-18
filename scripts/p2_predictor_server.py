"""Local RTX 4060 HTTP Inference Server for Stage 3 `P2` Causal Transformer Terminal-JEPA.

Run inside `.venv-torch/Scripts/python.exe` as a lightweight localhost daemon (`127.0.0.1:8765`).
Loads:
  - Frozen `BAAI/bge-small-en-v1.5` (FP16 on CUDA)
  - Winning `P2_scratch` `TerminalProjectStateJEPA` checkpoint (`data/p2_scratch_terminal_jepa_final.pt`)

Endpoints:
  - `GET  /health` -> device, model params, uptime, scored count
  - `POST /score`  -> scores one candidate action `(episode_id, prev_state_text, prev_state_num, action_text, action_num)`
                      returning `step_risk`, `future_risk`, `delta_norm`, `latency_ms` (maintains per-episode
                      causal window of length `max_seq_len` in RAM with LRU eviction).
  - `POST /reset`  -> clears cached window for `episode_id`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jepa_world_model.terminal_features import TERMINAL_ACTION_DIM, TERMINAL_STATE_DIM  # noqa: E402
from jepa_world_model.torch_terminal_jepa import TerminalProjectStateJEPA  # noqa: E402


class P2InferenceEngine:
    def __init__(self, ckpt_path: Path, encoder_name: str = "BAAI/bge-small-en-v1.5", max_episodes: int = 128) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = ckpt_path
        self.encoder_name = encoder_name
        self.started_at = time.time()
        self.scored_count = 0
        self.max_episodes = max_episodes
        self._lock = threading.Lock()
        self._ep_windows: OrderedDict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = OrderedDict()

        print(f"[P2-Server] Loading frozen {encoder_name} on {self.device} ...", flush=True)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(encoder_name, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(
                encoder_name,
                dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                local_files_only=True,
            ).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
            self.encoder = AutoModel.from_pretrained(
                encoder_name,
                dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            ).to(self.device)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        print(f"[P2-Server] Loading Terminal-JEPA checkpoint {ckpt_path} ...", flush=True)
        self.model, self.meta = TerminalProjectStateJEPA.load_checkpoint(ckpt_path, map_location=self.device)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.seq_len = int(self.model.cfg.max_seq_len)
        self.n_params = self.model.count_trainable_parameters()
        print(
            f"[P2-Server] READY on {self.device} | params={self.n_params:,} | seq_len={self.seq_len}",
            flush=True,
        )

    @torch.no_grad()
    def _encode_pair(self, s_text: str, a_text: str) -> tuple[np.ndarray, np.ndarray]:
        toks = self.tokenizer(
            [s_text or "[INIT]", a_text or "[TOOL:other]"],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        res = self.encoder(**toks)
        mask = toks["attention_mask"].unsqueeze(-1).float()
        pooled = (res.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy().astype(np.float32)
        return pooled[0], pooled[1]

    def reset_episode(self, episode_id: str) -> None:
        with self._lock:
            self._ep_windows.pop(episode_id, None)

    @torch.no_grad()
    def score(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        ep_id = str(payload.get("episode_id") or "default")
        s_text = str(payload.get("state_text") or "[INIT]")
        a_text = str(payload.get("action_text") or "[TOOL:other]")
        s_num_raw = payload.get("state_num") or [0.0] * TERMINAL_STATE_DIM
        a_num_raw = payload.get("action_num") or [0.0] * TERMINAL_ACTION_DIM

        s_num = np.zeros(TERMINAL_STATE_DIM, dtype=np.float32)
        a_num = np.zeros(TERMINAL_ACTION_DIM, dtype=np.float32)
        s_num[: min(len(s_num_raw), TERMINAL_STATE_DIM)] = np.asarray(s_num_raw[:TERMINAL_STATE_DIM], dtype=np.float32)
        a_num[: min(len(a_num_raw), TERMINAL_ACTION_DIM)] = np.asarray(a_num_raw[:TERMINAL_ACTION_DIM], dtype=np.float32)

        with self._lock:
            s_sem, a_sem = self._encode_pair(s_text, a_text)
            hist = list(self._ep_windows.get(ep_id, []))
            hist.append((s_sem, s_num, a_sem, a_num))
            if len(hist) > self.seq_len:
                hist = hist[-self.seq_len :]
            if payload.get("commit_to_history", True):
                self._ep_windows[ep_id] = hist
                self._ep_windows.move_to_end(ep_id)
                while len(self._ep_windows) > self.max_episodes:
                    self._ep_windows.popitem(last=False)

            L = self.seq_len
            d_sem = s_sem.shape[0]
            bs_sem = np.zeros((1, L, d_sem), dtype=np.float32)
            bs_num = np.zeros((1, L, TERMINAL_STATE_DIM), dtype=np.float32)
            ba_sem = np.zeros((1, L, d_sem), dtype=np.float32)
            ba_num = np.zeros((1, L, TERMINAL_ACTION_DIM), dtype=np.float32)
            pad = L - len(hist)
            for k, (hs, hsn, ha, han) in enumerate(hist):
                bs_sem[0, pad + k] = hs
                bs_num[0, pad + k] = hsn
                ba_sem[0, pad + k] = ha
                ba_num[0, pad + k] = han

            out = self.model.forward_sequence(
                torch.tensor(bs_sem, dtype=torch.float32, device=self.device),
                torch.tensor(bs_num, dtype=torch.float32, device=self.device),
                torch.tensor(ba_sem, dtype=torch.float32, device=self.device),
                torch.tensor(ba_num, dtype=torch.float32, device=self.device),
            )
            step_risk = float(torch.sigmoid(out["step_logits"][0, -1]).item())
            future_risk = float(torch.sigmoid(out["future_logits"][0, -1]).item())
            delta_norm = float(torch.linalg.norm(out["delta_hat"][0, -1]).item())
            self.scored_count += 1

        return {
            "ok": True,
            "step_risk": round(step_risk, 5),
            "future_risk": round(future_risk, 5),
            "delta_norm": round(delta_norm, 4),
            "window_len": len(hist),
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }


def make_handler(engine: P2InferenceEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "device": str(engine.device),
                        "gpu_name": torch.cuda.get_device_name(0) if engine.device.type == "cuda" else "CPU",
                        "params": engine.n_params,
                        "ckpt": str(engine.ckpt_path),
                        "scored_count": engine.scored_count,
                        "uptime_sec": round(time.time() - engine.started_at, 1),
                    },
                )
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"bad_json:{exc}"})
                return

            if self.path == "/score":
                try:
                    self._send_json(200, engine.score(payload))
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif self.path == "/reset":
                engine.reset_episode(str(payload.get("episode_id") or "default"))
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4060 P2 Terminal-JEPA HTTP Inference Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "data" / "p2_scratch_terminal_jepa_final.pt")
    parser.add_argument("--encoder-model", type=str, default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args(argv)

    engine = P2InferenceEngine(args.ckpt, encoder_name=args.encoder_model)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[P2-Server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
