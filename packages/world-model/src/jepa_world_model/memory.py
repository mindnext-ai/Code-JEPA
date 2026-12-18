"""WorldModelMemory: persistent causal lessons & raw trajectory storage."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .models import CausalMemoryEntry

try:
    import numpy as np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional acceleration
    np = None  # type: ignore[assignment]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _hash_vector(tokens: list[str], dim: int = 128) -> list[float]:
    vec = [0.0] * dim
    for tok in tokens:
        idx = hash(tok) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if np is not None:
        va = np.asarray(a, dtype=float)
        vb = np.asarray(b, dtype=float)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0
    return sum(x * y for x, y in zip(a, b))


class WorldModelMemory:
    """Stores causal world-model lessons and transition trajectories in JSONL."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.memory_path = self.state_dir / "world_memory.jsonl"
        self.trajectory_path = self.state_dir / "trajectories.jsonl"

    def load_lessons(self) -> list[CausalMemoryEntry]:
        if not self.memory_path.is_file():
            return []
        entries: list[CausalMemoryEntry] = []
        for line in self.memory_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if isinstance(raw, dict):
                    entries.append(CausalMemoryEntry.from_dict(raw))
            except json.JSONDecodeError:
                continue
        return entries

    def record_lesson(self, entry: CausalMemoryEntry) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        existing = self.load_lessons()
        # Deduplicate identical lessons on the same file + surprise type
        for prev in existing:
            if (
                prev.surprise_type == entry.surprise_type
                and set(prev.files) == set(entry.files)
                and prev.lesson == entry.lesson
            ):
                return
        with self.memory_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def record_trajectory(self, record: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.trajectory_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def recall(
        self,
        query_files: list[str],
        query_symbols: list[str],
        query_text: str,
        top_k: int = 5,
    ) -> list[CausalMemoryEntry]:
        lessons = self.load_lessons()
        if not lessons:
            return []

        q_files = set(query_files)
        q_symbols = set(query_symbols)
        q_vec = _hash_vector(_tokenize(query_text + " " + " ".join(query_files) + " " + " ".join(query_symbols)))

        scored: list[tuple[float, CausalMemoryEntry]] = []
        for entry in lessons:
            file_overlap = len(q_files & set(entry.files))
            sym_overlap = len(q_symbols & set(entry.symbols))
            e_vec = _hash_vector(
                _tokenize(entry.lesson + " " + entry.action_pattern + " " + " ".join(entry.files) + " " + " ".join(entry.symbols))
            )
            lex_sim = _cosine_sim(q_vec, e_vec)
            score = (
                (0.45 * min(1.0, file_overlap))
                + (0.35 * min(1.0, sym_overlap))
                + (0.20 * max(0.0, lex_sim))
            )
            if score >= 0.15 or file_overlap > 0 or sym_overlap > 0:
                scored.append((score, entry))

        scored.sort(key=lambda item: (-item[0], -item[1].surprise_score))
        return [entry for _, entry in scored[:top_k]]
