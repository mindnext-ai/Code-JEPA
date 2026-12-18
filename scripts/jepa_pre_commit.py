"""Git `pre-commit` Guard powered by RTX 4060 Code-JEPA (V1 23M + V3 23.8M E2E).

Runs automatically on `git commit`:
  1. Extracts staged unified diff (`git diff --cached -U1`).
  2. Sends diff to localhost RTX 4060 Guard Server (`http://127.0.0.1:8765/guard-diff`, ~25 ms!).
  3. If server is offline:
       - Default mode: falls back to local `.venv-torch` inference (`jepa_patch_guard.py --e2e-v3`).
       - `--server-only` mode: fails open immediately so offline commits are never slowed down.
  4. Blocks commits exceeding `--threshold` (default 0.70) with clear structural + 1-token risk
     breakdown. Bypass anytime with `git commit --no-verify`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TORCH_PYTHON = REPO_ROOT / ".venv-torch" / "Scripts" / "python.exe"
PATCH_GUARD_CLI = REPO_ROOT / "scripts" / "jepa_patch_guard.py"


def _get_staged_diff(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", "diff", "--cached", "-U1", "--no-color"],
        cwd=str(repo_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.decode("utf-8", errors="replace")


def _query_server(server_url: str, diff_text: str, threshold: float, timeout: float = 3.0) -> dict[str, Any] | None:
    url = server_url.rstrip("/") + "/guard-diff"
    req = urllib.request.Request(
        url,
        data=json.dumps({"diff": diff_text, "name": "git-staged", "block_threshold": threshold}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) and data.get("ok") else None
    except Exception:
        return None
    return None


def _run_local_cli(diff_text: str, use_e2e_v3: bool = True) -> dict[str, Any] | None:
    py = str(TORCH_PYTHON) if TORCH_PYTHON.exists() else sys.executable
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "staged.patch"
        pf.write_text(diff_text, encoding="utf-8")
        cmd = [py, str(PATCH_GUARD_CLI), "--patch", str(pf), "--json"]
        if use_e2e_v3:
            cmd.append("--e2e-v3")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            return None
        try:
            items = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            if isinstance(items, list) and items:
                return items[0]
        except Exception:
            return None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4060 Code-JEPA Git pre-commit guard.")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--server-url", type=str, default=os.environ.get("JEPA_SERVER_URL", "http://127.0.0.1:8765"))
    parser.add_argument("--threshold", type=float, default=float(os.environ.get("JEPA_PRECOMMIT_THRESHOLD", "0.70")))
    parser.add_argument("--server-only", action="store_true", help="Fail-open immediately if localhost server is offline.")
    args = parser.parse_args(argv)

    diff_text = _get_staged_diff(args.repo)
    if not diff_text.strip():
        return 0

    res = _query_server(args.server_url, diff_text, args.threshold)
    via = "RTX4060-Server"
    if res is None:
        if args.server_only:
            print(f"[Code-JEPA pre-commit] Server offline ({args.server_url}) — fail-open allow.")
            return 0
        res = _run_local_cli(diff_text, use_e2e_v3=True)
        via = "RTX4060-LocalCLI"
        if res is None:
            print("[Code-JEPA pre-commit] Local scorer unavailable — fail-open allow.")
            return 0

    if res.get("skipped"):
        return 0

    risk = float(res.get("regression_risk", 0.0))
    st = float(res.get("struct_risk", risk))
    sm = float(res.get("semantic_1tok_risk", risk))
    ms = res.get("latency_ms", 0.0)
    flags = res.get("structural_flags") or []
    verdict = str(res.get("verdict") or "SAFE")

    if risk >= args.threshold:
        print(
            f"\n[Code-JEPA pre-commit BLOCKED] {verdict} risk={risk:.4f} >= {args.threshold:.2f} "
            f"(struct={st:.4f}, sem1tok={sm:.4f}, {ms}ms via {via})"
        )
        print(f"  Files : {res.get('files', [])} (+{res.get('added',0)}/-{res.get('deleted',0)})")
        if flags:
            print(f"  Flags : {flags}")
        print("  Action: Inspect guard removals / boundary operators, add unit tests, or bypass with `git commit --no-verify`.\n")
        return 1

    print(
        f"[Code-JEPA pre-commit PASS] {verdict} risk={risk:.4f} < {args.threshold:.2f} "
        f"(struct={st:.4f}, sem1tok={sm:.4f}, {ms}ms via {via})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
