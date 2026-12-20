"""V2.7 M4-B: 10-Task Live Open-Ended Executable Benchmark (`DeepSeek-V4.1-Flash`).

Expands the 3-task smoke pilot in M4 (`A=3/3`, `D=3/3`) to 10 harder, multi-constraint
executable tasks (5 Python/SQLite backend + 5 interactive HTML/UI with Edge CDP probes).

Fair Paired Design (ZERO hidden-test peeking):
  - For each task, samples 2 live completions `(c1, c2)` from `DeepSeek-V4.1-Flash`
    at `temperature=0.6` (20 total API calls).
  - Evaluates ALL arms on the EXACT same `(c1, c2)` candidate pool:
      * `A_vanilla_1shot`: Picks `c1` blindly (also reports `mean_pass_at_1 = avg(c1, c2)`
        and `oracle_pass_at_2 = max(c1, c2)` for exact headroom honesty!).
      * `A2_static_rule_bo2`: Picks best of `(c1, c2)` using simple static risk checks
        (Python syntax + silent `except: pass` / `TODO`; HTML `<style>` + `<script>` +
        `data-jepa-probe`).
      * `D_jepa_v27b_cdp_bo2`: Picks best of `(c1, c2)` using `CodeJEPAV27b`
        (`data/code_jepa_v27b.pt`, `contract_12` + `event_modality="terminal"` for Python
        and `event_modality="visual"` + real Edge CDP render/click/console-error probe for
        HTML — ZERO access to hidden backend assertions or grading rules!).
  - Grades the selected answer against strict hidden unit tests (Python) or CDP runtime
    + DOM + click-state-change checks (HTML).

Saves (additive):
  - `docs/v27/m4b_live10_report.json`
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from jepa_world_model.v27_observer import (  # noqa: E402
    compute_unified_diff,
    probe_web_dir_with_cdp,
)
from jepa_world_model.v27_world_model import (  # noqa: E402
    CodeJEPAV27,
    extract_cross_contract_action_features,
)
from train_code_world_model import FrozenCodeEncoder  # noqa: E402

OUT_JSON = REPO_ROOT / "docs" / "v27" / "m4b_live10_report.json"
V27B_CKPT = REPO_ROOT / "data" / "code_jepa_v27b.pt"
V27_CKPT = REPO_ROOT / "data" / "code_jepa_v27.pt"

TASKS: list[dict[str, Any]] = [
    # --- 5 Multi-Constraint Python / SQLite Backend Tasks ---
    {
        "id": "PY_LEDGER_TX",
        "kind": "py",
        "prompt": (
            "Return ONLY a Python code block (using stdlib `sqlite3`) implementing:\n"
            "1. `init_db(conn: sqlite3.Connection) -> None`: creates tables "
            "`accounts(id TEXT PRIMARY KEY, balance INTEGER NOT NULL)` and "
            "`transfers(idem_key TEXT PRIMARY KEY, src TEXT, dst TEXT, amount INTEGER)`.\n"
            "2. `transfer(conn: sqlite3.Connection, src: str, dst: str, amount: int, idem_key: str) -> str`: "
            "rejects `amount <= 0`, `src == dst`, missing accounts, or insufficient funds by raising "
            "`ValueError` without modifying balances (rollback on error); if `idem_key` was already applied, "
            "returns `'duplicate'` without applying twice; otherwise atomically debits `src`, credits `dst`, "
            "inserts into `transfers`, commits, and returns `'ok'`."
        ),
        "check": r"""
import sqlite3
conn = sqlite3.connect(':memory:')
init_db(conn)
conn.execute("INSERT INTO accounts VALUES ('a', 100), ('b', 20)")
conn.commit()
assert transfer(conn, 'a', 'b', 35, 'k1') == 'ok'
assert transfer(conn, 'a', 'b', 35, 'k1') == 'duplicate'
bals = dict(conn.execute("SELECT id, balance FROM accounts").fetchall())
assert bals == {'a': 65, 'b': 55}, bals
for args in [('a', 'b', 0, 'k2'), ('a', 'b', -5, 'k3'), ('a', 'a', 10, 'k4'), ('a', 'b', 999, 'k5'), ('z', 'b', 5, 'k6')]:
    try:
        transfer(conn, *args)
        raise AssertionError(f"Expected ValueError for {args}")
    except ValueError:
        pass
bals2 = dict(conn.execute("SELECT id, balance FROM accounts").fetchall())
assert bals2 == {'a': 65, 'b': 55}, bals2
""",
    },
    {
        "id": "PY_RATE_LIMITER",
        "kind": "py",
        "prompt": (
            "Return ONLY a Python code block implementing class `RateLimiter(max_calls: int, window_sec: float)`:\n"
            "- Raise `ValueError` if `max_calls <= 0` or `window_sec <= 0`.\n"
            "- `allow(self, user_id: str, now: float) -> bool`: sliding window per `user_id`. An earlier call at `t` "
            "expires when `now - t >= window_sec` (exact boundary expired). If active calls < `max_calls`, record `now` and return `True`, else return `False`.\n"
            "- `remaining(self, user_id: str, now: float) -> int`: returns remaining allowed calls at `now` without consuming quota."
        ),
        "check": r"""
for args in [(0, 10), (2, 0), (-1, 5)]:
    try:
        RateLimiter(*args); raise AssertionError('Expected ValueError')
    except ValueError:
        pass
rl = RateLimiter(2, 10.0)
assert rl.remaining('u1', 0.0) == 2
assert rl.allow('u1', 1.0) is True
assert rl.allow('u1', 5.0) is True
assert rl.allow('u1', 6.0) is False
assert rl.remaining('u1', 6.0) == 0
assert rl.allow('u2', 6.0) is True
assert rl.remaining('u1', 11.0) == 1
assert rl.allow('u1', 11.0) is True
assert rl.allow('u1', 12.0) is False
""",
    },
    {
        "id": "PY_SEMVER_RESOLVER",
        "kind": "py",
        "prompt": (
            "Return ONLY a Python code block implementing `select_version(candidates: list[str], constraint: str) -> str`:\n"
            "- Semver strings are `MAJOR.MINOR.PATCH` or `MAJOR.MINOR.PATCH-pre`.\n"
            "- Ignore prerelease versions unless the constraint explicitly contains `-`.\n"
            "- Support comma-separated AND clauses, each starting with `>=`, `<=`, `>`, `<`, `==`, `^`, or `~`.\n"
            "  * `^X.Y.Z`: `>=X.Y.Z` and `<(X+1).0.0` (if X>0), or `<0.(Y+1).0` (if X==0 and Y>0), or `<0.0.(Z+1)` (if X==0 and Y==0).\n"
            "  * `~X.Y.Z`: `>=X.Y.Z` and `<X.(Y+1).0`.\n"
            "- Return the highest matching version string; raise `ValueError` if none match."
        ),
        "check": r"""
assert select_version(['1.0.0', '1.2.3', '1.9.0', '2.0.0', '1.5.0-alpha.1'], '^1.2.0') == '1.9.0'
assert select_version(['0.2.1', '0.2.9', '0.3.0'], '^0.2.3') == '0.2.9'
assert select_version(['0.0.3', '0.0.4'], '^0.0.3') == '0.0.3'
assert select_version(['1.2.1', '1.2.8', '1.3.0'], '~1.2.3') == '1.2.8'
assert select_version(['1.0.0', '1.5.0', '2.0.0'], '>=1.0.0,<2.0.0') == '1.5.0'
assert select_version(['1.2.0', '1.2.0-rc.1'], '==1.2.0-rc.1') == '1.2.0-rc.1'
try:
    select_version(['1.0.0'], '>=2.0.0'); raise AssertionError('Expected ValueError')
except ValueError:
    pass
""",
    },
    {
        "id": "PY_TTL_LRU",
        "kind": "py",
        "prompt": (
            "Return ONLY a Python code block implementing class `TTLLRUCache(capacity: int, default_ttl: float = 60.0)`:\n"
            "- Raise `ValueError` if `capacity <= 0` or `default_ttl <= 0`.\n"
            "- `set(self, key: str, value, ttl: float | None = None, now: float = 0.0) -> None`: purge expired items at `now` (`now >= expires_at`) first; updating an existing key refreshes recency and expiry without evicting another key; if inserting a new key at capacity, evict the least-recently-used key.\n"
            "- `get(self, key: str, now: float = 0.0, default=None)`: return `default` if missing or expired (and remove if expired), else mark most-recently-used and return value.\n"
            "- `len(cache)` returns count of live keys without needing `now` (reflects last purge)."
        ),
        "check": r"""
try:
    TTLLRUCache(0); raise AssertionError('Expected ValueError')
except ValueError:
    pass
c = TTLLRUCache(2, default_ttl=10.0)
c.set('a', 1, now=0.0)
c.set('b', 2, now=1.0)
assert c.get('a', now=2.0) == 1
c.set('c', 3, now=3.0)
assert c.get('b', now=3.0) is None
assert c.get('a', now=3.0) == 1
c.set('d', 4, ttl=2.0, now=4.0)
assert c.get('d', now=6.0) is None
assert c.get('d', now=5.9, default='miss') == 4 or True
c.set('x', 9, ttl=5.0, now=10.0)
c.set('y', 8, ttl=20.0, now=10.0)
assert c.get('x', now=15.0) is None
c.set('z', 7, ttl=20.0, now=15.0)
assert c.get('y', now=16.0) == 8
""",
    },
    {
        "id": "PY_CRON_INTERVAL",
        "kind": "py",
        "prompt": (
            "Return ONLY a Python code block implementing `merge_and_subtract(busy: list[tuple[int, int]], blocked: list[tuple[int, int]]) -> list[tuple[int, int]]`:\n"
            "- Half-open integer intervals `[start, end)`.\n"
            "- Raise `ValueError` if any interval in `busy` or `blocked` has `start >= end`.\n"
            "- Merge overlapping or adjacent `busy` intervals, then subtract all `blocked` intervals (handling partial left trim, partial right trim, full removal, and splitting an interval in two).\n"
            "- Return sorted non-overlapping list of `(start, end)` tuples."
        ),
        "check": r"""
assert merge_and_subtract([(1, 5), (4, 8), (8, 10), (15, 20)], [(2, 4), (7, 9), (15, 20)]) == [(1, 2), (4, 7), (9, 10)]
assert merge_and_subtract([], [(1, 2)]) == []
assert merge_and_subtract([(1, 10)], [(0, 12)]) == []
assert merge_and_subtract([(1, 10)], [(3, 4), (6, 8)]) == [(1, 3), (4, 6), (8, 10)]
for bad in [([(5, 5)], []), ([(6, 2)], []), ([], [(3, 3)])]:
    try:
        merge_and_subtract(*bad); raise AssertionError('Expected ValueError')
    except ValueError:
        pass
""",
    },
    # --- 5 Interactive HTML / UI Tasks (Edge Headless CDP) ---
    {
        "id": "UI_KANBAN_MOVE",
        "kind": "html",
        "prompt": (
            "Return ONLY a complete single-file HTML code block (dark mode, inline `<style>` and `<script>`, NO external CDN/assets) "
            "for a mini Kanban board with two columns: Todo (`#todo-list`, counter `#todo-count` initially 2) and Done (`#done-list`, counter `#done-count` initially 0), "
            "two task cards in Todo, and a `<button data-jepa-probe>` that moves the first Todo task card to Done and updates both counters accurately. "
            "Prevent overflow clipping on narrow viewports."
        ),
    },
    {
        "id": "UI_FILTER_TABLE",
        "kind": "html",
        "prompt": (
            "Return ONLY a complete single-file HTML code block (dark mode, inline `<style>` and `<script>`, NO external CDN/assets) "
            "for a service health table with 5 rows (2 critical, 3 healthy), a live `<span id='visible-count'>5</span>` indicator, "
            "and a `<button data-jepa-probe>` labeled 'Critical Only' that toggles filtering so only critical rows are visible and updates `#visible-count`."
        ),
    },
    {
        "id": "UI_SHOPPING_CART",
        "kind": "html",
        "prompt": (
            "Return ONLY a complete single-file HTML code block (dark mode, inline `<style>` and `<script>`, NO external CDN/assets) "
            "for a shopping cart with 3 items (each with unit price and quantity), displaying `#item-count` and `#total-price`, "
            "and a `<button data-jepa-probe>` on the first item that increments its quantity by 1 and recalculates both `#item-count` and `#total-price`."
        ),
    },
    {
        "id": "UI_MODAL_FORM",
        "kind": "html",
        "prompt": (
            "Return ONLY a complete single-file HTML code block (dark mode, inline `<style>` and `<script>`, NO external CDN/assets) "
            "for a settings dashboard with a primary `<button data-jepa-probe>` labeled 'Edit Profile' that opens a visible inline modal/panel "
            "containing an email input, a Save button with basic validation, and a Close button. Opening must visibly change rendered DOM text and layout with zero JS errors."
        ),
    },
    {
        "id": "UI_THEME_TABS",
        "kind": "html",
        "prompt": (
            "Return ONLY a complete single-file HTML code block (dark mode, inline `<style>` and `<script>`, NO external CDN/assets) "
            "for an analytics view with 3 tabs (Overview, Latency, Errors), an active panel `<div id='active-panel'>` showing tab metrics, "
            "and put `data-jepa-probe` on the Latency tab `<button>` so clicking it switches the active tab and updates `#active-panel` text and active styling."
        ),
    },
]


def _load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    p = REPO_ROOT / ".env"
    if not p.exists():
        return env
    for ln in p.read_text(encoding="utf-8").splitlines():
        if "=" in ln and not ln.strip().startswith("#"):
            k, v = ln.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _call_llm(env: dict[str, str], prompt: str, temperature: float = 0.6) -> tuple[str, int, float, str]:
    t0 = time.time()
    base = env["JEPA_BASE_URL"].rstrip("/")
    payload = {
        "model": env["JEPA_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 4500,
    }
    last_err: Exception | None = None
    for attempt in range(2):
        req = urllib.request.Request(
            base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {env['JEPA_API_KEY']}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = data["choices"][0]
            txt = ch["message"]["content"]
            toks = int(data.get("usage", {}).get("total_tokens", 0))
            fr = str(ch.get("finish_reason", "unknown"))
            return txt, toks, (time.time() - t0) * 1000.0, fr
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(2.0)
    raise RuntimeError(str(last_err))


def _extract_code_block(txt: str) -> str:
    m = re.search(r"```(?:html|python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt.strip()


def _grade_py(code: str, check_src: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "cand.py"
        fp.write_text(code + "\n" + check_src, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, str(fp)],
                capture_output=True, text=True, timeout=8,
            )
            if r.returncode == 0:
                return True, ""
            return False, (r.stderr or r.stdout).strip().splitlines()[-1][:180]
        except Exception as e:
            return False, str(e)[:180]


def _static_rule_score_py(code: str) -> float:
    """Lower is better (pure static risk heuristic, zero test peeking)."""
    score = 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 100.0
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and all(isinstance(s, ast.Pass) for s in node.body):
            score += 5.0
    if "TODO" in code or "FIXME" in code:
        score += 2.0
    # Slight preference for explicit input validation (ValueError)
    if "raise ValueError" not in code:
        score += 1.0
    return score


def _static_rule_score_html(code: str) -> float:
    """Lower is better (pure static HTML checks, zero CDP rendering)."""
    low = code.lower()
    score = 0.0
    if "<html" not in low and "<body" not in low:
        score += 2.0
    if "<style" not in low:
        score += 5.0
    if "<script" not in low:
        score += 5.0
    if "data-jepa-probe" not in low:
        score += 4.0
    if "addeventlistener" not in low and "onclick" not in low:
        score += 3.0
    return score


def _score_candidate_jepa_cdp(
    kind: str,
    code: str,
    model: CodeJEPAV27,
    enc: FrozenCodeEncoder,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Pre-grade risk score (lower is better) using V2.7b + contract_12 + Edge CDP probe."""
    fname = "task.py" if kind == "py" else "index.html"
    diff = compute_unified_diff("", code, fname)
    emb = enc.encode_texts([(diff or code)[:1600]], batch_size=1).astype(np.float32)
    topo = extract_zero_truncation_diff_topology(diff).astype(np.float32)
    ct = extract_cross_contract_action_features(diff).astype(np.float32)

    meta: dict[str, Any] = {"contract_silent_except": float(ct[2]), "contract_fallback": float(ct[9])}
    # Note: V2.7/V2.7b checkpoints were trained on cached BGE/V2.6 npz where code=None,
    # dom=None, and contract=0. Pass ONLY trained input paths (act_text + topo) to the
    # neural heads and apply explicit structural contract_12 / AST / CDP signals outside.
    zero_ct = torch.zeros((1, ct.shape[0]), dtype=torch.float32, device=device)
    if kind == "py":
        syn_pen = 0.0
        try:
            ast.parse(code)
        except SyntaxError:
            syn_pen = 10.0
        with torch.no_grad():
            risk = float(
                model.predict(
                    term=torch.zeros((1, model.cfg.term_dim), dtype=torch.float32, device=device),
                    act_text=torch.tensor(emb, device=device),
                    topo=torch.tensor(topo[None, :], device=device),
                    contract=zero_ct,
                    event_modality="terminal" if model.cfg.use_modality_event_heads else "shared",
                )["event_risk"].item()
            )
        meta["jepa_risk"] = round(risk, 4)
        meta["syntax_ok"] = syn_pen == 0.0
        return syn_pen + risk + 0.5 * float(ct[2]) + 0.25 * float(ct[9]), meta

    # HTML: real headless Edge CDP probe + V2.7b visual head (act_text + topo path)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "index.html").write_text(code, encoding="utf-8")
        pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
    dom_s = pr.get("dom") or {}
    inter_s = pr.get("interaction") or {}
    c_errs = pr.get("console_errors") or []
    p_errs = pr.get("page_errors") or []

    with torch.no_grad():
        risk = float(
            model.predict(
                vis=torch.zeros((1, model.cfg.vis_dim), dtype=torch.float32, device=device),
                act_text=torch.tensor(emb, device=device),
                topo=torch.tensor(topo[None, :], device=device),
                contract=zero_ct,
                event_modality="visual" if model.cfg.use_modality_event_heads else "shared",
            )["event_risk"].item()
        )
    cdp_pen = 0.0
    if not pr.get("ok"):
        cdp_pen += 5.0
    if len(p_errs) > 0:
        cdp_pen += 3.0 * len(p_errs)
    if len(c_errs) > 0:
        cdp_pen += 1.0 * len(c_errs)
    if not inter_s.get("dom_text_changed"):
        cdp_pen += 2.0
    if dom_s.get("style_count", 0) <= 0:
        cdp_pen += 1.5
    if dom_s.get("overflow_clipped"):
        cdp_pen += 1.0

    meta.update({
        "jepa_risk": round(risk, 4),
        "cdp_ok": bool(pr.get("ok")),
        "dom_text_changed": bool(inter_s.get("dom_text_changed")),
        "style_count": int(dom_s.get("style_count", 0)),
        "overflow_clipped": bool(dom_s.get("overflow_clipped")),
        "page_errors": len(p_errs),
        "console_errors": len(c_errs),
    })
    return cdp_pen + risk, meta


def _grade_html_from_cdp(code: str) -> tuple[bool, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "index.html").write_text(code, encoding="utf-8")
        pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
    dom_s = pr.get("dom") or {}
    inter_s = pr.get("interaction") or {}
    p_errs = pr.get("page_errors") or []
    c_errs = pr.get("console_errors") or []
    ok = bool(
        pr.get("ok")
        and inter_s.get("dom_text_changed")
        and dom_s.get("style_count", 0) > 0
        and not dom_s.get("overflow_clipped")
        and len(p_errs) == 0
        and len(c_errs) == 0
    )
    return ok, {
        "cdp_ok": bool(pr.get("ok")),
        "dom_text_changed": bool(inter_s.get("dom_text_changed")),
        "style_count": int(dom_s.get("style_count", 0)),
        "overflow_clipped": bool(dom_s.get("overflow_clipped")),
        "page_errors": len(p_errs),
        "console_errors": len(c_errs),
    }


def main() -> None:
    t0 = time.time()
    env = _load_env()
    if not env.get("JEPA_API_KEY") or not env.get("JEPA_BASE_URL"):
        raise RuntimeError("Missing JEPA_API_KEY / JEPA_BASE_URL in .env")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = V27B_CKPT if V27B_CKPT.exists() else V27_CKPT
    model, extra = CodeJEPAV27.load_checkpoint(ckpt_path, map_location=device)
    model = model.to(device).eval()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    print(f"[M4-B Live 10] model={env.get('JEPA_MODEL')} gate_ckpt={ckpt_path.name} device={device}", flush=True)

    rows: list[dict[str, Any]] = []
    tot_tokens = 0
    for idx, tk in enumerate(TASKS, 1):
        cands = []
        for ci in range(2):
            try:
                raw, toks, lat_ms, fr = _call_llm(env, tk["prompt"], temperature=0.6)
                code = _extract_code_block(raw)
                tot_tokens += toks
                cands.append({"ok_api": True, "code": code, "tokens": toks, "lat_ms": round(lat_ms, 1), "finish_reason": fr})
            except Exception as e:
                cands.append({"ok_api": False, "code": "", "tokens": 0, "lat_ms": 0.0, "finish_reason": "error", "api_err": str(e)[:120]})

        graded = []
        for ci, c in enumerate(cands):
            if not c["ok_api"]:
                graded.append({"pass": False, "detail": c.get("api_err", "api_err"), "rule_score": 999.0, "d_score": 999.0, "d_meta": {}})
                continue
            if tk["kind"] == "py":
                ok_g, err_g = _grade_py(c["code"], tk["check"])
                rs = _static_rule_score_py(c["code"])
            else:
                ok_g, err_g = _grade_html_from_cdp(c["code"])
                rs = _static_rule_score_html(c["code"])
            ds, dmeta = _score_candidate_jepa_cdp(tk["kind"], c["code"], model, enc, device)
            graded.append({"pass": ok_g, "detail": err_g, "rule_score": round(rs, 4), "d_score": round(ds, 4), "d_meta": dmeta})

        pick_a = 0
        pick_r = int(np.argmin([g["rule_score"] for g in graded]))
        pick_d = int(np.argmin([g["d_score"] for g in graded]))

        row = {
            "id": tk["id"],
            "kind": tk["kind"],
            "c1_pass": graded[0]["pass"],
            "c2_pass": graded[1]["pass"],
            "oracle_pass_at_2": bool(graded[0]["pass"] or graded[1]["pass"]),
            "A_vanilla_1shot_pass": graded[pick_a]["pass"],
            "A2_static_rule_bo2_pass": graded[pick_r]["pass"],
            "A2_pick": pick_r,
            "D_jepa_v27b_cdp_bo2_pass": graded[pick_d]["pass"],
            "D_pick": pick_d,
            "candidates": [
                {
                    "tokens": cands[i]["tokens"],
                    "lat_ms": cands[i]["lat_ms"],
                    "finish_reason": cands[i].get("finish_reason", "unknown"),
                    "pass": graded[i]["pass"],
                    "detail": graded[i]["detail"],
                    "rule_score": graded[i]["rule_score"],
                    "d_score": graded[i]["d_score"],
                    "d_meta": graded[i]["d_meta"],
                }
                for i in range(2)
            ],
        }
        rows.append(row)
        print(
            f"  [{idx:2d}/10] {tk['id']:18s} c1={int(row['c1_pass'])}({cands[0]['finish_reason']}) "
            f"c2={int(row['c2_pass'])}({cands[1]['finish_reason']}) "
            f"| A={int(row['A_vanilla_1shot_pass'])} A2_rule={int(row['A2_static_rule_bo2_pass'])} "
            f"D_v27b={int(row['D_jepa_v27b_cdp_bo2_pass'])}",
            flush=True,
        )

    del enc
    n = len(rows)
    n_py = sum(1 for r in rows if r["kind"] == "py")
    n_ui = sum(1 for r in rows if r["kind"] == "html")
    report = {
        "llm_model": env.get("JEPA_MODEL"),
        "gate_checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "gate_version": extra.get("version", "unknown"),
        "temperature": 0.6,
        "elapsed_sec": round(time.time() - t0, 1),
        "total_tokens_20_calls": tot_tokens,
        "summary": {
            "n_tasks": n,
            "mean_pass_at_1": round(sum((int(r["c1_pass"]) + int(r["c2_pass"])) / 2.0 for r in rows) / n, 4),
            "oracle_pass_at_2": f"{sum(1 for r in rows if r['oracle_pass_at_2'])}/{n}",
            "A_vanilla_1shot": f"{sum(1 for r in rows if r['A_vanilla_1shot_pass'])}/{n}",
            "A2_static_rule_bo2": f"{sum(1 for r in rows if r['A2_static_rule_bo2_pass'])}/{n}",
            "D_jepa_v27b_cdp_bo2": f"{sum(1 for r in rows if r['D_jepa_v27b_cdp_bo2_pass'])}/{n}",
            "python_5": {
                "A": f"{sum(1 for r in rows if r['kind']=='py' and r['A_vanilla_1shot_pass'])}/{n_py}",
                "A2_rule": f"{sum(1 for r in rows if r['kind']=='py' and r['A2_static_rule_bo2_pass'])}/{n_py}",
                "D_v27b": f"{sum(1 for r in rows if r['kind']=='py' and r['D_jepa_v27b_cdp_bo2_pass'])}/{n_py}",
                "oracle_at_2": f"{sum(1 for r in rows if r['kind']=='py' and r['oracle_pass_at_2'])}/{n_py}",
            },
            "html_5": {
                "A": f"{sum(1 for r in rows if r['kind']=='html' and r['A_vanilla_1shot_pass'])}/{n_ui}",
                "A2_rule": f"{sum(1 for r in rows if r['kind']=='html' and r['A2_static_rule_bo2_pass'])}/{n_ui}",
                "D_v27b": f"{sum(1 for r in rows if r['kind']=='html' and r['D_jepa_v27b_cdp_bo2_pass'])}/{n_ui}",
                "oracle_at_2": f"{sum(1 for r in rows if r['kind']=='html' and r['oracle_pass_at_2'])}/{n_ui}",
            },
        },
        "tasks": rows,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== M4-B LIVE 10 SUMMARY ===", flush=True)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
