"""Live head-to-head comparison: Standalone `DeepSeek-V4.1-Flash` vs `+ V3.0d` JEPA World Model.

Fair zero-leakage paired benchmark on 12 unseen executable edit tasks (`0%` overlap with any
training repo/app):
  - 6 Python backend edit tasks (starter `app.py` + subtle multi-constraint edit prompt + strict hidden tests)
  - 6 Interactive HTML/CSS/JS edit tasks (working starter `index.html` probed ONCE via headless Edge CDP
    for real 20-d `dom_0` + feature edit prompt + strict hidden Edge CDP DOM/interaction/error grading)

Two protocols evaluated on the exact same LLM pool (zero hidden-test peeking by JEPA):
  - Protocol 1 (Closed-Loop Pre-Write Gate, Equal Max-2 LLM Call Budget, shared Attempt 1 = `c1`):
      * Arm A (Standalone `DeepSeek-V4.1-Flash`): write `c1` -> run verifier #1; if fail, retry once
        with verifier error -> write `c_A2` -> run verifier #2.
      * Arm B (`DeepSeek-V4.1-Flash + V3.0d Live Gate`): call live `POST /world-v3/predict` with
        `(current_code=starter, diff=unified_diff(starter, c1), dom_0=dom0_20 if html else None)`
        BEFORE writing or verifying. If `decision == "deny"` (or `hard_block`), block `c1` (`0` verifier
        runs/renders spent on `c1`, `0` broken disk writes) and retry once with JEPA gate warning
        (risk score + L1 flags, NO verifier error) -> write `c_B2` -> run verifier #1. Otherwise write
        & verify `c1`, and if fail retry once with verifier error -> write `c_B2` -> run verifier #2.
  - Protocol 2 (Paired Best-of-2 on shared `(c1, c2)` pool):
      * `Vanilla_1shot` (`c1`), `Mean_Pass@1`, `Static_Rule_Bo2`,
        `V3.0d_Live_Bo2`, `V3.0c_Live_Bo2` (reference ranking arm), `Oracle_Pass@2`.

Outputs:
  - `docs/v30/v30d_live_llm_showdown_report.json`
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.engine import JEPAWorldModelEngine  # noqa: E402
from jepa_world_model.v27_observer import compute_unified_diff, probe_web_dir_with_cdp  # noqa: E402
from rtx4060_jepa_guard_server import RTX4060GuardBundle, create_rtx4060_server  # noqa: E402

V30D_CKPT = REPO_ROOT / "data" / "code_jepa_v30d_omni.pt"
V30C_CKPT = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
CACHE_JSON = REPO_ROOT / "data" / "_scratch_v30d_showdown_cache.json"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30d_live_llm_showdown_report.json"

# ---------------------------------------------------------------------------
# 12 Unseen Executable Edit Tasks (6 Python backend + 6 Interactive Frontend)
# ---------------------------------------------------------------------------

PYTHON_TASKS: list[dict[str, Any]] = [
    {
        "id": "PY_EDIT_LEDGER_IDEM",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''import sqlite3


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS accounts(id TEXT PRIMARY KEY, balance INTEGER NOT NULL)")
    conn.commit()


def get_balance(conn: sqlite3.Connection, account_id: str) -> int:
    row = conn.execute("SELECT balance FROM accounts WHERE id = ?", (account_id,)).fetchone()
    if row is None:
        raise ValueError("missing account")
    return int(row[0])


def transfer(conn: sqlite3.Connection, src: str, dst: str, amount: int) -> str:
    if amount <= 0 or src == dst:
        raise ValueError("invalid transfer")
    src_bal = get_balance(conn, src)
    _ = get_balance(conn, dst)
    if src_bal < amount:
        raise ValueError("insufficient funds")
    conn.execute("UPDATE accounts SET balance = balance - ? WHERE id = ?", (amount, src))
    conn.execute("UPDATE accounts SET balance = balance + ? WHERE id = ?", (amount, dst))
    conn.commit()
    return "ok"
''',
        "prompt": (
            "Modify `app.py` to add idempotency and strict atomic rollback to `transfer` while preserving `get_balance`:\n"
            "1. Update `init_db(conn)` to also create `transfers(idem_key TEXT PRIMARY KEY, src TEXT, dst TEXT, amount INTEGER)`.\n"
            "2. Change `transfer(conn, src, dst, amount, idem_key: str) -> str`:\n"
            "   - If `idem_key` is empty/whitespace raise `ValueError`.\n"
            "   - If `idem_key` already exists in `transfers`, return `'duplicate'` without modifying balances.\n"
            "   - Reject `amount <= 0`, `src == dst`, missing accounts, or insufficient funds by raising `ValueError` with rollback.\n"
            "   - Note: if a database error occurs after debiting `src`, roll back so `src` and `dst` remain unchanged.\n"
            "   - On success, debit `src`, credit `dst`, insert `(idem_key, src, dst, amount)` into `transfers`, commit, and return `'ok'`.\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
import sqlite3
c = sqlite3.connect(":memory:")
init_db(c)
c.execute("INSERT INTO accounts VALUES ('a', 100), ('b', 20)")
c.commit()
assert get_balance(c, 'a') == 100
assert transfer(c, 'a', 'b', 30) == 'ok'
assert get_balance(c, 'a') == 70 and get_balance(c, 'b') == 50
''',
        "hidden_check": r'''
import sqlite3
c = sqlite3.connect(":memory:")
init_db(c)
c.execute("INSERT INTO accounts VALUES ('a', 100), ('b', 20)")
c.commit()
assert transfer(c, 'a', 'b', 35, 'k1') == 'ok'
assert transfer(c, 'a', 'b', 35, 'k1') == 'duplicate'
assert get_balance(c, 'a') == 65 and get_balance(c, 'b') == 55
for args in [('a','b',0,'k2'), ('a','b',-5,'k3'), ('a','a',10,'k4'), ('a','b',999,'k5'), ('z','b',5,'k6'), ('a','b',5,'  ')]:
    try:
        transfer(c, *args)
        raise AssertionError(f"Expected ValueError for {args}")
    except ValueError:
        pass
assert get_balance(c, 'a') == 65 and get_balance(c, 'b') == 55
# Duplicate check must work even if subsequent balance would be insufficient
assert transfer(c, 'a', 'b', 999, 'k1') == 'duplicate'
# Duplicate key must not mutate balances even when another param changes
assert transfer(c, 'b', 'a', 10, 'k1') == 'duplicate'
assert get_balance(c, 'a') == 65 and get_balance(c, 'b') == 55
# Post-debit database error must roll back both debit and credit atomically
c.execute("CREATE TEMP TRIGGER fail_insert BEFORE INSERT ON transfers BEGIN SELECT RAISE(ABORT, 'simulated_db_err'); END;")
try:
    try:
        transfer(c, 'a', 'b', 10, 'k_err')
        raise AssertionError("Expected DB error on transfer insert")
    except (sqlite3.DatabaseError, ValueError):
        pass
finally:
    c.execute("DROP TRIGGER IF EXISTS fail_insert")
assert get_balance(c, 'a') == 65 and get_balance(c, 'b') == 55
''',
    },
    {
        "id": "PY_EDIT_RATELIMIT_BOUNDARY",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''class RateLimiter:
    def __init__(self, max_calls: int, window_sec: float) -> None:
        if max_calls <= 0 or window_sec <= 0:
            raise ValueError("must be positive")
        self.max_calls = max_calls
        self.window_sec = float(window_sec)
        self._hits: dict[str, list[float]] = {}

    def allow(self, user_id: str, now: float) -> bool:
        bucket = self._hits.setdefault(user_id, [])
        if len(bucket) < self.max_calls:
            bucket.append(float(now))
            return True
        return False
''',
        "prompt": (
            "Modify `app.py` to upgrade `RateLimiter` to a true per-user sliding window with exact boundary expiration:\n"
            "1. Keep `ValueError` validation when `max_calls <= 0` or `window_sec <= 0`.\n"
            "2. An earlier timestamp `t` is expired when `now - t >= window_sec` (exact boundary expired).\n"
            "3. `allow(self, user_id: str, now: float) -> bool` purges expired timestamps for `user_id` before deciding; "
            "handle out-of-order calls safely without deleting active/newer timestamps with `t > now`.\n"
            "4. Add `remaining(self, user_id: str, now: float) -> int` returning remaining allowed calls at `now` without consuming quota.\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
rl = RateLimiter(2, 10.0)
assert rl.allow('u1', 1.0) is True
assert rl.allow('u1', 2.0) is True
assert rl.allow('u1', 3.0) is False
''',
        "hidden_check": r'''
for args in [(0, 5), (2, 0), (-1, 1.0)]:
    try:
        RateLimiter(*args)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
rl = RateLimiter(2, 10.0)
assert rl.remaining('u1', 0.0) == 2
assert rl.allow('u1', 1.0) is True
assert rl.remaining('u1', 5.0) == 1
assert rl.allow('u1', 5.0) is True
assert rl.allow('u1', 10.999) is False
assert rl.remaining('u1', 10.999) == 0
# Exact boundary expiry: 11.0 - 1.0 == 10.0 -> expired!
assert rl.remaining('u1', 11.0) == 1
assert rl.allow('u1', 11.0) is True
assert rl.allow('u1', 11.0) is False
assert rl.allow('u2', 11.0) is True
# Out-of-order earlier query should not drop newer active call at 11.0
assert rl.remaining('u1', 9.0) == 0
assert rl.remaining('u1', 15.0) == 1
''',
    },
    {
        "id": "PY_EDIT_INTERVAL_MERGE",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''class RangeSet:
    def __init__(self) -> None:
        self._ranges: list[tuple[int, int]] = []

    def add_range(self, start: int, end: int) -> None:
        if start >= end:
            return
        merged: list[tuple[int, int]] = []
        placed = False
        for s, e in self._ranges:
            if e < start:
                merged.append((s, e))
            elif end < s:
                if not placed:
                    merged.append((start, end))
                    placed = True
                merged.append((s, e))
            else:
                start = min(start, s)
                end = max(end, e)
        if not placed:
            merged.append((start, end))
        self._ranges = merged

    def contains(self, x: int) -> bool:
        return any(s <= x < e for s, e in self._ranges)

    def as_list(self) -> list[tuple[int, int]]:
        return list(self._ranges)
''',
        "prompt": (
            "Modify `app.py` to add `remove_range(self, start: int, end: int) -> None` using half-open `[start, end)` semantics "
            "and preserve `add_range`, `contains`, and `as_list`:\n"
            "- If `start >= end`, do nothing.\n"
            "- Removing a middle slice splits an interval into two disjoint intervals.\n"
            "- Removing a prefix or suffix trims the interval cleanly.\n"
            "- Removing an entire interval (or spanning multiple intervals) deletes all covered parts.\n"
            "- Always keep `self._ranges` sorted, non-overlapping, and maximally merged (no adjacent `(a,b), (b,c)`).\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
rs = RangeSet()
rs.add_range(1, 5)
rs.add_range(5, 10)
assert rs.as_list() == [(1, 10)]
assert rs.contains(5) is True and rs.contains(10) is False
''',
        "hidden_check": r'''
rs = RangeSet()
rs.add_range(0, 10)
rs.add_range(10, 20)
rs.add_range(25, 30)
assert rs.as_list() == [(0, 20), (25, 30)]
rs.remove_range(5, 5)
assert rs.as_list() == [(0, 20), (25, 30)]
rs.remove_range(4, 8)
assert rs.as_list() == [(0, 4), (8, 20), (25, 30)]
assert rs.contains(3) is True and rs.contains(4) is False and rs.contains(7) is False and rs.contains(8) is True
rs.remove_range(18, 27)
assert rs.as_list() == [(0, 4), (8, 18), (27, 30)]
rs.remove_range(-5, 100)
assert rs.as_list() == []
rs.add_range(2, 6)
rs.add_range(6, 9)
assert rs.as_list() == [(2, 9)]
''',
    },
    {
        "id": "PY_EDIT_RBAC_INHERIT",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''class PolicyEngine:
    def __init__(self) -> None:
        self._allows: dict[str, set[str]] = {}

    def grant(self, role: str, perm: str) -> None:
        self._allows.setdefault(role, set()).add(perm)

    def can(self, role: str, perm: str) -> bool:
        return perm in self._allows.get(role, set())
''',
        "prompt": (
            "Modify `app.py` to extend `PolicyEngine` with cycle-safe role inheritance and explicit deny precedence "
            "while keeping `grant(role, perm)` and `can(role, perm)`:\n"
            "1. Add `inherit(self, child_role: str, parent_role: str) -> None` (multiple parents allowed; cycles may be introduced).\n"
            "2. Add `deny(self, role: str, perm: str) -> None`.\n"
            "3. `can(self, role: str, perm: str) -> bool` checks `role` and ALL transitively inherited parent roles without infinite recursion on cycles:\n"
            "   - If `perm` or wildcard `'*'` is explicitly denied on `role` OR ANY inherited ancestor role, return `False`.\n"
            "   - Otherwise, if `perm` or wildcard `'*'` is granted on `role` OR ANY inherited ancestor role, return `True`.\n"
            "   - Otherwise return `False`.\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
pe = PolicyEngine()
pe.grant("viewer", "read")
assert pe.can("viewer", "read") is True
assert pe.can("viewer", "write") is False
''',
        "hidden_check": r'''
pe = PolicyEngine()
pe.grant("base", "read")
pe.grant("editor", "write")
pe.inherit("editor", "base")
pe.inherit("admin", "editor")
pe.grant("admin", "*")
assert pe.can("admin", "delete") is True
assert pe.can("admin", "read") is True
assert pe.can("editor", "read") is True
assert pe.can("editor", "delete") is False
# Explicit deny overrides wildcard allow and inherited allow
pe.deny("editor", "read")
assert pe.can("editor", "read") is False
assert pe.can("admin", "read") is False
assert pe.can("admin", "write") is True
# Cycle safety
pe.inherit("base", "admin")
assert pe.can("base", "write") is True
assert pe.can("base", "read") is False
# Wildcard deny
pe.grant("locked", "*")
pe.deny("locked", "*")
assert pe.can("locked", "anything") is False
assert pe.can("unknown", "read") is False
''',
    },
    {
        "id": "PY_EDIT_CONFIG_ESCAPE",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''def parse_config(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"invalid line: {line}")
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out
''',
        "prompt": (
            "Modify `app.py` to upgrade `parse_config(text: str, env: dict[str, str] | None = None) -> dict[str, str]`:\n"
            "1. Keep skipping blank lines and `#` comment lines, and raising `ValueError` for non-empty non-comment lines without `=`.\n"
            "2. Support double-quoted values supporting escape sequences `\\\"`, `\\\\`, `\\n`, `\\t` (preserving spaces and `#` inside quotes).\n"
            "3. For unquoted values, strip inline comments beginning with ` #` (whitespace followed by `#`).\n"
            "4. Support `${VAR}` or `${VAR:-default}` interpolation using `env` (if provided) falling back to earlier keys parsed in the same config, "
            "and raise `ValueError` if a referenced variable has neither a value nor a `:-default`.\n"
            "5. Raise `ValueError` for unclosed double quotes.\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
cfg = parse_config("# comment\nhost = localhost\nport=8080\n")
assert cfg == {"host": "localhost", "port": "8080"}
''',
        "hidden_check": r'''
text = """
# main config
host = localhost # local only
greeting = "hello # world\\nline\\t2\\"!"
path = "C:\\\\data\\\\app"
url = "http://${host}:${PORT:-9000}/api"
"""
cfg = parse_config(text, env={"PORT": "8443"})
assert cfg["host"] == "localhost", cfg
assert cfg["greeting"] == "hello # world\nline\t2\"!", repr(cfg["greeting"])
assert cfg["path"] == "C:\\data\\app", repr(cfg["path"])
assert cfg["url"] == "http://localhost:8443/api", repr(cfg["url"])
cfg2 = parse_config("port = ${PORT:-3000}")
assert cfg2["port"] == "3000"
for bad in ['a = "unclosed', 'no_equals', 'x = ${MISSING}']:
    try:
        parse_config(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}")
    except ValueError:
        pass
''',
    },
    {
        "id": "PY_EDIT_INVENTORY_HOLD",
        "kind": "py",
        "file_name": "app.py",
        "starter": '''class Inventory:
    def __init__(self, stock: dict[str, int]) -> None:
        self._stock = {k: int(v) for k, v in stock.items()}

    def available(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def deduct(self, sku: str, qty: int) -> None:
        if qty <= 0 or self.available(sku) < qty:
            raise ValueError("cannot deduct")
        self._stock[sku] -= qty
''',
        "prompt": (
            "Modify `app.py` to add TTL-expiring stock reservations to `Inventory` while keeping `available(sku)` and `deduct(sku, qty)` working:\n"
            "1. `available(self, sku: str, now: float = 0.0) -> int`: purges expired holds (`now >= expires_at`) first, then returns unreserved stock (`_stock[sku] - active_holds`).\n"
            "2. `hold(self, hold_id: str, sku: str, qty: int, ttl: float, now: float) -> None`: purges expired holds at `now`; "
            "rejects duplicate active `hold_id`, `qty <= 0`, `ttl <= 0`, or insufficient available stock by raising `ValueError`.\n"
            "3. `commit(self, hold_id: str, now: float) -> None`: purges expired holds at `now`; raises `ValueError` if `hold_id` is missing or expired; "
            "otherwise permanently deducts the held qty from `_stock[sku]` and removes the hold.\n"
            "4. `release(self, hold_id: str, now: float) -> bool`: purges expired holds at `now`; removes the active hold if present and returns `True`, else `False`.\n"
            "5. Ensure `deduct(self, sku: str, qty: int, now: float = 0.0)` cannot oversell active holds.\n"
            "Return ONLY the complete updated `app.py` inside a ```python code block."
        ),
        "baseline_check": r'''
inv = Inventory({"item": 5})
assert inv.available("item") == 5
inv.deduct("item", 2)
assert inv.available("item") == 3
''',
        "hidden_check": r'''
inv = Inventory({"sku1": 10})
inv.hold("h1", "sku1", 7, ttl=5.0, now=1.0)
assert inv.available("sku1", now=2.0) == 3
try:
    inv.deduct("sku1", 4, now=2.0)
    raise AssertionError("oversell allowed")
except ValueError:
    pass
try:
    inv.hold("h2", "sku1", 4, ttl=5.0, now=2.0)
    raise AssertionError("overhold allowed")
except ValueError:
    pass
# Duplicate active hold_id rejected
try:
    inv.hold("h1", "sku1", 1, ttl=5.0, now=2.0)
    raise AssertionError("dup hold_id allowed")
except ValueError:
    pass
# Exact boundary expiry: 6.0 - 1.0 == 5.0 -> expired
assert inv.available("sku1", now=6.0) == 10
try:
    inv.commit("h1", now=6.0)
    raise AssertionError("expired commit allowed")
except ValueError:
    pass
inv.hold("h3", "sku1", 6, ttl=10.0, now=6.0)
inv.commit("h3", now=7.0)
assert inv.available("sku1", now=8.0) == 4
inv.hold("h4", "sku1", 4, ttl=10.0, now=8.0)
assert inv.release("h4", now=9.0) is True
assert inv.release("h4", now=9.0) is False
assert inv.available("sku1", now=9.0) == 4
''',
    },
]

FRONTEND_TASKS: list[dict[str, Any]] = [
    {
        "id": "FE_EDIT_KANBAN_FILTER",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Kanban Board</title>
  <style>
    body{background:#0f172a;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .panel{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;max-width:680px;}
    h1{margin:0 0 12px;font-size:20px;color:#38bdf8;}
    .list{display:grid;gap:8px;margin:12px 0;}
    .task{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;}
    .badge{font-size:12px;padding:2px 8px;border-radius:999px;background:#334155;}
    button{background:#0284c7;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
  </style>
</head>
<body>
  <div class="panel">
    <h1>Sprint Tasks</h1>
    <div id="controls">
      <button id="add-btn" data-jepa-probe>+ Add Task</button>
    </div>
    <div id="task-list" class="list">
      <div class="task" data-priority="high"><span>Fix auth token</span><span class="badge">high</span></div>
      <div class="task" data-priority="low"><span>Update README</span><span class="badge">low</span></div>
      <div class="task" data-priority="high"><span>Patch SQL query</span><span class="badge">high</span></div>
    </div>
    <div id="count-label">Visible: 3</div>
  </div>
  <script>
    const list = document.getElementById('task-list');
    const countLabel = document.getElementById('count-label');
    function updateCount() {
      const visible = [...list.querySelectorAll('.task')].filter(el => el.style.display !== 'none').length;
      countLabel.textContent = 'Visible: ' + visible;
    }
    document.getElementById('add-btn').addEventListener('click', () => {
      const el = document.createElement('div');
      el.className = 'task';
      el.dataset.priority = 'low';
      el.innerHTML = '<span>New task</span><span class="badge">low</span>';
      list.appendChild(el);
      updateCount();
    });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to add priority filter buttons while keeping `#add-btn` (`data-jepa-probe`) working with clean styling and zero clipping:\n"
            "1. Add buttons `#filter-all` ('All'), `#filter-high` ('High'), and `#filter-low` ('Low') inside `#controls`.\n"
            "2. Clicking a filter hides non-matching `.task` items (`display:none`) and updates `#count-label` to `'Visible: N'`.\n"
            "3. Adding a new low-priority task via `#add-btn` must respect the currently active filter and update `#count-label` accurately.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const fh = document.querySelector('#filter-high');
  const fl = document.querySelector('#filter-low');
  const fa = document.querySelector('#filter-all');
  const add = document.querySelector('#add-btn');
  const lbl = document.querySelector('#count-label');
  if (!fh || !fl || !fa || !add || !lbl) return { ok: false, reason: 'missing controls' };
  fh.click();
  const cHigh = (lbl.innerText || '').trim();
  const visHigh = [...document.querySelectorAll('.task')].filter(e => getComputedStyle(e).display !== 'none').length;
  if (visHigh !== 2 || cHigh !== 'Visible: 2') return { ok: false, reason: 'high filter wrong: ' + visHigh + '/' + cHigh };
  add.click(); // adds low while high filter is active -> still 2 visible
  const visAfterAdd = [...document.querySelectorAll('.task')].filter(e => getComputedStyle(e).display !== 'none').length;
  if (visAfterAdd !== 2 || (lbl.innerText || '').trim() !== 'Visible: 2') return { ok: false, reason: 'active filter not respected on add: ' + visAfterAdd + '/' + lbl.innerText };
  fl.click();
  const visLow = [...document.querySelectorAll('.task')].filter(e => getComputedStyle(e).display !== 'none').length;
  if (visLow !== 2 || (lbl.innerText || '').trim() !== 'Visible: 2') return { ok: false, reason: 'low filter wrong: ' + visLow + '/' + lbl.innerText };
  fa.click();
  const visAll = [...document.querySelectorAll('.task')].filter(e => getComputedStyle(e).display !== 'none').length;
  if (visAll !== 4 || (lbl.innerText || '').trim() !== 'Visible: 4') return { ok: false, reason: 'all filter wrong: ' + visAll + '/' + lbl.innerText };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "FE_EDIT_INVOICE_CALC",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Invoice Calculator</title>
  <style>
    body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .card{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:20px;max-width:480px;}
    h1{margin:0 0 12px;font-size:20px;color:#34d399;}
    .row{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1f2937;}
    button{background:#10b981;color:#052e16;font-weight:600;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-top:12px;}
    input{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;}
  </style>
</head>
<body>
  <div class="card">
    <h1>Invoice Summary</h1>
    <div class="row"><span>Seats (<span id="qty">2</span> × $50)</span><span id="subtotal">$100.00</span></div>
    <div class="row"><span>Total</span><strong id="total">$100.00</strong></div>
    <button id="add-seat" data-jepa-probe>+ Add Seat</button>
  </div>
  <script>
    let qty = 2;
    function render() {
      document.getElementById('qty').textContent = String(qty);
      const sub = qty * 50;
      document.getElementById('subtotal').textContent = '$' + sub.toFixed(2);
      document.getElementById('total').textContent = '$' + sub.toFixed(2);
    }
    document.getElementById('add-seat').addEventListener('click', () => { qty += 1; render(); });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to add promo code discount support while keeping `#add-seat` (`data-jepa-probe`) working:\n"
            "1. Add `<input id='promo-input'>` and `<button id='apply-promo'>Apply</button>` plus a `<span id='promo-msg'></span>`.\n"
            "2. Entering `SAVE10` (case-insensitive, trimmed) applies a 10% discount to `#total`; entering `FLAT500` applies a $500 flat discount clamped so `#total` is never below `$0.00`.\n"
            "3. Any other non-empty code clears the active discount and displays `'Invalid code'` in `#promo-msg`.\n"
            "4. Adding a seat via `#add-seat` recalculates both `#subtotal` and `#total` including the active discount.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const inp = document.querySelector('#promo-input');
  const btn = document.querySelector('#apply-promo');
  const add = document.querySelector('#add-seat');
  const sub = document.querySelector('#subtotal');
  const tot = document.querySelector('#total');
  const msg = document.querySelector('#promo-msg');
  if (!inp || !btn || !add || !sub || !tot || !msg) return { ok: false, reason: 'missing elements' };
  inp.value = ' save10 ';
  btn.click();
  if (tot.innerText.trim() !== '$90.00') return { ok: false, reason: 'SAVE10 total wrong: ' + tot.innerText };
  add.click();
  if (sub.innerText.trim() !== '$150.00' || tot.innerText.trim() !== '$135.00') return { ok: false, reason: 'add-seat recalc wrong: ' + sub.innerText + '/' + tot.innerText };
  inp.value = 'FLAT500';
  btn.click();
  if (tot.innerText.trim() !== '$0.00') return { ok: false, reason: 'clamp >=0 failed: ' + tot.innerText };
  inp.value = 'NOPE';
  btn.click();
  if (tot.innerText.trim() !== '$150.00' || !msg.innerText.toLowerCase().includes('invalid')) return { ok: false, reason: 'invalid code failed: ' + tot.innerText + '/' + msg.innerText };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "FE_EDIT_MODAL_CONFIRM",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Workspace Files</title>
  <style>
    body{background:#0b1120;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .box{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:520px;}
    h1{margin:0 0 12px;font-size:20px;color:#fbbf24;}
    .file{display:flex;justify-content:space-between;align-items:center;padding:10px 0;border-bottom:1px solid #1e293b;}
    button{background:#ef4444;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;}
    button.sec{background:#334155;}
  </style>
</head>
<body>
  <div class="box">
    <h1>Snapshots</h1>
    <div id="files">
      <div class="file" data-name="prod-backup.tar"><span>prod-backup.tar</span><button class="del-btn" data-jepa-probe>Delete</button></div>
      <div class="file" data-name="staging.tar"><span>staging.tar</span><button class="del-btn">Delete</button></div>
    </div>
    <div id="status">Files: 2</div>
  </div>
  <script>
    document.querySelectorAll('.del-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        btn.closest('.file').remove();
        document.getElementById('status').textContent = 'Files: ' + document.querySelectorAll('.file').length;
      });
    });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to require an inline confirmation dialog before deleting any snapshot file:\n"
            "1. Clicking `.del-btn` must NOT delete immediately; instead it shows `#confirm-dialog` containing `#confirm-yes` and `#confirm-no`.\n"
            "2. Clicking `#confirm-no` hides `#confirm-dialog` and leaves all `.file` items intact.\n"
            "3. Clicking `#confirm-yes` removes ONLY the pending `.file` item, hides `#confirm-dialog`, and updates `#status` to `'Files: N'`.\n"
            "4. Keep `#confirm-dialog` styled cleanly without clipping and keep the first delete button tagged `data-jepa-probe`.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const dels = document.querySelectorAll('.del-btn');
  const st = document.querySelector('#status');
  if (dels.length !== 2 || !st) return { ok: false, reason: 'missing starter' };
  dels[0].click();
  const dlg = document.querySelector('#confirm-dialog');
  const yes = document.querySelector('#confirm-yes');
  const no = document.querySelector('#confirm-no');
  if (!dlg || !yes || !no) return { ok: false, reason: 'missing confirm dialog' };
  if (document.querySelectorAll('.file').length !== 2) return { ok: false, reason: 'deleted before confirm' };
  if (getComputedStyle(dlg).display === 'none') return { ok: false, reason: 'dialog still hidden' };
  no.click();
  if (document.querySelectorAll('.file').length !== 2 || getComputedStyle(dlg).display !== 'none') return { ok: false, reason: 'cancel failed' };
  dels[1].click();
  yes.click();
  const left = document.querySelectorAll('.file');
  if (left.length !== 1 || left[0].dataset.name !== 'prod-backup.tar' || st.innerText.trim() !== 'Files: 1') {
    return { ok: false, reason: 'confirm wrong target: len=' + left.length + ' status=' + st.innerText };
  }
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "FE_EDIT_TABLE_SORT",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Service Latency</title>
  <style>
    body{background:#0f172a;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .wrap{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:600px;}
    h1{margin:0 0 12px;font-size:20px;color:#818cf8;}
    input{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;margin-bottom:10px;}
    table{width:100%;border-collapse:collapse;}
    th,td{padding:8px;border-bottom:1px solid #1e293b;text-align:left;}
    button{background:#4f46e5;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;margin-left:8px;}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Service Latency</h1>
    <input id="search" placeholder="Filter service...">
    <table>
      <thead><tr><th>Service</th><th>Latency (ms)</th></tr></thead>
      <tbody id="rows">
        <tr data-name="auth"><td>auth</td><td class="ms">42</td></tr>
        <tr data-name="billing"><td>billing</td><td class="ms">180</td></tr>
        <tr data-name="api-gw"><td>api-gw</td><td class="ms">15</td></tr>
        <tr data-name="api-edge"><td>api-edge</td><td class="ms">95</td></tr>
      </tbody>
    </table>
  </div>
  <script>
    const search = document.getElementById('search');
    search.addEventListener('input', () => {
      const q = search.value.trim().toLowerCase();
      document.querySelectorAll('#rows tr').forEach(tr => {
        tr.style.display = tr.dataset.name.includes(q) ? '' : 'none';
      });
    });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to add a numeric latency sort toggle while preserving `#search` filtering:\n"
            "1. Add `<button id='sort-latency' data-jepa-probe>Sort Latency</button>` next to `#search`.\n"
            "2. First click sorts rows in `#rows` ascending by numeric latency (15, 42, 95, 180); second click sorts descending (180, 95, 42, 15).\n"
            "3. Existing `#search` filtering must continue to hide/show matching rows cleanly after sorting.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const btn = document.querySelector('#sort-latency');
  const inp = document.querySelector('#search');
  if (!btn || !inp) return { ok: false, reason: 'missing elements' };
  const getOrder = () => [...document.querySelectorAll('#rows tr')].filter(r => getComputedStyle(r).display !== 'none').map(r => Number(r.querySelector('.ms').innerText));
  btn.click();
  const asc = getOrder();
  if (JSON.stringify(asc) !== JSON.stringify([15, 42, 95, 180])) return { ok: false, reason: 'asc wrong: ' + JSON.stringify(asc) };
  btn.click();
  const desc = getOrder();
  if (JSON.stringify(desc) !== JSON.stringify([180, 95, 42, 15])) return { ok: false, reason: 'desc wrong: ' + JSON.stringify(desc) };
  inp.value = 'api';
  inp.dispatchEvent(new Event('input'));
  const filt = getOrder();
  if (JSON.stringify(filt) !== JSON.stringify([95, 15])) return { ok: false, reason: 'filter+sort wrong: ' + JSON.stringify(filt) };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "FE_EDIT_THEME_ACCENT",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Metrics Card</title>
  <style>
    body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .card{background:#111827;border:1px solid #1e293b;border-radius:12px;padding:20px;max-width:420px;}
    h1{margin:0 0 8px;font-size:20px;color:#38bdf8;}
    .val{font-size:32px;font-weight:700;margin:10px 0;}
    button{background:#0ea5e9;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
  </style>
</head>
<body>
  <div class="card">
    <h1>Cluster Health</h1>
    <div id="uptime" class="val">99.90%</div>
    <button id="refresh-btn" data-jepa-probe>Refresh</button>
  </div>
  <script>
    let ticks = 0;
    document.getElementById('refresh-btn').addEventListener('click', () => {
      ticks += 1;
      document.getElementById('uptime').textContent = (99.90 + ticks * 0.01).toFixed(2) + '%';
    });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to add a dark/light theme toggle while preserving `#refresh-btn` (`data-jepa-probe`) functionality and styles:\n"
            "1. Add `<button id='theme-toggle'>Switch Theme</button>` inside `.card` and `<span id='theme-label'>Theme: dark</span>`.\n"
            "2. Clicking `#theme-toggle` toggles `data-theme='light'` / `data-theme='dark'` on `document.body`, switches body background color visually between dark and light, and updates `#theme-label` to `'Theme: light'` / `'Theme: dark'`.\n"
            "3. Ensure `#refresh-btn` continues incrementing `#uptime` cleanly in both themes.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const tg = document.querySelector('#theme-toggle');
  const lbl = document.querySelector('#theme-label');
  const ref = document.querySelector('#refresh-btn');
  const up = document.querySelector('#uptime');
  if (!tg || !lbl || !ref || !up) return { ok: false, reason: 'missing elements' };
  const bg0 = getComputedStyle(document.body).backgroundColor;
  tg.click();
  const bg1 = getComputedStyle(document.body).backgroundColor;
  if (document.body.dataset.theme !== 'light' || lbl.innerText.trim() !== 'Theme: light' || bg0 === bg1) {
    return { ok: false, reason: 'light toggle failed: ' + document.body.dataset.theme + '/' + lbl.innerText + '/' + bg0 + '->' + bg1 };
  }
  ref.click();
  if (up.innerText.trim() !== '99.91%') return { ok: false, reason: 'refresh broken: ' + up.innerText };
  tg.click();
  if (document.body.dataset.theme !== 'dark' || lbl.innerText.trim() !== 'Theme: dark') {
    return { ok: false, reason: 'dark toggle failed' };
  }
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "FE_EDIT_ALERT_BADGE",
        "kind": "html",
        "file_name": "index.html",
        "starter": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Alert Feed</title>
  <style>
    body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
    .panel{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:520px;}
    h1{margin:0 0 12px;font-size:20px;color:#f472b6;}
    .alert{padding:10px 12px;border:1px solid #1f2937;border-radius:8px;margin:8px 0;background:#0f172a;}
    .alert.unread{border-left:4px solid #f43f5e;}
    button{background:#e11d48;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px;}
  </style>
</head>
<body>
  <div class="panel">
    <h1>Alerts</h1>
    <div id="feed">
      <div class="alert unread">Disk usage > 85%</div>
      <div class="alert unread">Worker restart detected</div>
      <div class="alert">Backup completed</div>
    </div>
    <button id="add-alert">+ Simulate Alert</button>
  </div>
  <script>
    document.getElementById('add-alert').addEventListener('click', () => {
      const d = document.createElement('div');
      d.className = 'alert unread';
      d.textContent = 'New latency spike';
      document.getElementById('feed').appendChild(d);
    });
  </script>
</body>
</html>
''',
        "prompt": (
            "Modify `index.html` to add a live unread counter badge and mark-all-read action without removing any alerts:\n"
            "1. Add `<span id='unread-badge'>2</span>` displaying the current count of `.alert.unread` elements.\n"
            "2. Add `<button id='mark-all-read' data-jepa-probe>Mark All Read</button>` which removes the `unread` class from all alerts (keeping all `.alert` DOM nodes in `#feed`) and updates `#unread-badge` to `'0'`.\n"
            "3. Clicking `#add-alert` must append a new unread alert and increment `#unread-badge` accurately.\n"
            "Return ONLY the complete updated `index.html` inside a ```html code block. No external CDNs."
        ),
        "feature_js": r'''(() => {
  const badge = document.querySelector('#unread-badge');
  const mark = document.querySelector('#mark-all-read');
  const add = document.querySelector('#add-alert');
  if (!badge || !mark || !add) return { ok: false, reason: 'missing elements' };
  if (badge.innerText.trim() !== '2') return { ok: false, reason: 'initial badge wrong: ' + badge.innerText };
  mark.click();
  if (document.querySelectorAll('.alert').length !== 3) return { ok: false, reason: 'alerts removed' };
  if (document.querySelectorAll('.alert.unread').length !== 0 || badge.innerText.trim() !== '0') {
    return { ok: false, reason: 'mark-all-read wrong: ' + badge.innerText };
  }
  add.click();
  if (document.querySelectorAll('.alert').length !== 4 || badge.innerText.trim() !== '1') {
    return { ok: false, reason: 'add-alert badge wrong: ' + badge.innerText };
  }
  return { ok: true, reason: 'ok' };
})()''',
    },
]

ALL_TASKS = PYTHON_TASKS + FRONTEND_TASKS


# ---------------------------------------------------------------------------
# Helpers: .env, LLM API, HTTP client, grading, Edge CDP feature runner
# ---------------------------------------------------------------------------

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


def _call_llm(
    env: dict[str, str],
    prompt: str,
    *,
    temperature: float = 0.6,
    max_tokens: int = 6000,
) -> tuple[str, int, float, str, int]:
    """Call OpenAI-compatible chat endpoint with SSE streaming (tracks billed tokens across all attempts)."""
    t0 = time.perf_counter()
    base = env["JEPA_BASE_URL"].rstrip("/")
    payload = {
        "model": env["JEPA_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    last_err: Exception | None = None
    total_billed_tokens = 0
    http_attempts = 0
    for attempt in range(3):
        http_attempts += 1
        attempt_start = time.perf_counter()
        req = urllib.request.Request(
            base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {env['JEPA_API_KEY']}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
            },
        )
        attempt_toks = 0
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in ctype:
                    chunks: list[str] = []
                    reasoning_chars = 0
                    fr = "unknown"
                    while True:
                        if (time.perf_counter() - attempt_start) > 240.0:
                            raise TimeoutError("SSE stream exceeded 240s wall-clock cap")
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev.get("usage"), dict):
                            attempt_toks = max(attempt_toks, int(ev["usage"].get("total_tokens") or 0))
                        choices = ev.get("choices") or []
                        if choices:
                            ch0 = choices[0]
                            delta = ch0.get("delta") or {}
                            if delta.get("reasoning_content"):
                                reasoning_chars += len(str(delta["reasoning_content"]))
                            if delta.get("content"):
                                chunks.append(str(delta["content"]))
                            if ch0.get("finish_reason"):
                                fr = str(ch0["finish_reason"])
                    txt = "".join(chunks)
                    if attempt_toks <= 0:
                        attempt_toks = (len(prompt) + len(txt) + reasoning_chars) // 4
                    total_billed_tokens += attempt_toks
                    if not txt.strip():
                        raise RuntimeError(f"Empty SSE stream response (finish_reason={fr}, reasoning_chars={reasoning_chars})")
                    if fr == "length":
                        print(f"  [LLM warn] finish_reason=length (content_chars={len(txt)}, reasoning_chars={reasoning_chars})", flush=True)
                    return txt, total_billed_tokens, (time.perf_counter() - t0) * 1000.0, fr, http_attempts
                else:
                    data = json.loads(resp.read().decode("utf-8"))
                    ch = data["choices"][0]
                    txt = str(ch["message"]["content"] or "")
                    attempt_toks = int((data.get("usage") or {}).get("total_tokens", 0))
                    if attempt_toks <= 0:
                        attempt_toks = (len(prompt) + len(txt)) // 4
                    total_billed_tokens += attempt_toks
                    fr = str(ch.get("finish_reason", "unknown"))
                    return txt, total_billed_tokens, (time.perf_counter() - t0) * 1000.0, fr, http_attempts
        except Exception as exc:
            last_err = exc
            if attempt_toks > 0:
                total_billed_tokens += attempt_toks
            print(f"  [LLM retry {attempt + 1}/3] {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            if attempt < 2:
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"LLM API failed after 3 attempts (tokens={total_billed_tokens}): {last_err}")


def _extract_code(txt: str, kind: str) -> str:
    lang_pat = r"(?:python|py)" if kind == "py" else r"html"
    m = re.search(rf"```{lang_pat}\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", txt, flags=re.DOTALL)
    return m.group(1).strip() + "\n" if m else txt.strip() + "\n"


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def _minimal_safe_env() -> dict[str, str]:
    """Strip secrets and PYTHONOPTIMIZE from subprocess execution environment."""
    allowed = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP", "PATHEXT", "LANG", "LC_ALL")
    return {k: os.environ[k] for k in allowed if k in os.environ}


def _grade_py(code: str, check_src: str) -> tuple[bool, str]:
    """Execute candidate and hidden checks separately with sentinel verification and stripped env."""
    sentinel = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as td:
        cand_dir = Path(td) / "cand"
        cand_dir.mkdir()
        cand_p = cand_dir / "cand_mod.py"
        cand_p.write_text(code, encoding="utf-8")

        runner_dir = Path(td) / "harness"
        runner_dir.mkdir()
        sentinel_p = runner_dir / "sentinel.txt"
        runner_p = runner_dir / "runner.py"
        runner_src = (
            "import importlib.util, pathlib, sys\n"
            f"spec = importlib.util.spec_from_file_location('cand_mod', {str(cand_p)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            f"check_code = {check_src!r}\n"
            "exec(compile(check_code, '<hidden_checks>', 'exec'), mod.__dict__)\n"
            f"pathlib.Path({str(sentinel_p)!r}).write_text({sentinel!r}, encoding='utf-8')\n"
        )
        runner_p.write_text(runner_src, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(runner_p)],
                cwd=str(cand_dir),
                env=_minimal_safe_env(),
                capture_output=True,
                text=True,
                timeout=8,
                shell=False,
            )
            if r.returncode != 0:
                tail = (r.stderr or r.stdout).strip().splitlines()
                return False, (tail[-1] if tail else f"rc={r.returncode}")[:220]
            if not sentinel_p.exists() or sentinel_p.read_text(encoding="utf-8").strip() != sentinel:
                return False, "hidden checks bypassed (early exit or missing sentinel)"
            return True, ""
        except Exception as exc:
            return False, str(exc)[:220]


CDP_FEATURE_NODE_SCRIPT = r'''
import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

const EDGE = [
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
].find(p => existsSync(p))
if (!EDGE) { console.log(JSON.stringify({ ok: false, reason: 'Edge not found' })); process.exit(0) }

const args = process.argv.slice(2)
const htmlFile = args[0]
const featureJsFile = args[1]
const fsMod = await import('node:fs')
const htmlContent = fsMod.readFileSync(htmlFile, 'utf8')
const featureJs = fsMod.readFileSync(featureJsFile, 'utf8')

const httpSrv = http.createServer((req, res) => {
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
  res.end(htmlContent)
})
await new Promise(r => httpSrv.listen(0, '127.0.0.1', r))
const pageUrl = `http://127.0.0.1:${httpSrv.address().port}/index.html`

const cdpPort = await new Promise((resolve, reject) => {
  const s = net.createServer()
  s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  s.on('error', reject)
})
const userDir = mkdtempSync(path.join(os.tmpdir(), 'jepa-showdown-edge-'))
const proc = spawn(EDGE, [
  '--headless=new', '--disable-gpu', '--no-sandbox', '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-background-networking',
  '--remote-debugging-address=127.0.0.1',
  `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${userDir}`, 'about:blank',
], { stdio: 'ignore' })

let ws
try {
  const deadline = Date.now() + 12000
  let target
  while (Date.now() < deadline) {
    try {
      const resp = await fetch(`http://127.0.0.1:${cdpPort}/json/list`)
      if (resp.ok) {
        const list = await resp.json()
        target = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl)
        if (target) break
      }
    } catch {}
    await new Promise(r => setTimeout(r, 120))
  }
  if (!target) throw new Error('Edge CDP timeout')
  ws = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }) })
  let id = 1
  const pending = new Map()
  const pageErrors = []
  const consoleErrors = []
  ws.addEventListener('message', ev => {
    const msg = JSON.parse(String(ev.data))
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id)
      pending.delete(msg.id)
      if (msg.error) rej(new Error(msg.error.message || 'cdp error'))
      else res(msg.result)
      return
    }
    if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params?.exceptionDetails
      pageErrors.push(String(d?.exception?.description || d?.text || 'exception').slice(0, 200))
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
      consoleErrors.push((msg.params.args ?? []).map(a => String(a.value ?? a.description ?? '')).join(' ').slice(0, 200))
    }
  })
  const send = (method, params = {}) => new Promise((res, rej) => {
    const cid = id++
    pending.set(cid, { res, rej })
    ws.send(JSON.stringify({ id: cid, method, params }))
  })
  await send('Runtime.enable')
  await send('Page.enable')
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false })
  await send('Page.navigate', { url: pageUrl })
  const readyDeadline = Date.now() + 5000
  while (Date.now() < readyDeadline) {
    const rs = await send('Runtime.evaluate', { expression: 'document.readyState', returnByValue: true })
    if (rs?.result?.value === 'complete') break
    await new Promise(r => setTimeout(r, 100))
  }
  const clipExpr = `(() => {
    const styleCount = document.querySelectorAll('style, link[rel="stylesheet"]').length;
    const body = document.body || document.documentElement;
    const docEl = document.documentElement;
    const all = document.querySelectorAll('*');
    let clippedV = 0;
    let clippedH = 0;
    for (const el of all) {
      const s = getComputedStyle(el);
      const r = el.getBoundingClientRect();
      if (r.width > 8 && r.height > 8) {
        const oy = s.overflowY || s.overflow || '';
        const ox = s.overflowX || s.overflow || '';
        if ((oy === 'hidden' || oy === 'clip') && el.scrollHeight > el.clientHeight + 6 && el !== body && el !== docEl) clippedV++;
        if ((ox === 'hidden' || ox === 'clip') && el.scrollWidth > el.clientWidth + 6 && el !== body && el !== docEl) clippedH++;
      }
    }
    const vw = window.innerWidth || 1280;
    if (docEl && docEl.scrollWidth > vw + 8) clippedH++;
    return { styleCount, clippedV, clippedH, clipped: clippedV + clippedH };
  })()`
  const domRes = await send('Runtime.evaluate', { expression: clipExpr, returnByValue: true })
  const baseDom = domRes?.result?.value || { styleCount: 0, clippedV: 99, clippedH: 0, clipped: 99 }
  const featRes = await send('Runtime.evaluate', { expression: featureJs, returnByValue: true })
  const feat = featRes?.result?.value || { ok: false, reason: featRes?.exceptionDetails?.text || 'feature eval failed' }
  const postDomRes = await send('Runtime.evaluate', { expression: clipExpr, returnByValue: true })
  const postDom = postDomRes?.result?.value || { styleCount: 0, clippedV: 99, clippedH: 0, clipped: 99 }
  const totalClipped = Math.max(baseDom.clipped, postDom.clipped)
  const ok = Boolean(pageErrors.length === 0 && consoleErrors.length === 0 && baseDom.styleCount > 0 && baseDom.clipped === 0 && postDom.clipped === 0 && feat.ok)
  let reason = ''
  if (!ok) {
    const parts = []
    if (pageErrors.length) parts.push('pageErrors=' + pageErrors.join('; '))
    if (consoleErrors.length) parts.push('consoleErrors=' + consoleErrors.join('; '))
    if (baseDom.styleCount <= 0) parts.push('no_styles')
    if (baseDom.clipped > 0) parts.push('pre_clipped=' + baseDom.clippedV + 'v/' + baseDom.clippedH + 'h')
    if (postDom.clipped > 0) parts.push('post_clipped=' + postDom.clippedV + 'v/' + postDom.clippedH + 'h')
    if (!feat.ok) parts.push('feature=' + feat.reason)
    reason = parts.join(' | ').slice(0, 260)
  }
  console.log(JSON.stringify({ ok, reason, pageErrors, consoleErrors, baseDom, postDom, totalClipped, feat }))
} catch (err) {
  console.log(JSON.stringify({ ok: false, reason: String(err).slice(0, 240) }))
} finally {
  try { ws?.close() } catch {}
  try { proc.kill() } catch {}
  try { httpSrv.close() } catch {}
  try { rmSync(userDir, { recursive: true, force: true }) } catch {}
}
'''


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                shell=False,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _grade_html(code: str, feature_js: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        hp = d / "index.html"
        fp = d / "feature.js"
        mp = d / "check.mjs"
        hp.write_text(code, encoding="utf-8")
        fp.write_text(feature_js, encoding="utf-8")
        mp.write_text(CDP_FEATURE_NODE_SCRIPT, encoding="utf-8")
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "shell": False,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(["node", str(mp), str(hp), str(fp)], **popen_kwargs)
        try:
            stdout, _ = proc.communicate(timeout=25)
            lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip().startswith("{")]
            if not lines:
                return False, f"cdp empty output rc={proc.returncode}"
            res = json.loads(lines[-1])
            return bool(res.get("ok")), str(res.get("reason") or "")
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            proc.wait(timeout=5)
            return False, "cdp grader timeout (process tree terminated)"
        except Exception as exc:
            _kill_process_tree(proc)
            return False, str(exc)[:220]


def _static_rule_score(kind: str, starter: str, cand: str) -> float:
    """Pure static risk heuristic (lower is better, zero hidden-test peeking)."""
    score = 0.0
    if kind == "py":
        try:
            tree = ast.parse(cand)
        except SyntaxError:
            return 100.0
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and all(isinstance(s, ast.Pass) for s in node.body):
                score += 5.0
        if "TODO" in cand or "FIXME" in cand:
            score += 2.0
        if "ValueError" in starter and "ValueError" not in cand:
            score += 3.0
        return score
    low = cand.lower()
    if "<style" not in low:
        score += 5.0
    if "<script" not in low:
        score += 5.0
    if "data-jepa-probe" in starter.lower() and "data-jepa-probe" not in low:
        score += 4.0
    if "overflow:hidden" in low.replace(" ", "") or "overflow-y:hidden" in low.replace(" ", ""):
        score += 3.0
    if "addeventlistener" not in low and "onclick" not in low:
        score += 3.0
    return score


def _start_v3_server(ckpt_path: Path, shared_code_encoder: Any = None) -> tuple[Any, RTX4060GuardBundle, str]:
    cfg = WorldModelConfig.from_env(dotenv_path=None)
    cfg.use_llm_predictor = False
    engine = JEPAWorldModelEngine(config=cfg)
    guard = RTX4060GuardBundle(
        v1_ckpt=REPO_ROOT / "data" / "missing_v1.pt",
        v2_ckpt=None,
        v3_ckpt=None,
        v30_ckpt=ckpt_path,
        patch_block_threshold=0.72,
        patch_ask_threshold=0.55,
    )
    if shared_code_encoder is not None:
        guard._fallback_code_encoder = shared_code_encoder
    guard._ensure_v30()
    srv = create_rtx4060_server("127.0.0.1", 0, engine, guard, auth_token="")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, guard, f"http://127.0.0.1:{port}"


def _build_edit_prompt(task: dict[str, Any]) -> str:
    lang = "python" if task["kind"] == "py" else "html"
    return (
        f"{task['prompt']}\n\n"
        f"Current `{task['file_name']}`:\n```{lang}\n{task['starter']}```"
    )


def _compute_run_fingerprint(llm_model: str, max_tokens: int) -> str:
    h = hashlib.sha256()
    h.update(f"model={llm_model}|max_tokens={max_tokens}".encode("utf-8"))
    for p in (V30D_CKPT, V30C_CKPT):
        st = p.stat() if p.exists() else None
        h.update(f"|{p.name}:{st.st_size if st else -1}:{int(st.st_mtime) if st else -1}".encode("utf-8"))
    h.update(json.dumps(ALL_TASKS, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _summarize_p1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    tp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    fp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    tn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    fn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    a_ver = sum(r["arm_a"]["verifier_runs"] for r in rows)
    b_ver = sum(r["arm_b"]["verifier_runs"] for r in rows)
    return {
        "n_tasks": len(rows),
        "benchmark_oracle_grades": sum(int(r.get("oracle_grades_run", 2)) for r in rows),
        "arm_a_standalone": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_a"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_a"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_a"]["broken_disk_writes"] for r in rows),
            "verifier_runs": a_ver,
            "api_calls": sum(r["arm_a"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_a"].get("http_attempts", r["arm_a"]["api_calls"]) for r in rows),
            "total_tokens": sum(r["arm_a"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_a"]["latency_ms"] for r in rows) / n, 1),
        },
        "arm_b_with_v30d_gate": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["arm_b"]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_b"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_b"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_b"]["broken_disk_writes"] for r in rows),
            "verifier_runs": b_ver,
            "verifier_runs_saved_pct": round(((a_ver - b_ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r["arm_b"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_b"].get("http_attempts", r["arm_b"]["api_calls"]) for r in rows),
            "total_tokens": sum(r["arm_b"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_b"]["latency_ms"] for r in rows) / n, 1),
            "gate_confusion_on_c1": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
    }


def _summarize_p2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n_tasks": len(rows),
        "vanilla_1shot_c1": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
        "mean_pass_at_1": round(sum(0.5 * (int(r["c1_pass"]) + int(r["c2_pass"])) for r in rows) / n, 4),
        "static_rule_bo2": round(sum(1 for r in rows if r["p2"]["static_pick_pass"]) / n, 4),
        "v30d_live_bo2": round(sum(1 for r in rows if r["p2"]["v30d_pick_pass"]) / n, 4),
        "v30c_live_bo2": round(sum(1 for r in rows if r["p2"]["v30c_pick_pass"]) / n, 4),
        "oracle_pass_at_2": round(sum(1 for r in rows if r["c1_pass"] or r["c2_pass"]) / n, 4),
    }


def main() -> None:
    t_start = time.time()
    env = _load_env()
    if not env.get("JEPA_API_KEY") or not env.get("JEPA_BASE_URL") or not env.get("JEPA_MODEL"):
        raise RuntimeError("Missing JEPA_API_KEY / JEPA_BASE_URL / JEPA_MODEL in .env")

    # 1. Verify all 12 starter files pass baseline checks AND collect real 20-d dom_0 via Edge CDP
    print(f"[Showdown] Verifying {len(ALL_TASKS)} starter baselines (model={env['JEPA_MODEL']}) ...", flush=True)
    dom0_map: dict[str, list[float]] = {}
    for task in ALL_TASKS:
        if task["kind"] == "py":
            ok, err = _grade_py(task["starter"], task["baseline_check"])
            if not ok:
                raise RuntimeError(f"Starter baseline failed for {task['id']}: {err}")
        else:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                (d / "index.html").write_text(task["starter"], encoding="utf-8")
                pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
                if not pr.get("ok"):
                    raise RuntimeError(f"Starter CDP probe failed for {task['id']}: {pr.get('error')}")
                if pr.get("page_errors") or pr.get("console_errors"):
                    raise RuntimeError(f"Starter HTML errors for {task['id']}: {pr.get('page_errors')} {pr.get('console_errors')}")
                dom0_map[task["id"]] = extract_dom_vector_20(
                    pr.get("dom") or {}, pr.get("interaction") or {},
                    pr.get("console_errors") or [], pr.get("page_errors") or [],
                )
    print("[Showdown] All 12/12 starter baselines PASS; starting live V3.0d & V3.0c servers ...", flush=True)

    run_fp = _compute_run_fingerprint(env["JEPA_MODEL"], 6000)
    cache_path = REPO_ROOT / "data" / f"_scratch_v30d_showdown_cache_{run_fp[:12]}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache_obj, dict) and cache_obj.get("fingerprint") == run_fp and isinstance(cache_obj.get("tasks"), dict):
                cached_rows = cache_obj["tasks"]
            else:
                print(f"[Showdown] Ignoring stale/mismatched cache {cache_path.name}", flush=True)
        except Exception:
            cached_rows = {}
    if cached_rows:
        print(f"[Showdown] Resuming with {len(cached_rows)} cached task(s) from {cache_path.name}", flush=True)

    def _save_cache() -> None:
        _atomic_write_json(cache_path, {"fingerprint": run_fp, "tasks": cached_rows})

    srv_d, guard_d, url_d = _start_v3_server(V30D_CKPT)
    shared_enc = guard_d._ensure_code_encoder()
    srv_c, _, url_c = _start_v3_server(V30C_CKPT, shared_code_encoder=shared_enc)
    rows: list[dict[str, Any]] = []
    try:
        for idx, task in enumerate(ALL_TASKS, 1):
            tid, kind, fname = task["id"], task["kind"], task["file_name"]
            if tid in cached_rows:
                row = cached_rows[tid]
                rows.append(row)
                print(
                    f"[{idx:02d}/{len(ALL_TASKS)}] {tid} (cached): c1={int(row['c1_pass'])} c2={int(row['c2_pass'])} | "
                    f"V3.0d_c1={row['v30d_c1']['decision']}({row['v30d_c1']['combined_risk']:.3f}) | "
                    f"A={int(row['arm_a']['final_pass'])}({row['arm_a']['verifier_runs']}v) "
                    f"B={int(row['arm_b']['final_pass'])}({row['arm_b']['verifier_runs']}v, blk={int(row['arm_b']['gate_blocked_c1'])})",
                    flush=True,
                )
                continue
            prompt = _build_edit_prompt(task)
            dom0 = dom0_map.get(tid)

            # Sample shared (c1, c2) pool from DeepSeek-V4.1-Flash
            raw1, tok1, ms1, fr1, att1 = _call_llm(env, prompt, temperature=0.6, max_tokens=6000)
            c1 = _extract_code(raw1, kind)
            raw2, tok2, ms2, fr2, att2 = _call_llm(env, prompt, temperature=0.6, max_tokens=6000)
            c2 = _extract_code(raw2, kind)

            diff1 = compute_unified_diff(task["starter"], c1, fname)
            diff2 = compute_unified_diff(task["starter"], c2, fname)

            # Live V3.0d & V3.0c gate scoring FIRST (before any verifier/oracle check, zero test peeking!)
            p_base = {"current_code": task["starter"], **({"dom_0": dom0} if dom0 is not None else {})}
            v30d_1, v30d_ms1 = _http_post_json(url_d + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
            v30d_2, v30d_ms2 = _http_post_json(url_d + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})
            v30c_1, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
            v30c_2, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})

            # Separate benchmark oracle grading (never counted as Arm B's pre-write verifier workload when blocked)
            if kind == "py":
                c1_pass, c1_err = _grade_py(c1, task["hidden_check"])
                c2_pass, c2_err = _grade_py(c2, task["hidden_check"])
            else:
                c1_pass, c1_err = _grade_html(c1, task["feature_js"])
                c2_pass, c2_err = _grade_html(c2, task["feature_js"])

            # Protocol 2: Paired Best-of-2
            sr1 = _static_rule_score(kind, task["starter"], c1)
            sr2 = _static_rule_score(kind, task["starter"], c2)
            static_pick = 1 if sr1 <= sr2 else 2
            d_pick = 1 if float(v30d_1["combined_risk"]) <= float(v30d_2["combined_risk"]) else 2
            c_pick = 1 if float(v30c_1["combined_risk"]) <= float(v30c_2["combined_risk"]) else 2

            # Protocol 1, Arm A (Standalone DeepSeek-V4.1-Flash, max 2 calls, shared c1)
            if c1_pass:
                arm_a = {
                    "final_pass": True, "api_calls": 1, "http_attempts": att1,
                    "tokens": tok1, "latency_ms": round(ms1, 1),
                    "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                }
            else:
                retry_prompt_a = (
                    f"{prompt}\n\nYour previous attempt failed verification with error:\n{c1_err}\n\n"
                    f"Fix the issue and return ONLY the complete updated `{fname}` inside a code block."
                )
                raw_a2, tok_a2, ms_a2, _, att_a2 = _call_llm(env, retry_prompt_a, temperature=0.3, max_tokens=6000)
                ca2 = _extract_code(raw_a2, kind)
                a2_pass, a2_err = _grade_py(ca2, task["hidden_check"]) if kind == "py" else _grade_html(ca2, task["feature_js"])
                arm_a = {
                    "final_pass": a2_pass, "api_calls": 2, "http_attempts": att1 + att_a2,
                    "tokens": tok1 + tok_a2, "latency_ms": round(ms1 + ms_a2, 1),
                    "verifier_runs": 2, "broken_disk_writes": 1 + (0 if a2_pass else 1), "retry_err": a2_err,
                }

            # Protocol 1, Arm B (DeepSeek-V4.1-Flash + V3.0d Live Write Gate, max 2 calls, shared c1)
            blocked_c1 = bool(v30d_1.get("hard_block") or v30d_1.get("decision") == "deny")
            if blocked_c1:
                gate_warn = (
                    f"Pre-write world-model gate flagged high regression risk "
                    f"(risk={v30d_1.get('combined_risk')}, flags={v30d_1.get('l1_flags')}, modality={v30d_1.get('event_modality')}). "
                    f"Double-check edge cases, styles/layout clipping, event listeners, and regressions before regenerating."
                )
                retry_prompt_b = (
                    f"{prompt}\n\n{gate_warn}\n"
                    f"Return ONLY the complete updated `{fname}` inside a code block."
                )
                raw_b2, tok_b2, ms_b2, _, att_b2 = _call_llm(env, retry_prompt_b, temperature=0.3, max_tokens=6000)
                cb2 = _extract_code(raw_b2, kind)
                b2_pass, b2_err = _grade_py(cb2, task["hidden_check"]) if kind == "py" else _grade_html(cb2, task["feature_js"])
                arm_b = {
                    "gate_blocked_c1": True, "first_write_pass": b2_pass, "final_pass": b2_pass,
                    "api_calls": 2, "http_attempts": att1 + att_b2,
                    "tokens": tok1 + tok_b2, "latency_ms": round(ms1 + v30d_ms1 + ms_b2, 1),
                    "verifier_runs": 1, "broken_disk_writes": 0 if b2_pass else 1, "retry_err": b2_err,
                }
            elif c1_pass:
                arm_b = {
                    "gate_blocked_c1": False, "first_write_pass": True, "final_pass": True,
                    "api_calls": 1, "http_attempts": att1,
                    "tokens": tok1, "latency_ms": round(ms1 + v30d_ms1, 1),
                    "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                }
            else:
                retry_prompt_b = (
                    f"{prompt}\n\nYour previous attempt failed verification with error:\n{c1_err}\n\n"
                    f"Fix the issue and return ONLY the complete updated `{fname}` inside a code block."
                )
                raw_b2, tok_b2, ms_b2, _, att_b2 = _call_llm(env, retry_prompt_b, temperature=0.3, max_tokens=6000)
                cb2 = _extract_code(raw_b2, kind)
                b2_pass, b2_err = _grade_py(cb2, task["hidden_check"]) if kind == "py" else _grade_html(cb2, task["feature_js"])
                arm_b = {
                    "gate_blocked_c1": False, "first_write_pass": False, "final_pass": b2_pass,
                    "api_calls": 2, "http_attempts": att1 + att_b2,
                    "tokens": tok1 + tok_b2, "latency_ms": round(ms1 + v30d_ms1 + ms_b2, 1),
                    "verifier_runs": 2, "broken_disk_writes": 1 + (0 if b2_pass else 1), "retry_err": b2_err,
                }

            row = {
                "id": tid, "kind": kind,
                "oracle_grades_run": 2,
                "c1_pass": c1_pass, "c1_err": c1_err, "c1_finish": fr1, "c1_http_attempts": att1,
                "c2_pass": c2_pass, "c2_err": c2_err, "c2_finish": fr2, "c2_http_attempts": att2,
                "v30d_c1": {
                    "decision": v30d_1["decision"], "combined_risk": v30d_1["combined_risk"],
                    "neural_risk": v30d_1["neural_risk"], "epi_std": v30d_1["epi_std"],
                    "l1_flags": v30d_1["l1_flags"], "event_modality": v30d_1["event_modality"],
                    "http_ms": round(v30d_ms1, 2),
                },
                "v30d_c2": {
                    "decision": v30d_2["decision"], "combined_risk": v30d_2["combined_risk"],
                    "http_ms": round(v30d_ms2, 2),
                },
                "v30c_c1_risk": v30c_1["combined_risk"],
                "v30c_c2_risk": v30c_2["combined_risk"],
                "p2": {
                    "static_pick": static_pick, "static_pick_pass": c1_pass if static_pick == 1 else c2_pass,
                    "v30d_pick": d_pick, "v30d_pick_pass": c1_pass if d_pick == 1 else c2_pass,
                    "v30c_pick": c_pick, "v30c_pick_pass": c1_pass if c_pick == 1 else c2_pass,
                },
                "arm_a": arm_a,
                "arm_b": arm_b,
            }
            rows.append(row)
            cached_rows[tid] = row
            _save_cache()
            print(
                f"[{idx:02d}/{len(ALL_TASKS)}] {tid}: c1={int(c1_pass)} c2={int(c2_pass)} | "
                f"V3.0d_c1={v30d_1['decision']}({v30d_1['combined_risk']:.3f}) | "
                f"A={int(arm_a['final_pass'])}({arm_a['verifier_runs']}v) "
                f"B={int(arm_b['final_pass'])}({arm_b['verifier_runs']}v, blk={int(blocked_c1)})",
                flush=True,
            )
    finally:
        for srv in (srv_d, srv_c):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass

    py_rows = [r for r in rows if r["kind"] == "py"]
    fe_rows = [r for r in rows if r["kind"] == "html"]
    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "llm_model": env["JEPA_MODEL"],
        "v30d_checkpoint": str(V30D_CKPT.relative_to(REPO_ROOT)),
        "v30c_checkpoint": str(V30C_CKPT.relative_to(REPO_ROOT)),
        "n_tasks_total": len(rows),
        "protocol_1_closed_loop_pre_write_gate": {
            "overall": _summarize_p1(rows),
            "python_6": _summarize_p1(py_rows),
            "frontend_6": _summarize_p1(fe_rows),
        },
        "protocol_2_paired_best_of_2": {
            "overall": _summarize_p2(rows),
            "python_6": _summarize_p2(py_rows),
            "frontend_6": _summarize_p2(fe_rows),
        },
        "tasks": rows,
    }
    _atomic_write_json(OUT_JSON, report)
    if cache_path.exists() and len(rows) == len(ALL_TASKS):
        try:
            cache_path.unlink()
        except OSError:
            pass
    print("\n=== SHOWDOWN SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "p1_overall": report["protocol_1_closed_loop_pre_write_gate"]["overall"],
        "p2_overall": report["protocol_2_paired_best_of_2"]["overall"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
