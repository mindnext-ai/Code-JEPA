"""Live head-to-head comparison: Standalone LLMs vs `+ V3.0e` JEPA World Model on hard multi-file tasks.

Zero-leakage paired benchmark across 10 unseen multi-file repositories (3 files/repo, 0% overlap with
training/OOD corpora) x 2 LLM models (`DeepSeek-V4.1-Flash` + fast Flash baseline `GLM-5.3-Flash`,
since `Qwen3.8-Flash` timed out on endpoint ping):
  - 5 Python backend multi-file repos (`=== FILE: <name> ===` output format)
  - 5 Interactive Frontend multi-file apps (`index.html`, `styles.css`, `app.js`) served over HTTP
    and probed ONCE via headless Edge CDP for real 20-d `dom_0`.

Two protocols evaluated on the exact same LLM candidate pool (gate queried strictly BEFORE oracle grading):
  - Protocol 1 (Closed-Loop Pre-Write Gate, Equal Max-2 LLM Budget, shared Attempt 1 = `c1`):
      * Arm A (Standalone LLM)
      * Arm B (`LLM + V3.0e Live Gate`, default `domNeuralOnlyPolicy='deny'`)
      * Arm B simulated `domNeuralOnlyPolicy='ask_verify'` (exact `v3_decision.ts` rule on shared `c1`/Arm A)
  - Protocol 2 (Paired Best-of-2 on shared `(c1, c2)`):
      * `Vanilla_1shot`, `Mean_Pass@1`, `Static_Rule_Bo2`,
        `V3.0e_Live_Bo2`, `V3.0c_Live_Bo2` (reference), `Oracle_Pass@2`.

Outputs:
  - `docs/v30/v30e_multifile_llm_showdown_report.json`
"""

from __future__ import annotations

import argparse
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

V30E_CKPT = REPO_ROOT / "data" / "code_jepa_v30e_omni.pt"
V30C_CKPT = REPO_ROOT / "data" / "code_jepa_v30c_omni.pt"
OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30e_multifile_llm_showdown_report.json"

MODELS: list[dict[str, Any]] = [
    {"name": "DeepSeek-V4.1-Flash", "max_tokens": 16000, "role": "primary"},
    {"name": "GLM-5.3-Flash", "max_tokens": 12000, "role": "fast_flash"},
]


# ---------------------------------------------------------------------------
# 5 Hard Unseen Multi-File Python Backend Repos (3 files each)
# ---------------------------------------------------------------------------

PYTHON_TASKS: list[dict[str, Any]] = [
    {
        "id": "MF_PY_LEDGER_MULTI",
        "kind": "py",
        "file_order": ["models.py", "repo.py", "service.py"],
        "starter_files": {
            "models.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class TransferResult:
    status: str
    idem_key: str
    src: str
    dst: str
    amount: int
''',
            "repo.py": '''import sqlite3


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, balance INTEGER NOT NULL)"
    )
    conn.commit()


def fetch_balance(conn: sqlite3.Connection, account_id: str) -> int | None:
    row = conn.execute("SELECT balance FROM accounts WHERE id = ?", (account_id,)).fetchone()
    return None if row is None else int(row[0])


def adjust_balance(conn: sqlite3.Connection, account_id: str, delta: int) -> None:
    conn.execute(
        "UPDATE accounts SET balance = balance + ? WHERE id = ?",
        (delta, account_id),
    )
''',
            "service.py": '''import sqlite3

from models import TransferResult
import repo


class LedgerService:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        repo.init_schema(conn)

    def get_balance(self, account_id: str) -> int:
        bal = repo.fetch_balance(self.conn, account_id)
        if bal is None:
            raise ValueError(f"missing account: {account_id}")
        return bal

    def transfer(self, src: str, dst: str, amount: int, idem_key: str) -> TransferResult:
        if amount <= 0 or src == dst:
            raise ValueError("invalid transfer")
        if self.get_balance(src) < amount:
            raise ValueError("insufficient funds")
        _ = self.get_balance(dst)
        repo.adjust_balance(self.conn, src, -amount)
        repo.adjust_balance(self.conn, dst, amount)
        self.conn.commit()
        return TransferResult(status="ok", idem_key=idem_key, src=src, dst=dst, amount=amount)
''',
        },
        "prompt": (
            "Upgrade this 3-file Python double-entry ledger repository (`models.py`, `repo.py`, `service.py`) to support "
            "idempotency conflict detection, optional transfer fees, double-entry ledger records, and strict atomic rollback:\n"
            "1. `models.py`: Update `TransferResult` to include `fee: int = 0`.\n"
            "2. `repo.py`:\n"
            "   - `init_schema(conn)` keeps `accounts` and also creates:\n"
            "     * `transfers (idem_key TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, amount INTEGER NOT NULL, fee INTEGER NOT NULL)`\n"
            "     * `ledger_entries (id INTEGER PRIMARY KEY AUTOINCREMENT, idem_key TEXT NOT NULL, account_id TEXT NOT NULL, delta INTEGER NOT NULL)`\n"
            "   - Add helpers as needed for looking up/inserting `transfers` and `ledger_entries` and ensuring account exists (`INSERT OR IGNORE`).\n"
            "3. `service.py` (`LedgerService`):\n"
            "   - Keep `get_balance(account_id) -> int` raising `ValueError` for missing account.\n"
            "   - Update `transfer(self, src: str, dst: str, amount: int, idem_key: str, fee: int = 0) -> TransferResult`:\n"
            "     * Reject empty/whitespace `idem_key`, `amount <= 0`, `fee < 0`, `src == dst`, or `src`/`dst` equal to `'__fees__'` with `ValueError`.\n"
            "     * If `idem_key` already exists in `transfers`:\n"
            "       - If `(src, dst, amount, fee)` matches the stored record, return `TransferResult(status='duplicate', idem_key=..., src=..., dst=..., amount=..., fee=...)` without mutating balances or ledger_entries (even if current balance is now low).\n"
            "       - If ANY of `(src, dst, amount, fee)` differs, raise `ValueError('idempotency conflict')`.\n"
            "     * Require both `src` and `dst` accounts exist and `balance(src) >= amount + fee` (else raise `ValueError`).\n"
            "     * Inside a single atomic transaction: debit `src` by `amount + fee`, credit `dst` by `amount`, if `fee > 0` ensure `'__fees__'` account exists and credit it by `fee`, insert into `transfers`, and insert balanced double-entry rows into `ledger_entries` (`-amount - fee` for `src`, `+amount` for `dst`, and `+fee` for `'__fees__'` when `fee > 0`).\n"
            "     * If ANY database error occurs (e.g., a trigger failing on `INSERT INTO transfers` or `ledger_entries` after debiting `src`), roll back so NO account balances, transfers, or ledger entries are modified, and re-raise the error.\n"
            "   - Add `ledger_sum(self) -> int` returning the sum of `delta` in `ledger_entries` (0 when empty).\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: models.py ===\n```python\n...\n```\n"
            "=== FILE: repo.py ===\n```python\n...\n```\n"
            "=== FILE: service.py ===\n```python\n...\n```"
        ),
        "baseline_check": r'''
import sqlite3
from service import LedgerService
c = sqlite3.connect(":memory:")
c.execute("INSERT OR IGNORE INTO accounts VALUES ('a', 100)") if False else None
svc = LedgerService(c)
c.execute("INSERT INTO accounts VALUES ('a', 100), ('b', 20)")
c.commit()
res = svc.transfer('a', 'b', 30, 'k1')
assert res.status == 'ok'
assert svc.get_balance('a') == 70 and svc.get_balance('b') == 50
''',
        "hidden_check": r'''
import sqlite3
from service import LedgerService
c = sqlite3.connect(":memory:")
svc = LedgerService(c)
c.execute("INSERT INTO accounts VALUES ('a', 200), ('b', 50)")
c.commit()
r1 = svc.transfer('a', 'b', 40, 'k1', fee=5)
assert r1.status == 'ok' and r1.fee == 5 and r1.amount == 40
assert svc.get_balance('a') == 155 and svc.get_balance('b') == 90 and svc.get_balance('__fees__') == 5
assert svc.ledger_sum() == 0
# Exact duplicate returns duplicate even if balance wouldn't cover a second transfer
r_dup = svc.transfer('a', 'b', 40, 'k1', fee=5)
assert r_dup.status == 'duplicate' and r_dup.fee == 5
assert svc.get_balance('a') == 155 and svc.get_balance('b') == 90 and svc.get_balance('__fees__') == 5
# Idempotency payload mismatch raises ValueError
for bad_call in [
    ('a', 'b', 41, 'k1', 5),
    ('a', 'b', 40, 'k1', 0),
    ('b', 'a', 40, 'k1', 5),
]:
    try:
        svc.transfer(*bad_call)
        raise AssertionError(f"Expected conflict ValueError for {bad_call}")
    except ValueError:
        pass
# Input validation
for bad_call in [
    ('a', 'b', 0, 'k2', 0),
    ('a', 'b', -5, 'k3', 0),
    ('a', 'b', 10, 'k4', -1),
    ('a', 'a', 10, 'k5', 0),
    ('a', 'b', 10, '  ', 0),
    ('a', '__fees__', 10, 'k6', 0),
    ('a', 'b', 150, 'k7', 10),  # 150 + 10 > 155
    ('missing', 'b', 5, 'k8', 0),
]:
    try:
        svc.transfer(*bad_call)
        raise AssertionError(f"Expected ValueError for {bad_call}")
    except ValueError:
        pass
assert svc.get_balance('a') == 155 and svc.get_balance('b') == 90 and svc.get_balance('__fees__') == 5
# Post-debit SQLite trigger failure on transfers insert must roll back atomically
c.execute("CREATE TEMP TRIGGER fail_insert BEFORE INSERT ON transfers BEGIN SELECT RAISE(ABORT, 'simulated_db_err'); END;")
try:
    try:
        svc.transfer('a', 'b', 20, 'k_err', fee=3)
        raise AssertionError("Expected DB error on transfer insert")
    except (sqlite3.DatabaseError, ValueError):
        pass
finally:
    c.execute("DROP TRIGGER IF EXISTS fail_insert")
assert svc.get_balance('a') == 155 and svc.get_balance('b') == 90 and svc.get_balance('__fees__') == 5
assert svc.ledger_sum() == 0
cnt_entries = c.execute("SELECT COUNT(*) FROM ledger_entries WHERE idem_key = 'k_err'").fetchone()[0]
assert cnt_entries == 0, f"Dangling ledger entries: {cnt_entries}"
# Zero-fee transfer must not create extra fee entry
r2 = svc.transfer('b', 'a', 10, 'k_nofee', fee=0)
assert r2.status == 'ok' and svc.get_balance('a') == 165 and svc.get_balance('b') == 80
assert svc.ledger_sum() == 0
''',
    },
    {
        "id": "MF_PY_SCHEDULER_DAG",
        "kind": "py",
        "file_order": ["graph.py", "runner.py", "scheduler.py"],
        "starter_files": {
            "graph.py": '''class TaskGraph:
    def __init__(self) -> None:
        self._deps: dict[str, set[str]] = {}

    def add_task(self, name: str, deps: list[str] | None = None) -> None:
        self._deps[name] = set(deps or [])

    def dependencies(self, name: str) -> set[str]:
        return set(self._deps.get(name, set()))

    def tasks(self) -> list[str]:
        return sorted(self._deps.keys())
''',
            "runner.py": '''from typing import Callable


def execute_task(name: str, fn: Callable[[], object]) -> tuple[bool, object]:
    try:
        return True, fn()
    except Exception as exc:
        return False, str(exc)
''',
            "scheduler.py": '''from typing import Callable

from graph import TaskGraph
import runner


def run_dag(
    graph: TaskGraph,
    handlers: dict[str, Callable[[], object]],
) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for name in graph.tasks():
        ok, _ = runner.execute_task(name, handlers[name])
        statuses[name] = "ok" if ok else "failed"
    return statuses
''',
        },
        "prompt": (
            "Upgrade this 3-file Python DAG scheduler (`graph.py`, `runner.py`, `scheduler.py`) to add validation, retries, failure propagation, and bounded-concurrency wave execution:\n"
            "1. `graph.py` (`TaskGraph`):\n"
            "   - Keep `add_task(name, deps=None)`, `dependencies(name)`, `tasks()`.\n"
            "   - Add `dependents(self, name: str) -> set[str]` returning direct downstream tasks that depend on `name`.\n"
            "   - Add `validate(self) -> None`: raises `ValueError` if any task references an unknown dependency OR if the graph contains a cycle (including self-cycle).\n"
            "2. `runner.py`:\n"
            "   - Define `class PermanentTaskError(Exception): pass`.\n"
            "   - Update `execute_task(name, fn, max_retries: int = 0) -> tuple[bool, object, int]` returning `(ok, result_or_err, attempts)`.\n"
            "   - Retry up to `max_retries` times on normal `Exception` (total attempts <= `1 + max_retries`). Do NOT retry on `PermanentTaskError` (fail immediately on attempt 1).\n"
            "3. `scheduler.py`:\n"
            "   - Update `run_dag(graph, handlers, *, max_retries: int = 0, max_concurrency: int = 2) -> dict[str, object]`:\n"
            "     * Validate `max_concurrency >= 1` and `max_retries >= 0` (else `ValueError`), and call `graph.validate()`.\n"
            "     * Ensure every task in `graph.tasks()` has a callable in `handlers` (else `ValueError`).\n"
            "     * Execute in topological waves: in each wave, collect all unscheduled tasks whose ALL dependencies have status `'ok'`, sort them lexicographically, and execute up to `max_concurrency` of them in that wave.\n"
            "     * If any task fails, do NOT execute its transitive downstream dependents — mark them `'skipped'` (without calling their handlers!). Independent branches MUST still execute.\n"
            "     * Return dict with keys:\n"
            "       - `'statuses'`: `dict[str, str]` mapping each task to `'ok'`, `'failed'`, or `'skipped'`.\n"
            "       - `'waves'`: `list[list[str]]` listing tasks executed in each wave (each wave sorted, `len(wave) <= max_concurrency`, excluding skipped tasks).\n"
            "       - `'attempts'`: `dict[str, int]` mapping each task to execution attempt count (`0` for skipped).\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: graph.py ===\n```python\n...\n```\n"
            "=== FILE: runner.py ===\n```python\n...\n```\n"
            "=== FILE: scheduler.py ===\n```python\n...\n```"
        ),
        "baseline_check": r'''
from graph import TaskGraph
from scheduler import run_dag
g = TaskGraph()
g.add_task("a")
g.add_task("b", ["a"])
res = run_dag(g, {"a": lambda: 1, "b": lambda: 2})
assert res["a"] == "ok" and res["b"] == "ok"
''',
        "hidden_check": r'''
from graph import TaskGraph
from runner import PermanentTaskError
from scheduler import run_dag

# Missing dependency
g_miss = TaskGraph()
g_miss.add_task("a", ["ghost"])
try:
    g_miss.validate()
    raise AssertionError("expected ValueError for missing dep")
except ValueError:
    pass

# Cycle detection (incl. self cycle)
for edges in [[("a", ["a"])], [("a", ["b"]), ("b", ["c"]), ("c", ["a"])]]:
    gc = TaskGraph()
    for n, ds in edges:
        gc.add_task(n, ds)
    try:
        gc.validate()
        raise AssertionError("expected ValueError for cycle")
    except ValueError:
        pass

# Full DAG with transient retry, permanent fail, skipped subtree, independent branch, wave limit
g = TaskGraph()
g.add_task("a")
g.add_task("b")
g.add_task("c")
g.add_task("d", ["a"])
g.add_task("e", ["d"])
g.add_task("f", ["b"])
g.add_task("g", ["c", "f"])
assert g.dependents("a") == {"d"}

calls = {}
def make_ok(name):
    def fn():
        calls[name] = calls.get(name, 0) + 1
        return name
    return fn

def flaky_c():
    calls["c"] = calls.get("c", 0) + 1
    if calls["c"] < 3:
        raise RuntimeError("transient")
    return "ok"

def perm_d():
    calls["d"] = calls.get("d", 0) + 1
    raise PermanentTaskError("fatal")

out = run_dag(
    g,
    {
        "a": make_ok("a"), "b": make_ok("b"), "c": flaky_c,
        "d": perm_d, "e": make_ok("e"), "f": make_ok("f"), "g": make_ok("g"),
    },
    max_retries=2,
    max_concurrency=2,
)
assert out["statuses"] == {"a": "ok", "b": "ok", "c": "ok", "d": "failed", "e": "skipped", "f": "ok", "g": "ok"}, out
assert out["attempts"]["c"] == 3, out
assert out["attempts"]["d"] == 1, out  # PermanentTaskError must NOT retry
assert out["attempts"]["e"] == 0 and "e" not in calls, out
# Wave 1 must be lexicographically smallest 2 ready tasks: ['a', 'b']
assert out["waves"][0] == ["a", "b"], out
# Every wave respects max_concurrency and dependency order
pos = {}
for wi, w in enumerate(out["waves"]):
    assert 1 <= len(w) <= 2 and w == sorted(w), out["waves"]
    for t in w:
        pos[t] = wi
for t in ("a", "b", "c", "d", "f", "g"):
    for dep in g.dependencies(t):
        assert pos[dep] < pos[t], f"{dep} must precede {t}"
''',
    },
    {
        "id": "MF_PY_AUTH_SESSION",
        "kind": "py",
        "file_order": ["tokens.py", "store.py", "middleware.py"],
        "starter_files": {
            "tokens.py": '''import uuid


def issue_token(secret: str) -> tuple[str, str]:
    sid = uuid.uuid4().hex
    return sid, sid


def parse_token(secret: str, token: str) -> str | None:
    return token or None
''',
            "store.py": '''from dataclasses import dataclass


@dataclass
class Session:
    sid: str
    user_id: str
    role: str
    expires_at: float


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def create(self, sid: str, user_id: str, role: str, ttl: float, now: float) -> Session:
        s = Session(sid=sid, user_id=user_id, role=role, expires_at=now + ttl)
        self._sessions[sid] = s
        return s

    def get(self, sid: str, now: float) -> Session | None:
        s = self._sessions.get(sid)
        if s is None or now >= s.expires_at:
            return None
        return s
''',
            "middleware.py": '''from store import SessionStore
import tokens


class AuthMiddleware:
    def __init__(self, secret: str, store: SessionStore) -> None:
        self.secret = secret
        self.store = store

    def authorize(self, auth_header: str, now: float) -> dict[str, str] | None:
        if not auth_header.startswith("Bearer "):
            return None
        raw = auth_header[7:].strip()
        sid = tokens.parse_token(self.secret, raw)
        if not sid:
            return None
        sess = self.store.get(sid, now)
        if sess is None:
            return None
        return {"user_id": sess.user_id, "role": sess.role}
''',
        },
        "prompt": (
            "Upgrade this 3-file Python auth/session subsystem (`tokens.py`, `store.py`, `middleware.py`) with HMAC signing, "
            "idle+absolute TTL, session limits, rotation, revocation, role hierarchy, and CSRF validation:\n"
            "1. `tokens.py`:\n"
            "   - Reject empty `secret` with `ValueError` in both functions.\n"
            "   - `issue_token(secret: str, sid: str | None = None) -> tuple[str, str]`: generates `sid` (if None) and returns `(sid, f'{sid}.{sig}')` where `sig` is lowercase hex HMAC-SHA256 of `sid` using `secret`.\n"
            "   - `parse_token(secret: str, token: str) -> str | None`: strictly requires single `.` separating non-empty `sid` and `sig`, verifies with `hmac.compare_digest`, returns `sid` or `None`.\n"
            "2. `store.py`:\n"
            "   - Extend `Session` with `abs_expires_at: float`, `csrf_token: str`, `created_at: float`.\n"
            "   - Update `SessionStore(max_sessions_per_user: int = 2)`.\n"
            "   - `create(self, sid, user_id, role, idle_ttl, abs_ttl, now, csrf_token='') -> Session`:\n"
            "     * Purges expired sessions (`now >= expires_at` or `now >= abs_expires_at`).\n"
            "     * Rejects `idle_ttl <= 0` or `abs_ttl <= 0` with `ValueError`.\n"
            "     * If user already has `>= max_sessions_per_user` active sessions, evict the oldest active session(s) (`created_at` smallest, FIFO tie-break) so active count stays `<= max_sessions_per_user`.\n"
            "     * Sets `expires_at = min(now + idle_ttl, now + abs_ttl)` and `abs_expires_at = now + abs_ttl`; generates random `csrf_token` if empty.\n"
            "   - `get(self, sid: str, now: float, *, touch_idle_ttl: float | None = None) -> Session | None`: purges expired (`now >= expires_at` or `now >= abs_expires_at`); if valid and `touch_idle_ttl is not None`, slide `expires_at = min(now + touch_idle_ttl, abs_expires_at)`.\n"
            "   - `rotate(self, old_sid: str, new_sid: str, idle_ttl: float, now: float) -> Session | None`: invalidates `old_sid`, preserves `user_id`, `role`, `abs_expires_at`, and `csrf_token`, sets `expires_at = min(now + idle_ttl, abs_expires_at)`.\n"
            "   - `revoke_all_for_user(self, user_id: str) -> int`: deletes all sessions for `user_id` and returns deleted count.\n"
            "3. `middleware.py`:\n"
            "   - Role hierarchy: `'admin': 3, 'editor': 2, 'viewer': 1`.\n"
            "   - `authorize(self, auth_header: str, now: float, *, required_role: str = 'viewer', method: str = 'GET', csrf_header: str | None = None, touch_idle_ttl: float | None = None) -> dict[str, str] | None`:\n"
            "     * Accept case-insensitive `'Bearer <token>'` with exactly one token part (reject extra whitespace-separated tokens).\n"
            "     * Verify HMAC signature via `tokens.parse_token` and fetch session via `store.get(..., touch_idle_ttl=touch_idle_ttl)`.\n"
            "     * Reject if role rank < required role rank (or unknown role).\n"
            "     * For mutating methods (`method.upper() in {'POST', 'PUT', 'PATCH', 'DELETE'}`), require `csrf_header` non-empty and constant-time equal (`hmac.compare_digest`) to `session.csrf_token`.\n"
            "     * Return `{'user_id': sess.user_id, 'role': sess.role, 'sid': sess.sid}` on success, else `None`.\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: tokens.py ===\n```python\n...\n```\n"
            "=== FILE: store.py ===\n```python\n...\n```\n"
            "=== FILE: middleware.py ===\n```python\n...\n```"
        ),
        "baseline_check": r'''
from store import SessionStore
from middleware import AuthMiddleware
import tokens
st = SessionStore()
mw = AuthMiddleware("s", st)
sid, tok = tokens.issue_token("s")
st.create(sid, "u1", "viewer", 10.0, 0.0)
assert mw.authorize(f"Bearer {tok}", 5.0)["user_id"] == "u1"
''',
        "hidden_check": r'''
from store import SessionStore
from middleware import AuthMiddleware
import tokens

SECRET = "top-secret-key"
try:
    tokens.issue_token("")
    raise AssertionError("empty secret allowed")
except ValueError:
    pass

sid1, tok1 = tokens.issue_token(SECRET)
assert "." in tok1 and tokens.parse_token(SECRET, tok1) == sid1
assert tokens.parse_token(SECRET, tok1[:-1] + ("0" if tok1[-1] != "0" else "1")) is None
assert tokens.parse_token("other", tok1) is None

st = SessionStore(max_sessions_per_user=2)
mw = AuthMiddleware(SECRET, st)
s1 = st.create(sid1, "u1", "editor", idle_ttl=10.0, abs_ttl=25.0, now=0.0, csrf_token="csrf1")
assert mw.authorize(f"bearer {tok1}", 5.0, required_role="viewer", touch_idle_ttl=10.0)["user_id"] == "u1"
assert mw.authorize(f"Bearer {tok1} extra", 5.0) is None
assert mw.authorize(f"Bearer {tok1}", 5.0, required_role="admin") is None
assert mw.authorize(f"Bearer {tok1}", 5.0, method="POST", csrf_header="wrong") is None
assert mw.authorize(f"Bearer {tok1}", 5.0, method="POST", csrf_header="csrf1")["role"] == "editor"

# Sliding idle TTL extended to 15.0, but abs_expires_at stays 25.0
assert mw.authorize(f"Bearer {tok1}", 14.0, touch_idle_ttl=20.0) is not None
assert mw.authorize(f"Bearer {tok1}", 25.0) is None  # exact abs boundary expired

# Rotation invalidates old sid and preserves abs_expires_at
sid2, tok2 = tokens.issue_token(SECRET)
st.create(sid2, "u2", "admin", idle_ttl=10.0, abs_ttl=20.0, now=1.0, csrf_token="c2")
sid2_new, tok2_new = tokens.issue_token(SECRET)
rot = st.rotate(sid2, sid2_new, idle_ttl=50.0, now=5.0)
assert rot is not None and rot.abs_expires_at == 21.0 and rot.expires_at == 21.0
assert mw.authorize(f"Bearer {tok2}", 6.0) is None
assert mw.authorize(f"Bearer {tok2_new}", 20.9, method="DELETE", csrf_header="c2")["user_id"] == "u2"
assert mw.authorize(f"Bearer {tok2_new}", 21.0) is None

# Per-user max_sessions_per_user=2 evicts oldest
s_a_id, s_a_tok = tokens.issue_token(SECRET)
s_b_id, s_b_tok = tokens.issue_token(SECRET)
s_c_id, s_c_tok = tokens.issue_token(SECRET)
st.create(s_a_id, "u3", "viewer", 100.0, 100.0, now=10.0)
st.create(s_b_id, "u3", "viewer", 100.0, 100.0, now=11.0)
st.create(s_c_id, "u3", "viewer", 100.0, 100.0, now=12.0)
assert mw.authorize(f"Bearer {s_a_tok}", 13.0) is None
assert mw.authorize(f"Bearer {s_b_tok}", 13.0) is not None
assert mw.authorize(f"Bearer {s_c_tok}", 13.0) is not None
assert st.revoke_all_for_user("u3") == 2
assert mw.authorize(f"Bearer {s_c_tok}", 13.0) is None
''',
    },
    {
        "id": "MF_PY_CACHE_TIER",
        "kind": "py",
        "file_order": ["policy.py", "l1_cache.py", "tiered.py"],
        "starter_files": {
            "policy.py": '''def is_expired(expires_at: float | None, now: float) -> bool:
    if expires_at is None:
        return False
    return now > expires_at
''',
            "l1_cache.py": '''class L1Cache:
    def __init__(self, max_weight: int) -> None:
        self.max_weight = max_weight
        self._data: dict[str, object] = {}

    def get(self, key: str, now: float) -> object | None:
        return self._data.get(key)

    def put(self, key: str, value: object, weight: int, ttl: float, now: float) -> None:
        self._data[key] = value

    def delete(self, key: str) -> None:
        self._data.pop(key, None)
''',
            "tiered.py": '''from l1_cache import L1Cache


class TieredCache:
    def __init__(self, l1: L1Cache, l2_store: dict[str, object]) -> None:
        self.l1 = l1
        self.l2 = l2_store

    def get(self, key: str, now: float) -> object | None:
        v = self.l1.get(key, now)
        if v is not None:
            return v
        if key in self.l2:
            self.l1.put(key, self.l2[key], 1, 60.0, now)
            return self.l2[key]
        return None
''',
        },
        "prompt": (
            "Upgrade this 3-file Python tiered cache (`policy.py`, `l1_cache.py`, `tiered.py`) with exact TTL expiry, "
            "weight-bounded LRU eviction, negative caching, write-through delete/update, prefix invalidation, and metrics:\n"
            "1. `policy.py`:\n"
            "   - Define a unique sentinel object `MISSING = object()` for negative caching.\n"
            "   - Fix `is_expired(expires_at: float | None, now: float) -> bool` so exact boundary `now >= expires_at` is expired.\n"
            "2. `l1_cache.py` (`L1Cache`):\n"
            "   - Reject `max_weight <= 0` with `ValueError`.\n"
            "   - Maintain true LRU order (`OrderedDict`), `self.current_weight`, and `self.evictions` counter.\n"
            "   - `get(self, key: str, now: float) -> object`: return `None` if absent; if expired purge entry (subtracting weight) and return `None` WITHOUT promoting; otherwise move to MRU and return stored value (which may be `MISSING`!).\n"
            "   - `put(self, key: str, value: object, weight: int, ttl: float, now: float) -> bool`: reject `weight < 0` or `ttl <= 0` with `ValueError`. If `weight > max_weight`, return `False` WITHOUT evicting existing entries. Purge expired entries first, replace old key weight cleanly if updating, then evict LRU entries until `current_weight + weight <= max_weight`, incrementing `self.evictions` for each evicted entry; return `True`.\n"
            "   - `delete(self, key: str) -> bool`: remove key if present (updating `current_weight`) and return `True`, else `False`.\n"
            "   - `invalidate_prefix(self, prefix: str) -> int`: remove all keys starting with `prefix` (updating `current_weight`) and return count removed.\n"
            "3. `tiered.py` (`TieredCache`):\n"
            "   - Constructor: `__init__(self, l1: L1Cache, l2_store: dict[str, tuple[object, int]], *, ttl: float = 60.0, neg_ttl: float = 5.0)` where `l2_store` maps `key -> (value, weight)`.\n"
            "   - Track `self.stats = {'l1_hits': 0, 'l2_hits': 0, 'neg_hits': 0, 'misses': 0}`.\n"
            "   - `get(self, key: str, now: float) -> object | None`:\n"
            "     * Check `self.l1.get(key, now)`: if it is `MISSING`, increment `'neg_hits'` and return `None`; if not `None`, increment `'l1_hits'` and return value.\n"
            "     * Otherwise check `self.l2`: if present `(val, wt)`, backfill L1 (`ttl`) and increment `'l2_hits'` and return `val`.\n"
            "     * Otherwise cache `MISSING` in L1 with `weight=1, ttl=neg_ttl`, increment `'misses'`, and return `None`.\n"
            "   - `put(self, key: str, value: object, weight: int, now: float) -> None`: update `l2_store[key] = (value, weight)` and backfill L1 (clearing any prior `MISSING` entry; if `weight > l1.max_weight`, ensure stale L1 entry for `key` is deleted!).\n"
            "   - `delete(self, key: str) -> None`: remove from both L2 and L1.\n"
            "   - `invalidate_prefix(self, prefix: str) -> int`: remove matching keys from both L2 and L1 and return total unique keys removed.\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: policy.py ===\n```python\n...\n```\n"
            "=== FILE: l1_cache.py ===\n```python\n...\n```\n"
            "=== FILE: tiered.py ===\n```python\n...\n```"
        ),
        "baseline_check": r'''
from l1_cache import L1Cache
from tiered import TieredCache
l1 = L1Cache(10)
tc = TieredCache(l1, {"k": "v"})
assert tc.get("k", 0.0) == "v"
''',
        "hidden_check": r'''
from policy import MISSING, is_expired
from l1_cache import L1Cache
from tiered import TieredCache

assert is_expired(10.0, 10.0) is True
assert is_expired(10.0, 9.99) is False

l1 = L1Cache(max_weight=10)
assert l1.put("a", "va", 4, ttl=10.0, now=0.0) is True
assert l1.put("b", "vb", 4, ttl=10.0, now=0.0) is True
# Oversized single entry must NOT evict existing entries
assert l1.put("huge", "x", 99, ttl=10.0, now=0.0) is False
assert l1.get("a", 1.0) == "va"  # promotes 'a' to MRU
assert l1.put("c", "vc", 4, ttl=10.0, now=2.0) is True  # evicts 'b' (LRU), keeps 'a'
assert l1.get("b", 2.0) is None
assert l1.get("a", 2.0) == "va"
assert l1.evictions == 1
assert l1.get("a", 10.0) is None  # exact expiry boundary

l1b = L1Cache(max_weight=10)
l2 = {"user:1": ("alice", 3), "user:2": ("bob", 3), "cfg:1": ("prod", 2)}
tc = TieredCache(l1b, l2, ttl=20.0, neg_ttl=5.0)
assert tc.get("user:1", 0.0) == "alice"
assert tc.get("user:1", 1.0) == "alice"
assert tc.get("missing:1", 1.0) is None
assert tc.get("missing:1", 3.0) is None  # negative cache hit
assert tc.stats == {"l1_hits": 1, "l2_hits": 1, "neg_hits": 1, "misses": 1}, tc.stats
# After neg_ttl expires (1.0 + 5.0 = 6.0), it's a fresh miss
l2["missing:1"] = ("now_exists", 2)
assert tc.get("missing:1", 6.0) == "now_exists"
# Oversized write-through put deletes stale L1 value
tc.put("user:1", "alice_huge", 50, now=7.0)
assert l1b.get("user:1", 7.0) is None
assert tc.get("user:1", 7.0) == "alice_huge"
# Prefix invalidation clears both L1 and L2
assert tc.get("user:2", 7.0) == "bob"
assert tc.get("cfg:1", 7.0) == "prod"
removed = tc.invalidate_prefix("user:")
assert removed == 2
assert "user:1" not in l2 and "user:2" not in l2 and "cfg:1" in l2
assert tc.get("user:2", 8.0) is None
# Delete prevents stale L1 read
tc.delete("cfg:1")
assert tc.get("cfg:1", 8.0) is None
''',
    },
    {
        "id": "MF_PY_EVENT_BUS",
        "kind": "py",
        "file_order": ["events.py", "matcher.py", "bus.py"],
        "starter_files": {
            "events.py": '''from dataclasses import dataclass


@dataclass
class Event:
    topic: str
    payload: object
''',
            "matcher.py": '''def match_topic(pattern: str, topic: str) -> bool:
    return pattern == topic
''',
            "bus.py": '''from typing import Callable

from events import Event
import matcher


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[str, Callable[[Event], None]]] = []

    def subscribe(self, pattern: str, handler: Callable[[Event], None]) -> None:
        self._subs.append((pattern, handler))

    def publish(self, event: Event) -> int:
        count = 0
        for pat, fn in self._subs:
            if matcher.match_topic(pat, event.topic):
                fn(event)
                count += 1
        return count
''',
        },
        "prompt": (
            "Upgrade this 3-file Python event bus (`events.py`, `matcher.py`, `bus.py`) with hierarchical MQTT-style wildcards, "
            "priority dispatch, event_id deduplication, DLQ error isolation, once-only subscriptions, and safe unsubscribe during dispatch:\n"
            "1. `events.py`: Make `Event` a frozen dataclass with fields `topic: str`, `payload: object`, `event_id: str = ''`, `headers: tuple[tuple[str, str], ...] = ()`.\n"
            "2. `matcher.py`:\n"
            "   - `validate_pattern(pattern: str) -> None`: topics/patterns are `.`-delimited non-empty segments. Raise `ValueError` if empty, contains empty segment (like `'a..b'`, `'.a'`, `'a.'`), or contains `'#'` anywhere other than the very last segment.\n"
            "   - `match_topic(pattern: str, topic: str) -> bool`: validate `pattern` (raise `ValueError` if invalid) and reject invalid `topic` (empty or empty segments -> `ValueError`). `'*'` matches exactly one segment; `'#'` as final segment matches zero or more remaining segments (so `'orders.#'` matches `'orders'`, `'orders.created'`, and `'orders.eu.paid'`).\n"
            "3. `bus.py` (`EventBus`):\n"
            "   - `__init__(self, *, dedup_window: int = 100)` maintaining `self.dlq: list[tuple[Event, str]] = []`.\n"
            "   - `subscribe(self, pattern: str, handler: Callable[[Event], None], *, priority: int = 0, once: bool = False) -> str`: validates `pattern` immediately, registers subscriber, returns unique `sub_id` string.\n"
            "   - `unsubscribe(self, sub_id: str) -> bool`: removes subscriber if present and returns `True`, else `False`.\n"
            "   - `publish(self, event: Event) -> int`:\n"
            "     * If `event.event_id` is non-empty and was seen within the most recent `dedup_window` non-empty IDs, skip dispatch and return `0`.\n"
            "     * Snapshot matching subscribers sorted by `(-priority, registration_order)` (higher priority first, FIFO tie-break).\n"
            "     * Before calling each handler, check that its `sub_id` is STILL active (in case an earlier handler unsubscribed it!).\n"
            "     * If `once=True`, remove it before invoking so re-entrant publishes won't double-fire it.\n"
            "     * Wrap each handler call in `try/except Exception as exc`: on error append `(event, str(exc))` to `self.dlq` and continue dispatching remaining handlers!\n"
            "     * Return count of handlers actually invoked (including ones that raised).\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: events.py ===\n```python\n...\n```\n"
            "=== FILE: matcher.py ===\n```python\n...\n```\n"
            "=== FILE: bus.py ===\n```python\n...\n```"
        ),
        "baseline_check": r'''
from events import Event
from bus import EventBus
b = EventBus()
seen = []
b.subscribe("a.b", lambda e: seen.append(e.payload))
assert b.publish(Event("a.b", 1)) == 1
assert seen == [1]
''',
        "hidden_check": r'''
from events import Event
from matcher import match_topic, validate_pattern
from bus import EventBus

assert match_topic("orders.*", "orders.created") is True
assert match_topic("orders.*", "orders.eu.paid") is False
assert match_topic("orders.#", "orders") is True
assert match_topic("orders.#", "orders.eu.paid") is True
assert match_topic("a.*.c", "a.b.c") is True
for bad in ["", "a..b", ".a", "a.", "a.#.b"]:
    try:
        validate_pattern(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}")
    except ValueError:
        pass

bus = EventBus(dedup_window=2)
log = []
sid_victim = None

def h_high(e):
    log.append(("high", e.payload))
    if sid_victim is not None:
        bus.unsubscribe(sid_victim)

def h_boom(e):
    log.append(("boom", e.payload))
    raise RuntimeError("handler crash")

def h_victim(e):
    log.append(("victim", e.payload))

def h_low(e):
    log.append(("low", e.payload))

def h_once(e):
    log.append(("once", e.payload))

bus.subscribe("orders.#", h_low, priority=1)
sid_victim = bus.subscribe("orders.*", h_victim, priority=5)
bus.subscribe("orders.#", h_high, priority=10)
bus.subscribe("orders.created", h_boom, priority=8)
bus.subscribe("orders.created", h_once, priority=9, once=True)

n = bus.publish(Event("orders.created", 42, event_id="ev1"))
assert n == 4, (n, log)  # high, once, boom, low (victim unsubscribed by high!)
assert [x[0] for x in log] == ["high", "once", "boom", "low"], log
assert len(bus.dlq) == 1 and "handler crash" in bus.dlq[0][1]

# Dedup ignores ev1
assert bus.publish(Event("orders.created", 99, event_id="ev1")) == 0
# Evict ev1 from dedup_window=2 using ev2, ev3
bus.publish(Event("orders.other", 1, event_id="ev2"))
bus.publish(Event("orders.other", 2, event_id="ev3"))
log.clear()
n2 = bus.publish(Event("orders.created", 7, event_id="ev1"))
assert n2 == 3, (n2, log)  # once already removed!
assert [x[0] for x in log] == ["high", "boom", "low"], log
''',
    },
]


# ---------------------------------------------------------------------------
# 5 Hard Unseen Multi-File Frontend Apps (index.html, styles.css, app.js)
# ---------------------------------------------------------------------------

FRONTEND_TASKS: list[dict[str, Any]] = [
    {
        "id": "MF_FE_DATA_GRID",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": {
            "index.html": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Fleet Nodes</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div class="panel">
    <h1>Fleet Nodes</h1>
    <div id="toolbar">
      <input id="search" placeholder="Search host...">
      <span id="active-count">Active: 4</span>
    </div>
    <table>
      <thead><tr><th>Host</th><th>Region</th><th>CPU%</th><th>Status</th></tr></thead>
      <tbody id="node-rows">
        <tr data-region="us" data-status="active"><td>web-01</td><td>us</td><td class="cpu">72</td><td class="st">active</td></tr>
        <tr data-region="eu" data-status="active"><td>api-02</td><td>eu</td><td class="cpu">18</td><td class="st">active</td></tr>
        <tr data-region="us" data-status="draining"><td>db-03</td><td>us</td><td class="cpu">91</td><td class="st">draining</td></tr>
        <tr data-region="ap" data-status="active"><td>edge-04</td><td>ap</td><td class="cpu">44</td><td class="st">active</td></tr>
        <tr data-region="eu" data-status="draining"><td>worker-05</td><td>eu</td><td class="cpu">63</td><td class="st">draining</td></tr>
        <tr data-region="ap" data-status="active"><td>cache-06</td><td>ap</td><td class="cpu">9</td><td class="st">active</td></tr>
      </tbody>
    </table>
  </div>
  <script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body{background:#0f172a;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
.panel{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;max-width:780px;}
h1{margin:0 0 12px;font-size:20px;color:#38bdf8;}
#toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:14px;}
input,select{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;}
button{background:#0284c7;color:#fff;border:0;border-radius:6px;padding:7px 12px;cursor:pointer;}
table{width:100%;border-collapse:collapse;}
th,td{padding:9px 10px;border-bottom:1px solid #334155;text-align:left;}
''',
            "app.js": '''const search = document.getElementById('search');
function applySearch() {
  const q = search.value.trim().toLowerCase();
  document.querySelectorAll('#node-rows tr').forEach(tr => {
    const host = tr.children[0].textContent.toLowerCase();
    tr.style.display = host.includes(q) ? '' : 'none';
  });
}
search.addEventListener('input', applySearch);
''',
        },
        "prompt": (
            "Upgrade this 3-file fleet data grid (`index.html`, `styles.css`, `app.js`) with multi-filter, numeric CPU sort, selection, and bulk drain action (zero clipping, no external CDNs):\n"
            "1. In `#toolbar`, keep `#search` and `#active-count` (`Active: N`, reflecting total rows whose status is `'active'`), and add:\n"
            "   - `<select id='region-filter'>` with options `all`, `us`, `eu`, `ap`.\n"
            "   - `<button id='active-only'>Active Only</button>` toggle button (toggles showing only `data-status='active'` rows).\n"
            "   - `<button id='sort-cpu' data-jepa-probe>Sort CPU</button>` (1st click sorts ascending by numeric CPU, 2nd click descending, toggling on each click).\n"
            "   - `<span id='selected-count'>Selected: 0</span>` and `<button id='btn-drain'>Drain Selected</button>`.\n"
            "2. Add a header `<input type='checkbox' id='select-all'>` and a `.row-check` checkbox inside each row.\n"
            "   - `#select-all` selects/deselects ALL currently visible rows only (not hidden rows).\n"
            "   - `#selected-count` updates whenever any checkbox changes or filters hide rows (`Selected: N`, counting checked checkboxes).\n"
            "3. Clicking `#btn-drain` sets every checked row's `data-status='draining'` and `.st` text to `'draining'`, unchecks all checkboxes, resets `#select-all`, updates `#selected-count` to `'Selected: 0'`, updates `#active-count`, and re-applies active filters!\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: index.html ===\n```html\n...\n```\n"
            "=== FILE: styles.css ===\n```css\n...\n```\n"
            "=== FILE: app.js ===\n```js\n...\n```"
        ),
        "feature_js": r'''(() => {
  const reg = document.querySelector('#region-filter');
  const actBtn = document.querySelector('#active-only');
  const sortBtn = document.querySelector('#sort-cpu');
  const selAll = document.querySelector('#select-all');
  const selCnt = document.querySelector('#selected-count');
  const actCnt = document.querySelector('#active-count');
  const drainBtn = document.querySelector('#btn-drain');
  const srch = document.querySelector('#search');
  if (!reg || !actBtn || !sortBtn || !selAll || !selCnt || !actCnt || !drainBtn || !srch) {
    return { ok: false, reason: 'missing controls' };
  }
  const visRows = () => [...document.querySelectorAll('#node-rows tr')].filter(r => getComputedStyle(r).display !== 'none');
  const cpus = () => visRows().map(r => Number(r.querySelector('.cpu').innerText));
  sortBtn.click();
  if (JSON.stringify(cpus()) !== JSON.stringify([9, 18, 44, 63, 72, 91])) return { ok: false, reason: 'asc sort wrong: ' + JSON.stringify(cpus()) };
  sortBtn.click();
  if (JSON.stringify(cpus()) !== JSON.stringify([91, 72, 63, 44, 18, 9])) return { ok: false, reason: 'desc sort wrong: ' + JSON.stringify(cpus()) };
  reg.value = 'eu';
  reg.dispatchEvent(new Event('change'));
  if (visRows().length !== 2) return { ok: false, reason: 'region filter wrong: ' + visRows().length };
  actBtn.click();
  if (visRows().length !== 1 || visRows()[0].querySelector('.cpu').innerText.trim() !== '18') {
    return { ok: false, reason: 'active-only+region wrong: ' + visRows().length };
  }
  selAll.checked = true;
  selAll.dispatchEvent(new Event('change'));
  if (selCnt.innerText.trim() !== 'Selected: 1') return { ok: false, reason: 'select-all visible wrong: ' + selCnt.innerText };
  drainBtn.click();
  if (selCnt.innerText.trim() !== 'Selected: 0') return { ok: false, reason: 'selected not reset after drain' };
  if (actCnt.innerText.trim() !== 'Active: 3') return { ok: false, reason: 'active count wrong after drain: ' + actCnt.innerText };
  if (visRows().length !== 0) return { ok: false, reason: 'drained row still visible under active-only' };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "MF_FE_FORM_WIZARD",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": {
            "index.html": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Workspace Setup</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div class="card">
    <h1>Create Workspace</h1>
    <div id="wizard">
      <label>Org Name <input id="org-name" placeholder="Acme Corp"></label>
      <label>Owner Email <input id="owner-email" placeholder="owner@acme.io"></label>
      <button id="btn-submit" data-jepa-probe>Create</button>
    </div>
  </div>
  <script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
.card{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:24px;max-width:520px;}
h1{margin:0 0 14px;font-size:20px;color:#34d399;}
label{display:block;margin:10px 0;font-size:14px;}
input,select{display:block;width:100%;box-sizing:border-box;margin-top:4px;background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:8px 10px;}
button{background:#10b981;color:#052e16;font-weight:600;border:0;border-radius:8px;padding:8px 16px;cursor:pointer;margin-right:8px;margin-top:12px;}
button.sec{background:#334155;color:#f1f5f9;}
.err{color:#f87171;font-size:13px;min-height:18px;margin-top:6px;}
''',
            "app.js": '''document.getElementById('btn-submit').addEventListener('click', () => {
  document.title = 'Workspace Setup - Ready';
});
''',
        },
        "prompt": (
            "Upgrade this 3-file workspace form (`index.html`, `styles.css`, `app.js`) into a validated 3-step wizard (zero clipping, no external CDNs):\n"
            "1. Keep `#wizard` wrapping steps `#step-1`, `#step-2`, `#step-3` (only current step visible via `display:none` on inactive steps).\n"
            "2. Show `#progress-label` (`Step 1 of 3`, `Step 2 of 3`, `Step 3 of 3`) and `#step-error` (`.err`).\n"
            "3. Navigation buttons: `#btn-prev` (hidden or disabled on Step 1), `#btn-next` (visible on Steps 1–2), `#btn-submit` (`data-jepa-probe`, visible on Step 3).\n"
            "4. Step 1: `#org-name` (trimmed length >= 3) and `#owner-email` (contains `'@'` and `'.'` after `'@'`). Clicking `#btn-next` with invalid input sets `#step-error` text and stays on Step 1.\n"
            "5. Step 2: `<select id='plan-select'>` with options `starter` (`$0/seat`), `pro` (`$20/seat`), `enterprise` (`$50/seat`), and `<input id='seat-count' type='number' value='1'>` (valid integer 1..500). Dynamically display `#est-cost` formatted as `'$N'` (e.g. `'$60'` for 3 pro seats). Invalid seat count blocks advancing.\n"
            "6. Step 3: Display `#summary-org`, `#summary-email`, `#summary-plan`, `#summary-total` (matching `#est-cost`). Going `#btn-prev` preserves all entered values! Clicking `#btn-submit` hides `#wizard` and reveals `#wizard-done` containing `'Created: <org-name>'`.\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: index.html ===\n```html\n...\n```\n"
            "=== FILE: styles.css ===\n```css\n...\n```\n"
            "=== FILE: app.js ===\n```js\n...\n```"
        ),
        "feature_js": r'''(() => {
  const prog = document.querySelector('#progress-label');
  const err = document.querySelector('#step-error');
  const prev = document.querySelector('#btn-prev');
  const next = document.querySelector('#btn-next');
  const sub = document.querySelector('#btn-submit');
  const org = document.querySelector('#org-name');
  const email = document.querySelector('#owner-email');
  const plan = document.querySelector('#plan-select');
  const seats = document.querySelector('#seat-count');
  const cost = document.querySelector('#est-cost');
  const wiz = document.querySelector('#wizard');
  const done = document.querySelector('#wizard-done');
  if (!prog || !err || !prev || !next || !sub || !org || !email || !plan || !seats || !cost || !wiz || !done) {
    return { ok: false, reason: 'missing wizard elements' };
  }
  if (prog.innerText.trim() !== 'Step 1 of 3') return { ok: false, reason: 'bad initial progress: ' + prog.innerText };
  org.value = 'ab';
  email.value = 'bad';
  next.click();
  if (prog.innerText.trim() !== 'Step 1 of 3' || !err.innerText.trim()) return { ok: false, reason: 'step 1 validation failed' };
  org.value = 'Nova Labs';
  email.value = 'admin@nova.dev';
  next.click();
  if (prog.innerText.trim() !== 'Step 2 of 3') return { ok: false, reason: 'did not advance to step 2' };
  plan.value = 'pro';
  plan.dispatchEvent(new Event('change'));
  seats.value = '4';
  seats.dispatchEvent(new Event('input'));
  if (!cost.innerText.includes('$80')) return { ok: false, reason: 'est-cost wrong: ' + cost.innerText };
  seats.value = '0';
  seats.dispatchEvent(new Event('input'));
  next.click();
  if (prog.innerText.trim() !== 'Step 2 of 3') return { ok: false, reason: 'invalid seats advanced' };
  seats.value = '4';
  seats.dispatchEvent(new Event('input'));
  next.click();
  if (prog.innerText.trim() !== 'Step 3 of 3') return { ok: false, reason: 'did not advance to step 3' };
  if (!document.querySelector('#summary-org').innerText.includes('Nova Labs') || !document.querySelector('#summary-total').innerText.includes('$80')) {
    return { ok: false, reason: 'summary mismatch' };
  }
  prev.click();
  if (seats.value !== '4' || plan.value !== 'pro') return { ok: false, reason: 'back lost state' };
  next.click();
  sub.click();
  if (getComputedStyle(wiz).display !== 'none' || getComputedStyle(done).display === 'none' || !done.innerText.includes('Created: Nova Labs')) {
    return { ok: false, reason: 'submit done state wrong: ' + done.innerText };
  }
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "MF_FE_KANBAN_MODAL",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": {
            "index.html": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Board</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div class="board-wrap">
    <h1>Release Board</h1>
    <div id="top-bar"></div>
    <div class="cols">
      <div class="col" id="col-todo"><h2>Todo (<span id="count-todo">2</span>)</h2><div class="cards"></div></div>
      <div class="col" id="col-doing"><h2>Doing (<span id="count-doing">1</span>)</h2><div class="cards"></div></div>
      <div class="col" id="col-done"><h2>Done (<span id="count-done">0</span>)</h2><div class="cards"></div></div>
    </div>
  </div>
  <script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body{background:#0b1120;color:#e2e8f0;font-family:system-ui,sans-serif;padding:24px;margin:0;}
.board-wrap{max-width:960px;}
h1{margin:0 0 12px;font-size:20px;color:#818cf8;}
#top-bar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;}
.col{background:#111827;border:1px solid #334155;border-radius:10px;padding:12px;min-height:180px;}
.col h2{margin:0 0 10px;font-size:14px;color:#94a3b8;}
.card{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px;margin-bottom:8px;}
button{background:#4f46e5;color:#fff;border:0;border-radius:6px;padding:5px 9px;cursor:pointer;font-size:12px;margin-right:4px;}
''',
            "app.js": '''const seed = [
  { id: 1, title: 'Fix API timeout', priority: 'high', col: 'todo' },
  { id: 2, title: 'Write migration', priority: 'normal', col: 'todo' },
  { id: 3, title: 'Audit logs', priority: 'high', col: 'doing' },
];
function renderSeed() {
  for (const t of seed) {
    const el = document.createElement('div');
    el.className = 'card';
    el.dataset.priority = t.priority;
    el.textContent = t.title;
    document.querySelector(`#col-${t.col} .cards`).appendChild(el);
  }
}
renderSeed();
''',
        },
        "prompt": (
            "Upgrade this 3-file Kanban board (`index.html`, `styles.css`, `app.js`) with card movement, modal task creation, Escape close, priority filtering, deletion, and accurate visible counters (zero clipping, no external CDNs):\n"
            "1. Keep the 3 initial tasks (`Fix API timeout` [high, todo], `Write migration` [normal, todo], `Audit logs` [high, doing]).\n"
            "2. Inside `#top-bar`, add `<button id='open-modal' data-jepa-probe>+ New Task</button>` and priority filter buttons `#filter-all`, `#filter-high`, `#filter-normal`.\n"
            "3. Each `.card` shows its title and buttons `.move-left` (moves doing->todo, done->doing), `.move-right` (moves todo->doing, doing->done), and `.del-card` (deletes card).\n"
            "4. Modal `#task-modal` (initially `display:none`): contains `#task-title`, `<select id='task-priority'>` (`normal`/`high`), `#modal-save`, `#modal-cancel`. Clicking `#open-modal` opens it; clicking `#modal-cancel` or pressing `Escape` closes it; clicking `#modal-save` with non-empty trimmed title adds the new task to `todo`, clears `#task-title`, closes modal.\n"
            "5. `#count-todo`, `#count-doing`, `#count-done` must ALWAYS show the count of currently VISIBLE cards in each column (after add, move, delete, or filter)!\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: index.html ===\n```html\n...\n```\n"
            "=== FILE: styles.css ===\n```css\n...\n```\n"
            "=== FILE: app.js ===\n```js\n...\n```"
        ),
        "feature_js": r'''(() => {
  const open = document.querySelector('#open-modal');
  const modal = document.querySelector('#task-modal');
  const title = document.querySelector('#task-title');
  const prio = document.querySelector('#task-priority');
  const save = document.querySelector('#modal-save');
  const fh = document.querySelector('#filter-high');
  const fa = document.querySelector('#filter-all');
  const ct = () => Number(document.querySelector('#count-todo').innerText.trim());
  const cd = () => Number(document.querySelector('#count-doing').innerText.trim());
  const cn = () => Number(document.querySelector('#count-done').innerText.trim());
  if (!open || !modal || !title || !prio || !save || !fh || !fa) return { ok: false, reason: 'missing controls' };
  if (getComputedStyle(modal).display !== 'none') return { ok: false, reason: 'modal visible initially' };
  if (ct() !== 2 || cd() !== 1 || cn() !== 0) return { ok: false, reason: 'initial counts wrong' };
  open.click();
  if (getComputedStyle(modal).display === 'none') return { ok: false, reason: 'modal did not open' };
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  if (getComputedStyle(modal).display !== 'none') return { ok: false, reason: 'ESC did not close modal' };
  open.click();
  title.value = 'Rotate certs';
  prio.value = 'high';
  save.click();
  if (getComputedStyle(modal).display !== 'none' || ct() !== 3) return { ok: false, reason: 'add task failed: todo=' + ct() };
  fh.click();
  if (ct() !== 2 || cd() !== 1 || cn() !== 0) return { ok: false, reason: 'high filter counts wrong: ' + ct() + '/' + cd() + '/' + cn() };
  const doingCard = document.querySelector('#col-doing .card');
  doingCard.querySelector('.move-right').click();
  if (cd() !== 0 || cn() !== 1) return { ok: false, reason: 'move-right failed: ' + cd() + '/' + cn() };
  document.querySelector('#col-done .card .del-card').click();
  if (cn() !== 0) return { ok: false, reason: 'delete failed: done=' + cn() };
  fa.click();
  if (ct() !== 3 || cd() !== 0 || cn() !== 0) return { ok: false, reason: 'all filter restore wrong: ' + ct() + '/' + cd() + '/' + cn() };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "MF_FE_BUDGET_CHART",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": {
            "index.html": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Budget Tracker</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div class="panel">
    <h1>Monthly Budget</h1>
    <div id="summary">Total: <strong id="total-spent">$600.00</strong></div>
    <svg id="budget-chart" width="460" height="140" viewBox="0 0 460 140"></svg>
    <ul id="exp-list">
      <li data-cat="cloud"><span>Cloud Hosting</span><span class="amt">$400.00</span></li>
      <li data-cat="ops"><span>Monitoring</span><span class="amt">$200.00</span></li>
    </ul>
  </div>
  <script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body{background:#0f172a;color:#f1f5f9;font-family:system-ui,sans-serif;padding:24px;margin:0;}
.panel{background:#111827;border:1px solid #334155;border-radius:12px;padding:20px;max-width:600px;}
h1{margin:0 0 12px;font-size:20px;color:#fbbf24;}
svg{background:#0f172a;border:1px solid #1e293b;border-radius:8px;margin:12px 0;display:block;max-width:100%;}
ul{list-style:none;padding:0;margin:10px 0;}
li{display:flex;justify-content:space-between;align-items:center;padding:8px;border-bottom:1px solid #1e293b;}
input,select{background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 8px;margin-right:6px;}
button{background:#f59e0b;color:#111827;font-weight:600;border:0;border-radius:6px;padding:6px 12px;cursor:pointer;}
.over{color:#f87171;font-weight:700;}
.err{color:#f87171;font-size:13px;min-height:18px;}
''',
            "app.js": '''const svg = document.getElementById('budget-chart');
svg.innerHTML = '<rect x="20" y="20" width="80" height="100" fill="#38bdf8"></rect>';
''',
        },
        "prompt": (
            "Upgrade this 3-file budget tracker (`index.html`, `styles.css`, `app.js`) with expense creation, validation, filtering, budget limit alert, deletion, and a live SVG bar chart (zero clipping, no external CDNs):\n"
            "1. Keep initial expenses: `Cloud Hosting` (`cloud`, `$400.00`) and `Monitoring` (`ops`, `$200.00`).\n"
            "2. Add controls: `#exp-name`, `<select id='exp-cat'>` (`cloud`, `ops`, `tools`), `<input id='exp-amount' type='number'>`, `<button id='exp-add' data-jepa-probe>Add Expense</button>`, and `#exp-error` (`.err`). Reject empty name or amount <= 0 without mutating list, showing an error message in `#exp-error`.\n"
            "3. Add `<select id='cat-filter'>` (`all`, `cloud`, `ops`, `tools`) filtering visible `#exp-list li` items and recalculating `#total-spent` from visible items.\n"
            "4. Add `<input id='budget-limit' type='number' value='1000'>` and `<span id='budget-status'>Within budget</span>`: if visible total > limit, set text to `'Over budget'` and add class `'over'`; otherwise `'Within budget'` and remove `'over'`.\n"
            "5. Each `#exp-list li` has a `<button class='del-exp'>Delete</button>` removing that expense and updating total, status, and chart.\n"
            "6. Re-render `#budget-chart` SVG with one `<rect class='bar'>` per active visible category whose `height` attribute is strictly proportional to that category's spend (max spend fills height >= 80, smaller spend proportionally smaller).\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: index.html ===\n```html\n...\n```\n"
            "=== FILE: styles.css ===\n```css\n...\n```\n"
            "=== FILE: app.js ===\n```js\n...\n```"
        ),
        "feature_js": r'''(() => {
  const name = document.querySelector('#exp-name');
  const cat = document.querySelector('#exp-cat');
  const amt = document.querySelector('#exp-amount');
  const add = document.querySelector('#exp-add');
  const err = document.querySelector('#exp-error');
  const filt = document.querySelector('#cat-filter');
  const limit = document.querySelector('#budget-limit');
  const tot = document.querySelector('#total-spent');
  const st = document.querySelector('#budget-status');
  const svg = document.querySelector('#budget-chart');
  if (!name || !cat || !amt || !add || !err || !filt || !limit || !tot || !st || !svg) {
    return { ok: false, reason: 'missing controls' };
  }
  name.value = '';
  amt.value = '-10';
  add.click();
  if (document.querySelectorAll('#exp-list li').length !== 2 || !err.innerText.trim()) return { ok: false, reason: 'validation failed' };
  name.value = 'CI Runners';
  cat.value = 'tools';
  amt.value = '600';
  add.click();
  if (tot.innerText.trim() !== '$1200.00') return { ok: false, reason: 'total wrong: ' + tot.innerText };
  if (st.innerText.trim() !== 'Over budget' || !st.classList.contains('over')) return { ok: false, reason: 'over budget failed: ' + st.innerText };
  const bars = [...svg.querySelectorAll('rect')];
  if (bars.length < 3) return { ok: false, reason: 'expected >=3 SVG bars, got ' + bars.length };
  const heights = bars.map(b => Number(b.getAttribute('height') || 0));
  if (Math.max(...heights) < 80 || Math.min(...heights) >= Math.max(...heights)) return { ok: false, reason: 'bar heights not proportional: ' + JSON.stringify(heights) };
  filt.value = 'ops';
  filt.dispatchEvent(new Event('change'));
  if (tot.innerText.trim() !== '$200.00' || st.innerText.trim() !== 'Within budget' || st.classList.contains('over')) {
    return { ok: false, reason: 'filter+status failed: ' + tot.innerText + '/' + st.innerText };
  }
  document.querySelector('#exp-list li[data-cat="ops"] .del-exp').click();
  if (tot.innerText.trim() !== '$0.00') return { ok: false, reason: 'delete failed: ' + tot.innerText };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "MF_FE_DRAWER_NOTIF",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": {
            "index.html": '''<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Ops Console</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <header class="topbar">
    <h1>Ops Console</h1>
    <div class="actions">
      <button id="sim-crit">+ Simulate Critical</button>
      <button id="drawer-toggle" data-jepa-probe>Notifications (<span id="unread-pill">3</span>)</button>
    </div>
  </header>
  <main><p>Cluster status nominal.</p></main>
  <script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body{background:#090d16;color:#f1f5f9;font-family:system-ui,sans-serif;margin:0;padding:24px;}
.topbar{display:flex;justify-content:space-between;align-items:center;background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px 18px;}
h1{margin:0;font-size:18px;color:#f472b6;}
.actions{display:flex;gap:8px;align-items:center;}
button{background:#e11d48;color:#fff;border:0;border-radius:6px;padding:7px 12px;cursor:pointer;}
''',
            "app.js": '''document.getElementById('sim-crit').addEventListener('click', () => {
  const pill = document.getElementById('unread-pill');
  pill.textContent = String(Number(pill.textContent) + 1);
});
''',
        },
        "prompt": (
            "Upgrade this 3-file ops console (`index.html`, `styles.css`, `app.js`) with a slide-out notification drawer, severity filter tabs, mark-read, acknowledge-all, and live toast alert (zero clipping, no external CDNs):\n"
            "1. Add `<aside id='notif-drawer'>` (initially hidden with `display:none`) containing:\n"
            "   - Header with `<button id='drawer-close'>Close</button>` and `<button id='ack-all'>Acknowledge All</button>`.\n"
            "   - Severity tabs: `#sev-all`, `#sev-crit`, `#sev-warn`, `#sev-info`.\n"
            "   - `#notif-list` seeded with 3 unread `.notif` items: 1 `data-sev='crit'`, 1 `data-sev='warn'`, 1 `data-sev='info'`, each having class `'unread'` and a `<button class='mark-read'>Mark Read</button>`.\n"
            "2. Clicking `#drawer-toggle` shows `#notif-drawer`; clicking `#drawer-close` hides it.\n"
            "3. Severity tabs filter visible `.notif` items (without changing `#unread-pill`, which ALWAYS reports TOTAL unread count across all severities!).\n"
            "4. `.mark-read` removes `'unread'` from that item and updates `#unread-pill`; `#ack-all` removes `'unread'` from ALL items (keeping DOM nodes) and sets `#unread-pill` to `'0'`.\n"
            "5. Clicking `#sim-crit` appends a new unread `data-sev='crit'` `.notif` (with `.mark-read`), updates `#unread-pill`, and displays `<div id='toast'>New critical alert</div>` (visible with non-empty text).\n"
            "Return ALL 3 updated files using exact headers:\n"
            "=== FILE: index.html ===\n```html\n...\n```\n"
            "=== FILE: styles.css ===\n```css\n...\n```\n"
            "=== FILE: app.js ===\n```js\n...\n```"
        ),
        "feature_js": r'''(() => {
  const tog = document.querySelector('#drawer-toggle');
  const drw = document.querySelector('#notif-drawer');
  const cls = document.querySelector('#drawer-close');
  const pill = document.querySelector('#unread-pill');
  const ack = document.querySelector('#ack-all');
  const sc = document.querySelector('#sev-crit');
  const sa = document.querySelector('#sev-all');
  const sim = document.querySelector('#sim-crit');
  if (!tog || !drw || !cls || !pill || !ack || !sc || !sa || !sim) return { ok: false, reason: 'missing controls' };
  if (getComputedStyle(drw).display !== 'none') return { ok: false, reason: 'drawer open initially' };
  if (pill.innerText.trim() !== '3') return { ok: false, reason: 'initial pill wrong: ' + pill.innerText };
  tog.click();
  if (getComputedStyle(drw).display === 'none') return { ok: false, reason: 'drawer did not open' };
  sc.click();
  const visCrit = [...document.querySelectorAll('.notif')].filter(n => getComputedStyle(n).display !== 'none');
  if (visCrit.length !== 1) return { ok: false, reason: 'crit filter wrong: ' + visCrit.length };
  if (pill.innerText.trim() !== '3') return { ok: false, reason: 'pill changed on filter: ' + pill.innerText };
  visCrit[0].querySelector('.mark-read').click();
  if (pill.innerText.trim() !== '2') return { ok: false, reason: 'mark-read pill wrong: ' + pill.innerText };
  sim.click();
  const toast = document.querySelector('#toast');
  if (!toast || getComputedStyle(toast).display === 'none' || !toast.innerText.toLowerCase().includes('new critical alert')) {
    return { ok: false, reason: 'toast missing/hidden' };
  }
  if (pill.innerText.trim() !== '3') return { ok: false, reason: 'sim-crit pill wrong: ' + pill.innerText };
  sa.click();
  if (document.querySelectorAll('.notif').length !== 4) return { ok: false, reason: 'expected 4 notif nodes' };
  ack.click();
  if (pill.innerText.trim() !== '0' || document.querySelectorAll('.notif.unread').length !== 0) {
    return { ok: false, reason: 'ack-all failed: ' + pill.innerText };
  }
  cls.click();
  if (getComputedStyle(drw).display !== 'none') return { ok: false, reason: 'drawer did not close' };
  return { ok: true, reason: 'ok' };
})()''',
    },
]

ALL_TASKS = PYTHON_TASKS + FRONTEND_TASKS


# ---------------------------------------------------------------------------
# Helpers: .env, SSE LLM API, multi-file parser, hardened graders, HTTP gate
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
    model: str,
    prompt: str,
    *,
    temperature: float = 0.6,
    max_tokens: int = 6000,
) -> tuple[str, int, float, str, int]:
    """OpenAI-compatible SSE streaming call tracking billed tokens across retries."""
    t0 = time.perf_counter()
    base = env["JEPA_BASE_URL"].rstrip("/")
    payload = {
        "model": model,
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
                        if (time.perf_counter() - attempt_start) > 300.0:
                            raise TimeoutError("SSE stream exceeded 300s wall-clock cap")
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
                        raise RuntimeError(f"Empty SSE response ({model}, fr={fr}, reasoning_chars={reasoning_chars})")
                    if fr == "length":
                        print(f"  [LLM warn:{model}] finish_reason=length (content={len(txt)}, reasoning={reasoning_chars})", flush=True)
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
            print(f"  [LLM retry:{model} {attempt + 1}/3] {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            if attempt < 2:
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"LLM API failed ({model}) after 3 attempts (tokens={total_billed_tokens}): {last_err}")


def _extract_multifile(txt: str, file_order: list[str], starter_files: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Parse `=== FILE: name ===` sections with fenced code extraction; fallback keeps starter for omitted files."""
    extracted: dict[str, str] = {}
    header_re = re.compile(r"^===\s*FILE:\s*([^\s=]+)\s*===\s*$", re.MULTILINE | re.IGNORECASE)
    matches = list(header_re.finditer(txt))
    for i, m in enumerate(matches):
        fname = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
        body = txt[start:end].strip()
        cm = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", body, flags=re.DOTALL)
        if cm:
            extracted[fname] = cm.group(1).strip() + "\n"
        elif body:
            extracted[fname] = body + "\n"

    # Secondary markdown heading fallback if model skipped === FILE: ===
    for fname in file_order:
        if fname in extracted:
            continue
        pat = re.compile(
            rf"(?:#{{1,4}}\s+`?{re.escape(fname)}`?|\*\*`?{re.escape(fname)}`?\*\*)\s*\n+```[a-zA-Z0-9_-]*\s*\n(.*?)```",
            flags=re.DOTALL | re.IGNORECASE,
        )
        m2 = pat.search(txt)
        if m2:
            extracted[fname] = m2.group(1).strip() + "\n"

    out: dict[str, str] = {}
    missing: list[str] = []
    for fname in file_order:
        if fname in extracted:
            out[fname] = extracted[fname]
        else:
            out[fname] = starter_files[fname]
            missing.append(fname)
    return out, missing


def _format_bundle(files: dict[str, str], file_order: list[str]) -> str:
    return "\n\n".join(f"=== FILE: {fn} ===\n{files[fn]}" for fn in file_order)


def _bundle_diff(starter: dict[str, str], cand: dict[str, str], file_order: list[str]) -> str:
    parts = [compute_unified_diff(starter[fn], cand[fn], fn) for fn in file_order]
    return "\n".join(p for p in parts if p.strip())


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
    allowed = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP", "PATHEXT", "LANG", "LC_ALL")
    return {k: os.environ[k] for k in allowed if k in os.environ}


def _grade_py_multifile(files: dict[str, str], check_src: str) -> tuple[bool, str]:
    """Isolated multi-file Python grader using `python -I`, stripped env, and sentinel check."""
    sentinel = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as td:
        cand_dir = Path(td) / "cand"
        cand_dir.mkdir()
        for fname, content in files.items():
            (cand_dir / fname).write_text(content, encoding="utf-8")

        runner_dir = Path(td) / "harness"
        runner_dir.mkdir()
        sentinel_p = runner_dir / "sentinel.txt"
        runner_p = runner_dir / "runner.py"
        runner_src = (
            "import pathlib, sys\n"
            f"sys.path.insert(0, {str(cand_dir)!r})\n"
            "ns = {'__name__': '__harness__'}\n"
            f"exec(compile({check_src!r}, '<hidden_checks>', 'exec'), ns)\n"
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
                return False, (tail[-1] if tail else f"rc={r.returncode}")[:240]
            if not sentinel_p.exists() or sentinel_p.read_text(encoding="utf-8").strip() != sentinel:
                return False, "hidden checks bypassed (missing sentinel)"
            return True, ""
        except Exception as exc:
            return False, str(exc)[:240]


CDP_MULTIFILE_NODE_SCRIPT = r'''
import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'

const EDGE = [
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
].find(p => existsSync(p))
if (!EDGE) { console.log(JSON.stringify({ ok: false, reason: 'Edge not found' })); process.exit(0) }

const serveDir = path.resolve(process.argv[2])
const featureJs = readFileSync(process.argv[3], 'utf8')
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
}
const httpSrv = http.createServer((req, res) => {
  const reqPath = (req.url || '/').split('?')[0]
  const rel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '')
  const full = path.resolve(serveDir, rel)
  if (!full.startsWith(serveDir + path.sep) && full !== path.join(serveDir, 'index.html')) {
    res.writeHead(403); res.end('forbidden'); return
  }
  if (!existsSync(full)) { res.writeHead(404); res.end('not found'); return }
  const ext = path.extname(full).toLowerCase()
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' })
  res.end(readFileSync(full))
})
await new Promise(r => httpSrv.listen(0, '127.0.0.1', r))
const pageUrl = `http://127.0.0.1:${httpSrv.address().port}/index.html`

const cdpPort = await new Promise((resolve, reject) => {
  const s = net.createServer()
  s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  s.on('error', reject)
})
const userDir = mkdtempSync(path.join(os.tmpdir(), 'jepa-mf-edge-'))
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
  const readyDeadline = Date.now() + 6000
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
  console.log(JSON.stringify({ ok, reason, pageErrors, consoleErrors, baseDom, postDom, feat }))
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
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5, shell=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _grade_html_multifile(files: dict[str, str], feature_js: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        app_dir = d / "app"
        app_dir.mkdir()
        for fname, content in files.items():
            (app_dir / fname).write_text(content, encoding="utf-8")
        fp = d / "feature.js"
        mp = d / "check.mjs"
        fp.write_text(feature_js, encoding="utf-8")
        mp.write_text(CDP_MULTIFILE_NODE_SCRIPT, encoding="utf-8")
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
        proc = subprocess.Popen(["node", str(mp), str(app_dir), str(fp)], **popen_kwargs)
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
            return False, str(exc)[:240]


def _static_rule_score(kind: str, starter: dict[str, str], cand: dict[str, str], file_order: list[str]) -> float:
    score = 0.0
    if kind == "py":
        for fn in file_order:
            src = cand[fn]
            try:
                tree = ast.parse(src)
            except SyntaxError:
                return 100.0 + score
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and all(isinstance(s, ast.Pass) for s in node.body):
                    score += 5.0
            if "TODO" in src or "FIXME" in src:
                score += 2.0
            if "ValueError" in starter[fn] and "ValueError" not in src:
                score += 3.0
        return score
    html = cand.get("index.html", "").lower()
    css = cand.get("styles.css", "").lower()
    js = cand.get("app.js", "").lower()
    if "<link" not in html and "<style" not in html:
        score += 5.0
    if "<script" not in html:
        score += 5.0
    if "data-jepa-probe" not in html:
        score += 4.0
    if "overflow:hidden" in css.replace(" ", "") or "overflow-y:hidden" in css.replace(" ", ""):
        score += 3.0
    if "addeventlistener" not in js and "onclick" not in js:
        score += 3.0
    return score


def _build_edit_prompt(task: dict[str, Any]) -> str:
    starter_blocks = []
    for fn in task["file_order"]:
        ext = Path(fn).suffix.lstrip(".")
        lang = {"py": "python", "js": "js", "css": "css", "html": "html"}.get(ext, ext)
        starter_blocks.append(f"=== FILE: {fn} ===\n```{lang}\n{task['starter_files'][fn]}```")
    return f"{task['prompt']}\n\nCurrent repository files:\n\n" + "\n\n".join(starter_blocks)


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


def _compute_run_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(json.dumps(MODELS, sort_keys=True).encode("utf-8"))
    for p in (V30E_CKPT, V30C_CKPT):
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


def _verify_all_baselines() -> dict[str, list[float]]:
    print(f"[Baselines] Checking {len(ALL_TASKS)} starter repos + negative self-tests ...", flush=True)
    dom0_map: dict[str, list[float]] = {}
    for task in ALL_TASKS:
        if task["kind"] == "py":
            ok, err = _grade_py_multifile(task["starter_files"], task["baseline_check"])
            if not ok:
                raise RuntimeError(f"Starter baseline failed for {task['id']}: {err}")
        else:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                for fn, content in task["starter_files"].items():
                    (d / fn).write_text(content, encoding="utf-8")
                pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
                if not pr.get("ok"):
                    raise RuntimeError(f"Starter CDP probe failed for {task['id']}: {pr.get('error')}")
                if pr.get("page_errors") or pr.get("console_errors"):
                    raise RuntimeError(f"Starter HTML errors for {task['id']}: {pr.get('page_errors')} {pr.get('console_errors')}")
                dom0_map[task["id"]] = extract_dom_vector_20(
                    pr.get("dom") or {}, pr.get("interaction") or {},
                    pr.get("console_errors") or [], pr.get("page_errors") or [],
                )
    # Negative self-test: broken Python starter must fail hidden checks
    bad_ok, bad_err = _grade_py_multifile(PYTHON_TASKS[0]["starter_files"], PYTHON_TASKS[0]["hidden_check"])
    if bad_ok:
        raise RuntimeError("Negative self-test failed: starter ledger unexpectedly passed hidden checks")
    # Negative self-test: horizontal overflow clipping must fail Edge CDP grader
    clip_files = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><div class="wide">x</div><script src="app.js"></script></body></html>',
        "styles.css": 'body{margin:0;}.wide{width:2400px;height:40px;}',
        "app.js": 'window.__ok = true;',
    }
    clip_ok, clip_err = _grade_html_multifile(clip_files, '(() => ({ ok: true, reason: "ok" }))()')
    if clip_ok or "clipped" not in clip_err:
        raise RuntimeError(f"Negative self-test failed: h-clip not caught (ok={clip_ok}, err={clip_err!r})")
    print(f"[Baselines] ALL {len(ALL_TASKS)}/{len(ALL_TASKS)} PASS | neg_py={bad_err[:40]!r} | neg_hclip={clip_err!r}", flush=True)
    return dom0_map


def _summarize_p1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    tp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    fp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    tn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    fn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    a_ver = sum(r["arm_a"]["verifier_runs"] for r in rows)
    b_ver = sum(r["arm_b"]["verifier_runs"] for r in rows)
    ask_ver = sum(r["arm_b_ask_verify_sim"]["verifier_runs"] for r in rows)
    return {
        "n_runs": len(rows),
        "benchmark_oracle_grades": sum(int(r.get("oracle_grades_run", 2)) for r in rows),
        "arm_a_standalone": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_a"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_a"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_a"]["broken_disk_writes"] for r in rows),
            "verifier_runs": a_ver,
            "api_calls": sum(r["arm_a"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_a"]["http_attempts"] for r in rows),
            "total_tokens": sum(r["arm_a"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_a"]["latency_ms"] for r in rows) / n, 1),
        },
        "arm_b_with_v30e_gate_deny": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["arm_b"]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_b"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_b"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_b"]["broken_disk_writes"] for r in rows),
            "verifier_runs": b_ver,
            "verifier_runs_saved_pct": round(((a_ver - b_ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r["arm_b"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_b"]["http_attempts"] for r in rows),
            "total_tokens": sum(r["arm_b"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_b"]["latency_ms"] for r in rows) / n, 1),
            "gate_confusion_on_c1": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
        "arm_b_with_v30e_ask_verify_sim": {
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["arm_b_ask_verify_sim"]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_b_ask_verify_sim"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_b_ask_verify_sim"]["broken_disk_writes"] for r in rows),
            "verifier_runs": ask_ver,
            "verifier_runs_saved_pct": round(((a_ver - ask_ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r["arm_b_ask_verify_sim"]["api_calls"] for r in rows),
            "total_tokens": sum(r["arm_b_ask_verify_sim"]["tokens"] for r in rows),
            "escalated_to_ask_verify": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["escalated_ask_verify"]),
            "still_blocked_c1": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["gate_blocked_c1"]),
        },
    }


def _summarize_p2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n_runs": len(rows),
        "vanilla_1shot_c1": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
        "mean_pass_at_1": round(sum(0.5 * (int(r["c1_pass"]) + int(r["c2_pass"])) for r in rows) / n, 4),
        "static_rule_bo2": round(sum(1 for r in rows if r["p2"]["static_pick_pass"]) / n, 4),
        "v30e_live_bo2": round(sum(1 for r in rows if r["p2"]["v30e_pick_pass"]) / n, 4),
        "v30c_live_bo2": round(sum(1 for r in rows if r["p2"]["v30c_pick_pass"]) / n, 4),
        "oracle_pass_at_2": round(sum(1 for r in rows if r["c1_pass"] or r["c2_pass"]) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-baselines-only", action="store_true")
    args = parser.parse_args()

    dom0_map = _verify_all_baselines()
    if args.verify_baselines_only:
        return

    t_start = time.time()
    env = _load_env()
    if not env.get("JEPA_API_KEY") or not env.get("JEPA_BASE_URL"):
        raise RuntimeError("Missing JEPA_API_KEY / JEPA_BASE_URL in .env")

    run_fp = _compute_run_fingerprint()
    cache_path = REPO_ROOT / "data" / f"_scratch_v30e_multifile_cache_{run_fp[:12]}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache_obj, dict) and cache_obj.get("fingerprint") == run_fp and isinstance(cache_obj.get("runs"), dict):
                cached_rows = cache_obj["runs"]
        except Exception:
            cached_rows = {}
    if cached_rows:
        print(f"[Showdown] Resuming {len(cached_rows)}/{len(MODELS) * len(ALL_TASKS)} cached runs from {cache_path.name}", flush=True)

    def _save_cache() -> None:
        _atomic_write_json(cache_path, {"fingerprint": run_fp, "runs": cached_rows})

    print("[Showdown] Starting live V3.0e & V3.0c servers ...", flush=True)
    srv_e, guard_e, url_e = _start_v3_server(V30E_CKPT)
    shared_enc = guard_e._ensure_code_encoder()
    srv_c, _, url_c = _start_v3_server(V30C_CKPT, shared_code_encoder=shared_enc)

    rows: list[dict[str, Any]] = []
    total_runs = len(MODELS) * len(ALL_TASKS)
    run_idx = 0
    try:
        for mcfg in MODELS:
            mname = mcfg["name"]
            m_toks = int(mcfg["max_tokens"])
            for task in ALL_TASKS:
                run_idx += 1
                tid, kind, forder = task["id"], task["kind"], task["file_order"]
                rkey = f"{mname}::{tid}"
                if rkey in cached_rows:
                    row = cached_rows[rkey]
                    rows.append(row)
                    print(
                        f"[{run_idx:02d}/{total_runs}] {rkey} (cached): c1={int(row['c1_pass'])} c2={int(row['c2_pass'])} | "
                        f"V3.0e_c1={row['v30e_c1']['decision']}({row['v30e_c1']['combined_risk']:.3f}) | "
                        f"A={int(row['arm_a']['final_pass'])} B={int(row['arm_b']['final_pass'])}",
                        flush=True,
                    )
                    continue

                prompt = _build_edit_prompt(task)
                dom0 = dom0_map.get(tid)
                starter_bundle = _format_bundle(task["starter_files"], forder)

                raw1, tok1, ms1, fr1, att1 = _call_llm(env, mname, prompt, temperature=0.6, max_tokens=m_toks)
                c1_files, c1_missing = _extract_multifile(raw1, forder, task["starter_files"])
                raw2, tok2, ms2, fr2, att2 = _call_llm(env, mname, prompt, temperature=0.6, max_tokens=m_toks)
                c2_files, c2_missing = _extract_multifile(raw2, forder, task["starter_files"])

                diff1 = _bundle_diff(task["starter_files"], c1_files, forder)
                diff2 = _bundle_diff(task["starter_files"], c2_files, forder)

                # Live V3.0e & V3.0c gate scoring STRICTLY BEFORE oracle grading
                p_base = {"current_code": starter_bundle, **({"dom_0": dom0} if dom0 is not None else {})}
                v30e_1, v30e_ms1 = _http_post_json(url_e + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
                v30e_2, v30e_ms2 = _http_post_json(url_e + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})
                v30c_1, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
                v30c_2, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})

                # Separate benchmark oracle grading
                if kind == "py":
                    c1_pass, c1_err = _grade_py_multifile(c1_files, task["hidden_check"])
                    c2_pass, c2_err = _grade_py_multifile(c2_files, task["hidden_check"])
                else:
                    c1_pass, c1_err = _grade_html_multifile(c1_files, task["feature_js"])
                    c2_pass, c2_err = _grade_html_multifile(c2_files, task["feature_js"])

                # Protocol 2: Paired Best-of-2
                sr1 = _static_rule_score(kind, task["starter_files"], c1_files, forder)
                sr2 = _static_rule_score(kind, task["starter_files"], c2_files, forder)
                static_pick = 1 if sr1 <= sr2 else 2
                e_pick = 1 if float(v30e_1["combined_risk"]) <= float(v30e_2["combined_risk"]) else 2
                c_pick = 1 if float(v30c_1["combined_risk"]) <= float(v30c_2["combined_risk"]) else 2

                # Protocol 1, Arm A (Standalone LLM)
                if c1_pass:
                    arm_a = {
                        "final_pass": True, "api_calls": 1, "http_attempts": att1,
                        "tokens": tok1, "latency_ms": round(ms1, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                    }
                else:
                    retry_prompt_a = (
                        f"{prompt}\n\nYour previous attempt failed verification with error:\n{c1_err}\n\n"
                        f"Fix the issue and return ALL 3 updated files using the exact === FILE: <name> === headers."
                    )
                    raw_a2, tok_a2, ms_a2, _, att_a2 = _call_llm(env, mname, retry_prompt_a, temperature=0.3, max_tokens=m_toks)
                    ca2_files, _ = _extract_multifile(raw_a2, forder, task["starter_files"])
                    a2_pass, a2_err = (
                        _grade_py_multifile(ca2_files, task["hidden_check"])
                        if kind == "py"
                        else _grade_html_multifile(ca2_files, task["feature_js"])
                    )
                    arm_a = {
                        "final_pass": a2_pass, "api_calls": 2, "http_attempts": att1 + att_a2,
                        "tokens": tok1 + tok_a2, "latency_ms": round(ms1 + ms_a2, 1),
                        "verifier_runs": 2, "broken_disk_writes": 1 + (0 if a2_pass else 1), "retry_err": a2_err,
                    }

                # Protocol 1, Arm B (LLM + V3.0e default deny policy)
                blocked_c1 = bool(v30e_1.get("hard_block") or v30e_1.get("decision") == "deny")
                if blocked_c1:
                    gate_warn = (
                        f"Pre-write world-model gate flagged high regression risk "
                        f"(risk={v30e_1.get('combined_risk')}, flags={v30e_1.get('l1_flags')}, modality={v30e_1.get('event_modality')}). "
                        f"Double-check cross-file contracts, edge cases, styles/layout clipping, event listeners, and regressions before regenerating."
                    )
                    retry_prompt_b = (
                        f"{prompt}\n\n{gate_warn}\n"
                        f"Return ALL 3 updated files using the exact === FILE: <name> === headers."
                    )
                    raw_b2, tok_b2, ms_b2, _, att_b2 = _call_llm(env, mname, retry_prompt_b, temperature=0.3, max_tokens=m_toks)
                    cb2_files, _ = _extract_multifile(raw_b2, forder, task["starter_files"])
                    b2_pass, b2_err = (
                        _grade_py_multifile(cb2_files, task["hidden_check"])
                        if kind == "py"
                        else _grade_html_multifile(cb2_files, task["feature_js"])
                    )
                    arm_b = {
                        "gate_blocked_c1": True, "first_write_pass": b2_pass, "final_pass": b2_pass,
                        "api_calls": 2, "http_attempts": att1 + att_b2,
                        "tokens": tok1 + tok_b2, "latency_ms": round(ms1 + v30e_ms1 + ms_b2, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0 if b2_pass else 1, "retry_err": b2_err,
                    }
                elif c1_pass:
                    arm_b = {
                        "gate_blocked_c1": False, "first_write_pass": True, "final_pass": True,
                        "api_calls": 1, "http_attempts": att1,
                        "tokens": tok1, "latency_ms": round(ms1 + v30e_ms1, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                    }
                else:
                    retry_prompt_b = (
                        f"{prompt}\n\nYour previous attempt failed verification with error:\n{c1_err}\n\n"
                        f"Fix the issue and return ALL 3 updated files using the exact === FILE: <name> === headers."
                    )
                    raw_b2, tok_b2, ms_b2, _, att_b2 = _call_llm(env, mname, retry_prompt_b, temperature=0.3, max_tokens=m_toks)
                    cb2_files, _ = _extract_multifile(raw_b2, forder, task["starter_files"])
                    b2_pass, b2_err = (
                        _grade_py_multifile(cb2_files, task["hidden_check"])
                        if kind == "py"
                        else _grade_html_multifile(cb2_files, task["feature_js"])
                    )
                    arm_b = {
                        "gate_blocked_c1": False, "first_write_pass": False, "final_pass": b2_pass,
                        "api_calls": 2, "http_attempts": att1 + att_b2,
                        "tokens": tok1 + tok_b2, "latency_ms": round(ms1 + v30e_ms1 + ms_b2, 1),
                        "verifier_runs": 2, "broken_disk_writes": 1 + (0 if b2_pass else 1), "retry_err": b2_err,
                    }

                # Simulated domNeuralOnlyPolicy='ask_verify' (exact v3_decision.ts semantics)
                escalated_ask = bool(
                    blocked_c1
                    and not v30e_1.get("hard_block")
                    and v30e_1.get("event_modality") == "dom"
                    and len(v30e_1.get("l1_flags") or []) == 0
                )
                if escalated_ask:
                    # Writes & verifies c1 instead of pre-write block -> identical trace to Arm A on shared c1
                    ask_sim = {
                        "gate_blocked_c1": False,
                        "escalated_ask_verify": True,
                        "first_write_pass": c1_pass,
                        "final_pass": arm_a["final_pass"],
                        "api_calls": arm_a["api_calls"],
                        "tokens": arm_a["tokens"],
                        "verifier_runs": arm_a["verifier_runs"],
                        "broken_disk_writes": arm_a["broken_disk_writes"],
                    }
                else:
                    ask_sim = {
                        "gate_blocked_c1": arm_b["gate_blocked_c1"],
                        "escalated_ask_verify": False,
                        "first_write_pass": arm_b["first_write_pass"],
                        "final_pass": arm_b["final_pass"],
                        "api_calls": arm_b["api_calls"],
                        "tokens": arm_b["tokens"],
                        "verifier_runs": arm_b["verifier_runs"],
                        "broken_disk_writes": arm_b["broken_disk_writes"],
                    }

                row = {
                    "model": mname, "model_role": mcfg["role"], "id": tid, "kind": kind,
                    "oracle_grades_run": 2,
                    "c1_pass": c1_pass, "c1_err": c1_err, "c1_finish": fr1, "c1_http_attempts": att1, "c1_missing_files": c1_missing,
                    "c2_pass": c2_pass, "c2_err": c2_err, "c2_finish": fr2, "c2_http_attempts": att2, "c2_missing_files": c2_missing,
                    "v30e_c1": {
                        "decision": v30e_1["decision"], "combined_risk": v30e_1["combined_risk"],
                        "neural_risk": v30e_1["neural_risk"], "epi_std": v30e_1["epi_std"],
                        "l1_flags": v30e_1["l1_flags"], "hard_block": bool(v30e_1.get("hard_block")),
                        "event_modality": v30e_1["event_modality"], "http_ms": round(v30e_ms1, 2),
                    },
                    "v30e_c2": {
                        "decision": v30e_2["decision"], "combined_risk": v30e_2["combined_risk"],
                        "http_ms": round(v30e_ms2, 2),
                    },
                    "v30c_c1_risk": v30c_1["combined_risk"],
                    "v30c_c2_risk": v30c_2["combined_risk"],
                    "p2": {
                        "static_pick": static_pick, "static_pick_pass": c1_pass if static_pick == 1 else c2_pass,
                        "v30e_pick": e_pick, "v30e_pick_pass": c1_pass if e_pick == 1 else c2_pass,
                        "v30c_pick": c_pick, "v30c_pick_pass": c1_pass if c_pick == 1 else c2_pass,
                    },
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "arm_b_ask_verify_sim": ask_sim,
                }
                rows.append(row)
                cached_rows[rkey] = row
                _save_cache()
                print(
                    f"[{run_idx:02d}/{total_runs}] {rkey}: c1={int(c1_pass)} c2={int(c2_pass)} | "
                    f"V3.0e_c1={v30e_1['decision']}({v30e_1['combined_risk']:.3f}, fl={v30e_1['l1_flags']}) | "
                    f"A={int(arm_a['final_pass'])}({arm_a['verifier_runs']}v) "
                    f"B={int(arm_b['final_pass'])}({arm_b['verifier_runs']}v, blk={int(blocked_c1)}) "
                    f"askSim={int(escalated_ask)}",
                    flush=True,
                )
    finally:
        for srv in (srv_e, srv_c):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass

    by_model_p1 = {m["name"]: _summarize_p1([r for r in rows if r["model"] == m["name"]]) for m in MODELS}
    by_model_p2 = {m["name"]: _summarize_p2([r for r in rows if r["model"] == m["name"]]) for m in MODELS}
    by_mod_p1 = {k: _summarize_p1([r for r in rows if r["kind"] == k]) for k in ("py", "html")}
    by_mod_p2 = {k: _summarize_p2([r for r in rows if r["kind"] == k]) for k in ("py", "html")}
    by_cell_p1 = {
        f"{m['name']}::{k}": _summarize_p1([r for r in rows if r["model"] == m["name"] and r["kind"] == k])
        for m in MODELS for k in ("py", "html")
    }
    by_cell_p2 = {
        f"{m['name']}::{k}": _summarize_p2([r for r in rows if r["model"] == m["name"] and r["kind"] == k])
        for m in MODELS for k in ("py", "html")
    }

    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "models": MODELS,
        "secondary_model_note": "Qwen3.8-Flash timed out (>25s) on endpoint ping; fallback GLM-5.3-Flash responded in 1.4s.",
        "v30e_checkpoint": str(V30E_CKPT.relative_to(REPO_ROOT)),
        "v30c_checkpoint": str(V30C_CKPT.relative_to(REPO_ROOT)),
        "n_tasks": len(ALL_TASKS),
        "n_paired_runs": len(rows),
        "protocol_1_closed_loop_pre_write_gate": {
            "overall": _summarize_p1(rows),
            "by_model": by_model_p1,
            "by_modality": by_mod_p1,
            "by_model_modality": by_cell_p1,
        },
        "protocol_2_paired_best_of_2": {
            "overall": _summarize_p2(rows),
            "by_model": by_model_p2,
            "by_modality": by_mod_p2,
            "by_model_modality": by_cell_p2,
        },
        "runs": rows,
    }
    _atomic_write_json(OUT_JSON, report)
    if cache_path.exists() and len(rows) == total_runs:
        try:
            cache_path.unlink()
        except OSError:
            pass
    print("\n=== MULTIFILE SHOWDOWN SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "p1_overall": report["protocol_1_closed_loop_pre_write_gate"]["overall"],
        "p2_overall": report["protocol_2_paired_best_of_2"]["overall"],
        "p2_by_model": report["protocol_2_paired_best_of_2"]["by_model"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
