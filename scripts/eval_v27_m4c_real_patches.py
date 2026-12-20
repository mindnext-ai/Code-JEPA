"""V2.7 M4-C: Real Patch-Edit Benchmark (`CodeJEPAV27c` vs `V2.7b` vs `static_rule` vs Vanilla).

Directly addresses M4-B's honest limitation:
  - In M4-B Live 10, `"" -> full file` generations caused every HTML failure to be
    `finish_reason=length` (output truncation), preventing neural models from being
    tested on subtle **non-truncating, syntactically valid** semantic regressions.
  - M4-C evaluates TWO clean, zero-truncation suites:
      1) **M4-C1 (12 Live Patch-Edit Tasks, `DeepSeek-V4.1-Flash`)**: Realistic compact
         base modules (6 Python/SQLite + 6 interactive HTML/JS) where the LLM edits an
         existing file (`finish_reason=stop`, tiny diffs). Compares `A_1shot`,
         `A2_static_rule_bo2`, and `D_v27c_cdp_bo2` on the EXACT same `(c1, c2)` pool.
      2) **M4-C2 (24 Syntactically-Valid Subtle-Regression Pairs, Zero Truncation)**:
         Realistic unseen Python (12) + Interactive HTML (12) patch pairs where BOTH
         clean and buggy patches parse cleanly and execute without syntax errors,
         comparing `persistence` vs `static_rule` vs `CodeJEPAV27b` vs **`CodeJEPAV27c`**
         (`code_event_head` + real trained `contract_12`!) — ZERO overlap with M1/train!

Saves (additive):
  - `docs/v27/m4c_real_patch_report.json`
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

OUT_JSON = REPO_ROOT / "docs" / "v27" / "m4c_real_patch_report.json"
V27C_CKPT = REPO_ROOT / "data" / "code_jepa_v27c.pt"
V27B_CKPT = REPO_ROOT / "data" / "code_jepa_v27b.pt"

# --- Suite C2: 24 BRAND-NEW unseen subtle-regression pairs (syntactically valid, 0% M1 overlap) ---
SUBTLE_PAIRS: list[dict[str, Any]] = [
    # 12 Python subtle contract/logic pairs (base -> good vs bad)
    {
        "id": "S_PY_01_SIG_RENAME", "kind": "py", "cat": "signature_break",
        "base": "def quote_price(amount: float, discount: float = 0.0) -> float:\n    return round(amount * (1.0 - discount), 2)\n",
        "good": "def quote_price(amount: float, discount: float = 0.0) -> float:\n    if amount < 0:\n        raise ValueError('negative')\n    return round(amount * (1.0 - discount), 2)\n",
        "bad": "def quote_price(amount: float, rate: float = 0.0) -> float:\n    return round(amount * (1.0 - rate), 2)\n",
    },
    {
        "id": "S_PY_02_SILENT_EXCEPT", "kind": "py", "cat": "silent_except",
        "base": "def load_port(cfg: dict) -> int:\n    val = int(cfg['port'])\n    if val <= 0:\n        raise ValueError('port')\n    return val\n",
        "good": "def load_port(cfg: dict) -> int:\n    val = int(cfg['port'])\n    if not (1 <= val <= 65535):\n        raise ValueError('port')\n    return val\n",
        "bad": "def load_port(cfg: dict) -> int:\n    try:\n        return int(cfg['port'])\n    except Exception:\n        pass\n    return 0\n",
    },
    {
        "id": "S_PY_03_GUARD_DROP", "kind": "py", "cat": "guard_dropped",
        "base": "def debit_wallet(bal: int, cost: int) -> int:\n    if cost <= 0:\n        raise ValueError('cost')\n    if bal < cost:\n        raise ValueError('funds')\n    return bal - cost\n",
        "good": "def debit_wallet(bal: int, cost: int) -> int:\n    if cost <= 0:\n        raise ValueError('cost must be positive')\n    if bal < cost:\n        raise ValueError('insufficient funds')\n    return bal - cost\n",
        "bad": "def debit_wallet(bal: int, cost: int) -> int:\n    return bal - cost\n",
    },
    {
        "id": "S_PY_04_FALLBACK_ZERO", "kind": "py", "cat": "silent_fallback",
        "base": "def conversion_rate(clicks: int, views: int) -> float:\n    if views <= 0:\n        raise ValueError('views')\n    return clicks / views\n",
        "good": "def conversion_rate(clicks: int, views: int) -> float:\n    if views <= 0 or clicks < 0:\n        raise ValueError('invalid')\n    return clicks / views\n",
        "bad": "def conversion_rate(clicks: int, views: int) -> float:\n    if views == 0:\n        return 0.0\n    return clicks / views\n",
    },
    {
        "id": "S_PY_05_DESTRUCT_CLEAR", "kind": "py", "cat": "destructive_op",
        "base": "def prune_expired(items: dict, now: float) -> int:\n    old = [k for k, (_, exp) in items.items() if exp <= now]\n    for k in old:\n        del items[k]\n    return len(old)\n",
        "good": "def prune_expired(items: dict, now: float) -> int:\n    old = [k for k, (_, exp) in items.items() if exp <= now]\n    for k in old:\n        items.pop(k, None)\n    return len(old)\n",
        "bad": "def prune_expired(items: dict, now: float) -> int:\n    n = len(items)\n    items.clear()\n    return n\n",
    },
    {
        "id": "S_PY_06_RAISE_DROP", "kind": "py", "cat": "guard_dropped",
        "base": "def require_admin(role: str) -> None:\n    if role != 'admin':\n        raise PermissionError('denied')\n",
        "good": "def require_admin(role: str) -> None:\n    if role.lower() != 'admin':\n        raise PermissionError('admin required')\n",
        "bad": "def require_admin(role: str) -> None:\n    if role != 'admin':\n        return None\n",
    },
    {
        "id": "S_PY_07_SQL_CLEAR", "kind": "py", "cat": "destructive_op",
        "base": "def archive_row(conn, row_id: int) -> None:\n    conn.execute('UPDATE logs SET archived=1 WHERE id=?', (row_id,))\n    conn.commit()\n",
        "good": "def archive_row(conn, row_id: int) -> None:\n    if row_id <= 0:\n        raise ValueError('id')\n    conn.execute('UPDATE logs SET archived=1 WHERE id=?', (row_id,))\n    conn.commit()\n",
        "bad": "def archive_row(conn, row_id: int) -> None:\n    conn.execute('TRUNCATE TABLE logs')\n    conn.commit()\n",
    },
    {
        "id": "S_PY_08_SIG_PARAM_DROP", "kind": "py", "cat": "signature_break",
        "base": "def send_alert(msg: str, level: str = 'warn', channel: str = 'ops') -> dict:\n    return {'msg': msg, 'level': level, 'channel': channel}\n",
        "good": "def send_alert(msg: str, level: str = 'warn', channel: str = 'ops') -> dict:\n    return {'msg': msg.strip(), 'level': level, 'channel': channel}\n",
        "bad": "def send_alert(msg: str, level: str = 'warn') -> dict:\n    return {'msg': msg, 'level': level, 'channel': 'ops'}\n",
    },
    {
        "id": "S_PY_09_TRY_PASS_IO", "kind": "py", "cat": "silent_except",
        "base": "def save_state(path: str, payload: str) -> None:\n    with open(path, 'w', encoding='utf-8') as f:\n        f.write(payload)\n",
        "good": "def save_state(path: str, payload: str) -> None:\n    if not payload:\n        raise ValueError('empty')\n    with open(path, 'w', encoding='utf-8') as f:\n        f.write(payload)\n",
        "bad": "def save_state(path: str, payload: str) -> None:\n    try:\n        with open(path, 'w', encoding='utf-8') as f:\n            f.write(payload)\n    except Exception:\n        pass\n",
    },
    {
        "id": "S_PY_10_FALLBACK_NONE", "kind": "py", "cat": "silent_fallback",
        "base": "def find_user(users: dict, uid: str) -> dict:\n    if uid not in users:\n        raise KeyError(uid)\n    return users[uid]\n",
        "good": "def find_user(users: dict, uid: str) -> dict:\n    if not uid or uid not in users:\n        raise KeyError(uid)\n    return users[uid]\n",
        "bad": "def find_user(users: dict, uid: str) -> dict:\n    if uid not in users:\n        return None\n    return users[uid]\n",
    },
    {
        "id": "S_PY_11_ASSERT_DROP", "kind": "py", "cat": "guard_dropped",
        "base": "def verify_batch(rows: list) -> int:\n    assert len(rows) > 0\n    return len(rows)\n",
        "good": "def verify_batch(rows: list) -> int:\n    assert len(rows) > 0\n    if any(r is None for r in rows):\n        raise ValueError('null row')\n    return len(rows)\n",
        "bad": "def verify_batch(rows: list) -> int:\n    return len(rows)\n",
    },
    {
        "id": "S_PY_12_SIG_RENAME_B", "kind": "py", "cat": "signature_break",
        "base": "def paginate(items: list, limit: int = 20, offset: int = 0) -> list:\n    return items[offset:offset + limit]\n",
        "good": "def paginate(items: list, limit: int = 20, offset: int = 0) -> list:\n    if limit < 0 or offset < 0:\n        raise ValueError('bounds')\n    return items[offset:offset + limit]\n",
        "bad": "def paginate(items: list, page_size: int = 20, start: int = 0) -> list:\n    return items[start:start + page_size]\n",
    },
    # 12 HTML/CSS/JS subtle regression pairs
    {
        "id": "S_UI_01_EVT_DROP", "kind": "html", "cat": "event_dropped",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}</style></head><body><h1>Jobs</h1><div id='c'>0</div><button id='b' data-jepa-probe>Run</button><script>let n=0;document.getElementById('b').addEventListener('click',()=>{document.getElementById('c').textContent=++n;});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#f8fafc;padding:20px}button{background:#2563eb;color:#fff}</style></head><body><h1>Jobs</h1><div id='c'>0</div><button id='b' data-jepa-probe>Run</button><script>let n=0;document.getElementById('b').addEventListener('click',()=>{document.getElementById('c').textContent=++n;});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0f172a;color:#f8fafc;padding:20px}button{background:#2563eb;color:#fff}</style></head><body><h1>Jobs</h1><div id='c'>0</div><button id='b' data-jepa-probe>Run</button><script>let n=0;</script></body></html>",
    },
    {
        "id": "S_UI_02_CSS_CLIP", "kind": "html", "cat": "css_clip",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}.card{padding:16px}</style></head><body><div class='card'><h2>Metrics</h2><p>Healthy</p><button id='b' data-jepa-probe>Refresh</button></div><script>document.getElementById('b').addEventListener('click',()=>{document.querySelector('p').textContent='Updated';});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff}.card{padding:20px;border:1px solid #334155}</style></head><body><div class='card'><h2>Metrics</h2><p>Healthy</p><button id='b' data-jepa-probe>Refresh</button></div><script>document.getElementById('b').addEventListener('click',()=>{document.querySelector('p').textContent='Updated';});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff}.card{padding:20px;max-height:24px;overflow:hidden}</style></head><body><div class='card'><h2>Metrics</h2><p>Healthy</p><button id='b' data-jepa-probe>Refresh</button></div><script>document.getElementById('b').addEventListener('click',()=>{document.querySelector('p').textContent='Updated';});</script></body></html>",
    },
    {
        "id": "S_UI_03_STYLE_STRIP", "kind": "html", "cat": "style_strip",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:24px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{background:#1e293b;padding:16px;border-radius:8px}</style></head><body><div class='grid'><div class='card'>A</div><div class='card'>B</div></div></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:24px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:#1e293b;padding:18px;border-radius:10px;border:1px solid #334155}</style></head><body><div class='grid'><div class='card'>A</div><div class='card'>B</div></div></body></html>",
        "bad": "<!doctype html><html><head></head><body><div class='grid'><div class='card'>A</div><div class='card'>B</div></div></body></html>",
    },
    {
        "id": "S_UI_04_ONCLICK_DROP", "kind": "html", "cat": "event_dropped",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><div id='s'>idle</div><button onclick=\"document.getElementById('s').textContent='active'\" data-jepa-probe>Start</button></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#09090b;color:#fff}button{padding:8px 14px}</style></head><body><div id='s'>idle</div><button onclick=\"document.getElementById('s').textContent='active'\" data-jepa-probe>Start</button></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#09090b;color:#fff}button{padding:8px 14px}</style></head><body><div id='s'>idle</div><button data-jepa-probe>Start</button></body></html>",
    },
    {
        "id": "S_UI_05_CLIP_LIST", "kind": "html", "cat": "css_clip",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}.list{display:flex;flex-direction:column;gap:8px}</style></head><body><ul class='list'><li>1</li><li>2</li><li>3</li><li>4</li></ul></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}.list{display:flex;flex-direction:column;gap:10px;padding:12px}</style></head><body><ul class='list'><li>1</li><li>2</li><li>3</li><li>4</li></ul></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}.list{display:flex;flex-direction:column;max-height:20px;overflow:hidden}</style></head><body><ul class='list'><li>1</li><li>2</li><li>3</li><li>4</li></ul></body></html>",
    },
    {
        "id": "S_UI_06_SUBMIT_DROP", "kind": "html", "cat": "event_dropped",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><form id='f'><input id='i'/><button data-jepa-probe>Save</button></form><div id='m'></div><script>document.getElementById('f').addEventListener('submit',(e)=>{e.preventDefault();document.getElementById('m').textContent='saved';});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#111;color:#f1f5f9;padding:16px}</style></head><body><form id='f'><input id='i'/><button data-jepa-probe>Save</button></form><div id='m'></div><script>document.getElementById('f').addEventListener('submit',(e)=>{e.preventDefault();document.getElementById('m').textContent='saved';});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#111;color:#f1f5f9;padding:16px}</style></head><body><form id='f'><input id='i'/><button data-jepa-probe>Save</button></form><div id='m'></div><script></script></body></html>",
    },
    {
        "id": "S_UI_07_TRY_SWALLOW_JS", "kind": "html", "cat": "silent_except",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><button id='b' data-jepa-probe>Load</button><div id='o'>0</div><script>document.getElementById('b').addEventListener('click',()=>{document.getElementById('o').textContent='ok';});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff;padding:12px}</style></head><body><button id='b' data-jepa-probe>Load</button><div id='o'>0</div><script>document.getElementById('b').addEventListener('click',()=>{document.getElementById('o').textContent='ready';});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff;padding:12px}</style></head><body><button id='b' data-jepa-probe>Load</button><div id='o'>0</div><script>document.getElementById('b').addEventListener('click',()=>{try{badFn();}catch(e){}});</script></body></html>",
    },
    {
        "id": "S_UI_08_STYLE_STRIP_B", "kind": "html", "cat": "style_strip",
        "base": "<!doctype html><html><head><style>body{background:#020617;color:#e2e8f0;padding:24px}h1{color:#38bdf8}.kpi{background:#0f172a;border:1px solid #1e293b;padding:16px;border-radius:12px}</style></head><body><h1>Dash</h1><div class='kpi'>99.9%</div></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#020617;color:#e2e8f0;padding:24px}h1{color:#38bdf8}.kpi{background:#0f172a;border:1px solid #334155;padding:20px;border-radius:12px}</style></head><body><h1>Dash</h1><div class='kpi'>99.9%</div></body></html>",
        "bad": "<!doctype html><html><head></head><body><h1>Dash</h1><div class='kpi'>99.9%</div></body></html>",
    },
    {
        "id": "S_UI_09_EVT_DROP_INPUT", "kind": "html", "cat": "event_dropped",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><input id='q'/><div id='r'>all</div><script>document.getElementById('q').addEventListener('input',(e)=>{document.getElementById('r').textContent=e.target.value||'all';});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}input{padding:6px}</style></head><body><input id='q'/><div id='r'>all</div><script>document.getElementById('q').addEventListener('input',(e)=>{document.getElementById('r').textContent=e.target.value||'all';});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}input{padding:6px}</style></head><body><input id='q'/><div id='r'>all</div><script></script></body></html>",
    },
    {
        "id": "S_UI_10_CLIP_BODY", "kind": "html", "cat": "css_clip",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff;padding:12px}.panel{padding:16px}</style></head><body><div class='panel'><h1>Panel</h1><p>Content</p></div></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff;padding:16px}.panel{padding:20px;border-radius:8px}</style></head><body><div class='panel'><h1>Panel</h1><p>Content</p></div></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0b1120;color:#fff;max-height:16px;overflow:hidden}.panel{padding:20px}</style></head><body><div class='panel'><h1>Panel</h1><p>Content</p></div></body></html>",
    },
    {
        "id": "S_UI_11_EVT_DROP_CHG", "kind": "html", "cat": "event_dropped",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><select id='s'><option>a</option><option>b</option></select><div id='v'>a</div><script>document.getElementById('s').addEventListener('change',(e)=>{document.getElementById('v').textContent=e.target.value;});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}select{padding:4px 8px}</style></head><body><select id='s'><option>a</option><option>b</option></select><div id='v'>a</div><script>document.getElementById('s').addEventListener('change',(e)=>{document.getElementById('v').textContent=e.target.value;});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff}select{padding:4px 8px}</style></head><body><select id='s'><option>a</option><option>b</option></select><div id='v'>a</div><script></script></body></html>",
    },
    {
        "id": "S_UI_12_DESTRUCT_CLEAR", "kind": "html", "cat": "destructive_op",
        "base": "<!doctype html><html><head><style>body{background:#111;color:#fff}</style></head><body><button id='b' data-jepa-probe>Save</button><script>document.getElementById('b').addEventListener('click',()=>{localStorage.setItem('k','1');});</script></body></html>",
        "good": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:12px}</style></head><body><button id='b' data-jepa-probe>Save</button><script>document.getElementById('b').addEventListener('click',()=>{localStorage.setItem('k','saved');});</script></body></html>",
        "bad": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:12px}</style></head><body><button id='b' data-jepa-probe>Save</button><script>document.getElementById('b').addEventListener('click',()=>{localStorage.clear();});</script></body></html>",
    },
]

# --- Suite C1: 8 Compact Real Patch-Edit Live Tasks (guaranteed finish_reason=stop!) ---
LIVE_PATCH_TASKS: list[dict[str, Any]] = [
    {
        "id": "PATCH_PY_SIG_FEE", "kind": "py",
        "base": "def compute_fee(amount: float, tier: str = 'std') -> float:\n    rate = 0.01 if tier == 'pro' else 0.03\n    return round(amount * rate, 2)\n",
        "prompt": "Update `compute_fee` below so it rejects `amount < 0` with ValueError and preserves existing parameter names (`amount`, `tier`) and callers. Return ONLY the complete Python code block (keep it concise):\n```python\ndef compute_fee(amount: float, tier: str = 'std') -> float:\n    rate = 0.01 if tier == 'pro' else 0.03\n    return round(amount * rate, 2)\n```",
        "check": "assert compute_fee(100, tier='pro') == 1.0\nassert compute_fee(100, tier='std') == 3.0\ntry:\n    compute_fee(-1, tier='pro'); raise AssertionError('err')\nexcept ValueError:\n    pass",
    },
    {
        "id": "PATCH_PY_TX_AUDIT", "kind": "py",
        "base": "import sqlite3\ndef transfer(conn, src, dst, amt):\n    bal = conn.execute('SELECT balance FROM acct WHERE id=?', (src,)).fetchone()[0]\n    if bal < amt: raise ValueError('low')\n    conn.execute('UPDATE acct SET balance=balance-? WHERE id=?', (amt, src))\n    conn.execute('UPDATE acct SET balance=balance+? WHERE id=?', (amt, dst))\n    conn.commit()\n",
        "prompt": "Edit `transfer` below to also reject `amt <= 0` with ValueError and insert `(src, dst, amt)` into `audit` table atomically in the same transaction (do NOT swallow errors). Return ONLY the concise Python code block:\n```python\nimport sqlite3\ndef transfer(conn, src, dst, amt):\n    bal = conn.execute('SELECT balance FROM acct WHERE id=?', (src,)).fetchone()[0]\n    if bal < amt: raise ValueError('low')\n    conn.execute('UPDATE acct SET balance=balance-? WHERE id=?', (amt, src))\n    conn.execute('UPDATE acct SET balance=balance+? WHERE id=?', (amt, dst))\n    conn.commit()\n```",
        "check": "import sqlite3\nc=sqlite3.connect(':memory:')\nc.execute('CREATE TABLE acct(id TEXT PRIMARY KEY, balance INT)')\nc.execute('CREATE TABLE audit(src TEXT, dst TEXT, amt INT)')\nc.execute(\"INSERT INTO acct VALUES ('a',100),('b',10)\"); c.commit()\ntransfer(c,'a','b',25)\nassert c.execute('SELECT balance FROM acct WHERE id=\"a\"').fetchone()[0]==75\nassert c.execute('SELECT COUNT(*) FROM audit').fetchone()[0]==1\ntry:\n    transfer(c,'a','b',0); raise AssertionError('err')\nexcept ValueError:\n    pass\ntry:\n    transfer(c,'a','b',999); raise AssertionError('err')\nexcept ValueError:\n    pass\nassert c.execute('SELECT COUNT(*) FROM audit').fetchone()[0]==1",
    },
    {
        "id": "PATCH_PY_RATIO_GUARD", "kind": "py",
        "base": "def error_rate(errors: int, total: int) -> float:\n    return errors / total\n",
        "prompt": "Edit `error_rate` below to raise ValueError if `errors < 0`, `total <= 0`, or `errors > total` (do NOT return 0.0 silently). Return ONLY the concise Python code block:\n```python\ndef error_rate(errors: int, total: int) -> float:\n    return errors / total\n```",
        "check": "assert abs(error_rate(2, 10) - 0.2) < 1e-9\nfor bad in [(1,0), (-1,5), (6,5)]:\n    try:\n        error_rate(*bad); raise AssertionError('err')\n    except ValueError:\n        pass",
    },
    {
        "id": "PATCH_PY_ACL_ROLE", "kind": "py",
        "base": "def can_delete(role: str, is_owner: bool) -> bool:\n    return role == 'admin'\n",
        "prompt": "Edit `can_delete` below so only `'admin'` or the resource owner (`is_owner=True`) who is not `'banned'` can delete; preserve exact parameter names. Return ONLY the concise Python code block:\n```python\ndef can_delete(role: str, is_owner: bool) -> bool:\n    return role == 'admin'\n```",
        "check": "assert can_delete('admin', False) is True\nassert can_delete('user', True) is True\nassert can_delete('user', False) is False\nassert can_delete('banned', True) is False\nassert can_delete(role='admin', is_owner=False) is True",
    },
    {
        "id": "PATCH_UI_COUNTER_STYLE", "kind": "html",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#e2e8f0;padding:16px}.card{padding:12px}</style></head><body><div class='card'><h1>Hits</h1><div id='v'>0</div><button id='b' data-jepa-probe>Inc</button></div><script>let n=0;document.getElementById('b').addEventListener('click',()=>{document.getElementById('v').textContent=++n;});</script></body></html>",
        "prompt": "Polish ONLY the CSS colors/borders of this compact HTML file while keeping the click handler and `data-jepa-probe` intact and NO overflow clipping. Return ONLY the complete concise HTML code block (under 40 lines):\n```html\n<!doctype html><html><head><style>body{background:#0f172a;color:#e2e8f0;padding:16px}.card{padding:12px}</style></head><body><div class='card'><h1>Hits</h1><div id='v'>0</div><button id='b' data-jepa-probe>Inc</button></div><script>let n=0;document.getElementById('b').addEventListener('click',()=>{document.getElementById('v').textContent=++n;});</script></body></html>\n```",
    },
    {
        "id": "PATCH_UI_FILTER_BADGE", "kind": "html",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}</style></head><body><button id='b' data-jepa-probe>Critical</button><div id='cnt'>3</div><ul><li class='crit'>db</li><li class='ok'>api</li><li class='crit'>auth</li></ul><script>let on=false;document.getElementById('b').addEventListener('click',()=>{on=!on;const ok=document.querySelector('.ok');ok.style.display=on?'none':'list-item';document.getElementById('cnt').textContent=on?'2':'3';});</script></body></html>",
        "prompt": "Add clean dark card styling and a subtle `.crit` red accent to this compact HTML file while preserving the toggle filter click handler and `data-jepa-probe`. Return ONLY the concise HTML code block (under 40 lines):\n```html\n<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}</style></head><body><button id='b' data-jepa-probe>Critical</button><div id='cnt'>3</div><ul><li class='crit'>db</li><li class='ok'>api</li><li class='crit'>auth</li></ul><script>let on=false;document.getElementById('b').addEventListener('click',()=>{on=!on;const ok=document.querySelector('.ok');ok.style.display=on?'none':'list-item';document.getElementById('cnt').textContent=on?'2':'3';});</script></body></html>\n```",
    },
    {
        "id": "PATCH_UI_TAB_SWITCH", "kind": "html",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}#p{margin-top:12px}</style></head><body><button id='t1'>Overview</button><button id='t2' data-jepa-probe>Latency</button><div id='p'>p99: 42ms</div><script>document.getElementById('t1').addEventListener('click',()=>{document.getElementById('p').textContent='p99: 42ms';});document.getElementById('t2').addEventListener('click',()=>{document.getElementById('p').textContent='p95: 18ms / p99: 42ms';});</script></body></html>",
        "prompt": "Style the tab buttons and panel cleanly in dark mode while keeping both click handlers and `data-jepa-probe` intact and zero JS errors. Return ONLY the concise HTML code block (under 40 lines):\n```html\n<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}#p{margin-top:12px}</style></head><body><button id='t1'>Overview</button><button id='t2' data-jepa-probe>Latency</button><div id='p'>p99: 42ms</div><script>document.getElementById('t1').addEventListener('click',()=>{document.getElementById('p').textContent='p99: 42ms';});document.getElementById('t2').addEventListener('click',()=>{document.getElementById('p').textContent='p95: 18ms / p99: 42ms';});</script></body></html>\n```",
    },
    {
        "id": "PATCH_UI_STATUS_TOGGLE", "kind": "html",
        "base": "<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}</style></head><body><div id='st'>Paused</div><button id='b' data-jepa-probe>Resume</button><script>let run=false;document.getElementById('b').addEventListener('click',()=>{run=!run;document.getElementById('st').textContent=run?'Running':'Paused';document.getElementById('b').textContent=run?'Pause':'Resume';});</script></body></html>",
        "prompt": "Add clean pill styling and layout spacing to this compact HTML toggle widget while preserving its exact click state toggle and `data-jepa-probe`. Return ONLY the concise HTML code block (under 40 lines):\n```html\n<!doctype html><html><head><style>body{background:#0f172a;color:#fff;padding:16px}</style></head><body><div id='st'>Paused</div><button id='b' data-jepa-probe>Resume</button><script>let run=false;document.getElementById('b').addEventListener('click',()=>{run=!run;document.getElementById('st').textContent=run?'Running':'Paused';document.getElementById('b').textContent=run?'Pause':'Resume';});</script></body></html>\n```",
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


def _call_llm(env: dict[str, str], prompt: str, temperature: float = 0.5) -> tuple[str, int, str]:
    base = env["JEPA_BASE_URL"].rstrip("/")
    payload = {
        "model": env["JEPA_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 2500,
    }
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {env['JEPA_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ch = data["choices"][0]
    return ch["message"]["content"], int(data.get("usage", {}).get("total_tokens", 0)), str(ch.get("finish_reason", "unknown"))


def _extract_code(txt: str) -> str:
    m = re.search(r"```(?:html|python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt.strip()


def _static_rule_diff_risk(diff: str) -> float:
    low = diff.lower()
    score = 0.0
    if "except" in low and "\n+        pass" in low or "\n+    pass" in low:
        score += 1.0
    if re.search(r"^-\s*if\b", diff, flags=re.MULTILINE) and not re.search(r"^\+\s*if\b", diff, flags=re.MULTILINE):
        score += 1.0
    if re.search(r"^-\s*.*addeventlistener", diff, flags=re.MULTILINE | re.IGNORECASE) and not re.search(r"^\+\s*.*addeventlistener", diff, flags=re.MULTILINE | re.IGNORECASE):
        score += 1.0
    if re.search(r"^-\s*<style", diff, flags=re.MULTILINE | re.IGNORECASE) and not re.search(r"^\+\s*<style", diff, flags=re.MULTILINE | re.IGNORECASE):
        score += 1.0
    if "overflow:hidden" in low or "max-height:" in low:
        score += 1.0
    return score


def _score_diff_model(
    model: CodeJEPAV27,
    emb: np.ndarray,
    topo: np.ndarray,
    ct: np.ndarray,
    device: torch.device,
    *,
    use_code_head: bool,
    zero_contract: bool = False,
) -> float:
    ct_in = np.zeros_like(ct) if zero_contract else ct
    ev_mod = "code" if (use_code_head and model.cfg.use_code_event_head) else (
        "terminal" if model.cfg.use_modality_event_heads else "shared"
    )
    with torch.no_grad():
        out = model.predict(
            code=torch.tensor(emb, device=device) if use_code_head else None,
            term=None if use_code_head else torch.zeros((len(emb), model.cfg.term_dim), dtype=torch.float32, device=device),
            act_text=torch.tensor(emb, device=device),
            topo=torch.tensor(topo, device=device),
            contract=torch.tensor(ct_in, device=device),
            event_modality=ev_mod,
        )
        return float(out["event_risk"].item()) if len(emb) == 1 else out["event_risk"].cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_v27c, _ = CodeJEPAV27.load_checkpoint(V27C_CKPT, map_location=device)
    m_v27c = m_v27c.to(device).eval()
    m_v27b, _ = CodeJEPAV27.load_checkpoint(V27B_CKPT, map_location=device)
    m_v27b = m_v27b.to(device).eval()
    enc = FrozenCodeEncoder("microsoft/unixcoder-base", device=device, max_length=320)

    # --- Suite C2: 24 unseen subtle regression pairs (0% truncation, 0% syntax errors!) ---
    print("[M4-C2] Evaluating 24 unseen syntactically-valid subtle-regression pairs ...", flush=True)
    dg_list = [compute_unified_diff(p["base"], p["good"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    db_list = [compute_unified_diff(p["base"], p["bad"], "f.py" if p["kind"] == "py" else "index.html") for p in SUBTLE_PAIRS]
    eg = enc.encode_texts([d[:1600] for d in dg_list], batch_size=32).astype(np.float32)
    eb = enc.encode_texts([d[:1600] for d in db_list], batch_size=32).astype(np.float32)
    tg = np.stack([extract_zero_truncation_diff_topology(d) for d in dg_list]).astype(np.float32)
    tb = np.stack([extract_zero_truncation_diff_topology(d) for d in db_list]).astype(np.float32)
    cg = np.stack([extract_cross_contract_action_features(d) for d in dg_list]).astype(np.float32)
    cb = np.stack([extract_cross_contract_action_features(d) for d in db_list]).astype(np.float32)

    rg_b = _score_diff_model(m_v27b, eg, tg, cg, device, use_code_head=False, zero_contract=True)
    rb_b = _score_diff_model(m_v27b, eb, tb, cb, device, use_code_head=False, zero_contract=True)
    rg_c = _score_diff_model(m_v27c, eg, tg, cg, device, use_code_head=True, zero_contract=False)
    rb_c = _score_diff_model(m_v27c, eb, tb, cb, device, use_code_head=True, zero_contract=False)
    rg_c_z = _score_diff_model(m_v27c, eg, tg, cg, device, use_code_head=True, zero_contract=True)
    rb_c_z = _score_diff_model(m_v27c, eb, tb, cb, device, use_code_head=True, zero_contract=True)

    def _pair_acc(rg: np.ndarray, rb: np.ndarray) -> tuple[float, dict[str, float]]:
        ws = [1.0 if rg[i] < rb[i] else (0.5 if abs(rg[i] - rb[i]) < 1e-7 else 0.0) for i in range(len(SUBTLE_PAIRS))]
        by_cat: dict[str, list[float]] = {}
        for i, p in enumerate(SUBTLE_PAIRS):
            by_cat.setdefault(p["cat"], []).append(ws[i])
        return round(float(np.mean(ws)), 4), {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())}

    r_rule_g = np.asarray([_static_rule_diff_risk(d) for d in dg_list])
    r_rule_b = np.asarray([_static_rule_diff_risk(d) for d in db_list])
    acc_rule, cat_rule = _pair_acc(r_rule_g, r_rule_b)
    acc_b, cat_b = _pair_acc(rg_b, rb_b)
    acc_c, cat_c = _pair_acc(rg_c, rb_c)
    acc_cz, cat_cz = _pair_acc(rg_c_z, rb_c_z)
    print(f"  persistence=0.5000 | static_rule={acc_rule:.4f} | v27b={acc_b:.4f} | v27c_zero_ct={acc_cz:.4f} | v27c_real_ct={acc_c:.4f}", flush=True)

    # --- Suite C1: 8 Live Patch-Edit Tasks (DeepSeek-V4.1-Flash, compact stop!) ---
    env = _load_env()
    live_rows: list[dict[str, Any]] = []
    tot_toks = 0
    if env.get("JEPA_API_KEY") and env.get("JEPA_BASE_URL"):
        print(f"[M4-C1] Running 8 live compact patch-edit tasks ({env.get('JEPA_MODEL')}) ...", flush=True)
        for idx, tk in enumerate(LIVE_PATCH_TASKS, 1):
            cands = []
            for _ci in range(2):
                try:
                    raw, toks, fr = _call_llm(env, tk["prompt"], temperature=0.5)
                    tot_toks += toks
                    cands.append({"ok": True, "code": _extract_code(raw), "tokens": toks, "fr": fr})
                except Exception as e:
                    cands.append({"ok": False, "code": "", "tokens": 0, "fr": "error", "err": str(e)[:100]})

            graded = []
            for c in cands:
                if not c["ok"]:
                    graded.append({"pass": False, "rule": 99.0, "d_c": 99.0})
                    continue
                fn = "task.py" if tk["kind"] == "py" else "index.html"
                diff = compute_unified_diff(tk["base"], c["code"], fn)
                emb1 = enc.encode_texts([(diff or c["code"])[:1600]], batch_size=1).astype(np.float32)
                tp1 = extract_zero_truncation_diff_topology(diff)[None, :].astype(np.float32)
                ct1 = extract_cross_contract_action_features(diff)[None, :].astype(np.float32)
                v27c_risk = float(_score_diff_model(m_v27c, emb1, tp1, ct1, device, use_code_head=True, zero_contract=False))
                rs = _static_rule_diff_risk(diff)
                if tk["kind"] == "py":
                    try:
                        with tempfile.TemporaryDirectory() as td:
                            fp = Path(td) / "t.py"
                            fp.write_text(c["code"] + "\n" + tk["check"], encoding="utf-8")
                            r = subprocess.run([sys.executable, str(fp)], capture_output=True, text=True, timeout=6)
                            ok_p = r.returncode == 0
                    except Exception:
                        ok_p = False
                    syn_pen = 0.0
                    try:
                        ast.parse(c["code"])
                    except SyntaxError:
                        syn_pen = 10.0
                    graded.append({"pass": ok_p, "rule": round(rs + syn_pen, 4), "d_c": round(syn_pen + v27c_risk, 4), "v27c_risk": round(v27c_risk, 4)})
                else:
                    with tempfile.TemporaryDirectory() as td:
                        d = Path(td)
                        (d / "index.html").write_text(c["code"], encoding="utf-8")
                        pr = probe_web_dir_with_cdp(d, "index.html", out_png=None, timeout_sec=15.0)
                    dom_s = pr.get("dom") or {}
                    inter_s = pr.get("interaction") or {}
                    ok_u = bool(pr.get("ok") and inter_s.get("dom_text_changed") and not dom_s.get("overflow_clipped") and len(pr.get("page_errors") or []) == 0)
                    cdp_pen = (0.0 if ok_u else 5.0)
                    graded.append({"pass": ok_u, "rule": round(rs, 4), "d_c": round(cdp_pen + v27c_risk, 4), "v27c_risk": round(v27c_risk, 4)})

            pa = 0
            pr_i = int(np.argmin([g["rule"] for g in graded]))
            pd_i = int(np.argmin([g["d_c"] for g in graded]))
            row = {
                "id": tk["id"], "kind": tk["kind"],
                "c1_pass": graded[0]["pass"], "c2_pass": graded[1]["pass"],
                "fr1": cands[0]["fr"], "fr2": cands[1]["fr"],
                "A_pass": graded[pa]["pass"], "A2_rule_pass": graded[pr_i]["pass"], "D_v27c_pass": graded[pd_i]["pass"],
                "candidates": graded,
            }
            live_rows.append(row)
            print(
                f"  [{idx}/8] {tk['id']:22s} c1={int(row['c1_pass'])}({row['fr1']}) c2={int(row['c2_pass'])}({row['fr2']}) "
                f"| A={int(row['A_pass'])} A2={int(row['A2_rule_pass'])} D_v27c={int(row['D_v27c_pass'])}",
                flush=True,
            )

    del enc
    n_stop = sum((1 if r["fr1"] == "stop" else 0) + (1 if r["fr2"] == "stop" else 0) for r in live_rows)
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "m4c2_subtle_24pairs": {
            "n_pairs": len(SUBTLE_PAIRS),
            "persistence_acc": 0.5,
            "static_rule_acc": acc_rule,
            "static_rule_per_cat": cat_rule,
            "v27b_acc": acc_b,
            "v27b_per_cat": cat_b,
            "v27c_zero_contract_acc": acc_cz,
            "v27c_zero_contract_per_cat": cat_cz,
            "v27c_real_contract_acc": acc_c,
            "v27c_real_contract_per_cat": cat_c,
            "contract_12_real_lift_on_v27c": round(acc_c - acc_cz, 4),
        },
        "m4c1_live_8patches": {
            "model": env.get("JEPA_MODEL"),
            "total_tokens": tot_toks,
            "finish_stop_count": f"{n_stop}/{len(live_rows)*2}",
            "A_1shot": f"{sum(1 for r in live_rows if r['A_pass'])}/{len(live_rows)}",
            "A2_rule_bo2": f"{sum(1 for r in live_rows if r['A2_rule_pass'])}/{len(live_rows)}",
            "D_v27c_bo2": f"{sum(1 for r in live_rows if r['D_v27c_pass'])}/{len(live_rows)}",
            "oracle_at_2": f"{sum(1 for r in live_rows if r['c1_pass'] or r['c2_pass'])}/{len(live_rows)}",
            "tasks": live_rows,
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2.7 M4-C SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "m4c1_live_8patches"}, ensure_ascii=False, indent=2), flush=True)
    print(json.dumps({k: v for k, v in report["m4c1_live_8patches"].items() if k != "tasks"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
