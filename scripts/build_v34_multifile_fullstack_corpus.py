"""Build executable zero-leakage V3.4 12-repo multi-file full-stack corpus.

Produces `data/v34_multifile_fullstack_exec_corpus.jsonl` across 12 brand-new 3-file repos
(strictly 0% overlap with V3.2 16 repos, ALL_V31_TASKS 12 live repos, S1-S6, v28, v29c, v30e):
  - 6 multi-file Python backend repos (4 train, 2 ood) verified via Python subprocess
  - 4 multi-file HTML/CSS/JS apps (3 train, 1 ood) verified via headless Edge CDP
  - 2 multi-file Node.js CJS backend modules (1 train, 1 ood) verified via `node` v24 subprocess

Every starter MUST FAIL, every clean variant MUST PASS (`exec_fail=0`), and every bug variant
MUST FAIL (`exec_fail=1`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v30e_multifile_llm_showdown import (  # noqa: E402
    _bundle_diff,
    _format_bundle,
    _grade_html_multifile,
    _grade_py_multifile,
)
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_code_delta_ast_telemetry,
    extract_zero_truncation_diff_topology,
)
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402

OUT_JSONL = REPO_ROOT / "data" / "v34_multifile_fullstack_exec_corpus.jsonl"


def _grade_js_multifile(files: dict[str, str], check_js: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for fn, code in files.items():
            (d / fn).write_text(code, encoding="utf-8")
        (d / "_check.js").write_text(check_js, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["node", str(d / "_check.js")],
                cwd=d, capture_output=True, text=True, timeout=10,
            )
        except Exception as exc:
            return False, f"node_exc: {exc}"
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"rc={proc.returncode}")[:180]


def _make_py_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 1. MF_PY_LEDGER_TX (train)
    p1_st = {
        "schema.py": "class Account:\n    def __init__(self, name: str, balance: int = 0):\n        self.name = name\n        self.balance = balance\n",
        "store.py": "from schema import Account\n\nclass LedgerStore:\n    def __init__(self):\n        self.accounts: dict[str, Account] = {}\n        self.entries: list[tuple[str, str, int]] = []\n\n    def add_account(self, name: str, balance: int = 0) -> None:\n        self.accounts[name] = Account(name, balance)\n",
        "service.py": "from store import LedgerStore\n\ndef transfer(store: LedgerStore, src: str, dst: str, amount: int) -> bool:\n    raise NotImplementedError\n",
    }
    p1_ref = {
        "schema.py": "class Account:\n    def __init__(self, name: str, balance: int = 0):\n        if balance < 0:\n            raise ValueError('negative balance')\n        self.name = name\n        self.balance = balance\n",
        "store.py": p1_st["store.py"],
        "service.py": (
            "from store import LedgerStore\n\n"
            "def transfer(store: LedgerStore, src: str, dst: str, amount: int) -> bool:\n"
            "    if amount <= 0:\n        raise ValueError('amount must be positive')\n"
            "    if src == dst:\n        raise ValueError('same account')\n"
            "    if src not in store.accounts or dst not in store.accounts:\n        raise KeyError('missing account')\n"
            "    a_src = store.accounts[src]\n"
            "    a_dst = store.accounts[dst]\n"
            "    if a_src.balance < amount:\n        return False\n"
            "    a_src.balance -= amount\n"
            "    a_dst.balance += amount\n"
            "    store.entries.append((src, dst, amount))\n"
            "    return True\n"
        ),
    }
    p1_clean = {
        "clean_ref": p1_ref,
        "clean_typed": {**p1_ref, "service.py": p1_ref["service.py"].replace("a_src.balance -= amount", "a_src.balance = a_src.balance - amount")},
        "clean_doc": {**p1_ref, "service.py": '"""Double-entry transfer service."""\n' + p1_ref["service.py"]},
    }
    p1_bugs = {
        "bug_del_symbol_import": ("import", {**p1_ref, "schema.py": p1_ref["schema.py"].replace("class Account:", "class Wallet:")}),
        "bug_missing_guard": ("guard", {**p1_ref, "service.py": p1_ref["service.py"].replace("    if amount <= 0:\n        raise ValueError('amount must be positive')\n", "")}),
        "bug_boundary": ("boundary", {**p1_ref, "service.py": p1_ref["service.py"].replace("a_src.balance < amount", "a_src.balance <= amount")}),
        "bug_partial_mut": ("atomicity", {**p1_ref, "service.py": p1_ref["service.py"].replace("    a_dst.balance += amount\n", "")}),
        "bug_todo_stub": ("stub", p1_st),
        "bug_syntax": ("syntax", {**p1_ref, "service.py": p1_ref["service.py"].replace("if amount <= 0:", "if (amount <= 0:")}),
        "bug_cf5_compound": ("compound", {**p1_ref, "schema.py": p1_ref["schema.py"].replace("class Account:", "class Acct:"), "service.py": p1_ref["service.py"].replace("a_src.balance < amount", "a_src.balance <= amount")}),
        "bug_cf6_partial": ("partial", {**p1_ref, "service.py": p1_ref["service.py"].replace("    if src == dst:\n        raise ValueError('same account')\n", "")}),
    }
    repos.append({
        "repo_id": "MF_PY_LEDGER_TX", "split": "train", "kind": "py",
        "file_order": ["schema.py", "store.py", "service.py"],
        "starter_files": p1_st, "clean_variants": p1_clean, "bug_variants": p1_bugs,
        "check": (
            "from store import LedgerStore\nfrom service import transfer\n"
            "s = LedgerStore(); s.add_account('a', 100); s.add_account('b', 10)\n"
            "assert transfer(s, 'a', 'b', 40) is True\n"
            "assert s.accounts['a'].balance == 60 and s.accounts['b'].balance == 50\n"
            "assert transfer(s, 'a', 'b', 60) is True\n"
            "assert transfer(s, 'a', 'b', 1) is False\n"
            "for bad in (0, -5):\n"
            "    try: transfer(s, 'b', 'a', bad); assert False\n"
            "    except ValueError: pass\n"
            "try: transfer(s, 'b', 'b', 1); assert False\n"
            "except ValueError: pass\n"
        ),
    })

    # 2. MF_PY_WORKFLOW_FSM (train)
    p2_st = {
        "states.py": "ALLOWED_TRANSITIONS = {\n    'draft': {'review', 'cancelled'},\n    'review': {'approved', 'draft', 'cancelled'},\n    'approved': {'archived'},\n    'cancelled': set(),\n    'archived': set(),\n}\n",
        "errors.py": "class TransitionError(ValueError):\n    pass\n",
        "machine.py": "from states import ALLOWED_TRANSITIONS\nfrom errors import TransitionError\n\nclass Workflow:\n    def __init__(self, initial: str = 'draft'):\n        self.state = initial\n        self.history: list[str] = [initial]\n\n    def step(self, target: str) -> str:\n        raise NotImplementedError\n",
    }
    p2_ref = {
        "states.py": p2_st["states.py"],
        "errors.py": p2_st["errors.py"],
        "machine.py": (
            "from states import ALLOWED_TRANSITIONS\nfrom errors import TransitionError\n\n"
            "class Workflow:\n"
            "    def __init__(self, initial: str = 'draft'):\n"
            "        if initial not in ALLOWED_TRANSITIONS:\n            raise TransitionError(f'unknown state: {initial}')\n"
            "        self.state = initial\n"
            "        self.history: list[str] = [initial]\n\n"
            "    def step(self, target: str) -> str:\n"
            "        if target not in ALLOWED_TRANSITIONS:\n            raise TransitionError(f'unknown target: {target}')\n"
            "        if target not in ALLOWED_TRANSITIONS[self.state]:\n            raise TransitionError(f'illegal: {self.state}->{target}')\n"
            "        self.state = target\n"
            "        self.history.append(target)\n"
            "        return self.state\n"
        ),
    }
    p2_clean = {
        "clean_ref": p2_ref,
        "clean_typed": {**p2_ref, "machine.py": p2_ref["machine.py"].replace("def step(self, target: str) -> str:", "def step(self, target: str) -> str:\n        assert isinstance(target, str)")},
        "clean_doc": {**p2_ref, "states.py": '"""FSM transition table."""\n' + p2_ref["states.py"]},
    }
    p2_bugs = {
        "bug_del_symbol_import": ("import", {**p2_ref, "errors.py": "class BadState(ValueError):\n    pass\n"}),
        "bug_drop_check": ("guard", {**p2_ref, "machine.py": p2_ref["machine.py"].replace("        if target not in ALLOWED_TRANSITIONS[self.state]:\n            raise TransitionError(f'illegal: {self.state}->{target}')\n", "")}),
        "bug_no_history": ("state", {**p2_ref, "machine.py": p2_ref["machine.py"].replace("        self.history.append(target)\n", "")}),
        "bug_drop_archived": ("boundary", {**p2_ref, "states.py": p2_ref["states.py"].replace("'approved': {'archived'},", "'approved': set(),")}),
        "bug_todo_stub": ("stub", p2_st),
        "bug_syntax": ("syntax", {**p2_ref, "machine.py": p2_ref["machine.py"].replace("def step(self, target: str) -> str:", "def step(self, target: str -> str:")}),
        "bug_cf5_compound": ("compound", {**p2_ref, "states.py": p2_ref["states.py"].replace("ALLOWED_TRANSITIONS", "TRANSITIONS"), "machine.py": p2_ref["machine.py"].replace("self.history.append(target)\n", "")}),
        "bug_cf6_partial": ("partial", {**p2_ref, "machine.py": p2_ref["machine.py"].replace("        if initial not in ALLOWED_TRANSITIONS:\n            raise TransitionError(f'unknown state: {initial}')\n", "")}),
    }
    repos.append({
        "repo_id": "MF_PY_WORKFLOW_FSM", "split": "train", "kind": "py",
        "file_order": ["states.py", "errors.py", "machine.py"],
        "starter_files": p2_st, "clean_variants": p2_clean, "bug_variants": p2_bugs,
        "check": (
            "from machine import Workflow\nfrom errors import TransitionError\n"
            "w = Workflow(); assert w.step('review') == 'review'\n"
            "assert w.step('approved') == 'approved'\n"
            "assert w.step('archived') == 'archived'\n"
            "assert w.history == ['draft', 'review', 'approved', 'archived']\n"
            "try: w.step('draft'); assert False\n"
            "except TransitionError: pass\n"
            "try: Workflow('bogus'); assert False\n"
            "except TransitionError: pass\n"
        ),
    })

    # 3. MF_PY_RBAC_POLICY (train)
    p3_st = {
        "roles.py": "ROLE_PERMS = {\n    'viewer': {'read'},\n    'editor': {'read', 'write'},\n    'admin': {'read', 'write', 'delete'},\n}\n",
        "principal.py": "class Principal:\n    def __init__(self, user_id: str, roles: list[str], denied: set[str] | None = None):\n        self.user_id = user_id\n        self.roles = list(roles)\n        self.denied = set(denied or ())\n",
        "evaluator.py": "from roles import ROLE_PERMS\nfrom principal import Principal\n\ndef is_allowed(principal: Principal, perm: str) -> bool:\n    raise NotImplementedError\n",
    }
    p3_ref = {
        "roles.py": p3_st["roles.py"],
        "principal.py": p3_st["principal.py"],
        "evaluator.py": (
            "from roles import ROLE_PERMS\nfrom principal import Principal\n\n"
            "def is_allowed(principal: Principal, perm: str) -> bool:\n"
            "    if not perm or not isinstance(perm, str):\n        return False\n"
            "    if perm in principal.denied:\n        return False\n"
            "    for role in principal.roles:\n"
            "        if perm in ROLE_PERMS.get(role, set()):\n"
            "            return True\n"
            "    return False\n"
        ),
    }
    p3_clean = {
        "clean_ref": p3_ref,
        "clean_typed": {**p3_ref, "evaluator.py": p3_ref["evaluator.py"].replace("for role in principal.roles:", "for role in tuple(principal.roles):")},
        "clean_doc": {**p3_ref, "evaluator.py": '"""Explicit-deny RBAC evaluator."""\n' + p3_ref["evaluator.py"]},
    }
    p3_bugs = {
        "bug_del_symbol_import": ("import", {**p3_ref, "roles.py": p3_ref["roles.py"].replace("ROLE_PERMS", "PERMS")}),
        "bug_ignore_deny": ("security", {**p3_ref, "evaluator.py": p3_ref["evaluator.py"].replace("    if perm in principal.denied:\n        return False\n", "")}),
        "bug_first_role_only": ("boundary", {**p3_ref, "evaluator.py": p3_ref["evaluator.py"].replace("        if perm in ROLE_PERMS.get(role, set()):\n            return True", "        return perm in ROLE_PERMS.get(role, set())")}),
        "bug_allow_empty": ("guard", {**p3_ref, "evaluator.py": p3_ref["evaluator.py"].replace("return False\n    if perm in principal.denied:", "return True\n    if perm in principal.denied:")}),
        "bug_todo_stub": ("stub", p3_st),
        "bug_syntax": ("syntax", {**p3_ref, "evaluator.py": p3_ref["evaluator.py"].replace("return True", "return (True")}),
        "bug_cf5_compound": ("compound", {**p3_ref, "principal.py": p3_ref["principal.py"].replace("class Principal:", "class UserCtx:"), "evaluator.py": p3_ref["evaluator.py"].replace("    if perm in principal.denied:\n        return False\n", "")}),
        "bug_cf6_partial": ("partial", {**p3_ref, "roles.py": p3_ref["roles.py"].replace("'editor': {'read', 'write'},", "'editor': {'read'},")}),
    }
    repos.append({
        "repo_id": "MF_PY_RBAC_POLICY", "split": "train", "kind": "py",
        "file_order": ["roles.py", "principal.py", "evaluator.py"],
        "starter_files": p3_st, "clean_variants": p3_clean, "bug_variants": p3_bugs,
        "check": (
            "from principal import Principal\nfrom evaluator import is_allowed\n"
            "p = Principal('u1', ['viewer', 'editor'], denied={'write'})\n"
            "assert is_allowed(p, 'read') is True\n"
            "assert is_allowed(p, 'write') is False\n"
            "assert is_allowed(p, 'delete') is False\n"
            "assert is_allowed(p, '') is False\n"
            "assert is_allowed(Principal('u2', ['viewer', 'admin']), 'delete') is True\n"
            "assert is_allowed(Principal('u3', ['editor']), 'write') is True\n"
        ),
    })

    # 4. MF_PY_JOB_RETRY (train)
    p4_st = {
        "policy.py": "class RetryPolicy:\n    def __init__(self, max_attempts: int = 3, base_delay: float = 1.0, max_delay: float = 10.0):\n        self.max_attempts = max_attempts\n        self.base_delay = base_delay\n        self.max_delay = max_delay\n",
        "backoff.py": "from policy import RetryPolicy\n\ndef compute_delay(policy: RetryPolicy, attempt: int) -> float:\n    raise NotImplementedError\n",
        "runner.py": "from policy import RetryPolicy\nfrom backoff import compute_delay\n\ndef run_with_retry(fn, policy: RetryPolicy) -> dict:\n    raise NotImplementedError\n",
    }
    p4_ref = {
        "policy.py": p4_st["policy.py"],
        "backoff.py": (
            "from policy import RetryPolicy\n\n"
            "def compute_delay(policy: RetryPolicy, attempt: int) -> float:\n"
            "    if attempt < 1:\n        raise ValueError('attempt must be >= 1')\n"
            "    raw = policy.base_delay * (2 ** (attempt - 1))\n"
            "    return min(policy.max_delay, float(raw))\n"
        ),
        "runner.py": (
            "from policy import RetryPolicy\nfrom backoff import compute_delay\n\n"
            "def run_with_retry(fn, policy: RetryPolicy) -> dict:\n"
            "    if policy.max_attempts < 1:\n        raise ValueError('max_attempts must be >= 1')\n"
            "    delays = []\n"
            "    last_err = None\n"
            "    for attempt in range(1, policy.max_attempts + 1):\n"
            "        try:\n"
            "            return {'ok': True, 'value': fn(), 'attempts': attempt, 'delays': delays}\n"
            "        except Exception as exc:\n"
            "            last_err = str(exc)\n"
            "            if attempt < policy.max_attempts:\n"
            "                delays.append(compute_delay(policy, attempt))\n"
            "    return {'ok': False, 'error': last_err, 'attempts': policy.max_attempts, 'delays': delays}\n"
        ),
    }
    p4_clean = {
        "clean_ref": p4_ref,
        "clean_typed": {**p4_ref, "backoff.py": p4_ref["backoff.py"].replace("float(raw)", "float(raw + 0.0)")},
        "clean_doc": {**p4_ref, "runner.py": '"""Bounded exponential retry runner."""\n' + p4_ref["runner.py"]},
    }
    p4_bugs = {
        "bug_del_symbol_import": ("import", {**p4_ref, "backoff.py": p4_ref["backoff.py"].replace("def compute_delay", "def next_delay")}),
        "bug_no_cap": ("boundary", {**p4_ref, "backoff.py": p4_ref["backoff.py"].replace("min(policy.max_delay, float(raw))", "float(raw)")}),
        "bug_off_by_one": ("boundary", {**p4_ref, "runner.py": p4_ref["runner.py"].replace("range(1, policy.max_attempts + 1)", "range(1, policy.max_attempts)")}),
        "bug_silent_except": ("except", {**p4_ref, "runner.py": p4_ref["runner.py"].replace("last_err = str(exc)", "pass")}),
        "bug_todo_stub": ("stub", p4_st),
        "bug_syntax": ("syntax", {**p4_ref, "runner.py": p4_ref["runner.py"].replace("delays.append(compute_delay(policy, attempt))", "delays.append(compute_delay(policy, attempt)")}),
        "bug_cf5_compound": ("compound", {**p4_ref, "policy.py": p4_ref["policy.py"].replace("class RetryPolicy:", "class PolicyCfg:"), "backoff.py": p4_ref["backoff.py"].replace("min(policy.max_delay, float(raw))", "float(raw)")}),
        "bug_cf6_partial": ("partial", {**p4_ref, "backoff.py": p4_ref["backoff.py"].replace("    if attempt < 1:\n        raise ValueError('attempt must be >= 1')\n", "")}),
    }
    repos.append({
        "repo_id": "MF_PY_JOB_RETRY", "split": "train", "kind": "py",
        "file_order": ["policy.py", "backoff.py", "runner.py"],
        "starter_files": p4_st, "clean_variants": p4_clean, "bug_variants": p4_bugs,
        "check": (
            "from policy import RetryPolicy\nfrom backoff import compute_delay\nfrom runner import run_with_retry\n"
            "pol = RetryPolicy(max_attempts=4, base_delay=2.0, max_delay=5.0)\n"
            "assert compute_delay(pol, 1) == 2.0 and compute_delay(pol, 2) == 4.0 and compute_delay(pol, 3) == 5.0\n"
            "try: compute_delay(pol, 0); assert False\n"
            "except ValueError: pass\n"
            "c = {'n': 0}\n"
            "def fl(): c['n'] += 1; assert c['n'] >= 4, 'boom'; return 42\n"
            "res = run_with_retry(fl, pol)\n"
            "assert res['ok'] is True and res['value'] == 42 and res['attempts'] == 4 and res['delays'] == [2.0, 4.0, 5.0]\n"
            "res2 = run_with_retry(lambda: (_ for _ in ()).throw(RuntimeError('x')), RetryPolicy(max_attempts=2))\n"
            "assert res2['ok'] is False and res2['attempts'] == 2 and res2['error'] == 'x'\n"
        ),
    })

    # 5. MF_PY_OOD_FLAG_EVAL (ood)
    p5_st = {
        "flag.py": "class Flag:\n    def __init__(self, key: str, enabled: bool, rollout_pct: int = 100, allow: set[str] | None = None):\n        self.key = key\n        self.enabled = enabled\n        self.rollout_pct = rollout_pct\n        self.allow = set(allow or ())\n",
        "bucketer.py": "import hashlib\n\ndef user_bucket(user_id: str, salt: str) -> int:\n    raise NotImplementedError\n",
        "engine.py": "from flag import Flag\nfrom bucketer import user_bucket\n\ndef is_enabled(flag: Flag, user_id: str) -> bool:\n    raise NotImplementedError\n",
    }
    p5_ref = {
        "flag.py": p5_st["flag.py"],
        "bucketer.py": (
            "import hashlib\n\n"
            "def user_bucket(user_id: str, salt: str) -> int:\n"
            "    if not user_id:\n        raise ValueError('empty user_id')\n"
            "    digest = hashlib.sha256(f'{salt}:{user_id}'.encode('utf-8')).hexdigest()\n"
            "    return int(digest[:8], 16) % 100\n"
        ),
        "engine.py": (
            "from flag import Flag\nfrom bucketer import user_bucket\n\n"
            "def is_enabled(flag: Flag, user_id: str) -> bool:\n"
            "    if not flag.enabled:\n        return False\n"
            "    if flag.rollout_pct < 0 or flag.rollout_pct > 100:\n        raise ValueError('invalid rollout_pct')\n"
            "    if user_id in flag.allow:\n        return True\n"
            "    if flag.rollout_pct == 0:\n        return False\n"
            "    if flag.rollout_pct == 100:\n        return True\n"
            "    return user_bucket(user_id, flag.key) < flag.rollout_pct\n"
        ),
    }
    p5_clean = {
        "clean_ref": p5_ref,
        "clean_typed": {**p5_ref, "engine.py": p5_ref["engine.py"].replace("if not flag.enabled:", "if flag.enabled is False:")},
        "clean_doc": {**p5_ref, "engine.py": '"""Feature flag rollout evaluator."""\n' + p5_ref["engine.py"]},
    }
    p5_bugs = {
        "bug_del_symbol_import": ("import", {**p5_ref, "bucketer.py": p5_ref["bucketer.py"].replace("def user_bucket", "def hash_bucket")}),
        "bug_allow_when_disabled": ("security", {**p5_ref, "engine.py": "from flag import Flag\nfrom bucketer import user_bucket\n\ndef is_enabled(flag: Flag, user_id: str) -> bool:\n    if user_id in flag.allow:\n        return True\n    if not flag.enabled:\n        return False\n    return user_bucket(user_id, flag.key) < flag.rollout_pct\n"}),
        "bug_boundary": ("boundary", {**p5_ref, "engine.py": p5_ref["engine.py"].replace("< flag.rollout_pct", "<= flag.rollout_pct")}),
        "bug_missing_guard": ("guard", {**p5_ref, "engine.py": p5_ref["engine.py"].replace("    if flag.rollout_pct < 0 or flag.rollout_pct > 100:\n        raise ValueError('invalid rollout_pct')\n", "")}),
        "bug_todo_stub": ("stub", p5_st),
        "bug_syntax": ("syntax", {**p5_ref, "engine.py": p5_ref["engine.py"].replace("if flag.rollout_pct == 100:", "if flag.rollout_pct = 100:")}),
        "bug_cf5_compound": ("compound", {**p5_ref, "flag.py": p5_ref["flag.py"].replace("class Flag:", "class FeatureFlag:"), "engine.py": p5_ref["engine.py"].replace("    if not flag.enabled:\n        return False\n", "")}),
        "bug_cf6_partial": ("partial", {**p5_ref, "bucketer.py": p5_ref["bucketer.py"].replace("    if not user_id:\n        raise ValueError('empty user_id')\n", "")}),
    }
    repos.append({
        "repo_id": "MF_PY_OOD_FLAG_EVAL", "split": "ood", "kind": "py",
        "file_order": ["flag.py", "bucketer.py", "engine.py"],
        "starter_files": p5_st, "clean_variants": p5_clean, "bug_variants": p5_bugs,
        "check": (
            "from flag import Flag\nfrom bucketer import user_bucket\nfrom engine import is_enabled\n"
            "assert is_enabled(Flag('f', False, 100, allow={'vip'}), 'vip') is False\n"
            "assert is_enabled(Flag('f', True, 0, allow={'vip'}), 'vip') is True\n"
            "assert is_enabled(Flag('f', True, 0), 'u1') is False\n"
            "assert is_enabled(Flag('f', True, 100), 'u1') is True\n"
            "b = user_bucket('u1', 'f')\n"
            "assert is_enabled(Flag('f', True, b), 'u1') is False\n"
            "assert is_enabled(Flag('f', True, b + 1), 'u1') is True\n"
            "try: is_enabled(Flag('f', True, 101), 'u1'); assert False\n"
            "except ValueError: pass\n"
            "try: user_bucket('', 'f'); assert False\n"
            "except ValueError: pass\n"
        ),
    })

    # 6. MF_PY_OOD_INVOICE_TAX (ood)
    p6_st = {
        "rates.py": "TAX_RATES = {'US': 0.08, 'EU': 0.20, 'JP': 0.10}\n",
        "models.py": "class LineItem:\n    def __init__(self, unit_cents: int, qty: int, taxable: bool = True):\n        self.unit_cents = unit_cents\n        self.qty = qty\n        self.taxable = taxable\n",
        "invoice.py": "from rates import TAX_RATES\nfrom models import LineItem\n\ndef compute_invoice(items: list[LineItem], region: str, discount_pct: float = 0.0) -> dict[str, int]:\n    raise NotImplementedError\n",
    }
    p6_ref = {
        "rates.py": p6_st["rates.py"],
        "models.py": p6_st["models.py"],
        "invoice.py": (
            "from rates import TAX_RATES\nfrom models import LineItem\n\n"
            "def compute_invoice(items: list[LineItem], region: str, discount_pct: float = 0.0) -> dict[str, int]:\n"
            "    if region not in TAX_RATES:\n        raise KeyError(f'unknown region: {region}')\n"
            "    if discount_pct < 0.0 or discount_pct > 100.0:\n        raise ValueError('invalid discount')\n"
            "    subtotal = 0\n"
            "    taxable_sub = 0\n"
            "    for it in items:\n"
            "        if it.unit_cents < 0 or it.qty < 0:\n            raise ValueError('negative line item')\n"
            "        amt = it.unit_cents * it.qty\n"
            "        subtotal += amt\n"
            "        if it.taxable:\n            taxable_sub += amt\n"
            "    discount = int(round(subtotal * (discount_pct / 100.0)))\n"
            "    taxable_after = int(round(taxable_sub * (1.0 - discount_pct / 100.0)))\n"
            "    tax = int(round(taxable_after * TAX_RATES[region]))\n"
            "    return {'subtotal': subtotal, 'discount': discount, 'tax': tax, 'total': subtotal - discount + tax}\n"
        ),
    }
    p6_clean = {
        "clean_ref": p6_ref,
        "clean_typed": {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("subtotal += amt", "subtotal = subtotal + amt")},
        "clean_doc": {**p6_ref, "invoice.py": '"""Multi-region invoice calculator."""\n' + p6_ref["invoice.py"]},
    }
    p6_bugs = {
        "bug_del_symbol_import": ("import", {**p6_ref, "rates.py": "VAT_RATES = {'US': 0.08, 'EU': 0.20, 'JP': 0.10}\n"}),
        "bug_tax_all_items": ("logic", {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("taxable_sub * (1.0 - discount_pct / 100.0)", "subtotal * (1.0 - discount_pct / 100.0)")}),
        "bug_no_discount_guard": ("guard", {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("    if discount_pct < 0.0 or discount_pct > 100.0:\n        raise ValueError('invalid discount')\n", "")}),
        "bug_add_discount": ("logic", {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("subtotal - discount + tax", "subtotal + discount + tax")}),
        "bug_todo_stub": ("stub", p6_st),
        "bug_syntax": ("syntax", {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("return {'subtotal':", "return {'subtotal':,")}),
        "bug_cf5_compound": ("compound", {**p6_ref, "models.py": p6_ref["models.py"].replace("class LineItem:", "class InvoiceLine:"), "invoice.py": p6_ref["invoice.py"].replace("subtotal - discount + tax", "subtotal + discount + tax")}),
        "bug_cf6_partial": ("partial", {**p6_ref, "invoice.py": p6_ref["invoice.py"].replace("        if it.unit_cents < 0 or it.qty < 0:\n            raise ValueError('negative line item')\n", "")}),
    }
    repos.append({
        "repo_id": "MF_PY_OOD_INVOICE_TAX", "split": "ood", "kind": "py",
        "file_order": ["rates.py", "models.py", "invoice.py"],
        "starter_files": p6_st, "clean_variants": p6_clean, "bug_variants": p6_bugs,
        "check": (
            "from models import LineItem\nfrom invoice import compute_invoice\n"
            "r = compute_invoice([LineItem(1000, 2, True), LineItem(500, 1, False)], 'JP', 10.0)\n"
            "assert r == {'subtotal': 2500, 'discount': 250, 'tax': 180, 'total': 2430}, r\n"
            "try: compute_invoice([], 'ZZ'); assert False\n"
            "except KeyError: pass\n"
            "try: compute_invoice([], 'US', 120.0); assert False\n"
            "except ValueError: pass\n"
            "try: compute_invoice([LineItem(-1, 1)], 'US'); assert False\n"
            "except ValueError: pass\n"
        ),
    })

    return repos


def _make_fe_html_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 7. MF_FE_FILTER_TABLE (train)
    f1_st = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><main id="app"><input id="q" placeholder="Filter"/><table id="tbl"><thead><tr><th>Name</th><th>Dept</th></tr></thead><tbody id="rows"></tbody></table><div id="count">0</div></main><script src="app.js"></script></body></html>',
        "styles.css": "body{font-family:sans-serif;padding:16px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5e1;padding:6px}#count{margin-top:8px}",
        "app.js": "const DATA=[{name:'Alice',dept:'Eng'},{name:'Bob',dept:'Ops'},{name:'Cara',dept:'Eng'}];\nfunction render(){}\n",
    }
    f1_ref = {
        "index.html": f1_st["index.html"],
        "styles.css": f1_st["styles.css"],
        "app.js": (
            "const DATA=[{name:'Alice',dept:'Eng'},{name:'Bob',dept:'Ops'},{name:'Cara',dept:'Eng'}];\n"
            "function render(q){\n"
            "  const term=(q||'').trim().toLowerCase();\n"
            "  const filtered=DATA.filter(r=>r.name.toLowerCase().includes(term)||r.dept.toLowerCase().includes(term));\n"
            "  const tb=document.getElementById('rows');\n"
            "  tb.innerHTML=filtered.map(r=>`<tr><td>${r.name}</td><td>${r.dept}</td></tr>`).join('');\n"
            "  document.getElementById('count').textContent=String(filtered.length);\n"
            "}\n"
            "document.getElementById('q').addEventListener('input',e=>render(e.target.value));\n"
            "render('');\n"
        ),
    }
    repos.append({
        "repo_id": "MF_FE_FILTER_TABLE", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": f1_st,
        "clean_variants": {
            "clean_ref": f1_ref,
            "clean_aria": {**f1_ref, "index.html": f1_ref["index.html"].replace('id="count"', 'id="count" aria-live="polite"')},
            "clean_css": {**f1_ref, "styles.css": f1_ref["styles.css"] + "th{background:#f1f5f9}"},
        },
        "bug_variants": {
            "bug_dangling_id": ("binding", {**f1_ref, "app.js": f1_ref["app.js"].replace("getElementById('rows')", "getElementById('missing_rows')")}),
            "bug_drop_listener": ("listener", {**f1_ref, "app.js": f1_ref["app.js"].replace("document.getElementById('q').addEventListener('input',e=>render(e.target.value));\n", "")}),
            "bug_js_unbalanced": ("syntax", {**f1_ref, "app.js": f1_ref["app.js"] + "\nfunction broken(){\n"}),
            "bug_css_strip": ("css", {**f1_ref, "styles.css": ""}),
            "bug_stale_count": ("state", {**f1_ref, "app.js": f1_ref["app.js"].replace("filtered.length", "DATA.length")}),
            "bug_cf5_compound": ("compound", {**f1_ref, "styles.css": "", "app.js": f1_ref["app.js"].replace("getElementById('rows')", "getElementById('bad_rows')")}),
            "bug_cf6_partial": ("partial", {**f1_ref, "app.js": f1_ref["app.js"].replace("||r.dept.toLowerCase().includes(term)", "")}),
        },
        "check": (
            "const rows=()=>document.querySelectorAll('#rows tr').length;"
            "if(rows()!==3) return 'initial='+rows();"
            "const q=document.getElementById('q'); q.value='eng'; q.dispatchEvent(new Event('input'));"
            "if(rows()!==2) return 'eng='+rows();"
            "if(document.getElementById('count').textContent!=='2') return 'cnt='+document.getElementById('count').textContent;"
            "return 'ok';"
        ),
    })

    # 8. MF_FE_ACCORDION_FAQ (train)
    f2_st = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><section id="faq"><button class="q-btn" data-i="0">Q1</button><div class="a-box" id="a0" hidden>A1</div><button class="q-btn" data-i="1">Q2</button><div class="a-box" id="a1" hidden>A2</div><div id="open-count">0</div></section><script src="app.js"></script></body></html>',
        "styles.css": "#faq{max-width:480px;padding:12px}.q-btn{display:block;width:100%;margin:4px 0;padding:8px}.a-box{padding:8px;border:1px solid #cbd5e1}",
        "app.js": "/* TODO: toggle FAQ items */\n",
    }
    f2_ref = {
        "index.html": f2_st["index.html"],
        "styles.css": f2_st["styles.css"],
        "app.js": (
            "const btns=Array.from(document.querySelectorAll('.q-btn'));\n"
            "function updateCount(){\n"
            "  const n=Array.from(document.querySelectorAll('.a-box')).filter(el=>!el.hidden).length;\n"
            "  document.getElementById('open-count').textContent=String(n);\n"
            "}\n"
            "btns.forEach(btn=>{\n"
            "  btn.addEventListener('click',()=>{\n"
            "    const box=document.getElementById('a'+btn.dataset.i);\n"
            "    if(box){box.hidden=!box.hidden;updateCount();}\n"
            "  });\n"
            "});\n"
            "updateCount();\n"
        ),
    }
    repos.append({
        "repo_id": "MF_FE_ACCORDION_FAQ", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": f2_st,
        "clean_variants": {
            "clean_ref": f2_ref,
            "clean_aria": {**f2_ref, "index.html": f2_ref["index.html"].replace('id="open-count"', 'id="open-count" aria-live="polite"')},
            "clean_css": {**f2_ref, "styles.css": f2_ref["styles.css"] + ".q-btn{cursor:pointer}"},
        },
        "bug_variants": {
            "bug_dangling_id": ("binding", {**f2_ref, "app.js": f2_ref["app.js"].replace("getElementById('open-count')", "getElementById('open_cnt_bad')")}),
            "bug_dangling_cls": ("binding", {**f2_ref, "app.js": f2_ref["app.js"].replace("querySelectorAll('.q-btn')", "querySelectorAll('.faq-missing')")}),
            "bug_drop_listener": ("listener", {**f2_ref, "app.js": f2_ref["app.js"].replace("btn.addEventListener('click',()=>{\n    const box=document.getElementById('a'+btn.dataset.i);\n    if(box){box.hidden=!box.hidden;updateCount();}\n  });", "")}),
            "bug_js_unbalanced": ("syntax", {**f2_ref, "app.js": f2_ref["app.js"].replace("updateCount();", "updateCount(")}),
            "bug_css_strip": ("css", {**f2_ref, "styles.css": ""}),
            "bug_cf5_compound": ("compound", {**f2_ref, "styles.css": "", "app.js": f2_ref["app.js"].replace("box.hidden=!box.hidden", "box.hidden=true")}),
            "bug_cf6_partial": ("partial", {**f2_ref, "app.js": f2_ref["app.js"].replace("updateCount();", "")}),
        },
        "check": (
            "const b0=document.querySelector('.q-btn[data-i=\"0\"]'); b0.click();"
            "if(document.getElementById('a0').hidden) return 'a0 still hidden';"
            "if(document.getElementById('open-count').textContent!=='1') return 'cnt1='+document.getElementById('open-count').textContent;"
            "b0.click(); if(!document.getElementById('a0').hidden) return 'a0 not closed';"
            "return 'ok';"
        ),
    })

    # 9. MF_FE_TAG_INPUT (train)
    f3_st = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><div id="wrap"><input id="tag-in"/><button id="add-tag">Add</button><ul id="tag-list"></ul><span id="tag-count">0</span></div><script src="app.js"></script></body></html>',
        "styles.css": "#wrap{padding:14px}#tag-list{display:flex;gap:6px;list-style:none;padding:0}#tag-list li{padding:4px 8px;border:1px solid #94a3b8}",
        "app.js": "const tags=[];\n",
    }
    f3_ref = {
        "index.html": f3_st["index.html"],
        "styles.css": f3_st["styles.css"],
        "app.js": (
            "const tags=[];\n"
            "function draw(){\n"
            "  const ul=document.getElementById('tag-list');\n"
            "  ul.innerHTML=tags.map(t=>`<li class=\"chip\">${t}</li>`).join('');\n"
            "  document.getElementById('tag-count').textContent=String(tags.length);\n"
            "}\n"
            "document.getElementById('add-tag').addEventListener('click',()=>{\n"
            "  const inp=document.getElementById('tag-in');\n"
            "  const v=inp.value.trim();\n"
            "  if(!v||tags.includes(v)) return;\n"
            "  tags.push(v); inp.value=''; draw();\n"
            "});\n"
            "draw();\n"
        ),
    }
    repos.append({
        "repo_id": "MF_FE_TAG_INPUT", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": f3_st,
        "clean_variants": {
            "clean_ref": f3_ref,
            "clean_aria": {**f3_ref, "index.html": f3_ref["index.html"].replace('id="tag-count"', 'id="tag-count" role="status"')},
            "clean_css": {**f3_ref, "styles.css": f3_ref["styles.css"] + ".chip{border-radius:12px}"},
        },
        "bug_variants": {
            "bug_dangling_id": ("binding", {**f3_ref, "app.js": f3_ref["app.js"].replace("getElementById('tag-list')", "getElementById('tags_bad')")}),
            "bug_allow_dup": ("logic", {**f3_ref, "app.js": f3_ref["app.js"].replace("if(!v||tags.includes(v)) return;", "if(!v) return;")}),
            "bug_drop_listener": ("listener", {**f3_ref, "app.js": "const tags=[];\nfunction draw(){}\ndraw();\n"}),
            "bug_js_unbalanced": ("syntax", {**f3_ref, "app.js": f3_ref["app.js"] + "\n(() => { const x = 1;\n"}),
            "bug_css_strip": ("css", {**f3_ref, "styles.css": ""}),
            "bug_cf5_compound": ("compound", {**f3_ref, "styles.css": "", "app.js": f3_ref["app.js"].replace("if(!v||tags.includes(v)) return;", "if(!v) return;")}),
            "bug_cf6_partial": ("partial", {**f3_ref, "app.js": f3_ref["app.js"].replace("document.getElementById('tag-count').textContent=String(tags.length);", "")}),
        },
        "check": (
            "const inp=document.getElementById('tag-in'); const btn=document.getElementById('add-tag');"
            "inp.value='alpha'; btn.click(); inp.value='alpha'; btn.click(); inp.value='beta'; btn.click();"
            "const c=document.querySelectorAll('#tag-list li').length;"
            "if(c!==2) return 'chips='+c;"
            "if(document.getElementById('tag-count').textContent!=='2') return 'cnt='+document.getElementById('tag-count').textContent;"
            "return 'ok';"
        ),
    })

    # 10. MF_FE_OOD_STEPPER_FORM (ood)
    f4_st = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><div id="wizard"><div class="step" id="s0">Step 1<input id="email"/></div><div class="step" id="s1" hidden>Step 2</div><button id="prev">Prev</button><button id="next">Next</button><div id="cur-step">1</div></div><script src="app.js"></script></body></html>',
        "styles.css": "#wizard{max-width:420px;padding:16px}.step{padding:12px;border:1px solid #cbd5e1;margin-bottom:8px}",
        "app.js": "let cur=0;\n",
    }
    f4_ref = {
        "index.html": f4_st["index.html"],
        "styles.css": f4_st["styles.css"],
        "app.js": (
            "let cur=0;\nconst total=2;\n"
            "function sync(){\n"
            "  for(let i=0;i<total;i++){const el=document.getElementById('s'+i); if(el) el.hidden=(i!==cur);}\n"
            "  document.getElementById('cur-step').textContent=String(cur+1);\n"
            "}\n"
            "document.getElementById('next').addEventListener('click',()=>{\n"
            "  if(cur===0 && !document.getElementById('email').value.trim()) return;\n"
            "  if(cur<total-1){cur++; sync();}\n"
            "});\n"
            "document.getElementById('prev').addEventListener('click',()=>{\n"
            "  if(cur>0){cur--; sync();}\n"
            "});\n"
            "sync();\n"
        ),
    }
    repos.append({
        "repo_id": "MF_FE_OOD_STEPPER_FORM", "split": "ood", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "starter_files": f4_st,
        "clean_variants": {
            "clean_ref": f4_ref,
            "clean_aria": {**f4_ref, "index.html": f4_ref["index.html"].replace('id="cur-step"', 'id="cur-step" aria-live="polite"')},
            "clean_css": {**f4_ref, "styles.css": f4_ref["styles.css"] + "button{padding:6px 12px}"},
        },
        "bug_variants": {
            "bug_dangling_id": ("binding", {**f4_ref, "app.js": f4_ref["app.js"].replace("getElementById('cur-step')", "getElementById('step_missing')")}),
            "bug_skip_validation": ("guard", {**f4_ref, "app.js": f4_ref["app.js"].replace("  if(cur===0 && !document.getElementById('email').value.trim()) return;\n", "")}),
            "bug_drop_prev": ("listener", {**f4_ref, "app.js": f4_ref["app.js"].replace("document.getElementById('prev').addEventListener('click',()=>{\n  if(cur>0){cur--; sync();}\n});\n", "")}),
            "bug_js_unbalanced": ("syntax", {**f4_ref, "app.js": f4_ref["app.js"].replace("sync();\n", "function x(){")}),
            "bug_css_strip": ("css", {**f4_ref, "styles.css": ""}),
            "bug_cf5_compound": ("compound", {**f4_ref, "styles.css": "", "app.js": f4_ref["app.js"].replace("if(cur<total-1)", "if(cur<=total)")}),
            "bug_cf6_partial": ("partial", {**f4_ref, "app.js": f4_ref["app.js"].replace("String(cur+1)", "String(cur)")}),
        },
        "check": (
            "document.getElementById('next').click();"
            "if(document.getElementById('cur-step').textContent!=='1') return 'advanced empty email';"
            "document.getElementById('email').value='a@b.co'; document.getElementById('next').click();"
            "if(document.getElementById('cur-step').textContent!=='2') return 'did not advance';"
            "if(document.getElementById('s1').hidden) return 's1 hidden';"
            "document.getElementById('prev').click();"
            "if(document.getElementById('cur-step').textContent!=='1') return 'prev failed';"
            "return 'ok';"
        ),
    })

    return repos


def _make_js_node_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 11. MF_JS_RATE_WINDOW (train)
    j1_st = {
        "models.js": "class WindowConfig {\n  constructor(limit, windowMs) {\n    this.limit = limit;\n    this.windowMs = windowMs;\n  }\n}\nmodule.exports = { WindowConfig };\n",
        "engine.js": "function allowRequest(state, nowMs, cfg) {\n  throw new Error('not implemented');\n}\nmodule.exports = { allowRequest };\n",
        "index.js": "const { WindowConfig } = require('./models');\nconst { allowRequest } = require('./engine');\nmodule.exports = { WindowConfig, allowRequest };\n",
    }
    j1_ref = {
        "models.js": j1_st["models.js"],
        "engine.js": (
            "function allowRequest(state, nowMs, cfg) {\n"
            "  if (!cfg || cfg.limit <= 0 || cfg.windowMs <= 0) throw new Error('invalid cfg');\n"
            "  const cutoff = nowMs - cfg.windowMs;\n"
            "  const kept = state.filter((ts) => ts > cutoff);\n"
            "  state.length = 0;\n"
            "  kept.forEach((ts) => state.push(ts));\n"
            "  if (state.length >= cfg.limit) return false;\n"
            "  state.push(nowMs);\n"
            "  return true;\n"
            "}\n"
            "module.exports = { allowRequest };\n"
        ),
        "index.js": j1_st["index.js"],
    }
    repos.append({
        "repo_id": "MF_JS_RATE_WINDOW", "split": "train", "kind": "js",
        "file_order": ["models.js", "engine.js", "index.js"],
        "starter_files": j1_st,
        "clean_variants": {
            "clean_ref": j1_ref,
            "clean_doc": {**j1_ref, "engine.js": "// Sliding window rate limiter\n" + j1_ref["engine.js"]},
            "clean_alt": {**j1_ref, "engine.js": j1_ref["engine.js"].replace("state.forEach", "state.forEach").replace("kept.forEach((ts) => state.push(ts));", "for (const ts of kept) state.push(ts);")},
        },
        "bug_variants": {
            "bug_del_export": ("export", {**j1_ref, "models.js": "class RateCfg {}\nmodule.exports = { RateCfg };\n"}),
            "bug_boundary": ("boundary", {**j1_ref, "engine.js": j1_ref["engine.js"].replace("state.length >= cfg.limit", "state.length > cfg.limit")}),
            "bug_missing_guard": ("guard", {**j1_ref, "engine.js": j1_ref["engine.js"].replace("  if (!cfg || cfg.limit <= 0 || cfg.windowMs <= 0) throw new Error('invalid cfg');\n", "")}),
            "bug_no_prune": ("state", {**j1_ref, "engine.js": j1_ref["engine.js"].replace("ts > cutoff", "ts >= 0")}),
            "bug_js_unbalanced": ("syntax", {**j1_ref, "engine.js": j1_ref["engine.js"].replace("return true;\n}", "return true;\n")}),
            "bug_todo_stub": ("stub", j1_st),
            "bug_cf5_compound": ("compound", {**j1_ref, "models.js": "module.exports = {};\n", "engine.js": j1_ref["engine.js"].replace("state.length >= cfg.limit", "state.length > cfg.limit")}),
        },
        "check": (
            "const assert=require('assert');\n"
            "const {WindowConfig,allowRequest}=require('./index');\n"
            "const cfg=new WindowConfig(2,1000); const s=[];\n"
            "assert.strictEqual(allowRequest(s,0,cfg),true);\n"
            "assert.strictEqual(allowRequest(s,100,cfg),true);\n"
            "assert.strictEqual(allowRequest(s,200,cfg),false);\n"
            "assert.strictEqual(allowRequest(s,1000,cfg),true);\n"
            "assert.throws(()=>allowRequest([],0,new WindowConfig(0,100)));\n"
        ),
    })

    # 12. MF_JS_OOD_RULE_MATCHER (ood)
    j2_st = {
        "models.js": "class Rule {\n  constructor(field, op, value) {\n    this.field = field;\n    this.op = op;\n    this.value = value;\n  }\n}\nmodule.exports = { Rule };\n",
        "engine.js": "function evaluateRules(record, rules) {\n  throw new Error('not implemented');\n}\nmodule.exports = { evaluateRules };\n",
        "index.js": "const { Rule } = require('./models');\nconst { evaluateRules } = require('./engine');\nmodule.exports = { Rule, evaluateRules };\n",
    }
    j2_ref = {
        "models.js": j2_st["models.js"],
        "engine.js": (
            "function evaluateRules(record, rules) {\n"
            "  if (!record || !Array.isArray(rules)) throw new Error('invalid input');\n"
            "  for (const r of rules) {\n"
            "    const actual = record[r.field];\n"
            "    if (r.op === 'eq' && actual !== r.value) return false;\n"
            "    if (r.op === 'gt' && !(typeof actual === 'number' && actual > r.value)) return false;\n"
            "    if (r.op === 'in' && !(Array.isArray(r.value) && r.value.includes(actual))) return false;\n"
            "    if (!['eq', 'gt', 'in'].includes(r.op)) throw new Error('unknown op');\n"
            "  }\n"
            "  return true;\n"
            "}\n"
            "module.exports = { evaluateRules };\n"
        ),
        "index.js": j2_st["index.js"],
    }
    repos.append({
        "repo_id": "MF_JS_OOD_RULE_MATCHER", "split": "ood", "kind": "js",
        "file_order": ["models.js", "engine.js", "index.js"],
        "starter_files": j2_st,
        "clean_variants": {
            "clean_ref": j2_ref,
            "clean_doc": {**j2_ref, "engine.js": "// Conjunctive rule engine\n" + j2_ref["engine.js"]},
            "clean_alt": {**j2_ref, "engine.js": j2_ref["engine.js"].replace("return true;", "return Boolean(true);")},
        },
        "bug_variants": {
            "bug_del_export": ("export", {**j2_ref, "models.js": "class Filter {}\nmodule.exports = { Filter };\n"}),
            "bug_boundary": ("boundary", {**j2_ref, "engine.js": j2_ref["engine.js"].replace("actual > r.value", "actual >= r.value")}),
            "bug_missing_guard": ("guard", {**j2_ref, "engine.js": j2_ref["engine.js"].replace("    if (!['eq', 'gt', 'in'].includes(r.op)) throw new Error('unknown op');\n", "")}),
            "bug_first_only": ("logic", {**j2_ref, "engine.js": j2_ref["engine.js"].replace("  return true;\n}", "  return true;\n}").replace("    if (r.op === 'eq' && actual !== r.value) return false;", "    if (r.op === 'eq') return actual === r.value;")}),
            "bug_js_unbalanced": ("syntax", {**j2_ref, "engine.js": j2_ref["engine.js"].replace("return true;\n}", "return true;\n")}),
            "bug_todo_stub": ("stub", j2_st),
            "bug_cf5_compound": ("compound", {**j2_ref, "models.js": "module.exports = {};\n", "engine.js": j2_ref["engine.js"].replace("actual > r.value", "actual >= r.value")}),
        },
        "check": (
            "const assert=require('assert');\n"
            "const {Rule,evaluateRules}=require('./index');\n"
            "const rec={tier:'pro',age:21,country:'JP'};\n"
            "assert.strictEqual(evaluateRules(rec,[new Rule('tier','eq','pro'),new Rule('age','gt',20),new Rule('country','in',['US','JP'])]),true);\n"
            "assert.strictEqual(evaluateRules(rec,[new Rule('tier','eq','pro'),new Rule('age','gt',99)]),false);\n"
            "assert.strictEqual(evaluateRules(rec,[new Rule('age','gt',21)]),false);\n"
            "assert.throws(()=>evaluateRules(rec,[new Rule('age','bogus',1)]));\n"
            "assert.throws(()=>evaluateRules(null,[]));\n"
        ),
    })

    return repos


def _grade_repo(repo: dict[str, Any], files: dict[str, str]) -> tuple[bool, str]:
    if repo["kind"] == "py":
        return _grade_py_multifile(files, repo["check"])
    if repo["kind"] == "html":
        import re as _re
        body = repo["check"].replace("return 'ok';", "return { ok: true, reason: 'ok' };")
        body = _re.sub(
            r"return\s+([^;{]+);",
            lambda m: m.group(0) if m.group(1).strip().startswith("{") else f"return {{ ok: false, reason: String({m.group(1).strip()}) }};",
            body,
        )
        css_chk = (
            "const hasPad = ['body','#faq','#wrap','#wizard'].some(s => {"
            " const e = document.querySelector(s); return e && parseFloat(getComputedStyle(e).paddingTop) > 0; });"
            " if (!hasPad) return { ok: false, reason: 'no_styles' }; "
        )
        wrapped = f"(() => {{ try {{ {css_chk}{body} }} catch (e) {{ return {{ ok: false, reason: String(e) }}; }} }})()"
        return _grade_html_multifile(files, wrapped)
    return _grade_js_multifile(files, repo["check"])


def main() -> None:
    t0 = time.time()
    all_repos = _make_py_repos() + _make_fe_html_repos() + _make_js_node_repos()
    out_rows: list[dict[str, Any]] = []
    n_pass = n_fail = 0

    print(f"[V3.4 Corpus] Building and verifying {len(all_repos)} 3-file full-stack repos ...", flush=True)
    for repo in all_repos:
        rid, split, kind, forder = repo["repo_id"], repo["split"], repo["kind"], repo["file_order"]
        s_ok, s_err = _grade_repo(repo, repo["starter_files"])
        if s_ok:
            raise RuntimeError(f"Starter unexpectedly PASSED: {rid}")
        starter_bundle = _format_bundle(repo["starter_files"], forder)
        rc = rf = 0

        for vname, vfiles in repo["clean_variants"].items():
            ok, err = _grade_repo(repo, vfiles)
            if not ok:
                raise RuntimeError(f"Clean variant FAILED: {rid}/{vname}: {err}")
            diff = _canonicalize_diff(_bundle_diff(repo["starter_files"], vfiles, forder))
            out_rows.append({
                "repo_id": rid, "split": split, "kind": kind, "variant": vname,
                "category": "clean", "exec_fail": 0, "file_order": forder,
                "starter_code": starter_bundle, "diff": diff,
                "topo_24": [round(float(x), 5) for x in extract_zero_truncation_diff_topology(diff).tolist()],
                "delta_ast_48": [round(float(x), 5) for x in extract_code_delta_ast_telemetry(diff, current_code=starter_bundle).tolist()],
            })
            rc += 1
            n_pass += 1

        for vname, (cat, vfiles) in repo["bug_variants"].items():
            ok, err = _grade_repo(repo, vfiles)
            if ok:
                raise RuntimeError(f"Bug variant unexpectedly PASSED: {rid}/{vname}")
            diff = _canonicalize_diff(_bundle_diff(repo["starter_files"], vfiles, forder))
            out_rows.append({
                "repo_id": rid, "split": split, "kind": kind, "variant": vname,
                "category": cat, "exec_fail": 1, "file_order": forder,
                "starter_code": starter_bundle, "diff": diff,
                "topo_24": [round(float(x), 5) for x in extract_zero_truncation_diff_topology(diff).tolist()],
                "delta_ast_48": [round(float(x), 5) for x in extract_code_delta_ast_telemetry(diff, current_code=starter_bundle).tolist()],
            })
            rf += 1
            n_fail += 1
        print(f"  [OK] {rid:24s} {kind:4s} {split:5s} clean={rc} bug={rf}", flush=True)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSONL.parent / f".{OUT_JSONL.name}.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(OUT_JSONL)
    n_tr = sum(1 for r in out_rows if r["split"] == "train")
    n_ood = sum(1 for r in out_rows if r["split"] == "ood")
    print(
        f"[V3.4 Corpus DONE] {OUT_JSONL.name}: {len(out_rows)} rows "
        f"(pass={n_pass}, fail={n_fail}, train={n_tr}, ood={n_ood}) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
