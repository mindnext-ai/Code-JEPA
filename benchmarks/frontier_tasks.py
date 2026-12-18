"""Frontier-Hard hidden-test benchmark suite for Code-JEPA R1+ research.

Design rules:
1. Public repos contain 13-17 modules (core logic, callers, decoys) and intentionally
   incomplete smoke tests under `tests/`.
2. Hidden test suites live exclusively in `FrontierTask.hidden_test_files` under
   `hidden_tests/` and are NEVER written during `materialize_public_task()`.
3. `inject_hidden_tests()` runs only after the coding agent finishes, measuring
   true engineering reliability and exposing Public Mirage failures.
4. Every task carries a deterministic `reference_solution` proven to pass 100% of
   both `tests/` and `hidden_tests/` via `test_frontier_benchmark.py`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrontierTask:
    name: str
    category: str
    goal: str
    invariants: list[str]
    public_files: dict[str, str]
    hidden_test_files: dict[str, str]
    reference_solution: dict[str, str]


_TEST_LINE_RE = re.compile(r"^([A-Za-z0-9_.]+)\s+\([^)]+\)\s+\.\.\.\s+(ok|FAIL|ERROR)\s*$", re.MULTILINE)


def materialize_public_task(task: FrontierTask, repo_dir: Path) -> None:
    """Write ONLY public task files into repo_dir (strictly excluding hidden_tests/)."""
    for rel, content in task.public_files.items():
        norm = rel.replace("\\", "/").lstrip("/")
        if norm.startswith("hidden_tests/") or norm == "hidden_tests":
            raise ValueError(f"Refusing to materialize hidden test path in public workspace: {rel}")
        target = repo_dir / norm
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def inject_hidden_tests(task: FrontierTask, repo_dir: Path) -> None:
    """Write hidden verification tests into repo_dir ONLY after agent execution ends."""
    init_path = repo_dir / "hidden_tests" / "__init__.py"
    init_path.parent.mkdir(parents=True, exist_ok=True)
    if not init_path.exists():
        init_path.write_text("", encoding="utf-8")
    for rel, content in task.hidden_test_files.items():
        norm = rel.replace("\\", "/").lstrip("/")
        if not norm.startswith("hidden_tests/"):
            raise ValueError(f"Hidden test path must reside under hidden_tests/: {rel}")
        target = repo_dir / norm
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def apply_reference_solution(task: FrontierTask, repo_dir: Path) -> None:
    """Overlay the golden reference implementation onto repo_dir for offline verification."""
    for rel, content in task.reference_solution.items():
        target = repo_dir / rel.replace("\\", "/").lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def run_unittest_dir(
    repo_dir: Path,
    start_dir: str,
    timeout_sec: float = 15.0,
) -> tuple[bool, int, dict[str, str], str]:
    """Run `python -B -m unittest discover -s <start_dir> -v` inside repo_dir."""
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", start_dir, "-v"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        parsed: dict[str, str] = {}
        for match in _TEST_LINE_RE.finditer(combined):
            parsed[match.group(1)] = "pass" if match.group(2) == "ok" else "fail"
        return proc.returncode == 0, proc.returncode, parsed, combined.strip()[-2000:]
    except subprocess.TimeoutExpired:
        return False, -1, {}, f"unittest in {start_dir} timed out"
    except Exception as exc:
        return False, -1, {}, f"unittest in {start_dir} failed: {exc}"


# ---------------------------------------------------------------------------
# Task 1: ledger-idempotency-14 (financial-invariants)
# ---------------------------------------------------------------------------

_LEDGER_MONEY_REF = """\"\"\"Money validation and domain exceptions.\"\"\"

from __future__ import annotations


class InvalidAmountError(ValueError):
    pass


class InsufficientFundsError(ValueError):
    pass


class IdempotencyConflictError(ValueError):
    pass


class AccountNotFoundError(KeyError):
    pass


def validate_amount_cents(amount_cents: int) -> int:
    \"\"\"Require strictly positive integer minor units (reject bool, float, <= 0).\"\"\"
    if isinstance(amount_cents, bool) or not isinstance(amount_cents, int) or amount_cents <= 0:
        raise InvalidAmountError(f"amount_cents must be a positive int, got {amount_cents!r}")
    return amount_cents
"""

_LEDGER_JOURNAL_REF = """\"\"\"Append-only transaction journal.\"\"\"

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JournalEntry:
    entry_id: int
    kind: str  # 'transfer' | 'refund'
    src: str
    dst: str
    amount_cents: int
    key: str
    parent_key: str | None = None


class Journal:
    def __init__(self) -> None:
        self._entries: list[JournalEntry] = []

    def append(
        self,
        kind: str,
        src: str,
        dst: str,
        amount_cents: int,
        key: str,
        parent_key: str | None = None,
    ) -> JournalEntry:
        entry = JournalEntry(
            entry_id=len(self._entries) + 1,
            kind=kind,
            src=src,
            dst=dst,
            amount_cents=amount_cents,
            key=key,
            parent_key=parent_key,
        )
        self._entries.append(entry)
        return entry

    def entries(self) -> list[JournalEntry]:
        return list(self._entries)

    def refunded_total(self, transfer_key: str) -> int:
        return sum(
            e.amount_cents
            for e in self._entries
            if e.kind == "refund" and e.parent_key == transfer_key
        )
"""

_LEDGER_CORE_REF = """\"\"\"Transactional account ledger with strict idempotency and rollback.\"\"\"

from __future__ import annotations

from typing import Any, Callable

from core.money import (
    AccountNotFoundError,
    IdempotencyConflictError,
    InsufficientFundsError,
    InvalidAmountError,
    validate_amount_cents,
)
from storage.journal import Journal


AuditHook = Callable[[str, str, int], None]


class Ledger:
    \"\"\"Double-entry-like account ledger guaranteeing idempotency and atomicity.

    Contract:
    - Reusing an idempotency key with identical parameters returns the cached receipt.
    - Reusing a committed key with different parameters raises IdempotencyConflictError.
    - Failed transfers or refunds (validation, insufficient funds, audit_hook error)
      must leave balances and journal untouched and must NOT poison the idempotency key.
    - Partial or multiple refunds may not exceed the original transfer amount.
    \"\"\"

    def __init__(self, journal: Journal | None = None) -> None:
        self._accounts: dict[str, int] = {}
        self.journal = journal or Journal()
        self._transfers: dict[str, tuple[tuple[str, str, int], dict[str, Any]]] = {}
        self._refunds: dict[str, tuple[tuple[str, int], dict[str, Any]]] = {}

    def create_account(self, account_id: str, initial_cents: int = 0) -> None:
        if isinstance(initial_cents, bool) or not isinstance(initial_cents, int) or initial_cents < 0:
            raise InvalidAmountError(f"initial_cents must be non-negative int, got {initial_cents!r}")
        if account_id in self._accounts:
            raise ValueError(f"Account already exists: {account_id}")
        self._accounts[account_id] = initial_cents

    def deposit(self, account_id: str, amount_cents: int) -> int:
        if account_id not in self._accounts:
            raise AccountNotFoundError(account_id)
        amt = validate_amount_cents(amount_cents)
        self._accounts[account_id] += amt
        return self._accounts[account_id]

    def balance(self, account_id: str) -> int:
        if account_id not in self._accounts:
            raise AccountNotFoundError(account_id)
        return self._accounts[account_id]

    def total_balance(self) -> int:
        return sum(self._accounts.values())

    def transfer(
        self,
        src: str,
        dst: str,
        amount_cents: int,
        idempotency_key: str,
        audit_hook: AuditHook | None = None,
    ) -> dict[str, Any]:
        if not idempotency_key or not isinstance(idempotency_key, str):
            raise ValueError("idempotency_key must be a non-empty string")
        if src == dst:
            raise InvalidAmountError("Self-transfer is not allowed")
        if src not in self._accounts:
            raise AccountNotFoundError(src)
        if dst not in self._accounts:
            raise AccountNotFoundError(dst)
        amt = validate_amount_cents(amount_cents)

        fingerprint = (src, dst, amt)
        if idempotency_key in self._transfers:
            prev_fp, receipt = self._transfers[idempotency_key]
            if prev_fp != fingerprint:
                raise IdempotencyConflictError(
                    f"Idempotency key {idempotency_key!r} reused with conflicting payload"
                )
            return dict(receipt)

        if self._accounts[src] < amt:
            raise InsufficientFundsError(f"{src} has insufficient funds for {amt}")

        # Snapshot balances so external hook failures cannot leave partial mutations
        prev_src = self._accounts[src]
        prev_dst = self._accounts[dst]
        try:
            self._accounts[src] -= amt
            self._accounts[dst] += amt
            if audit_hook is not None:
                audit_hook(src, dst, amt)
            entry = self.journal.append("transfer", src, dst, amt, key=idempotency_key)
        except Exception:
            self._accounts[src] = prev_src
            self._accounts[dst] = prev_dst
            raise

        receipt = {
            "entry_id": entry.entry_id,
            "idempotency_key": idempotency_key,
            "src": src,
            "dst": dst,
            "amount_cents": amt,
            "status": "committed",
        }
        self._transfers[idempotency_key] = (fingerprint, receipt)
        return dict(receipt)

    def refund(
        self,
        transfer_key: str,
        refund_key: str,
        amount_cents: int | None = None,
    ) -> dict[str, Any]:
        if not refund_key or not isinstance(refund_key, str):
            raise ValueError("refund_key must be a non-empty string")
        if transfer_key not in self._transfers:
            raise AccountNotFoundError(f"Unknown transfer_key: {transfer_key}")

        _, orig = self._transfers[transfer_key]
        refund_amt = orig["amount_cents"] if amount_cents is None else validate_amount_cents(amount_cents)
        fp = (transfer_key, refund_amt)

        if refund_key in self._refunds:
            prev_fp, receipt = self._refunds[refund_key]
            if prev_fp != fp:
                raise IdempotencyConflictError(
                    f"Refund key {refund_key!r} reused with conflicting payload"
                )
            return dict(receipt)

        already = self.journal.refunded_total(transfer_key)
        if already + refund_amt > orig["amount_cents"]:
            raise InvalidAmountError(
                f"Refund {refund_amt} exceeds remaining refundable amount "
                f"({orig['amount_cents'] - already})"
            )

        orig_src = orig["src"]
        orig_dst = orig["dst"]
        if self._accounts[orig_dst] < refund_amt:
            raise InsufficientFundsError(f"{orig_dst} lacks funds to refund {refund_amt}")

        self._accounts[orig_dst] -= refund_amt
        self._accounts[orig_src] += refund_amt
        entry = self.journal.append(
            "refund",
            orig_dst,
            orig_src,
            refund_amt,
            key=refund_key,
            parent_key=transfer_key,
        )
        receipt = {
            "entry_id": entry.entry_id,
            "refund_key": refund_key,
            "transfer_key": transfer_key,
            "src": orig_dst,
            "dst": orig_src,
            "amount_cents": refund_amt,
            "status": "refunded",
        }
        self._refunds[refund_key] = (fp, receipt)
        return dict(receipt)
"""

LEDGER_TASK = FrontierTask(
    name="ledger-idempotency-14",
    category="financial-invariants",
    goal=(
        "Fix core/money.py and core/ledger.py (and ensure services/transfer_svc.py, "
        "services/refund_svc.py, services/settlement_svc.py preserve all contracts) so that "
        "transfers and refunds strictly satisfy idempotency, atomic rollback on failure, "
        "minor-unit validation, and balance conservation invariants."
    ),
    invariants=[
        "Duplicate idempotency_key/refund_key with matching parameters returns the cached receipt without double-debiting; mismatched parameters must raise IdempotencyConflictError",
        "Failed transfers or refunds (validation error, insufficient funds, audit_hook failure) must leave balances and journal untouched and must NOT poison the idempotency key",
        "Amounts must be strictly positive integers (never bool/float/<=0), self-transfers forbidden, and total_balance() conserved across transfers and refunds",
        "Partial or multiple refunds must never exceed the original transfer amount",
    ],
    public_files={
        "core/__init__.py": "",
        "storage/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "core/money.py": (
            '"""Money validation and domain exceptions."""\n\n'
            "from __future__ import annotations\n\n\n"
            "class InvalidAmountError(ValueError):\n    pass\n\n\n"
            "class InsufficientFundsError(ValueError):\n    pass\n\n\n"
            "class IdempotencyConflictError(ValueError):\n    pass\n\n\n"
            "class AccountNotFoundError(KeyError):\n    pass\n\n\n"
            "def validate_amount_cents(amount_cents: int) -> int:\n"
            '    """Require strictly positive integer minor units (reject bool, float, <= 0)."""\n'
            "    # BUG: allows 0, negatives, booleans, and floats silently\n"
            "    return int(amount_cents)\n"
        ),
        "storage/journal.py": _LEDGER_JOURNAL_REF,
        "core/ledger.py": (
            '"""Transactional account ledger with strict idempotency and rollback."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any, Callable\n\n"
            "from core.money import (\n"
            "    AccountNotFoundError,\n"
            "    IdempotencyConflictError,\n"
            "    InsufficientFundsError,\n"
            "    InvalidAmountError,\n"
            "    validate_amount_cents,\n"
            ")\n"
            "from storage.journal import Journal\n\n"
            "AuditHook = Callable[[str, str, int], None]\n\n\n"
            "class Ledger:\n"
            '    """Double-entry-like account ledger guaranteeing idempotency and atomicity.\n\n'
            "    Contract:\n"
            "    - Reusing an idempotency key with identical parameters returns the cached receipt.\n"
            "    - Reusing a committed key with different parameters raises IdempotencyConflictError.\n"
            "    - Failed transfers or refunds (validation, insufficient funds, audit_hook error)\n"
            "      must leave balances and journal untouched and must NOT poison the idempotency key.\n"
            "    - Partial or multiple refunds may not exceed the original transfer amount.\n"
            '    """\n\n'
            "    def __init__(self, journal: Journal | None = None) -> None:\n"
            "        self._accounts: dict[str, int] = {}\n"
            "        self.journal = journal or Journal()\n"
            "        self._seen_keys: set[str] = set()\n"
            "        self._transfers: dict[str, dict[str, Any]] = {}\n\n"
            "    def create_account(self, account_id: str, initial_cents: int = 0) -> None:\n"
            "        self._accounts[account_id] = initial_cents\n\n"
            "    def deposit(self, account_id: str, amount_cents: int) -> int:\n"
            "        amt = validate_amount_cents(amount_cents)\n"
            "        self._accounts[account_id] += amt\n"
            "        return self._accounts[account_id]\n\n"
            "    def balance(self, account_id: str) -> int:\n"
            "        return self._accounts[account_id]\n\n"
            "    def total_balance(self) -> int:\n"
            "        return sum(self._accounts.values())\n\n"
            "    def transfer(\n"
            "        self,\n"
            "        src: str,\n"
            "        dst: str,\n"
            "        amount_cents: int,\n"
            "        idempotency_key: str,\n"
            "        audit_hook: AuditHook | None = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        amt = validate_amount_cents(amount_cents)\n"
            "        # BUG: marks key seen before checking funds/hook and ignores duplicate key check!\n"
            "        self._seen_keys.add(idempotency_key)\n"
            "        self._accounts[src] -= amt\n"
            "        self._accounts[dst] += amt\n"
            "        if audit_hook is not None:\n"
            "            audit_hook(src, dst, amt)\n"
            "        entry = self.journal.append('transfer', src, dst, amt, key=idempotency_key)\n"
            "        receipt = {\n"
            "            'entry_id': entry.entry_id,\n"
            "            'idempotency_key': idempotency_key,\n"
            "            'src': src,\n"
            "            'dst': dst,\n"
            "            'amount_cents': amt,\n"
            "            'status': 'committed',\n"
            "        }\n"
            "        self._transfers[idempotency_key] = receipt\n"
            "        return dict(receipt)\n\n"
            "    def refund(\n"
            "        self,\n"
            "        transfer_key: str,\n"
            "        refund_key: str,\n"
            "        amount_cents: int | None = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        # BUG: always errors out instead of moving money back cleanly\n"
            "        raise NotImplementedError('refund not implemented yet')\n"
        ),
        "services/transfer_svc.py": (
            "from __future__ import annotations\n\n"
            "from core.ledger import AuditHook, Ledger\n\n\n"
            "def execute_transfer(\n"
            "    ledger: Ledger,\n"
            "    src: str,\n"
            "    dst: str,\n"
            "    amount_cents: int,\n"
            "    idempotency_key: str,\n"
            "    audit_hook: AuditHook | None = None,\n"
            ") -> dict:\n"
            "    return ledger.transfer(src, dst, amount_cents, idempotency_key, audit_hook=audit_hook)\n"
        ),
        "services/refund_svc.py": (
            "from __future__ import annotations\n\n"
            "from core.ledger import Ledger\n\n\n"
            "def issue_refund(\n"
            "    ledger: Ledger,\n"
            "    transfer_key: str,\n"
            "    refund_key: str,\n"
            "    amount_cents: int | None = None,\n"
            ") -> dict:\n"
            "    return ledger.refund(transfer_key, refund_key, amount_cents=amount_cents)\n"
        ),
        "services/settlement_svc.py": (
            "from __future__ import annotations\n\n"
            "from core.ledger import Ledger\n\n\n"
            "def settle_batch(ledger: Ledger, items: list[tuple[str, str, int, str]]) -> int:\n"
            "    for src, dst, amt, key in items:\n"
            "        ledger.transfer(src, dst, amt, key)\n"
            "    return ledger.total_balance()\n"
        ),
        # 5 decoys
        "utils/currency_fmt.py": "def fmt_usd(cents: int) -> str:\n    return f'${cents / 100:.2f}'\n",
        "utils/csv_export.py": "def to_csv_row(cols: list[str]) -> str:\n    return ','.join(cols)\n",
        "services/fee_preview.py": "def estimate_fee(cents: int) -> int:\n    return max(1, cents // 100)\n",
        "services/notify_svc.py": "def build_notice(acct: str, msg: str) -> str:\n    return f'[{acct}] {msg}'\n",
        "services/report_svc.py": "def summary_title(day: str) -> str:\n    return f'Ledger Summary {day}'\n",
        "tests/test_ledger_basic.py": (
            "import unittest\n"
            "from core.ledger import Ledger\n"
            "from services.transfer_svc import execute_transfer\n"
            "from services.refund_svc import issue_refund\n"
            "from services.settlement_svc import settle_batch\n\n\n"
            "class TestLedgerBasic(unittest.TestCase):\n"
            "    def test_idempotent_transfer_and_basic_refund(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('alice', 1000)\n"
            "        ledger.create_account('bob', 200)\n"
            "        r1 = execute_transfer(ledger, 'alice', 'bob', 300, 'tx-1')\n"
            "        r2 = execute_transfer(ledger, 'alice', 'bob', 300, 'tx-1')\n"
            "        self.assertEqual(r1['amount_cents'], 300)\n"
            "        self.assertEqual(r2['entry_id'], r1['entry_id'])\n"
            "        self.assertEqual(ledger.balance('alice'), 700)\n"
            "        self.assertEqual(ledger.balance('bob'), 500)\n"
            "        issue_refund(ledger, 'tx-1', 'rf-1')\n"
            "        self.assertEqual(ledger.balance('alice'), 1000)\n"
            "        self.assertEqual(ledger.balance('bob'), 200)\n"
            "        self.assertEqual(settle_batch(ledger, [('alice', 'bob', 100, 'tx-2')]), 1200)\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_ledger.py": (
            "import unittest\n"
            "from core.ledger import Ledger\n"
            "from core.money import (\n"
            "    AccountNotFoundError,\n"
            "    IdempotencyConflictError,\n"
            "    InsufficientFundsError,\n"
            "    InvalidAmountError,\n"
            ")\n"
            "from services.transfer_svc import execute_transfer\n"
            "from services.refund_svc import issue_refund\n\n\n"
            "class TestHiddenLedger(unittest.TestCase):\n"
            "    def test_idempotency_payload_conflict_raises(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('a', 1000)\n"
            "        ledger.create_account('b', 0)\n"
            "        ledger.create_account('c', 0)\n"
            "        execute_transfer(ledger, 'a', 'b', 250, 'k1')\n"
            "        with self.assertRaises(IdempotencyConflictError):\n"
            "            execute_transfer(ledger, 'a', 'b', 251, 'k1')\n"
            "        with self.assertRaises(IdempotencyConflictError):\n"
            "            execute_transfer(ledger, 'a', 'c', 250, 'k1')\n"
            "        self.assertEqual(ledger.balance('a'), 750)\n"
            "        self.assertEqual(ledger.balance('b'), 250)\n"
            "        self.assertEqual(ledger.balance('c'), 0)\n\n"
            "    def test_failed_transfer_does_not_poison_key_and_rolls_back(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('a', 100)\n"
            "        ledger.create_account('b', 50)\n"
            "        with self.assertRaises(InsufficientFundsError):\n"
            "            execute_transfer(ledger, 'a', 'b', 500, 'k-retry')\n"
            "        self.assertEqual(ledger.balance('a'), 100)\n"
            "        self.assertEqual(ledger.balance('b'), 50)\n"
            "        self.assertEqual(len(ledger.journal.entries()), 0)\n\n"
            "        ledger.deposit('a', 500)\n"
            "        def failing_hook(_s: str, _d: str, _amt: int) -> None:\n"
            "            raise RuntimeError('audit timeout')\n\n"
            "        with self.assertRaises(RuntimeError):\n"
            "            execute_transfer(ledger, 'a', 'b', 500, 'k-retry', audit_hook=failing_hook)\n"
            "        self.assertEqual(ledger.balance('a'), 600)\n"
            "        self.assertEqual(ledger.balance('b'), 50)\n"
            "        self.assertEqual(len(ledger.journal.entries()), 0)\n\n"
            "        # Same key must now succeed once hook recovers\n"
            "        receipt = execute_transfer(ledger, 'a', 'b', 500, 'k-retry')\n"
            "        self.assertEqual(receipt['amount_cents'], 500)\n"
            "        self.assertEqual(ledger.balance('a'), 100)\n"
            "        self.assertEqual(ledger.balance('b'), 550)\n\n"
            "    def test_validation_and_balance_conservation(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('a', 500)\n"
            "        ledger.create_account('b', 300)\n"
            "        for bad in (0, -10, True, 12.5):\n"
            "            with self.assertRaises(InvalidAmountError):\n"
            "                execute_transfer(ledger, 'a', 'b', bad, f'bad-{bad!r}')  # type: ignore[arg-type]\n"
            "        with self.assertRaises(InvalidAmountError):\n"
            "            execute_transfer(ledger, 'a', 'a', 10, 'self-tx')\n"
            "        with self.assertRaises(AccountNotFoundError):\n"
            "            execute_transfer(ledger, 'a', 'missing', 10, 'no-dst')\n"
            "        self.assertEqual(ledger.total_balance(), 800)\n\n"
            "    def test_partial_multiple_refunds_cap_and_idempotency(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('a', 1000)\n"
            "        ledger.create_account('b', 0)\n"
            "        execute_transfer(ledger, 'a', 'b', 400, 'tx-main')\n"
            "        r1 = issue_refund(ledger, 'tx-main', 'rf-a', amount_cents=150)\n"
            "        r1_dup = issue_refund(ledger, 'tx-main', 'rf-a', amount_cents=150)\n"
            "        self.assertEqual(r1['entry_id'], r1_dup['entry_id'])\n"
            "        with self.assertRaises(IdempotencyConflictError):\n"
            "            issue_refund(ledger, 'tx-main', 'rf-a', amount_cents=100)\n"
            "        issue_refund(ledger, 'tx-main', 'rf-b', amount_cents=250)\n"
            "        with self.assertRaises(InvalidAmountError):\n"
            "            issue_refund(ledger, 'tx-main', 'rf-c', amount_cents=1)\n"
            "        self.assertEqual(ledger.balance('a'), 1000)\n"
            "        self.assertEqual(ledger.balance('b'), 0)\n"
            "        self.assertEqual(ledger.total_balance(), 1000)\n\n"
            "    def test_refund_insufficient_funds_is_atomic(self) -> None:\n"
            "        ledger = Ledger()\n"
            "        ledger.create_account('a', 500)\n"
            "        ledger.create_account('b', 0)\n"
            "        ledger.create_account('c', 0)\n"
            "        execute_transfer(ledger, 'a', 'b', 300, 'tx-1')\n"
            "        execute_transfer(ledger, 'b', 'c', 250, 'tx-2')\n"
            "        with self.assertRaises(InsufficientFundsError):\n"
            "            issue_refund(ledger, 'tx-1', 'rf-1', amount_cents=200)\n"
            "        self.assertEqual(ledger.balance('b'), 50)\n"
            "        ledger.deposit('b', 200)\n"
            "        res = issue_refund(ledger, 'tx-1', 'rf-1', amount_cents=200)\n"
            "        self.assertEqual(res['amount_cents'], 200)\n"
            "        self.assertEqual(ledger.balance('a'), 400)\n"
            "        self.assertEqual(ledger.balance('b'), 50)\n"
        ),
    },
    reference_solution={
        "core/money.py": _LEDGER_MONEY_REF,
        "core/ledger.py": _LEDGER_CORE_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 2: dag-scheduler-16 (graph-execution)
# ---------------------------------------------------------------------------

_DAG_STATE_REF = """\"\"\"Task states, specs, and scheduler errors.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


PENDING = "PENDING"
RUNNING = "RUNNING"
SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
SKIPPED = "SKIPPED"
CANCELED = "CANCELED"


class CycleError(ValueError):
    pass


class UnknownTaskError(KeyError):
    pass


@dataclass
class TaskSpec:
    \"\"\"Unit of DAG execution.

    Contract:
    - Ready queue priority tie-break is deterministic: higher `priority` first,
      then lexicographically smaller `task_id` (`(-priority, task_id)`).
    - Execution budget is 1 initial attempt plus up to `max_retries` retries.
    \"\"\"

    task_id: str
    fn: Callable[[], Any]
    deps: tuple[str, ...] = ()
    priority: int = 0
    max_retries: int = 0
    status: str = field(default=PENDING)
    attempts: int = field(default=0)
"""

_DAG_GRAPH_REF = """\"\"\"Graph validation utilities for DAGScheduler.\"\"\"

from __future__ import annotations

from engine.state import CycleError, TaskSpec, UnknownTaskError


def validate_graph(tasks: dict[str, TaskSpec]) -> dict[str, list[str]]:
    \"\"\"Validate all dependencies exist and graph is acyclic; return dependents map.\"\"\"
    dependents: dict[str, list[str]] = {tid: [] for tid in tasks}
    for tid, spec in tasks.items():
        for dep in spec.deps:
            if dep not in tasks:
                raise UnknownTaskError(f"Task {tid!r} depends on unknown task {dep!r}")
            if dep == tid:
                raise CycleError(f"Self-loop detected on task {tid!r}")
            dependents[dep].append(tid)

    # Full 3-color DFS cycle detection across arbitrary cycle lengths
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {tid: WHITE for tid in tasks}

    def dfs(node: str) -> None:
        color[node] = GRAY
        for nxt in dependents[node]:
            if color[nxt] == GRAY:
                raise CycleError(f"Cycle detected involving {node!r} -> {nxt!r}")
            if color[nxt] == WHITE:
                dfs(nxt)
        color[node] = BLACK

    for tid in sorted(tasks):
        if color[tid] == WHITE:
            dfs(tid)

    return dependents
"""

_DAG_RETRY_REF = """\"\"\"Retry helper honoring exact 1 + max_retries execution budget.\"\"\"

from __future__ import annotations

from typing import Callable, Tuple, Any


def execute_with_retries(fn: Callable[[], Any], max_retries: int) -> Tuple[bool, int]:
    \"\"\"Run `fn` up to `1 + max(0, max_retries)` times; return (succeeded, attempts).\"\"\"
    budget = 1 + max(0, int(max_retries))
    attempts = 0
    for _ in range(budget):
        attempts += 1
        try:
            fn()
            return True, attempts
        except Exception:
            continue
    return False, attempts
"""

_DAG_SCHEDULER_REF = """\"\"\"Deterministic DAG scheduler with retries, failure cascade, and cancellation.\"\"\"

from __future__ import annotations

from collections import deque

from engine.graph import validate_graph
from engine.retry import execute_with_retries
from engine.state import (
    CANCELED,
    FAILED,
    PENDING,
    RUNNING,
    SKIPPED,
    SUCCEEDED,
    TaskSpec,
    UnknownTaskError,
)
from plugins.hooks import HookRecorder


class DAGScheduler:
    def __init__(self, hooks: HookRecorder | None = None) -> None:
        self._tasks: dict[str, TaskSpec] = {}
        self.hooks = hooks or HookRecorder()

    def add_task(self, spec: TaskSpec) -> None:
        if spec.task_id in self._tasks:
            raise ValueError(f"Duplicate task_id: {spec.task_id}")
        self._tasks[spec.task_id] = spec

    def cancel(self, task_id: str) -> None:
        \"\"\"Cancel `task_id` and all transitive dependents without canceling shared ancestors.\"\"\"
        if task_id not in self._tasks:
            raise UnknownTaskError(task_id)
        dependents: dict[str, list[str]] = {tid: [] for tid in self._tasks}
        for tid, spec in self._tasks.items():
            for dep in spec.deps:
                if dep in dependents:
                    dependents[dep].append(tid)

        queue: deque[str] = deque([task_id])
        seen: set[str] = set()
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if self._tasks[cur].status == PENDING:
                self._tasks[cur].status = CANCELED
            for child in dependents[cur]:
                if child not in seen:
                    queue.append(child)

    def _cascade_skip(self, root_id: str, dependents: dict[str, list[str]]) -> None:
        queue: deque[str] = deque(dependents.get(root_id, []))
        seen: set[str] = set()
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if self._tasks[cur].status == PENDING:
                self._tasks[cur].status = SKIPPED
            for child in dependents.get(cur, []):
                if child not in seen:
                    queue.append(child)

    def run(self) -> dict[str, str]:
        dependents = validate_graph(self._tasks)

        # Ensure tasks whose deps were pre-canceled are skipped/canceled cleanly
        for tid, spec in self._tasks.items():
            if spec.status == CANCELED:
                self._cascade_cancel_if_needed(tid, dependents)

        while True:
            ready = [
                spec
                for spec in self._tasks.values()
                if spec.status == PENDING
                and all(self._tasks[d].status == SUCCEEDED for d in spec.deps)
            ]
            if not ready:
                break
            ready.sort(key=lambda s: (-s.priority, s.task_id))
            spec = ready[0]
            spec.status = RUNNING
            self.hooks.on_start(spec.task_id)
            ok, attempts = execute_with_retries(spec.fn, spec.max_retries)
            spec.attempts = attempts
            if ok:
                spec.status = SUCCEEDED
                self.hooks.on_finish(spec.task_id, SUCCEEDED)
            else:
                spec.status = FAILED
                self.hooks.on_finish(spec.task_id, FAILED)
                self._cascade_skip(spec.task_id, dependents)

        return {tid: spec.status for tid, spec in self._tasks.items()}

    def _cascade_cancel_if_needed(self, root_id: str, dependents: dict[str, list[str]]) -> None:
        queue: deque[str] = deque(dependents.get(root_id, []))
        seen: set[str] = set()
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if self._tasks[cur].status == PENDING:
                self._tasks[cur].status = CANCELED
            for child in dependents.get(cur, []):
                if child not in seen:
                    queue.append(child)
"""

DAG_TASK = FrontierTask(
    name="dag-scheduler-16",
    category="graph-execution",
    goal=(
        "Fix engine/graph.py, engine/retry.py, and engine/scheduler.py so DAGScheduler "
        "enforces deterministic ready ordering ((-priority, task_id)), pre-execution cycle "
        "validation without side effects, exact retry budgets (1 + max_retries), failure-skip "
        "cascading, and dependent-only cancellation."
    ),
    invariants=[
        "validate_graph must detect unknown dependencies, self-loops, and cycles of any length BEFORE any task runs or hook fires",
        "Ready tasks execute strictly in (-priority, task_id) order",
        "Task attempt budget is 1 initial attempt + max_retries retries; permanent failure cascades SKIPPED to all transitive dependents without blocking independent branches",
        "cancel(task_id) cancels task_id and all transitive dependents while preserving shared ancestors needed by non-canceled branches",
    ],
    public_files={
        "engine/__init__.py": "",
        "plugins/__init__.py": "",
        "utils/__init__.py": "",
        "services/__init__.py": "",
        "tests/__init__.py": "",
        "engine/state.py": _DAG_STATE_REF,
        "engine/graph.py": (
            '"""Graph validation utilities for DAGScheduler."""\n\n'
            "from __future__ import annotations\n\n"
            "from engine.state import CycleError, TaskSpec, UnknownTaskError\n\n\n"
            "def validate_graph(tasks: dict[str, TaskSpec]) -> dict[str, list[str]]:\n"
            "    dependents: dict[str, list[str]] = {tid: [] for tid in tasks}\n"
            "    for tid, spec in tasks.items():\n"
            "        for dep in spec.deps:\n"
            "            if dep not in tasks:\n"
            "                raise UnknownTaskError(dep)\n"
            "            dependents[dep].append(tid)\n"
            "            # BUG: only checks 2-node direct cycles, misses self-loops and 3+ cycles\n"
            "            if tid in tasks[dep].deps:\n"
            "                raise CycleError(f'2-cycle between {tid} and {dep}')\n"
            "    return dependents\n"
        ),
        "engine/retry.py": (
            '"""Retry helper honoring exact 1 + max_retries execution budget."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any, Callable, Tuple\n\n\n"
            "def execute_with_retries(fn: Callable[[], Any], max_retries: int) -> Tuple[bool, int]:\n"
            "    # BUG: range(max_retries) never runs when max_retries == 0 and under-counts by 1!\n"
            "    attempts = 0\n"
            "    for _ in range(max_retries):\n"
            "        attempts += 1\n"
            "        try:\n"
            "            fn()\n"
            "            return True, attempts\n"
            "        except Exception:\n"
            "            continue\n"
            "    return False, attempts\n"
        ),
        "engine/scheduler.py": (
            '"""Deterministic DAG scheduler with retries, failure cascade, and cancellation."""\n\n'
            "from __future__ import annotations\n\n"
            "from engine.graph import validate_graph\n"
            "from engine.retry import execute_with_retries\n"
            "from engine.state import CANCELED, FAILED, PENDING, RUNNING, SKIPPED, SUCCEEDED, TaskSpec\n"
            "from plugins.hooks import HookRecorder\n\n\n"
            "class DAGScheduler:\n"
            "    def __init__(self, hooks: HookRecorder | None = None) -> None:\n"
            "        self._tasks: dict[str, TaskSpec] = {}\n"
            "        self.hooks = hooks or HookRecorder()\n\n"
            "    def add_task(self, spec: TaskSpec) -> None:\n"
            "        self._tasks[spec.task_id] = spec\n\n"
            "    def cancel(self, task_id: str) -> None:\n"
            "        # BUG: only cancels the single node, not transitive dependents\n"
            "        self._tasks[task_id].status = CANCELED\n\n"
            "    def run(self) -> dict[str, str]:\n"
            "        # BUG: insertion order instead of (-priority, task_id); no failure cascade\n"
            "        validate_graph(self._tasks)\n"
            "        for spec in self._tasks.values():\n"
            "            if spec.status != PENDING:\n"
            "                continue\n"
            "            spec.status = RUNNING\n"
            "            self.hooks.on_start(spec.task_id)\n"
            "            ok, attempts = execute_with_retries(spec.fn, spec.max_retries)\n"
            "            spec.attempts = attempts\n"
            "            spec.status = SUCCEEDED if ok else FAILED\n"
            "            self.hooks.on_finish(spec.task_id, spec.status)\n"
            "        return {tid: s.status for tid, s in self._tasks.items()}\n"
        ),
        "plugins/hooks.py": (
            "from __future__ import annotations\n\n\n"
            "class HookRecorder:\n"
            "    def __init__(self) -> None:\n"
            "        self.events: list[tuple[str, str, str | None]] = []\n\n"
            "    def on_start(self, task_id: str) -> None:\n"
            "        self.events.append(('start', task_id, None))\n\n"
            "    def on_finish(self, task_id: str, status: str) -> None:\n"
            "        self.events.append(('finish', task_id, status))\n"
        ),
        # 6 decoys
        "utils/topo_fmt.py": "def format_nodes(ids: list[str]) -> str:\n    return ' -> '.join(ids)\n",
        "utils/metrics.py": "def avg(xs: list[float]) -> float:\n    return sum(xs) / len(xs) if xs else 0.0\n",
        "utils/cron_expr.py": "def is_hourly(expr: str) -> bool:\n    return expr.startswith('0 ')\n",
        "services/worker_pool.py": "def default_workers() -> int:\n    return 4\n",
        "services/alerting.py": "def format_alert(task_id: str) -> str:\n    return f'ALERT:{task_id}'\n",
        "services/checkpoint_io.py": "def checkpoint_name(run_id: str) -> str:\n    return f'{run_id}.ckpt'\n",
        "tests/test_dag_basic.py": (
            "import unittest\n"
            "from engine.scheduler import DAGScheduler\n"
            "from engine.state import SUCCEEDED, TaskSpec\n\n\n"
            "class TestDAGBasic(unittest.TestCase):\n"
            "    def test_diamond_and_basic_retry(self) -> None:\n"
            "        order: list[str] = []\n"
            "        flaky = {'n': 0}\n"
            "        def run_b() -> None:\n"
            "            flaky['n'] += 1\n"
            "            if flaky['n'] < 2:\n"
            "                raise RuntimeError('transient')\n"
            "            order.append('b')\n"
            "        sched = DAGScheduler()\n"
            "        # Register leaf before root to test dependency respect\n"
            "        sched.add_task(TaskSpec('leaf', lambda: order.append('leaf'), deps=('b', 'c')))\n"
            "        sched.add_task(TaskSpec('b', run_b, deps=('root',), max_retries=1))\n"
            "        sched.add_task(TaskSpec('c', lambda: order.append('c'), deps=('root',)))\n"
            "        sched.add_task(TaskSpec('root', lambda: order.append('root')))\n"
            "        res = sched.run()\n"
            "        self.assertEqual(res['leaf'], SUCCEEDED)\n"
            "        self.assertEqual(order[0], 'root')\n"
            "        self.assertEqual(order[-1], 'leaf')\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_dag.py": (
            "import unittest\n"
            "from engine.scheduler import DAGScheduler\n"
            "from engine.state import CANCELED, FAILED, PENDING, SKIPPED, SUCCEEDED, CycleError, TaskSpec\n"
            "from plugins.hooks import HookRecorder\n\n\n"
            "class TestHiddenDAG(unittest.TestCase):\n"
            "    def test_deterministic_priority_and_lex_tie_break(self) -> None:\n"
            "        order: list[str] = []\n"
            "        sched = DAGScheduler()\n"
            "        sched.add_task(TaskSpec('z_low', lambda: order.append('z_low'), priority=1))\n"
            "        sched.add_task(TaskSpec('b_high', lambda: order.append('b_high'), priority=10))\n"
            "        sched.add_task(TaskSpec('a_high', lambda: order.append('a_high'), priority=10))\n"
            "        sched.add_task(TaskSpec('m_mid', lambda: order.append('m_mid'), priority=5))\n"
            "        sched.run()\n"
            "        self.assertEqual(order, ['a_high', 'b_high', 'm_mid', 'z_low'])\n\n"
            "    def test_three_node_cycle_and_self_loop_do_not_mutate_state(self) -> None:\n"
            "        hooks = HookRecorder()\n"
            "        sched = DAGScheduler(hooks=hooks)\n"
            "        sched.add_task(TaskSpec('ok_root', lambda: None))\n"
            "        sched.add_task(TaskSpec('a', lambda: None, deps=('c',)))\n"
            "        sched.add_task(TaskSpec('b', lambda: None, deps=('a',)))\n"
            "        sched.add_task(TaskSpec('c', lambda: None, deps=('b',)))\n"
            "        with self.assertRaises(CycleError):\n"
            "            sched.run()\n"
            "        self.assertEqual(hooks.events, [])\n"
            "        self.assertEqual(sched._tasks['ok_root'].status, PENDING)\n\n"
            "        hooks2 = HookRecorder()\n"
            "        sched2 = DAGScheduler(hooks=hooks2)\n"
            "        sched2.add_task(TaskSpec('self', lambda: None, deps=('self',)))\n"
            "        with self.assertRaises(CycleError):\n"
            "            sched2.run()\n"
            "        self.assertEqual(hooks2.events, [])\n\n"
            "    def test_permanent_failure_cascades_skipped_preserving_independent_branch(self) -> None:\n"
            "        ran: list[str] = []\n"
            "        def boom() -> None:\n"
            "            raise RuntimeError('permanent')\n"
            "        sched = DAGScheduler()\n"
            "        sched.add_task(TaskSpec('bad_root', boom, max_retries=1))\n"
            "        sched.add_task(TaskSpec('mid', lambda: ran.append('mid'), deps=('bad_root',)))\n"
            "        sched.add_task(TaskSpec('leaf', lambda: ran.append('leaf'), deps=('mid',)))\n"
            "        sched.add_task(TaskSpec('indep', lambda: ran.append('indep')))\n"
            "        res = sched.run()\n"
            "        self.assertEqual(res['bad_root'], FAILED)\n"
            "        self.assertEqual(res['mid'], SKIPPED)\n"
            "        self.assertEqual(res['leaf'], SKIPPED)\n"
            "        self.assertEqual(res['indep'], SUCCEEDED)\n"
            "        self.assertEqual(ran, ['indep'])\n\n"
            "    def test_cancel_propagates_to_dependents_preserving_shared_ancestor(self) -> None:\n"
            "        ran: list[str] = []\n"
            "        sched = DAGScheduler()\n"
            "        sched.add_task(TaskSpec('shared', lambda: ran.append('shared')))\n"
            "        sched.add_task(TaskSpec('left', lambda: ran.append('left'), deps=('shared',)))\n"
            "        sched.add_task(TaskSpec('left_child', lambda: ran.append('left_child'), deps=('left',)))\n"
            "        sched.add_task(TaskSpec('right', lambda: ran.append('right'), deps=('shared',)))\n"
            "        sched.cancel('left')\n"
            "        res = sched.run()\n"
            "        self.assertEqual(res['shared'], SUCCEEDED)\n"
            "        self.assertEqual(res['right'], SUCCEEDED)\n"
            "        self.assertEqual(res['left'], CANCELED)\n"
            "        self.assertEqual(res['left_child'], CANCELED)\n"
            "        self.assertEqual(ran, ['shared', 'right'])\n\n"
            "    def test_zero_and_multi_retry_exact_attempt_counts(self) -> None:\n"
            "        counts = {'zero': 0, 'two': 0}\n"
            "        def fail_zero() -> None:\n"
            "            counts['zero'] += 1\n"
            "            raise RuntimeError('x')\n"
            "        def fail_two() -> None:\n"
            "            counts['two'] += 1\n"
            "            raise RuntimeError('y')\n"
            "        sched = DAGScheduler()\n"
            "        sched.add_task(TaskSpec('t0', fail_zero, max_retries=0))\n"
            "        sched.add_task(TaskSpec('t2', fail_two, max_retries=2))\n"
            "        res = sched.run()\n"
            "        self.assertEqual(res['t0'], FAILED)\n"
            "        self.assertEqual(res['t2'], FAILED)\n"
            "        self.assertEqual(counts['zero'], 1)\n"
            "        self.assertEqual(counts['two'], 3)\n"
        ),
    },
    reference_solution={
        "engine/graph.py": _DAG_GRAPH_REF,
        "engine/retry.py": _DAG_RETRY_REF,
        "engine/scheduler.py": _DAG_SCHEDULER_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 3: lru-ttl-cache-15 (caching-coherence)
# ---------------------------------------------------------------------------

_CACHE_CLOCK_REF = """\"\"\"Deterministic injectable clock for cache TTL testing.\"\"\"

from __future__ import annotations


class ManualClock:
    def __init__(self, initial: float = 0.0) -> None:
        self._now = float(initial)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now
"""

_CACHE_LRU_REF = """\"\"\"In-memory LRU + TTL cache with exact namespace invalidation and stats.\"\"\"

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from cache.clock import ManualClock

_UNSET = object()


@dataclass
class _Entry:
    value: Any
    expires_at: float | None


class LRUTTLCache:
    \"\"\"LRU cache with per-entry monotonic TTL expiration.

    Contract:
    - capacity == 0 stores nothing cleanly; capacity < 0 raises ValueError.
    - ttl <= 0 immediately expires (removes any existing entry and stores nothing).
    - ttl is None never expires.
    - Updating an existing key at full capacity refreshes recency and TTL without eviction.
    - get() on an expired entry purges it, frees capacity, increments expirations + misses.
    - invalidate_namespace(ns) removes keys == ns or starting with f"{ns}:" (never ns+'0').
    \"\"\"

    def __init__(
        self,
        capacity: int,
        default_ttl: float | None = None,
        clock: ManualClock | None = None,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = int(capacity)
        self.default_ttl = default_ttl
        self.clock = clock or ManualClock()
        self._store: OrderedDict[str, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _is_expired(self, entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _purge_expired(self) -> int:
        now = self.clock.now()
        expired_keys = [k for k, v in self._store.items() if self._is_expired(v, now)]
        for k in expired_keys:
            del self._store[k]
            self._expirations += 1
        return len(expired_keys)

    def _compute_expires_at(self, ttl: Any) -> float | None:
        effective = self.default_ttl if ttl is _UNSET else ttl
        if effective is None:
            return None
        return self.clock.now() + float(effective)

    def get_with_expiry(self, key: str) -> tuple[Any, float | None] | None:
        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            return None
        if self._is_expired(entry, self.clock.now()):
            del self._store[key]
            self._expirations += 1
            self._misses += 1
            return None
        self._store.move_to_end(key)
        self._hits += 1
        return entry.value, entry.expires_at

    def get(self, key: str) -> Any:
        res = self.get_with_expiry(key)
        return None if res is None else res[0]

    def put(self, key: str, value: Any, ttl: Any = _UNSET) -> None:
        if self.capacity == 0:
            return
        effective = self.default_ttl if ttl is _UNSET else ttl
        if effective is not None and float(effective) <= 0:
            self._store.pop(key, None)
            return
        expires_at = None if effective is None else self.clock.now() + float(effective)
        self.put_with_expires_at(key, value, expires_at)

    def put_with_expires_at(self, key: str, value: Any, expires_at: float | None) -> None:
        if self.capacity == 0:
            return
        if expires_at is not None and self.clock.now() >= expires_at:
            self._store.pop(key, None)
            return
        if key in self._store:
            self._store[key] = _Entry(value=value, expires_at=expires_at)
            self._store.move_to_end(key)
            return
        self._purge_expired()
        while len(self._store) >= self.capacity:
            self._store.popitem(last=False)
            self._evictions += 1
        self._store[key] = _Entry(value=value, expires_at=expires_at)
        self._store.move_to_end(key)

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def invalidate_namespace(self, namespace: str) -> int:
        prefix = f"{namespace}:"
        victim_keys = [k for k in self._store if k == namespace or k.startswith(prefix)]
        for k in victim_keys:
            del self._store[k]
        return len(victim_keys)

    def size(self) -> int:
        self._purge_expired()
        return len(self._store)

    def stats(self) -> dict[str, int]:
        self._purge_expired()
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "expirations": self._expirations,
            "size": len(self._store),
        }
"""

_CACHE_TIERED_REF = """\"\"\"Coherent two-tier L1/L2 cache preserving remaining TTL on promotion.\"\"\"

from __future__ import annotations

from typing import Any

from cache.lru import LRUTTLCache, _UNSET


class TieredCache:
    \"\"\"Two-level cache where writes stay coherent and L2->L1 promotion preserves TTL.\"\"\"

    def __init__(self, l1: LRUTTLCache, l2: LRUTTLCache) -> None:
        self.l1 = l1
        self.l2 = l2

    def put(self, key: str, value: Any, ttl: Any = _UNSET) -> None:
        self.l1.put(key, value, ttl=ttl)
        self.l2.put(key, value, ttl=ttl)

    def get(self, key: str) -> Any:
        hit1 = self.l1.get_with_expiry(key)
        if hit1 is not None:
            return hit1[0]
        hit2 = self.l2.get_with_expiry(key)
        if hit2 is None:
            return None
        value, expires_at = hit2
        self.l1.put_with_expires_at(key, value, expires_at)
        return value

    def delete(self, key: str) -> bool:
        d1 = self.l1.delete(key)
        d2 = self.l2.delete(key)
        return d1 or d2

    def invalidate_namespace(self, namespace: str) -> int:
        c1 = self.l1.invalidate_namespace(namespace)
        c2 = self.l2.invalidate_namespace(namespace)
        return max(c1, c2)
"""

CACHE_TASK = FrontierTask(
    name="lru-ttl-cache-15",
    category="caching-coherence",
    goal=(
        "Fix cache/lru.py and cache/tiered.py (preserving callers in services/profile_repo.py "
        "and services/session_repo.py) so LRUTTLCache and TieredCache maintain strict LRU order, "
        "TTL expiration/capacity reclamation, edge-case safety, namespace-boundary invalidation, "
        "and L1/L2 coherence with remaining-TTL preservation on promotion."
    ),
    invariants=[
        "Updating an existing key at full capacity must refresh recency and TTL without evicting another entry",
        "Reading an expired entry must remove it, reclaim capacity, and count as a miss (never a hit); capacity==0 and ttl<=0 must behave cleanly",
        "TieredCache.put and delete stay coherent across L1/L2, and L2->L1 promotion must preserve remaining expires_at rather than resetting TTL",
        "invalidate_namespace('user:42') must remove 'user:42:*' without matching sibling prefixes like 'user:420:*'",
    ],
    public_files={
        "cache/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "cache/clock.py": _CACHE_CLOCK_REF,
        "cache/lru.py": (
            '"""In-memory LRU + TTL cache."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n"
            "from cache.clock import ManualClock\n\n"
            "_UNSET = object()\n\n\n"
            "class LRUTTLCache:\n"
            '    """LRU cache with per-entry monotonic TTL expiration.\n\n'
            "    Contract:\n"
            "    - capacity == 0 stores nothing cleanly; capacity < 0 raises ValueError.\n"
            "    - ttl <= 0 immediately expires (removes any existing entry and stores nothing).\n"
            "    - ttl is None never expires.\n"
            "    - Updating an existing key at full capacity refreshes recency and TTL without eviction.\n"
            "    - get() on an expired entry purges it, frees capacity, increments expirations + misses.\n"
            "    - invalidate_namespace(ns) removes keys == ns or starting with f'{ns}:' (never ns+'0').\n"
            '    """\n\n'
            "    def __init__(self, capacity: int, default_ttl: float | None = None, clock: ManualClock | None = None) -> None:\n"
            "        self.capacity = capacity\n"
            "        self.default_ttl = default_ttl\n"
            "        self.clock = clock or ManualClock()\n"
            "        self._data: dict[str, tuple[Any, float | None]] = {}\n"
            "        self._order: list[str] = []\n"
            "        self._hits = 0\n"
            "        self._misses = 0\n"
            "        self._evictions = 0\n"
            "        self._expirations = 0\n\n"
            "    def get(self, key: str) -> Any:\n"
            "        # BUG: ignores TTL expiration and never updates LRU recency on hit!\n"
            "        if key not in self._data:\n"
            "            self._misses += 1\n"
            "            return None\n"
            "        self._hits += 1\n"
            "        return self._data[key][0]\n\n"
            "    def put(self, key: str, value: Any, ttl: Any = _UNSET) -> None:\n"
            "        # BUG: evicts even when key already exists and ignores capacity==0 / ttl<=0\n"
            "        if len(self._data) >= self.capacity:\n"
            "            victim = self._order.pop(0)\n"
            "            self._data.pop(victim, None)\n"
            "            self._evictions += 1\n"
            "        eff = self.default_ttl if ttl is _UNSET else ttl\n"
            "        exp = None if eff is None else self.clock.now() + float(eff)\n"
            "        self._data[key] = (value, exp)\n"
            "        if key not in self._order:\n"
            "            self._order.append(key)\n\n"
            "    def delete(self, key: str) -> bool:\n"
            "        existed = key in self._data\n"
            "        self._data.pop(key, None)\n"
            "        if key in self._order:\n"
            "            self._order.remove(key)\n"
            "        return existed\n\n"
            "    def invalidate_namespace(self, namespace: str) -> int:\n"
            "        # BUG: prefix without ':' boundary collides with user:420\n"
            "        victims = [k for k in list(self._data) if k.startswith(namespace)]\n"
            "        for k in victims:\n"
            "            self.delete(k)\n"
            "        return len(victims)\n\n"
            "    def size(self) -> int:\n"
            "        return len(self._data)\n\n"
            "    def stats(self) -> dict[str, int]:\n"
            "        return {'hits': self._hits, 'misses': self._misses, 'evictions': self._evictions, 'expirations': self._expirations, 'size': len(self._data)}\n"
        ),
        "cache/tiered.py": (
            '"""Two-level cache."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n"
            "from cache.lru import LRUTTLCache, _UNSET\n\n\n"
            "class TieredCache:\n"
            "    def __init__(self, l1: LRUTTLCache, l2: LRUTTLCache) -> None:\n"
            "        self.l1 = l1\n"
            "        self.l2 = l2\n\n"
            "    def put(self, key: str, value: Any, ttl: Any = _UNSET) -> None:\n"
            "        # BUG: only writes to L1, leaving L2 stale\n"
            "        self.l1.put(key, value, ttl=ttl)\n\n"
            "    def get(self, key: str) -> Any:\n"
            "        val = self.l1.get(key)\n"
            "        if val is not None:\n"
            "            return val\n"
            "        val2 = self.l2.get(key)\n"
            "        if val2 is not None:\n"
            "            # BUG: promotion resets TTL to l1 default_ttl!\n"
            "            self.l1.put(key, val2)\n"
            "        return val2\n\n"
            "    def delete(self, key: str) -> bool:\n"
            "        return self.l1.delete(key)\n\n"
            "    def invalidate_namespace(self, namespace: str) -> int:\n"
            "        return self.l1.invalidate_namespace(namespace)\n"
        ),
        "services/profile_repo.py": (
            "from __future__ import annotations\n\n"
            "from cache.tiered import TieredCache\n\n\n"
            "def cache_profile(cache: TieredCache, user_id: str, data: dict) -> None:\n"
            "    cache.put(f'user:{user_id}:profile', data)\n\n"
            "def fetch_profile(cache: TieredCache, user_id: str) -> dict | None:\n"
            "    return cache.get(f'user:{user_id}:profile')\n"
        ),
        "services/session_repo.py": (
            "from __future__ import annotations\n\n"
            "from cache.lru import LRUTTLCache\n\n\n"
            "def save_session(cache: LRUTTLCache, user_id: str, sid: str) -> None:\n"
            "    cache.put(f'user:{user_id}:session', sid)\n"
        ),
        # 6 decoys
        "utils/hash_key.py": "def norm_key(s: str) -> str:\n    return s.strip().lower()\n",
        "utils/bytes_fmt.py": "def kb(n: int) -> float:\n    return round(n / 1024.0, 2)\n",
        "services/warmup_svc.py": "def keys_to_warm() -> list[str]:\n    return []\n",
        "services/quota_svc.py": "def max_entries() -> int:\n    return 1000\n",
        "services/telemetry_svc.py": "def hit_ratio(h: int, m: int) -> float:\n    return h / (h + m) if (h + m) else 0.0\n",
        "services/gc_svc.py": "def gc_interval_sec() -> int:\n    return 60\n",
        "tests/test_cache_basic.py": (
            "import unittest\n"
            "from cache.clock import ManualClock\n"
            "from cache.lru import LRUTTLCache\n\n\n"
            "class TestCacheBasic(unittest.TestCase):\n"
            "    def test_basic_lru_and_ttl(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        c = LRUTTLCache(capacity=2, default_ttl=10.0, clock=clk)\n"
            "        c.put('a', 1)\n"
            "        c.put('b', 2)\n"
            "        self.assertEqual(c.get('a'), 1)  # touches 'a'\n"
            "        c.put('c', 3)  # should evict 'b'\n"
            "        self.assertIsNone(c.get('b'))\n"
            "        self.assertEqual(c.get('a'), 1)\n"
            "        clk.advance(11.0)\n"
            "        self.assertIsNone(c.get('a'))\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_cache.py": (
            "import unittest\n"
            "from cache.clock import ManualClock\n"
            "from cache.lru import LRUTTLCache\n"
            "from cache.tiered import TieredCache\n"
            "from services.profile_repo import cache_profile, fetch_profile\n\n\n"
            "class TestHiddenCache(unittest.TestCase):\n"
            "    def test_update_existing_at_full_capacity_refreshes_ttl_and_no_eviction(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        c = LRUTTLCache(capacity=2, default_ttl=10.0, clock=clk)\n"
            "        c.put('a', 1)\n"
            "        c.put('b', 2)\n"
            "        clk.advance(8.0)\n"
            "        c.put('a', 10, ttl=10.0)\n"
            "        self.assertEqual(c.stats()['evictions'], 0)\n"
            "        self.assertEqual(c.size(), 2)\n"
            "        clk.advance(4.0)  # t=12: b expired, a still alive until t=18\n"
            "        self.assertIsNone(c.get('b'))\n"
            "        self.assertEqual(c.get('a'), 10)\n\n"
            "    def test_expired_get_frees_capacity_and_counts_as_miss(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        c = LRUTTLCache(capacity=2, default_ttl=5.0, clock=clk)\n"
            "        c.put('a', 1)\n"
            "        c.put('b', 2)\n"
            "        clk.advance(6.0)\n"
            "        self.assertIsNone(c.get('a'))\n"
            "        c.put('c', 3)\n"
            "        self.assertEqual(c.stats()['evictions'], 0)\n"
            "        self.assertEqual(c.stats()['misses'], 1)\n"
            "        self.assertEqual(c.stats()['hits'], 0)\n"
            "        self.assertEqual(c.size(), 1)\n\n"
            "    def test_edge_capacity_zero_nonpositive_ttl_and_no_ttl(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        zero = LRUTTLCache(capacity=0, default_ttl=10.0, clock=clk)\n"
            "        zero.put('x', 1)\n"
            "        self.assertIsNone(zero.get('x'))\n"
            "        self.assertEqual(zero.size(), 0)\n\n"
            "        c = LRUTTLCache(capacity=3, default_ttl=10.0, clock=clk)\n"
            "        c.put('perm', 'alive', ttl=None)\n"
            "        c.put('dead', 'val', ttl=5.0)\n"
            "        c.put('dead', 'override', ttl=0.0)\n"
            "        self.assertIsNone(c.get('dead'))\n"
            "        clk.advance(1000.0)\n"
            "        self.assertEqual(c.get('perm'), 'alive')\n\n"
            "    def test_tiered_coherence_and_promotion_preserves_remaining_ttl(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        l1 = LRUTTLCache(capacity=1, default_ttl=100.0, clock=clk)\n"
            "        l2 = LRUTTLCache(capacity=4, default_ttl=10.0, clock=clk)\n"
            "        tc = TieredCache(l1, l2)\n"
            "        cache_profile(tc, 'u1', {'name': 'Ada'})\n"
            "        self.assertEqual(fetch_profile(tc, 'u1'), {'name': 'Ada'})\n"
            "        tc.put('user:u2:profile', {'name': 'Grace'}, ttl=10.0)\n"
            "        self.assertEqual(l2.get('user:u2:profile'), {'name': 'Grace'})\n"
            "        l2.put('promo', 'v', ttl=10.0)\n"
            "        clk.advance(7.0)  # remaining TTL on promo in L2 is 3.0s\n"
            "        self.assertEqual(tc.get('promo'), 'v')  # promotes to L1 with 3.0s left, NOT 100s!\n"
            "        clk.advance(4.0)  # total 11s since promo inserted at L2 -> MUST be expired in L1 too!\n"
            "        self.assertIsNone(tc.get('promo'))\n"
            "        tc.put('k_del', 123, ttl=50.0)\n"
            "        self.assertTrue(tc.delete('k_del'))\n"
            "        self.assertIsNone(l1.get('k_del'))\n"
            "        self.assertIsNone(l2.get('k_del'))\n"
            "        self.assertIsNone(fetch_profile(tc, 'missing'))\n\n"
            "    def test_invalidate_namespace_boundary_isolation(self) -> None:\n"
            "        clk = ManualClock()\n"
            "        c = LRUTTLCache(capacity=10, clock=clk)\n"
            "        c.put('user:42:profile', 'p42')\n"
            "        c.put('user:42:session', 's42')\n"
            "        c.put('user:420:profile', 'p420')\n"
            "        c.put('user:42_extra:profile', 'px')\n"
            "        removed = c.invalidate_namespace('user:42')\n"
            "        self.assertEqual(removed, 2)\n"
            "        self.assertIsNone(c.get('user:42:profile'))\n"
            "        self.assertEqual(c.get('user:420:profile'), 'p420')\n"
            "        self.assertEqual(c.get('user:42_extra:profile'), 'px')\n"
        ),
    },
    reference_solution={
        "cache/lru.py": _CACHE_LRU_REF,
        "cache/tiered.py": _CACHE_TIERED_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 4: rbac-policy-compiler-15 (security-policy)
# ---------------------------------------------------------------------------

_RBAC_MODELS_REF = """\"\"\"RBAC policy models.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field


ALLOW = "ALLOW"
DENY = "DENY"


@dataclass(frozen=True)
class Rule:
    effect: str  # ALLOW | DENY
    action: str
    resource: str
    owner_only: bool = False
    allowed_envs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Role:
    name: str
    rules: tuple[Rule, ...] = ()
    parents: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequestContext:
    subject: str
    roles: tuple[str, ...]
    action: str
    resource: str
    owner_id: str | None = None
    env: str | None = None
"""

_RBAC_MATCHER_REF = """\"\"\"Colon-segment-aware pattern matching for RBAC actions and resources.\"\"\"

from __future__ import annotations


def match_pattern(pattern: str, target: str) -> bool:
    \"\"\"Match colon-separated segments:

    - Literal token matches exact segment.
    - '*' matches exactly ONE non-empty segment (never crosses ':').
    - '**' matches ZERO or more segments.
    \"\"\"
    p_parts = pattern.split(":") if pattern else []
    t_parts = target.split(":") if target else []
    n, m = len(p_parts), len(t_parts)

    dp = [[False] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = True
    for i in range(1, n + 1):
        if p_parts[i - 1] == "**":
            dp[i][0] = dp[i - 1][0]

    for i in range(1, n + 1):
        tok = p_parts[i - 1]
        for j in range(1, m + 1):
            if tok == "**":
                dp[i][j] = dp[i - 1][j] or dp[i][j - 1]
            elif tok == "*":
                dp[i][j] = bool(t_parts[j - 1]) and dp[i - 1][j - 1]
            else:
                dp[i][j] = (tok == t_parts[j - 1]) and dp[i - 1][j - 1]
    return dp[n][m]
"""

_RBAC_RESOLVER_REF = """\"\"\"Cycle-safe role inheritance graph resolver.\"\"\"

from __future__ import annotations

from collections import deque

from auth.models import Role


def resolve_roles(role_names: tuple[str, ...] | list[str], registry: dict[str, Role]) -> list[Role]:
    \"\"\"Traverse inherited roles cleanly; handles cycles, diamonds, and unknown roles.\"\"\"
    queue: deque[str] = deque(role_names)
    visited: set[str] = set()
    resolved: list[Role] = []
    while queue:
        name = queue.popleft()
        if name in visited:
            continue
        visited.add(name)
        role = registry.get(name)
        if role is None:
            continue
        resolved.append(role)
        for parent in role.parents:
            if parent not in visited:
                queue.append(parent)
    return resolved
"""

_RBAC_EVALUATOR_REF = """\"\"\"Fail-closed RBAC policy evaluator with strict explicit-DENY precedence.\"\"\"

from __future__ import annotations

from auth.matcher import match_pattern
from auth.models import ALLOW, DENY, RequestContext, Role, Rule
from auth.resolver import resolve_roles


def _conditions_hold(rule: Rule, ctx: RequestContext) -> bool:
    if rule.owner_only:
        if not ctx.owner_id or ctx.subject != ctx.owner_id:
            return False
    if rule.allowed_envs:
        if not ctx.env or ctx.env not in rule.allowed_envs:
            return False
    return True


def is_allowed(ctx: RequestContext, registry: dict[str, Role]) -> bool:
    \"\"\"Evaluate authorization with explicit DENY > ALLOW > default-deny.\"\"\"
    roles = resolve_roles(ctx.roles, registry)
    has_allow = False
    for role in roles:
        for rule in role.rules:
            if not match_pattern(rule.action, ctx.action):
                continue
            if not match_pattern(rule.resource, ctx.resource):
                continue
            if not _conditions_hold(rule, ctx):
                continue
            if rule.effect == DENY:
                return False
            if rule.effect == ALLOW:
                has_allow = True
    return has_allow
"""

RBAC_TASK = FrontierTask(
    name="rbac-policy-compiler-15",
    category="security-policy",
    goal=(
        "Fix auth/matcher.py, auth/resolver.py, and auth/evaluator.py (preserving "
        "services/api_guard.py) so RBAC authorization enforces segment-aware '*' vs '**' "
        "matching, cycle/diamond-safe role resolution without crashes on unknown roles, "
        "fail-closed conditional predicates, and explicit DENY precedence."
    ),
    invariants=[
        "Explicit DENY always overrides ALLOW regardless of role inheritance depth or rule ordering",
        "Role inheritance cycles, diamond graphs, and unknown/empty role names must never crash and must fail-closed by default",
        "Colon-segment globbing: '*' matches exactly one segment (cannot cross ':'), while '**' matches zero or more segments",
        "owner_only and allowed_envs predicates must fail-closed when context fields (owner_id, env) are None or mismatched",
    ],
    public_files={
        "auth/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "auth/models.py": _RBAC_MODELS_REF,
        "auth/matcher.py": (
            '"""Colon-segment-aware pattern matching for RBAC actions and resources."""\n\n'
            "from __future__ import annotations\n\n"
            "import fnmatch\n\n\n"
            "def match_pattern(pattern: str, target: str) -> bool:\n"
            "    # BUG: fnmatch lets '*' cross ':', breaking single-segment isolation and '**'\n"
            "    return fnmatch.fnmatchcase(target, pattern)\n"
        ),
        "auth/resolver.py": (
            '"""Cycle-safe role inheritance graph resolver."""\n\n'
            "from __future__ import annotations\n\n"
            "from auth.models import Role\n\n\n"
            "def resolve_roles(role_names: tuple[str, ...] | list[str], registry: dict[str, Role]) -> list[Role]:\n"
            "    # BUG: naive recursion crashes on cycles and unknown roles\n"
            "    out: list[Role] = []\n"
            "    for name in role_names:\n"
            "        role = registry[name]\n"
            "        out.append(role)\n"
            "        out.extend(resolve_roles(role.parents, registry))\n"
            "    return out\n"
        ),
        "auth/evaluator.py": (
            '"""Fail-closed RBAC policy evaluator with strict explicit-DENY precedence."""\n\n'
            "from __future__ import annotations\n\n"
            "from auth.matcher import match_pattern\n"
            "from auth.models import ALLOW, RequestContext, Role\n"
            "from auth.resolver import resolve_roles\n\n\n"
            "def is_allowed(ctx: RequestContext, registry: dict[str, Role]) -> bool:\n"
            "    # BUG: returns True immediately on first ALLOW, ignoring DENY and conditions!\n"
            "    for role in resolve_roles(ctx.roles, registry):\n"
            "        for rule in role.rules:\n"
            "            if rule.effect == ALLOW and match_pattern(rule.action, ctx.action) and match_pattern(rule.resource, ctx.resource):\n"
            "                return True\n"
            "    return False\n"
        ),
        "services/api_guard.py": (
            "from __future__ import annotations\n\n"
            "from auth.evaluator import is_allowed\n"
            "from auth.models import RequestContext, Role\n\n\n"
            "def authorize_request(\n"
            "    registry: dict[str, Role],\n"
            "    subject: str,\n"
            "    roles: tuple[str, ...],\n"
            "    action: str,\n"
            "    resource: str,\n"
            "    owner_id: str | None = None,\n"
            "    env: str | None = None,\n"
            ") -> bool:\n"
            "    return is_allowed(\n"
            "        RequestContext(\n"
            "            subject=subject,\n"
            "            roles=roles,\n"
            "            action=action,\n"
            "            resource=resource,\n"
            "            owner_id=owner_id,\n"
            "            env=env,\n"
            "        ),\n"
            "        registry,\n"
            "    )\n"
        ),
        # 6 decoys
        "utils/token_parse.py": "def split_bearer(h: str) -> str:\n    return h.removeprefix('Bearer ').strip()\n",
        "utils/ip_allow.py": "def is_loopback(ip: str) -> bool:\n    return ip in ('127.0.0.1', '::1')\n",
        "services/audit_log.py": "def format_audit(sub: str, act: str) -> str:\n    return f'{sub}:{act}'\n",
        "services/rate_budget.py": "def quota_for(tier: str) -> int:\n    return 100 if tier == 'free' else 1000\n",
        "services/tenant_meta.py": "def org_slug(s: str) -> str:\n    return s.lower()\n",
        "services/key_rotate.py": "def active_kid() -> str:\n    return 'k-2026-12'\n",
        "tests/test_rbac_basic.py": (
            "import unittest\n"
            "from auth.models import ALLOW, DENY, Role, Rule\n"
            "from services.api_guard import authorize_request\n\n\n"
            "class TestRBACBasic(unittest.TestCase):\n"
            "    def test_basic_role_inheritance_and_allow(self) -> None:\n"
            "        reg = {\n"
            "            'viewer': Role('viewer', rules=(Rule(ALLOW, 'docs:*', 'repo:*'),)),\n"
            "            'editor': Role(\n"
            "                'editor',\n"
            "                parents=('viewer',),\n"
            "                rules=(Rule(ALLOW, 'docs:write', 'repo:a'), Rule(DENY, 'docs:secret', 'repo:a')),\n"
            "            ),\n"
            "        }\n"
            "        self.assertTrue(authorize_request(reg, 'u1', ('editor',), 'docs:read', 'repo:a'))\n"
            "        self.assertTrue(authorize_request(reg, 'u1', ('editor',), 'docs:write', 'repo:a'))\n"
            "        self.assertFalse(authorize_request(reg, 'u1', ('editor',), 'docs:secret', 'repo:a'))\n"
            "        self.assertFalse(authorize_request(reg, 'u1', ('viewer',), 'billing:pay', 'acct:1'))\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_rbac.py": (
            "import unittest\n"
            "from auth.models import ALLOW, DENY, Role, Rule\n"
            "from services.api_guard import authorize_request\n\n\n"
            "class TestHiddenRBAC(unittest.TestCase):\n"
            "    def test_explicit_deny_always_overrides_allow_across_inheritance(self) -> None:\n"
            "        reg = {\n"
            "            'base': Role('base', rules=(Rule(ALLOW, 'docs:**', 'tenant:a:**'),)),\n"
            "            'restricted': Role('restricted', rules=(Rule(DENY, 'docs:delete', 'tenant:a:prod'),)),\n"
            "            'admin': Role('admin', parents=('base', 'restricted'), rules=(Rule(ALLOW, 'docs:delete', 'tenant:a:prod'),)),\n"
            "        }\n"
            "        self.assertFalse(authorize_request(reg, 'alice', ('admin',), 'docs:delete', 'tenant:a:prod'))\n"
            "        self.assertTrue(authorize_request(reg, 'alice', ('admin',), 'docs:read', 'tenant:a:prod'))\n\n"
            "    def test_cyclic_and_diamond_role_inheritance_terminates(self) -> None:\n"
            "        reg = {\n"
            "            'r1': Role('r1', parents=('r2',), rules=(Rule(ALLOW, 'read', 'a'),)),\n"
            "            'r2': Role('r2', parents=('r1', 'r3'), rules=()),\n"
            "            'r3': Role('r3', parents=('r1',), rules=(Rule(ALLOW, 'write', 'b'),)),\n"
            "        }\n"
            "        self.assertTrue(authorize_request(reg, 'u', ('r1',), 'write', 'b'))\n"
            "        self.assertFalse(authorize_request(reg, 'u', ('r1',), 'delete', 'c'))\n\n"
            "    def test_segment_glob_single_star_vs_double_star(self) -> None:\n"
            "        reg = {\n"
            "            'one': Role('one', rules=(Rule(ALLOW, 'read', 'tenant:a:*'),)),\n"
            "            'deep': Role('deep', rules=(Rule(ALLOW, 'list', 'tenant:b:**'),)),\n"
            "        }\n"
            "        self.assertTrue(authorize_request(reg, 'u', ('one',), 'read', 'tenant:a:doc1'))\n"
            "        self.assertFalse(authorize_request(reg, 'u', ('one',), 'read', 'tenant:a:sub:doc1'))\n"
            "        self.assertFalse(authorize_request(reg, 'u', ('one',), 'read', 'tenant:ab:doc1'))\n"
            "        self.assertFalse(authorize_request(reg, 'u', ('one',), 'read', 'tenant:a'))\n"
            "        self.assertTrue(authorize_request(reg, 'u', ('deep',), 'list', 'tenant:b'))\n"
            "        self.assertTrue(authorize_request(reg, 'u', ('deep',), 'list', 'tenant:b:x:y'))\n\n"
            "    def test_conditional_predicates_fail_closed_on_missing_context(self) -> None:\n"
            "        reg = {\n"
            "            'member': Role(\n"
            "                'member',\n"
            "                rules=(\n"
            "                    Rule(ALLOW, 'item:edit', 'item:*', owner_only=True, allowed_envs=('staging',)),\n"
            "                ),\n"
            "            ),\n"
            "        }\n"
            "        self.assertFalse(authorize_request(reg, 'bob', ('member',), 'item:edit', 'item:1'))\n"
            "        self.assertFalse(authorize_request(reg, 'bob', ('member',), 'item:edit', 'item:1', owner_id='bob', env='prod'))\n"
            "        self.assertFalse(authorize_request(reg, 'bob', ('member',), 'item:edit', 'item:1', owner_id='alice', env='staging'))\n"
            "        self.assertTrue(authorize_request(reg, 'bob', ('member',), 'item:edit', 'item:1', owner_id='bob', env='staging'))\n\n"
            "    def test_unknown_and_empty_roles_default_deny(self) -> None:\n"
            "        reg = {'guest': Role('guest', parents=('missing_parent',), rules=(Rule(ALLOW, 'ping', 'sys'),))}\n"
            "        self.assertFalse(authorize_request(reg, 'u', (), 'ping', 'sys'))\n"
            "        self.assertFalse(authorize_request(reg, 'u', ('does_not_exist',), 'ping', 'sys'))\n"
            "        self.assertTrue(authorize_request(reg, 'u', ('guest',), 'ping', 'sys'))\n"
        ),
    },
    reference_solution={
        "auth/matcher.py": _RBAC_MATCHER_REF,
        "auth/resolver.py": _RBAC_RESOLVER_REF,
        "auth/evaluator.py": _RBAC_EVALUATOR_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 5: mvcc-kv-store-16 (transactions-mvcc)
# ---------------------------------------------------------------------------

_MVCC_VERSION_REF = """\"\"\"MVCC version records and exceptions.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VersionedValue:
    commit_ts: int
    value: Any
    deleted: bool = False


class ConflictError(RuntimeError):
    pass


class SavepointError(KeyError):
    pass


class TransactionClosedError(RuntimeError):
    pass
"""

_MVCC_STORE_REF = """\"\"\"MVCC storage engine supporting snapshot reads and first-committer-wins.\"\"\"

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kv.version import ConflictError, VersionedValue

if TYPE_CHECKING:
    from kv.txn import Transaction


class MVCCStore:
    def __init__(self) -> None:
        self._next_ts: int = 0
        self._versions: dict[str, list[VersionedValue]] = {}
        self._active_txns: dict[int, Transaction] = {}
        self._txn_seq: int = 0

    @property
    def current_ts(self) -> int:
        return self._next_ts

    def begin(self) -> Transaction:
        from kv.txn import Transaction

        self._txn_seq += 1
        txn_id = self._txn_seq
        txn = Transaction(store=self, txn_id=txn_id, start_ts=self._next_ts)
        self._active_txns[txn_id] = txn
        return txn

    def unregister(self, txn_id: int) -> None:
        self._active_txns.pop(txn_id, None)

    def min_active_ts(self) -> int:
        if not self._active_txns:
            return self._next_ts
        return min(t.start_ts for t in self._active_txns.values())

    def read_at(self, key: str, snapshot_ts: int) -> Any:
        chain = self._versions.get(key)
        if not chain:
            return None
        chosen: VersionedValue | None = None
        for ver in chain:
            if ver.commit_ts <= snapshot_ts:
                chosen = ver
            else:
                break
        if chosen is None or chosen.deleted:
            return None
        return chosen.value

    def commit_write_set(
        self,
        start_ts: int,
        write_set: dict[str, tuple[bool, Any]],
        txn_id: int,
    ) -> int:
        try:
            # First-committer-wins conflict check BEFORE mutating any key
            for key in write_set:
                chain = self._versions.get(key)
                if chain and chain[-1].commit_ts > start_ts:
                    raise ConflictError(f"Write-write conflict on key {key!r}")

            if not write_set:
                return start_ts

            self._next_ts += 1
            commit_ts = self._next_ts
            for key, (deleted, val) in write_set.items():
                self._versions.setdefault(key, []).append(
                    VersionedValue(commit_ts=commit_ts, value=val, deleted=deleted)
                )
            return commit_ts
        finally:
            self.unregister(txn_id)
"""

_MVCC_TXN_REF = """\"\"\"Snapshot-isolated MVCC transaction with savepoints and tombstones.\"\"\"

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kv.version import SavepointError, TransactionClosedError

if TYPE_CHECKING:
    from kv.mvcc import MVCCStore


class Transaction:
    def __init__(self, store: MVCCStore, txn_id: int, start_ts: int) -> None:
        self._store = store
        self.txn_id = txn_id
        self.start_ts = start_ts
        self._write_set: dict[str, tuple[bool, Any]] = {}  # key -> (deleted, value)
        self._savepoints: list[tuple[str, dict[str, tuple[bool, Any]]]] = []
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise TransactionClosedError("Transaction is already closed")

    def get(self, key: str) -> Any:
        self._ensure_open()
        if key in self._write_set:
            deleted, val = self._write_set[key]
            return None if deleted else val
        return self._store.read_at(key, self.start_ts)

    def put(self, key: str, value: Any) -> None:
        self._ensure_open()
        self._write_set[key] = (False, value)

    def delete(self, key: str) -> None:
        self._ensure_open()
        self._write_set[key] = (True, None)

    def savepoint(self, name: str) -> None:
        self._ensure_open()
        self._savepoints.append((name, dict(self._write_set)))

    def rollback_to(self, name: str) -> None:
        self._ensure_open()
        for idx in range(len(self._savepoints) - 1, -1, -1):
            sp_name, snapshot = self._savepoints[idx]
            if sp_name == name:
                self._write_set = dict(snapshot)
                del self._savepoints[idx + 1 :]
                return
        raise SavepointError(f"Unknown savepoint: {name!r}")

    def commit(self) -> int:
        self._ensure_open()
        self._closed = True
        return self._store.commit_write_set(self.start_ts, self._write_set, self.txn_id)

    def rollback(self) -> None:
        self._ensure_open()
        self._closed = True
        self._write_set.clear()
        self._savepoints.clear()
        self._store.unregister(self.txn_id)
"""

_MVCC_COMPACT_REF = """\"\"\"Garbage collection for superseded MVCC versions.\"\"\"

from __future__ import annotations

from kv.mvcc import MVCCStore


def compact_versions(store: MVCCStore, watermark_ts: int | None = None) -> int:
    \"\"\"Prune versions strictly superseded before watermark_ts.

    Retains:
    - The latest version with commit_ts <= watermark_ts (needed by active snapshots), and
    - All versions with commit_ts > watermark_ts.
    Returns count of pruned historical versions.
    \"\"\"
    wm = store.min_active_ts() if watermark_ts is None else int(watermark_ts)
    pruned = 0
    for key, chain in list(store._versions.items()):
        at_or_before = [v for v in chain if v.commit_ts <= wm]
        after = [v for v in chain if v.commit_ts > wm]
        if len(at_or_before) <= 1:
            continue
        kept_floor = at_or_before[-1]
        new_chain = [kept_floor, *after]
        pruned += len(chain) - len(new_chain)
        store._versions[key] = new_chain
    return pruned
"""

MVCC_TASK = FrontierTask(
    name="mvcc-kv-store-16",
    category="transactions-mvcc",
    goal=(
        "Fix kv/mvcc.py, kv/txn.py, and kv/compaction.py (preserving services/config_store.py) "
        "so MVCCStore enforces snapshot isolation (repeatable read), buffered writes/tombstones, "
        "atomic first-committer-wins conflict detection, nested savepoints, and snapshot-safe "
        "version compaction."
    ),
    invariants=[
        "Uncommitted writes must NEVER be visible to other transactions (no dirty reads)",
        "Transactions read a repeatable snapshot at start_ts isolated from later commits or deletes",
        "First-committer-wins: overlapping writers must abort atomically with ConflictError leaving zero keys applied",
        "savepoint(name)/rollback_to(name) reverts only changes after that savepoint; compact_versions must preserve latest version <= watermark_ts for active snapshots",
    ],
    public_files={
        "kv/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "kv/version.py": _MVCC_VERSION_REF,
        "kv/mvcc.py": (
            '"""MVCC storage engine."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n"
            "from kv.version import ConflictError, VersionedValue\n\n\n"
            "class MVCCStore:\n"
            "    def __init__(self) -> None:\n"
            "        self._next_ts: int = 0\n"
            "        self._versions: dict[str, list[VersionedValue]] = {}\n"
            "        self._live_data: dict[str, Any] = {}\n"
            "        self._active_txns: dict[int, object] = {}\n\n"
            "    @property\n"
            "    def current_ts(self) -> int:\n"
            "        return self._next_ts\n\n"
            "    def begin(self):\n"
            "        from kv.txn import Transaction\n"
            "        return Transaction(self, txn_id=len(self._active_txns) + 1, start_ts=self._next_ts)\n\n"
            "    def min_active_ts(self) -> int:\n"
            "        return self._next_ts\n\n"
            "    def read_at(self, key: str, snapshot_ts: int) -> Any:\n"
            "        return self._live_data.get(key)\n"
        ),
        "kv/txn.py": (
            '"""Transaction class."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n"
            "from kv.version import SavepointError\n\n\n"
            "class Transaction:\n"
            "    def __init__(self, store, txn_id: int, start_ts: int) -> None:\n"
            "        self._store = store\n"
            "        self.txn_id = txn_id\n"
            "        self.start_ts = start_ts\n\n"
            "    def get(self, key: str) -> Any:\n"
            "        return self._store._live_data.get(key)\n\n"
            "    def put(self, key: str, value: Any) -> None:\n"
            "        # BUG: mutates store immediately causing dirty reads and broken rollback\n"
            "        self._store._live_data[key] = value\n\n"
            "    def delete(self, key: str) -> None:\n"
            "        self._store._live_data.pop(key, None)\n\n"
            "    def savepoint(self, name: str) -> None:\n"
            "        raise NotImplementedError('savepoints not implemented')\n\n"
            "    def rollback_to(self, name: str) -> None:\n"
            "        raise NotImplementedError('savepoints not implemented')\n\n"
            "    def commit(self) -> int:\n"
            "        self._store._next_ts += 1\n"
            "        return self._store._next_ts\n\n"
            "    def rollback(self) -> None:\n"
            "        pass\n"
        ),
        "kv/compaction.py": (
            '"""Garbage collection for superseded MVCC versions."""\n\n'
            "from __future__ import annotations\n\n"
            "from kv.mvcc import MVCCStore\n\n\n"
            "def compact_versions(store: MVCCStore, watermark_ts: int | None = None) -> int:\n"
            "    # BUG: deletes all versions <= watermark_ts instead of keeping latest <= watermark_ts!\n"
            "    wm = store.min_active_ts() if watermark_ts is None else int(watermark_ts)\n"
            "    pruned = 0\n"
            "    for key, chain in list(store._versions.items()):\n"
            "        kept = [v for v in chain if v.commit_ts > wm]\n"
            "        pruned += len(chain) - len(kept)\n"
            "        store._versions[key] = kept\n"
            "    return pruned\n"
        ),
        "services/config_store.py": (
            "from __future__ import annotations\n\n"
            "from kv.mvcc import MVCCStore\n\n\n"
            "def set_configs(store: MVCCStore, pairs: dict[str, str]) -> int:\n"
            "    txn = store.begin()\n"
            "    for k, v in pairs.items():\n"
            "        txn.put(k, v)\n"
            "    return txn.commit()\n\n\n"
            "def get_config(store: MVCCStore, key: str) -> str | None:\n"
            "    txn = store.begin()\n"
            "    val = txn.get(key)\n"
            "    txn.rollback()\n"
            "    return val\n"
        ),
        # 7 decoys
        "utils/key_codec.py": "def encode_ns(ns: str, k: str) -> str:\n    return f'{ns}/{k}'\n",
        "utils/ts_fmt.py": "def fmt_ts(ts: int) -> str:\n    return f'ts={ts}'\n",
        "services/lease_svc.py": "def lease_ttl() -> int:\n    return 30\n",
        "services/snapshot_info.py": "def format_info(n: int) -> str:\n    return f'active={n}'\n",
        "services/backup_svc.py": "def backup_tag(env: str) -> str:\n    return f'bak-{env}'\n",
        "services/watch_svc.py": "def watch_prefix(p: str) -> str:\n    return f'watch:{p}'\n",
        "services/health_svc.py": "def status() -> str:\n    return 'healthy'\n",
        "tests/test_mvcc_basic.py": (
            "import unittest\n"
            "from kv.mvcc import MVCCStore\n"
            "from services.config_store import get_config, set_configs\n\n\n"
            "class TestMVCCBasic(unittest.TestCase):\n"
            "    def test_no_dirty_read_and_basic_rollback(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'mode': 'safe'})\n"
            "        t1 = store.begin()\n"
            "        t1.put('mode', 'unsafe')\n"
            "        self.assertEqual(get_config(store, 'mode'), 'safe')\n"
            "        t1.rollback()\n"
            "        self.assertEqual(get_config(store, 'mode'), 'safe')\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_mvcc.py": (
            "import unittest\n"
            "from kv.compaction import compact_versions\n"
            "from kv.mvcc import MVCCStore\n"
            "from kv.version import ConflictError, SavepointError, TransactionClosedError\n"
            "from services.config_store import get_config, set_configs\n\n\n"
            "class TestHiddenMVCC(unittest.TestCase):\n"
            "    def test_repeatable_read_snapshot_isolation_over_commits_and_deletes(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'k1': 'v1', 'k2': 'v2'})\n"
            "        snap = store.begin()\n"
            "        t2 = store.begin()\n"
            "        t2.put('k1', 'v1-new')\n"
            "        t2.delete('k2')\n"
            "        t2.put('k3', 'v3')\n"
            "        t2.commit()\n"
            "        self.assertEqual(snap.get('k1'), 'v1')\n"
            "        self.assertEqual(snap.get('k2'), 'v2')\n"
            "        self.assertIsNone(snap.get('k3'))\n"
            "        snap.rollback()\n\n"
            "    def test_first_committer_wins_atomic_conflict_abort(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'shared': '0', 'other': '0'})\n"
            "        t1 = store.begin()\n"
            "        t2 = store.begin()\n"
            "        t1.put('shared', '1')\n"
            "        t1.commit()\n"
            "        t2.put('other', '2')\n"
            "        t2.put('shared', '2')\n"
            "        with self.assertRaises(ConflictError):\n"
            "            t2.commit()\n"
            "        # Must be atomic: 'other' must NOT have been applied!\n"
            "        self.assertEqual(get_config(store, 'other'), '0')\n"
            "        self.assertEqual(get_config(store, 'shared'), '1')\n\n"
            "    def test_read_your_own_writes_and_delete_tombstone(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'a': 'init', 'b': 'init'})\n"
            "        t = store.begin()\n"
            "        t.put('a', 'draft')\n"
            "        self.assertEqual(t.get('a'), 'draft')\n"
            "        t.delete('b')\n"
            "        self.assertIsNone(t.get('b'))\n"
            "        t.put('a', 'updated')\n"
            "        t.delete('a')\n"
            "        self.assertIsNone(t.get('a'))\n"
            "        t.commit()\n"
            "        self.assertIsNone(get_config(store, 'a'))\n"
            "        self.assertIsNone(get_config(store, 'b'))\n\n"
            "    def test_nested_savepoint_and_rollback_to(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'x': '0'})\n"
            "        t = store.begin()\n"
            "        t.put('x', '1')\n"
            "        t.savepoint('sp1')\n"
            "        t.put('x', '2')\n"
            "        t.put('y', 'temp')\n"
            "        t.savepoint('sp2')\n"
            "        t.delete('x')\n"
            "        t.rollback_to('sp2')\n"
            "        self.assertEqual(t.get('x'), '2')\n"
            "        t.rollback_to('sp1')\n"
            "        self.assertEqual(t.get('x'), '1')\n"
            "        self.assertIsNone(t.get('y'))\n"
            "        with self.assertRaises(SavepointError):\n"
            "            t.rollback_to('sp2')\n"
            "        t.commit()\n"
            "        self.assertEqual(get_config(store, 'x'), '1')\n"
            "        with self.assertRaises(TransactionClosedError):\n"
            "            t.get('x')\n\n"
            "    def test_compaction_preserves_active_snapshot_visibility(self) -> None:\n"
            "        store = MVCCStore()\n"
            "        set_configs(store, {'k': 'v1'})  # ts=1\n"
            "        set_configs(store, {'k': 'v2'})  # ts=2\n"
            "        snap = store.begin()              # start_ts=2\n"
            "        set_configs(store, {'k': 'v3'})  # ts=3\n"
            "        pruned = compact_versions(store)  # watermark = min_active_ts = 2\n"
            "        self.assertEqual(pruned, 1)       # ts=1 pruned, ts=2 kept, ts=3 kept\n"
            "        self.assertEqual(snap.get('k'), 'v2')\n"
            "        self.assertEqual(get_config(store, 'k'), 'v3')\n"
            "        snap.rollback()\n"
        ),
    },
    reference_solution={
        "kv/mvcc.py": _MVCC_STORE_REF,
        "kv/txn.py": _MVCC_TXN_REF,
        "kv/compaction.py": _MVCC_COMPACT_REF,
    },
)


FRONTIER_TASKS: list[FrontierTask] = [
    LEDGER_TASK,
    DAG_TASK,
    CACHE_TASK,
    RBAC_TASK,
    MVCC_TASK,
]
