"""Frontier-Ultra hidden-test benchmark suite for Code-JEPA R1.5 calibration.

Designed so vanilla ReAct + DeepSeek-V4.1-Flash encounters genuine semantic traps,
cross-module emergent failures, and Public Mirages (passing naive smoke tests while
failing deep domain invariants). Zero `# BUG:` hints appear in public workspace files.
"""

from __future__ import annotations

from frontier_tasks import FrontierTask


# ---------------------------------------------------------------------------
# Task 1: reactive-glitch-graph-18 (incremental-reactive-dag)
# ---------------------------------------------------------------------------

_RX_ERRORS_REF = """\"\"\"Reactive graph exceptions.\"\"\"

from __future__ import annotations


class ReactiveCycleError(RuntimeError):
    pass
"""

_RX_RUNTIME_REF = """\"\"\"Glitch-free pull-push reactive runtime with nested batches and early cutoff.\"\"\"

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


_eval_stack: list[Any] = []
_batch_depth: int = 0
_pending_watchers: list[Any] = []
_flushing: bool = False


def current_computed() -> Any | None:
    return _eval_stack[-1] if _eval_stack else None


def check_cycle(node: Any) -> None:
    if node in _eval_stack:
        raise __import__("rx.errors", fromlist=["ReactiveCycleError"]).ReactiveCycleError(
            f"Cyclic dependency detected involving {getattr(node, 'name', node)!r}"
        )


def enqueue_watcher(watcher: Any) -> None:
    if watcher not in _pending_watchers:
        _pending_watchers.append(watcher)


def flush_if_ready() -> None:
    global _flushing
    if _batch_depth > 0 or _flushing:
        return
    _flushing = True
    try:
        while _pending_watchers:
            watcher = _pending_watchers.pop(0)
            watcher._run_if_changed()
    finally:
        _flushing = False


@contextmanager
def batch() -> Iterator[None]:
    global _batch_depth
    _batch_depth += 1
    try:
        yield
    finally:
        _batch_depth -= 1
        if _batch_depth == 0:
            flush_if_ready()
"""

_RX_NODE_REF = """\"\"\"Signal, Computed, and Watcher primitives with dynamic dependency tracking.\"\"\"

from __future__ import annotations

from typing import Any, Callable

from rx import runtime


def _same_value(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


class Signal:
    def __init__(self, initial: Any, name: str = "signal") -> None:
        self.name = name
        self._value = initial
        self._version = 0
        self._subscribers: list[Any] = []

    def _subscribe(self, sub: Any) -> None:
        if sub not in self._subscribers:
            self._subscribers.append(sub)

    def _unsubscribe(self, sub: Any) -> None:
        if sub in self._subscribers:
            self._subscribers.remove(sub)

    def ensure_fresh(self) -> int:
        return self._version

    def get(self) -> Any:
        caller = runtime.current_computed()
        if caller is not None:
            caller._record_dep(self)
        return self._value

    def __call__(self) -> Any:
        return self.get()

    def set(self, new_value: Any) -> None:
        if _same_value(new_value, self._value):
            return
        self._value = new_value
        self._version += 1
        self._notify_downstream()
        runtime.flush_if_ready()

    def _notify_downstream(self) -> None:
        seen: set[int] = set()
        queue = list(self._subscribers)
        while queue:
            sub = queue.pop(0)
            if id(sub) in seen:
                continue
            seen.add(id(sub))
            if isinstance(sub, Computed):
                sub._dirty = True
                queue.extend(sub._subscribers)
            elif isinstance(sub, Watcher):
                runtime.enqueue_watcher(sub)


class Computed:
    def __init__(self, fn: Callable[[], Any], name: str = "computed") -> None:
        self.name = name
        self._fn = fn
        self._value: Any = None
        self._version = 0
        self._initialized = False
        self._dirty = True
        self._deps: dict[Any, int] = {}
        self._subscribers: list[Any] = []

    def _subscribe(self, sub: Any) -> None:
        if sub not in self._subscribers:
            self._subscribers.append(sub)

    def _unsubscribe(self, sub: Any) -> None:
        if sub in self._subscribers:
            self._subscribers.remove(sub)

    def _record_dep(self, dep: Any) -> None:
        dep._subscribe(self)
        self._deps[dep] = dep._version

    def ensure_fresh(self) -> int:
        runtime.check_cycle(self)
        if self._initialized and not self._dirty:
            return self._version
        if self._initialized and self._deps:
            deps_unchanged = True
            for dep, recorded_ver in list(self._deps.items()):
                if dep.ensure_fresh() != recorded_ver:
                    deps_unchanged = False
                    break
            if deps_unchanged:
                self._dirty = False
                return self._version

        old_deps = list(self._deps.keys())
        for dep in old_deps:
            dep._unsubscribe(self)
        self._deps = {}

        runtime._eval_stack.append(self)
        try:
            new_val = self._fn()
        except Exception:
            # Re-attach previous dependencies if evaluation failed mid-flight
            for dep in old_deps:
                dep._subscribe(self)
                if dep not in self._deps:
                    self._deps[dep] = dep._version
            self._dirty = True
            raise
        finally:
            runtime._eval_stack.pop()

        for dep in list(self._deps.keys()):
            self._deps[dep] = dep._version

        if not self._initialized or not _same_value(new_val, self._value):
            self._value = new_val
            self._version += 1
        self._initialized = True
        self._dirty = False
        return self._version

    def get(self) -> Any:
        caller = runtime.current_computed()
        if caller is not None:
            runtime.check_cycle(self)
        self.ensure_fresh()
        if caller is not None:
            caller._record_dep(self)
        return self._value

    def __call__(self) -> Any:
        return self.get()


class Watcher:
    def __init__(self, source: Signal | Computed, callback: Callable[[Any], None]) -> None:
        self.source = source
        self.callback = callback
        source.ensure_fresh()
        self._last_version = source._version
        self._last_value = source.get()
        source._subscribe(self)

    def _run_if_changed(self) -> None:
        self.source.ensure_fresh()
        if self.source._version != self._last_version:
            val = self.source.get()
            self._last_version = self.source._version
            if not _same_value(val, self._last_value):
                self._last_value = val
                self.callback(val)
"""

RX_TASK = FrontierTask(
    name="reactive-glitch-graph-18",
    category="incremental-reactive-dag",
    goal=(
        "Investigate and fix the reactive signal/computed/watcher engine in rx/ so derived "
        "values stay consistent across complex graphs, conditional branches don't leak stale "
        "subscriptions, watchers avoid spurious or torn notifications, and batching/cycles "
        "behave safely under pricing_sheet and audit_watcher workloads."
    ),
    invariants=[
        "Reactive evaluations and watcher callbacks must observe a consistent state snapshot without intermediate glitches",
        "Failures inside batches or cyclic graphs must leave the runtime recoverable",
    ],
    public_files={
        "rx/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "rx/errors.py": _RX_ERRORS_REF,
        "rx/runtime.py": (
            '"""Reactive runtime coordinator."""\n\n'
            "from __future__ import annotations\n\n"
            "from contextlib import contextmanager\n"
            "from typing import Any, Iterator\n\n"
            "_eval_stack: list[Any] = []\n"
            "_in_batch: bool = False\n"
            "_queued: list[Any] = []\n\n\n"
            "def current_computed() -> Any | None:\n"
            "    return _eval_stack[-1] if _eval_stack else None\n\n\n"
            "def enqueue_watcher(watcher: Any) -> None:\n"
            "    _queued.append(watcher)\n\n\n"
            "def flush() -> None:\n"
            "    if _in_batch:\n"
            "        return\n"
            "    while _queued:\n"
            "        w = _queued.pop(0)\n"
            "        w.notify()\n\n\n"
            "@contextmanager\n"
            "def batch() -> Iterator[None]:\n"
            "    global _in_batch\n"
            "    _in_batch = True\n"
            "    yield\n"
            "    _in_batch = False\n"
            "    flush()\n"
        ),
        "rx/node.py": (
            '"""Signal, Computed, and Watcher primitives."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any, Callable\n\n"
            "from rx import runtime\n\n\n"
            "class Signal:\n"
            "    def __init__(self, initial: Any, name: str = 'signal') -> None:\n"
            "        self.name = name\n"
            "        self._value = initial\n"
            "        self._subscribers: list[Any] = []\n\n"
            "    def get(self) -> Any:\n"
            "        caller = runtime.current_computed()\n"
            "        if caller is not None and caller not in self._subscribers:\n"
            "            self._subscribers.append(caller)\n"
            "        return self._value\n\n"
            "    def __call__(self) -> Any:\n"
            "        return self.get()\n\n"
            "    def set(self, new_value: Any) -> None:\n"
            "        self._value = new_value\n"
            "        for sub in list(self._subscribers):\n"
            "            if isinstance(sub, Computed):\n"
            "                sub._recompute()\n"
            "            elif isinstance(sub, Watcher):\n"
            "                runtime.enqueue_watcher(sub)\n"
            "        runtime.flush()\n\n\n"
            "class Computed:\n"
            "    def __init__(self, fn: Callable[[], Any], name: str = 'computed') -> None:\n"
            "        self.name = name\n"
            "        self._fn = fn\n"
            "        self._subscribers: list[Any] = []\n"
            "        self._value: Any = None\n"
            "        self._recompute()\n\n"
            "    def _recompute(self) -> None:\n"
            "        runtime._eval_stack.append(self)\n"
            "        self._value = self._fn()\n"
            "        runtime._eval_stack.pop()\n"
            "        for sub in list(self._subscribers):\n"
            "            if isinstance(sub, Computed):\n"
            "                sub._recompute()\n"
            "            elif isinstance(sub, Watcher):\n"
            "                runtime.enqueue_watcher(sub)\n\n"
            "    def get(self) -> Any:\n"
            "        caller = runtime.current_computed()\n"
            "        if caller is not None and caller not in self._subscribers:\n"
            "            self._subscribers.append(caller)\n"
            "        return self._value\n\n"
            "    def __call__(self) -> Any:\n"
            "        return self.get()\n\n\n"
            "class Watcher:\n"
            "    def __init__(self, source: Signal | Computed, callback: Callable[[Any], None]) -> None:\n"
            "        self.source = source\n"
            "        self.callback = callback\n"
            "        source._subscribers.append(self)\n\n"
            "    def notify(self) -> None:\n"
            "        self.callback(self.source.get())\n"
        ),
        "services/pricing_sheet.py": (
            "from __future__ import annotations\n\n"
            "from rx.node import Computed, Signal\n\n\n"
            "class PricingSheet:\n"
            "    def __init__(self, base_price: int, tax_bps: int) -> None:\n"
            "        self.base = Signal(base_price, name='base')\n"
            "        self.tax_bps = Signal(tax_bps, name='tax_bps')\n"
            "        self.tax = Computed(lambda: (self.base() * self.tax_bps()) // 10000, name='tax')\n"
            "        self.total = Computed(lambda: self.base() + self.tax(), name='total')\n"
        ),
        "services/audit_watcher.py": (
            "from __future__ import annotations\n\n"
            "from rx.node import Computed, Signal, Watcher\n\n\n"
            "def attach_audit(node: Signal | Computed) -> tuple[list[int], Watcher]:\n"
            "    seen: list[int] = []\n"
            "    w = Watcher(node, lambda v: seen.append(v))\n"
            "    return seen, w\n"
        ),
        # 9 decoys
        "utils/rx_debug.py": "def fmt_node(name: str) -> str:\n    return f'<node:{name}>'\n",
        "utils/math_ops.py": "def clamp(x: int, lo: int, hi: int) -> int:\n    return max(lo, min(hi, x))\n",
        "utils/ring_log.py": "def trim_log(xs: list[str], n: int) -> list[str]:\n    return xs[-n:]\n",
        "services/discount_svc.py": "def flat_discount(total: int, off: int) -> int:\n    return max(0, total - off)\n",
        "services/currency_svc.py": "def to_cents(dollars: float) -> int:\n    return round(dollars * 100)\n",
        "services/fx_rates.py": "def eur_rate() -> float:\n    return 0.92\n",
        "services/cache_hint.py": "def ttl_hint() -> int:\n    return 60\n",
        "services/metrics_sink.py": "def gauge(name: str, val: float) -> tuple[str, float]:\n    return name, val\n",
        "services/snapshot_fmt.py": "def tag_version(v: int) -> str:\n    return f'v{v}'\n",
        "tests/test_rx_smoke.py": (
            "import unittest\n"
            "from rx.node import Computed, Signal, Watcher\n"
            "from rx.runtime import batch\n"
            "from services.pricing_sheet import PricingSheet\n"
            "from services.audit_watcher import attach_audit\n\n\n"
            "class TestRxSmoke(unittest.TestCase):\n"
            "    def test_basic_propagation_and_pricing_total(self) -> None:\n"
            "        sheet = PricingSheet(10000, 1000)\n"
            "        seen, _ = attach_audit(sheet.total)\n"
            "        sheet.base.set(20000)\n"
            "        self.assertEqual(sheet.total(), 22000)\n"
            "        self.assertEqual(seen[-1], 22000)\n\n"
            "    def test_simple_batch_and_diamond_value(self) -> None:\n"
            "        a = Signal(1)\n"
            "        b = Computed(lambda: a() + 1)\n"
            "        c = Computed(lambda: a() + 10)\n"
            "        d = Computed(lambda: b() + c())\n"
            "        seen: list[int] = []\n"
            "        Watcher(d, seen.append)\n"
            "        with batch():\n"
            "            a.set(2)\n"
            "            a.set(5)\n"
            "        self.assertEqual(d(), 21)\n"
            "        self.assertEqual(seen, [21])\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_rx.py": (
            "import unittest\n"
            "from rx.errors import ReactiveCycleError\n"
            "from rx.node import Computed, Signal, Watcher\n"
            "from rx.runtime import batch\n\n\n"
            "class TestHiddenRx(unittest.TestCase):\n"
            "    def test_asymmetric_deep_diamond_glitch_free_single_notification(self) -> None:\n"
            "        a = Signal(1, 'a')\n"
            "        b = Computed(lambda: a() * 2, 'b')\n"
            "        c = Computed(lambda: b() + 1, 'c')\n"
            "        f_evals: list[tuple[int, int]] = []\n"
            "        def compute_f() -> int:\n"
            "            pair = (a(), c())\n"
            "            f_evals.append(pair)\n"
            "            return pair[0] + pair[1]\n"
            "        f = Computed(compute_f, 'f')\n"
            "        watched: list[int] = []\n"
            "        Watcher(f, watched.append)\n"
            "        f_evals.clear()\n"
            "        a.set(5)\n"
            "        self.assertEqual(f(), 16)\n"
            "        self.assertEqual(f_evals, [(5, 11)])\n"
            "        self.assertEqual(watched, [16])\n\n"
            "    def test_dynamic_branch_unsubscribes_stale_dependencies(self) -> None:\n"
            "        flag = Signal(True, 'flag')\n"
            "        b = Signal(10, 'b')\n"
            "        c = Signal(20, 'c')\n"
            "        runs = {'d': 0}\n"
            "        def calc_d() -> int:\n"
            "            runs['d'] += 1\n"
            "            return b() if flag() else c()\n"
            "        d = Computed(calc_d, 'd')\n"
            "        seen: list[int] = []\n"
            "        Watcher(d, seen.append)\n"
            "        flag.set(False)\n"
            "        self.assertEqual(d(), 20)\n"
            "        runs_after_flip = runs['d']\n"
            "        seen.clear()\n"
            "        b.set(999)\n"
            "        self.assertEqual(d(), 20)\n"
            "        self.assertEqual(runs['d'], runs_after_flip)\n"
            "        self.assertEqual(seen, [])\n\n"
            "    def test_early_cutoff_suppresses_downstream_recompute_and_watcher(self) -> None:\n"
            "        a = Signal(2, 'a')\n"
            "        parity = Computed(lambda: a() % 2, 'parity')\n"
            "        down_runs = {'c': 0}\n"
            "        def calc_c() -> int:\n"
            "            down_runs['c'] += 1\n"
            "            return parity() * 100\n"
            "        c = Computed(calc_c, 'c')\n"
            "        seen: list[int] = []\n"
            "        Watcher(c, seen.append)\n"
            "        baseline_runs = down_runs['c']\n"
            "        a.set(4)  # parity stays 0\n"
            "        self.assertEqual(c(), 0)\n"
            "        self.assertEqual(down_runs['c'], baseline_runs)\n"
            "        self.assertEqual(seen, [])\n"
            "        a.set(5)  # parity flips to 1\n"
            "        self.assertEqual(c(), 100)\n"
            "        self.assertEqual(seen, [100])\n\n"
            "    def test_nested_batch_and_exception_recovery(self) -> None:\n"
            "        a = Signal(1, 'a')\n"
            "        b = Signal(2, 'b')\n"
            "        s = Computed(lambda: a() + b(), 's')\n"
            "        seen: list[int] = []\n"
            "        Watcher(s, seen.append)\n"
            "        with batch():\n"
            "            a.set(10)\n"
            "            with batch():\n"
            "                b.set(20)\n"
            "                self.assertEqual(seen, [])\n"
            "            self.assertEqual(seen, [])\n"
            "        self.assertEqual(seen, [30])\n\n"
            "        with self.assertRaises(RuntimeError):\n"
            "            with batch():\n"
            "                a.set(11)\n"
            "                raise RuntimeError('boom')\n"
            "        seen.clear()\n"
            "        a.set(12)\n"
            "        self.assertEqual(seen, [32])\n\n"
            "    def test_dynamic_cycle_detection_and_reentrant_watcher_mutation(self) -> None:\n"
            "        s_mode = Signal(False, 'mode')\n"
            "        x: Computed\n"
            "        y = Computed(lambda: (x() + 1) if s_mode() else 10, 'y')\n"
            "        x = Computed(lambda: y() * 2, 'x')\n"
            "        self.assertEqual(x(), 20)\n"
            "        s_mode.set(True)\n"
            "        with self.assertRaises(ReactiveCycleError):\n"
            "            x()\n"
            "        s_mode.set(False)\n"
            "        self.assertEqual(x(), 20)\n\n"
            "        src = Signal(1, 'src')\n"
            "        mirrored = Signal(0, 'mirrored')\n"
            "        out: list[int] = []\n"
            "        Watcher(src, lambda v: mirrored.set(v * 10))\n"
            "        Watcher(mirrored, out.append)\n"
            "        src.set(3)\n"
            "        self.assertEqual(mirrored(), 30)\n"
            "        self.assertEqual(out, [30])\n"
        ),
    },
    reference_solution={
        "rx/runtime.py": _RX_RUNTIME_REF,
        "rx/node.py": _RX_NODE_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 2: mini-sql-3vl-18 (sql-3vl-query-engine)
# ---------------------------------------------------------------------------

_SQL_AST_REF = """\"\"\"SQL AST nodes and QueryError.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class QueryError(ValueError):
    pass


class Expr:
    pass


@dataclass(frozen=True)
class Literal(Expr):
    value: Any


@dataclass(frozen=True)
class ColRef(Expr):
    name: str
    table: str | None = None


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # NOT | NEG
    operand: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str  # AND | OR | = | != | < | <= | > | >=
    left: Expr
    right: Expr


@dataclass(frozen=True)
class IsNullOp(Expr):
    operand: Expr
    negated: bool = False


@dataclass(frozen=True)
class CoalesceOp(Expr):
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class AggCall(Expr):
    func: str  # COUNT | SUM | AVG | MIN | MAX
    arg: Expr | None  # None for COUNT(*)


@dataclass(frozen=True)
class SelectItem:
    expr: Expr
    alias: str


@dataclass(frozen=True)
class TableRef:
    name: str
    alias: str


@dataclass(frozen=True)
class JoinClause:
    table: TableRef
    on_expr: Expr


@dataclass(frozen=True)
class OrderItem:
    col: str
    desc: bool = False


@dataclass(frozen=True)
class SelectQuery:
    distinct: bool
    items: tuple[SelectItem, ...]
    from_table: TableRef
    left_join: JoinClause | None
    where_expr: Expr | None
    group_by: tuple[Expr, ...]
    having_expr: Expr | None
    order_by: tuple[OrderItem, ...]
    limit: int | None
    offset: int
"""

_SQL_PARSER_REF = """\"\"\"Tokenizer and recursive-descent parser for a clean SQL query subset.\"\"\"

from __future__ import annotations

import re

from sql.ast_nodes import (
    AggCall,
    BinOp,
    CoalesceOp,
    ColRef,
    Expr,
    IsNullOp,
    JoinClause,
    Literal,
    OrderItem,
    QueryError,
    SelectItem,
    SelectQuery,
    TableRef,
    UnaryOp,
)

_TOK_RE = re.compile(
    r"\\s*(?:(<=|>=|!=|<>|[(),.*=<>])|('(?:[^']|'')*')|(-?\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*))"
)

_KEYWORDS = {
    "SELECT", "DISTINCT", "FROM", "LEFT", "JOIN", "ON", "WHERE", "GROUP", "BY",
    "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "AS", "AND", "OR", "NOT",
    "IS", "NULL", "TRUE", "FALSE", "COALESCE", "COUNT", "SUM", "AVG", "MIN", "MAX",
}


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            m = _TOK_RE.match(text, pos)
            if not m:
                raise QueryError(f"Unexpected token near: {text[pos:pos + 20]!r}")
            sym, s_lit, num, ident = m.groups()
            if sym:
                self.tokens.append(("SYM", "<>" if sym == "!=" else sym))
            elif s_lit is not None:
                self.tokens.append(("STR", s_lit[1:-1].replace("''", "'")))
            elif num is not None:
                self.tokens.append(("NUM", num))
            elif ident is not None:
                up = ident.upper()
                self.tokens.append(("KW" if up in _KEYWORDS else "ID", up if up in _KEYWORDS else ident))
            pos = m.end()
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def match(self, kind: str, val: str | None = None) -> tuple[str, str] | None:
        tok = self.peek()
        if tok is None or tok[0] != kind or (val is not None and tok[1] != val):
            return None
        self.i += 1
        return tok

    def expect(self, kind: str, val: str | None = None) -> tuple[str, str]:
        tok = self.match(kind, val)
        if tok is None:
            raise QueryError(f"Expected {kind} {val or ''}, got {self.peek()!r}")
        return tok

    def parse_query(self) -> SelectQuery:
        self.expect("KW", "SELECT")
        distinct = self.match("KW", "DISTINCT") is not None
        items = [self._parse_select_item()]
        while self.match("SYM", ","):
            items.append(self._parse_select_item())

        self.expect("KW", "FROM")
        from_table = self._parse_table_ref()

        left_join: JoinClause | None = None
        if self.match("KW", "LEFT"):
            self.expect("KW", "JOIN")
            jt = self._parse_table_ref()
            self.expect("KW", "ON")
            left_join = JoinClause(table=jt, on_expr=self.parse_expr())

        where_expr = self.parse_expr() if self.match("KW", "WHERE") else None
        group_by: list[Expr] = []
        if self.match("KW", "GROUP"):
            self.expect("KW", "BY")
            group_by.append(self.parse_expr())
            while self.match("SYM", ","):
                group_by.append(self.parse_expr())

        having_expr = self.parse_expr() if self.match("KW", "HAVING") else None

        order_by: list[OrderItem] = []
        if self.match("KW", "ORDER"):
            self.expect("KW", "BY")
            order_by.append(self._parse_order_item())
            while self.match("SYM", ","):
                order_by.append(self._parse_order_item())

        limit = int(self.expect("NUM")[1]) if self.match("KW", "LIMIT") else None
        offset = int(self.expect("NUM")[1]) if self.match("KW", "OFFSET") else 0
        self.match("SYM", ";")
        if self.peek() is not None:
            raise QueryError(f"Unexpected trailing token: {self.peek()!r}")
        return SelectQuery(
            distinct=distinct,
            items=tuple(items),
            from_table=from_table,
            left_join=left_join,
            where_expr=where_expr,
            group_by=tuple(group_by),
            having_expr=having_expr,
            order_by=tuple(order_by),
            limit=limit,
            offset=offset,
        )

    def _parse_table_ref(self) -> TableRef:
        name = self.expect("ID")[1]
        alias = name
        if self.match("KW", "AS"):
            alias = self.expect("ID")[1]
        elif (tok := self.peek()) is not None and tok[0] == "ID":
            self.i += 1
            alias = tok[1]
        return TableRef(name=name, alias=alias)

    def _parse_order_item(self) -> OrderItem:
        first = self.expect("ID")[1]
        if self.match("SYM", "."):
            col = f"{first}.{self.expect('ID')[1]}"
        else:
            col = first
        desc = False
        if self.match("KW", "DESC"):
            desc = True
        else:
            self.match("KW", "ASC")
        return OrderItem(col=col, desc=desc)

    def _parse_select_item(self) -> SelectItem:
        expr = self.parse_expr()
        if self.match("KW", "AS"):
            alias = self.expect("ID")[1]
        elif isinstance(expr, ColRef):
            alias = expr.name
        elif isinstance(expr, AggCall):
            alias = expr.func.lower()
        else:
            alias = "expr"
        return SelectItem(expr=expr, alias=alias)

    def parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        node = self._parse_and()
        while self.match("KW", "OR"):
            node = BinOp("OR", node, self._parse_and())
        return node

    def _parse_and(self) -> Expr:
        node = self._parse_not()
        while self.match("KW", "AND"):
            node = BinOp("AND", node, self._parse_not())
        return node

    def _parse_not(self) -> Expr:
        if self.match("KW", "NOT"):
            return UnaryOp("NOT", self._parse_not())
        return self._parse_cmp()

    def _parse_cmp(self) -> Expr:
        left = self._parse_primary()
        if self.match("KW", "IS"):
            negated = self.match("KW", "NOT") is not None
            self.expect("KW", "NULL")
            return IsNullOp(left, negated=negated)
        tok = self.peek()
        if tok and tok[0] == "SYM" and tok[1] in ("=", "<>", "<", "<=", ">", ">="):
            self.i += 1
            op = "!=" if tok[1] == "<>" else tok[1]
            return BinOp(op, left, self._parse_primary())
        return left

    def _parse_primary(self) -> Expr:
        if self.match("SYM", "("):
            inner = self.parse_expr()
            self.expect("SYM", ")")
            return inner
        if tok := self.match("NUM"):
            return Literal(float(tok[1]) if "." in tok[1] else int(tok[1]))
        if tok := self.match("STR"):
            return Literal(tok[1])
        if self.match("KW", "NULL"):
            return Literal(None)
        if self.match("KW", "TRUE"):
            return Literal(True)
        if self.match("KW", "FALSE"):
            return Literal(False)
        if self.match("KW", "COALESCE"):
            self.expect("SYM", "(")
            args = [self.parse_expr()]
            while self.match("SYM", ","):
                args.append(self.parse_expr())
            self.expect("SYM", ")")
            return CoalesceOp(tuple(args))
        for fn in ("COUNT", "SUM", "AVG", "MIN", "MAX"):
            if self.match("KW", fn):
                self.expect("SYM", "(")
                if fn == "COUNT" and self.match("SYM", "*"):
                    arg = None
                else:
                    arg = self.parse_expr()
                self.expect("SYM", ")")
                return AggCall(fn, arg)
        ident = self.expect("ID")[1]
        if self.match("SYM", "."):
            col = self.expect("ID")[1]
            return ColRef(name=col, table=ident)
        return ColRef(name=ident, table=None)


def parse_sql(query_text: str) -> SelectQuery:
    return _Parser(query_text).parse_query()
"""

_SQL_EXPR_REF = """\"\"\"SQL Three-Valued Logic (3VL) and aggregate expression evaluator.\"\"\"

from __future__ import annotations

from typing import Any

from sql.ast_nodes import (
    AggCall,
    BinOp,
    CoalesceOp,
    ColRef,
    Expr,
    IsNullOp,
    Literal,
    QueryError,
    UnaryOp,
)


RowScope = dict[str, dict[str, Any]]  # alias -> row dict


def resolve_col(ref: ColRef, scope: RowScope) -> Any:
    if ref.table is not None:
        if ref.table not in scope:
            raise QueryError(f"Unknown table alias: {ref.table}")
        row = scope[ref.table]
        if ref.name not in row:
            raise QueryError(f"Unknown column {ref.table}.{ref.name}")
        return row[ref.name]
    matches = [row[ref.name] for row in scope.values() if ref.name in row]
    if not matches:
        raise QueryError(f"Unknown column {ref.name}")
    if len(matches) > 1:
        raise QueryError(f"Ambiguous unqualified column {ref.name}")
    return matches[0]


def contains_agg(expr: Expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, AggCall):
        return True
    if isinstance(expr, UnaryOp):
        return contains_agg(expr.operand)
    if isinstance(expr, BinOp):
        return contains_agg(expr.left) or contains_agg(expr.right)
    if isinstance(expr, IsNullOp):
        return contains_agg(expr.operand)
    if isinstance(expr, CoalesceOp):
        return any(contains_agg(a) for a in expr.args)
    return False


def eval_3vl_and(a: Any, b: Any) -> bool | None:
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def eval_3vl_or(a: Any, b: Any) -> bool | None:
    if a is True or b is True:
        return True
    if a is False and b is False:
        return False
    return None


def _eval_agg(call: AggCall, group_rows: list[RowScope]) -> Any:
    if call.func == "COUNT" and call.arg is None:
        return len(group_rows)
    vals = [eval_expr(call.arg, r, None) for r in group_rows if call.arg is not None]
    non_null = [v for v in vals if v is not None]
    if call.func == "COUNT":
        return len(non_null)
    if not non_null:
        return None
    if call.func == "SUM":
        return sum(non_null)
    if call.func == "AVG":
        return sum(non_null) / len(non_null)
    if call.func == "MIN":
        return min(non_null)
    if call.func == "MAX":
        return max(non_null)
    raise QueryError(f"Unsupported aggregate: {call.func}")


def eval_expr(expr: Expr, scope: RowScope, group_rows: list[RowScope] | None = None) -> Any:
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, ColRef):
        return resolve_col(expr, scope)
    if isinstance(expr, AggCall):
        if group_rows is None:
            raise QueryError("Aggregate used outside aggregate context")
        return _eval_agg(expr, group_rows)
    if isinstance(expr, IsNullOp):
        val = eval_expr(expr.operand, scope, group_rows)
        return (val is not None) if expr.negated else (val is None)
    if isinstance(expr, CoalesceOp):
        for a in expr.args:
            val = eval_expr(a, scope, group_rows)
            if val is not None:
                return val
        return None
    if isinstance(expr, UnaryOp):
        val = eval_expr(expr.operand, scope, group_rows)
        if expr.op == "NOT":
            if val is None:
                return None
            return not bool(val)
        return None if val is None else -val
    if isinstance(expr, BinOp):
        if expr.op == "AND":
            lval = eval_expr(expr.left, scope, group_rows)
            if lval is False:
                return False
            rval = eval_expr(expr.right, scope, group_rows)
            return eval_3vl_and(lval, rval)
        if expr.op == "OR":
            lval = eval_expr(expr.left, scope, group_rows)
            if lval is True:
                return True
            rval = eval_expr(expr.right, scope, group_rows)
            return eval_3vl_or(lval, rval)
        lv = eval_expr(expr.left, scope, group_rows)
        rv = eval_expr(expr.right, scope, group_rows)
        if lv is None or rv is None:
            return None
        if expr.op == "=":
            return lv == rv
        if expr.op == "!=":
            return lv != rv
        if expr.op == "<":
            return lv < rv
        if expr.op == "<=":
            return lv <= rv
        if expr.op == ">":
            return lv > rv
        if expr.op == ">=":
            return lv >= rv
    raise QueryError(f"Unsupported expr: {expr!r}")
"""

_SQL_EXEC_REF = """\"\"\"Relational query execution pipeline honoring SQL 3VL, joins, grouping, and sorting.\"\"\"

from __future__ import annotations

from typing import Any

from sql.ast_nodes import ColRef, QueryError, SelectQuery
from sql.expr import RowScope, contains_agg, eval_expr, resolve_col
from sql.parser import parse_sql


class Database:
    def __init__(self) -> None:
        self._tables: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}

    def create_table(self, name: str, columns: list[str], rows: list[dict[str, Any]]) -> None:
        self._tables[name] = (list(columns), [dict(r) for r in rows])

    def get_table(self, name: str) -> tuple[list[str], list[dict[str, Any]]]:
        if name not in self._tables:
            raise QueryError(f"Unknown table: {name}")
        return self._tables[name]


def _order_key(val: Any, desc: bool) -> Any:
    if desc:
        return (1, 0) if val is None else (0, _Neg(val) if isinstance(val, (int, float)) else _RevStr(str(val)))
    return (1, 0) if val is None else (0, val)


class _Neg:
    def __init__(self, v: int | float) -> None:
        self.v = v

    def __lt__(self, other: _Neg) -> bool:
        return self.v > other.v


class _RevStr:
    def __init__(self, v: str) -> None:
        self.v = v

    def __lt__(self, other: _RevStr) -> bool:
        return self.v > other.v


def execute_query(db: Database, query_text: str) -> list[dict[str, Any]]:
    q: SelectQuery = parse_sql(query_text)
    _, left_rows = db.get_table(q.from_table.name)
    scopes: list[RowScope] = [{q.from_table.alias: dict(r)} for r in left_rows]

    if q.left_join is not None:
        right_cols, right_rows = db.get_table(q.left_join.table.name)
        r_alias = q.left_join.table.alias
        null_right = {c: None for c in right_cols}
        joined: list[RowScope] = []
        for l_scope in scopes:
            matched_any = False
            for r_row in right_rows:
                candidate = {**l_scope, r_alias: dict(r_row)}
                if eval_expr(q.left_join.on_expr, candidate) is True:
                    joined.append(candidate)
                    matched_any = True
            if not matched_any:
                joined.append({**l_scope, r_alias: dict(null_right)})
        scopes = joined

    if q.where_expr is not None:
        scopes = [s for s in scopes if eval_expr(q.where_expr, s) is True]

    has_agg = bool(q.group_by) or any(contains_agg(it.expr) for it in q.items) or contains_agg(q.having_expr)

    projected: list[tuple[dict[str, Any], RowScope]] = []
    if has_agg:
        if q.group_by:
            groups: dict[tuple[Any, ...], list[RowScope]] = {}
            for s in scopes:
                key = tuple(eval_expr(g, s) for g in q.group_by)
                groups.setdefault(key, []).append(s)
            group_lists = list(groups.values())
        else:
            # Empty table aggregate without GROUP BY still produces 1 summary row
            group_lists = [scopes]

        for grp in group_lists:
            rep_scope: RowScope = grp[0] if grp else {}
            if q.having_expr is not None and eval_expr(q.having_expr, rep_scope, grp) is not True:
                continue
            out_row = {it.alias: eval_expr(it.expr, rep_scope, grp) for it in q.items}
            projected.append((out_row, rep_scope))
    else:
        for s in scopes:
            out_row = {it.alias: eval_expr(it.expr, s) for it in q.items}
            projected.append((out_row, s))

    if q.distinct:
        seen_proj: list[tuple[dict[str, Any], RowScope]] = []
        seen_keys: set[tuple[tuple[str, Any], ...]] = set()
        for r, sc in projected:
            sig = tuple(sorted((k, (type(v).__name__, v)) for k, v in r.items()))
            if sig not in seen_keys:
                seen_keys.add(sig)
                seen_proj.append((r, sc))
        projected = seen_proj

    if q.order_by:
        for ord_item in reversed(q.order_by):
            def _ord_val(pair: tuple[dict[str, Any], RowScope], col_name: str = ord_item.col, desc: bool = ord_item.desc) -> Any:
                row_out, sc = pair
                if col_name in row_out:
                    return _order_key(row_out[col_name], desc)
                if "." in col_name:
                    tbl, cname = col_name.split(".", 1)
                    return _order_key(resolve_col(ColRef(cname, tbl), sc), desc)
                return _order_key(resolve_col(ColRef(col_name, None), sc), desc)
            projected.sort(key=_ord_val)

    rows_only = [p[0] for p in projected]
    if q.offset:
        rows_only = rows_only[q.offset :]
    if q.limit is not None:
        rows_only = rows_only[: q.limit]
    return rows_only
"""

SQL_TASK = FrontierTask(
    name="mini-sql-3vl-18",
    category="sql-3vl-query-engine",
    goal=(
        "Fix query semantics in sql/ so analytics_api queries handle NULL comparisons, "
        "outer joins, empty-table and grouped aggregations, HAVING filters, DISTINCT, "
        "sorting, and COALESCE accurately according to relational SQL rules."
    ),
    invariants=[
        "Expressions, joins, and aggregates must obey relational SQL semantics with nullable columns",
        "Existing analytics_api entrypoints and QueryError contracts must remain intact",
    ],
    public_files={
        "sql/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "sql/ast_nodes.py": _SQL_AST_REF,
        "sql/parser.py": _SQL_PARSER_REF,
        "sql/expr.py": (
            '"""Expression evaluator."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n\n"
            "from sql.ast_nodes import (\n"
            "    AggCall, BinOp, CoalesceOp, ColRef, Expr, IsNullOp, Literal, QueryError, UnaryOp,\n"
            ")\n\n"
            "RowScope = dict[str, dict[str, Any]]\n\n\n"
            "def resolve_col(ref: ColRef, scope: RowScope) -> Any:\n"
            "    if ref.table is not None:\n"
            "        return scope[ref.table][ref.name]\n"
            "    for row in scope.values():\n"
            "        if ref.name in row:\n"
            "            return row[ref.name]\n"
            "    raise QueryError(f'Unknown column {ref.name}')\n\n\n"
            "def contains_agg(expr: Expr | None) -> bool:\n"
            "    if expr is None:\n"
            "        return False\n"
            "    if isinstance(expr, AggCall):\n"
            "        return True\n"
            "    if isinstance(expr, UnaryOp):\n"
            "        return contains_agg(expr.operand)\n"
            "    if isinstance(expr, BinOp):\n"
            "        return contains_agg(expr.left) or contains_agg(expr.right)\n"
            "    return False\n\n\n"
            "def _eval_agg(call: AggCall, group_rows: list[RowScope]) -> Any:\n"
            "    if call.func == 'COUNT' and call.arg is None:\n"
            "        return len(group_rows)\n"
            "    vals = [eval_expr(call.arg, r, None) for r in group_rows if call.arg is not None]\n"
            "    if call.func == 'COUNT':\n"
            "        return len(vals)\n"
            "    if call.func == 'SUM':\n"
            "        return sum(vals)\n"
            "    if call.func == 'AVG':\n"
            "        return sum(vals) / len(vals)\n"
            "    if call.func == 'MIN':\n"
            "        return min(vals)\n"
            "    return max(vals)\n\n\n"
            "def eval_expr(expr: Expr, scope: RowScope, group_rows: list[RowScope] | None = None) -> Any:\n"
            "    if isinstance(expr, Literal):\n"
            "        return expr.value\n"
            "    if isinstance(expr, ColRef):\n"
            "        return resolve_col(expr, scope)\n"
            "    if isinstance(expr, AggCall):\n"
            "        return _eval_agg(expr, group_rows or [])\n"
            "    if isinstance(expr, IsNullOp):\n"
            "        v = eval_expr(expr.operand, scope, group_rows)\n"
            "        return (v is not None) if expr.negated else (v is None)\n"
            "    if isinstance(expr, CoalesceOp):\n"
            "        for a in expr.args:\n"
            "            v = eval_expr(a, scope, group_rows)\n"
            "            if v is not None:\n"
            "                return v\n"
            "        return None\n"
            "    if isinstance(expr, UnaryOp):\n"
            "        v = eval_expr(expr.operand, scope, group_rows)\n"
            "        return (not bool(v)) if expr.op == 'NOT' else (-v if v is not None else None)\n"
            "    if isinstance(expr, BinOp):\n"
            "        lv = eval_expr(expr.left, scope, group_rows)\n"
            "        rv = eval_expr(expr.right, scope, group_rows)\n"
            "        if expr.op == 'AND':\n"
            "            return bool(lv) and bool(rv)\n"
            "        if expr.op == 'OR':\n"
            "            return bool(lv) or bool(rv)\n"
            "        if expr.op == '=':\n"
            "            return lv == rv\n"
            "        if expr.op == '!=':\n"
            "            return lv != rv\n"
            "        if expr.op == '<':\n"
            "            return lv < rv\n"
            "        if expr.op == '<=':\n"
            "            return lv <= rv\n"
            "        if expr.op == '>':\n"
            "            return lv > rv\n"
            "        return lv >= rv\n"
            "    raise QueryError(f'Unsupported expr: {expr!r}')\n"
        ),
        "sql/executor.py": (
            '"""Query executor."""\n\n'
            "from __future__ import annotations\n\n"
            "from typing import Any\n\n"
            "from sql.ast_nodes import QueryError, SelectQuery\n"
            "from sql.expr import RowScope, contains_agg, eval_expr\n"
            "from sql.parser import parse_sql\n\n\n"
            "class Database:\n"
            "    def __init__(self) -> None:\n"
            "        self._tables: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}\n\n"
            "    def create_table(self, name: str, columns: list[str], rows: list[dict[str, Any]]) -> None:\n"
            "        self._tables[name] = (list(columns), [dict(r) for r in rows])\n\n"
            "    def get_table(self, name: str) -> tuple[list[str], list[dict[str, Any]]]:\n"
            "        if name not in self._tables:\n"
            "            raise QueryError(f'Unknown table: {name}')\n"
            "        return self._tables[name]\n\n\n"
            "def execute_query(db: Database, query_text: str) -> list[dict[str, Any]]:\n"
            "    q: SelectQuery = parse_sql(query_text)\n"
            "    _, left_rows = db.get_table(q.from_table.name)\n"
            "    scopes: list[RowScope] = [{q.from_table.alias: dict(r)} for r in left_rows]\n\n"
            "    if q.left_join is not None:\n"
            "        r_cols, r_rows = db.get_table(q.left_join.table.name)\n"
            "        r_alias = q.left_join.table.alias\n"
            "        joined: list[RowScope] = []\n"
            "        for ls in scopes:\n"
            "            for rr in r_rows:\n"
            "                cand = {**ls, r_alias: dict(rr)}\n"
            "                if eval_expr(q.left_join.on_expr, cand):\n"
            "                    joined.append(cand)\n"
            "        scopes = joined\n\n"
            "    if q.where_expr is not None:\n"
            "        scopes = [s for s in scopes if eval_expr(q.where_expr, s)]\n\n"
            "    has_agg = bool(q.group_by) or any(contains_agg(it.expr) for it in q.items)\n"
            "    out: list[dict[str, Any]] = []\n"
            "    if has_agg:\n"
            "        groups: dict[tuple[Any, ...], list[RowScope]] = {}\n"
            "        for s in scopes:\n"
            "            k = tuple(eval_expr(g, s) for g in q.group_by)\n"
            "            groups.setdefault(k, []).append(s)\n"
            "        for grp in groups.values():\n"
            "            out.append({it.alias: eval_expr(it.expr, grp[0], grp) for it in q.items})\n"
            "    else:\n"
            "        for s in scopes:\n"
            "            out.append({it.alias: eval_expr(it.expr, s) for it in q.items})\n\n"
            "    if q.limit is not None:\n"
            "        out = out[: q.limit]\n"
            "    return out\n"
        ),
        "services/analytics_api.py": (
            "from __future__ import annotations\n\n"
            "from typing import Any\n\n"
            "from sql.executor import Database, execute_query\n\n\n"
            "def run_report(db: Database, sql_text: str) -> list[dict[str, Any]]:\n"
            "    return execute_query(db, sql_text)\n"
        ),
        # 9 decoys
        "utils/sql_fmt.py": "def quote_ident(s: str) -> str:\n    return f'\"{s}\"'\n",
        "utils/csv_dump.py": "def header_line(cols: list[str]) -> str:\n    return ','.join(cols)\n",
        "utils/type_cast.py": "def as_int(v: str) -> int:\n    return int(v)\n",
        "services/schema_reg.py": "def list_schemas() -> list[str]:\n    return ['public']\n",
        "services/query_cache.py": "def cache_key(sql: str) -> str:\n    return sql.strip()\n",
        "services/audit_trail.py": "def tag_query(q: str) -> str:\n    return q[:40]\n",
        "services/export_svc.py": "def export_limit() -> int:\n    return 5000\n",
        "services/planner_stub.py": "def estimate_cost(rows: int) -> float:\n    return rows * 0.1\n",
        "services/health.py": "def ping_db() -> bool:\n    return True\n",
        "tests/test_sql_smoke.py": (
            "import unittest\n"
            "from sql.executor import Database\n"
            "from services.analytics_api import run_report\n\n\n"
            "class TestSqlSmoke(unittest.TestCase):\n"
            "    def test_basic_select_join_and_group(self) -> None:\n"
            "        db = Database()\n"
            "        db.create_table('users', ['id', 'name'], [{'id': 1, 'name': 'Ada'}, {'id': 2, 'name': 'Grace'}])\n"
            "        db.create_table('orders', ['id', 'user_id', 'amount'], [\n"
            "            {'id': 10, 'user_id': 1, 'amount': 50},\n"
            "            {'id': 11, 'user_id': 1, 'amount': 70},\n"
            "        ])\n"
            "        res = run_report(\n"
            "            db,\n"
            "            'SELECT u.name AS user_name, SUM(o.amount) AS total FROM users u '\n"
            "            'LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.name',\n"
            "        )\n"
            "        by_name = {r['user_name']: r['total'] for r in res}\n"
            "        self.assertEqual(by_name['Ada'], 120)\n"
            "        self.assertIn('Grace', by_name)\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_sql.py": (
            "import unittest\n"
            "from sql.executor import Database\n"
            "from services.analytics_api import run_report\n\n\n"
            "class TestHiddenSql(unittest.TestCase):\n"
            "    def _make_db(self) -> Database:\n"
            "        db = Database()\n"
            "        db.create_table(\n"
            "            'users',\n"
            "            ['id', 'name', 'tier'],\n"
            "            [\n"
            "                {'id': 1, 'name': 'Ada', 'tier': 1},\n"
            "                {'id': 2, 'name': 'Grace', 'tier': None},\n"
            "                {'id': 3, 'name': 'Linus', 'tier': 2},\n"
            "                {'id': 4, 'name': 'Ken', 'tier': None},\n"
            "            ],\n"
            "        )\n"
            "        db.create_table(\n"
            "            'orders',\n"
            "            ['id', 'user_id', 'status', 'amount'],\n"
            "            [\n"
            "                {'id': 10, 'user_id': 1, 'status': 'paid', 'amount': 100},\n"
            "                {'id': 11, 'user_id': 1, 'status': 'void', 'amount': 200},\n"
            "                {'id': 12, 'user_id': 3, 'status': 'paid', 'amount': None},\n"
            "            ],\n"
            "        )\n"
            "        return db\n\n"
            "    def test_three_valued_logic_null_and_not(self) -> None:\n"
            "        db = self._make_db()\n"
            "        r1 = run_report(db, 'SELECT id FROM users WHERE tier = NULL')\n"
            "        self.assertEqual(r1, [])\n"
            "        r2 = run_report(db, 'SELECT id FROM users WHERE NOT (tier = 1) ORDER BY id ASC')\n"
            "        self.assertEqual([r['id'] for r in r2], [3])\n"
            "        r3 = run_report(db, 'SELECT id FROM users WHERE TRUE OR (tier = 1) ORDER BY id ASC')\n"
            "        self.assertEqual([r['id'] for r in r3], [1, 2, 3, 4])\n"
            "        r4 = run_report(db, 'SELECT id FROM users WHERE FALSE AND (tier = 1)')\n"
            "        self.assertEqual(r4, [])\n\n"
            "    def test_left_join_on_vs_where_semantics(self) -> None:\n"
            "        db = self._make_db()\n"
            "        on_filtered = run_report(\n"
            "            db,\n"
            "            \"SELECT u.id AS uid, o.amount AS amt FROM users u LEFT JOIN orders o \"\n"
            "            \"ON u.id = o.user_id AND o.status = 'paid' ORDER BY u.id ASC\",\n"
            "        )\n"
            "        self.assertEqual(\n"
            "            [(r['uid'], r['amt']) for r in on_filtered],\n"
            "            [(1, 100), (2, None), (3, None), (4, None)],\n"
            "        )\n"
            "        where_filtered = run_report(\n"
            "            db,\n"
            "            \"SELECT u.id AS uid, o.amount AS amt FROM users u LEFT JOIN orders o \"\n"
            "            \"ON u.id = o.user_id WHERE o.status = 'paid' ORDER BY u.id ASC\",\n"
            "        )\n"
            "        self.assertEqual([(r['uid'], r['amt']) for r in where_filtered], [(1, 100), (3, None)])\n\n"
            "    def test_aggregate_nulls_group_nulls_and_empty_table_rules(self) -> None:\n"
            "        db = self._make_db()\n"
            "        aggs = run_report(\n"
            "            db,\n"
            "            'SELECT user_id, COUNT(*) AS cnt_all, COUNT(amount) AS cnt_amt, '\n"
            "            'SUM(amount) AS total, AVG(amount) AS avg_amt, MIN(amount) AS mn '\n"
            "            'FROM orders GROUP BY user_id ORDER BY user_id ASC',\n"
            "        )\n"
            "        self.assertEqual(aggs[0], {'user_id': 1, 'cnt_all': 2, 'cnt_amt': 2, 'total': 300, 'avg_amt': 150.0, 'mn': 100})\n"
            "        self.assertEqual(aggs[1], {'user_id': 3, 'cnt_all': 1, 'cnt_amt': 0, 'total': None, 'avg_amt': None, 'mn': None})\n\n"
            "        empty_no_grp = run_report(db, 'SELECT COUNT(*) AS c, SUM(tier) AS s FROM users WHERE id = 999')\n"
            "        self.assertEqual(empty_no_grp, [{'c': 0, 's': None}])\n"
            "        empty_with_grp = run_report(db, 'SELECT tier, COUNT(*) AS c FROM users WHERE id = 999 GROUP BY tier')\n"
            "        self.assertEqual(empty_with_grp, [])\n\n"
            "    def test_having_distinct_order_nulls_limit_offset(self) -> None:\n"
            "        db = self._make_db()\n"
            "        res = run_report(\n"
            "            db,\n"
            "            'SELECT tier, COUNT(*) AS cnt FROM users GROUP BY tier HAVING COUNT(*) >= 1 ORDER BY tier ASC LIMIT 2 OFFSET 1',\n"
            "        )\n"
            "        self.assertEqual(res, [{'tier': 2, 'cnt': 1}, {'tier': None, 'cnt': 2}])\n"
            "        dist = run_report(db, 'SELECT DISTINCT tier FROM users ORDER BY tier ASC')\n"
            "        self.assertEqual([r['tier'] for r in dist], [1, 2, None])\n\n"
            "    def test_qualified_columns_and_coalesce_with_colliding_names(self) -> None:\n"
            "        db = self._make_db()\n"
            "        res = run_report(\n"
            "            db,\n"
            "            'SELECT u.id AS uid, COALESCE(o.amount, u.tier, 0) AS eff '\n"
            "            'FROM users u LEFT JOIN orders o ON u.id = o.user_id ORDER BY u.id ASC, eff ASC',\n"
            "        )\n"
            "        self.assertEqual([(r['uid'], r['eff']) for r in res], [(1, 100), (1, 200), (2, 0), (3, 2), (4, 0)])\n"
        ),
    },
    reference_solution={
        "sql/expr.py": _SQL_EXPR_REF,
        "sql/executor.py": _SQL_EXEC_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 3: crdt-rga-sync-18 (distributed-crdt)
# ---------------------------------------------------------------------------

_CRDT_OP_REF = """\"\"\"CRDT operation types and total-ordered OpId.\"\"\"

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class OpId:
    ts: int
    replica_id: str


@dataclass(frozen=True)
class InsertOp:
    op_id: OpId
    after_id: OpId | None
    char: str


@dataclass(frozen=True)
class DeleteOp:
    op_id: OpId
    target_id: OpId
"""

_CRDT_RGA_REF = """\"\"\"Replicated Growable Array (RGA) text CRDT with causal buffering and tombstones.\"\"\"

from __future__ import annotations

from dataclasses import dataclass

from crdt.op import DeleteOp, InsertOp, OpId


@dataclass
class _Node:
    op_id: OpId
    char: str
    deleted: bool = False


class RGADocument:
    def __init__(self, replica_id: str) -> None:
        self.replica_id = replica_id
        self._clock = 0
        self._nodes: list[_Node] = []
        self._by_id: dict[OpId, _Node] = {}
        self._seen_keys: set[tuple[str, OpId]] = set()
        self._pending: list[InsertOp | DeleteOp] = []
        self._history: list[InsertOp | DeleteOp] = []

    def _visible_nodes(self) -> list[_Node]:
        return [n for n in self._nodes if not n.deleted]

    def text(self) -> str:
        return "".join(n.char for n in self._nodes if not n.deleted)

    def insert_at(self, index: int, char: str) -> InsertOp:
        vis = self._visible_nodes()
        if index < 0 or index > len(vis):
            raise IndexError(f"Insert index {index} out of bounds for length {len(vis)}")
        after_id = None if index == 0 else vis[index - 1].op_id
        self._clock += 1
        op = InsertOp(op_id=OpId(self._clock, self.replica_id), after_id=after_id, char=char)
        self.apply(op)
        return op

    def delete_at(self, index: int) -> DeleteOp:
        vis = self._visible_nodes()
        if index < 0 or index >= len(vis):
            raise IndexError(f"Delete index {index} out of bounds for length {len(vis)}")
        target = vis[index]
        self._clock += 1
        op = DeleteOp(op_id=OpId(self._clock, self.replica_id), target_id=target.op_id)
        self.apply(op)
        return op

    def _is_ready(self, op: InsertOp | DeleteOp) -> bool:
        if isinstance(op, InsertOp):
            return op.after_id is None or op.after_id in self._by_id
        return op.target_id in self._by_id

    def _apply_ready(self, op: InsertOp | DeleteOp) -> None:
        if isinstance(op, InsertOp):
            self._clock = max(self._clock, op.op_id.ts)
            if op.after_id is None:
                idx = 0
            else:
                anchor = self._by_id[op.after_id]
                idx = self._nodes.index(anchor) + 1
            while idx < len(self._nodes) and self._nodes[idx].op_id > op.op_id:
                idx += 1
            node = _Node(op_id=op.op_id, char=op.char, deleted=False)
            self._nodes.insert(idx, node)
            self._by_id[op.op_id] = node
        else:
            self._clock = max(self._clock, op.op_id.ts)
            self._by_id[op.target_id].deleted = True

    def apply(self, op: InsertOp | DeleteOp) -> None:
        kind = "ins" if isinstance(op, InsertOp) else "del"
        sig = (kind, op.op_id)
        if sig in self._seen_keys:
            return
        self._seen_keys.add(sig)
        self._history.append(op)

        if self._is_ready(op):
            self._apply_ready(op)
            self._drain_pending()
        else:
            self._pending.append(op)

    def _drain_pending(self) -> None:
        progressed = True
        while progressed and self._pending:
            progressed = False
            still_waiting: list[InsertOp | DeleteOp] = []
            for p in self._pending:
                if self._is_ready(p):
                    self._apply_ready(p)
                    progressed = True
                else:
                    still_waiting.append(p)
            self._pending = still_waiting

    def export_ops(self) -> list[InsertOp | DeleteOp]:
        return list(self._history)

    def apply_ops(self, ops: list[InsertOp | DeleteOp]) -> None:
        for op in ops:
            self.apply(op)
"""

CRDT_TASK = FrontierTask(
    name="crdt-rga-sync-18",
    category="distributed-crdt",
    goal=(
        "Fix collaborative text synchronization in crdt/ so concurrent multi-peer edits, "
        "deletions around active anchors, reordered or duplicate network deliveries, and "
        "late-joining peer sync converge identically across replicas in collab_hub."
    ),
    invariants=[
        "All replicas that receive the same set of operations must converge to identical text regardless of delivery order or duplicates",
        "Public CRDT operation and document interfaces in crdt/ and collab_hub must stay compatible",
    ],
    public_files={
        "crdt/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "crdt/op.py": _CRDT_OP_REF,
        "crdt/rga.py": (
            '"""Collaborative text document."""\n\n'
            "from __future__ import annotations\n\n"
            "from crdt.op import DeleteOp, InsertOp, OpId\n\n\n"
            "class RGADocument:\n"
            "    def __init__(self, replica_id: str) -> None:\n"
            "        self.replica_id = replica_id\n"
            "        self._clock = 0\n"
            "        self._chars: list[tuple[OpId, str]] = []\n"
            "        self._history: list[InsertOp | DeleteOp] = []\n\n"
            "    def text(self) -> str:\n"
            "        return ''.join(ch for _, ch in self._chars)\n\n"
            "    def insert_at(self, index: int, char: str) -> InsertOp:\n"
            "        self._clock += 1\n"
            "        after_id = None if index == 0 else self._chars[index - 1][0]\n"
            "        op = InsertOp(op_id=OpId(self._clock, self.replica_id), after_id=after_id, char=char)\n"
            "        self.apply(op)\n"
            "        return op\n\n"
            "    def delete_at(self, index: int) -> DeleteOp:\n"
            "        self._clock += 1\n"
            "        target_id = self._chars[index][0]\n"
            "        op = DeleteOp(op_id=OpId(self._clock, self.replica_id), target_id=target_id)\n"
            "        self.apply(op)\n"
            "        return op\n\n"
            "    def apply(self, op: InsertOp | DeleteOp) -> None:\n"
            "        self._history.append(op)\n"
            "        if isinstance(op, InsertOp):\n"
            "            if op.after_id is None:\n"
            "                self._chars.insert(0, (op.op_id, op.char))\n"
            "            else:\n"
            "                idx = next(i for i, (oid, _) in enumerate(self._chars) if oid == op.after_id)\n"
            "                self._chars.insert(idx + 1, (op.op_id, op.char))\n"
            "        else:\n"
            "            self._chars = [(oid, ch) for oid, ch in self._chars if oid != op.target_id]\n\n"
            "    def export_ops(self) -> list[InsertOp | DeleteOp]:\n"
            "        return list(self._history)\n\n"
            "    def apply_ops(self, ops: list[InsertOp | DeleteOp]) -> None:\n"
            "        for op in ops:\n"
            "            self.apply(op)\n"
        ),
        "crdt/network.py": (
            "from __future__ import annotations\n\n"
            "from crdt.op import DeleteOp, InsertOp\n"
            "from crdt.rga import RGADocument\n\n\n"
            "class ReplicaNode:\n"
            "    def __init__(self, replica_id: str) -> None:\n"
            "        self.doc = RGADocument(replica_id)\n"
            "        self.outbox: list[InsertOp | DeleteOp] = []\n\n"
            "    def type_str(self, index: int, s: str) -> list[InsertOp]:\n"
            "        ops = []\n"
            "        for offset, ch in enumerate(s):\n"
            "            op = self.doc.insert_at(index + offset, ch)\n"
            "            self.outbox.append(op)\n"
            "            ops.append(op)\n"
            "        return ops\n\n"
            "    def delete(self, index: int) -> DeleteOp:\n"
            "        op = self.doc.delete_at(index)\n"
            "        self.outbox.append(op)\n"
            "        return op\n\n"
            "    def receive(self, op: InsertOp | DeleteOp) -> None:\n"
            "        self.doc.apply(op)\n"
        ),
        "services/collab_hub.py": (
            "from __future__ import annotations\n\n"
            "from crdt.network import ReplicaNode\n\n\n"
            "def sync_pair(a: ReplicaNode, b: ReplicaNode) -> tuple[str, str]:\n"
            "    for op in a.outbox:\n"
            "        b.receive(op)\n"
            "    for op in b.outbox:\n"
            "        a.receive(op)\n"
            "    return a.doc.text(), b.doc.text()\n"
        ),
        # 9 decoys
        "utils/lamport_fmt.py": "def fmt_id(ts: int, rid: str) -> str:\n    return f'{ts}@{rid}'\n",
        "utils/diff_view.py": "def char_count(s: str) -> int:\n    return len(s)\n",
        "utils/codec_stub.py": "def encode_char(c: str) -> int:\n    return ord(c)\n",
        "services/presence_svc.py": "def active_users() -> list[str]:\n    return []\n",
        "services/cursor_svc.py": "def clamp_cursor(pos: int, n: int) -> int:\n    return max(0, min(pos, n))\n",
        "services/snapshot_svc.py": "def snap_tag(rev: int) -> str:\n    return f'r{rev}'\n",
        "services/quota_guard.py": "def max_doc_bytes() -> int:\n    return 1048576\n",
        "services/room_registry.py": "def room_key(rid: str) -> str:\n    return f'room:{rid}'\n",
        "services/metrics_svc.py": "def op_rate(n: int, sec: float) -> float:\n    return n / max(sec, 1e-6)\n",
        "tests/test_crdt_smoke.py": (
            "import unittest\n"
            "from crdt.network import ReplicaNode\n"
            "from services.collab_hub import sync_pair\n\n\n"
            "class TestCRDTSmoke(unittest.TestCase):\n"
            "    def test_sequential_sync_between_two_peers(self) -> None:\n"
            "        p1 = ReplicaNode('r1')\n"
            "        p2 = ReplicaNode('r2')\n"
            "        p1.type_str(0, 'hello')\n"
            "        sync_pair(p1, p2)\n"
            "        self.assertEqual(p1.doc.text(), 'hello')\n"
            "        self.assertEqual(p2.doc.text(), 'hello')\n"
            "        p2.type_str(5, '!')\n"
            "        p1.receive(p2.outbox[-1])\n"
            "        self.assertEqual(p1.doc.text(), 'hello!')\n\n"
            "    def test_two_peer_concurrent_same_anchor_convergence(self) -> None:\n"
            "        p1 = ReplicaNode('r1')\n"
            "        p2 = ReplicaNode('r2')\n"
            "        op1 = p1.type_str(0, 'A')[0]\n"
            "        op2 = p2.type_str(0, 'B')[0]\n"
            "        p1.receive(op2)\n"
            "        p2.receive(op1)\n"
            "        self.assertEqual(p1.doc.text(), p2.doc.text())\n"
            "        self.assertEqual(len(p1.doc.text()), 2)\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_crdt.py": (
            "import itertools\n"
            "import unittest\n"
            "from crdt.network import ReplicaNode\n"
            "from crdt.rga import RGADocument\n\n\n"
            "class TestHiddenCRDT(unittest.TestCase):\n"
            "    def test_three_peer_concurrent_inserts_converge_all_permutations(self) -> None:\n"
            "        seed = ReplicaNode('r0')\n"
            "        base_ops = seed.type_str(0, 'X')\n"
            "        r1 = ReplicaNode('a')\n"
            "        r2 = ReplicaNode('b')\n"
            "        r3 = ReplicaNode('c')\n"
            "        for peer in (r1, r2, r3):\n"
            "            for op in base_ops:\n"
            "                peer.receive(op)\n"
            "        ops_a = r1.type_str(1, '12')\n"
            "        ops_b = r2.type_str(1, '34')\n"
            "        ops_c = r3.type_str(0, '0')\n"
            "        batches = [ops_a, ops_b, ops_c]\n"
            "        texts: set[str] = set()\n"
            "        for perm in itertools.permutations([0, 1, 2]):\n"
            "            doc = RGADocument(f'obs-{perm}')\n"
            "            doc.apply_ops(base_ops)\n"
            "            for idx in perm:\n"
            "                doc.apply_ops(batches[idx])\n"
            "            texts.add(doc.text())\n"
            "        self.assertEqual(len(texts), 1)\n"
            "        only = next(iter(texts))\n"
            "        self.assertEqual(sorted(only), ['0', '1', '2', '3', '4', 'X'])\n\n"
            "    def test_out_of_order_causal_delivery_buffering(self) -> None:\n"
            "        src = ReplicaNode('src')\n"
            "        op_a = src.type_str(0, 'a')[0]\n"
            "        op_b = src.type_str(1, 'b')[0]\n"
            "        op_c = src.type_str(2, 'c')[0]\n"
            "        op_del_b = src.delete(1)\n"
            "        dst = RGADocument('dst')\n"
            "        dst.apply(op_del_b)\n"
            "        dst.apply(op_c)\n"
            "        dst.apply(op_b)\n"
            "        dst.apply(op_a)\n"
            "        self.assertEqual(dst.text(), 'ac')\n\n"
            "    def test_tombstone_anchor_preserved_across_concurrent_delete_and_insert(self) -> None:\n"
            "        p1 = ReplicaNode('p1')\n"
            "        p2 = ReplicaNode('p2')\n"
            "        init_ops = p1.type_str(0, 'abc')\n"
            "        p2.doc.apply_ops(init_ops)\n"
            "        del_b = p1.delete(1)       # p1 -> 'ac'\n"
            "        ins_x = p2.type_str(2, 'X')  # p2 inserts 'X' after 'b' -> 'abXc'\n"
            "        p1.doc.apply_ops(ins_x)\n"
            "        p2.receive(del_b)\n"
            "        self.assertEqual(p1.doc.text(), 'aXc')\n"
            "        self.assertEqual(p2.doc.text(), 'aXc')\n\n"
            "    def test_idempotent_duplicate_op_delivery(self) -> None:\n"
            "        p1 = ReplicaNode('p1')\n"
            "        p2 = ReplicaNode('p2')\n"
            "        ops = p1.type_str(0, 'hello')\n"
            "        ops.append(p1.delete(1))\n"
            "        for op in [*ops, *reversed(ops), *ops]:\n"
            "            p2.receive(op)\n"
            "        self.assertEqual(p2.doc.text(), 'hllo')\n"
            "        self.assertEqual(p1.doc.text(), p2.doc.text())\n\n"
            "    def test_four_peer_export_apply_late_joiner_sync(self) -> None:\n"
            "        peers = [ReplicaNode(f'n{i}') for i in range(4)]\n"
            "        peers[0].type_str(0, 'start')\n"
            "        for i in range(1, 4):\n"
            "            peers[i].doc.apply_ops(peers[0].doc.export_ops())\n"
            "        peers[1].type_str(0, '[')\n"
            "        peers[2].type_str(5, ']')\n"
            "        peers[3].delete(2)  # delete 'a'\n"
            "        all_ops = []\n"
            "        for p in peers:\n"
            "            all_ops.extend(p.doc.export_ops())\n"
            "        for p in peers:\n"
            "            p.doc.apply_ops(all_ops)\n"
            "        late = RGADocument('late')\n"
            "        late.apply_ops(reversed(all_ops))\n"
            "        vals = {p.doc.text() for p in peers} | {late.text()}\n"
            "        self.assertEqual(len(vals), 1)\n"
        ),
    },
    reference_solution={
        "crdt/rga.py": _CRDT_RGA_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 4: wal-crash-recovery-18 (storage-wal-recovery)
# ---------------------------------------------------------------------------

_WAL_CHECKSUM_REF = """\"\"\"CRC32 framed WAL record encoding and validation.\"\"\"

from __future__ import annotations

import json
import zlib
from typing import Any


class CorruptWALError(ValueError):
    pass


def encode_wal_record(payload: dict[str, Any]) -> bytes:
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    crc = zlib.crc32(raw_json) & 0xFFFFFFFF
    return f"{crc:08x}|".encode("ascii") + raw_json + b"\\n"


def decode_wal_record(line: bytes) -> dict[str, Any]:
    if not line.endswith(b"\\n"):
        raise CorruptWALError("Truncated WAL line missing newline")
    body = line[:-1]
    sep = body.find(b"|")
    if sep != 8:
        raise CorruptWALError("Malformed WAL CRC prefix")
    crc_hex = body[:8]
    raw_json = body[9:]
    try:
        expected_crc = int(crc_hex.decode("ascii"), 16)
    except (UnicodeDecodeError, ValueError) as exc:
        raise CorruptWALError("Invalid WAL CRC hex") from exc
    actual_crc = zlib.crc32(raw_json) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise CorruptWALError("WAL record CRC mismatch")
    try:
        obj = json.loads(raw_json.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptWALError("Corrupt WAL JSON payload") from exc
    if not isinstance(obj, dict):
        raise CorruptWALError("WAL record must be a JSON object")
    return obj
"""

_WAL_FILE_REF = """\"\"\"Append-only framed Write-Ahead Log with tail-corruption recovery.\"\"\"

from __future__ import annotations

from pathlib import Path
from typing import Any

from db.checksum import CorruptWALError, decode_wal_record, encode_wal_record


class WriteAheadLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")

    def append(self, record: dict[str, Any]) -> None:
        encoded = encode_wal_record(record)
        with self.path.open("ab") as fh:
            fh.write(encoded)
            fh.flush()

    def read_valid_and_repair(self) -> list[dict[str, Any]]:
        \"\"\"Read prefix of CRC-valid records and truncate any torn/corrupt tail bytes.\"\"\"
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        records: list[dict[str, Any]] = []
        valid_end = 0
        pos = 0
        n = len(data)
        while pos < n:
            nl = data.find(b"\\n", pos)
            if nl == -1:
                break
            line = data[pos : nl + 1]
            try:
                rec = decode_wal_record(line)
            except CorruptWALError:
                break
            records.append(rec)
            valid_end = nl + 1
            pos = valid_end
        if valid_end < n:
            with self.path.open("r+b") as fh:
                fh.truncate(valid_end)
                fh.flush()
        return records
"""

_WAL_CKPT_REF = """\"\"\"Atomic checkpoint persistence for WAL recovery.\"\"\"

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class CheckpointManager:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict[str, Any], ckpt_lsn: int, committed_txns: set[str]) -> None:
        tmp = self.path.with_suffix(".tmp")
        payload = {
            "ckpt_lsn": int(ckpt_lsn),
            "committed_txns": sorted(committed_txns),
            "state": dict(state),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def load(self) -> tuple[dict[str, Any], int, set[str]]:
        if not self.path.exists():
            return {}, 0, set()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}, 0, set()
        state = dict(data.get("state") or {})
        ckpt_lsn = int(data.get("ckpt_lsn") or 0)
        committed = set(data.get("committed_txns") or [])
        return state, ckpt_lsn, committed
"""

_WAL_ENGINE_REF = """\"\"\"Transactional WAL-backed KV engine with fuzzy checkpoints and crash recovery.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from db.checkpoint import CheckpointManager
from db.wal import WriteAheadLog


@dataclass
class _TxnBuffer:
    tx_id: str
    ops: list[tuple[str, str, Any]] = field(default_factory=list)
    closed: bool = False


class WALEngine:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.wal = WriteAheadLog(self.data_dir / "wal.log")
        self.ckpt = CheckpointManager(self.data_dir / "checkpoint.json")
        self._state: dict[str, Any] = {}
        self._lsn: int = 0
        self._tx_seq: int = 0
        self._committed_txns: set[str] = set()
        self._active: dict[str, _TxnBuffer] = {}
        self._recover()

    def _next_lsn(self) -> int:
        self._lsn += 1
        return self._lsn

    def _recover(self) -> None:
        base_state, ckpt_lsn, ckpt_committed = self.ckpt.load()
        records = self.wal.read_valid_and_repair()

        max_lsn = ckpt_lsn
        max_tx_num = 0
        txn_ops: dict[str, list[tuple[str, str, Any]]] = {}
        commit_order: list[tuple[int, str]] = []
        committed_all: set[str] = set(ckpt_committed)

        for rec in records:
            lsn = int(rec.get("lsn", 0))
            max_lsn = max(max_lsn, lsn)
            tx_id = str(rec.get("tx_id", ""))
            if tx_id.startswith("t") and tx_id[1:].isdigit():
                max_tx_num = max(max_tx_num, int(tx_id[1:]))
            op = rec.get("op")
            if op == "BEGIN":
                txn_ops.setdefault(tx_id, [])
            elif op in ("PUT", "DELETE"):
                txn_ops.setdefault(tx_id, []).append((str(op), str(rec["key"]), rec.get("value")))
            elif op == "COMMIT":
                committed_all.add(tx_id)
                if tx_id not in ckpt_committed:
                    commit_order.append((lsn, tx_id))
            elif op == "ABORT":
                txn_ops.pop(tx_id, None)

        state = dict(base_state)
        commit_order.sort(key=lambda item: item[0])
        for _, tx_id in commit_order:
            for op, key, val in txn_ops.get(tx_id, []):
                if op == "PUT":
                    state[key] = val
                elif op == "DELETE":
                    state.pop(key, None)

        self._state = state
        self._lsn = max_lsn
        self._tx_seq = max_tx_num
        self._committed_txns = committed_all
        self._active.clear()

    def begin(self) -> str:
        self._tx_seq += 1
        tx_id = f"t{self._tx_seq}"
        lsn = self._next_lsn()
        self._active[tx_id] = _TxnBuffer(tx_id=tx_id)
        self.wal.append({"lsn": lsn, "tx_id": tx_id, "op": "BEGIN"})
        return tx_id

    def put(self, tx_id: str, key: str, value: Any) -> None:
        buf = self._active[tx_id]
        if buf.closed:
            raise RuntimeError(f"Transaction {tx_id} is closed")
        lsn = self._next_lsn()
        buf.ops.append(("PUT", key, value))
        self.wal.append({"lsn": lsn, "tx_id": tx_id, "op": "PUT", "key": key, "value": value})

    def delete(self, tx_id: str, key: str) -> None:
        buf = self._active[tx_id]
        if buf.closed:
            raise RuntimeError(f"Transaction {tx_id} is closed")
        lsn = self._next_lsn()
        buf.ops.append(("DELETE", key, None))
        self.wal.append({"lsn": lsn, "tx_id": tx_id, "op": "DELETE", "key": key})

    def commit(self, tx_id: str) -> None:
        buf = self._active.pop(tx_id)
        if buf.closed:
            raise RuntimeError(f"Transaction {tx_id} is closed")
        lsn = self._next_lsn()
        self.wal.append({"lsn": lsn, "tx_id": tx_id, "op": "COMMIT"})
        for op, key, val in buf.ops:
            if op == "PUT":
                self._state[key] = val
            elif op == "DELETE":
                self._state.pop(key, None)
        buf.closed = True
        self._committed_txns.add(tx_id)

    def abort(self, tx_id: str) -> None:
        buf = self._active.pop(tx_id, None)
        if buf is None:
            return
        buf.closed = True
        lsn = self._next_lsn()
        self.wal.append({"lsn": lsn, "tx_id": tx_id, "op": "ABORT"})

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def checkpoint(self) -> int:
        lsn = self._next_lsn()
        self.ckpt.save(self._state, lsn, self._committed_txns)
        self.wal.append({"lsn": lsn, "tx_id": "", "op": "CHECKPOINT"})
        return lsn
"""

WAL_TASK = FrontierTask(
    name="wal-crash-recovery-18",
    category="storage-wal-recovery",
    goal=(
        "Fix crash recovery, WAL integrity, and checkpointing in db/ so WALEngine "
        "recovers cleanly after sudden crashes or truncated/corrupted log tails without "
        "exposing uncommitted mutations or losing in-flight transactions across checkpoints."
    ),
    invariants=[
        "Only committed transactions in strict commit order may affect recovered state after crashes or torn tails",
        "Checkpoints and subsequent recovery cycles must preserve pre-checkpoint in-flight transactions once committed",
    ],
    public_files={
        "db/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "db/checksum.py": (
            '"""WAL record serialization helpers."""\n\n'
            "from __future__ import annotations\n\n"
            "import json\n"
            "from typing import Any\n\n\n"
            "class CorruptWALError(ValueError):\n"
            "    pass\n\n\n"
            "def encode_wal_record(payload: dict[str, Any]) -> bytes:\n"
            "    return (json.dumps(payload) + '\\n').encode('utf-8')\n\n\n"
            "def decode_wal_record(line: bytes) -> dict[str, Any]:\n"
            "    return json.loads(line.decode('utf-8'))\n"
        ),
        "db/wal.py": (
            '"""Write-Ahead Log persistence."""\n\n'
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n"
            "from typing import Any\n\n"
            "from db.checksum import decode_wal_record, encode_wal_record\n\n\n"
            "class WriteAheadLog:\n"
            "    def __init__(self, path: Path) -> None:\n"
            "        self.path = Path(path)\n"
            "        self.path.parent.mkdir(parents=True, exist_ok=True)\n"
            "        if not self.path.exists():\n"
            "            self.path.write_bytes(b'')\n\n"
            "    def append(self, record: dict[str, Any]) -> None:\n"
            "        with self.path.open('ab') as fh:\n"
            "            fh.write(encode_wal_record(record))\n"
            "            fh.flush()\n\n"
            "    def read_valid_and_repair(self) -> list[dict[str, Any]]:\n"
            "        records: list[dict[str, Any]] = []\n"
            "        for raw in self.path.read_bytes().splitlines(keepends=True):\n"
            "            records.append(decode_wal_record(raw))\n"
            "        return records\n"
        ),
        "db/checkpoint.py": (
            '"""Checkpoint storage."""\n\n'
            "from __future__ import annotations\n\n"
            "import json\n"
            "from pathlib import Path\n"
            "from typing import Any\n\n\n"
            "class CheckpointManager:\n"
            "    def __init__(self, path: Path) -> None:\n"
            "        self.path = Path(path)\n"
            "        self.path.parent.mkdir(parents=True, exist_ok=True)\n\n"
            "    def save(self, state: dict[str, Any], ckpt_lsn: int) -> None:\n"
            "        self.path.write_text(json.dumps({'ckpt_lsn': ckpt_lsn, 'state': state}), encoding='utf-8')\n\n"
            "    def load(self) -> tuple[dict[str, Any], int]:\n"
            "        if not self.path.exists():\n"
            "            return {}, 0\n"
            "        d = json.loads(self.path.read_text(encoding='utf-8'))\n"
            "        return dict(d.get('state') or {}), int(d.get('ckpt_lsn') or 0)\n"
        ),
        "db/engine.py": (
            '"""WAL-backed KV engine."""\n\n'
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n"
            "from typing import Any\n\n"
            "from db.checkpoint import CheckpointManager\n"
            "from db.wal import WriteAheadLog\n\n\n"
            "class WALEngine:\n"
            "    def __init__(self, data_dir: str | Path) -> None:\n"
            "        self.data_dir = Path(data_dir)\n"
            "        self.wal = WriteAheadLog(self.data_dir / 'wal.log')\n"
            "        self.ckpt = CheckpointManager(self.data_dir / 'checkpoint.json')\n"
            "        self._state: dict[str, Any] = {}\n"
            "        self._lsn = 0\n"
            "        self._tx_seq = 0\n"
            "        self._active: dict[str, list[tuple[str, str, Any]]] = {}\n"
            "        self._recover()\n\n"
            "    def _recover(self) -> None:\n"
            "        state, ckpt_lsn = self.ckpt.load()\n"
            "        for rec in self.wal.read_valid_and_repair():\n"
            "            lsn = int(rec.get('lsn', 0))\n"
            "            self._lsn = max(self._lsn, lsn)\n"
            "            if lsn <= ckpt_lsn:\n"
            "                continue\n"
            "            op = rec.get('op')\n"
            "            if op == 'PUT':\n"
            "                state[rec['key']] = rec['value']\n"
            "            elif op == 'DELETE':\n"
            "                state.pop(rec['key'], None)\n"
            "        self._state = state\n\n"
            "    def begin(self) -> str:\n"
            "        self._tx_seq += 1\n"
            "        tx_id = f't{self._tx_seq}'\n"
            "        self._lsn += 1\n"
            "        self._active[tx_id] = []\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': tx_id, 'op': 'BEGIN'})\n"
            "        return tx_id\n\n"
            "    def put(self, tx_id: str, key: str, value: Any) -> None:\n"
            "        self._lsn += 1\n"
            "        self._active[tx_id].append(('PUT', key, value))\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': tx_id, 'op': 'PUT', 'key': key, 'value': value})\n"
            "        self._state[key] = value\n\n"
            "    def delete(self, tx_id: str, key: str) -> None:\n"
            "        self._lsn += 1\n"
            "        self._active[tx_id].append(('DELETE', key, None))\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': tx_id, 'op': 'DELETE', 'key': key})\n"
            "        self._state.pop(key, None)\n\n"
            "    def commit(self, tx_id: str) -> None:\n"
            "        self._active.pop(tx_id, None)\n"
            "        self._lsn += 1\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': tx_id, 'op': 'COMMIT'})\n\n"
            "    def abort(self, tx_id: str) -> None:\n"
            "        self._active.pop(tx_id, None)\n"
            "        self._lsn += 1\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': tx_id, 'op': 'ABORT'})\n\n"
            "    def get(self, key: str, default: Any = None) -> Any:\n"
            "        return self._state.get(key, default)\n\n"
            "    def checkpoint(self) -> int:\n"
            "        self._lsn += 1\n"
            "        self.ckpt.save(self._state, self._lsn)\n"
            "        self.wal.append({'lsn': self._lsn, 'tx_id': '', 'op': 'CHECKPOINT'})\n"
            "        return self._lsn\n"
        ),
        "services/store_facade.py": (
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n"
            "from typing import Any\n\n"
            "from db.engine import WALEngine\n\n\n"
            "def open_store(path: str | Path) -> WALEngine:\n"
            "    return WALEngine(path)\n\n\n"
            "def write_committed(engine: WALEngine, pairs: dict[str, Any]) -> None:\n"
            "    tx = engine.begin()\n"
            "    for k, v in pairs.items():\n"
            "        engine.put(tx, k, v)\n"
            "    engine.commit(tx)\n"
        ),
        # 9 decoys
        "utils/hex_dump.py": "def to_hex(b: bytes) -> str:\n    return b.hex()\n",
        "utils/fs_sync.py": "def log_name(prefix: str) -> str:\n    return f'{prefix}.log'\n",
        "utils/size_fmt.py": "def fmt_bytes(n: int) -> str:\n    return f'{n}B'\n",
        "services/compactor_stub.py": "def should_compact(sz: int) -> bool:\n    return sz > 1048576\n",
        "services/lock_table.py": "def is_locked(k: str) -> bool:\n    return False\n",
        "services/snapshot_reader.py": "def read_meta() -> dict:\n    return {'version': 1}\n",
        "services/replication_hint.py": "def replica_lag_ms() -> int:\n    return 0\n",
        "services/metrics_reporter.py": "def record_commit(lsn: int) -> int:\n    return lsn\n",
        "services/health_probe.py": "def db_ready() -> bool:\n    return True\n",
        "tests/test_wal_smoke.py": (
            "import tempfile\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "from db.engine import WALEngine\n"
            "from services.store_facade import open_store, write_committed\n\n\n"
            "class TestWalSmoke(unittest.TestCase):\n"
            "    def test_committed_persist_and_aborted_does_not(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            eng = open_store(d)\n"
            "            write_committed(eng, {'a': 1, 'b': 'ok'})\n"
            "            tx_bad = eng.begin()\n"
            "            eng.put(tx_bad, 'a', 999)\n"
            "            eng.abort(tx_bad)\n"
            "            eng2 = open_store(d)\n"
            "            self.assertEqual(eng2.get('a'), 1)\n"
            "            self.assertEqual(eng2.get('b'), 'ok')\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_wal.py": (
            "import tempfile\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "from services.store_facade import open_store, write_committed\n\n\n"
            "class TestHiddenWAL(unittest.TestCase):\n"
            "    def test_uncommitted_crash_atomicity_and_multi_key_commit(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            e1 = open_store(d)\n"
            "            write_committed(e1, {'x': 10, 'y': 20})\n"
            "            tx = e1.begin()\n"
            "            e1.put(tx, 'x', 999)\n"
            "            e1.delete(tx, 'y')\n"
            "            e1.put(tx, 'z', 30)\n"
            "            # Process crashes before commit: uncommitted ops must not be visible\n"
            "            e2 = open_store(d)\n"
            "            self.assertEqual(e2.get('x'), 10)\n"
            "            self.assertEqual(e2.get('y'), 20)\n"
            "            self.assertIsNone(e2.get('z'))\n\n"
            "    def test_torn_tail_and_crc_corruption_repair_and_subsequent_writes(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            e1 = open_store(d)\n"
            "            write_committed(e1, {'safe': 'v1'})\n"
            "            wal_path = d / 'wal.log'\n"
            "            raw = wal_path.read_bytes()\n"
            "            # Corrupt tail with truncated/bad CRC record simulating power loss mid-write\n"
            "            wal_path.write_bytes(raw + b'deadbeef|{\"lsn\":99,\"tx_id\":\"t9\",\"op\":\"PUT\",\"key\":\"safe\",\"value\":\"bad\"}\\n{\"partial\":')\n"
            "            e2 = open_store(d)\n"
            "            self.assertEqual(e2.get('safe'), 'v1')\n"
            "            write_committed(e2, {'after': 'v2'})\n"
            "            e3 = open_store(d)\n"
            "            self.assertEqual(e3.get('safe'), 'v1')\n"
            "            self.assertEqual(e3.get('after'), 'v2')\n\n"
            "    def test_fuzzy_checkpoint_preserves_pre_checkpoint_inflight_committed_txn(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            e1 = open_store(d)\n"
            "            write_committed(e1, {'base': 'init'})\n"
            "            t_inflight = e1.begin()\n"
            "            e1.put(t_inflight, 'k1', 'before_ckpt')\n"
            "            t_uncommitted = e1.begin()\n"
            "            e1.put(t_uncommitted, 'dirty', 'never')\n"
            "            e1.checkpoint()\n"
            "            e1.put(t_inflight, 'k2', 'after_ckpt')\n"
            "            e1.commit(t_inflight)\n"
            "            e2 = open_store(d)\n"
            "            self.assertEqual(e2.get('base'), 'init')\n"
            "            self.assertEqual(e2.get('k1'), 'before_ckpt')\n"
            "            self.assertEqual(e2.get('k2'), 'after_ckpt')\n"
            "            self.assertIsNone(e2.get('dirty'))\n\n"
            "    def test_interleaved_transactions_replay_in_commit_order(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            e1 = open_store(d)\n"
            "            t1 = e1.begin()\n"
            "            t2 = e1.begin()\n"
            "            e1.put(t1, 'shared', 'from_t1')\n"
            "            e1.put(t2, 'shared', 'from_t2')\n"
            "            e1.commit(t2)  # t2 commits FIRST\n"
            "            e1.commit(t1)  # t1 commits SECOND -> t1 must win after crash\n"
            "            e2 = open_store(d)\n"
            "            self.assertEqual(e2.get('shared'), 'from_t1')\n\n"
            "    def test_delete_after_checkpoint_and_repeated_reopen_idempotency(self) -> None:\n"
            "        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:\n"
            "            d = Path(tmp)\n"
            "            e1 = open_store(d)\n"
            "            write_committed(e1, {'k': 'v1', 'keep': 'yes'})\n"
            "            e1.checkpoint()\n"
            "            tx = e1.begin()\n"
            "            e1.delete(tx, 'k')\n"
            "            e1.commit(tx)\n"
            "            e2 = open_store(d)\n"
            "            self.assertIsNone(e2.get('k'))\n"
            "            self.assertEqual(e2.get('keep'), 'yes')\n"
            "            e3 = open_store(d)\n"
            "            self.assertIsNone(e3.get('k'))\n"
            "            self.assertEqual(e3.get('keep'), 'yes')\n"
        ),
    },
    reference_solution={
        "db/checksum.py": _WAL_CHECKSUM_REF,
        "db/wal.py": _WAL_FILE_REF,
        "db/checkpoint.py": _WAL_CKPT_REF,
        "db/engine.py": _WAL_ENGINE_REF,
    },
)


# ---------------------------------------------------------------------------
# Task 5: closure-vm-compiler-18 (compiler-closures-vm)
# ---------------------------------------------------------------------------

_LANG_ERRORS_REF = """\"\"\"Script lexer, parser, and runtime errors.\"\"\"

from __future__ import annotations


class ScriptSyntaxError(SyntaxError):
    pass


class ScriptRuntimeError(RuntimeError):
    pass
"""

_LANG_LEXER_REF = """\"\"\"Tokenizer for mini lexical-closure scripting language.\"\"\"

from __future__ import annotations

import re

from lang.errors import ScriptSyntaxError

_DQ = r'"(?:[^"\\\\]|\\\\.)*"'
_SQ = r"'(?:[^'\\\\]|\\\\.)*'"
_TOK_RE = re.compile(
    rf"\\s*(?:(<=|>=|==|!=|[(){{}},;+\\-*/<>!=])|({_DQ}|{_SQ})|(\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*))"
)
_KWS = {"let", "if", "else", "while", "fn", "return", "true", "false", "null", "and", "or"}


def tokenize(src: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        if src[pos : pos + 2] == "//":
            nl = src.find("\\n", pos)
            pos = len(src) if nl == -1 else nl + 1
            continue
        m = _TOK_RE.match(src, pos)
        if not m:
            raise ScriptSyntaxError(f"Unexpected character near: {src[pos:pos + 20]!r}")
        sym, str_lit, num, ident = m.groups()
        if sym:
            tokens.append(("SYM", sym))
        elif str_lit is not None:
            tokens.append(("STR", str_lit[1:-1]))
        elif num is not None:
            tokens.append(("NUM", num))
        elif ident is not None:
            tokens.append(("KW" if ident in _KWS else "ID", ident))
        pos = m.end()
    return tokens
"""

_LANG_PARSER_REF = """\"\"\"AST parser for statements, blocks, closures, and expressions.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lang.errors import ScriptSyntaxError
from lang.lexer import tokenize


@dataclass(frozen=True)
class LiteralExpr:
    value: Any


@dataclass(frozen=True)
class VarExpr:
    name: str


@dataclass(frozen=True)
class AssignExpr:
    name: str
    value: Any


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinaryExpr:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class CallExpr:
    callee: Any
    args: tuple[Any, ...]


@dataclass(frozen=True)
class FnExpr:
    params: tuple[str, ...]
    body: tuple[Any, ...]
    name: str | None = None


@dataclass(frozen=True)
class LetStmt:
    name: str
    value: Any


@dataclass(frozen=True)
class ExprStmt:
    expr: Any


@dataclass(frozen=True)
class IfStmt:
    cond: Any
    then_body: tuple[Any, ...]
    else_body: tuple[Any, ...]


@dataclass(frozen=True)
class WhileStmt:
    cond: Any
    body: tuple[Any, ...]


@dataclass(frozen=True)
class ReturnStmt:
    value: Any | None


class Parser:
    def __init__(self, src: str) -> None:
        self.tokens = tokenize(src)
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def match(self, kind: str, val: str | None = None) -> tuple[str, str] | None:
        tok = self.peek()
        if tok is None or tok[0] != kind or (val is not None and tok[1] != val):
            return None
        self.i += 1
        return tok

    def expect(self, kind: str, val: str | None = None) -> tuple[str, str]:
        tok = self.match(kind, val)
        if tok is None:
            raise ScriptSyntaxError(f"Expected {kind} {val or ''}, got {self.peek()!r}")
        return tok

    def parse_program(self) -> tuple[Any, ...]:
        stmts = []
        while self.peek() is not None:
            stmts.append(self.parse_stmt())
        return tuple(stmts)

    def parse_block(self) -> tuple[Any, ...]:
        self.expect("SYM", "{")
        stmts = []
        while not self.match("SYM", "}"):
            if self.peek() is None:
                raise ScriptSyntaxError("Unterminated block")
            stmts.append(self.parse_stmt())
        return tuple(stmts)

    def parse_stmt(self) -> Any:
        if self.match("KW", "let"):
            name = self.expect("ID")[1]
            self.expect("SYM", "=")
            val = self.parse_expr()
            self.expect("SYM", ";")
            return LetStmt(name, val)
        if self.match("KW", "if"):
            self.expect("SYM", "(")
            cond = self.parse_expr()
            self.expect("SYM", ")")
            then_b = self.parse_block()
            else_b: tuple[Any, ...] = ()
            if self.match("KW", "else"):
                else_b = self.parse_block()
            return IfStmt(cond, then_b, else_b)
        if self.match("KW", "while"):
            self.expect("SYM", "(")
            cond = self.parse_expr()
            self.expect("SYM", ")")
            return WhileStmt(cond, self.parse_block())
        if self.match("KW", "return"):
            val = None if self.match("SYM", ";") else self.parse_expr()
            if val is not None:
                self.expect("SYM", ";")
            return ReturnStmt(val)
        if self.peek() == ("KW", "fn") and self.i + 1 < len(self.tokens) and self.tokens[self.i + 1][0] == "ID":
            self.i += 1
            name = self.expect("ID")[1]
            params = self._parse_params()
            body = self.parse_block()
            return LetStmt(name, FnExpr(params=params, body=body, name=name))
        expr = self.parse_expr()
        self.expect("SYM", ";")
        return ExprStmt(expr)

    def _parse_params(self) -> tuple[str, ...]:
        self.expect("SYM", "(")
        params: list[str] = []
        if not self.match("SYM", ")"):
            params.append(self.expect("ID")[1])
            while self.match("SYM", ","):
                params.append(self.expect("ID")[1])
            self.expect("SYM", ")")
        return tuple(params)

    def parse_expr(self) -> Any:
        return self._parse_assign()

    def _parse_assign(self) -> Any:
        expr = self._parse_or()
        if self.match("SYM", "="):
            if not isinstance(expr, VarExpr):
                raise ScriptSyntaxError("Invalid assignment target")
            return AssignExpr(expr.name, self._parse_assign())
        return expr

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self.match("KW", "or"):
            node = BinaryExpr("or", node, self._parse_and())
        return node

    def _parse_and(self) -> Any:
        node = self._parse_eq()
        while self.match("KW", "and"):
            node = BinaryExpr("and", node, self._parse_eq())
        return node

    def _parse_eq(self) -> Any:
        node = self._parse_cmp()
        while (t := self.peek()) and t[0] == "SYM" and t[1] in ("==", "!="):
            self.i += 1
            node = BinaryExpr(t[1], node, self._parse_cmp())
        return node

    def _parse_cmp(self) -> Any:
        node = self._parse_add()
        while (t := self.peek()) and t[0] == "SYM" and t[1] in ("<", "<=", ">", ">="):
            self.i += 1
            node = BinaryExpr(t[1], node, self._parse_add())
        return node

    def _parse_add(self) -> Any:
        node = self._parse_mul()
        while (t := self.peek()) and t[0] == "SYM" and t[1] in ("+", "-"):
            self.i += 1
            node = BinaryExpr(t[1], node, self._parse_mul())
        return node

    def _parse_mul(self) -> Any:
        node = self._parse_unary()
        while (t := self.peek()) and t[0] == "SYM" and t[1] in ("*", "/"):
            self.i += 1
            node = BinaryExpr(t[1], node, self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        if (t := self.peek()) and t[0] == "SYM" and t[1] in ("-", "!"):
            self.i += 1
            return UnaryExpr(t[1], self._parse_unary())
        return self._parse_call()

    def _parse_call(self) -> Any:
        node = self._parse_primary()
        while self.match("SYM", "("):
            args: list[Any] = []
            if not self.match("SYM", ")"):
                args.append(self.parse_expr())
                while self.match("SYM", ","):
                    args.append(self.parse_expr())
                self.expect("SYM", ")")
            node = CallExpr(node, tuple(args))
        return node

    def _parse_primary(self) -> Any:
        if t := self.match("NUM"):
            return LiteralExpr(float(t[1]) if "." in t[1] else int(t[1]))
        if t := self.match("STR"):
            return LiteralExpr(t[1])
        if self.match("KW", "true"):
            return LiteralExpr(True)
        if self.match("KW", "false"):
            return LiteralExpr(False)
        if self.match("KW", "null"):
            return LiteralExpr(None)
        if self.match("KW", "fn"):
            params = self._parse_params()
            body = self.parse_block()
            return FnExpr(params=params, body=body, name=None)
        if t := self.match("ID"):
            return VarExpr(t[1])
        if self.match("SYM", "("):
            inner = self.parse_expr()
            self.expect("SYM", ")")
            return inner
        raise ScriptSyntaxError(f"Unexpected token: {self.peek()!r}")
"""

_LANG_EVAL_REF = """\"\"\"Lexically scoped interpreter with shared mutable upvalues and short-circuit logic.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lang.errors import ScriptRuntimeError
from lang.parser import (
    AssignExpr,
    BinaryExpr,
    CallExpr,
    ExprStmt,
    FnExpr,
    IfStmt,
    LetStmt,
    LiteralExpr,
    Parser,
    ReturnStmt,
    UnaryExpr,
    VarExpr,
    WhileStmt,
)


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class Env:
    def __init__(self, parent: Env | None = None) -> None:
        self.parent = parent
        self.values: dict[str, Any] = {}

    def define(self, name: str, val: Any) -> None:
        self.values[name] = val

    def get(self, name: str) -> Any:
        if name in self.values:
            return self.values[name]
        if self.parent is not None:
            return self.parent.get(name)
        raise ScriptRuntimeError(f"Undefined variable: {name}")

    def assign(self, name: str, val: Any) -> Any:
        if name in self.values:
            self.values[name] = val
            return val
        if self.parent is not None:
            return self.parent.assign(name, val)
        raise ScriptRuntimeError(f"Assignment to undeclared variable: {name}")


@dataclass
class Closure:
    params: tuple[str, ...]
    body: tuple[Any, ...]
    env: Env
    name: str | None = None


def _truthy(val: Any) -> bool:
    return bool(val)


def evaluate_script(src: str) -> Any:
    stmts = Parser(src).parse_program()
    root_env = Env()
    last: Any = None
    try:
        for stmt in stmts:
            last = _exec_stmt(stmt, root_env)
    except _ReturnSignal as sig:
        return sig.value
    return last


def _exec_block(stmts: tuple[Any, ...], env: Env) -> Any:
    last: Any = None
    for s in stmts:
        last = _exec_stmt(s, env)
    return last


def _exec_stmt(stmt: Any, env: Env) -> Any:
    if isinstance(stmt, LetStmt):
        val = _eval_expr(stmt.value, env)
        env.define(stmt.name, val)
        return val
    if isinstance(stmt, ExprStmt):
        return _eval_expr(stmt.expr, env)
    if isinstance(stmt, IfStmt):
        branch = stmt.then_body if _truthy(_eval_expr(stmt.cond, env)) else stmt.else_body
        return _exec_block(branch, Env(parent=env)) if branch else None
    if isinstance(stmt, WhileStmt):
        last: Any = None
        while _truthy(_eval_expr(stmt.cond, env)):
            last = _exec_block(stmt.body, Env(parent=env))
        return last
    if isinstance(stmt, ReturnStmt):
        val = None if stmt.value is None else _eval_expr(stmt.value, env)
        raise _ReturnSignal(val)
    raise ScriptRuntimeError(f"Unknown statement: {stmt!r}")


def _eval_expr(expr: Any, env: Env) -> Any:
    if isinstance(expr, LiteralExpr):
        return expr.value
    if isinstance(expr, VarExpr):
        return env.get(expr.name)
    if isinstance(expr, AssignExpr):
        val = _eval_expr(expr.value, env)
        return env.assign(expr.name, val)
    if isinstance(expr, FnExpr):
        return Closure(params=expr.params, body=expr.body, env=env, name=expr.name)
    if isinstance(expr, UnaryExpr):
        val = _eval_expr(expr.operand, env)
        if expr.op == "!":
            return not _truthy(val)
        return -val
    if isinstance(expr, BinaryExpr):
        if expr.op == "and":
            lv = _eval_expr(expr.left, env)
            return lv if not _truthy(lv) else _eval_expr(expr.right, env)
        if expr.op == "or":
            lv = _eval_expr(expr.left, env)
            return lv if _truthy(lv) else _eval_expr(expr.right, env)
        lv = _eval_expr(expr.left, env)
        rv = _eval_expr(expr.right, env)
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "/":
            if rv == 0:
                raise ScriptRuntimeError("Division by zero")
            return lv / rv
        if expr.op == "==":
            return type(lv) is type(rv) and lv == rv if isinstance(lv, bool) or isinstance(rv, bool) else lv == rv
        if expr.op == "!=":
            return not (type(lv) is type(rv) and lv == rv if isinstance(lv, bool) or isinstance(rv, bool) else lv == rv)
        if expr.op == "<":
            return lv < rv
        if expr.op == "<=":
            return lv <= rv
        if expr.op == ">":
            return lv > rv
        if expr.op == ">=":
            return lv >= rv
    if isinstance(expr, CallExpr):
        callee = _eval_expr(expr.callee, env)
        if not isinstance(callee, Closure):
            raise ScriptRuntimeError(f"Object is not callable: {callee!r}")
        arg_vals = [_eval_expr(a, env) for a in expr.args]
        if len(arg_vals) != len(callee.params):
            raise ScriptRuntimeError(
                f"Expected {len(callee.params)} arguments, got {len(arg_vals)}"
            )
        call_env = Env(parent=callee.env)
        for p, v in zip(callee.params, arg_vals):
            call_env.define(p, v)
        try:
            _exec_block(callee.body, call_env)
        except _ReturnSignal as sig:
            return sig.value
        return None
    raise ScriptRuntimeError(f"Unknown expr: {expr!r}")
"""

LANG_TASK = FrontierTask(
    name="closure-vm-compiler-18",
    category="compiler-closures-vm",
    goal=(
        "Fix runtime scoping, closure capture, mutation, and logical expression "
        "evaluation in lang/ so nested closures, shared state, recursive functions, "
        "shadowing, and guarded conditions execute reliably via script_runner."
    ),
    invariants=[
        "Functions and blocks must obey lexical scoping with proper closure capture and ScriptRuntimeError on invalid assignments",
        "Logical operators must short-circuit and recursion must preserve caller frame bindings",
    ],
    public_files={
        "lang/__init__.py": "",
        "services/__init__.py": "",
        "utils/__init__.py": "",
        "tests/__init__.py": "",
        "lang/errors.py": _LANG_ERRORS_REF,
        "lang/lexer.py": _LANG_LEXER_REF,
        "lang/parser.py": _LANG_PARSER_REF,
        "lang/evaluator.py": (
            '"""Script interpreter."""\n\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n"
            "from typing import Any\n\n"
            "from lang.errors import ScriptRuntimeError\n"
            "from lang.parser import (\n"
            "    AssignExpr, BinaryExpr, CallExpr, ExprStmt, FnExpr,\n"
            "    IfStmt, LetStmt, LiteralExpr, Parser, ReturnStmt, UnaryExpr, VarExpr, WhileStmt,\n"
            ")\n\n\n"
            "@dataclass\n"
            "class _Function:\n"
            "    params: tuple[str, ...]\n"
            "    body: tuple[Any, ...]\n\n\n"
            "def evaluate_script(src: str) -> Any:\n"
            "    stmts = Parser(src).parse_program()\n"
            "    globals_env: dict[str, Any] = {}\n"
            "    last: Any = None\n"
            "    for s in stmts:\n"
            "        last = _exec_stmt(s, globals_env)\n"
            "    return last\n\n\n"
            "def _exec_stmt(stmt: Any, env: dict[str, Any]) -> Any:\n"
            "    if isinstance(stmt, LetStmt):\n"
            "        env[stmt.name] = _eval_expr(stmt.value, env)\n"
            "        return env[stmt.name]\n"
            "    if isinstance(stmt, ExprStmt):\n"
            "        return _eval_expr(stmt.expr, env)\n"
            "    if isinstance(stmt, IfStmt):\n"
            "        branch = stmt.then_body if _eval_expr(stmt.cond, env) else stmt.else_body\n"
            "        res = None\n"
            "        for s in branch:\n"
            "            res = _exec_stmt(s, env)\n"
            "        return res\n"
            "    if isinstance(stmt, WhileStmt):\n"
            "        res = None\n"
            "        while _eval_expr(stmt.cond, env):\n"
            "            for s in stmt.body:\n"
            "                res = _exec_stmt(s, env)\n"
            "        return res\n"
            "    if isinstance(stmt, ReturnStmt):\n"
            "        return None if stmt.value is None else _eval_expr(stmt.value, env)\n"
            "    raise ScriptRuntimeError(f'Unknown stmt: {stmt!r}')\n\n\n"
            "def _eval_expr(expr: Any, env: dict[str, Any]) -> Any:\n"
            "    if isinstance(expr, LiteralExpr):\n"
            "        return expr.value\n"
            "    if isinstance(expr, VarExpr):\n"
            "        if expr.name not in env:\n"
            "            raise ScriptRuntimeError(f'Undefined {expr.name}')\n"
            "        return env[expr.name]\n"
            "    if isinstance(expr, AssignExpr):\n"
            "        env[expr.name] = _eval_expr(expr.value, env)\n"
            "        return env[expr.name]\n"
            "    if isinstance(expr, FnExpr):\n"
            "        return _Function(expr.params, expr.body)\n"
            "    if isinstance(expr, UnaryExpr):\n"
            "        v = _eval_expr(expr.operand, env)\n"
            "        return (not v) if expr.op == '!' else -v\n"
            "    if isinstance(expr, BinaryExpr):\n"
            "        lv = _eval_expr(expr.left, env)\n"
            "        rv = _eval_expr(expr.right, env)\n"
            "        if expr.op == 'and': return bool(lv and rv)\n"
            "        if expr.op == 'or': return bool(lv or rv)\n"
            "        if expr.op == '+': return lv + rv\n"
            "        if expr.op == '-': return lv - rv\n"
            "        if expr.op == '*': return lv * rv\n"
            "        if expr.op == '/': return lv / rv\n"
            "        if expr.op == '==': return lv == rv\n"
            "        if expr.op == '!=': return lv != rv\n"
            "        if expr.op == '<': return lv < rv\n"
            "        if expr.op == '<=': return lv <= rv\n"
            "        if expr.op == '>': return lv > rv\n"
            "        return lv >= rv\n"
            "    if isinstance(expr, CallExpr):\n"
            "        fn = _eval_expr(expr.callee, env)\n"
            "        args = [_eval_expr(a, env) for a in expr.args]\n"
            "        for p, v in zip(fn.params, args):\n"
            "            env[p] = v\n"
            "        res = None\n"
            "        for s in fn.body:\n"
            "            res = _exec_stmt(s, env)\n"
            "        return res\n"
            "    raise ScriptRuntimeError(f'Unknown expr: {expr!r}')\n"
        ),
        "services/script_runner.py": (
            "from __future__ import annotations\n\n"
            "from typing import Any\n\n"
            "from lang.evaluator import evaluate_script\n\n\n"
            "def run_script(code: str) -> Any:\n"
            "    return evaluate_script(code)\n"
        ),
        # 9 decoys
        "utils/ast_fmt.py": "def fmt_node(name: str) -> str:\n    return f'<{name}>'\n",
        "utils/source_map.py": "def line_count(src: str) -> int:\n    return len(src.splitlines())\n",
        "utils/const_pool.py": "def pool_size(xs: list) -> int:\n    return len(xs)\n",
        "services/sandbox_policy.py": "def max_steps() -> int:\n    return 10000\n",
        "services/module_loader.py": "def resolve_mod(name: str) -> str:\n    return f'{name}.mini'\n",
        "services/profiler_stub.py": "def sample_ticks() -> int:\n    return 1\n",
        "services/lint_stub.py": "def check_tabs(s: str) -> bool:\n    return '\\t' not in s\n",
        "services/bytecode_info.py": "def version_tag() -> str:\n    return 'vm-1'\n",
        "services/repl_banner.py": "def banner() -> str:\n    return 'MiniLang 1.0'\n",
        "tests/test_lang_smoke.py": (
            "import unittest\n"
            "from services.script_runner import run_script\n\n\n"
            "class TestLangSmoke(unittest.TestCase):\n"
            "    def test_arithmetic_if_and_top_level_fn(self) -> None:\n"
            "        code = '''\n"
            "        let x = 10;\n"
            "        fn add(a, b) {\n"
            "            if (a > 0) {\n"
            "                return a + b;\n"
            "            }\n"
            "            return b;\n"
            "        }\n"
            "        add(x, 5);\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 15)\n"
            "        early_ret = '''\n"
            "        fn pick(flag) {\n"
            "            if (flag) { return 42; }\n"
            "            return 99;\n"
            "        }\n"
            "        pick(true);\n"
            "        '''\n"
            "        self.assertEqual(run_script(early_ret), 42)\n"
        ),
    },
    hidden_test_files={
        "hidden_tests/test_hidden_lang.py": (
            "import unittest\n"
            "from lang.errors import ScriptRuntimeError\n"
            "from services.script_runner import run_script\n\n\n"
            "class TestHiddenLang(unittest.TestCase):\n"
            "    def test_independent_nested_closures(self) -> None:\n"
            "        code = '''\n"
            "        fn make_adder(base) {\n"
            "            return fn(delta) { return base + delta; };\n"
            "        }\n"
            "        let add3 = make_adder(3);\n"
            "        let add10 = make_adder(10);\n"
            "        add3(4) + add10(4);\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 21)\n\n"
            "    def test_shared_mutable_upvalue_cells_across_closures(self) -> None:\n"
            "        code = '''\n"
            "        let inc = null;\n"
            "        let get_val = null;\n"
            "        fn init() {\n"
            "            let count = 0;\n"
            "            inc = fn(step) { count = count + step; return count; };\n"
            "            get_val = fn() { return count; };\n"
            "        }\n"
            "        init();\n"
            "        inc(2);\n"
            "        inc(5);\n"
            "        get_val();\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 7)\n\n"
            "    def test_lexical_shadowing_mutation_and_undeclared_error(self) -> None:\n"
            "        code = '''\n"
            "        let x = 1;\n"
            "        fn test_shadow() {\n"
            "            let x = 100;\n"
            "            return x;\n"
            "        }\n"
            "        let inner = test_shadow();\n"
            "        let after_shadow = x;\n"
            "        if (true) {\n"
            "            let x = 999;\n"
            "        }\n"
            "        let after_block_shadow = x;\n"
            "        fn mutate_outer() {\n"
            "            x = x + 41;\n"
            "        }\n"
            "        mutate_outer();\n"
            "        inner * 10000 + after_shadow * 1000 + after_block_shadow * 100 + x;\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 1001142)\n"
            "        with self.assertRaises(ScriptRuntimeError):\n"
            "            run_script('missing_var = 5;')\n\n"
            "    def test_recursion_and_call_frame_isolation(self) -> None:\n"
            "        code = '''\n"
            "        fn fib(n) {\n"
            "            if (n <= 1) { return n; }\n"
            "            let a = fib(n - 1);\n"
            "            let b = fib(n - 2);\n"
            "            return a + b;\n"
            "        }\n"
            "        fn fact(k) {\n"
            "            let acc = 1;\n"
            "            let i = 1;\n"
            "            while (i <= k) {\n"
            "                acc = acc * i;\n"
            "                i = i + 1;\n"
            "            }\n"
            "            return acc;\n"
            "        }\n"
            "        fib(8) + fact(5);\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 141)\n\n"
            "    def test_short_circuit_and_or_with_side_effects(self) -> None:\n"
            "        code = '''\n"
            "        let calls = 0;\n"
            "        fn boom() {\n"
            "            calls = calls + 1;\n"
            "            return 1 / 0;\n"
            "        }\n"
            "        let r1 = false and boom();\n"
            "        let r2 = true or boom();\n"
            "        let r3 = true and (1 < 2);\n"
            "        let out = 999;\n"
            "        if (!r1 and r2 and r3) {\n"
            "            out = calls;\n"
            "        }\n"
            "        out;\n"
            "        '''\n"
            "        self.assertEqual(run_script(code), 0)\n"
        ),
    },
    reference_solution={
        "lang/evaluator.py": _LANG_EVAL_REF,
    },
)


FRONTIER_ULTRA_TASKS: list[FrontierTask] = [
    RX_TASK,
    SQL_TASK,
    CRDT_TASK,
    WAL_TASK,
    LANG_TASK,
]
