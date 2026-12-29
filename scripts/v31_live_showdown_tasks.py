"""12 brand-new unseen 3-file repositories for the V3.1 live multi-model non-saturated showdown.

Strict zero-leakage: 0% overlap with any training corpus, S1-S6 benchmarks, or prior V3.0e/f tasks.
Every task includes:
  - `starter_files` (3 files; MUST fail `hidden_check` / `feature_js`)
  - `reference_files` (3 files; MUST pass `hidden_check` / `feature_js` & Edge CDP layout checks)
  - deterministic grader (`hidden_check` for Python stdlib; `feature_js` for HTML/CSS/JS via Edge CDP).
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# 6 Hard Unseen Multi-File Python Backend Repos (3 files each, pure stdlib)
# ---------------------------------------------------------------------------

PYTHON_TASKS: list[dict[str, Any]] = [
    {
        "id": "V31_PY_CRON_SCHED",
        "kind": "py",
        "file_order": ["parser.py", "matcher.py", "scheduler.py"],
        "prompt": (
            "Implement a 5-field cron scheduler across `parser.py`, `matcher.py`, and `scheduler.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `parser.py`: `parse_cron(expr: str) -> dict` parses exactly 5 whitespace-separated fields "
            "`minute hour dom month dow` (ranges: minute 0-59, hour 0-23, dom 1-31, month 1-12, dow 0-6 where 0=Sunday and 7 maps to 0). "
            "Support `*`, single ints, comma lists `a,b`, inclusive ranges `a-b`, and steps `*/s`, `a-b/s`, `a/s` (where `a/s` means from `a` to field max by step `s`). "
            "Raise `ValueError` on bad field count, step<=0, out-of-bounds value, or reversed range `a>b`. "
            "Return `{'minute': frozenset[int], 'hour': frozenset[int], 'dom': frozenset[int], 'month': frozenset[int], 'dow': frozenset[int], 'dom_wild': bool, 'dow_wild': bool}`.\n"
            "2. `matcher.py`: `matches(dt: datetime, spec: dict) -> bool`. Note Python `dt.weekday()` has Mon=0..Sun=6, so cron dow is `(dt.weekday() + 1) % 7`. "
            "Enforce POSIX cron semantics: when BOTH `dom_wild` and `dow_wild` are False (both restricted), match if `dom matches OR dow matches`; "
            "otherwise match if `dom matches AND dow matches`.\n"
            "3. `scheduler.py`: `next_n(expr: str, start: datetime, n: int) -> list[datetime]` returns the first `n` datetimes strictly AFTER `start` "
            "(truncated to minute resolution with `second=0, microsecond=0`) matching `expr`, handling leap-year Feb 29 and year rollovers efficiently (skip non-matching months/days/hours instead of stepping minute-by-minute forever). "
            "Return `[]` if `n == 0`, raise `ValueError` if `n < 0` or if no match exists within 10 years (e.g. Feb 30).\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "parser.py": '''def parse_cron(expr: str) -> dict:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    raise NotImplementedError("TODO: implement cron field parsing")
''',
            "matcher.py": '''from datetime import datetime


def matches(dt: datetime, spec: dict) -> bool:
    return False
''',
            "scheduler.py": '''from datetime import datetime
from parser import parse_cron
from matcher import matches


def next_n(expr: str, start: datetime, n: int) -> list[datetime]:
    spec = parse_cron(expr)
    _ = matches(start, spec)
    return []
''',
        },
        "reference_files": {
            "parser.py": '''_FIELDS = [
    ("minute", 0, 59, False),
    ("hour", 0, 23, False),
    ("dom", 1, 31, False),
    ("month", 1, 12, False),
    ("dow", 0, 7, True),
]


def _parse_int(tok: str, lo: int, hi: int, is_dow: bool) -> int:
    try:
        v = int(tok)
    except ValueError as exc:
        raise ValueError(f"invalid int: {tok}") from exc
    if v < lo or v > hi:
        raise ValueError(f"value out of bounds: {v} not in [{lo}, {hi}]")
    if is_dow and v == 7:
        return 0
    return v


def _parse_field(raw: str, lo: int, hi: int, is_dow: bool) -> tuple[frozenset[int], bool]:
    if not raw:
        raise ValueError("empty cron field")
    is_wild = raw == "*"
    vals: set[int] = set()
    max_norm = 6 if is_dow else hi
    for part in raw.split(","):
        if not part:
            raise ValueError(f"empty list element in {raw}")
        if "/" in part:
            pieces = part.split("/")
            if len(pieces) != 2 or not pieces[1]:
                raise ValueError(f"bad step syntax: {part}")
            base, step_s = pieces
            try:
                step = int(step_s)
            except ValueError as exc:
                raise ValueError(f"invalid step: {step_s}") from exc
            if step <= 0:
                raise ValueError("step must be positive")
        else:
            base, step = part, 1

        if base == "*":
            r_lo, r_hi = lo, max_norm
        elif "-" in base:
            rp = base.split("-")
            if len(rp) != 2:
                raise ValueError(f"bad range syntax: {base}")
            a = _parse_int(rp[0], lo, hi, False)
            b = _parse_int(rp[1], lo, hi, False)
            if a > b:
                raise ValueError(f"reversed range: {a}-{b}")
            r_lo, r_hi = a, b
        else:
            a = _parse_int(base, lo, hi, False)
            r_lo = a
            r_hi = max_norm if "/" in part else a

        if "/" in part and base != "*" and "-" not in base and r_lo > r_hi:
            r_hi = max(r_lo, hi if is_dow else r_hi)
        for v in range(r_lo, r_hi + 1, step):
            vals.add(0 if (is_dow and v == 7) else v)
    return frozenset(vals), is_wild


def parse_cron(expr: str) -> dict:
    if not isinstance(expr, str):
        raise ValueError("expr must be a string")
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("cron expression must have exactly 5 fields")
    out: dict = {}
    for (name, lo, hi, is_dow), tok in zip(_FIELDS, parts):
        vs, wild = _parse_field(tok, lo, hi, is_dow)
        out[name] = vs
        if name == "dom":
            out["dom_wild"] = wild
        if name == "dow":
            out["dow_wild"] = wild
    return out
''',
            "matcher.py": '''from datetime import datetime


def matches(dt: datetime, spec: dict) -> bool:
    if dt.month not in spec["month"]:
        return False
    if dt.hour not in spec["hour"] or dt.minute not in spec["minute"]:
        return False
    dom_ok = dt.day in spec["dom"]
    cron_dow = (dt.weekday() + 1) % 7
    dow_ok = cron_dow in spec["dow"]
    if not spec["dom_wild"] and not spec["dow_wild"]:
        return dom_ok or dow_ok
    return dom_ok and dow_ok
''',
            "scheduler.py": '''import calendar
from datetime import datetime, timedelta
from parser import parse_cron
from matcher import matches


def _day_matches(year: int, month: int, day: int, spec: dict) -> bool:
    dom_ok = day in spec["dom"]
    cron_dow = (datetime(year, month, day).weekday() + 1) % 7
    dow_ok = cron_dow in spec["dow"]
    if not spec["dom_wild"] and not spec["dow_wild"]:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def next_n(expr: str, start: datetime, n: int) -> list[datetime]:
    if n < 0:
        raise ValueError("n must be >= 0")
    spec = parse_cron(expr)
    if n == 0:
        return []
    cur = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    end_year = cur.year + 10
    results: list[datetime] = []
    min_hour = min(spec["hour"])
    min_min = min(spec["minute"])
    while len(results) < n and cur.year <= end_year:
        if cur.month not in spec["month"]:
            if cur.month == 12:
                cur = datetime(cur.year + 1, 1, 1, min_hour, min_min)
            else:
                cur = datetime(cur.year, cur.month + 1, 1, min_hour, min_min)
            continue
        days_in_month = calendar.monthrange(cur.year, cur.month)[1]
        if cur.day > days_in_month or not _day_matches(cur.year, cur.month, cur.day, spec):
            nxt = cur + timedelta(days=1)
            cur = datetime(nxt.year, nxt.month, nxt.day, min_hour, min_min)
            continue
        if cur.hour not in spec["hour"]:
            higher = [h for h in spec["hour"] if h > cur.hour]
            if higher:
                cur = cur.replace(hour=min(higher), minute=min_min)
            else:
                nxt = cur + timedelta(days=1)
                cur = datetime(nxt.year, nxt.month, nxt.day, min_hour, min_min)
            continue
        if cur.minute not in spec["minute"]:
            higher_m = [m for m in spec["minute"] if m > cur.minute]
            if higher_m:
                cur = cur.replace(minute=min(higher_m))
            else:
                nxt = cur.replace(minute=min_min) + timedelta(hours=1)
                cur = nxt
            continue
        if matches(cur, spec):
            results.append(cur)
        cur = cur + timedelta(minutes=1)
    if len(results) < n:
        raise ValueError("no matching cron times found within 10 years")
    return results
''',
        },
        "hidden_check": '''
from datetime import datetime
from parser import parse_cron
from matcher import matches
from scheduler import next_n

# Validation errors
for bad in ("* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * * 13 *", "* * * * 8", "*/0 * * * *", "10-5 * * * *"):
    try:
        parse_cron(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}")
    except ValueError:
        pass

spec = parse_cron("*/15 9-17/4 1,15 * 1-5")
assert spec["minute"] == frozenset({0, 15, 30, 45})
assert spec["hour"] == frozenset({9, 13, 17})
assert spec["dom_wild"] is False and spec["dow_wild"] is False

# dow=7 maps to Sunday (0)
s_sun = parse_cron("0 8 * * 7")
assert s_sun["dow"] == frozenset({0})
assert matches(datetime(2026, 1, 4, 8, 0), s_sun)  # Sunday
assert not matches(datetime(2026, 1, 5, 8, 0), s_sun)  # Monday

# POSIX OR when both dom and dow restricted: 2026-01-01 is Thu (4), 2026-01-04 is Sun (0), 2026-01-11 is Sun (0)
s_or = parse_cron("30 6 1 * 0")
assert matches(datetime(2026, 1, 1, 6, 30), s_or)
assert matches(datetime(2026, 1, 4, 6, 30), s_or)
assert not matches(datetime(2026, 1, 2, 6, 30), s_or)

# Leap year Feb 29
ly = next_n("0 12 29 2 *", datetime(2025, 1, 1, 0, 0), 2)
assert ly == [datetime(2028, 2, 29, 12, 0), datetime(2032, 2, 29, 12, 0)], ly

# Year rollover & strict > start
yr = next_n("0 0 1 1 *", datetime(2025, 12, 31, 23, 59, 59), 2)
assert yr == [datetime(2026, 1, 1, 0, 0), datetime(2027, 1, 1, 0, 0)], yr
same = next_n("5 10 * * *", datetime(2026, 3, 1, 10, 5, 0), 1)
assert same == [datetime(2026, 3, 2, 10, 5)], same

# n==0 and n<0 and impossible date
assert next_n("* * * * *", datetime(2026, 1, 1, 0, 0), 0) == []
try:
    next_n("* * * * *", datetime(2026, 1, 1, 0, 0), -1)
    raise AssertionError("Expected ValueError for n<0")
except ValueError:
    pass
try:
    next_n("0 0 30 2 *", datetime(2026, 1, 1, 0, 0), 1)
    raise AssertionError("Expected ValueError for Feb 30")
except ValueError:
    pass
# a/s syntax
s_as = parse_cron("5/20 * * * *")
assert s_as["minute"] == frozenset({5, 25, 45})
''',
    },
    {
        "id": "V31_PY_LRU_TTL_TX",
        "kind": "py",
        "file_order": ["clock.py", "store.py", "tx_cache.py"],
        "prompt": (
            "Implement a transactional LRU cache with per-key TTL across `clock.py`, `store.py`, and `tx_cache.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `clock.py`: `FakeClock(start: float = 0.0)` with `now() -> float` and `advance(delta: float) -> float` (raise `ValueError` if `delta < 0`).\n"
            "2. `store.py`: `LRUTTLStore(capacity: int, clock)` using `OrderedDict` (raise `ValueError` if `capacity <= 0`).\n"
            "   - `get(key, default=None)`: purges expired entries first (`expire_at is not None and clock.now() >= expire_at`); if found, moves key to MRU and returns value, else `default`.\n"
            "   - `set(key, value, ttl: float | None = None)`: if `ttl is not None and ttl <= 0`, delete `key` if present and return (do not store). Otherwise purge expired entries first; update or insert as MRU with `expire_at = None if ttl is None else clock.now() + ttl`. Evict LRU ONLY if still over `capacity` after purging expired entries.\n"
            "   - `delete(key) -> bool`: purge expired first, delete key and return True if present else False.\n"
            "   - `keys_lru_to_mru() -> list`: purge expired first, return keys in LRU-to-MRU order.\n"
            "   - `snapshot() -> dict` and `restore(snap: dict) -> None`: deep-copy ordered `(key, value, expire_at)` entries preserving exact LRU order.\n"
            "3. `tx_cache.py`: `TransactionalLRUTTLCache(capacity: int, clock)` supporting `get`, `set`, `delete`, `keys_lru_to_mru`, plus nested transactions:\n"
            "   - `begin() -> int`: pushes a snapshot onto the transaction stack and returns the new depth (1-based).\n"
            "   - `commit() -> int`: pops the top snapshot (merging changes into the enclosing transaction or base store); raises `RuntimeError` if no active transaction; returns remaining depth.\n"
            "   - `rollback() -> int`: pops the top snapshot and restores exact prior values, `expire_at` timestamps, AND exact LRU order; raises `RuntimeError` if no active transaction; returns remaining depth.\n"
            "   - `depth() -> int`: current nesting depth.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "clock.py": '''class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, delta: float) -> float:
        self._t += float(delta)
        return self._t
''',
            "store.py": '''from collections import OrderedDict


class LRUTTLStore:
    def __init__(self, capacity: int, clock) -> None:
        self.capacity = capacity
        self.clock = clock
        self._data: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        return default

    def set(self, key, value, ttl: float | None = None) -> None:
        pass

    def delete(self, key) -> bool:
        return False

    def keys_lru_to_mru(self) -> list:
        return list(self._data.keys())

    def snapshot(self) -> dict:
        return {}

    def restore(self, snap: dict) -> None:
        pass
''',
            "tx_cache.py": '''from store import LRUTTLStore


class TransactionalLRUTTLCache:
    def __init__(self, capacity: int, clock) -> None:
        self._store = LRUTTLStore(capacity, clock)
        self._stack: list[dict] = []

    def get(self, key, default=None):
        return self._store.get(key, default)

    def set(self, key, value, ttl: float | None = None) -> None:
        self._store.set(key, value, ttl=ttl)

    def delete(self, key) -> bool:
        return self._store.delete(key)

    def keys_lru_to_mru(self) -> list:
        return self._store.keys_lru_to_mru()

    def begin(self) -> int:
        raise NotImplementedError

    def commit(self) -> int:
        raise NotImplementedError

    def rollback(self) -> int:
        raise NotImplementedError

    def depth(self) -> int:
        return len(self._stack)
''',
        },
        "reference_files": {
            "clock.py": '''class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, delta: float) -> float:
        d = float(delta)
        if d < 0:
            raise ValueError("delta must be >= 0")
        self._t += d
        return self._t
''',
            "store.py": '''from collections import OrderedDict
import copy


class LRUTTLStore:
    def __init__(self, capacity: int, clock) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = int(capacity)
        self.clock = clock
        self._data: OrderedDict = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock.now()
        dead = [k for k, (_, exp) in self._data.items() if exp is not None and now >= exp]
        for k in dead:
            del self._data[k]

    def get(self, key, default=None):
        self._purge_expired()
        if key not in self._data:
            return default
        val, exp = self._data[key]
        self._data.move_to_end(key, last=True)
        return val

    def set(self, key, value, ttl: float | None = None) -> None:
        self._purge_expired()
        if ttl is not None and ttl <= 0:
            self._data.pop(key, None)
            return
        exp = None if ttl is None else self.clock.now() + float(ttl)
        if key in self._data:
            self._data[key] = (copy.deepcopy(value), exp)
            self._data.move_to_end(key, last=True)
            return
        while len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = (copy.deepcopy(value), exp)

    def delete(self, key) -> bool:
        self._purge_expired()
        if key in self._data:
            del self._data[key]
            return True
        return False

    def keys_lru_to_mru(self) -> list:
        self._purge_expired()
        return list(self._data.keys())

    def snapshot(self) -> dict:
        return {
            "entries": [(k, copy.deepcopy(v), exp) for k, (v, exp) in self._data.items()]
        }

    def restore(self, snap: dict) -> None:
        self._data = OrderedDict()
        for k, v, exp in snap["entries"]:
            self._data[k] = (copy.deepcopy(v), exp)
''',
            "tx_cache.py": '''from store import LRUTTLStore


class TransactionalLRUTTLCache:
    def __init__(self, capacity: int, clock) -> None:
        self._store = LRUTTLStore(capacity, clock)
        self._stack: list[dict] = []

    def get(self, key, default=None):
        return self._store.get(key, default)

    def set(self, key, value, ttl: float | None = None) -> None:
        self._store.set(key, value, ttl=ttl)

    def delete(self, key) -> bool:
        return self._store.delete(key)

    def keys_lru_to_mru(self) -> list:
        return self._store.keys_lru_to_mru()

    def begin(self) -> int:
        self._stack.append(self._store.snapshot())
        return len(self._stack)

    def commit(self) -> int:
        if not self._stack:
            raise RuntimeError("no active transaction to commit")
        self._stack.pop()
        return len(self._stack)

    def rollback(self) -> int:
        if not self._stack:
            raise RuntimeError("no active transaction to rollback")
        snap = self._stack.pop()
        self._store.restore(snap)
        return len(self._stack)

    def depth(self) -> int:
        return len(self._stack)
''',
        },
        "hidden_check": '''
from clock import FakeClock
from tx_cache import TransactionalLRUTTLCache

clk = FakeClock(100.0)
try:
    clk.advance(-1)
    raise AssertionError("negative advance must raise")
except ValueError:
    pass
try:
    TransactionalLRUTTLCache(0, clk)
    raise AssertionError("capacity<=0 must raise")
except ValueError:
    pass

c = TransactionalLRUTTLCache(3, clk)
c.set("a", 1, ttl=5)
c.set("b", 2, ttl=50)
c.set("c", 3)
assert c.keys_lru_to_mru() == ["a", "b", "c"]
assert c.get("a") == 1
assert c.keys_lru_to_mru() == ["b", "c", "a"]

# Expired entry purged BEFORE eviction
clk.advance(5.0)
assert c.get("a") is None
c.set("d", 4)
assert c.keys_lru_to_mru() == ["b", "c", "d"]  # 'b' NOT evicted because 'a' expired

# Nested tx commit + outer rollback restores exact value, ttl, and LRU order
assert c.begin() == 1
c.set("b", 20, ttl=10)
c.get("c")  # changes LRU order to [d, b, c]
assert c.begin() == 2
c.set("e", 5)  # evicts d
assert c.delete("b") is True
assert c.keys_lru_to_mru() == ["c", "e"]
assert c.rollback() == 1
assert c.keys_lru_to_mru() == ["d", "b", "c"]
assert c.get("b") == 20
assert c.commit() == 0
assert c.depth() == 0

# Inner rollback + outer rollback
assert c.begin() == 1
assert c.get("d") == 4  # [c, b, d]
c.set("b", 200, ttl=0)  # ttl<=0 deletes b
assert c.get("b") is None
assert c.rollback() == 0
assert c.get("b") == 20
assert c.keys_lru_to_mru() == ["d", "c", "b"]

# Underflow errors
for fn in (c.commit, c.rollback):
    try:
        fn()
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
''',
    },
    {
        "id": "V31_PY_DAG_PLANNER",
        "kind": "py",
        "file_order": ["graph.py", "validator.py", "executor.py"],
        "prompt": (
            "Implement a deterministic build DAG planner across `graph.py`, `validator.py`, and `executor.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `graph.py`: `TaskNode(name: str, deps: tuple[str, ...], duration: int, enabled: bool = True)` (frozen dataclass) "
            "and `BuildGraph(nodes: list[TaskNode])` with `.node(name)` and `.names()`. Raise `ValueError` on duplicate node names, negative duration, or unknown dependency references.\n"
            "2. `validator.py`: `find_cycle(graph: BuildGraph) -> list[str] | None` returns a cycle list starting and ending with the repeated node (e.g. `['a','b','a']`) if a cycle exists (including self-loops `['a','a']`), else `None`. "
            "`topo_order(graph: BuildGraph) -> list[str]` returns the deterministic lexicographically smallest topological ordering using a min-heap (Kahn's algorithm); raises `ValueError` if a cycle exists.\n"
            "3. `executor.py`: `plan_schedule(graph: BuildGraph, max_workers: int = 2) -> dict`. Raise `ValueError` if `max_workers <= 0` or cycle exists.\n"
            "   - Skip propagation: any node with `enabled=False` OR that transitively depends on a skipped node is skipped (`skipped: sorted list[str]`).\n"
            "   - Non-skipped active nodes are simulated on a `max_workers` parallel scheduler: whenever worker slots are free and ready nodes exist (all deps finished), start the lexicographically smallest ready node. "
            "Return `{'order': topo_active_start_order, 'skipped': sorted_skipped, 'start_times': {name: int}, 'end_times': {name: int}, 'makespan': int, 'critical_path': int}` where `critical_path` is the infinite-worker longest dependency path duration among active nodes (0 if none).\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "graph.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class TaskNode:
    name: str
    deps: tuple[str, ...]
    duration: int
    enabled: bool = True


class BuildGraph:
    def __init__(self, nodes: list[TaskNode]) -> None:
        self._nodes = {n.name: n for n in nodes}

    def node(self, name: str) -> TaskNode:
        return self._nodes[name]

    def names(self) -> list[str]:
        return sorted(self._nodes.keys())
''',
            "validator.py": '''from graph import BuildGraph


def find_cycle(graph: BuildGraph) -> list[str] | None:
    return None


def topo_order(graph: BuildGraph) -> list[str]:
    return graph.names()
''',
            "executor.py": '''from graph import BuildGraph
from validator import find_cycle, topo_order


def plan_schedule(graph: BuildGraph, max_workers: int = 2) -> dict:
    _ = find_cycle(graph)
    _ = topo_order(graph)
    return {"order": [], "skipped": [], "start_times": {}, "end_times": {}, "makespan": 0, "critical_path": 0}
''',
        },
        "reference_files": {
            "graph.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class TaskNode:
    name: str
    deps: tuple[str, ...]
    duration: int
    enabled: bool = True


class BuildGraph:
    def __init__(self, nodes: list[TaskNode]) -> None:
        self._nodes: dict[str, TaskNode] = {}
        for n in nodes:
            if n.name in self._nodes:
                raise ValueError(f"duplicate node: {n.name}")
            if n.duration < 0:
                raise ValueError(f"negative duration for {n.name}")
            self._nodes[n.name] = n
        for n in nodes:
            for d in n.deps:
                if d not in self._nodes:
                    raise ValueError(f"unknown dependency {d} referenced by {n.name}")

    def node(self, name: str) -> TaskNode:
        return self._nodes[name]

    def names(self) -> list[str]:
        return sorted(self._nodes.keys())
''',
            "validator.py": '''import heapq
from graph import BuildGraph


def find_cycle(graph: BuildGraph) -> list[str] | None:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    pos: dict[str, int] = {}

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        pos[u] = len(stack)
        stack.append(u)
        for v in sorted(graph.node(u).deps):
            st = state.get(v, 0)
            if st == 1:
                # Reverse so cycle flows in dep -> dependent or valid cycle direction
                return [v] + list(reversed(stack[pos[v]:]))
            if st == 0:
                found = dfs(v)
                if found is not None:
                    return found
        stack.pop()
        pos.pop(u, None)
        state[u] = 2
        return None

    for name in graph.names():
        if state.get(name, 0) == 0:
            found = dfs(name)
            if found is not None:
                return found
    return None


def topo_order(graph: BuildGraph) -> list[str]:
    names = graph.names()
    indeg: dict[str, int] = {}
    children: dict[str, list[str]] = {n: [] for n in names}
    for n in names:
        deps = set(graph.node(n).deps)
        indeg[n] = len(deps)
        for d in deps:
            children[d].append(n)
    heap = [n for n in names if indeg[n] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for ch in children[u]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(heap, ch)
    if len(order) != len(names):
        raise ValueError(f"cycle detected: {find_cycle(graph)}")
    return order
''',
            "executor.py": '''import heapq
from graph import BuildGraph
from validator import topo_order


def plan_schedule(graph: BuildGraph, max_workers: int = 2) -> dict:
    if max_workers <= 0:
        raise ValueError("max_workers must be > 0")
    order_all = topo_order(graph)
    skipped_set: set[str] = set()
    for name in order_all:
        node = graph.node(name)
        if (not node.enabled) or any(d in skipped_set for d in node.deps):
            skipped_set.add(name)

    active = [n for n in order_all if n not in skipped_set]
    if not active:
        return {
            "order": [],
            "skipped": sorted(skipped_set),
            "start_times": {},
            "end_times": {},
            "makespan": 0,
            "critical_path": 0,
        }

    # Critical path (infinite workers)
    cp_end: dict[str, int] = {}
    for name in active:
        node = graph.node(name)
        base = max((cp_end[d] for d in node.deps), default=0)
        cp_end[name] = base + node.duration
    critical_path = max(cp_end.values(), default=0)

    # Parallel simulation with lexicographic tie-breaking
    indeg: dict[str, int] = {}
    children: dict[str, list[str]] = {n: [] for n in active}
    for n in active:
        deps = set(graph.node(n).deps)
        indeg[n] = len(deps)
        for d in deps:
            children[d].append(n)

    ready = [n for n in active if indeg[n] == 0]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []  # (end_time, name)
    start_times: dict[str, int] = {}
    end_times: dict[str, int] = {}
    run_order: list[str] = []
    now = 0

    while ready or running:
        while ready and len(running) < max_workers:
            u = heapq.heappop(ready)
            dur = graph.node(u).duration
            start_times[u] = now
            end_times[u] = now + dur
            run_order.append(u)
            if dur == 0:
                for ch in children[u]:
                    indeg[ch] -= 1
                    if indeg[ch] == 0:
                        heapq.heappush(ready, ch)
            else:
                heapq.heappush(running, (now + dur, u))
        if not running:
            continue
        next_t = running[0][0]
        now = next_t
        while running and running[0][0] == now:
            _, done = heapq.heappop(running)
            for ch in children[done]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    heapq.heappush(ready, ch)

    return {
        "order": run_order,
        "skipped": sorted(skipped_set),
        "start_times": start_times,
        "end_times": end_times,
        "makespan": max(end_times.values(), default=0),
        "critical_path": critical_path,
    }
''',
        },
        "hidden_check": '''
from graph import TaskNode, BuildGraph
from validator import find_cycle, topo_order
from executor import plan_schedule

# Validation
for bad_nodes in (
    [TaskNode("a", (), 1), TaskNode("a", (), 2)],
    [TaskNode("a", ("missing",), 1)],
    [TaskNode("a", (), -1)],
):
    try:
        BuildGraph(bad_nodes)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

# Self-loop & 3-cycle
g_self = BuildGraph([TaskNode("a", ("a",), 1)])
cyc = find_cycle(g_self)
assert cyc is not None and cyc[0] == cyc[-1] and "a" in cyc

g_cyc = BuildGraph([TaskNode("a", ("c",), 1), TaskNode("b", ("a",), 1), TaskNode("c", ("b",), 1)])
cyc2 = find_cycle(g_cyc)
assert cyc2 is not None and cyc2[0] == cyc2[-1] and set(cyc2) == {"a", "b", "c"}
try:
    topo_order(g_cyc)
    raise AssertionError("expected cycle ValueError")
except ValueError:
    pass

# Diamond + skip propagation + deterministic lex topo
g = BuildGraph([
    TaskNode("compile", (), 3),
    TaskNode("gen", (), 2),
    TaskNode("lint", ("gen",), 4),
    TaskNode("unit", ("compile", "gen"), 2),
    TaskNode("opt_flag", (), 1, enabled=False),
    TaskNode("deploy", ("opt_flag", "unit"), 5),
    TaskNode("package", ("lint", "unit"), 1),
])
assert find_cycle(g) is None
assert topo_order(g) == ["compile", "gen", "lint", "opt_flag", "unit", "deploy", "package"]
res = plan_schedule(g, max_workers=2)
assert res["skipped"] == ["deploy", "opt_flag"]
assert res["critical_path"] == 7  # gen(2)+lint(4)+package(1)
assert res["makespan"] == 7
assert res["order"] == ["compile", "gen", "lint", "unit", "package"], res["order"]
assert res["end_times"]["package"] == 7

# Single worker
res1 = plan_schedule(g, max_workers=1)
assert res1["makespan"] == 12
assert res1["critical_path"] == 7
''',
    },
    {
        "id": "V31_PY_DIFF_PATCH",
        "kind": "py",
        "file_order": ["hunk.py", "matcher.py", "applier.py"],
        "prompt": (
            "Implement a fuzzy unified-diff patch applier across `hunk.py`, `matcher.py`, and `applier.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `hunk.py`: `Hunk(old_start: int, old_count: int, new_start: int, new_count: int, lines: tuple[str, ...])` (frozen dataclass) "
            "and `parse_unified_diff(diff_text: str) -> list[Hunk]`. Handle `---`/`+++` headers, `@@ -old_start,old_count +new_start,new_count @@` (omitted `,count` defaults to 1), "
            "and keep `' '`, `'-'`, `'+'` prefixed lines. Ignore `\\ No newline at end of file`. Raise `ValueError` on malformed hunk header or mismatched old/new line counts.\n"
            "2. `matcher.py`: `find_hunk_position(doc_lines: list[str], hunk: Hunk, offset: int, max_fuzz: int = 3) -> int | None`. "
            "Build `expected_old` from `' '` and `'-'` lines (stripped of prefix). Check target 0-based index `t = hunk.old_start - 1 + offset` (clamp/special-case `old_start == 0` -> insert at 0 if `expected_old` is empty). "
            "Search outward `d = 0, 1, ..., max_fuzz` checking `t + d` and `t - d` (within bounds `[0, len(doc_lines) - len(expected_old)]`). Return matched 0-based index or `None`.\n"
            "3. `applier.py`: `apply_patch(source: str, diff_text: str, max_fuzz: int = 3) -> str`. Use `splitlines()` preserving trailing newline presence from `source` when non-empty. "
            "Apply hunks sequentially tracking cumulative line offset (`delta = len(new_lines) - len(old_lines)`). If ANY hunk fails to match, raise `ValueError` atomically (without partial mutation).\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "hunk.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


def parse_unified_diff(diff_text: str) -> list[Hunk]:
    return []
''',
            "matcher.py": '''from hunk import Hunk


def find_hunk_position(doc_lines: list[str], hunk: Hunk, offset: int, max_fuzz: int = 3) -> int | None:
    return None
''',
            "applier.py": '''from hunk import parse_unified_diff
from matcher import find_hunk_position


def apply_patch(source: str, diff_text: str, max_fuzz: int = 3) -> str:
    hunks = parse_unified_diff(diff_text)
    _ = find_hunk_position
    return source if not hunks else source
''',
        },
        "reference_files": {
            "hunk.py": '''from dataclasses import dataclass
import re

_HDR_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


def parse_unified_diff(diff_text: str) -> list[Hunk]:
    raw_lines = diff_text.splitlines()
    hunks: list[Hunk] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if ln.startswith("---") or ln.startswith("+++") or ln.startswith("diff ") or ln.startswith("index ") or not ln:
            i += 1
            continue
        if not ln.startswith("@@"):
            raise ValueError(f"unexpected line outside hunk: {ln!r}")
        m = _HDR_RE.match(ln)
        if not m:
            raise ValueError(f"malformed hunk header: {ln!r}")
        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_start = int(m.group(3))
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        i += 1
        body: list[str] = []
        o_seen = 0
        n_seen = 0
        while i < len(raw_lines):
            bl = raw_lines[i]
            if bl.startswith("@@"):
                break
            if bl.startswith("\\\\ No newline at end of file"):
                i += 1
                continue
            if bl.startswith(" "):
                body.append(bl)
                o_seen += 1
                n_seen += 1
            elif bl.startswith("-"):
                body.append(bl)
                o_seen += 1
            elif bl.startswith("+"):
                body.append(bl)
                n_seen += 1
            else:
                if o_seen == old_count and n_seen == new_count:
                    break
                raise ValueError(f"invalid hunk line: {bl!r}")
            i += 1
        if o_seen != old_count or n_seen != new_count:
            raise ValueError(f"hunk count mismatch: expected -{old_count}/+{new_count}, got -{o_seen}/+{n_seen}")
        hunks.append(Hunk(old_start, old_count, new_start, new_count, tuple(body)))
    return hunks
''',
            "matcher.py": '''from hunk import Hunk


def find_hunk_position(doc_lines: list[str], hunk: Hunk, offset: int, max_fuzz: int = 3) -> int | None:
    expected_old = [ln[1:] for ln in hunk.lines if ln.startswith((" ", "-"))]
    if not expected_old:
        if hunk.old_start == 0:
            return 0
        pos = max(0, min(len(doc_lines), hunk.old_start - 1 + offset))
        return pos
    n_old = len(expected_old)
    max_pos = len(doc_lines) - n_old
    if max_pos < 0:
        return None
    target = hunk.old_start - 1 + offset
    for d in range(max_fuzz + 1):
        cands = [target] if d == 0 else [target + d, target - d]
        for cand in cands:
            if 0 <= cand <= max_pos and doc_lines[cand:cand + n_old] == expected_old:
                return cand
    return None
''',
            "applier.py": '''from hunk import parse_unified_diff
from matcher import find_hunk_position


def apply_patch(source: str, diff_text: str, max_fuzz: int = 3) -> str:
    hunks = parse_unified_diff(diff_text)
    if not hunks:
        return source
    trailing_nl = source.endswith("\\n")
    work = source.splitlines()
    offset = 0
    for h in hunks:
        pos = find_hunk_position(work, h, offset, max_fuzz=max_fuzz)
        if pos is None:
            raise ValueError(f"failed to apply hunk at old_start={h.old_start}")
        old_len = sum(1 for ln in h.lines if ln.startswith((" ", "-")))
        new_lines = [ln[1:] for ln in h.lines if ln.startswith((" ", "+"))]
        work[pos:pos + old_len] = new_lines
        offset += len(new_lines) - old_len
    out = "\\n".join(work)
    if work and trailing_nl:
        out += "\\n"
    return out
''',
        },
        "hidden_check": '''
from hunk import parse_unified_diff
from applier import apply_patch

# Multi-hunk with offset + fuzz + EOF insert
src = "header\\na\\nb\\nc\\nd\\ne\\nf\\ng\\nh\\n"
diff = """--- a/x.txt
+++ b/x.txt
@@ -3,2 +3,4 @@
 b
+b1
+b2
 c
@@ -8,2 +10,3 @@
 g
 h
+i
"""
# Note: in src, 'b' is line 3 (after header,a), 'g' is line 8 -> exact!
out = apply_patch(src, diff)
assert out == "header\\na\\nb\\nb1\\nb2\\nc\\nd\\ne\\nf\\ng\\nh\\ni\\n", repr(out)

# Fuzzy shifted by +2 lines
src_shifted = "x1\\nx2\\n" + src
out_fuzz = apply_patch(src_shifted, diff, max_fuzz=3)
assert "b\\nb1\\nb2\\nc" in out_fuzz and out_fuzz.endswith("g\\nh\\ni\\n")

# Single-line shorthand @@ -1 +1 @@
out_short = apply_patch("old\\n", "@@ -1 +1 @@\\n-old\\n+new\\n")
assert out_short == "new\\n"

# BOF insert
out_bof = apply_patch("body\\n", "@@ -0,0 +1,1 @@\\n+top\\n")
assert out_bof == "top\\nbody\\n"

# Conflict fails atomically
try:
    apply_patch(src, "@@ -2,1 +2,2 @@\\n a\\n+ok\\n@@ -7,1 +8,1 @@\\n-NO_SUCH\\n+bad\\n")
    raise AssertionError("expected ValueError on conflict")
except ValueError:
    pass

# Malformed count mismatch
try:
    parse_unified_diff("@@ -1,2 +1,1 @@\\n a\\n")
    raise AssertionError("expected count mismatch ValueError")
except ValueError:
    pass
''',
    },
    {
        "id": "V31_PY_EXPR_EVAL",
        "kind": "py",
        "file_order": ["lexer.py", "parser.py", "evaluator.py"],
        "prompt": (
            "Implement an expression language across `lexer.py`, `parser.py`, and `evaluator.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `lexer.py`: `tokenize(expr: str) -> list[tuple[str, str]]` returning `(kind, value)` tokens. "
            "Support ints/floats (`NUM`), identifiers (`IDENT`), keywords (`let`, `in`, `true`, `false`), "
            "operators `+ - * / ** == != < <= > >= && || ! ? : =`, and parens `( )`. Raise `ValueError` on unknown characters.\n"
            "2. `parser.py`: `parse(tokens) -> tuple` recursive-descent AST supporting precedence (low to high):\n"
            "   - `let x = e1 in e2` (right-nested)\n"
            "   - ternary `cond ? a : b` (right-associative)\n"
            "   - logical `||`, then `&&`\n"
            "   - equality `==`, `!=`\n"
            "   - comparisons `< <= > >=` (chained: `1 < x <= 5` means `(1 < x) && (x <= 5)`)\n"
            "   - additive `+ -`\n"
            "   - multiplicative `* /`\n"
            "   - unary `-` and `!` (`-2**2` MUST parse as `-(2**2) == -4`, while `2**-3` MUST parse as `2**(-3) == 0.125`)\n"
            "   - right-associative power `**` (`2**3**2 == 512`)\n"
            "   - primary: number, bool, ident, `(expr)`.\n"
            "   Raise `ValueError` on syntax errors or trailing tokens.\n"
            "3. `evaluator.py`: `evaluate(expr: str, env: dict | None = None)`. Enforce short-circuiting for `&&`, `||`, and `cond ? a : b` "
            "(untaken branch MUST NOT evaluate, e.g. `false ? 1/0 : 42 == 42`), lexical scoping for `let` (must NOT mutate caller `env`), "
            "and chained comparison single-evaluation semantics. Raise `ZeroDivisionError` when executing division by zero, `NameError` for unknown vars.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "lexer.py": '''def tokenize(expr: str) -> list[tuple[str, str]]:
    return []
''',
            "parser.py": '''def parse(tokens: list[tuple[str, str]]):
    raise NotImplementedError
''',
            "evaluator.py": '''from lexer import tokenize
from parser import parse


def evaluate(expr: str, env: dict | None = None):
    ast = parse(tokenize(expr))
    _ = ast
    return 0
''',
        },
        "reference_files": {
            "lexer.py": '''import re

_TOKEN_SPEC = [
    ("WS", r"[ \\t\\r\\n]+"),
    ("NUM", r"\\d+(?:\\.\\d+)?"),
    ("OP2", r"\\*\\*|==|!=|<=|>=|&&|\\|\\|"),
    ("OP1", r"[+\\-*/<>!?:=()]"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("BAD", r"."),
]
_RE = re.compile("|".join(f"(?P<{k}>{p})" for k, p in _TOKEN_SPEC))
_KEYWORDS = {"let", "in", "true", "false"}


def tokenize(expr: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in _RE.finditer(expr):
        k = m.lastgroup
        v = m.group()
        if k == "WS":
            continue
        if k == "BAD":
            raise ValueError(f"unexpected character: {v!r}")
        if k == "IDENT" and v in _KEYWORDS:
            out.append(("KW", v))
        elif k in ("OP2", "OP1"):
            out.append(("OP", v))
        else:
            out.append((str(k), v))
    return out
''',
            "parser.py": '''class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.toks = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        self.pos += 1
        return tok

    def match(self, kind: str, val: str | None = None) -> bool:
        tok = self.peek()
        if tok is not None and tok[0] == kind and (val is None or tok[1] == val):
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, val: str) -> None:
        if not self.match(kind, val):
            raise ValueError(f"expected {val!r}, got {self.peek()!r}")

    def parse_let(self):
        if self.match("KW", "let"):
            kind, name = self.take()
            if kind != "IDENT":
                raise ValueError(f"expected identifier after let, got {(kind, name)}")
            self.expect("OP", "=")
            val_expr = self.parse_let()
            self.expect("KW", "in")
            body_expr = self.parse_let()
            return ("let", name, val_expr, body_expr)
        return self.parse_ternary()

    def parse_ternary(self):
        cond = self.parse_or()
        if self.match("OP", "?"):
            t_br = self.parse_let()
            self.expect("OP", ":")
            f_br = self.parse_let()
            return ("tern", cond, t_br, f_br)
        return cond

    def parse_or(self):
        node = self.parse_and()
        while self.match("OP", "||"):
            node = ("bin", "||", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_eq()
        while self.match("OP", "&&"):
            node = ("bin", "&&", node, self.parse_eq())
        return node

    def parse_eq(self):
        node = self.parse_cmp()
        while True:
            tok = self.peek()
            if tok and tok[0] == "OP" and tok[1] in ("==", "!="):
                self.pos += 1
                node = ("bin", tok[1], node, self.parse_cmp())
            else:
                break
        return node

    def parse_cmp(self):
        first = self.parse_add()
        ops: list[str] = []
        args = [first]
        while True:
            tok = self.peek()
            if tok and tok[0] == "OP" and tok[1] in ("<", "<=", ">", ">="):
                self.pos += 1
                ops.append(tok[1])
                args.append(self.parse_add())
            else:
                break
        if not ops:
            return first
        return ("cmp", ops, args)

    def parse_add(self):
        node = self.parse_mul()
        while True:
            tok = self.peek()
            if tok and tok[0] == "OP" and tok[1] in ("+", "-"):
                self.pos += 1
                node = ("bin", tok[1], node, self.parse_mul())
            else:
                break
        return node

    def parse_mul(self):
        node = self.parse_unary()
        while True:
            tok = self.peek()
            if tok and tok[0] == "OP" and tok[1] in ("*", "/"):
                self.pos += 1
                node = ("bin", tok[1], node, self.parse_unary())
            else:
                break
        return node

    def parse_unary(self):
        tok = self.peek()
        if tok and tok[0] == "OP" and tok[1] in ("-", "!"):
            self.pos += 1
            # In Python precedence, -2**2 == -(2**2), so unary wraps power
            return ("un", tok[1], self.parse_unary())
        return self.parse_pow()

    def parse_pow(self):
        base = self.parse_primary()
        if self.match("OP", "**"):
            # RHS of ** allows unary (so 2**-3 == 2**(-3))
            exp = self.parse_unary()
            return ("bin", "**", base, exp)
        return base

    def parse_primary(self):
        tok = self.take()
        if tok[0] == "NUM":
            v = float(tok[1]) if "." in tok[1] else int(tok[1])
            return ("lit", v)
        if tok == ("KW", "true"):
            return ("lit", True)
        if tok == ("KW", "false"):
            return ("lit", False)
        if tok[0] == "IDENT":
            return ("var", tok[1])
        if tok == ("OP", "("):
            node = self.parse_let()
            self.expect("OP", ")")
            return node
        raise ValueError(f"unexpected token: {tok!r}")


def parse(tokens: list[tuple[str, str]]):
    if not tokens:
        raise ValueError("empty expression")
    p = _Parser(tokens)
    node = p.parse_let()
    if p.peek() is not None:
        raise ValueError(f"unexpected trailing token: {p.peek()!r}")
    return node
''',
            "evaluator.py": '''from lexer import tokenize
from parser import parse


def _eval_node(node, env: dict):
    tag = node[0]
    if tag == "lit":
        return node[1]
    if tag == "var":
        name = node[1]
        if name not in env:
            raise NameError(f"undefined variable: {name}")
        return env[name]
    if tag == "un":
        op, sub = node[1], _eval_node(node[2], env)
        return -sub if op == "-" else (not sub)
    if tag == "let":
        _, name, val_e, body_e = node
        val = _eval_node(val_e, env)
        inner = dict(env)
        inner[name] = val
        return _eval_node(body_e, inner)
    if tag == "tern":
        _, cond, t_br, f_br = node
        return _eval_node(t_br, env) if _eval_node(cond, env) else _eval_node(f_br, env)
    if tag == "cmp":
        _, ops, args = node
        left = _eval_node(args[0], env)
        for op, right_node in zip(ops, args[1:]):
            right = _eval_node(right_node, env)
            ok = (
                (left < right) if op == "<" else
                (left <= right) if op == "<=" else
                (left > right) if op == ">" else
                (left >= right)
            )
            if not ok:
                return False
            left = right
        return True
    if tag == "bin":
        op = node[1]
        if op == "&&":
            return bool(_eval_node(node[2], env)) and bool(_eval_node(node[3], env))
        if op == "||":
            return bool(_eval_node(node[2], env)) or bool(_eval_node(node[3], env))
        a = _eval_node(node[2], env)
        b = _eval_node(node[3], env)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
        if op == "**":
            return a ** b
        if op == "==":
            return a == b
        if op == "!=":
            return a != b
    raise ValueError(f"unknown node: {node!r}")


def evaluate(expr: str, env: dict | None = None):
    ast = parse(tokenize(expr))
    return _eval_node(ast, dict(env) if env is not None else {})
''',
        },
        "hidden_check": '''
from evaluator import evaluate

assert evaluate("-2**2") == -4
assert evaluate("2**-3") == 0.125
assert evaluate("2**3**2") == 512
assert evaluate("(-2)**2") == 4
assert evaluate("false ? 1/0 : 42") == 42
assert evaluate("true ? 7 : 1/0") == 7
assert evaluate("false && (1/0 == 0)") is False
assert evaluate("true || (1/0 == 0)") is True
assert evaluate("1 < x <= 5", {"x": 3}) is True
assert evaluate("1 < x <= 5", {"x": 6}) is False
assert evaluate("1 < 0 <= 1/0") is False  # short-circuit chained cmp

env = {"x": 10}
assert evaluate("let x = 3 in (let y = x * 2 in x + y) + x", env) == 12
assert env == {"x": 10}  # caller env untouched

for bad in ("1 +", "2 @ 3", "(1 + 2", "1 2"):
    try:
        evaluate(bad)
        raise AssertionError(f"expected ValueError for {bad!r}")
    except ValueError:
        pass
try:
    evaluate("1 / 0")
    raise AssertionError("expected ZeroDivisionError")
except ZeroDivisionError:
    pass
try:
    evaluate("nope + 1")
    raise AssertionError("expected NameError")
except NameError:
    pass
''',
    },
    {
        "id": "V31_PY_RATE_QUOTA",
        "kind": "py",
        "file_order": ["bucket.py", "policy.py", "gateway.py"],
        "prompt": (
            "Implement a multi-tenant hierarchical token-bucket rate limiter across `bucket.py`, `policy.py`, and `gateway.py` (pure Python stdlib).\n"
            "Requirements:\n"
            "1. `bucket.py`: `TokenBucket(capacity: float, refill_per_sec: float, now: float = 0.0)`. "
            "Raise `ValueError` if `capacity <= 0` or `refill_per_sec < 0`. "
            "`refill(now: float) -> None` raises `ValueError` if `now < self.last_ts` (monotonic guard). "
            "`can_consume(cost: float, now: float) -> tuple[bool, float]` returns `(ok, retry_after_ms)` without mutating tokens; "
            "`consume(cost: float, now: float) -> tuple[bool, float]` deducts atomically only when `ok` (if `cost > capacity`, `retry_after_ms = float('inf')`; else if `refill_per_sec == 0`, `float('inf')`; else `((cost - tokens) / refill_per_sec) * 1000.0`). "
            "Raise `ValueError` if `cost <= 0`.\n"
            "2. `policy.py`: `QuotaPolicy(tenant_cap, tenant_rps, org_cap, org_rps, allow_org_borrow: bool = True)` (frozen dataclass) and `TenantRegistry` mapping `tenant_id -> (org_id, QuotaPolicy)`.\n"
            "3. `gateway.py`: `RateLimitGateway(registry: TenantRegistry)` with `allow(tenant_id: str, cost: float, now: float) -> dict` returning "
            "`{'allowed': bool, 'borrowed': float, 'retry_after_ms': float, 'tenant_tokens': float, 'org_tokens': float}`.\n"
            "   - Rules: first deduct from tenant bucket as much as available; if `cost` exceeds tenant tokens:\n"
            "     * if `allow_org_borrow` is True, check if `tenant_tokens + org_tokens >= cost`; if so, atomically drain tenant to `0.0` and deduct `deficit = cost - tenant_tokens` from org bucket (`borrowed = deficit`).\n"
            "     * Otherwise reject atomically (NO partial deduction from either tenant or org!) and return `allowed=False`, `borrowed=0.0`, and accurate `retry_after_ms`.\n"
            "   - Raise `KeyError` on unknown tenant, `ValueError` on `cost <= 0` or non-monotonic `now`.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "bucket.py": '''class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts = float(now)

    def refill(self, now: float) -> None:
        pass

    def can_consume(self, cost: float, now: float) -> tuple[bool, float]:
        return False, 0.0

    def consume(self, cost: float, now: float) -> tuple[bool, float]:
        return False, 0.0
''',
            "policy.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaPolicy:
    tenant_cap: float
    tenant_rps: float
    org_cap: float
    org_rps: float
    allow_org_borrow: bool = True


class TenantRegistry:
    def __init__(self) -> None:
        self._items: dict[str, tuple[str, QuotaPolicy]] = {}

    def register(self, tenant_id: str, org_id: str, policy: QuotaPolicy) -> None:
        self._items[tenant_id] = (org_id, policy)

    def lookup(self, tenant_id: str) -> tuple[str, QuotaPolicy]:
        return self._items[tenant_id]
''',
            "gateway.py": '''from policy import TenantRegistry
from bucket import TokenBucket


class RateLimitGateway:
    def __init__(self, registry: TenantRegistry) -> None:
        self._registry = registry
        _ = TokenBucket

    def allow(self, tenant_id: str, cost: float, now: float) -> dict:
        return {"allowed": False, "borrowed": 0.0, "retry_after_ms": 0.0, "tenant_tokens": 0.0, "org_tokens": 0.0}
''',
        },
        "reference_files": {
            "bucket.py": '''import math


class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        if refill_per_sec < 0:
            raise ValueError("refill_per_sec must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts = float(now)

    def refill(self, now: float) -> None:
        now_f = float(now)
        if now_f < self.last_ts:
            raise ValueError(f"non-monotonic timestamp: {now_f} < {self.last_ts}")
        elapsed = now_f - self.last_ts
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_ts = now_f

    def _retry_ms(self, needed: float) -> float:
        if needed <= self.tokens:
            return 0.0
        if needed > self.capacity or self.refill_per_sec == 0:
            return math.inf
        return ((needed - self.tokens) / self.refill_per_sec) * 1000.0

    def can_consume(self, cost: float, now: float) -> tuple[bool, float]:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        self.refill(now)
        c = float(cost)
        if self.tokens >= c:
            return True, 0.0
        return False, self._retry_ms(c)

    def consume(self, cost: float, now: float) -> tuple[bool, float]:
        ok, retry = self.can_consume(cost, now)
        if ok:
            self.tokens -= float(cost)
        return ok, retry
''',
            "policy.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaPolicy:
    tenant_cap: float
    tenant_rps: float
    org_cap: float
    org_rps: float
    allow_org_borrow: bool = True


class TenantRegistry:
    def __init__(self) -> None:
        self._items: dict[str, tuple[str, QuotaPolicy]] = {}

    def register(self, tenant_id: str, org_id: str, policy: QuotaPolicy) -> None:
        self._items[tenant_id] = (org_id, policy)

    def lookup(self, tenant_id: str) -> tuple[str, QuotaPolicy]:
        return self._items[tenant_id]
''',
            "gateway.py": '''import math
from bucket import TokenBucket
from policy import TenantRegistry


class RateLimitGateway:
    def __init__(self, registry: TenantRegistry) -> None:
        self._registry = registry
        self._tenants: dict[str, TokenBucket] = {}
        self._orgs: dict[str, TokenBucket] = {}

    def _buckets(self, tenant_id: str, now: float) -> tuple[TokenBucket, TokenBucket, bool]:
        org_id, pol = self._registry.lookup(tenant_id)
        if tenant_id not in self._tenants:
            self._tenants[tenant_id] = TokenBucket(pol.tenant_cap, pol.tenant_rps, now=now)
        if org_id not in self._orgs:
            self._orgs[org_id] = TokenBucket(pol.org_cap, pol.org_rps, now=now)
        return self._tenants[tenant_id], self._orgs[org_id], pol.allow_org_borrow

    def allow(self, tenant_id: str, cost: float, now: float) -> dict:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        c = float(cost)
        tb, ob, can_borrow = self._buckets(tenant_id, now)
        # Validate monotonic clock on BOTH before mutating
        if float(now) < tb.last_ts or float(now) < ob.last_ts:
            raise ValueError("non-monotonic timestamp")
        tb.refill(now)
        ob.refill(now)
        if tb.tokens >= c:
            tb.tokens -= c
            return {"allowed": True, "borrowed": 0.0, "retry_after_ms": 0.0, "tenant_tokens": tb.tokens, "org_tokens": ob.tokens}
        deficit = c - tb.tokens
        if can_borrow and ob.tokens >= deficit:
            tb.tokens = 0.0
            ob.tokens -= deficit
            return {"allowed": True, "borrowed": deficit, "retry_after_ms": 0.0, "tenant_tokens": tb.tokens, "org_tokens": ob.tokens}
        # Atomic reject: compute exact wait time
        if not can_borrow:
            wait = math.inf if (c > tb.capacity or tb.refill_per_sec == 0) else (deficit / tb.refill_per_sec) * 1000.0
        else:
            if c > tb.capacity + ob.capacity:
                wait = math.inf
            else:
                comb_rps = tb.refill_per_sec + ob.refill_per_sec
                wait = math.inf if comb_rps == 0 else ((c - tb.tokens - ob.tokens) / comb_rps) * 1000.0
        return {"allowed": False, "borrowed": 0.0, "retry_after_ms": wait, "tenant_tokens": tb.tokens, "org_tokens": ob.tokens}
''',
        },
        "hidden_check": '''
import math
from policy import QuotaPolicy, TenantRegistry
from gateway import RateLimitGateway

reg = TenantRegistry()
reg.register("t1", "orgA", QuotaPolicy(tenant_cap=5, tenant_rps=1, org_cap=4, org_rps=1, allow_org_borrow=True))
reg.register("t2", "orgA", QuotaPolicy(tenant_cap=3, tenant_rps=1, org_cap=4, org_rps=1, allow_org_borrow=False))
gw = RateLimitGateway(reg)

# Normal consume
r1 = gw.allow("t1", 4, 10.0)
assert r1["allowed"] and r1["borrowed"] == 0.0 and abs(r1["tenant_tokens"] - 1.0) < 1e-6

# Borrow from orgA (1 from t1 + 2 from orgA)
r2 = gw.allow("t1", 3, 10.0)
assert r2["allowed"] and abs(r2["borrowed"] - 2.0) < 1e-6 and r2["tenant_tokens"] == 0.0 and abs(r2["org_tokens"] - 2.0) < 1e-6

# Atomic reject when combined tokens (0 + 2) < cost (3) -> NO partial deduction!
r3 = gw.allow("t1", 3, 10.0)
assert not r3["allowed"] and r3["borrowed"] == 0.0 and r3["tenant_tokens"] == 0.0 and abs(r3["org_tokens"] - 2.0) < 1e-6
assert abs(r3["retry_after_ms"] - 500.0) < 1e-6, r3

# Impossible cost > combined capacity -> inf
r_inf = gw.allow("t1", 20, 10.0)
assert not r_inf["allowed"] and math.isinf(r_inf["retry_after_ms"])

# Refill after 1.5s: t1 has 1.5, orgA has 3.5 -> allow 4 borrows 2.5
r4 = gw.allow("t1", 4, 11.5)
assert r4["allowed"] and abs(r4["borrowed"] - 2.5) < 1e-6 and abs(r4["org_tokens"] - 1.0) < 1e-6

# No-borrow tenant t2
r_t2 = gw.allow("t2", 4, 11.5)
assert not r_t2["allowed"] and math.isinf(r_t2["retry_after_ms"])

# Non-monotonic timestamp raises
try:
    gw.allow("t1", 1, 5.0)
    raise AssertionError("expected ValueError for non-monotonic ts")
except ValueError:
    pass
# Unknown tenant raises
try:
    gw.allow("unknown", 1, 12.0)
    raise AssertionError("expected KeyError")
except KeyError:
    pass
''',
    },
]

# ---------------------------------------------------------------------------
# 6 Hard Unseen Multi-File Frontend Apps (index.html, styles.css, app.js)
# ---------------------------------------------------------------------------

HTML_TASKS: list[dict[str, Any]] = [
    {
        "id": "V31_FE_KANBAN_DND",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Upgrade this 3-column Kanban board across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Three columns with `data-col='todo'`, `data-col='doing'`, `data-col='done'`. Keep starter cards (at least 4 cards, each with `data-card-id` and `data-tag`).\n"
            "2. Enforcing WIP limit on `doing` column: max 2 cards (`WIP_LIMIT = 2`). Each card has a `.btn-move-right` button (and `.btn-move-left` to move back). Attempting to move a 3rd card into `doing` MUST be blocked, keep `doing` count at 2, and show visible non-clipped text in `#wip-warning`.\n"
            "3. Search input `#kanban-search` + tag filter `<select id='tag-filter'>` (with `all`, `api`, `ui`, `db`) intersecting both filters on visible cards (`.card` hidden via `display:none` or `hidden` attribute).\n"
            "4. `#btn-undo` button restores the last valid move (card's previous column and order, updating counts and clearing `#wip-warning`).\n"
            "5. Keep `data-jepa-probe` present on root, no horizontal/vertical clipping or overflow, and clean CSS styling.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Kanban</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="shell" data-jepa-probe="kanban">
  <header><h1>Team Kanban</h1><button id="btn-undo" type="button">Undo</button></header>
  <div id="controls"><input id="kanban-search" placeholder="Search cards"></div>
  <div class="board">
    <section class="col" data-col="todo"><h2>Todo</h2><div class="cards"></div></section>
    <section class="col" data-col="doing"><h2>Doing</h2><div class="cards"></div></section>
    <section class="col" data-col="done"><h2>Done</h2><div class="cards"></div></section>
  </div>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; color: #0f172a; }
.shell { max-width: 960px; margin: 0 auto; padding: 16px; }
.board { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.col { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }
''',
            "app.js": '''const INITIAL = [
  { id: 'c1', title: 'Auth token refresh', tag: 'api', col: 'todo' },
  { id: 'c2', title: 'Table sticky header', tag: 'ui', col: 'todo' },
  { id: 'c3', title: 'Index migrations', tag: 'db', col: 'doing' },
  { id: 'c4', title: 'Metrics endpoint', tag: 'api', col: 'doing' },
];
document.querySelectorAll('.col').forEach(c => {
  const host = c.querySelector('.cards');
  INITIAL.filter(x => x.col === c.dataset.col).forEach(x => {
    const d = document.createElement('div');
    d.className = 'card'; d.textContent = x.title; host.appendChild(d);
  });
});
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Kanban</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="shell" data-jepa-probe="kanban">
  <header><h1>Team Kanban</h1><button id="btn-undo" type="button">Undo</button></header>
  <div class="controls">
    <input id="kanban-search" type="search" placeholder="Search cards">
    <select id="tag-filter" aria-label="Filter by tag">
      <option value="all">All Tags</option>
      <option value="api">api</option>
      <option value="ui">ui</option>
      <option value="db">db</option>
    </select>
  </div>
  <div id="wip-warning" class="wip-warning" role="alert" hidden></div>
  <div class="board">
    <section class="col" data-col="todo"><h2>Todo (<span class="col-count">0</span>)</h2><div class="cards"></div></section>
    <section class="col" data-col="doing"><h2>Doing (<span class="col-count">0</span>/2)</h2><div class="cards"></div></section>
    <section class="col" data-col="done"><h2>Done (<span class="col-count">0</span>)</h2><div class="cards"></div></section>
  </div>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; color: #0f172a; }
.shell { max-width: 960px; margin: 0 auto; padding: 16px; }
header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.controls { display: flex; gap: 8px; margin-bottom: 10px; }
.controls input, .controls select, button { padding: 6px 10px; border: 1px solid #94a3b8; border-radius: 6px; background: #fff; }
.wip-warning { margin-bottom: 10px; padding: 8px 12px; background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; border-radius: 6px; }
.board { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.col { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }
.cards { display: flex; flex-direction: column; gap: 8px; }
.card { border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px; background: #f8fafc; }
.card-actions { display: flex; gap: 6px; margin-top: 6px; }
.tag { font-size: 12px; color: #334155; background: #e2e8f0; padding: 2px 6px; border-radius: 4px; }
''',
            "app.js": '''const COLS = ['todo', 'doing', 'done'];
const WIP_LIMIT = 2;
let cards = [
  { id: 'c1', title: 'Auth token refresh', tag: 'api', col: 'todo' },
  { id: 'c2', title: 'Table sticky header', tag: 'ui', col: 'todo' },
  { id: 'c3', title: 'Index migrations', tag: 'db', col: 'doing' },
  { id: 'c4', title: 'Metrics endpoint', tag: 'api', col: 'doing' },
];
const undoStack = [];

function showWarning(msg) {
  const w = document.getElementById('wip-warning');
  if (!msg) { w.hidden = true; w.textContent = ''; return; }
  w.hidden = false; w.textContent = msg;
}

function moveCard(id, dir) {
  const card = cards.find(c => c.id === id);
  if (!card) return;
  const idx = COLS.indexOf(card.col);
  const nextIdx = idx + dir;
  if (nextIdx < 0 || nextIdx >= COLS.length) return;
  const targetCol = COLS[nextIdx];
  if (targetCol === 'doing' && cards.filter(c => c.col === 'doing').length >= WIP_LIMIT) {
    showWarning('WIP limit reached for Doing column (max 2).');
    return;
  }
  undoStack.push(cards.map(c => ({ ...c })));
  card.col = targetCol;
  showWarning('');
  render();
}

function render() {
  const q = (document.getElementById('kanban-search').value || '').trim().toLowerCase();
  const tag = document.getElementById('tag-filter').value;
  COLS.forEach(col => {
    const sec = document.querySelector(`.col[data-col="${col}"]`);
    const host = sec.querySelector('.cards');
    const colCards = cards.filter(c => c.col === col);
    sec.querySelector('.col-count').textContent = String(colCards.length);
    host.innerHTML = '';
    colCards.forEach(x => {
      const match = (!q || x.title.toLowerCase().includes(q)) && (tag === 'all' || x.tag === tag);
      const d = document.createElement('div');
      d.className = 'card';
      d.dataset.cardId = x.id;
      d.dataset.tag = x.tag;
      if (!match) d.hidden = true;
      const t = document.createElement('div'); t.textContent = x.title; d.appendChild(t);
      const badge = document.createElement('span'); badge.className = 'tag'; badge.textContent = x.tag; d.appendChild(badge);
      const acts = document.createElement('div'); acts.className = 'card-actions';
      const left = document.createElement('button'); left.type = 'button'; left.className = 'btn-move-left'; left.textContent = '<';
      left.disabled = col === 'todo'; left.addEventListener('click', () => moveCard(x.id, -1));
      const right = document.createElement('button'); right.type = 'button'; right.className = 'btn-move-right'; right.textContent = '>';
      right.disabled = col === 'done'; right.addEventListener('click', () => moveCard(x.id, 1));
      acts.appendChild(left); acts.appendChild(right); d.appendChild(acts);
      host.appendChild(d);
    });
  });
}

document.getElementById('kanban-search').addEventListener('input', render);
document.getElementById('tag-filter').addEventListener('change', render);
document.getElementById('btn-undo').addEventListener('click', () => {
  if (!undoStack.length) return;
  cards = undoStack.pop();
  showWarning('');
  render();
});
render();
''',
        },
        "feature_js": '''(() => {
  const doingCards = () => document.querySelectorAll('.col[data-col="doing"] .card');
  const todoCards = () => document.querySelectorAll('.col[data-col="todo"] .card');
  const warn = document.getElementById('wip-warning');
  const sel = document.getElementById('tag-filter');
  const q = document.getElementById('kanban-search');
  const undo = document.getElementById('btn-undo');
  if (!warn || !sel || !q || !undo) return { ok: false, reason: 'missing required controls' };
  if (doingCards().length !== 2) return { ok: false, reason: 'expected 2 initial doing cards' };
  // Try moving a todo card into full doing column -> blocked + warning visible
  const firstTodoBtn = todoCards()[0]?.querySelector('.btn-move-right');
  if (!firstTodoBtn) return { ok: false, reason: 'missing .btn-move-right' };
  firstTodoBtn.click();
  if (doingCards().length !== 2) return { ok: false, reason: 'WIP limit exceeded' };
  if (warn.hidden || !warn.textContent.trim()) return { ok: false, reason: 'wip warning not visible' };
  // Move one doing card right to done, then move todo into doing, then undo
  doingCards()[0].querySelector('.btn-move-right').click();
  if (doingCards().length !== 1) return { ok: false, reason: 'move doing->done failed' };
  const cDoneBefore = document.querySelectorAll('.col[data-col="done"] .card').length;
  if (cDoneBefore !== 1) return { ok: false, reason: 'done count mismatch' };
  undo.click();
  if (doingCards().length !== 2 || document.querySelectorAll('.col[data-col="done"] .card').length !== 0) {
    return { ok: false, reason: 'undo failed to restore' };
  }
  // Filter intersection
  sel.value = 'api'; sel.dispatchEvent(new Event('change'));
  q.value = 'Auth'; q.dispatchEvent(new Event('input'));
  const visible = [...document.querySelectorAll('.card')].filter(el => !el.hidden && getComputedStyle(el).display !== 'none');
  if (visible.length !== 1) return { ok: false, reason: 'filter intersection expected 1 card, got ' + visible.length };
  q.value = ''; sel.value = 'all'; q.dispatchEvent(new Event('input')); sel.dispatchEvent(new Event('change'));
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "V31_FE_PIVOT_GRID",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Upgrade this sales data grid across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Render 6 rows in `tbody` with columns: `region`, `product`, `amount` (numeric, editable via `.amt-input` `<input type='number'>` inside each row).\n"
            "2. Header buttons/cells `th[data-sort='region']`, `th[data-sort='product']`, `th[data-sort='amount']`: click sets primary sort (toggle asc/desc); Shift-click sets secondary stable sort key.\n"
            "3. Filters: `#grid-search` (substring on region/product) and `#min-amount` (numeric minimum on amount).\n"
            "4. `#grand-total` displays the exact numeric sum (e.g. `1250`) of ALL currently visible rows' amounts, updating immediately when filters OR inline `.amt-input` values change (reject negative values by clamping or reverting and showing `#grid-error`).\n"
            "5. Keep `data-jepa-probe` present on root, sticky table header (`position: sticky`), and zero overflow/clipping.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Sales Grid</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="wrap" data-jepa-probe="pivot-grid">
  <h1>Sales Grid</h1>
  <table id="sales-table"><thead><tr><th>Region</th><th>Product</th><th>Amount</th></tr></thead><tbody></tbody></table>
  <div>Total: <span id="grand-total">0</span></div>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; }
.wrap { max-width: 820px; margin: 0 auto; padding: 16px; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th, td { border: 1px solid #cbd5e1; padding: 8px; text-align: left; }
''',
            "app.js": '''const ROWS = [
  { id: 1, region: 'North', product: 'Alpha', amount: 300 },
  { id: 2, region: 'South', product: 'Beta', amount: 150 },
];
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Sales Grid</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="wrap" data-jepa-probe="pivot-grid">
  <h1>Sales Grid</h1>
  <div class="filters">
    <input id="grid-search" type="search" placeholder="Search region or product">
    <input id="min-amount" type="number" placeholder="Min amount" value="0">
  </div>
  <div id="grid-error" class="err" hidden></div>
  <table id="sales-table">
    <thead>
      <tr>
        <th data-sort="region">Region</th>
        <th data-sort="product">Product</th>
        <th data-sort="amount">Amount</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>
  <p class="summary">Visible Grand Total: <strong id="grand-total">0</strong></p>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }
.wrap { max-width: 820px; margin: 0 auto; padding: 16px; }
.filters { display: flex; gap: 8px; margin-bottom: 10px; }
input { padding: 6px 8px; border: 1px solid #94a3b8; border-radius: 6px; }
.err { margin-bottom: 8px; padding: 6px 10px; background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; border-radius: 6px; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th { position: sticky; top: 0; background: #e2e8f0; cursor: pointer; }
th, td { border: 1px solid #cbd5e1; padding: 8px; text-align: left; }
.amt-input { width: 96px; }
''',
            "app.js": '''const ROWS = [
  { id: 1, region: 'North', product: 'Beta', amount: 300 },
  { id: 2, region: 'South', product: 'Alpha', amount: 150 },
  { id: 3, region: 'North', product: 'Alpha', amount: 250 },
  { id: 4, region: 'East', product: 'Gamma', amount: 400 },
  { id: 5, region: 'South', product: 'Beta', amount: 100 },
  { id: 6, region: 'North', product: 'Gamma', amount: 50 },
];
let primary = { key: 'region', dir: 1 };
let secondary = null;

function cmp(a, b, s) {
  if (!s) return 0;
  const va = a[s.key], vb = b[s.key];
  const r = typeof va === 'number' ? va - vb : String(va).localeCompare(String(vb));
  return r * s.dir;
}

function render() {
  const q = (document.getElementById('grid-search').value || '').trim().toLowerCase();
  const minAmt = Number(document.getElementById('min-amount').value || 0);
  const filtered = ROWS.filter(r =>
    (!q || r.region.toLowerCase().includes(q) || r.product.toLowerCase().includes(q)) && r.amount >= minAmt
  );
  filtered.sort((a, b) => cmp(a, b, primary) || cmp(a, b, secondary) || (a.id - b.id));
  const tb = document.querySelector('#sales-table tbody');
  tb.innerHTML = '';
  let total = 0;
  filtered.forEach(r => {
    total += r.amount;
    const tr = document.createElement('tr');
    tr.dataset.rowId = String(r.id);
    const tdR = document.createElement('td'); tdR.textContent = r.region;
    const tdP = document.createElement('td'); tdP.textContent = r.product;
    const tdA = document.createElement('td');
    const inp = document.createElement('input');
    inp.type = 'number'; inp.className = 'amt-input'; inp.value = String(r.amount);
    inp.addEventListener('change', () => {
      const err = document.getElementById('grid-error');
      const v = Number(inp.value);
      if (!Number.isFinite(v) || v < 0) {
        err.hidden = false; err.textContent = 'Amount must be non-negative.';
        inp.value = String(r.amount);
        return;
      }
      err.hidden = true; err.textContent = '';
      r.amount = v;
      render();
    });
    tdA.appendChild(inp);
    tr.appendChild(tdR); tr.appendChild(tdP); tr.appendChild(tdA);
    tb.appendChild(tr);
  });
  document.getElementById('grand-total').textContent = String(total);
}

document.querySelectorAll('th[data-sort]').forEach(th => {
  th.addEventListener('click', ev => {
    const key = th.dataset.sort;
    if (ev.shiftKey) {
      secondary = secondary && secondary.key === key ? { key, dir: -secondary.dir } : { key, dir: 1 };
    } else {
      primary = primary.key === key ? { key, dir: -primary.dir } : { key, dir: 1 };
    }
    render();
  });
});
document.getElementById('grid-search').addEventListener('input', render);
document.getElementById('min-amount').addEventListener('input', render);
render();
''',
        },
        "feature_js": '''(() => {
  const rows = () => [...document.querySelectorAll('#sales-table tbody tr')];
  const tot = () => Number(document.getElementById('grand-total').textContent.replace(/[^0-9.-]/g, ''));
  const q = document.getElementById('grid-search');
  const minA = document.getElementById('min-amount');
  const err = document.getElementById('grid-error');
  if (!q || !minA || !err || rows().length !== 6) return { ok: false, reason: 'expected 6 rows and controls' };
  const initialTotal = tot();
  if (initialTotal !== 1250) return { ok: false, reason: 'expected total 1250, got ' + initialTotal };
  // Filter
  q.value = 'North'; q.dispatchEvent(new Event('input'));
  if (rows().length !== 3 || tot() !== 600) return { ok: false, reason: 'North filter mismatch' };
  // Inline edit valid
  const inp = rows()[0].querySelector('.amt-input');
  inp.value = '500'; inp.dispatchEvent(new Event('change'));
  if (tot() === 600) return { ok: false, reason: 'total did not update on inline edit' };
  // Inline edit negative rejected
  const beforeNeg = tot();
  const inp2 = rows()[0].querySelector('.amt-input');
  inp2.value = '-10'; inp2.dispatchEvent(new Event('change'));
  if (tot() !== beforeNeg || err.hidden) return { ok: false, reason: 'negative edit not rejected cleanly' };
  q.value = ''; q.dispatchEvent(new Event('input'));
  // Primary sort + shift secondary
  document.querySelector('th[data-sort="region"]').click();
  document.querySelector('th[data-sort="amount"]').dispatchEvent(new MouseEvent('click', { shiftKey: true, bubbles: true }));
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "V31_FE_TREE_CHECK",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Build a 3-level tri-state checkbox tree across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Hierarchical tree with at least 3 levels (`root` -> 2 groups -> 2 leaves each = 4 leaves). Every node checkbox has `data-node-id`.\n"
            "2. Exact tri-state propagation: checking/unchecking a parent propagates to all descendants; checking a subset of children sets every ancestor's `.indeterminate = true` and `.checked = false`; checking all sets ancestor `.checked = true` and `.indeterminate = false`.\n"
            "3. Each branch has a `.toggle-branch` button to collapse/expand without losing checked state.\n"
            "4. `#tree-search` filters visible nodes (showing matching leaves plus their ancestor path) while `#selected-count` ALWAYS reports the total count of checked LEAF nodes (including hidden checked leaves).\n"
            "5. Keep `data-jepa-probe` on root, zero clipping/overflow.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Tree Select</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="panel" data-jepa-probe="tree-check">
  <h1>Permission Tree</h1>
  <div id="tree-root"></div>
  <p>Selected leaves: <span id="selected-count">0</span></p>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; }
.panel { max-width: 640px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
''',
            "app.js": '''const TREE = { id: 'root', label: 'All', children: [] };
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Tree Select</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="panel" data-jepa-probe="tree-check">
  <h1>Permission Tree</h1>
  <input id="tree-search" type="search" placeholder="Filter permissions">
  <div id="tree-root"></div>
  <p class="footer">Selected leaves: <strong id="selected-count">0</strong></p>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; color: #0f172a; }
.panel { max-width: 640px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
#tree-search { width: 100%; box-sizing: border-box; padding: 6px 10px; margin-bottom: 12px; border: 1px solid #94a3b8; border-radius: 6px; }
.node-row { display: flex; align-items: center; gap: 6px; padding: 3px 0; }
.children { margin-left: 22px; }
.toggle-branch { width: 22px; height: 22px; padding: 0; border: 1px solid #cbd5e1; background: #f8fafc; border-radius: 4px; cursor: pointer; }
''',
            "app.js": '''const TREE = {
  id: 'root', label: 'All Services', children: [
    { id: 'auth', label: 'Auth', children: [
      { id: 'auth.read', label: 'Read Users' },
      { id: 'auth.write', label: 'Write Users' },
    ]},
    { id: 'billing', label: 'Billing', children: [
      { id: 'billing.view', label: 'View Invoices' },
      { id: 'billing.refund', label: 'Issue Refunds' },
    ]},
  ],
};
const checkedLeaves = new Set();
const collapsed = new Set();

function getLeaves(node) {
  if (!node.children || !node.children.length) return [node.id];
  return node.children.flatMap(getLeaves);
}

function matchesQuery(node, q) {
  if (!q) return true;
  if (node.label.toLowerCase().includes(q)) return true;
  return (node.children || []).some(c => matchesQuery(c, q));
}

function renderNode(node, q) {
  const wrap = document.createElement('div');
  wrap.className = 'node';
  if (!matchesQuery(node, q)) { wrap.hidden = true; }
  const row = document.createElement('div'); row.className = 'node-row';
  const hasKids = Boolean(node.children && node.children.length);
  if (hasKids) {
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'toggle-branch';
    btn.textContent = collapsed.has(node.id) ? '+' : '-';
    btn.addEventListener('click', () => {
      if (collapsed.has(node.id)) collapsed.delete(node.id); else collapsed.add(node.id);
      render();
    });
    row.appendChild(btn);
  }
  const cb = document.createElement('input');
  cb.type = 'checkbox'; cb.dataset.nodeId = node.id;
  const leaves = getLeaves(node);
  const cnt = leaves.filter(id => checkedLeaves.has(id)).length;
  cb.checked = cnt === leaves.length;
  cb.indeterminate = cnt > 0 && cnt < leaves.length;
  cb.addEventListener('change', () => {
    if (cb.checked) leaves.forEach(id => checkedLeaves.add(id));
    else leaves.forEach(id => checkedLeaves.delete(id));
    render();
  });
  const lbl = document.createElement('span'); lbl.textContent = node.label;
  row.appendChild(cb); row.appendChild(lbl); wrap.appendChild(row);
  if (hasKids) {
    const kids = document.createElement('div'); kids.className = 'children';
    if (collapsed.has(node.id) && !q) kids.hidden = true;
    node.children.forEach(c => kids.appendChild(renderNode(c, q)));
    wrap.appendChild(kids);
  }
  return wrap;
}

function render() {
  const q = (document.getElementById('tree-search').value || '').trim().toLowerCase();
  const host = document.getElementById('tree-root');
  host.innerHTML = '';
  host.appendChild(renderNode(TREE, q));
  document.getElementById('selected-count').textContent = String(checkedLeaves.size);
}

document.getElementById('tree-search').addEventListener('input', render);
render();
''',
        },
        "feature_js": '''(() => {
  const cb = id => document.querySelector(`input[data-node-id="${id}"]`);
  const cnt = () => Number(document.getElementById('selected-count').textContent.trim());
  const q = document.getElementById('tree-search');
  if (!q || !cb('root') || !cb('auth') || !cb('auth.read')) return { ok: false, reason: 'missing tree checkboxes or search' };
  cb('auth.read').click();
  if (!cb('auth').indeterminate || cb('auth').checked) return { ok: false, reason: 'auth should be indeterminate' };
  if (!cb('root').indeterminate || cnt() !== 1) return { ok: false, reason: 'root indeterminate/count mismatch' };
  cb('auth').click(); // check all auth children
  if (!cb('auth').checked || cb('auth').indeterminate || cnt() !== 2) return { ok: false, reason: 'auth check-all failed' };
  // Search hides auth leaves but count stays 2
  q.value = 'Refund'; q.dispatchEvent(new Event('input'));
  if (cnt() !== 2) return { ok: false, reason: 'count lost hidden checked leaves' };
  cb('billing.refund').click();
  if (cnt() !== 3) return { ok: false, reason: 'expected count 3 after checking visible leaf' };
  q.value = ''; q.dispatchEvent(new Event('input'));
  // Collapse preserves state
  document.querySelector('.toggle-branch').click();
  if (cnt() !== 3) return { ok: false, reason: 'collapse lost state' };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "V31_FE_MODAL_WIZARD",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Build a 3-step checkout modal wizard across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Trigger button `#open-wizard` opens `#wizard-modal` (initially hidden). Pressing `Escape` closes the modal.\n"
            "2. Three steps (`data-step='1'`, `'2'`, `'3'`): Step 1 has `#wiz-name` (required non-empty) and `#wiz-plan` (`starter`=20, `pro`=50); Step 2 has `#wiz-seats` (int >= 1) and live `#wiz-total` = plan_price * seats; Step 3 shows summary and `#wiz-submit` button.\n"
            "3. `#wiz-next` validates current step (showing `#wiz-error` if invalid without advancing); `#wiz-back` goes back preserving all entered values.\n"
            "4. Submitting appends a confirmed order entry to `#order-ledger` and closes the modal.\n"
            "5. Keep `data-jepa-probe` on root, zero clipping/overflow inside both page and open modal.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Checkout Wizard</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="page" data-jepa-probe="modal-wizard">
  <h1>Subscriptions</h1>
  <button id="open-wizard" type="button">New Order</button>
  <ul id="order-ledger"></ul>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; }
.page { max-width: 720px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
''',
            "app.js": '''document.getElementById('open-wizard')?.addEventListener('click', () => {});
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Checkout Wizard</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="page" data-jepa-probe="modal-wizard">
  <h1>Subscriptions</h1>
  <button id="open-wizard" type="button">New Order</button>
  <ul id="order-ledger"></ul>
</main>
<div id="wizard-modal" class="modal" role="dialog" aria-modal="true" hidden>
  <div class="modal-card">
    <h2>Checkout Step <span id="wiz-step-num">1</span>/3</h2>
    <div id="wiz-error" class="err" hidden></div>
    <section class="step" data-step="1">
      <label>Customer Name <input id="wiz-name" type="text"></label>
      <label>Plan <select id="wiz-plan"><option value="starter">Starter ($20)</option><option value="pro">Pro ($50)</option></select></label>
    </section>
    <section class="step" data-step="2" hidden>
      <label>Seats <input id="wiz-seats" type="number" min="1" value="1"></label>
      <p>Estimated Total: $<span id="wiz-total">20</span></p>
    </section>
    <section class="step" data-step="3" hidden>
      <p id="wiz-summary"></p>
      <button id="wiz-submit" type="button">Confirm Order</button>
    </section>
    <div class="modal-actions">
      <button id="wiz-back" type="button">Back</button>
      <button id="wiz-next" type="button">Next</button>
    </div>
  </div>
</div>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }
.page { max-width: 720px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
button { padding: 6px 12px; border: 1px solid #64748b; border-radius: 6px; background: #fff; cursor: pointer; }
.modal { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.45); display: flex; align-items: center; justify-content: center; }
.modal[hidden] { display: none; }
.modal-card { width: 420px; max-width: 92vw; background: #fff; border-radius: 10px; padding: 20px; border: 1px solid #cbd5e1; }
label { display: block; margin-bottom: 10px; }
.err { margin-bottom: 10px; padding: 6px 10px; background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; border-radius: 6px; }
.modal-actions { display: flex; justify-content: space-between; margin-top: 14px; }
''',
            "app.js": '''const PRICES = { starter: 20, pro: 50 };
let step = 1;
const modal = document.getElementById('wizard-modal');
const errEl = document.getElementById('wiz-error');

function calcTotal() {
  const plan = document.getElementById('wiz-plan').value;
  const seats = Math.max(0, Math.floor(Number(document.getElementById('wiz-seats').value) || 0));
  const total = (PRICES[plan] || 20) * seats;
  document.getElementById('wiz-total').textContent = String(total);
  return { plan, seats, total };
}

function showStep(n) {
  step = n;
  document.getElementById('wiz-step-num').textContent = String(step);
  document.querySelectorAll('.step').forEach(s => { s.hidden = Number(s.dataset.step) !== step; });
  document.getElementById('wiz-back').disabled = step === 1;
  document.getElementById('wiz-next').hidden = step === 3;
  errEl.hidden = true; errEl.textContent = '';
  const info = calcTotal();
  if (step === 3) {
    const nm = document.getElementById('wiz-name').value.trim();
    document.getElementById('wiz-summary').textContent = `${nm} — ${info.plan} x${info.seats} = $${info.total}`;
  }
}

document.getElementById('open-wizard').addEventListener('click', () => { modal.hidden = false; showStep(1); });
document.getElementById('wiz-plan').addEventListener('change', calcTotal);
document.getElementById('wiz-seats').addEventListener('input', calcTotal);
document.getElementById('wiz-back').addEventListener('click', () => { if (step > 1) showStep(step - 1); });
document.getElementById('wiz-next').addEventListener('click', () => {
  if (step === 1 && !document.getElementById('wiz-name').value.trim()) {
    errEl.hidden = false; errEl.textContent = 'Customer name is required.'; return;
  }
  if (step === 2 && Number(document.getElementById('wiz-seats').value) < 1) {
    errEl.hidden = false; errEl.textContent = 'Seats must be at least 1.'; return;
  }
  if (step < 3) showStep(step + 1);
});
document.getElementById('wiz-submit').addEventListener('click', () => {
  const nm = document.getElementById('wiz-name').value.trim();
  const info = calcTotal();
  const li = document.createElement('li');
  li.textContent = `${nm}: ${info.plan} (${info.seats}) - $${info.total}`;
  document.getElementById('order-ledger').appendChild(li);
  modal.hidden = true;
});
document.addEventListener('keydown', ev => { if (ev.key === 'Escape' && !modal.hidden) modal.hidden = true; });
''',
        },
        "feature_js": '''(() => {
  const open = document.getElementById('open-wizard');
  const modal = document.getElementById('wizard-modal');
  const err = document.getElementById('wiz-error');
  const next = document.getElementById('wiz-next');
  const back = document.getElementById('wiz-back');
  const nm = document.getElementById('wiz-name');
  const plan = document.getElementById('wiz-plan');
  const seats = document.getElementById('wiz-seats');
  const tot = document.getElementById('wiz-total');
  const sub = document.getElementById('wiz-submit');
  const ledger = document.getElementById('order-ledger');
  if (!open || !modal || !next || !back || !nm || !plan || !seats || !tot || !sub || !ledger) {
    return { ok: false, reason: 'missing wizard elements' };
  }
  open.click();
  if (modal.hidden) return { ok: false, reason: 'modal did not open' };
  next.click(); // empty name must fail
  if (err.hidden || document.querySelector('.step[data-step="1"]').hidden) return { ok: false, reason: 'step1 validation missing' };
  nm.value = 'Acme'; plan.value = 'pro'; plan.dispatchEvent(new Event('change'));
  next.click();
  seats.value = '3'; seats.dispatchEvent(new Event('input'));
  if (Number(tot.textContent) !== 150) return { ok: false, reason: 'expected total 150, got ' + tot.textContent };
  back.click();
  if (nm.value !== 'Acme' || plan.value !== 'pro') return { ok: false, reason: 'back lost inputs' };
  next.click(); next.click();
  sub.click();
  if (!modal.hidden || ledger.children.length !== 1) return { ok: false, reason: 'submit did not record ledger & close' };
  open.click();
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  if (!modal.hidden) return { ok: false, reason: 'Escape did not close modal' };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "V31_FE_TIMELINE_ZOOM",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Build an interactive Gantt/timeline planner across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Render 3 tasks as `.bar` elements with `data-task-id`, start/end day numbers, and `.btn-nudge-left` / `.btn-nudge-right` (±1 day shift on start & end).\n"
            "2. Zoom buttons `#zoom-day` and `#zoom-week` switch timeline scale (`#timeline` has `data-zoom='day'` or `'week'`).\n"
            "3. Real-time overlap conflict detection: if two bars overlap (`a.start < b.end && b.start < a.end`), add class `.conflict` to both bars and update `#conflict-count` with exact number of overlapping pairs.\n"
            "4. Keep `data-jepa-probe` on root, zero horizontal/vertical clipping or overflow in both zoom modes.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Timeline</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="wrap" data-jepa-probe="timeline">
  <h1>Release Timeline</h1>
  <div id="timeline" data-zoom="day"></div>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; }
.wrap { max-width: 900px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
''',
            "app.js": '''const TASKS = [{ id: 't1', label: 'API', start: 0, end: 3 }];
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Timeline</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="wrap" data-jepa-probe="timeline">
  <header>
    <h1>Release Timeline</h1>
    <div class="zoom">
      <button id="zoom-day" type="button">Day</button>
      <button id="zoom-week" type="button">Week</button>
    </div>
  </header>
  <p>Overlap Conflicts: <strong id="conflict-count">0</strong></p>
  <div id="timeline" data-zoom="day"></div>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }
.wrap { max-width: 900px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
header { display: flex; justify-content: space-between; align-items: center; }
button { padding: 4px 10px; border: 1px solid #94a3b8; border-radius: 6px; background: #fff; cursor: pointer; }
.row { display: grid; grid-template-columns: 110px 1fr 84px; gap: 8px; align-items: center; margin-bottom: 10px; }
.track { position: relative; height: 30px; background: #f1f5f9; border-radius: 6px; }
.bar { position: absolute; top: 3px; height: 24px; line-height: 24px; padding: 0 6px; font-size: 12px; color: #fff; background: #2563eb; border-radius: 4px; box-sizing: border-box; white-space: nowrap; }
.bar.conflict { background: #dc2626; }
.nudges { display: flex; gap: 4px; }
''',
            "app.js": '''const TASKS = [
  { id: 't1', label: 'Schema', start: 0, end: 3 },
  { id: 't2', label: 'API', start: 3, end: 6 },
  { id: 't3', label: 'UI', start: 6, end: 9 },
];
let zoom = 'day';

function computeConflicts() {
  const hit = new Set();
  let pairs = 0;
  for (let i = 0; i < TASKS.length; i++) {
    for (let j = i + 1; j < TASKS.length; j++) {
      if (TASKS[i].start < TASKS[j].end && TASKS[j].start < TASKS[i].end) {
        pairs++; hit.add(TASKS[i].id); hit.add(TASKS[j].id);
      }
    }
  }
  return { hit, pairs };
}

function render() {
  const host = document.getElementById('timeline');
  host.dataset.zoom = zoom;
  host.innerHTML = '';
  const spanDays = zoom === 'week' ? 21 : 12;
  const { hit, pairs } = computeConflicts();
  document.getElementById('conflict-count').textContent = String(pairs);
  TASKS.forEach(t => {
    const row = document.createElement('div'); row.className = 'row';
    const lbl = document.createElement('span'); lbl.textContent = `${t.label} (d${t.start}-${t.end})`;
    const track = document.createElement('div'); track.className = 'track';
    const bar = document.createElement('div');
    bar.className = 'bar' + (hit.has(t.id) ? ' conflict' : '');
    bar.dataset.taskId = t.id;
    bar.style.left = `${(t.start / spanDays) * 100}%`;
    bar.style.width = `${((t.end - t.start) / spanDays) * 100}%`;
    bar.textContent = t.label;
    track.appendChild(bar);
    const nudges = document.createElement('div'); nudges.className = 'nudges';
    const bl = document.createElement('button'); bl.type = 'button'; bl.className = 'btn-nudge-left'; bl.textContent = '-1';
    bl.addEventListener('click', () => { if (t.start > 0) { t.start--; t.end--; render(); } });
    const br = document.createElement('button'); br.type = 'button'; br.className = 'btn-nudge-right'; br.textContent = '+1';
    br.addEventListener('click', () => { if (t.end < spanDays) { t.start++; t.end++; render(); } });
    nudges.appendChild(bl); nudges.appendChild(br);
    row.appendChild(lbl); row.appendChild(track); row.appendChild(nudges);
    host.appendChild(row);
  });
}

document.getElementById('zoom-day').addEventListener('click', () => { zoom = 'day'; render(); });
document.getElementById('zoom-week').addEventListener('click', () => { zoom = 'week'; render(); });
render();
''',
        },
        "feature_js": '''(() => {
  const tl = document.getElementById('timeline');
  const cc = () => Number(document.getElementById('conflict-count').textContent.trim());
  const zd = document.getElementById('zoom-day');
  const zw = document.getElementById('zoom-week');
  if (!tl || !zd || !zw) return { ok: false, reason: 'missing timeline controls' };
  const bars = document.querySelectorAll('.bar');
  if (bars.length !== 3) return { ok: false, reason: 'expected 3 bars' };
  const initConflicts = cc();
  // Nudge first bar right -> creates overlap with second bar
  const firstRow = document.querySelector('.row');
  const rBtn = firstRow?.querySelector('.btn-nudge-right');
  if (!rBtn) return { ok: false, reason: 'missing .btn-nudge-right' };
  rBtn.click();
  if (cc() <= initConflicts && document.querySelectorAll('.bar.conflict').length < 2) {
    return { ok: false, reason: 'overlap conflict not detected' };
  }
  zw.click();
  if (tl.dataset.zoom !== 'week') return { ok: false, reason: 'week zoom failed' };
  zd.click();
  if (tl.dataset.zoom !== 'day') return { ok: false, reason: 'day zoom failed' };
  return { ok: true, reason: 'ok' };
})()''',
    },
    {
        "id": "V31_FE_CMD_PALETTE",
        "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "prompt": (
            "Build a keyboard-driven command palette across `index.html`, `styles.css`, and `app.js`:\n"
            "Requirements:\n"
            "1. Open via `#open-palette` button OR `Ctrl+K`; close via `Escape` (restoring focus to `#open-palette`). Palette container is `#palette` (initially hidden).\n"
            "2. Search input `#palette-input` filters 6 commands (each rendered as `.cmd-item` with `data-cmd-id`). Pinned commands (`pinned: true`) stay at the top among matches.\n"
            "3. ArrowDown/ArrowUp moves `.active` selection wrapping around; Enter executes the active command, appends its id/label to `#cmd-history`, and closes `#palette`.\n"
            "4. Keep `data-jepa-probe` on root, zero clipping/overflow.\n"
            "Return ALL 3 updated files using exact `=== FILE: <name> ===` headers."
        ),
        "starter_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Command Palette</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="shell" data-jepa-probe="cmd-palette">
  <h1>Workspace</h1>
  <button id="open-palette" type="button">Commands (Ctrl+K)</button>
  <ul id="cmd-history"></ul>
</main>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; }
.shell { max-width: 720px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
''',
            "app.js": '''const CMDS = [{ id: 'help', label: 'Open Help', pinned: true }];
''',
        },
        "reference_files": {
            "index.html": '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Command Palette</title><link rel="stylesheet" href="styles.css"></head>
<body>
<main class="shell" data-jepa-probe="cmd-palette">
  <h1>Workspace</h1>
  <button id="open-palette" type="button">Commands (Ctrl+K)</button>
  <h2>Execution History</h2>
  <ul id="cmd-history"></ul>
</main>
<div id="palette" class="overlay" hidden>
  <div class="box">
    <input id="palette-input" type="search" placeholder="Type a command...">
    <div id="cmd-list"></div>
  </div>
</div>
<script src="app.js"></script>
</body>
</html>
''',
            "styles.css": '''body { margin: 0; font-family: system-ui, sans-serif; background: #f1f5f9; color: #0f172a; }
.shell { max-width: 720px; margin: 16px auto; padding: 16px; background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; }
button { padding: 6px 12px; border: 1px solid #64748b; border-radius: 6px; background: #fff; cursor: pointer; }
.overlay { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.45); display: flex; align-items: flex-start; justify-content: center; padding-top: 80px; }
.overlay[hidden] { display: none; }
.box { width: 440px; max-width: 92vw; background: #fff; border-radius: 10px; padding: 14px; border: 1px solid #cbd5e1; }
#palette-input { width: 100%; box-sizing: border-box; padding: 8px 10px; border: 1px solid #94a3b8; border-radius: 6px; margin-bottom: 8px; }
.cmd-item { padding: 8px 10px; border-radius: 6px; display: flex; justify-content: space-between; cursor: pointer; }
.cmd-item.active { background: #dbeafe; }
.pin { font-size: 11px; color: #1e40af; }
''',
            "app.js": '''const CMDS = [
  { id: 'save', label: 'Save File', pinned: false },
  { id: 'deploy', label: 'Deploy Preview', pinned: true },
  { id: 'search', label: 'Search Repo', pinned: false },
  { id: 'lint', label: 'Run Linter', pinned: false },
  { id: 'help', label: 'Open Help', pinned: true },
  { id: 'theme', label: 'Toggle Theme', pinned: false },
];
const palette = document.getElementById('palette');
const input = document.getElementById('palette-input');
const openBtn = document.getElementById('open-palette');
const listEl = document.getElementById('cmd-list');
let activeIdx = 0;
let current = [];

function scoreCmd(cmd, q) {
  if (!q) return 1;
  const lbl = cmd.label.toLowerCase();
  if (lbl.startsWith(q)) return 3;
  if (lbl.includes(q)) return 2;
  let qi = 0;
  for (let i = 0; i < lbl.length && qi < q.length; i++) if (lbl[i] === q[qi]) qi++;
  return qi === q.length ? 1 : 0;
}

function render() {
  const q = (input.value || '').trim().toLowerCase();
  current = CMDS
    .map(c => ({ c, sc: scoreCmd(c, q) }))
    .filter(x => x.sc > 0)
    .sort((a, b) => (Number(b.c.pinned) - Number(a.c.pinned)) || (b.sc - a.sc) || a.c.label.localeCompare(b.c.label))
    .map(x => x.c);
  if (activeIdx >= current.length) activeIdx = 0;
  if (activeIdx < 0) activeIdx = Math.max(0, current.length - 1);
  listEl.innerHTML = '';
  current.forEach((cmd, idx) => {
    const div = document.createElement('div');
    div.className = 'cmd-item' + (idx === activeIdx ? ' active' : '');
    div.dataset.cmdId = cmd.id;
    const nm = document.createElement('span'); nm.textContent = cmd.label;
    div.appendChild(nm);
    if (cmd.pinned) {
      const p = document.createElement('span'); p.className = 'pin'; p.textContent = 'PIN'; div.appendChild(p);
    }
    div.addEventListener('click', () => executeCmd(cmd));
    listEl.appendChild(div);
  });
}

function openPalette() { palette.hidden = false; input.value = ''; activeIdx = 0; render(); input.focus(); }
function closePalette() { palette.hidden = true; openBtn.focus(); }
function executeCmd(cmd) {
  if (!cmd) return;
  const li = document.createElement('li');
  li.textContent = `${cmd.id}: ${cmd.label}`;
  document.getElementById('cmd-history').appendChild(li);
  closePalette();
}

openBtn.addEventListener('click', openPalette);
input.addEventListener('input', () => { activeIdx = 0; render(); });
document.addEventListener('keydown', ev => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'k') { ev.preventDefault(); openPalette(); return; }
  if (palette.hidden) return;
  if (ev.key === 'Escape') { closePalette(); return; }
  if (ev.key === 'ArrowDown' && current.length) { ev.preventDefault(); activeIdx = (activeIdx + 1) % current.length; render(); }
  if (ev.key === 'ArrowUp' && current.length) { ev.preventDefault(); activeIdx = (activeIdx - 1 + current.length) % current.length; render(); }
  if (ev.key === 'Enter' && current.length) { ev.preventDefault(); executeCmd(current[activeIdx]); }
});
''',
        },
        "feature_js": '''(() => {
  const openBtn = document.getElementById('open-palette');
  const pal = document.getElementById('palette');
  const inp = document.getElementById('palette-input');
  const hist = document.getElementById('cmd-history');
  if (!openBtn || !pal || !inp || !hist) return { ok: false, reason: 'missing palette elements' };
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, bubbles: true }));
  if (pal.hidden) return { ok: false, reason: 'Ctrl+K did not open palette' };
  const items = [...document.querySelectorAll('.cmd-item')];
  if (items.length !== 6) return { ok: false, reason: 'expected 6 commands, got ' + items.length };
  // Pinned must be first (deploy, help)
  const firstId = items[0].dataset.cmdId;
  if (firstId !== 'deploy' && firstId !== 'help') return { ok: false, reason: 'pinned command not at top: ' + firstId };
  // ArrowUp wraps to last, ArrowDown wraps back to 0
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
  const activeUp = document.querySelector('.cmd-item.active');
  if (activeUp?.dataset.cmdId !== items[5].dataset.cmdId) return { ok: false, reason: 'ArrowUp wrap failed' };
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  if (!pal.hidden || hist.children.length !== 1) return { ok: false, reason: 'Enter did not execute & close' };
  openBtn.click();
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  if (!pal.hidden) return { ok: false, reason: 'Escape did not close' };
  return { ok: true, reason: 'ok' };
})()''',
    },
]

ALL_V31_TASKS: list[dict[str, Any]] = PYTHON_TASKS + HTML_TASKS
