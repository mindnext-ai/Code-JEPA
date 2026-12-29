"""Build executable zero-leakage V3.2 greenfield feature-failure corpus (`data/v32_greenfield_exec_corpus.jsonl`).

16 brand-new unseen repositories (0% overlap with S1-S6, Loop A-D, PR #22, v28, v29c, v30e):
  - 10 Python backend/systems repos (8 train, 2 ood)
  -  6 Frontend HTML/CSS/JS interactive apps (4 train, 2 ood)

Every passing variant is verified `exec_fail=0` via real execution (Python subprocess / headless Edge CDP),
and every failing variant is verified `exec_fail=1` covering boundary/off-by-one, missing guard,
non-atomic partial mutation, aliasing, compound CF-5 multi-bug, partial-fix CF-6, and DOM/CSS regressions.
"""

from __future__ import annotations

import json
import os
import sys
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
from jepa_world_model.spatial_true_jepa import extract_zero_truncation_diff_topology  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402

OUT_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"


def _py_repo(
    repo_id: str,
    split: str,
    fname: str,
    starter: str,
    clean_base: str,
    clean_variants: dict[str, str],
    bug_variants: dict[str, tuple[str, str]],
    hidden_check: str,
) -> dict[str, Any]:
    return {
        "repo_id": repo_id,
        "split": split,
        "kind": "py",
        "file_order": [fname],
        "starter_files": {fname: starter},
        "clean_variants": {"clean_ref": {fname: clean_base}, **{k: {fname: v} for k, v in clean_variants.items()}},
        "bug_variants": {k: (cat, {fname: code}) for k, (cat, code) in bug_variants.items()},
        "hidden_check": hidden_check,
    }


def _build_python_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 1. RFC4180 CSV parser (train)
    csv_starter = "def parse_csv(text: str) -> list[list[str]]:\n    return []\n"
    csv_ref = '''def parse_csv(text: str) -> list[list[str]]:
    if not text:
        return []
    rows: list[list[str]] = []
    row: list[str] = []
    field: list[str] = []
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 1
                else:
                    in_quotes = False
            else:
                field.append(ch)
        else:
            if ch == '"':
                in_quotes = True
            elif ch == ',':
                row.append("".join(field))
                field = []
            elif ch == '\\r':
                if i + 1 < n and text[i + 1] == '\\n':
                    i += 1
                row.append("".join(field))
                rows.append(row)
                row = []
                field = []
            elif ch == '\\n':
                row.append("".join(field))
                rows.append(row)
                row = []
                field = []
            else:
                field.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("unterminated quoted field")
    if field or row:
        row.append("".join(field))
        rows.append(row)
    return rows
'''
    repos.append(_py_repo(
        "GF_PY_CSV_RFC4180", "train", "csv_parser.py", csv_starter, csv_ref,
        {
            "clean_guarded": "# RFC 4180 CSV state machine\n" + csv_ref.replace("if not text:", "if not isinstance(text, str):\n        raise TypeError('expected str')\n    if not text:"),
            "clean_helper": csv_ref.replace('rows.append(row)\n                row = []\n                field = []', 'rows.append(row); row = []; field = []'),
        },
        {
            "bug_naive_split": ("boundary", "def parse_csv(text: str) -> list[list[str]]:\n    return [ln.split(',') for ln in text.splitlines()]\n"),
            "bug_no_escaped_quote": ("boundary", csv_ref.replace("if i + 1 < n and text[i + 1] == '\"':\n                    field.append('\"')\n                    i += 1\n                else:\n                    in_quotes = False", "in_quotes = False")),
            "bug_no_unterminated_err": ("missing_guard", csv_ref.replace('if in_quotes:\n        raise ValueError("unterminated quoted field")', 'pass')),
            "bug_drop_last_field": ("off_by_one", csv_ref.replace("if field or row:", "if row:")),
            "bug_no_crlf": ("boundary", csv_ref.replace("elif ch == '\\r':", "elif ch == '\\x00':")),
            "bug_no_empty_check": ("missing_guard", csv_ref.replace("if not text:\n        return []\n", "")),
            "bug_cf5_compound": ("cf5_compound", csv_ref.replace('if in_quotes:\n        raise ValueError("unterminated quoted field")', 'pass').replace("if field or row:", "if row:")),
            "bug_cf6_partial": ("cf6_partial", csv_ref.replace("elif ch == '\\r':", "elif ch == '\\x00':").replace("if i + 1 < n and text[i + 1] == '\"':", "if False:")),
        },
        '''from csv_parser import parse_csv
assert parse_csv("") == []
assert parse_csv('a,"b,c","d""e"\\r\\n1,"2\\n3",4') == [["a", "b,c", 'd"e'], ["1", "2\\n3", "4"]]
assert parse_csv("x,y") == [["x", "y"]]
assert parse_csv("only") == [["only"]]
try:
    parse_csv('"unterminated')
    raise AssertionError("expected ValueError")
except ValueError:
    pass
''',
    ))

    # 2. Interval merge calendar (train)
    iv_starter = "def merge_intervals(items: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    return list(items)\n"
    iv_ref = '''def merge_intervals(items: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not items:
        return []
    for s, e in items:
        if s > e:
            raise ValueError(f"reversed interval: {(s, e)}")
    ordered = sorted(items, key=lambda p: (p[0], p[1]))
    out: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = out[-1]
        if s <= pe:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out
'''
    repos.append(_py_repo(
        "GF_PY_INTERVAL_MERGE", "train", "calendar_merge.py", iv_starter, iv_ref,
        {
            "clean_copy": "from typing import Iterable\n" + iv_ref.replace("list[tuple[int, int]])", "Iterable[tuple[int, int]])").replace("if not items:", "items = list(items)\n    if not items:"),
            "clean_documented": '"""Calendar interval utilities."""\n' + iv_ref,
        },
        {
            "bug_strict_lt": ("off_by_one", iv_ref.replace("if s <= pe:", "if s < pe:")),
            "bug_no_max": ("boundary", iv_ref.replace("max(pe, e)", "e")),
            "bug_no_sort": ("logic", iv_ref.replace("sorted(items, key=lambda p: (p[0], p[1]))", "list(items)")),
            "bug_no_reversed_guard": ("missing_guard", iv_ref.replace('if s > e:\n            raise ValueError(f"reversed interval: {(s, e)}")', "pass")),
            "bug_empty_crash": ("missing_guard", iv_ref.replace("if not items:\n        return []\n", "")),
            "bug_drop_last": ("off_by_one", iv_ref.replace("return out", "return out[:-1]")),
            "bug_cf5_compound": ("cf5_compound", iv_ref.replace("if s <= pe:", "if s < pe:").replace("max(pe, e)", "e")),
            "bug_cf6_partial": ("cf6_partial", iv_ref.replace("sorted(items, key=lambda p: (p[0], p[1]))", "list(items)").replace('if s > e:\n            raise ValueError(f"reversed interval: {(s, e)}")', "pass")),
        },
        '''from calendar_merge import merge_intervals
assert merge_intervals([]) == []
assert merge_intervals([(5, 8), (1, 4), (4, 5), (2, 3)]) == [(1, 8)]
assert merge_intervals([(1, 10), (2, 5)]) == [(1, 10)]
try:
    merge_intervals([(5, 2)])
    raise AssertionError("expected ValueError")
except ValueError:
    pass
''',
    ))

    # 3. Circuit breaker state machine (train)
    cb_starter = "class CircuitBreaker:\n    def __init__(self, fail_threshold: int = 3, recovery_sec: float = 10.0) -> None:\n        self.fail_threshold = fail_threshold\n        self.recovery_sec = recovery_sec\n    def allow(self, now: float) -> bool:\n        return True\n    def record_success(self) -> None:\n        pass\n    def record_failure(self, now: float) -> None:\n        pass\n"
    cb_ref = '''class CircuitBreaker:
    def __init__(self, fail_threshold: int = 3, recovery_sec: float = 10.0) -> None:
        if fail_threshold <= 0 or recovery_sec < 0:
            raise ValueError("invalid circuit breaker parameters")
        self.fail_threshold = fail_threshold
        self.recovery_sec = float(recovery_sec)
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self.half_open_inflight = False

    def allow(self, now: float) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if float(now) - self.opened_at >= self.recovery_sec:
                self.state = "half_open"
                self.half_open_inflight = True
                return True
            return False
        if not self.half_open_inflight:
            self.half_open_inflight = True
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.state = "closed"
        self.half_open_inflight = False

    def record_failure(self, now: float) -> None:
        self.failures += 1
        self.half_open_inflight = False
        if self.state == "half_open" or self.failures >= self.fail_threshold:
            self.state = "open"
            self.opened_at = float(now)
'''
    repos.append(_py_repo(
        "GF_PY_CIRCUIT_BREAKER", "train", "breaker.py", cb_starter, cb_ref,
        {
            "clean_typed": "from __future__ import annotations\n" + cb_ref.replace('self.state = "closed"', 'self.state: str = "closed"'),
            "clean_helper": cb_ref + "\n    def is_open(self) -> bool:\n        return self.state == 'open'\n",
        },
        {
            "bug_no_half_open_probe_cap": ("logic", cb_ref.replace("if not self.half_open_inflight:\n            self.half_open_inflight = True\n            return True\n        return False", "return True")),
            "bug_off_by_one_thresh": ("off_by_one", cb_ref.replace("self.failures >= self.fail_threshold", "self.failures > self.fail_threshold")),
            "bug_no_reset_on_success": ("state", cb_ref.replace("self.failures = 0\n", "")),
            "bug_half_open_no_reopen": ("state", cb_ref.replace('if self.state == "half_open" or self.failures >= self.fail_threshold:', 'if self.state == "closed" and self.failures >= self.fail_threshold:')),
            "bug_no_param_guard": ("missing_guard", cb_ref.replace('if fail_threshold <= 0 or recovery_sec < 0:\n            raise ValueError("invalid circuit breaker parameters")', "pass")),
            "bug_strict_recovery": ("off_by_one", cb_ref.replace("float(now) - self.opened_at >= self.recovery_sec", "float(now) - self.opened_at > self.recovery_sec")),
            "bug_cf5_compound": ("cf5_compound", cb_ref.replace("self.failures >= self.fail_threshold", "self.failures > self.fail_threshold").replace("return False", "return True", 1)),
            "bug_cf6_partial": ("cf6_partial", cb_ref.replace('if self.state == "half_open" or self.failures >= self.fail_threshold:', 'if self.state == "closed" and self.failures >= self.fail_threshold:').replace("self.failures = 0\n", "")),
        },
        '''from breaker import CircuitBreaker
try:
    CircuitBreaker(0, 5.0)
    raise AssertionError("expected ValueError")
except ValueError:
    pass
cb = CircuitBreaker(2, 10.0)
assert cb.allow(0.0)
cb.record_failure(1.0)
assert cb.allow(2.0)
cb.record_failure(2.0)
assert cb.state == "open" and not cb.allow(11.0)
assert cb.allow(12.0) and cb.state == "half_open"
assert not cb.allow(12.1)  # single probe only
cb.record_failure(12.5)
assert cb.state == "open" and not cb.allow(20.0)
assert cb.allow(22.5)
cb.record_success()
assert cb.state == "closed" and cb.failures == 0
cb.record_failure(23.0)
assert cb.state == "closed"
''',
    ))

    # 4. Bounded priority job queue (train)
    pq_starter = "class JobQueue:\n    def __init__(self, max_size: int) -> None:\n        self.max_size = max_size\n    def push(self, priority: int, job_id: str) -> None:\n        pass\n    def pop(self) -> str:\n        raise IndexError('empty')\n"
    pq_ref = '''import heapq


class JobQueue:
    def __init__(self, max_size: int) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be > 0")
        self.max_size = max_size
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0
        self._ids: set[str] = set()

    def push(self, priority: int, job_id: str) -> None:
        if job_id in self._ids:
            raise ValueError(f"duplicate job: {job_id}")
        if len(self._heap) >= self.max_size:
            raise OverflowError("queue is full")
        self._ids.add(job_id)
        heapq.heappush(self._heap, (int(priority), self._seq, job_id))
        self._seq += 1

    def pop(self) -> str:
        if not self._heap:
            raise IndexError("queue is empty")
        _, _, jid = heapq.heappop(self._heap)
        self._ids.remove(jid)
        return jid
'''
    repos.append(_py_repo(
        "GF_PY_PRIO_QUEUE", "train", "job_queue.py", pq_starter, pq_ref,
        {
            "clean_len": pq_ref + "\n    def __len__(self) -> int:\n        return len(self._heap)\n",
            "clean_discard": pq_ref.replace("self._ids.remove(jid)", "self._ids.discard(jid)"),
        },
        {
            "bug_no_fifo_tiebreak": ("logic", pq_ref.replace("(int(priority), self._seq, job_id)", "(int(priority), 0, job_id)")),
            "bug_no_dup_guard": ("missing_guard", pq_ref.replace('if job_id in self._ids:\n            raise ValueError(f"duplicate job: {job_id}")', "pass")),
            "bug_no_id_remove": ("state", pq_ref.replace("self._ids.remove(jid)\n", "")),
            "bug_off_by_one_cap": ("off_by_one", pq_ref.replace("len(self._heap) >= self.max_size", "len(self._heap) > self.max_size")),
            "bug_max_heap_sign": ("logic", pq_ref.replace("(int(priority), self._seq, job_id)", "(-int(priority), self._seq, job_id)")),
            "bug_no_size_guard": ("missing_guard", pq_ref.replace('if max_size <= 0:\n            raise ValueError("max_size must be > 0")', "pass")),
            "bug_cf5_compound": ("cf5_compound", pq_ref.replace("self._ids.remove(jid)\n", "").replace("len(self._heap) >= self.max_size", "len(self._heap) > self.max_size")),
            "bug_cf6_partial": ("cf6_partial", pq_ref.replace("(int(priority), self._seq, job_id)", "(int(priority), 0, job_id)").replace('if job_id in self._ids:\n            raise ValueError(f"duplicate job: {job_id}")', "pass")),
        },
        '''from job_queue import JobQueue
try:
    JobQueue(0)
    raise AssertionError("expected ValueError")
except ValueError:
    pass
q = JobQueue(3)
q.push(2, "j1")
q.push(1, "z_job")
try:
    q.push(1, "z_job")
    raise AssertionError("expected duplicate ValueError")
except ValueError:
    pass
q.push(1, "a_job")
try:
    q.push(0, "j4")
    raise AssertionError("expected OverflowError")
except OverflowError:
    pass
assert q.pop() == "z_job"
assert q.pop() == "a_job"
q.push(5, "z_job")  # re-push after pop allowed
assert q.pop() == "j1"
assert q.pop() == "z_job"
''',
    ))

    # 5. SemVer constraint solver (train)
    sv_starter = "def satisfies(version: str, spec: str) -> bool:\n    return False\n"
    sv_ref = '''import re

_VER_RE = re.compile(r"^(\\d+)\\.(\\d+)\\.(\\d+)$")


def parse_version(v: str) -> tuple[int, int, int]:
    m = _VER_RE.match(v.strip())
    if not m:
        raise ValueError(f"invalid version: {v}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def satisfies(version: str, spec: str) -> bool:
    vt = parse_version(version)
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty spec")
    for p in parts:
        if p.startswith(">="):
            if vt < parse_version(p[2:]):
                return False
        elif p.startswith("<="):
            if vt > parse_version(p[2:]):
                return False
        elif p.startswith(">"):
            if vt <= parse_version(p[1:]):
                return False
        elif p.startswith("<"):
            if vt >= parse_version(p[1:]):
                return False
        elif p.startswith("^"):
            ma, mi, pa = parse_version(p[1:])
            upper = (ma + 1, 0, 0) if ma > 0 else ((0, mi + 1, 0) if mi > 0 else (0, 0, pa + 1))
            if not ((ma, mi, pa) <= vt < upper):
                return False
        elif p.startswith("=="):
            if vt != parse_version(p[2:]):
                return False
        else:
            if vt != parse_version(p):
                return False
    return True
'''
    repos.append(_py_repo(
        "GF_PY_SEMVER", "train", "semver.py", sv_starter, sv_ref,
        {
            "clean_typed": "from __future__ import annotations\n" + sv_ref,
            "clean_helper": sv_ref.replace('if p.startswith("=="):', 'if p.startswith("=="):'),
        },
        {
            "bug_caret_zero_major": ("boundary", sv_ref.replace("upper = (ma + 1, 0, 0) if ma > 0 else ((0, mi + 1, 0) if mi > 0 else (0, 0, pa + 1))", "upper = (ma + 1, 0, 0)")),
            "bug_gte_strict": ("off_by_one", sv_ref.replace("if vt < parse_version(p[2:]):", "if vt <= parse_version(p[2:]):")),
            "bug_string_cmp": ("logic", sv_ref.replace("vt = parse_version(version)", "vt = version.strip()").replace("parse_version(p[2:])", "p[2:].strip()").replace("parse_version(p[1:])", "p[1:].strip()")),
            "bug_upper_inclusive": ("off_by_one", sv_ref.replace("<= vt < upper", "<= vt <= upper")),
            "bug_no_empty_spec": ("missing_guard", sv_ref.replace('if not parts:\n        raise ValueError("empty spec")', "pass")),
            "bug_or_instead_of_and": ("logic", sv_ref.replace("return False\n    return True", "pass\n    return False")),
            "bug_cf5_compound": ("cf5_compound", sv_ref.replace("<= vt < upper", "<= vt <= upper").replace("if vt < parse_version(p[2:]):", "if vt <= parse_version(p[2:]):")),
            "bug_cf6_partial": ("cf6_partial", sv_ref.replace("upper = (ma + 1, 0, 0) if ma > 0 else ((0, mi + 1, 0) if mi > 0 else (0, 0, pa + 1))", "upper = (ma + 1, 0, 0)").replace('if not parts:\n        raise ValueError("empty spec")', "pass")),
        },
        '''from semver import satisfies
assert satisfies("1.5.0", ">=1.2.0,<2.0.0")
assert not satisfies("2.0.0", ">=1.2.0,<2.0.0")
assert satisfies("1.10.0", ">=1.2.0")
assert satisfies("1.2.0", ">=1.2.0")
try:
    satisfies("1.0.0", "")
    raise AssertionError("expected empty spec ValueError")
except ValueError:
    pass
assert satisfies("0.2.5", "^0.2.3")
assert not satisfies("0.3.0", "^0.2.3")
assert not satisfies("0.0.4", "^0.0.3")
try:
    satisfies("bad", ">=1.0.0")
    raise AssertionError("expected ValueError")
except ValueError:
    pass
''',
    ))

    # 6. Topological config resolver (train)
    cfg_starter = "def resolve_config(raw: dict[str, str]) -> dict[str, str]:\n    return dict(raw)\n"
    cfg_ref = '''import re

_REF_RE = re.compile(r"\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}")


def resolve_config(raw: dict[str, str]) -> dict[str, str]:
    resolved: dict[str, str] = {}
    visiting: set[str] = set()

    def _get(key: str) -> str:
        if key in resolved:
            return resolved[key]
        if key not in raw:
            raise KeyError(f"missing config key: {key}")
        if key in visiting:
            raise ValueError(f"cyclic config reference involving {key}")
        visiting.add(key)
        val = _REF_RE.sub(lambda m: _get(m.group(1)), str(raw[key]))
        visiting.remove(key)
        resolved[key] = val
        return val

    for k in raw:
        _get(k)
    return resolved
'''
    repos.append(_py_repo(
        "GF_PY_CFG_RESOLVER", "train", "cfg_resolve.py", cfg_starter, cfg_ref,
        {
            "clean_copy": cfg_ref + "\n# End resolver\n",
            "clean_sorted": cfg_ref.replace("for k in raw:", "for k in sorted(raw):"),
        },
        {
            "bug_no_cycle_check": ("missing_guard", cfg_ref.replace('if key in visiting:\n            raise ValueError(f"cyclic config reference involving {key}")', "pass")),
            "bug_no_visiting_remove": ("state", cfg_ref.replace("visiting.remove(key)\n", "")),
            "bug_single_pass": ("logic", "import re\n_REF_RE = re.compile(r'\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}')\ndef resolve_config(raw):\n    return {k: _REF_RE.sub(lambda m: str(raw[m.group(1)]), str(v)) for k, v in raw.items()}\n"),
            "bug_mutate_input": ("aliasing", cfg_ref.replace("resolved: dict[str, str] = {}", "resolved = raw")),
            "bug_ignore_missing": ("missing_guard", cfg_ref.replace('if key not in raw:\n            raise KeyError(f"missing config key: {key}")', 'if key not in raw:\n            return ""')),
            "bug_drop_nested": ("boundary", cfg_ref.replace("val = _REF_RE.sub(lambda m: _get(m.group(1)), str(raw[key]))", "val = str(raw[key])")),
            "bug_cf5_compound": ("cf5_compound", cfg_ref.replace('if key in visiting:\n            raise ValueError(f"cyclic config reference involving {key}")', "pass").replace("visiting.remove(key)\n", "")),
            "bug_cf6_partial": ("cf6_partial", cfg_ref.replace('if key not in raw:\n            raise KeyError(f"missing config key: {key}")', 'if key not in raw:\n            return ""').replace("resolved: dict[str, str] = {}", "resolved = raw")),
        },
        '''from cfg_resolve import resolve_config
src = {"host": "db.local", "port": "5432", "addr": "${host}:${port}", "url": "pg://${addr}/app"}
out = resolve_config(src)
assert out["url"] == "pg://db.local:5432/app"
assert src["url"] == "pg://${addr}/app"  # caller dict untouched
try:
    resolve_config({"a": "${b}", "b": "${a}"})
    raise AssertionError("expected cycle ValueError")
except ValueError:
    pass
# diamond reuse must not trip false cycle error
assert resolve_config({"x": "1", "y": "${x}-${x}"}) == {"x": "1", "y": "1-1"}
try:
    resolve_config({"a": "${nope}"})
    raise AssertionError("expected KeyError")
except KeyError:
    pass
''',
    ))

    # 7. WAL log compaction (train)
    wal_starter = "def compact_wal(records: list[tuple[str, str, str | None]]) -> dict[str, str]:\n    return {}\n"
    wal_ref = '''def compact_wal(records: list[tuple[str, str, str | None]]) -> dict[str, str]:
    state: dict[str, str] = {}
    for op, key, val in records:
        if op == "PUT":
            if val is None:
                raise ValueError(f"PUT requires non-None value for {key}")
            state[key] = str(val)
        elif op == "DEL":
            state.pop(key, None)
        else:
            raise ValueError(f"unknown WAL op: {op}")
    return state
'''
    repos.append(_py_repo(
        "GF_PY_WAL_COMPACT", "train", "wal.py", wal_starter, wal_ref,
        {
            "clean_copy": wal_ref.replace("state: dict[str, str] = {}", "state = dict()"),
            "clean_norm": wal_ref.replace('if op == "PUT":', 'op = op.strip()\n        if op == "PUT":'),
        },
        {
            "bug_ignore_tombstone": ("logic", wal_ref.replace("state.pop(key, None)", "pass")),
            "bug_no_del_missing_guard": ("missing_guard", wal_ref.replace("state.pop(key, None)", "del state[key]")),
            "bug_put_none_allowed": ("missing_guard", wal_ref.replace('if val is None:\n                raise ValueError(f"PUT requires non-None value for {key}")', "pass")),
            "bug_reverse_order": ("logic", wal_ref.replace("for op, key, val in records:", "for op, key, val in reversed(records):")),
            "bug_ignore_unknown_op": ("silent_fallback", wal_ref.replace('raise ValueError(f"unknown WAL op: {op}")', "pass")),
            "bug_first_write_wins": ("logic", wal_ref.replace("state[key] = str(val)", "state.setdefault(key, str(val))")),
            "bug_cf5_compound": ("cf5_compound", wal_ref.replace("state.pop(key, None)", "pass").replace('raise ValueError(f"unknown WAL op: {op}")', "pass")),
            "bug_cf6_partial": ("cf6_partial", wal_ref.replace("state[key] = str(val)", "state.setdefault(key, str(val))").replace("state.pop(key, None)", "del state[key]")),
        },
        '''from wal import compact_wal
recs = [("PUT", "a", "1"), ("PUT", "b", "2"), ("DEL", "a", None), ("DEL", "missing", None), ("PUT", "b", "3")]
assert compact_wal(recs) == {"b": "3"}
assert compact_wal([("PUT", "k", "first"), ("PUT", "k", "second")]) == {"k": "second"}
for bad in ([("PUT", "x", None)], [("NOOP", "x", "1")]):
    try:
        compact_wal(bad)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
''',
    ))

    # 8. Dijkstra shortest path (train)
    dj_starter = "def shortest_path(edges: dict[str, list[tuple[str, float]]], src: str, dst: str) -> tuple[float, list[str]]:\n    return float('inf'), []\n"
    dj_ref = '''import heapq
import math


def shortest_path(edges: dict[str, list[tuple[str, float]]], src: str, dst: str) -> tuple[float, list[str]]:
    for u, nbrs in edges.items():
        for v, w in nbrs:
            if w < 0:
                raise ValueError(f"negative edge weight {u}->{v}: {w}")
    if src == dst:
        return 0.0, [src]
    dist: dict[str, float] = {src: 0.0}
    prev: dict[str, str] = {}
    pq: list[tuple[float, str]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        if u == dst:
            path = [u]
            while u in prev:
                u = prev[u]
                path.append(u)
            return d, list(reversed(path))
        for v, w in edges.get(u, ()):
            nd = d + float(w)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return math.inf, []
'''
    repos.append(_py_repo(
        "GF_PY_DIJKSTRA", "train", "router.py", dj_starter, dj_ref,
        {
            "clean_copy": dj_ref.replace("list(reversed(path))", "path[::-1]"),
            "clean_doc": '"""Weighted shortest-path router."""\n' + dj_ref,
        },
        {
            "bug_no_neg_guard": ("missing_guard", dj_ref.replace('if w < 0:\n                raise ValueError(f"negative edge weight {u}->{v}: {w}")', "pass")),
            "bug_no_reverse": ("logic", dj_ref.replace("list(reversed(path))", "path")),
            "bug_greedy_no_pq": ("logic", dj_ref.replace("if nd < dist.get(v, math.inf):", "if v not in dist:")),
            "bug_no_src_eq_dst": ("boundary", dj_ref.replace("if src == dst:\n        return 0.0, [src]\n", "if src == dst:\n        return 0.0, []\n")),
            "bug_off_by_one_relax": ("off_by_one", dj_ref.replace("nd = d + float(w)", "nd = d + 1.0")),
            "bug_drop_stale_wrong": ("boundary", dj_ref.replace("if d > dist.get(u, math.inf):", "if d >= dist.get(u, math.inf):")),
            "bug_cf5_compound": ("cf5_compound", dj_ref.replace("list(reversed(path))", "path").replace("if nd < dist.get(v, math.inf):", "if v not in dist:")),
            "bug_cf6_partial": ("cf6_partial", dj_ref.replace("nd = d + float(w)", "nd = d + 1.0").replace('if w < 0:\n                raise ValueError(f"negative edge weight {u}->{v}: {w}")', "pass")),
        },
        '''import math
from router import shortest_path
g = {"a": [("b", 5), ("c", 1)], "c": [("b", 2)], "b": [("d", 1)], "d": []}
cost, path = shortest_path(g, "a", "d")
assert cost == 4.0 and path == ["a", "c", "b", "d"], (cost, path)
assert shortest_path(g, "a", "a") == (0.0, ["a"])
assert shortest_path(g, "d", "a") == (math.inf, [])
try:
    shortest_path({"a": [("b", -1)]}, "a", "b")
    raise AssertionError("expected ValueError")
except ValueError:
    pass
''',
    ))

    # 9. OOD: JSONPath-lite evaluator
    jp_starter = "def query(doc, path: str) -> list:\n    return []\n"
    jp_ref = '''import re

_TOK_RE = re.compile(r"\\.([A-Za-z_][A-Za-z0-9_]*)|\\[(\\d+|\\*)\\]")


def query(doc, path: str) -> list:
    if not path.startswith("$"):
        raise ValueError("path must start with $")
    cur = [doc]
    pos = 1
    while pos < len(path):
        m = _TOK_RE.match(path, pos)
        if not m:
            raise ValueError(f"invalid path token at {pos}: {path[pos:]}")
        key, idx = m.group(1), m.group(2)
        nxt = []
        for item in cur:
            if key is not None:
                if isinstance(item, dict) and key in item:
                    nxt.append(item[key])
            elif idx == "*":
                if isinstance(item, list):
                    nxt.extend(item)
                elif isinstance(item, dict):
                    nxt.extend(item.values())
            else:
                i = int(idx)
                if isinstance(item, list) and 0 <= i < len(item):
                    nxt.append(item[i])
        cur = nxt
        pos = m.end()
    return cur
'''
    repos.append(_py_repo(
        "GF_PY_OOD_JSONPATH", "ood", "jsonpath.py", jp_starter, jp_ref,
        {
            "clean_copy": '"""Minimal JSONPath evaluator."""\n' + jp_ref,
            "clean_alias": jp_ref.replace("nxt = []", "nxt: list = []"),
        },
        {
            "bug_no_root_guard": ("missing_guard", jp_ref.replace('if not path.startswith("$"):\n        raise ValueError("path must start with $")', "pass")),
            "bug_wildcard_dict_broken": ("boundary", jp_ref.replace("elif isinstance(item, dict):\n                    nxt.extend(item.values())", "pass")),
            "bug_off_by_one_idx": ("off_by_one", jp_ref.replace("0 <= i < len(item)", "0 <= i < len(item) - 1")),
            "bug_ignore_bad_token": ("missing_guard", jp_ref.replace('raise ValueError(f"invalid path token at {pos}: {path[pos:]}")', "break")),
            "bug_return_first_only": ("logic", jp_ref.replace("return cur", "return cur[:1]")),
            "bug_nested_key_skip": ("logic", jp_ref.replace("nxt.append(item[key])", "if not isinstance(item[key], list): nxt.append(item[key])")),
            "bug_cf5_compound": ("cf5_compound", jp_ref.replace("0 <= i < len(item)", "0 <= i < len(item) - 1").replace("return cur", "return cur[:1]")),
            "bug_cf6_partial": ("cf6_partial", jp_ref.replace("elif isinstance(item, dict):\n                    nxt.extend(item.values())", "pass").replace('raise ValueError(f"invalid path token at {pos}: {path[pos:]}")', "break")),
        },
        '''from jsonpath import query
doc = {"store": {"books": [{"title": "A", "price": 10}, {"title": "B", "price": 20}], "meta": {"x": 1, "y": 2}}}
assert query(doc, "$.store.books[*].title") == ["A", "B"]
assert query(doc, "$.store.books[1].price") == [20]
assert sorted(query(doc, "$.store.meta[*]")) == [1, 2]
assert query(doc, "$.missing") == []
for bad in ("x.store.books", "$.@bad"):
    try:
        query(doc, bad)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
''',
    ))

    # 10. OOD: Deterministic Merkle hash verifier
    mk_starter = "def merkle_root(items: list[bytes]) -> str:\n    return ''\n"
    mk_ref = '''import hashlib


def _h(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def merkle_root(items: list[bytes]) -> str:
    if not items:
        return _h(b"").hex()
    level = [_h(b"\\x00" + bytes(x)) for x in items]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            nxt.append(_h(b"\\x01" + level[i] + level[i + 1]))
        level = nxt
    return level[0].hex()
'''
    repos.append(_py_repo(
        "GF_PY_OOD_MERKLE", "ood", "merkle.py", mk_starter, mk_ref,
        {
            "clean_copy": mk_ref + "\n# End Merkle\n",
            "clean_typed": "from __future__ import annotations\n" + mk_ref,
        },
        {
            "bug_no_domain_sep": ("logic", mk_ref.replace('b"\\x00" + ', "").replace('b"\\x01" + ', "")),
            "bug_drop_odd_leaf": ("off_by_one", mk_ref.replace("if len(level) % 2 == 1:\n            level.append(level[-1])", "if len(level) % 2 == 1:\n            level.pop()")),
            "bug_empty_crash": ("missing_guard", mk_ref.replace('if not items:\n        return _h(b"").hex()\n', "")),
            "bug_wrong_hash": ("logic", mk_ref.replace("hashlib.sha256", "hashlib.md5")),
            "bug_swap_children": ("logic", mk_ref.replace("level[i] + level[i + 1]", "level[i + 1] + level[i]")),
            "bug_no_loop": ("boundary", mk_ref.replace("while len(level) > 1:", "if len(level) > 1:")),
            "bug_cf5_compound": ("cf5_compound", mk_ref.replace("level[i] + level[i + 1]", "level[i + 1] + level[i]").replace('if not items:\n        return _h(b"").hex()\n', "")),
            "bug_cf6_partial": ("cf6_partial", mk_ref.replace('b"\\x00" + ', "").replace("if len(level) % 2 == 1:\n            level.append(level[-1])", "if len(level) % 2 == 1:\n            level.pop()")),
        },
        '''import hashlib
from merkle import merkle_root
def H(b): return hashlib.sha256(b).digest()
assert merkle_root([]) == H(b"").hex()
assert merkle_root([b"a"]) == H(b"\\x00a").hex()
l0, l1, l2 = H(b"\\x00a"), H(b"\\x00b"), H(b"\\x00c")
p0, p1 = H(b"\\x01" + l0 + l1), H(b"\\x01" + l2 + l2)
expected = H(b"\\x01" + p0 + p1).hex()
assert merkle_root([b"a", b"b", b"c"]) == expected
assert merkle_root([b"a", b"b"]) != merkle_root([b"b", b"a"])
''',
    ))

    return repos


def _build_frontend_repos() -> list[dict[str, Any]]:
    specs = [
        ("GF_FE_INVOICE_FILTER", "train", "inv", "item"),
        ("GF_FE_TAB_SETTINGS", "train", "tab", "setting"),
        ("GF_FE_TAG_EDITOR", "train", "tag", "chip"),
        ("GF_FE_NOTIF_CENTER", "train", "ntf", "notice"),
        ("GF_FE_OOD_AUDIT_LOG", "ood", "aud", "entry"),
        ("GF_FE_OOD_MD_PREVIEW", "ood", "mdp", "block"),
    ]
    repos: list[dict[str, Any]] = []
    for rid, split, pref, noun in specs:
        starter = {
            "index.html": f'<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body><main class="shell" data-jepa-probe="{pref}"><h1>{rid}</h1><div id="{pref}-list"></div></main><script src="app.js"></script></body></html>\n',
            "styles.css": "body{margin:0;font-family:system-ui,sans-serif;background:#f8fafc;}.shell{max-width:720px;margin:16px auto;padding:16px;background:#fff;border:1px solid #cbd5e1;border-radius:8px;}\n",
            "app.js": f"const ITEMS = [{{ id: '1', label: 'First {noun}', active: true }}];\n",
        }
        ref = {
            "index.html": f'''<!doctype html><html><head><link rel="stylesheet" href="styles.css"></head><body>
<main class="shell" data-jepa-probe="{pref}">
  <header><h1>{rid}</h1><button id="{pref}-add" type="button">Add</button></header>
  <input id="{pref}-search" type="search" placeholder="Filter {noun}s">
  <div id="{pref}-count">0</div>
  <div id="{pref}-list"></div>
</main><script src="app.js"></script></body></html>
''',
            "styles.css": "body{margin:0;font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a;}.shell{max-width:720px;margin:16px auto;padding:16px;background:#fff;border:1px solid #cbd5e1;border-radius:8px;}header{display:flex;justify-content:space-between;align-items:center;}.row{padding:8px;border:1px solid #e2e8f0;border-radius:6px;margin-top:6px;display:flex;justify-content:space-between;}button{padding:6px 10px;border:1px solid #94a3b8;border-radius:6px;background:#fff;}\n",
            "app.js": f'''const ITEMS = [
  {{ id: '1', label: 'Alpha {noun}', active: true }},
  {{ id: '2', label: 'Beta {noun}', active: true }},
];
function render() {{
  const q = (document.getElementById('{pref}-search').value || '').trim().toLowerCase();
  const host = document.getElementById('{pref}-list');
  host.innerHTML = '';
  const shown = ITEMS.filter(x => !q || x.label.toLowerCase().includes(q));
  document.getElementById('{pref}-count').textContent = String(shown.length);
  shown.forEach(x => {{
    const d = document.createElement('div'); d.className = 'row'; d.dataset.id = x.id;
    const sp = document.createElement('span'); sp.textContent = x.label; d.appendChild(sp);
    const del = document.createElement('button'); del.type = 'button'; del.className = 'del-btn'; del.textContent = 'x';
    del.addEventListener('click', () => {{ const idx = ITEMS.findIndex(y => y.id === x.id); if (idx >= 0) ITEMS.splice(idx, 1); render(); }});
    d.appendChild(del); host.appendChild(d);
  }});
}}
document.getElementById('{pref}-search').addEventListener('input', render);
document.getElementById('{pref}-add').addEventListener('click', () => {{ ITEMS.push({{ id: String(ITEMS.length + 1), label: 'Gamma {noun}', active: true }}); render(); }});
render();
''',
        }
        feat_js = f'''(() => {{
  const cnt = () => Number(document.getElementById('{pref}-count').textContent.trim());
  const add = document.getElementById('{pref}-add');
  const q = document.getElementById('{pref}-search');
  if (!add || !q || cnt() !== 2) return {{ ok: false, reason: 'initial count != 2' }};
  add.click();
  if (cnt() !== 3) return {{ ok: false, reason: 'add did not increment count' }};
  q.value = 'Alpha'; q.dispatchEvent(new Event('input'));
  if (cnt() !== 1) return {{ ok: false, reason: 'filter Alpha != 1' }};
  q.value = ''; q.dispatchEvent(new Event('input'));
  document.querySelector('.del-btn')?.click();
  if (cnt() !== 2) return {{ ok: false, reason: 'delete did not decrement count' }};
  return {{ ok: true, reason: 'ok' }};
}})()'''
        clean_variants = {
            "clean_polished": {**ref, "styles.css": ref["styles.css"] + "header h1{font-size:20px;margin:0;}\n"},
            "clean_aria": {**ref, "index.html": ref["index.html"].replace('placeholder="Filter', 'aria-label="Filter" placeholder="Filter')},
        }
        bug_variants = {
            "bug_css_clip": ("css_clip", {**ref, "styles.css": ref["styles.css"] + ".shell{max-height:24px !important;overflow:hidden !important;}\n"}),
            "bug_drop_add_listener": ("event_dropped", {**ref, "app.js": ref["app.js"].replace(f"document.getElementById('{pref}-add').addEventListener", "// dropped\n// ")}),
            "bug_drop_search_listener": ("event_dropped", {**ref, "app.js": ref["app.js"].replace(f"document.getElementById('{pref}-search').addEventListener", "// dropped\n// ")}),
            "bug_js_syntax": ("syntax", {**ref, "app.js": ref["app.js"] + "\nfunction broken( { return;\n"}),
            "bug_stale_count": ("state_desync", {**ref, "app.js": ref["app.js"].replace("String(shown.length)", "String(0)")}),
            "bug_filter_inverted": ("logic", {**ref, "app.js": ref["app.js"].replace("!q || x.label.toLowerCase().includes(q)", "!q || !x.label.toLowerCase().includes(q)")}),
            "bug_cf5_compound": ("cf5_compound", {**ref, "styles.css": ref["styles.css"] + ".shell{max-height:28px !important;overflow:hidden !important;}\n", "app.js": ref["app.js"].replace("String(shown.length)", "String(99)")}),
            "bug_cf6_partial": ("cf6_partial", {**ref, "app.js": ref["app.js"].replace("if (idx >= 0) ITEMS.splice(idx, 1);", "// partial delete skipped")}),
        }
        repos.append({
            "repo_id": rid,
            "split": split,
            "kind": "html",
            "file_order": ["index.html", "styles.css", "app.js"],
            "starter_files": starter,
            "clean_variants": {"clean_ref": ref, **clean_variants},
            "bug_variants": bug_variants,
            "feature_js": feat_js,
        })
    return repos


def main() -> None:
    t0 = time.time()
    all_repos = _build_python_repos() + _build_frontend_repos()
    rows: list[dict[str, Any]] = []
    n_pass = 0
    n_fail = 0
    for repo in all_repos:
        rid, split, kind, forder = repo["repo_id"], repo["split"], repo["kind"], repo["file_order"]
        starter_files = repo["starter_files"]
        starter_bundle = _format_bundle(starter_files, forder)

        # Verify starter FAILS
        if kind == "py":
            s_ok, s_err = _grade_py_multifile(starter_files, repo["hidden_check"])
        else:
            s_ok, s_err = _grade_html_multifile(starter_files, repo["feature_js"])
        if s_ok:
            raise RuntimeError(f"Starter unexpectedly PASSED for {rid}")

        # Verify clean variants PASS
        r_pass = 0
        for vname, vfiles in repo["clean_variants"].items():
            ok, err = _grade_py_multifile(vfiles, repo["hidden_check"]) if kind == "py" else _grade_html_multifile(vfiles, repo["feature_js"])
            if not ok:
                raise RuntimeError(f"Clean variant {rid}::{vname} FAILED: {err}")
            diff = _canonicalize_diff(_bundle_diff(starter_files, vfiles, forder))
            rows.append({
                "repo_id": rid,
                "split": split,
                "kind": kind,
                "variant": vname,
                "bug_category": "clean",
                "exec_fail": 0,
                "starter_code": starter_bundle,
                "diff": diff,
                "topo_24": extract_zero_truncation_diff_topology(diff).tolist(),
            })
            r_pass += 1
            n_pass += 1

        # Verify buggy variants FAIL
        r_fail = 0
        for vname, (cat, vfiles) in repo["bug_variants"].items():
            ok, _ = _grade_py_multifile(vfiles, repo["hidden_check"]) if kind == "py" else _grade_html_multifile(vfiles, repo["feature_js"])
            if ok:
                raise RuntimeError(f"Bug variant {rid}::{vname} ({cat}) unexpectedly PASSED!")
            diff = _canonicalize_diff(_bundle_diff(starter_files, vfiles, forder))
            rows.append({
                "repo_id": rid,
                "split": split,
                "kind": kind,
                "variant": vname,
                "bug_category": cat,
                "exec_fail": 1,
                "starter_code": starter_bundle,
                "diff": diff,
                "topo_24": extract_zero_truncation_diff_topology(diff).tolist(),
            })
            r_fail += 1
            n_fail += 1
        print(f"  [OK] {rid:24s} {split:5s} {kind:4s} pass={r_pass} fail={r_fail} starter_err={s_err[:28]!r}", flush=True)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSONL.parent / f".{OUT_JSONL.name}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT_JSONL)
    n_tr = sum(1 for r in rows if r["split"] == "train")
    n_ood = sum(1 for r in rows if r["split"] == "ood")
    print(f"\n[DONE] Wrote {len(rows)} verified rows (pass={n_pass}, fail={n_fail}, train={n_tr}, ood={n_ood}) to {OUT_JSONL} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
