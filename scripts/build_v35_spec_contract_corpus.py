"""Build executable zero-leakage V3.5 Spec/Contract-Aware corpus (`data/v35_spec_contract_exec_corpus.jsonl`).

Combines:
  1. All 16 `V3.2` single-file repos (176 rows) and all 12 `V3.4` 3-file repos (126 rows),
     preserving exact `split` (`train`/`ood`), `starter_code`, `diff`, `exec_fail`, `topo_24`,
     with authentic natural-language `spec_text` derived strictly from each repo's public API/UI.
     Pure-computation repos (`MF_PY_RBAC_POLICY`, `GF_PY_OOD_MERKLE`) honestly do NOT demand raising errors.
  2. 8 brand-new 3-file Spec-Contract training repos (`split="train"` ONLY, 0% overlap with
     `V3.2 OOD`, `V3.4 OOD`, and `ALL_V31_TASKS` `Live72`):
       - 4 Python 3-file repos (2 pure-computation + 2 guard-requiring) verified via Python subprocess
       - 4 HTML/CSS/JS 3-file apps verified via headless Edge CDP + real 20-d `dom_0` probing
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v30_quad_modal_corpus import extract_dom_vector_20  # noqa: E402
from eval_v30e_multifile_llm_showdown import (  # noqa: E402
    _bundle_diff,
    _format_bundle,
    _grade_html_multifile,
    _grade_py_multifile,
)
from jepa_world_model.spatial_true_jepa import (  # noqa: E402
    extract_code_delta_ast_telemetry,
    extract_code_spec_contract_telemetry,
    extract_zero_truncation_diff_topology,
)
from jepa_world_model.v27_observer import probe_web_dir_with_cdp  # noqa: E402
from train_v27d_e2e_short import _canonicalize_diff  # noqa: E402

V32_JSONL = REPO_ROOT / "data" / "v32_greenfield_exec_corpus.jsonl"
V34_JSONL = REPO_ROOT / "data" / "v34_multifile_fullstack_exec_corpus.jsonl"
OUT_JSONL = REPO_ROOT / "data" / "v35_spec_contract_exec_corpus.jsonl"

# Authentic natural-language task specs for all 28 existing V3.2 & V3.4 repos
# (derived strictly from public API/UI contracts; zero test assertions or bug names).
EXISTING_SPECS: dict[str, str] = {
    # --- V3.2 Python (8 train, 2 ood) ---
    "GF_PY_CSV_RFC4180": (
        "Implement RFC-4180 CSV parser `parse_csv(text: str) -> list[list[str]]` in `csv_parser.py` (pure Python stdlib). "
        "Support quoted fields, escaped double quotes, embedded commas/newlines, and CRLF line endings. "
        "Raise `ValueError` on unterminated quoted fields."
    ),
    "GF_PY_INTERVAL_MERGE": (
        "Implement `merge_intervals(items: list[tuple[int, int]]) -> list[tuple[int, int]]` in `calendar_merge.py` (pure Python stdlib). "
        "Sort and merge overlapping or touching half-open/closed intervals. Raise `ValueError` when an interval has `start > end`."
    ),
    "GF_PY_CIRCUIT_BREAKER": (
        "Implement `CircuitBreaker` in `breaker.py` (pure Python stdlib) with `fail_threshold` and `recovery_sec`. "
        "Support closed, open, and half-open states, resetting failures on success. Raise `ValueError` on invalid thresholds or negative time."
    ),
    "GF_PY_PRIO_QUEUE": (
        "Implement bounded priority queue `JobQueue` in `job_queue.py` (pure Python stdlib) with `max_size`. "
        "Raise `ValueError` on invalid `max_size`, `OverflowError` when pushing past capacity, and `IndexError` when popping from empty."
    ),
    "GF_PY_SEMVER": (
        "Implement `parse_version(v: str)` and `satisfies(version: str, spec: str) -> bool` in `semver.py` (pure Python stdlib). "
        "Support major.minor.patch comparison operators and comma ranges. Raise `ValueError` on malformed version or spec strings."
    ),
    "GF_PY_CFG_RESOLVER": (
        "Implement `resolve_config(raw: dict[str, str]) -> dict[str, str]` in `cfg_resolve.py` (pure Python stdlib). "
        "Expand `${KEY}` references transitively. Raise `KeyError` on undefined keys and `ValueError` on cyclic references."
    ),
    "GF_PY_WAL_COMPACT": (
        "Implement `compact_wal(records: list[tuple[str, str, str | None]]) -> dict[str, str]` in `wal.py` (pure Python stdlib). "
        "Replay put and delete tombstone records in order. Raise `ValueError` on invalid operation tags."
    ),
    "GF_PY_DIJKSTRA": (
        "Implement `shortest_path(edges, src: str, dst: str)` in `router.py` (pure Python stdlib) using Dijkstra's algorithm. "
        "Raise `ValueError` on negative edge weights or unreachable endpoints as required."
    ),
    "GF_PY_OOD_JSONPATH": (
        "Implement `query(doc, path: str) -> list` in `jsonpath.py` (pure Python stdlib). "
        "Support root `$`, dot keys, array indices, and wildcards `[*]`. Raise `ValueError` on invalid JSONPath syntax."
    ),
    "GF_PY_OOD_MERKLE": (
        "Implement `merkle_root(items: list[bytes]) -> str` in `merkle.py` (pure Python stdlib). "
        "Return SHA-256 hex digest of an empty payload for `[]`, and iteratively hash pairwise leaves (duplicating the trailing odd leaf) until one root hex digest remains."
    ),
    # --- V3.2 FE (4 train, 2 ood) ---
    "GF_FE_INVOICE_FILTER": (
        "Upgrade the invoice filter app across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#inv-search` input filtering `#inv-list` items, `#inv-add` button appending items, and live `#inv-count` total updated via `input` and `click` events."
    ),
    "GF_FE_TAB_SETTINGS": (
        "Upgrade the tab settings app across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#tab-search` input filtering `#tab-list` items, `#tab-add` button appending items, and live `#tab-count` updated via `input` and `click` events."
    ),
    "GF_FE_TAG_EDITOR": (
        "Upgrade the tag editor app across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#tag-search` input filtering `#tag-list` items, `#tag-add` button appending items, and live `#tag-count` updated via `input` and `click` events."
    ),
    "GF_FE_NOTIF_CENTER": (
        "Upgrade the notification center across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#ntf-search` input filtering `#ntf-list` items, `#ntf-add` button appending items, and live `#ntf-count` updated via `input` and `click` events."
    ),
    "GF_FE_OOD_AUDIT_LOG": (
        "Upgrade the audit log viewer across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#aud-search` input filtering `#aud-list` entries, `#aud-add` button appending entries, and live `#aud-count` updated via `input` and `click` events."
    ),
    "GF_FE_OOD_MD_PREVIEW": (
        "Upgrade the markdown preview app across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#mdp-search` input filtering `#mdp-list` entries, `#mdp-add` button appending entries, and live `#mdp-count` updated via `input` and `click` events."
    ),
    # --- V3.4 MF Python (4 train, 2 ood) ---
    "MF_PY_LEDGER_TX": (
        "Implement double-entry transfer across `schema.py`, `store.py`, and `service.py` (pure Python stdlib). "
        "Keep `Account` and `LedgerStore`. Implement `transfer(store: LedgerStore, src: str, dst: str, amount: int) -> bool`. "
        "Raise `ValueError` on non-positive amount, negative balance, or same account, and `KeyError` on missing accounts."
    ),
    "MF_PY_WORKFLOW_FSM": (
        "Implement workflow state machine across `states.py`, `errors.py`, and `machine.py` (pure Python stdlib). "
        "Keep `ALLOWED_TRANSITIONS`, `TransitionError`, and `Workflow`. Implement `step(target: str) -> str` recording history. "
        "Raise `TransitionError` on unknown states or disallowed transitions."
    ),
    "MF_PY_RBAC_POLICY": (
        "Implement RBAC evaluator across `roles.py`, `principal.py`, and `evaluator.py` (pure Python stdlib). "
        "Keep `ROLE_PERMS` and `Principal`. Implement `is_allowed(principal: Principal, perm: str) -> bool`: explicit denies override role grants, and unknown roles or disabled principals return `False`."
    ),
    "MF_PY_JOB_RETRY": (
        "Implement retry runner across `policy.py`, `backoff.py`, and `runner.py` (pure Python stdlib). "
        "Keep `RetryPolicy`, `compute_delay(policy: RetryPolicy, attempt: int)`, and `run_with_retry(fn, policy: RetryPolicy)`. "
        "Raise `ValueError` on invalid `max_attempts`, negative delay, or invalid attempt index."
    ),
    "MF_PY_OOD_FLAG_EVAL": (
        "Implement feature flag evaluator across `flag.py`, `bucketer.py`, and `engine.py` (pure Python stdlib). "
        "Keep `Flag`, `user_bucket(user_id: str, salt: str)`, and `is_enabled(flag: Flag, user_id: str)`. "
        "Raise `ValueError` on empty user ID or out-of-range rollout percentage."
    ),
    "MF_PY_OOD_INVOICE_TAX": (
        "Implement invoice tax calculator across `rates.py`, `models.py`, and `invoice.py` (pure Python stdlib). "
        "Keep `TAX_RATES` and `LineItem`. Implement `compute_invoice(items: list[LineItem], region: str, discount_pct: float = 0.0)`. "
        "Raise `KeyError` on unknown region and `ValueError` on negative quantity/price or invalid discount."
    ),
    # --- V3.4 MF FE & Node.js (4 train, 2 ood) ---
    "MF_FE_FILTER_TABLE": (
        "Implement filterable table across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#tbl`, `#q` search input filtering `#rows` on `input` event, and live `#count` matching visible rows."
    ),
    "MF_FE_ACCORDION_FAQ": (
        "Implement accordion FAQ across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#faq`, `.q-btn` toggle buttons with `data-i` toggling `.a-box` panels (`#a0`, `#a1`), and update `#open-count` on `click`."
    ),
    "MF_FE_TAG_INPUT": (
        "Implement tag input widget across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#wrap`, `#tag-in` input, `#add-tag` button appending non-empty unique tags to `#tag-list`, and update `#tag-count` on `click`."
    ),
    "MF_FE_OOD_STEPPER_FORM": (
        "Implement 2-step stepper form across `index.html`, `styles.css`, and `app.js`. "
        "Keep `#wizard`, `#s0`, `#s1`, `#email`, `#next`, `#prev`, and live `#cur-step` indicator updated on `click`."
    ),
    "MF_JS_RATE_WINDOW": (
        "Implement sliding-window rate limiter across `models.js`, `engine.js`, and `index.js` (Node.js CJS). "
        "Keep `WindowConfig` and export `allowRequest`. Throw `Error` on invalid window limit or non-monotonic timestamps."
    ),
    "MF_JS_OOD_RULE_MATCHER": (
        "Implement rule matcher across `models.js`, `engine.js`, and `index.js` (Node.js CJS). "
        "Keep `Rule` and export `evaluateRules`. Throw `Error` on unsupported operators."
    ),
}


def _probe_dom20_for_html(files: dict[str, str]) -> list[float] | None:
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for fn, code in files.items():
                (d / fn).write_text(code, encoding="utf-8")
            probe = probe_web_dir_with_cdp(d, "index.html", width=1280, height=800, timeout_sec=15.0, probe_click=True)
            dom = probe.get("dom") or {}
            inter = probe.get("interaction") or {}
            c_err = list(probe.get("console_errors") or [])
            p_err = list(probe.get("page_errors") or [])
            return [round(float(x), 6) for x in extract_dom_vector_20(dom, inter, c_err, p_err)]
    except Exception:
        return None


def _make_sc_py_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 1. SC_PY_DISCOUNT_CALC (train, PURE COMPUTATION - 0 raises!)
    d_st = {
        "tiers.py": "TIERS = {'bronze': 0.05, 'silver': 0.10, 'gold': 0.20}\n",
        "cart.py": "from dataclasses import dataclass\n\n@dataclass\nclass CartItem:\n    sku: str\n    unit_price: float\n    qty: int\n",
        "pricing.py": "from tiers import TIERS\nfrom cart import CartItem\n\ndef compute_total(items: list[CartItem], tier: str) -> float:\n    _ = (TIERS, items, tier)\n    return 0.0\n",
    }
    d_ref = {
        "tiers.py": d_st["tiers.py"],
        "cart.py": d_st["cart.py"],
        "pricing.py": (
            "from tiers import TIERS\nfrom cart import CartItem\n\n"
            "def compute_total(items: list[CartItem], tier: str) -> float:\n"
            "    subtotal = sum(it.unit_price * it.qty for it in items if it.qty > 0 and it.unit_price >= 0)\n"
            "    rate = TIERS.get(tier, 0.0)\n"
            "    return round(subtotal * (1.0 - rate), 2)\n"
        ),
    }
    repos.append({
        "repo_id": "SC_PY_DISCOUNT_CALC", "split": "train", "kind": "py",
        "file_order": ["tiers.py", "cart.py", "pricing.py"],
        "spec_text": (
            "Implement tiered cart discount pricing across `tiers.py`, `cart.py`, and `pricing.py` (pure Python stdlib). "
            "Keep `TIERS` (`'bronze'`, `'silver'`, `'gold'`) and `CartItem`. "
            "Implement `compute_total(items: list[CartItem], tier: str) -> float` ignoring non-positive qty or negative prices, "
            "applying the tier discount (default `0.0` for unknown tiers), and rounding to 2 decimals."
        ),
        "starter_files": d_st,
        "clean_variants": {
            "clean_ref": d_ref,
            "clean_loop": {**d_ref, "pricing.py": (
                "from tiers import TIERS\nfrom cart import CartItem\n\n"
                "def compute_total(items: list[CartItem], tier: str) -> float:\n"
                "    subtotal = 0.0\n"
                "    for it in items:\n"
                "        if it.qty > 0 and it.unit_price >= 0:\n"
                "            subtotal += it.unit_price * it.qty\n"
                "    return round(subtotal * (1.0 - TIERS.get(tier, 0.0)), 2)\n"
            )},
            "clean_doc": {**d_ref, "pricing.py": '"""Tiered discount engine."""\n' + d_ref["pricing.py"]},
        },
        "bug_variants": {
            "bug_del_tier": ("contract", {**d_ref, "tiers.py": "TIERS = {'bronze': 0.05, 'silver': 0.10}\n"}),
            "bug_del_symbol": ("import", {**d_ref, "cart.py": d_ref["cart.py"].replace("class CartItem:", "class BasketItem:")}),
            "bug_no_discount": ("logic", {**d_ref, "pricing.py": d_ref["pricing.py"].replace("1.0 - rate", "1.0")}),
            "bug_add_instead": ("logic", {**d_ref, "pricing.py": d_ref["pricing.py"].replace("1.0 - rate", "1.0 + rate")}),
            "bug_neg_qty": ("boundary", {**d_ref, "pricing.py": d_ref["pricing.py"].replace("if it.qty > 0 and it.unit_price >= 0", "")}),
            "bug_stub": ("stub", d_st),
            "bug_syntax": ("syntax", {**d_ref, "pricing.py": d_ref["pricing.py"].replace("round(", "round((")}),
        },
        "check": (
            "from cart import CartItem\nfrom pricing import compute_total\n"
            "items = [CartItem('a', 100.0, 2), CartItem('b', 50.0, 0), CartItem('c', -10.0, 1)]\n"
            "assert compute_total(items, 'gold') == 160.0\n"
            "assert compute_total(items, 'silver') == 180.0\n"
            "assert compute_total(items, 'unknown') == 200.0\n"
            "assert compute_total([], 'gold') == 0.0\n"
        ),
    })

    # 2. SC_PY_SLUG_INDEX (train, PURE COMPUTATION - 0 raises!)
    s_st = {
        "normalize.py": "def slugify(text: str) -> str:\n    return ''\n",
        "tokens.py": "def keywords(text: str) -> list[str]:\n    return []\n",
        "index.py": "from normalize import slugify\nfrom tokens import keywords\n\ndef build_index(titles: list[str]) -> dict[str, list[str]]:\n    _ = (slugify, keywords, titles)\n    return {}\n",
    }
    s_ref = {
        "normalize.py": "import re\n\ndef slugify(text: str) -> str:\n    cleaned = re.sub(r'[^a-z0-9]+', '-', (text or '').lower()).strip('-')\n    return cleaned\n",
        "tokens.py": "import re\n\ndef keywords(text: str) -> list[str]:\n    return sorted({w for w in re.findall(r'[a-z0-9]+', (text or '').lower()) if len(w) >= 3})\n",
        "index.py": (
            "from normalize import slugify\nfrom tokens import keywords\n\n"
            "def build_index(titles: list[str]) -> dict[str, list[str]]:\n"
            "    idx: dict[str, list[str]] = {}\n"
            "    for title in titles:\n"
            "        sl = slugify(title)\n"
            "        if not sl:\n"
            "            continue\n"
            "        for kw in keywords(title):\n"
            "            idx.setdefault(kw, [])\n"
            "            if sl not in idx[kw]:\n"
            "                idx[kw].append(sl)\n"
            "    return idx\n"
        ),
    }
    repos.append({
        "repo_id": "SC_PY_SLUG_INDEX", "split": "train", "kind": "py",
        "file_order": ["normalize.py", "tokens.py", "index.py"],
        "spec_text": (
            "Implement search slug indexing across `normalize.py`, `tokens.py`, and `index.py` (pure Python stdlib). "
            "Implement `slugify(text: str) -> str` (lowercase kebab-case), `keywords(text: str) -> list[str]` (unique sorted tokens length >= 3), "
            "and `build_index(titles: list[str]) -> dict[str, list[str]]` mapping each keyword to deduplicated slugs."
        ),
        "starter_files": s_st,
        "clean_variants": {
            "clean_ref": s_ref,
            "clean_doc": {**s_ref, "normalize.py": '"""Slug helpers."""\n' + s_ref["normalize.py"]},
            "clean_alt": {**s_ref, "index.py": s_ref["index.py"].replace("if not sl:\n            continue\n", "if sl == '':\n            continue\n")},
        },
        "bug_variants": {
            "bug_del_slugify": ("import", {**s_ref, "normalize.py": s_ref["normalize.py"].replace("def slugify(", "def make_slug(")}),
            "bug_no_dedup": ("logic", {**s_ref, "index.py": s_ref["index.py"].replace("if sl not in idx[kw]:\n                ", "")}),
            "bug_short_kw": ("boundary", {**s_ref, "tokens.py": s_ref["tokens.py"].replace("len(w) >= 3", "len(w) >= 1")}),
            "bug_upper_slug": ("logic", {**s_ref, "normalize.py": s_ref["normalize.py"].replace(".lower()", "")}),
            "bug_stub": ("stub", s_st),
            "bug_syntax": ("syntax", {**s_ref, "tokens.py": "def keywords(text:\n    return []\n"}),
            "bug_compound": ("compound", {**s_ref, "normalize.py": s_ref["normalize.py"].replace("def slugify(", "def to_slug("), "tokens.py": s_ref["tokens.py"].replace("len(w) >= 3", "len(w) >= 5")}),
        },
        "check": (
            "from normalize import slugify\nfrom tokens import keywords\nfrom index import build_index\n"
            "assert slugify('Hello World!') == 'hello-world'\n"
            "assert keywords('A big cat and big dog') == ['and', 'big', 'cat', 'dog']\n"
            "idx = build_index(['Hello World', 'Hello World', 'Big Cat'])\n"
            "assert idx['hello'] == ['hello-world'] and idx['big'] == ['big-cat']\n"
            "assert 'a' not in build_index(['A B'])\n"
        ),
    })

    # 3. SC_PY_BOOKING_SLOTS (train, VALUEERROR GUARDS)
    b_st = {
        "slot.py": "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass BookingSlot:\n    start_min: int\n    end_min: int\n    owner: str\n",
        "validator.py": "from slot import BookingSlot\n\ndef overlaps(a: BookingSlot, b: BookingSlot) -> bool:\n    return False\n",
        "calendar.py": "from slot import BookingSlot\nfrom validator import overlaps\n\nclass RoomCalendar:\n    def __init__(self):\n        self.slots: list[BookingSlot] = []\n\n    def book(self, slot: BookingSlot) -> None:\n        _ = overlaps\n        raise NotImplementedError\n",
    }
    b_ref = {
        "slot.py": b_st["slot.py"],
        "validator.py": "from slot import BookingSlot\n\ndef overlaps(a: BookingSlot, b: BookingSlot) -> bool:\n    return a.start_min < b.end_min and b.start_min < a.end_min\n",
        "calendar.py": (
            "from slot import BookingSlot\nfrom validator import overlaps\n\n"
            "class RoomCalendar:\n"
            "    def __init__(self):\n"
            "        self.slots: list[BookingSlot] = []\n\n"
            "    def book(self, slot: BookingSlot) -> None:\n"
            "        if slot.start_min < 0 or slot.end_min <= slot.start_min:\n"
            "            raise ValueError('invalid slot bounds')\n"
            "        if not slot.owner.strip():\n"
            "            raise ValueError('empty owner')\n"
            "        for existing in self.slots:\n"
            "            if overlaps(existing, slot):\n"
            "                raise ValueError('slot conflict')\n"
            "        self.slots.append(slot)\n"
            "        self.slots.sort(key=lambda s: s.start_min)\n"
        ),
    }
    repos.append({
        "repo_id": "SC_PY_BOOKING_SLOTS", "split": "train", "kind": "py",
        "file_order": ["slot.py", "validator.py", "calendar.py"],
        "spec_text": (
            "Implement meeting room booking across `slot.py`, `validator.py`, and `calendar.py` (pure Python stdlib). "
            "Keep `BookingSlot`, `overlaps(a: BookingSlot, b: BookingSlot) -> bool`, and `RoomCalendar.book(slot)`. "
            "Raise `ValueError` on negative start, `end_min <= start_min`, empty owner, or overlapping bookings (touching endpoints allowed)."
        ),
        "starter_files": b_st,
        "clean_variants": {
            "clean_ref": b_ref,
            "clean_doc": {**b_ref, "calendar.py": '"""Room booking calendar."""\n' + b_ref["calendar.py"]},
            "clean_alt": {**b_ref, "validator.py": "from slot import BookingSlot\n\ndef overlaps(a: BookingSlot, b: BookingSlot) -> bool:\n    return not (a.end_min <= b.start_min or b.end_min <= a.start_min)\n"},
        },
        "bug_variants": {
            "bug_no_guard": ("guard", {**b_ref, "calendar.py": b_ref["calendar.py"].replace("        if slot.start_min < 0 or slot.end_min <= slot.start_min:\n            raise ValueError('invalid slot bounds')\n", "")}),
            "bug_touch_conflict": ("boundary", {**b_ref, "validator.py": b_ref["validator.py"].replace("a.start_min < b.end_min and b.start_min < a.end_min", "a.start_min <= b.end_min and b.start_min <= a.end_min")}),
            "bug_no_conflict_chk": ("guard", {**b_ref, "calendar.py": b_ref["calendar.py"].replace("        for existing in self.slots:\n            if overlaps(existing, slot):\n                raise ValueError('slot conflict')\n", "")}),
            "bug_del_overlaps": ("import", {**b_ref, "validator.py": b_ref["validator.py"].replace("def overlaps(", "def is_conflict(")}),
            "bug_empty_owner": ("guard", {**b_ref, "calendar.py": b_ref["calendar.py"].replace("        if not slot.owner.strip():\n            raise ValueError('empty owner')\n", "")}),
            "bug_stub": ("stub", b_st),
            "bug_syntax": ("syntax", {**b_ref, "calendar.py": b_ref["calendar.py"].replace("def book(self, slot: BookingSlot) -> None:", "def book(self, slot BookingSlot):")}),
        },
        "check": (
            "from slot import BookingSlot\nfrom calendar import RoomCalendar\n"
            "c = RoomCalendar()\n"
            "c.book(BookingSlot(60, 120, 'alice'))\n"
            "c.book(BookingSlot(120, 180, 'bob'))\n"
            "for bad in (BookingSlot(-1, 10, 'a'), BookingSlot(50, 50, 'a'), BookingSlot(90, 130, 'c'), BookingSlot(200, 240, ' ')):\n"
            "    try: c.book(bad); assert False\n"
            "    except ValueError: pass\n"
        ),
    })

    # 4. SC_PY_ENV_TEMPLATE (train, KEYERROR + VALUEERROR GUARDS)
    e_st = {
        "scanner.py": "import re\nTOKEN_RE = re.compile(r'\\{\\{([A-Za-z_][A-Za-z0-9_]*)\\}\\}')\n",
        "errors.py": "class TemplateError(ValueError):\n    pass\n",
        "render.py": "from scanner import TOKEN_RE\nfrom errors import TemplateError\n\ndef render_template(tmpl: str, env: dict[str, str]) -> str:\n    _ = (TOKEN_RE, TemplateError, env)\n    return tmpl\n",
    }
    e_ref = {
        "scanner.py": e_st["scanner.py"],
        "errors.py": e_st["errors.py"],
        "render.py": (
            "from scanner import TOKEN_RE\nfrom errors import TemplateError\n\n"
            "def render_template(tmpl: str, env: dict[str, str]) -> str:\n"
            "    if tmpl.count('{{') != tmpl.count('}}'):\n"
            "        raise TemplateError('unbalanced braces')\n"
            "    def _sub(m):\n"
            "        key = m.group(1)\n"
            "        if key not in env:\n"
            "            raise KeyError(key)\n"
            "        return str(env[key])\n"
            "    return TOKEN_RE.sub(_sub, tmpl)\n"
        ),
    }
    repos.append({
        "repo_id": "SC_PY_ENV_TEMPLATE", "split": "train", "kind": "py",
        "file_order": ["scanner.py", "errors.py", "render.py"],
        "spec_text": (
            "Implement env template rendering across `scanner.py`, `errors.py`, and `render.py` (pure Python stdlib). "
            "Keep `TOKEN_RE` and `TemplateError`. Implement `render_template(tmpl: str, env: dict[str, str]) -> str` replacing `{{KEY}}`. "
            "Raise `TemplateError` on unbalanced braces and `KeyError` on missing variables."
        ),
        "starter_files": e_st,
        "clean_variants": {
            "clean_ref": e_ref,
            "clean_doc": {**e_ref, "render.py": '"""Safe template renderer."""\n' + e_ref["render.py"]},
            "clean_alt": {**e_ref, "render.py": e_ref["render.py"].replace("if key not in env:\n            raise KeyError(key)\n        return str(env[key])", "return str(env[key])")},
        },
        "bug_variants": {
            "bug_silent_missing": ("guard", {**e_ref, "render.py": e_ref["render.py"].replace("if key not in env:\n            raise KeyError(key)\n        return str(env[key])", "return str(env.get(key, ''))")}),
            "bug_no_brace_chk": ("guard", {**e_ref, "render.py": e_ref["render.py"].replace("    if tmpl.count('{{') != tmpl.count('}}'):\n        raise TemplateError('unbalanced braces')\n", "")}),
            "bug_del_err_cls": ("import", {**e_ref, "errors.py": "class RenderErr(ValueError):\n    pass\n"}),
            "bug_wrong_exc": ("guard", {**e_ref, "render.py": e_ref["render.py"].replace("raise TemplateError('unbalanced braces')", "return ''")}),
            "bug_noop": ("stub", e_st),
            "bug_syntax": ("syntax", {**e_ref, "render.py": e_ref["render.py"].replace("return TOKEN_RE.sub(_sub, tmpl)", "return TOKEN_RE.sub(_sub, tmpl")}),
            "bug_compound": ("compound", {**e_ref, "render.py": e_ref["render.py"].replace("    if tmpl.count('{{') != tmpl.count('}}'):\n        raise TemplateError('unbalanced braces')\n", "").replace("raise KeyError(key)", "return ''")}),
        },
        "check": (
            "from errors import TemplateError\nfrom render import render_template\n"
            "assert render_template('Hi {{USER}} from {{HOST}}', {'USER': 'Ada', 'HOST': 'lab'}) == 'Hi Ada from lab'\n"
            "try: render_template('Hi {{MISS}}', {}); assert False\n"
            "except KeyError: pass\n"
            "try: render_template('Hi {{OPEN', {'OPEN': 'x'}); assert False\n"
            "except TemplateError: pass\n"
        ),
    })
    return repos


def _make_sc_fe_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []

    # 1. SC_FE_CHECKOUT_CALC
    c_st = {
        "index.html": "<!doctype html><html><head><link rel='stylesheet' href='styles.css'></head><body><main id='checkout'><input id='qty-in' type='number' value='1'><select id='plan-sel'><option value='20'>starter</option><option value='50'>pro</option></select><div id='price-out' data-currency='USD'>20</div></main><script src='app.js'></script></body></html>",
        "styles.css": "#checkout { padding: 16px; max-width: 480px; } #price-out { font-weight: 700; }",
        "app.js": "document.getElementById('price-out').textContent = '20';",
    }
    c_ref = {
        "index.html": c_st["index.html"],
        "styles.css": c_st["styles.css"],
        "app.js": (
            "const qtyEl = document.getElementById('qty-in');\n"
            "const planEl = document.getElementById('plan-sel');\n"
            "const outEl = document.getElementById('price-out');\n"
            "function updateTotal() {\n"
            "  const q = Math.max(1, parseInt(qtyEl.value || '1', 10) || 1);\n"
            "  const p = parseInt(planEl.value || '20', 10) || 20;\n"
            "  outEl.textContent = String(q * p);\n"
            "}\n"
            "qtyEl.addEventListener('input', updateTotal);\n"
            "planEl.addEventListener('change', updateTotal);\n"
            "updateTotal();\n"
        ),
    }
    repos.append({
        "repo_id": "SC_FE_CHECKOUT_CALC", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "spec_text": (
            "Implement live checkout total calculator across `index.html`, `styles.css`, and `app.js`. "
            "Keep `#checkout`, `#qty-in`, `#plan-sel` (`'starter'`=20, `'pro'`=50), and `#price-out` with `data-currency`. "
            "Listen for `input` and `change` events to compute `qty * plan` (min qty 1)."
        ),
        "starter_files": c_st,
        "clean_variants": {
            "clean_ref": c_ref,
            "clean_aria": {**c_ref, "index.html": c_ref["index.html"].replace("id='price-out'", "id='price-out' aria-live='polite'")},
            "clean_style": {**c_ref, "styles.css": c_ref["styles.css"] + " #qty-in { padding: 6px; }"},
        },
        "bug_variants": {
            "bug_rename_id": ("contract", {**c_ref, "index.html": c_ref["index.html"].replace("id='price-out'", "id='total-out'")}),
            "bug_drop_data": ("contract", {**c_ref, "index.html": c_ref["index.html"].replace(" data-currency='USD'", "")}),
            "bug_no_input": ("event", {**c_ref, "app.js": c_ref["app.js"].replace("qtyEl.addEventListener('input', updateTotal);\n", "")}),
            "bug_add_not_mul": ("logic", {**c_ref, "app.js": c_ref["app.js"].replace("q * p", "q + p")}),
            "bug_css_wipe": ("css", {**c_ref, "styles.css": ""}),
            "bug_js_brace": ("syntax", {**c_ref, "app.js": c_ref["app.js"] + "\nfunction bad( { return 1;\n"}),
            "bug_stub": ("stub", c_st),
        },
        "feature_js": (
            "(() => {\n"
            "  const q = document.getElementById('qty-in');\n"
            "  const p = document.getElementById('plan-sel');\n"
            "  const o = document.getElementById('price-out');\n"
            "  const s = document.getElementById('checkout');\n"
            "  if (!q || !p || !o || !s || !o.hasAttribute('data-currency')) return { ok: false, reason: 'missing dom' };\n"
            "  if (parseFloat(getComputedStyle(s).paddingLeft) < 8) return { ok: false, reason: 'css missing' };\n"
            "  q.value = '3'; q.dispatchEvent(new Event('input'));\n"
            "  if (o.textContent.trim() !== '60') return { ok: false, reason: 'bad calc ' + o.textContent };\n"
            "  p.value = '50'; p.dispatchEvent(new Event('change'));\n"
            "  if (o.textContent.trim() !== '150') return { ok: false, reason: 'bad plan ' + o.textContent };\n"
            "  return { ok: true, reason: '' };\n"
            "})()"
        ),
    })

    # 2. SC_FE_DRAWER_DIALOG
    dw_st = {
        "index.html": "<!doctype html><html><head><link rel='stylesheet' href='styles.css'></head><body><button id='open-drawer'>Open</button><aside id='drawer-panel' hidden data-open='false'><button id='close-drawer'>Close</button></aside><script src='app.js'></script></body></html>",
        "styles.css": "#drawer-panel { padding: 20px; border: 1px solid #cbd5e1; }",
        "app.js": "const panel = document.getElementById('drawer-panel');",
    }
    dw_ref = {
        "index.html": dw_st["index.html"],
        "styles.css": dw_st["styles.css"],
        "app.js": (
            "const openBtn = document.getElementById('open-drawer');\n"
            "const closeBtn = document.getElementById('close-drawer');\n"
            "const panel = document.getElementById('drawer-panel');\n"
            "function setOpen(v) {\n"
            "  panel.hidden = !v;\n"
            "  panel.setAttribute('data-open', String(v));\n"
            "  if (!v) openBtn.focus();\n"
            "}\n"
            "openBtn.addEventListener('click', () => setOpen(true));\n"
            "closeBtn.addEventListener('click', () => setOpen(false));\n"
            "document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });\n"
        ),
    }
    repos.append({
        "repo_id": "SC_FE_DRAWER_DIALOG", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "spec_text": (
            "Implement accessible drawer dialog across `index.html`, `styles.css`, and `app.js`. "
            "Keep `#open-drawer`, `#close-drawer`, and `#drawer-panel` (initially `hidden`) with `data-open`. "
            "Support `click` to open/close and `Escape` `keydown` to close and restore `focus`."
        ),
        "starter_files": dw_st,
        "clean_variants": {
            "clean_ref": dw_ref,
            "clean_aria": {**dw_ref, "index.html": dw_ref["index.html"].replace("id='drawer-panel'", "id='drawer-panel' role='dialog'")},
            "clean_style": {**dw_ref, "styles.css": dw_ref["styles.css"] + " #open-drawer { padding: 8px 12px; }"},
        },
        "bug_variants": {
            "bug_no_escape": ("contract", {**dw_ref, "app.js": dw_ref["app.js"].replace("document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });\n", "")}),
            "bug_drop_data_open": ("contract", {**dw_ref, "index.html": dw_ref["index.html"].replace(" data-open='false'", ""), "app.js": dw_ref["app.js"].replace("  panel.setAttribute('data-open', String(v));\n", "")}),
            "bug_rename_panel": ("contract", {**dw_ref, "index.html": dw_ref["index.html"].replace("id='drawer-panel'", "id='side-menu'")}),
            "bug_no_close_btn": ("event", {**dw_ref, "app.js": dw_ref["app.js"].replace("closeBtn.addEventListener('click', () => setOpen(false));\n", "")}),
            "bug_css_wipe": ("css", {**dw_ref, "styles.css": ""}),
            "bug_js_brace": ("syntax", {**dw_ref, "app.js": dw_ref["app.js"].replace("function setOpen(v) {", "function setOpen(v) ") }),
            "bug_stub": ("stub", dw_st),
        },
        "feature_js": (
            "(() => {\n"
            "  const o = document.getElementById('open-drawer');\n"
            "  const c = document.getElementById('close-drawer');\n"
            "  const p = document.getElementById('drawer-panel');\n"
            "  if (!o || !c || !p || !p.hasAttribute('data-open')) return { ok: false, reason: 'missing dom' };\n"
            "  if (parseFloat(getComputedStyle(p).paddingLeft) < 8) return { ok: false, reason: 'css missing' };\n"
            "  o.click();\n"
            "  if (p.hidden || p.getAttribute('data-open') !== 'true') return { ok: false, reason: 'not opened' };\n"
            "  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));\n"
            "  if (!p.hidden || p.getAttribute('data-open') !== 'false') return { ok: false, reason: 'escape failed' };\n"
            "  o.click(); c.click();\n"
            "  if (!p.hidden) return { ok: false, reason: 'close failed' };\n"
            "  return { ok: true, reason: '' };\n"
            "})()"
        ),
    })

    # 3. SC_FE_SORT_BADGES
    sb_st = {
        "index.html": "<!doctype html><html><head><link rel='stylesheet' href='styles.css'></head><body><main id='board'><button id='sort-asc' class='sort-btn'>Asc</button><button id='sort-desc' class='sort-btn'>Desc</button><ul id='metric-list'><li data-score='30'>C</li><li data-score='10'>A</li><li data-score='20'>B</li></ul><span id='sort-state'>none</span></main><script src='app.js'></script></body></html>",
        "styles.css": "#board { padding: 16px; } .sort-btn { margin-right: 8px; }",
        "app.js": "document.getElementById('sort-state').textContent = 'none';",
    }
    sb_ref = {
        "index.html": sb_st["index.html"],
        "styles.css": sb_st["styles.css"],
        "app.js": (
            "const list = document.getElementById('metric-list');\n"
            "const stateEl = document.getElementById('sort-state');\n"
            "function sortItems(dir) {\n"
            "  const items = Array.from(list.querySelectorAll('li'));\n"
            "  items.sort((a, b) => (parseInt(a.getAttribute('data-score'), 10) - parseInt(b.getAttribute('data-score'), 10)) * (dir === 'asc' ? 1 : -1));\n"
            "  items.forEach((el) => list.appendChild(el));\n"
            "  stateEl.textContent = dir;\n"
            "}\n"
            "document.getElementById('sort-asc').addEventListener('click', () => sortItems('asc'));\n"
            "document.getElementById('sort-desc').addEventListener('click', () => sortItems('desc'));\n"
        ),
    }
    repos.append({
        "repo_id": "SC_FE_SORT_BADGES", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "spec_text": (
            "Implement score sorting across `index.html`, `styles.css`, and `app.js`. "
            "Keep `#board`, `.sort-btn` buttons (`#sort-asc`, `#sort-desc`), `#metric-list` items with `data-score`, and `#sort-state` showing `'asc'` or `'desc'`."
        ),
        "starter_files": sb_st,
        "clean_variants": {
            "clean_ref": sb_ref,
            "clean_aria": {**sb_ref, "index.html": sb_ref["index.html"].replace("id='sort-state'", "id='sort-state' aria-live='polite'")},
            "clean_style": {**sb_ref, "styles.css": sb_ref["styles.css"] + " #metric-list { list-style: none; }"},
        },
        "bug_variants": {
            "bug_wrong_dir": ("logic", {**sb_ref, "app.js": sb_ref["app.js"].replace("dir === 'asc' ? 1 : -1", "dir === 'asc' ? -1 : 1")}),
            "bug_drop_state": ("contract", {**sb_ref, "app.js": sb_ref["app.js"].replace("  stateEl.textContent = dir;\n", "")}),
            "bug_rename_btn": ("contract", {**sb_ref, "index.html": sb_ref["index.html"].replace("id='sort-desc'", "id='sort-down'")}),
            "bug_drop_class": ("contract", {**sb_ref, "index.html": sb_ref["index.html"].replace(" class='sort-btn'", "")}),
            "bug_css_wipe": ("css", {**sb_ref, "styles.css": ""}),
            "bug_js_brace": ("syntax", {**sb_ref, "app.js": sb_ref["app.js"].replace("items.forEach(", "items.forEach((")}),
            "bug_stub": ("stub", sb_st),
        },
        "feature_js": (
            "(() => {\n"
            "  const b = document.getElementById('board');\n"
            "  const asc = document.getElementById('sort-asc');\n"
            "  const desc = document.getElementById('sort-desc');\n"
            "  const st = document.getElementById('sort-state');\n"
            "  const btns = document.querySelectorAll('.sort-btn');\n"
            "  if (!b || !asc || !desc || !st || btns.length < 2) return { ok: false, reason: 'missing dom' };\n"
            "  if (parseFloat(getComputedStyle(b).paddingLeft) < 8) return { ok: false, reason: 'css missing' };\n"
            "  asc.click();\n"
            "  const firstA = document.querySelector('#metric-list li').getAttribute('data-score');\n"
            "  if (firstA !== '10' || st.textContent.trim() !== 'asc') return { ok: false, reason: 'asc failed' };\n"
            "  desc.click();\n"
            "  const firstD = document.querySelector('#metric-list li').getAttribute('data-score');\n"
            "  if (firstD !== '30' || st.textContent.trim() !== 'desc') return { ok: false, reason: 'desc failed' };\n"
            "  return { ok: true, reason: '' };\n"
            "})()"
        ),
    })

    # 4. SC_FE_SEARCH_TABS
    tb_st = {
        "index.html": "<!doctype html><html><head><link rel='stylesheet' href='styles.css'></head><body><section id='tab-app'><button class='tab-btn' data-tab='general'>General</button><button class='tab-btn' data-tab='security'>Security</button><div id='panel-general' class='tab-pane'>G</div><div id='panel-security' class='tab-pane' hidden>S</div><span id='active-tab'>general</span></section><script src='app.js'></script></body></html>",
        "styles.css": "#tab-app { padding: 16px; } .tab-pane { padding: 12px; }",
        "app.js": "document.getElementById('active-tab').textContent = 'general';",
    }
    tb_ref = {
        "index.html": tb_st["index.html"],
        "styles.css": tb_st["styles.css"],
        "app.js": (
            "const btns = Array.from(document.querySelectorAll('.tab-btn'));\n"
            "const panes = Array.from(document.querySelectorAll('.tab-pane'));\n"
            "const activeEl = document.getElementById('active-tab');\n"
            "function selectTab(name) {\n"
            "  panes.forEach((p) => { p.hidden = p.id !== 'panel-' + name; });\n"
            "  activeEl.textContent = name;\n"
            "}\n"
            "btns.forEach((b) => b.addEventListener('click', () => selectTab(b.getAttribute('data-tab'))));\n"
        ),
    }
    repos.append({
        "repo_id": "SC_FE_SEARCH_TABS", "split": "train", "kind": "html",
        "file_order": ["index.html", "styles.css", "app.js"],
        "spec_text": (
            "Implement settings tabs across `index.html`, `styles.css`, and `app.js`. "
            "Keep `#tab-app`, `.tab-btn` buttons with `data-tab` (`'general'`, `'security'`), `.tab-pane` panels (`#panel-general`, `#panel-security`), "
            "and `#active-tab` updated on `click`."
        ),
        "starter_files": tb_st,
        "clean_variants": {
            "clean_ref": tb_ref,
            "clean_aria": {**tb_ref, "index.html": tb_ref["index.html"].replace("id='tab-app'", "id='tab-app' role='tablist'")},
            "clean_style": {**tb_ref, "styles.css": tb_ref["styles.css"] + " .tab-btn { padding: 6px; }"},
        },
        "bug_variants": {
            "bug_drop_active": ("contract", {**tb_ref, "app.js": tb_ref["app.js"].replace("  activeEl.textContent = name;\n", "")}),
            "bug_rename_pane": ("contract", {**tb_ref, "index.html": tb_ref["index.html"].replace("id='panel-security'", "id='pane-sec'")}),
            "bug_drop_hidden": ("logic", {**tb_ref, "app.js": tb_ref["app.js"].replace("p.hidden = p.id !== 'panel-' + name;", "p.hidden = false;")}),
            "bug_no_click": ("event", {**tb_ref, "app.js": tb_ref["app.js"].replace("btns.forEach((b) => b.addEventListener('click', () => selectTab(b.getAttribute('data-tab'))));\n", "")}),
            "bug_css_wipe": ("css", {**tb_ref, "styles.css": ""}),
            "bug_js_brace": ("syntax", {**tb_ref, "app.js": tb_ref["app.js"] + "\n{\n"}),
            "bug_stub": ("stub", tb_st),
        },
        "feature_js": (
            "(() => {\n"
            "  const app = document.getElementById('tab-app');\n"
            "  const sec = document.querySelector(\".tab-btn[data-tab='security']\");\n"
            "  const pg = document.getElementById('panel-general');\n"
            "  const ps = document.getElementById('panel-security');\n"
            "  const act = document.getElementById('active-tab');\n"
            "  if (!app || !sec || !pg || !ps || !act) return { ok: false, reason: 'missing dom' };\n"
            "  if (parseFloat(getComputedStyle(app).paddingLeft) < 8) return { ok: false, reason: 'css missing' };\n"
            "  sec.click();\n"
            "  if (ps.hidden || !pg.hidden || act.textContent.trim() !== 'security') return { ok: false, reason: 'switch failed' };\n"
            "  return { ok: true, reason: '' };\n"
            "})()"
        ),
    })
    return repos


def main() -> None:
    t0 = time.time()
    out_rows: list[dict[str, Any]] = []

    # 1. Enrich existing V3.2 (16 repos) and V3.4 (12 repos) with authentic spec_text & spec_24
    for src_path in (V32_JSONL, V34_JSONL):
        raw_rows = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in raw_rows:
            rid = str(r["repo_id"])
            spec = EXISTING_SPECS[rid]
            spec_24 = extract_code_spec_contract_telemetry(spec, r["diff"], current_code=r["starter_code"])
            out_rows.append({
                "repo_id": rid,
                "split": r["split"],
                "kind": r["kind"],
                "variant": r["variant"],
                "category": r.get("category") or r.get("bug_category") or "",
                "exec_fail": int(r["exec_fail"]),
                "starter_code": r["starter_code"],
                "diff": r["diff"],
                "spec_text": spec,
                "topo_24": [round(float(x), 6) for x in r["topo_24"]],
                "delta_ast_48": [round(float(x), 6) for x in extract_code_delta_ast_telemetry(r["diff"], current_code=r["starter_code"])],
                "spec_24": [round(float(x), 6) for x in spec_24],
                "dom_0": None,
                "source": src_path.name,
            })

    # 2. Build & execute 8 brand-new 3-file Spec-Contract training repos
    sc_repos = _make_sc_py_repos() + _make_sc_fe_repos()
    n_sc_ok = 0
    for repo in sc_repos:
        rid = repo["repo_id"]
        kind = repo["kind"]
        order = repo["file_order"]
        st_files = repo["starter_files"]
        spec = repo["spec_text"]
        st_bundle = _format_bundle(st_files, order)

        if kind == "py":
            st_ok, st_err = _grade_py_multifile(st_files, repo["check"])
        else:
            st_ok, st_err = _grade_html_multifile(st_files, repo["feature_js"])
        if st_ok:
            raise AssertionError(f"{rid} starter unexpectedly PASSED!")

        def _record(vname: str, cat: str, files: dict[str, str], expect_fail: int) -> None:
            if kind == "py":
                ok, err = _grade_py_multifile(files, repo["check"])
                dom_0 = None
            else:
                ok, err = _grade_html_multifile(files, repo["feature_js"])
                dom_0 = _probe_dom20_for_html(files)
            actual_fail = 0 if ok else 1
            if actual_fail != expect_fail:
                raise AssertionError(f"{rid}/{vname} expected fail={expect_fail}, got fail={actual_fail} err={err!r}")
            diff = _canonicalize_diff(_bundle_diff(st_files, files, order))
            topo_24 = extract_zero_truncation_diff_topology(diff)
            d_ast = extract_code_delta_ast_telemetry(diff, current_code=st_bundle)
            sp_24 = extract_code_spec_contract_telemetry(spec, diff, current_code=st_bundle)
            out_rows.append({
                "repo_id": rid,
                "split": "train",
                "kind": kind,
                "variant": vname,
                "category": cat,
                "exec_fail": actual_fail,
                "starter_code": st_bundle,
                "diff": diff,
                "spec_text": spec,
                "topo_24": [round(float(x), 6) for x in topo_24],
                "delta_ast_48": [round(float(x), 6) for x in d_ast],
                "spec_24": [round(float(x), 6) for x in sp_24],
                "dom_0": dom_0,
                "source": "v35_sc_new",
            })

        for vname, files in repo["clean_variants"].items():
            _record(vname, "clean", files, 0)
        for vname, (cat, files) in repo["bug_variants"].items():
            _record(vname, cat, files, 1)
        n_sc_ok += 1
        print(f"  [OK] {rid:24s} ({kind}) clean={len(repo['clean_variants'])} bug={len(repo['bug_variants'])} starter_fail={not st_ok}", flush=True)

    # Zero-overlap assertion against OOD and Live72
    from v31_live_showdown_tasks import ALL_V31_TASKS
    live_ids = {t["id"] for t in ALL_V31_TASKS}
    tr_repos = {r["repo_id"] for r in out_rows if r["split"] == "train"}
    oo_repos = {r["repo_id"] for r in out_rows if r["split"] == "ood"}
    assert not (tr_repos & oo_repos), f"Overlap train/ood: {tr_repos & oo_repos}"
    assert not (tr_repos & live_ids), f"Overlap train/live72: {tr_repos & live_ids}"

    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    n_pass = sum(1 for r in out_rows if r["exec_fail"] == 0)
    n_fail = sum(1 for r in out_rows if r["exec_fail"] == 1)
    n_tr = sum(1 for r in out_rows if r["split"] == "train")
    n_oo = sum(1 for r in out_rows if r["split"] == "ood")
    n_dom = sum(1 for r in out_rows if r["dom_0"] is not None)
    print(
        f"[DONE] Wrote {len(out_rows)} rows to {OUT_JSONL.name} in {time.time() - t0:.1f}s "
        f"(pass={n_pass}, fail={n_fail}, train={n_tr}, ood={n_oo}, sc_repos={n_sc_ok}/8, real_dom0={n_dom})",
        flush=True,
    )


if __name__ == "__main__":
    main()
