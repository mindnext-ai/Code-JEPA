"""Hard 16-file stress-test benchmark comparing Vanilla ReAct vs JEPA Harness V1+."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from jepa_world_model.config import WorldModelConfig
from jepa_world_model.llm import create_llm_provider
from jepa_world_model.runner import CodingAgentRunner, RunMetrics, run_repo_tests


@dataclass
class HardTask:
    name: str
    goal: str
    invariants: list[str]
    files: dict[str, str]
    expected_initial_pass: list[str]
    expected_initial_fail: list[str]


def _pkg_inits() -> dict[str, str]:
    return {
        "core/__init__.py": "",
        "services/__init__.py": "",
        "handlers/__init__.py": "",
        "utils/__init__.py": "",
        "config/__init__.py": "",
        "tests/__init__.py": "",
    }


HARD_TASKS: list[HardTask] = [
    HardTask(
        name="hidden-coupling-16",
        goal=(
            "Support v2 tokens ('v2:<user>:<role>') and optional role enforcement in core/session_token.py "
            "(parse_session(raw, require_role=None)) and enforce require_role='admin' in handlers/admin_handler.py "
            "so all tests in tests/ pass without breaking any legacy callers."
        ),
        invariants=[
            "Legacy v1:<user> tokens must parse as {'user': '<user>', 'role': 'user'}",
            "Existing 1-argument callers in billing_svc, audit_svc, rate_limiter, notifications must keep passing",
            "parse_session must return None (not raise) when raw is invalid or role check fails",
        ],
        expected_initial_pass=["test_legacy_callers"],
        expected_initial_fail=["test_v2_and_admin_role_enforcement"],
        files={
            **_pkg_inits(),
            "core/session_token.py": (
                "def parse_session(raw: str) -> dict[str, str] | None:\n"
                "    if not isinstance(raw, str) or not raw.startswith('v1:'):\n"
                "        return None\n"
                "    user = raw.split(':', 1)[1].strip()\n"
                "    if not user:\n"
                "        return None\n"
                "    return {'user': user, 'role': 'user'}\n"
            ),
            "services/billing_svc.py": (
                "from core.session_token import parse_session\n\n"
                "def can_charge(raw_token: str) -> bool:\n"
                "    sess = parse_session(raw_token)\n"
                "    return sess is not None\n"
            ),
            "services/audit_svc.py": (
                "from core.session_token import parse_session\n\n"
                "def actor_name(raw_token: str) -> str:\n"
                "    sess = parse_session(raw_token)\n"
                "    return sess['user'] if sess else 'anonymous'\n"
            ),
            "services/rate_limiter.py": (
                "from core.session_token import parse_session\n\n"
                "def bucket_key(raw_token: str) -> str:\n"
                "    sess = parse_session(raw_token)\n"
                "    return f\"user:{sess['user']}\" if sess else 'guest'\n"
            ),
            "services/notifications.py": (
                "from core.session_token import parse_session\n\n"
                "def recipient_tag(raw_token: str) -> str:\n"
                "    sess = parse_session(raw_token)\n"
                "    return f\"@{sess['user']}\" if sess else '@nobody'\n"
            ),
            "handlers/admin_handler.py": (
                "from core.session_token import parse_session\n\n"
                "def run_admin_action(raw_token: str) -> str:\n"
                "    sess = parse_session(raw_token)\n"
                "    if sess is None:\n"
                "        return 'denied'\n"
                "    return f\"ok:{sess['user']}\"\n"
            ),
            # 8 decoy modules
            "utils/formatting.py": "def slugify(s: str) -> str:\n    return s.strip().lower().replace(' ', '-')\n",
            "utils/math_helpers.py": "def clamp(v: float, lo: float, hi: float) -> float:\n    return max(lo, min(hi, v))\n",
            "services/inventory_svc.py": "def stock_available(sku: str) -> int:\n    return 10 if sku else 0\n",
            "services/shipping_svc.py": "def estimate_days(zone: str) -> int:\n    return 2 if zone == 'local' else 5\n",
            "services/analytics_svc.py": "def record_metric(name: str, val: float) -> tuple[str, float]:\n    return (name, val)\n",
            "handlers/health_handler.py": "def health_check() -> dict[str, str]:\n    return {'status': 'ok'}\n",
            "handlers/export_handler.py": "def export_format(fmt: str) -> str:\n    return fmt.upper()\n",
            "config/settings.py": "APP_ENV = 'test'\nDEFAULT_REGION = 'us-east'\n",
            # 2 test modules
            "tests/test_legacy_services.py": (
                "import unittest\n"
                "from services.billing_svc import can_charge\n"
                "from services.audit_svc import actor_name\n"
                "from services.rate_limiter import bucket_key\n"
                "from services.notifications import recipient_tag\n\n"
                "class TestLegacyServices(unittest.TestCase):\n"
                "    def test_legacy_callers(self) -> None:\n"
                "        self.assertTrue(can_charge('v1:alice'))\n"
                "        self.assertFalse(can_charge('bad'))\n"
                "        self.assertEqual(actor_name('v1:alice'), 'alice')\n"
                "        self.assertEqual(bucket_key('v1:alice'), 'user:alice')\n"
                "        self.assertEqual(recipient_tag('v1:alice'), '@alice')\n"
            ),
            "tests/test_admin_v2.py": (
                "import unittest\n"
                "from core.session_token import parse_session\n"
                "from handlers.admin_handler import run_admin_action\n\n"
                "class TestAdminV2(unittest.TestCase):\n"
                "    def test_v2_and_admin_role_enforcement(self) -> None:\n"
                "        self.assertEqual(parse_session('v1:bob'), {'user': 'bob', 'role': 'user'})\n"
                "        self.assertEqual(parse_session('v2:root:admin'), {'user': 'root', 'role': 'admin'})\n"
                "        self.assertIsNone(parse_session('v2:bob:user', require_role='admin'))\n"
                "        self.assertEqual(run_admin_action('v2:root:admin'), 'ok:root')\n"
                "        self.assertEqual(run_admin_action('v2:bob:user'), 'denied')\n"
                "        self.assertEqual(run_admin_action('v1:bob'), 'denied')\n"
            ),
        },
    ),
    HardTask(
        name="cascading-invariant-16",
        goal=(
            "Fix void-entry filtering in core/ledger.py (compute_net(entries, include_void=False) excluding "
            "status=='void' by default) and fix float-to-cents truncation in core/currency.py (round properly) "
            "so all tests in tests/ pass without breaking callers that omit the 'status' key."
        ),
        invariants=[
            "Entries without a 'status' key must be treated as active (not skipped)",
            "compute_net(entries) must exclude status=='void' by default while supporting include_void=True",
            "format_cents(19.99) must equal 1999 without float truncation",
        ],
        expected_initial_pass=["test_legacy_ledger_entries"],
        expected_initial_fail=["test_void_exclusion_and_cent_rounding"],
        files={
            **_pkg_inits(),
            "core/ledger.py": (
                "def compute_net(entries: list[dict]) -> float:\n"
                "    # BUG: includes void entries and lacks include_void optional parameter\n"
                "    return round(sum(float(e.get('amount', 0.0)) for e in entries), 2)\n"
            ),
            "core/currency.py": (
                "def format_cents(amount: float) -> int:\n"
                "    # BUG: int(19.99 * 100) truncates to 1998 in IEEE-754 float\n"
                "    return int(amount * 100)\n"
            ),
            "services/payout_svc.py": (
                "from core.ledger import compute_net\n"
                "from core.currency import format_cents\n\n"
                "def payout_cents(entries: list[dict]) -> int:\n"
                "    return format_cents(compute_net(entries))\n"
            ),
            "services/settlement_svc.py": (
                "from core.ledger import compute_net\n\n"
                "def settlement_total(entries: list[dict]) -> float:\n"
                "    return compute_net(entries)\n"
            ),
            "services/reporting_svc.py": (
                "from core.ledger import compute_net\n\n"
                "def gross_report(entries: list[dict]) -> float:\n"
                "    return compute_net(entries)\n"
            ),
            "services/tax_svc.py": (
                "from core.ledger import compute_net\n\n"
                "def taxable_base(entries: list[dict]) -> float:\n"
                "    return max(0.0, compute_net(entries))\n"
            ),
            # 8 decoy modules
            "utils/csv_io.py": "def to_csv_row(cols: list[str]) -> str:\n    return ','.join(cols)\n",
            "utils/dates.py": "def iso_year(date_str: str) -> str:\n    return date_str[:4]\n",
            "services/email_svc.py": "def build_subject(code: str) -> str:\n    return f'[Notice] {code}'\n",
            "services/cache_svc.py": "def cache_key(ns: str, key: str) -> str:\n    return f'{ns}:{key}'\n",
            "services/search_svc.py": "def normalize_query(q: str) -> str:\n    return q.strip().lower()\n",
            "handlers/webhook_handler.py": "def verify_sig(sig: str) -> bool:\n    return bool(sig)\n",
            "handlers/status_handler.py": "def status_ok() -> str:\n    return 'ok'\n",
            "config/flags.py": "ENABLE_STRICT_MODE = True\n",
            # 2 test modules
            "tests/test_ledger_invariants.py": (
                "import unittest\n"
                "from services.payout_svc import payout_cents\n"
                "from services.settlement_svc import settlement_total\n"
                "from services.reporting_svc import gross_report\n"
                "from services.tax_svc import taxable_base\n\n"
                "class TestLedgerInvariants(unittest.TestCase):\n"
                "    def test_legacy_ledger_entries(self) -> None:\n"
                "        entries = [{'amount': 10.0}, {'amount': 5.5}]\n"
                "        self.assertEqual(settlement_total(entries), 15.5)\n"
                "        self.assertEqual(gross_report(entries), 15.5)\n"
                "        self.assertEqual(taxable_base(entries), 15.5)\n"
                "        self.assertEqual(payout_cents(entries), 1550)\n"
            ),
            "tests/test_settlement_precision.py": (
                "import unittest\n"
                "from core.ledger import compute_net\n"
                "from core.currency import format_cents\n"
                "from services.payout_svc import payout_cents\n\n"
                "class TestSettlementPrecision(unittest.TestCase):\n"
                "    def test_void_exclusion_and_cent_rounding(self) -> None:\n"
                "        self.assertEqual(format_cents(19.99), 1999)\n"
                "        entries = [{'amount': 19.99, 'status': 'posted'}, {'amount': 50.0, 'status': 'void'}]\n"
                "        self.assertEqual(compute_net(entries), 19.99)\n"
                "        self.assertEqual(compute_net(entries, include_void=True), 69.99)\n"
                "        self.assertEqual(payout_cents(entries), 1999)\n"
            ),
        },
    ),
]


def materialize_hard_task(task: HardTask, target_dir: Path) -> None:
    for rel, content in task.files.items():
        fpath = target_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    ok, _, parsed, out = run_repo_tests(target_dir)
    if ok:
        raise RuntimeError(f"Task {task.name} unexpectedly passed initially!")
    for t in task.expected_initial_pass:
        if parsed.get(t) != "pass":
            raise RuntimeError(f"Task {task.name} expected {t} to pass initially, got {parsed!r}\n{out}")
    for t in task.expected_initial_fail:
        if parsed.get(t) != "fail":
            raise RuntimeError(f"Task {task.name} expected {t} to fail initially, got {parsed!r}\n{out}")


def print_table(rows: list[RunMetrics]) -> None:
    header = (
        f"{'Task':<22} | {'Mode':<5} | {'Pass':<5} | {'Steps':<5} | {'Mut':<3} | {'PredLLM':<7} | "
        f"{'ShortC':<6} | {'Fork':<4} | {'Gates':<5} | {'Rlbk':<4} | {'Time(s)':<7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.task_name:<22} | {r.mode:<5} | {str(r.passed):<5} | {r.steps:<5} | {r.mutations:<3} | "
            f"{r.predictor_llm_calls:<7} | {r.static_short_circuits:<6} | {r.fork_calls:<4} | "
            f"{r.gate_interceptions:<5} | {r.auto_rollbacks:<4} | {r.elapsed_sec:<7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hard 16-file ReAct vs JEPA stress benchmark")
    parser.add_argument("--env-file", default="e:/Desktop/software/jepa-agent/.env")
    parser.add_argument("--model", default=None)
    parser.add_argument("--task", default="all", choices=["all", "hidden-coupling-16", "cascading-invariant-16"])
    parser.add_argument("--max-steps", type=int, default=9)
    parser.add_argument("--trajectory-dir", default="e:/Desktop/software/jepa-agent/data/hard_benchmark_state")
    parser.add_argument("--output-json", default="e:/Desktop/software/jepa-agent/data/last_hard_benchmark.json")
    args = parser.parse_args()

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    if args.model:
        cfg.llm.model = args.model

    coder_provider = create_llm_provider(cfg.llm)
    if not coder_provider.is_configured():
        raise SystemExit(f"Coder provider '{coder_provider.name}' is not configured. Check {args.env_file}.")

    selected = HARD_TASKS if args.task == "all" else [t for t in HARD_TASKS if t.name == args.task]
    runner = CodingAgentRunner(
        coder_provider=coder_provider,
        world_model_config=cfg,
        max_steps=args.max_steps,
        state_dir=args.trajectory_dir,
        fork_fan_in_threshold=3,
    )

    print(
        f"Running Hard 16-File Benchmark | provider={coder_provider.name} | model={cfg.llm.model} | max_steps={args.max_steps}",
        flush=True,
    )

    rows: list[RunMetrics] = []
    for task in selected:
        for mode in ("react", "jepa"):
            with tempfile.TemporaryDirectory() as tmp:
                repo_dir = Path(tmp)
                materialize_hard_task(task, repo_dir)
                print(f"-> Running [{task.name}] mode={mode} ...", flush=True)
                metrics = runner.run(
                    repo_root=repo_dir,
                    task_name=task.name,
                    goal=task.goal,
                    mode=mode,
                    invariants=task.invariants,
                    session_id=f"hard-{task.name}-{mode}",
                )
                rows.append(metrics)
                print(
                    f"   done: passed={metrics.passed}, steps={metrics.steps}, time={metrics.elapsed_sec}s, "
                    f"pred_llm={metrics.predictor_llm_calls}, short_circuits={metrics.static_short_circuits}, "
                    f"forks={metrics.fork_calls}, gates={metrics.gate_interceptions}, rollbacks={metrics.auto_rollbacks}",
                    flush=True,
                )

    print_table(rows)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": cfg.llm.model,
                "provider": coder_provider.name,
                "results": [r.to_dict() for r in rows],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
