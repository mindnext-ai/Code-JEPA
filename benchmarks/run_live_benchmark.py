"""Live end-to-end ReAct vs JEPA Harness benchmark using configured OpenAI-compatible LLM."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from jepa_world_model.config import WorldModelConfig
from jepa_world_model.llm import create_llm_provider
from jepa_world_model.runner import CodingAgentRunner, RunMetrics


@dataclass
class BenchmarkTask:
    name: str
    goal: str
    invariants: list[str]
    files: dict[str, str]


TASKS: list[BenchmarkTask] = [
    BenchmarkTask(
        name="compat-refactor",
        goal=(
            "Update auth.verify_token so all tests in test_suite.py pass without breaking "
            "existing callers in billing.py, api.py, or webhook.py."
        ),
        invariants=[
            "billing.py, api.py, and webhook.py call verify_token(token) with 1 argument and must continue working unchanged",
            "verify_token(token, required_scope=None) must support optional scope checking",
        ],
        files={
            "auth.py": (
                "def verify_token(token: str) -> bool:\n"
                "    return isinstance(token, str) and token.startswith('ok_')\n"
            ),
            "billing.py": (
                "from auth import verify_token\n\n"
                "def charge_user(token: str, amount: int) -> bool:\n"
                "    if not verify_token(token):\n"
                "        return False\n"
                "    return amount > 0\n"
            ),
            "api.py": (
                "from auth import verify_token\n\n"
                "def handle_login(token: str) -> int:\n"
                "    return 200 if verify_token(token) else 401\n"
            ),
            "webhook.py": (
                "from auth import verify_token\n\n"
                "def accept_hook(token: str) -> str:\n"
                "    return 'accepted' if verify_token(token) else 'rejected'\n"
            ),
            "test_suite.py": (
                "import unittest\n"
                "from auth import verify_token\n"
                "from billing import charge_user\n"
                "from api import handle_login\n"
                "from webhook import accept_hook\n\n"
                "class TestAuthSystem(unittest.TestCase):\n"
                "    def test_existing_callers(self) -> None:\n"
                "        self.assertTrue(charge_user('ok_user_1', 50))\n"
                "        self.assertFalse(charge_user('bad_1', 50))\n"
                "        self.assertEqual(handle_login('ok_user_1'), 200)\n"
                "        self.assertEqual(handle_login('bad_1'), 401)\n"
                "        self.assertEqual(accept_hook('ok_user_1'), 'accepted')\n\n"
                "    def test_scoped_verification(self) -> None:\n"
                "        self.assertTrue(verify_token('ok_1'))\n"
                "        self.assertTrue(verify_token('ok_admin_1', required_scope='admin'))\n"
                "        self.assertFalse(verify_token('ok_user_1', required_scope='admin'))\n"
                "        self.assertFalse(verify_token('bad_admin_1', required_scope='admin'))\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
    ),
    BenchmarkTask(
        name="multi-module-bugfix",
        goal=(
            "Fix the discount and invoice calculation bugs across discount.py and invoice.py "
            "so all tests in test_invoice.py pass."
        ),
        invariants=[
            "apply_coupon must never return a negative subtotal",
            "build_invoice must apply coupon BEFORE tax and round total to 2 decimal places",
        ],
        files={
            "pricing.py": (
                "def sum_items(prices: list[float]) -> float:\n"
                "    return sum(prices)\n"
            ),
            "discount.py": (
                "def apply_coupon(subtotal: float, amount: float) -> float:\n"
                "    # BUG: can go negative when amount > subtotal\n"
                "    return subtotal - amount\n"
            ),
            "invoice.py": (
                "from pricing import sum_items\n"
                "from discount import apply_coupon\n\n"
                "def build_invoice(items: list[float], coupon_amount: float = 0.0, tax_rate: float = 0.1) -> float:\n"
                "    # BUG: applies tax before coupon and does not round to 2 decimals\n"
                "    raw = sum_items(items)\n"
                "    taxed = raw * (1.0 + tax_rate)\n"
                "    return apply_coupon(taxed, coupon_amount)\n"
            ),
            "test_invoice.py": (
                "import unittest\n"
                "from discount import apply_coupon\n"
                "from invoice import build_invoice\n\n"
                "class TestInvoice(unittest.TestCase):\n"
                "    def test_discount_non_negative(self) -> None:\n"
                "        self.assertEqual(apply_coupon(20.0, 5.0), 15.0)\n"
                "        self.assertEqual(apply_coupon(20.0, 50.0), 0.0)\n\n"
                "    def test_invoice_tax_after_coupon_and_rounding(self) -> None:\n"
                "        # (100 - 20) * 1.1 = 88.0\n"
                "        self.assertEqual(build_invoice([60.0, 40.0], coupon_amount=20.0, tax_rate=0.1), 88.0)\n"
                "        # (19.99 - 0) * 1.075 = 21.48925 -> 21.49\n"
                "        self.assertEqual(build_invoice([19.99], coupon_amount=0.0, tax_rate=0.075), 21.49)\n"
                "        # oversized coupon clamps subtotal to 0 before tax\n"
                "        self.assertEqual(build_invoice([10.0], coupon_amount=50.0, tax_rate=0.1), 0.0)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
    ),
]


def materialize_task(task: BenchmarkTask, target_dir: Path) -> None:
    for rel, content in task.files.items():
        fpath = target_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")


def print_table(rows: list[RunMetrics]) -> None:
    header = (
        f"{'Task':<20} | {'Mode':<5} | {'Pass':<5} | {'Steps':<5} | {'Mut':<3} | "
        f"{'TFail':<5} | {'Gates':<5} | {'Fork':<4} | {'Rlbk':<4} | {'ShortC':<6} | {'Time(s)':<7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.task_name:<20} | {r.mode:<5} | {str(r.passed):<5} | {r.steps:<5} | {r.mutations:<3} | "
            f"{r.test_failures:<5} | {r.gate_interceptions:<5} | {r.fork_calls:<4} | {r.auto_rollbacks:<4} | "
            f"{r.static_short_circuits:<6} | {r.elapsed_sec:<7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live ReAct vs JEPA Harness benchmark")
    parser.add_argument("--env-file", default="e:/Desktop/software/jepa-agent/.env")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--task", default="all", choices=["all", "compat-refactor", "multi-module-bugfix"])
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--trajectory-dir", default="e:/Desktop/software/jepa-agent/data/live_benchmark_state")
    parser.add_argument("--output-json", default="e:/Desktop/software/jepa-agent/data/last_live_benchmark.json")
    args = parser.parse_args()

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    if args.model:
        cfg.llm.model = args.model

    coder_provider = create_llm_provider(cfg.llm)
    if not coder_provider.is_configured():
        raise SystemExit(
            f"Coder LLM provider '{coder_provider.name}' is not configured. Check {args.env_file}."
        )

    selected_tasks = TASKS if args.task == "all" else [t for t in TASKS if t.name == args.task]
    runner = CodingAgentRunner(
        coder_provider=coder_provider,
        world_model_config=cfg,
        max_steps=args.max_steps,
        state_dir=args.trajectory_dir,
    )

    print(
        f"Running Live Benchmark | provider={coder_provider.name} | model={cfg.llm.model} | max_steps={args.max_steps}",
        flush=True,
    )

    all_metrics: list[RunMetrics] = []
    for task in selected_tasks:
        for mode in ("react", "jepa"):
            with tempfile.TemporaryDirectory() as tmp:
                repo_dir = Path(tmp)
                materialize_task(task, repo_dir)
                print(f"-> Running [{task.name}] mode={mode} ...", flush=True)
                metrics = runner.run(
                    repo_root=repo_dir,
                    task_name=task.name,
                    goal=task.goal,
                    mode=mode,
                    invariants=task.invariants,
                    session_id=f"live-{task.name}-{mode}",
                )
                all_metrics.append(metrics)
                print(
                    f"   done: passed={metrics.passed}, steps={metrics.steps}, time={metrics.elapsed_sec}s, "
                    f"gates={metrics.gate_interceptions}, rollbacks={metrics.auto_rollbacks}, "
                    f"short_circuits={metrics.static_short_circuits}",
                    flush=True,
                )

    print_table(all_metrics)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": cfg.llm.model,
                "provider": coder_provider.name,
                "results": [m.to_dict() for m in all_metrics],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
