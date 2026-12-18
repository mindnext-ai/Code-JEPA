"""V2 Live Benchmark comparing Vanilla ReAct vs JEPA Harness V2 (Focused Brief + Shadow Fork)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from run_hard_benchmark import HARD_TASKS, HardTask, _pkg_inits, materialize_hard_task

from jepa_world_model.config import WorldModelConfig
from jepa_world_model.llm import create_llm_provider
from jepa_world_model.runner import CodingAgentRunner, RunMetrics

AMBIGUOUS_TRAP_20 = HardTask(
    name="ambiguous-trap-20",
    goal=(
        "Fix URL route normalization in core/router.py (normalize_path) and header lookup "
        "case-insensitivity in core/middleware.py (get_header) so all tests pass without breaking "
        "any existing callers across services/."
    ),
    invariants=[
        "normalize_path('/') must remain '/' and empty strings must normalize to '/'",
        "All 4 downstream service callers must continue returning exact expected formats",
        "get_header must perform case-insensitive lookup and return default when missing",
    ],
    expected_initial_pass=["test_service_routes"],
    expected_initial_fail=["test_edge_normalization_and_headers"],
    files={
        **_pkg_inits(),
        "core/router.py": (
            "def normalize_path(path: str) -> str:\n"
            "    # BUG: strips trailing slash inconsistently when whitespace or multiple slashes appear\n"
            "    if not path:\n"
            "        return '/'\n"
            "    return path.rstrip('/') or '/'\n"
        ),
        "core/middleware.py": (
            "def get_header(headers: dict[str, str], name: str, default: str | None = None) -> str | None:\n"
            "    # BUG: case-sensitive lookup misses 'authorization' vs 'Authorization'\n"
            "    return headers.get(name, default)\n"
        ),
        "services/gateway_svc.py": (
            "from core.router import normalize_path\n"
            "from core.middleware import get_header\n\n"
            "def route_request(path: str, headers: dict[str, str]) -> tuple[str, str | None]:\n"
            "    return normalize_path(path), get_header(headers, 'Authorization')\n"
        ),
        "services/auth_proxy.py": (
            "from core.router import normalize_path\n"
            "from core.middleware import get_header\n\n"
            "def check_proxy(path: str, headers: dict[str, str]) -> bool:\n"
            "    return normalize_path(path).startswith('/api') and get_header(headers, 'X-Token') is not None\n"
        ),
        "services/metrics_svc.py": (
            "from core.router import normalize_path\n\n"
            "def metric_label(path: str) -> str:\n"
            "    return f'route:{normalize_path(path)}'\n"
        ),
        "services/acl_svc.py": (
            "from core.router import normalize_path\n\n"
            "def is_public(path: str) -> bool:\n"
            "    return normalize_path(path) in ('/', '/health')\n"
        ),
        # 12 decoy modules to simulate noisy repo exploration cost for Vanilla ReAct
        "utils/text_a.py": "def trim(s: str) -> str:\n    return s.strip()\n",
        "utils/text_b.py": "def upper(s: str) -> str:\n    return s.upper()\n",
        "utils/num_a.py": "def pct(n: float) -> float:\n    return n * 100.0\n",
        "utils/num_b.py": "def sign(n: float) -> int:\n    return 1 if n > 0 else (-1 if n < 0 else 0)\n",
        "services/billing_decoy.py": "def fee(x: float) -> float:\n    return round(x * 0.02, 2)\n",
        "services/storage_decoy.py": "def bucket(name: str) -> str:\n    return f's3://{name}'\n",
        "services/queue_decoy.py": "def topic(name: str) -> str:\n    return f'q.{name}'\n",
        "services/cron_decoy.py": "def schedule() -> str:\n    return '0 * * * *'\n",
        "handlers/ping_decoy.py": "def ping() -> str:\n    return 'pong'\n",
        "handlers/version_decoy.py": "def version() -> str:\n    return '2.0.0'\n",
        "config/defaults.py": "TIMEOUT = 30\n",
        "config/regions.py": "REGIONS = ['us-east', 'eu-west']\n",
        # 2 test files
        "tests/test_service_routes.py": (
            "import unittest\n"
            "from services.gateway_svc import route_request\n"
            "from services.auth_proxy import check_proxy\n"
            "from services.metrics_svc import metric_label\n"
            "from services.acl_svc import is_public\n\n"
            "class TestServiceRoutes(unittest.TestCase):\n"
            "    def test_service_routes(self) -> None:\n"
            "        self.assertEqual(route_request('/users/', {'Authorization': 'Bearer 1'}), ('/users', 'Bearer 1'))\n"
            "        self.assertTrue(check_proxy('/api/v1/', {'X-Token': 'abc'}))\n"
            "        self.assertEqual(metric_label('/'), 'route:/')\n"
            "        self.assertTrue(is_public('/health/'))\n"
        ),
        "tests/test_edge_normalization_and_headers.py": (
            "import unittest\n"
            "from core.router import normalize_path\n"
            "from core.middleware import get_header\n"
            "from services.gateway_svc import route_request\n"
            "from services.auth_proxy import check_proxy\n\n"
            "class TestEdgeCases(unittest.TestCase):\n"
            "    def test_edge_normalization_and_headers(self) -> None:\n"
            "        self.assertEqual(normalize_path('  /api//v1///  '), '/api/v1')\n"
            "        self.assertEqual(normalize_path('api/v1/'), '/api/v1')\n"
            "        self.assertEqual(normalize_path('///'), '/')\n"
            "        self.assertEqual(get_header({'authorization': 'Bearer x'}, 'Authorization'), 'Bearer x')\n"
            "        self.assertEqual(route_request(' /orders// ', {'authorization': 'tok'}), ('/orders', 'tok'))\n"
            "        self.assertTrue(check_proxy('api/items/', {'x-token': 'z'}))\n"
        ),
    },
)

V2_TASKS: list[HardTask] = [*HARD_TASKS, AMBIGUOUS_TRAP_20]


def print_v2_table(rows: list[RunMetrics]) -> None:
    header = (
        f"{'Task':<22} | {'Mode':<5} | {'Pass':<5} | {'Steps':<5} | {'LLM':<3} | {'Mut':<3} | "
        f"{'ShdwRej':<7} | {'Fork':<4} | {'PredLLM':<7} | {'Time(s)':<7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.task_name:<22} | {r.mode:<5} | {str(r.passed):<5} | {r.steps:<5} | {r.coder_llm_calls:<3} | "
            f"{r.mutations:<3} | {r.shadow_rejections:<7} | {r.fork_calls:<4} | "
            f"{r.predictor_llm_calls:<7} | {r.elapsed_sec:<7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 live ReAct vs JEPA benchmark")
    parser.add_argument("--env-file", default="e:/Desktop/software/jepa-agent/.env")
    parser.add_argument("--model", default=None)
    parser.add_argument("--task", default="all", choices=["all", "hidden-coupling-16", "cascading-invariant-16", "ambiguous-trap-20"])
    parser.add_argument("--max-steps", type=int, default=7)
    parser.add_argument("--trajectory-dir", default="e:/Desktop/software/jepa-agent/data/v2_benchmark_state")
    parser.add_argument("--output-json", default="e:/Desktop/software/jepa-agent/data/last_v2_benchmark.json")
    args = parser.parse_args()

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    cfg.use_llm_predictor = False  # Enforce V2 millisecond local predictor mode
    if args.model:
        cfg.llm.model = args.model

    coder_provider = create_llm_provider(cfg.llm)
    if not coder_provider.is_configured():
        raise SystemExit(f"Coder provider '{coder_provider.name}' is not configured. Check {args.env_file}.")

    selected = V2_TASKS if args.task == "all" else [t for t in V2_TASKS if t.name == args.task]
    runner = CodingAgentRunner(
        coder_provider=coder_provider,
        world_model_config=cfg,
        max_steps=args.max_steps,
        state_dir=args.trajectory_dir,
        fork_fan_in_threshold=3,
        enable_focused_brief=True,
        enable_shadow_guard=True,
    )

    print(
        f"Running V2 Benchmark | model={cfg.llm.model} | use_llm_predictor={cfg.use_llm_predictor} | max_steps={args.max_steps}",
        flush=True,
    )

    rows: list[RunMetrics] = []
    for task in selected:
        for mode in ("react", "jepa"):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                repo_dir = Path(tmp)
                materialize_hard_task(task, repo_dir)
                print(f"-> Running [{task.name}] mode={mode} ...", flush=True)
                metrics = runner.run(
                    repo_root=repo_dir,
                    task_name=task.name,
                    goal=task.goal,
                    mode=mode,
                    invariants=task.invariants,
                    session_id=f"v2-{task.name}-{mode}",
                )
                rows.append(metrics)
                print(
                    f"   done: passed={metrics.passed}, steps={metrics.steps}, time={metrics.elapsed_sec}s, "
                    f"llm_calls={metrics.coder_llm_calls}, pred_llm={metrics.predictor_llm_calls}, "
                    f"forks={metrics.fork_calls}, shadow_rej={metrics.shadow_rejections}",
                    flush=True,
                )

    print_v2_table(rows)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": cfg.llm.model,
                "provider": coder_provider.name,
                "use_llm_predictor": cfg.use_llm_predictor,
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
