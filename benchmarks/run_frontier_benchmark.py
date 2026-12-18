"""R1 Live Frontier-Hard Benchmark Runner (Hidden-Test Isolation + Public Mirage Detection)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_BENCHMARKS_DIR = str(Path(__file__).resolve().parent)
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from frontier_tasks import (
    FRONTIER_TASKS,
    FrontierTask,
    inject_hidden_tests,
    materialize_public_task,
    run_unittest_dir,
)
from frontier_ultra_tasks import FRONTIER_ULTRA_TASKS

from jepa_world_model.config import WorldModelConfig
from jepa_world_model.llm import create_llm_provider
from jepa_world_model.runner import CodingAgentRunner, RunMetrics


@dataclass
class FrontierRunResult:
    mode: str
    task_name: str
    category: str
    passed: bool
    public_passed: bool
    public_tests_ok: int
    public_tests_total: int
    hidden_passed: bool
    hidden_tests_ok: int
    hidden_tests_total: int
    public_mirage: bool
    hidden_failed_tests: list[str]
    hidden_output_tail: str
    steps: int
    coder_llm_calls: int
    predictor_llm_calls: int
    static_short_circuits: int
    mutations: int
    test_runs: int
    test_failures: int
    gate_interceptions: int
    fork_calls: int
    auto_rollbacks: int
    shadow_rejections: int
    elapsed_sec: float
    trajectories_logged: int
    final_summary: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_run_metrics(
        cls,
        metrics: RunMetrics,
        task: FrontierTask,
        public_passed: bool,
        pub_parsed: dict[str, str],
        hidden_passed: bool,
        hid_parsed: dict[str, str],
        hidden_output: str,
    ) -> FrontierRunResult:
        pub_ok = sum(1 for v in pub_parsed.values() if v == "pass")
        pub_total = len(pub_parsed)
        hid_ok = sum(1 for v in hid_parsed.values() if v == "pass")
        hid_total = len(hid_parsed)
        hid_failed = sorted(k for k, v in hid_parsed.items() if v != "pass")
        if not hidden_passed and not hid_failed:
            hid_failed = ["<collection_or_import_error>"]
        return cls(
            mode=metrics.mode,
            task_name=metrics.task_name,
            category=task.category,
            passed=metrics.passed,
            public_passed=public_passed,
            public_tests_ok=pub_ok,
            public_tests_total=pub_total,
            hidden_passed=hidden_passed,
            hidden_tests_ok=hid_ok,
            hidden_tests_total=hid_total,
            public_mirage=bool(public_passed and not hidden_passed),
            hidden_failed_tests=hid_failed,
            hidden_output_tail=hidden_output[-1200:],
            steps=metrics.steps,
            coder_llm_calls=metrics.coder_llm_calls,
            predictor_llm_calls=metrics.predictor_llm_calls,
            static_short_circuits=metrics.static_short_circuits,
            mutations=metrics.mutations,
            test_runs=metrics.test_runs,
            test_failures=metrics.test_failures,
            gate_interceptions=metrics.gate_interceptions,
            fork_calls=metrics.fork_calls,
            auto_rollbacks=metrics.auto_rollbacks,
            shadow_rejections=metrics.shadow_rejections,
            elapsed_sec=metrics.elapsed_sec,
            trajectories_logged=metrics.trajectories_logged,
            final_summary=metrics.final_summary,
            error=metrics.error,
        )


def print_frontier_table(rows: list[FrontierRunResult], modes: list[str]) -> None:
    header = (
        f"{'Task':<24} | {'Mode':<7} | {'Pub':<5} | {'Hidden':<6} | {'HidScore':<8} | "
        f"{'Mirage':<6} | {'Steps':<5} | {'LLM':<3} | {'ShdwRej':<7} | {'Time(s)':<7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        score = f"{r.hidden_tests_ok}/{r.hidden_tests_total}"
        print(
            f"{r.task_name:<24} | {r.mode:<7} | {str(r.public_passed):<5} | {str(r.hidden_passed):<6} | "
            f"{score:<8} | {str(r.public_mirage):<6} | {r.steps:<5} | {r.coder_llm_calls:<3} | "
            f"{r.shadow_rejections:<7} | {r.elapsed_sec:<7.2f}"
        )

    print("\n=== Mode Aggregates ===")
    for m in modes:
        sub = [r for r in rows if r.mode == m]
        if not sub:
            continue
        n = len(sub)
        pub_pass = sum(1 for r in sub if r.public_passed)
        hid_pass = sum(1 for r in sub if r.hidden_passed)
        mirages = sum(1 for r in sub if r.public_mirage)
        hid_ok_sum = sum(r.hidden_tests_ok for r in sub)
        hid_tot_sum = sum(r.hidden_tests_total for r in sub)
        steps_sum = sum(r.steps for r in sub)
        time_sum = sum(r.elapsed_sec for r in sub)
        print(
            f"[{m:<5}] Public Pass Rate: {pub_pass}/{n} ({100.0 * pub_pass / n:.1f}%) | "
            f"Hidden Pass Rate: {hid_pass}/{n} ({100.0 * hid_pass / n:.1f}%) | "
            f"Hidden Assertions: {hid_ok_sum}/{hid_tot_sum} | "
            f"Public Mirage Rate: {mirages}/{n} ({100.0 * mirages / n:.1f}%) | "
            f"Total Steps: {steps_sum} | Total Time: {time_sum:.2f}s"
        )


def _is_network_unreachable_error(error: str | None) -> bool:
    if not error:
        return False
    lowered = error.lower()
    return any(
        needle in lowered
        for needle in ("winerror 10060", "winerror 10061", "getaddrinfo", "connection refused")
    )


def main() -> None:
    all_task_names = [t.name for t in [*FRONTIER_ULTRA_TASKS, *FRONTIER_TASKS]]
    parser = argparse.ArgumentParser(description="Run R1/R1.5 Frontier Hidden-Test Benchmark")
    parser.add_argument("--env-file", default="e:/Desktop/software/jepa-agent/.env")
    parser.add_argument("--model", default=None)
    parser.add_argument("--suite", default="ultra", choices=["ultra", "standard"])
    parser.add_argument("--modes", default="react,jepa", help="Comma-separated modes: react,jepa,jepa_v3,jepa_v4,jepa_v5,jepa_v6")
    parser.add_argument("--task", default="all", choices=["all", *all_task_names])
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=4, help="V3 tree search max refinement rounds")
    parser.add_argument("--fork-width", type=int, default=2, help="V3 parallel fork candidates per round")
    parser.add_argument("--neural-weights", default=None, help="Optional .npz weights path for jepa_v4/jepa_v5/jepa_v6")
    parser.add_argument("--latent-prune-top-k", type=int, default=None, help="Optional latent pre-pruning keep count")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--trajectory-dir", default="e:/Desktop/software/jepa-agent/data/frontier_r1_state")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    suite_tasks = FRONTIER_ULTRA_TASKS if args.suite == "ultra" else FRONTIER_TASKS
    if args.output_json is None:
        args.output_json = (
            "e:/Desktop/software/jepa-agent/data/last_frontier_ultra_r1_baseline.json"
            if args.suite == "ultra"
            else "e:/Desktop/software/jepa-agent/data/last_frontier_r1_baseline.json"
        )

    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("react", "jepa", "jepa_v3", "jepa_v4", "jepa_v5", "jepa_v6"):
            raise SystemExit(f"Unsupported mode {m!r}; expected subset of react,jepa,jepa_v3,jepa_v4,jepa_v5,jepa_v6")

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    cfg.use_llm_predictor = False
    cfg.llm.timeout_sec = max(10.0, float(args.timeout))
    if args.model:
        cfg.llm.model = args.model

    coder_provider = create_llm_provider(cfg.llm)
    if not coder_provider.is_configured():
        raise SystemExit(f"Coder provider '{coder_provider.name}' is not configured. Check {args.env_file}.")

    if args.task == "all":
        selected = suite_tasks
    else:
        selected = [t for t in suite_tasks if t.name == args.task]
        if not selected:
            raise SystemExit(f"Task {args.task!r} is not in suite={args.suite!r}")
    runner = CodingAgentRunner(
        coder_provider=coder_provider,
        world_model_config=cfg,
        max_steps=args.max_steps,
        state_dir=args.trajectory_dir,
        fork_fan_in_threshold=3,
        enable_focused_brief=True,
        enable_shadow_guard=True,
        v3_max_rounds=args.max_rounds,
        v3_fork_width=args.fork_width,
        v4_weights_path=args.neural_weights,
        v5_weights_path=args.neural_weights,
        v6_weights_path=args.neural_weights,
        v4_latent_prune_top_k=args.latent_prune_top_k,
    )

    print(
        f"Running Frontier Hidden-Test Benchmark | suite={args.suite} | model={cfg.llm.model} | "
        f"modes={modes} | max_steps={args.max_steps} | timeout={cfg.llm.timeout_sec}s",
        flush=True,
    )

    rows: list[FrontierRunResult] = []
    for task in selected:
        for mode in modes:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                repo_dir = Path(tmp)
                materialize_public_task(task, repo_dir)
                print(f"-> Running [{task.name}] mode={mode} ...", flush=True)
                metrics = runner.run(
                    repo_root=repo_dir,
                    task_name=task.name,
                    goal=task.goal,
                    mode=mode,
                    invariants=task.invariants,
                    session_id=f"r1-{task.name}-{mode}",
                )

                # Independent post-run grading: first public tests, then inject hidden tests
                pub_passed, _, pub_parsed, _ = run_unittest_dir(repo_dir, "tests")
                inject_hidden_tests(task, repo_dir)
                hid_passed, _, hid_parsed, hid_out = run_unittest_dir(repo_dir, "hidden_tests")

                res = FrontierRunResult.from_run_metrics(
                    metrics=metrics,
                    task=task,
                    public_passed=pub_passed,
                    pub_parsed=pub_parsed,
                    hidden_passed=hid_passed,
                    hid_parsed=hid_parsed,
                    hidden_output=hid_out,
                )
                rows.append(res)
                graded_log = Path(args.trajectory_dir) / "live_llm_graded_runs.jsonl"
                graded_log.parent.mkdir(parents=True, exist_ok=True)
                with graded_log.open("a", encoding="utf-8") as gfh:
                    gfh.write(
                        json.dumps(
                            {
                                "task_name": res.task_name,
                                "mode": res.mode,
                                "public_passed": res.public_passed,
                                "hidden_passed": res.hidden_passed,
                                "hidden_tests_ok": res.hidden_tests_ok,
                                "hidden_tests_total": res.hidden_tests_total,
                                "public_mirage": res.public_mirage,
                                "hidden_failed_tests": res.hidden_failed_tests,
                                "steps": res.steps,
                                "elapsed_sec": res.elapsed_sec,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                print(
                    f"   done: pub={res.public_passed} ({res.public_tests_ok}/{res.public_tests_total}), "
                    f"hidden={res.hidden_passed} ({res.hidden_tests_ok}/{res.hidden_tests_total}), "
                    f"mirage={res.public_mirage}, steps={res.steps}, time={res.elapsed_sec:.2f}s"
                    + (f", err={res.error}" if res.error else ""),
                    flush=True,
                )
                if len(rows) == 1 and _is_network_unreachable_error(metrics.error):
                    print(f"Fail-fast aborting benchmark: API endpoint unreachable ({metrics.error})", flush=True)
                    raise SystemExit(2)

    print_frontier_table(rows, modes)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "suite": args.suite,
                "model": cfg.llm.model,
                "provider": coder_provider.name,
                "use_llm_predictor": cfg.use_llm_predictor,
                "max_steps": args.max_steps,
                "timeout_sec": cfg.llm.timeout_sec,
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
