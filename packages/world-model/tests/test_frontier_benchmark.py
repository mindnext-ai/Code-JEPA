"""Offline verification tests proving solvability & isolation of FRONTIER_TASKS."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_BENCHMARKS_DIR = str(Path(__file__).resolve().parents[3] / "benchmarks")
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from frontier_tasks import (
    FRONTIER_TASKS,
    apply_reference_solution,
    inject_hidden_tests,
    materialize_public_task,
    run_unittest_dir,
)


class FrontierBenchmarkContractTests(unittest.TestCase):
    def test_public_and_hidden_paths_are_strictly_disjoint(self) -> None:
        self.assertEqual(len(FRONTIER_TASKS), 5)
        for task in FRONTIER_TASKS:
            with self.subTest(task=task.name):
                pub = {p.replace("\\", "/").lstrip("/") for p in task.public_files}
                hid = {p.replace("\\", "/").lstrip("/") for p in task.hidden_test_files}
                self.assertFalse(pub & hid)
                self.assertGreaterEqual(len(hid), 1)
                for hp in hid:
                    self.assertTrue(hp.startswith("hidden_tests/"))
                for pp in pub:
                    self.assertFalse(pp.startswith("hidden_tests/"))
                self.assertGreaterEqual(len(pub), 12)

    def test_materialize_public_never_writes_hidden_tests(self) -> None:
        for task in FRONTIER_TASKS:
            with self.subTest(task=task.name):
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                    repo = Path(tmp)
                    materialize_public_task(task, repo)
                    self.assertFalse((repo / "hidden_tests").exists())

    def test_initial_repos_fail_public_and_hidden_tests(self) -> None:
        for task in FRONTIER_TASKS:
            with self.subTest(task=task.name):
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                    repo = Path(tmp)
                    materialize_public_task(task, repo)
                    pub_ok, _, _, pub_out = run_unittest_dir(repo, "tests")
                    self.assertFalse(pub_ok, f"Expected initial public tests to fail for {task.name}:\n{pub_out}")

                    inject_hidden_tests(task, repo)
                    hid_ok, _, _, hid_out = run_unittest_dir(repo, "hidden_tests")
                    self.assertFalse(hid_ok, f"Expected initial hidden tests to fail for {task.name}:\n{hid_out}")

    def test_reference_solutions_pass_all_public_and_hidden_tests(self) -> None:
        for task in FRONTIER_TASKS:
            with self.subTest(task=task.name):
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                    repo = Path(tmp)
                    materialize_public_task(task, repo)
                    apply_reference_solution(task, repo)

                    pub_ok, _, pub_parsed, pub_out = run_unittest_dir(repo, "tests")
                    self.assertTrue(pub_ok, f"Reference public tests failed for {task.name}:\n{pub_out}")
                    self.assertGreaterEqual(len(pub_parsed), 1)
                    self.assertTrue(all(v == "pass" for v in pub_parsed.values()))

                    inject_hidden_tests(task, repo)
                    hid_ok, _, hid_parsed, hid_out = run_unittest_dir(repo, "hidden_tests")
                    self.assertTrue(hid_ok, f"Reference hidden tests failed for {task.name}:\n{hid_out}")
                    self.assertGreaterEqual(len(hid_parsed), 4)
                    self.assertTrue(all(v == "pass" for v in hid_parsed.values()))


if __name__ == "__main__":
    unittest.main()
