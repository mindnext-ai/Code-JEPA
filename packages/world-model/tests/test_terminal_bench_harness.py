"""Offline unit tests for benchmarks/run_terminal_bench.py (no Docker or network calls)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_terminal_bench as rtb  # noqa: E402


class _FakeProvider:
    def __init__(self, responses: list[dict | None]):
        self._responses = list(responses)
        self.last_error = ""

    def is_configured(self) -> bool:
        return True

    def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
        if self._responses:
            return self._responses.pop(0)
        return {"thought": "done", "predicted_outcome": "finish", "action": "finish", "summary": "done"}


class _FakeSandbox:
    def __init__(self, task: rtb.TaskSpec, cmd_results: list[dict] | None = None):
        self.task = task
        self.run_uid = "testuid"
        self.checkpoints: dict[str, str] = {}
        self._cmd_results = list(cmd_results or [])
        self.commands_executed: list[str] = []
        self.files_written: list[tuple[str, str]] = []
        self.rollbacks: list[str] = []
        self.cleaned = False

    def start(self) -> tuple[bool, str]:
        return True, "started"

    def exec_cmd(self, command: str, *, timeout: float = 180.0) -> dict:
        self.commands_executed.append(command)
        block = rtb.is_dangerous_shell_command(command)
        if block:
            return {"ok": False, "exit_code": 126, "output": f"[SAFETY GATE] {block}", "blocked": True}
        if len(self.commands_executed) == 1:
            return {"ok": True, "exit_code": 0, "output": "/app\nbin:python3", "blocked": False}
        if self._cmd_results:
            return self._cmd_results.pop(0)
        return {"ok": True, "exit_code": 0, "output": "ok", "blocked": False}

    def write_file(self, container_path: str, content: str) -> dict:
        self.files_written.append((container_path, content))
        return {"ok": True, "exit_code": 0, "output": f"Wrote {len(content)} chars"}

    def read_files(self, paths: list[str]) -> dict:
        return {"ok": True, "exit_code": 0, "output": "\n".join(f"=== FILE: {p} ===\n1\tok" for p in paths)}

    def patch_file(self, container_path: str, old_str: str, new_str: str) -> dict:
        self.files_written.append((container_path, f"PATCH:{old_str}->{new_str}"))
        return {"ok": True, "exit_code": 0, "output": f"Patched {container_path} (1 replacement)"}

    def create_checkpoint(self, label: str) -> dict:
        cid = f"ckpt_{len(self.checkpoints) + 1}_{label}"
        self.checkpoints[cid] = f"img:{cid}"
        return {"ok": True, "checkpoint_id": cid, "output": f"Saved {cid}"}

    def rollback_to(self, checkpoint_id: str) -> dict:
        if checkpoint_id not in self.checkpoints:
            return {"ok": False, "output": "missing"}
        self.rollbacks.append(checkpoint_id)
        return {"ok": True, "checkpoint_id": checkpoint_id, "output": f"Rolled back to {checkpoint_id}"}

    def cleanup(self, *, remove_image: bool = True) -> None:
        self.cleaned = True


class TerminalBenchHarnessTests(unittest.TestCase):
    def _dummy_task(self) -> rtb.TaskSpec:
        return rtb.TaskSpec(
            task_id="dummy-task",
            task_dir=Path("/tmp/dummy-task"),
            category="Software",
            subcategory="CLI",
            instruction="Produce /app/out.txt",
            artifacts=["/app/out.txt"],
        )

    def test_dangerous_shell_gate(self):
        self.assertIsNotNone(rtb.is_dangerous_shell_command("rm -rf /"))
        self.assertIsNotNone(rtb.is_dangerous_shell_command(":(){ :|:& };:"))
        self.assertIsNotNone(rtb.is_dangerous_shell_command("mkfs.ext4 /dev/sda1"))
        self.assertIsNone(rtb.is_dangerous_shell_command("rm -rf /app/dist && mkdir -p /app/dist"))

    def test_normalize_agent_action_modes(self):
        raw_ckpt = {"thought": "save", "predicted_outcome": "snap", "action": "checkpoint", "label": "base"}
        self.assertEqual(rtb.normalize_agent_action(raw_ckpt, mode="jepa_v5")["action"], "checkpoint")
        self.assertEqual(rtb.normalize_agent_action(raw_ckpt, mode="react")["action"], "invalid")
        self.assertEqual(rtb.normalize_agent_action("not-json-dict", mode="jepa_v5")["action"], "invalid")

    def test_parse_reward_outputs(self):
        self.assertEqual(rtb.parse_reward_outputs("1\n", None, 1), (True, 1.0, "reward.txt"))
        self.assertEqual(rtb.parse_reward_outputs("0\n", None, 0), (False, 0.0, "reward.txt"))
        self.assertEqual(rtb.parse_reward_outputs(None, '{"reward": 1.0}', 1), (True, 1.0, "reward.json"))
        self.assertEqual(rtb.parse_reward_outputs(None, None, 0), (True, 1.0, "exit_code"))
        self.assertEqual(rtb.parse_reward_outputs(None, None, 2), (False, 0.0, "exit_code"))

    def test_compute_surprise_tag(self):
        self.assertTrue(rtb.compute_surprise_tag("Command builds cleanly", 1, "error: missing module"))
        self.assertFalse(rtb.compute_surprise_tag("Test might fail initially", 1, "AssertionError"))
        self.assertFalse(rtb.compute_surprise_tag("Succeeds", 0, "done"))

    def test_jepa_v5_pre_finish_gate_and_cleanup(self):
        task = self._dummy_task()
        sb = _FakeSandbox(
            task,
            cmd_results=[{"ok": True, "exit_code": 0, "output": "verified", "blocked": False}],
        )
        provider = _FakeProvider([
            {
                "thought": "Plan and write output",
                "predicted_outcome": "File written",
                "macro_plan": {
                    "goal_breakdown": ["write output"],
                    "key_files_or_artifacts": ["/app/out.txt"],
                    "verification_checklist": ["cat /app/out.txt"],
                },
                "action": "write_file",
                "path": "/app/out.txt",
                "content": "hello",
            },
            {
                "thought": "Looks complete",
                "predicted_outcome": "Finish task",
                "action": "finish",
                "summary": "wrote file",
            },
            {
                "thought": "Run pre-finish check",
                "predicted_outcome": "cat prints hello",
                "action": "exec",
                "command": "cat /app/out.txt",
            },
            {
                "thought": "Verified",
                "predicted_outcome": "Finish cleanly",
                "action": "finish",
                "summary": "all verified",
            },
        ])
        fake_grade = {
            "passed": True,
            "reward": 1.0,
            "reward_source": "reward.txt",
            "missing_artifacts": [],
            "verifier_output": "1",
        }
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(task, provider, mode="jepa_v5", max_steps=6, sandbox=sb)

        self.assertTrue(res["passed"])
        self.assertTrue(res["verify_gate_triggered"])
        self.assertEqual(res["steps_used"], 4)
        self.assertTrue(sb.cleaned)
        self.assertEqual(sb.files_written, [("/app/out.txt", "hello")])
        self.assertIn("cat /app/out.txt", sb.commands_executed)

    def test_resume_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "results.jsonl"
            rows = [
                {
                    "task_id": "t1",
                    "category": "Software",
                    "mode": "jepa_v5",
                    "passed": True,
                    "steps_used": 10,
                    "est_input_tokens": 1000,
                    "est_output_tokens": 200,
                    "elapsed_sec": 12.5,
                },
                {
                    "task_id": "t2",
                    "category": "Science",
                    "mode": "jepa_v5",
                    "passed": False,
                    "steps_used": 0,
                    "est_input_tokens": 800,
                    "est_output_tokens": 150,
                    "elapsed_sec": 9.5,
                },
                {
                    "task_id": "t3",
                    "category": "ML",
                    "mode": "jepa_v5",
                    "passed": False,
                    "steps_used": 12,
                    "stop_reason": "llm_error",
                    "est_input_tokens": 500,
                    "est_output_tokens": 100,
                    "elapsed_sec": 5.0,
                },
            ]
            jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            done = rtb.load_completed_keys(jpath)
            self.assertEqual(done, {("t1", "jepa_v5")})
            summary = rtb.summarize_results(rows, "jepa_v5")
            self.assertEqual(summary["tasks_evaluated"], 3)
            self.assertEqual(summary["tasks_passed"], 1)
            self.assertEqual(round(summary["pass_rate_pct"], 1), 33.3)
            self.assertEqual(summary["est_total_tokens"], 2750)

    def test_read_files_patch_file_and_working_memory(self):
        task = self._dummy_task()
        act_rf = rtb.normalize_agent_action(
            {"thought": "r", "predicted_outcome": "o", "note": "found config bug", "action": "read_files", "paths": ["/app/a.py", "/app/b.py"]},
            mode="jepa_v5",
        )
        self.assertEqual(act_rf["action"], "read_files")
        self.assertEqual(act_rf["paths"], ["/app/a.py", "/app/b.py"])
        self.assertEqual(act_rf["note"], "found config bug")

        act_pf = rtb.normalize_agent_action(
            {"thought": "p", "predicted_outcome": "o", "action": "patch_file", "path": "/app/a.py", "old_str": "x=1", "new_str": "x=2"},
            mode="jepa_v5",
        )
        self.assertEqual(act_pf["action"], "patch_file")
        prompt = rtb.format_turn_prompt(
            task,
            recon_summary="/app",
            history=[],
            macro_plan=None,
            working_memory=["found config bug"],
            step=2,
            max_steps=80,
        )
        self.assertIn("Persistent Working Memory", prompt)
        self.assertIn("found config bug", prompt)

    def test_stall_detection_stops_early(self):
        task = self._dummy_task()
        sb = _FakeSandbox(
            task,
            cmd_results=[
                {"ok": False, "exit_code": 1, "output": "fail 1", "blocked": False},
                {"ok": False, "exit_code": 1, "output": "fail 2", "blocked": False},
                {"ok": False, "exit_code": 1, "output": "fail 3", "blocked": False},
            ],
        )
        provider = _FakeProvider([
            {"thought": "1", "predicted_outcome": "ok", "action": "exec", "command": "cmd1"},
            {"thought": "2", "predicted_outcome": "ok", "action": "exec", "command": "cmd2"},
            {"thought": "3", "predicted_outcome": "ok", "action": "exec", "command": "cmd3"},
        ])
        fake_grade = {"passed": False, "reward": 0.0, "reward_source": "reward.txt", "missing_artifacts": [], "verifier_output": ""}
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(task, provider, mode="jepa_v5", max_steps=20, max_stall_steps=3, sandbox=sb)
        self.assertEqual(res["stop_reason"], "stall_detected")
        self.assertEqual(res["steps_used"], 3)

    def test_tools_spec_probe_auto_checkpoint_and_regression_rollback(self):
        class _ToolsProvider:
            def __init__(self, replies):
                self.replies = list(replies)
                self.seen_messages = []
                self.last_error = ""

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.seen_messages.append(messages)
                if tools is None:
                    return {
                        "content": "1. Check edge case with negative input.\n2. Check cross-file linkage.",
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 15},
                    }
                if self.replies:
                    return self.replies.pop(0)
                return {
                    "content": "",
                    "tool_calls": [{"id": "c_end", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "done", "predicted_outcome": "ok"})}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }

        task = self._dummy_task()
        sb = _FakeSandbox(
            task,
            cmd_results=[
                {"ok": False, "exit_code": 1, "output": "PASS=3/5", "blocked": False},
                {"ok": False, "exit_code": 1, "output": "PASS=1/5", "blocked": False},
                {"ok": False, "exit_code": 1, "output": "PASS=0/5", "blocked": False},
                {"ok": True, "exit_code": 0, "output": "PASS=5/5", "blocked": False},
            ],
        )
        provider = _ToolsProvider([
            {"content": "Let me think first in prose without tool call.", "tool_calls": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write_spec_probe", "arguments": json.dumps({"content": "print('PASS=3/5')", "run_command": "python3 /tmp/jepa_spec_probe.py", "predicted_outcome": "baseline"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c_w", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "/app/out.txt", "content": "v1", "predicted_outcome": "mutated artifact"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_spec_probe", "arguments": json.dumps({"predicted_outcome": "improved"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "run_spec_probe", "arguments": json.dumps({"predicted_outcome": "improved"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "try finish", "predicted_outcome": "done"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c5", "type": "function", "function": {"name": "run_spec_probe", "arguments": json.dumps({"predicted_outcome": "all pass"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            {"content": "", "tool_calls": [{"id": "c6", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "verified", "predicted_outcome": "done"})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
        ])
        fake_grade = {"passed": True, "reward": 1.0, "reward_source": "reward.txt", "missing_artifacts": [], "verifier_output": "1"}
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(task, provider, mode="jepa_v5", protocol="tools", max_steps=12, max_stall_steps=5, sandbox=sb)

        self.assertTrue(res["passed"])
        self.assertEqual(res["protocol"], "tools")
        self.assertEqual(res["stop_reason"], "finish")
        self.assertEqual(res["probe_runs"], 4)
        self.assertGreaterEqual(res["auto_rollbacks"], 1)
        self.assertGreaterEqual(res["checkpoints_created"], 2)
        self.assertTrue(res["verify_gate_triggered"])
        self.assertTrue(res["adversarial_gate_triggered"])
        self.assertEqual(res["actual_input_tokens"], 180)
        self.assertEqual(sb.rollbacks, ["ckpt_1_best_3"])

    def test_compact_messages_in_place_and_hard_anti_wandering_gate(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "instr"},
            {"role": "assistant", "content": "a" * 700},
            {"role": "tool", "tool_call_id": "t1", "content": "b" * 700},
            {"role": "tool", "tool_call_id": "t2", "content": "recent_tail"},
        ]
        self.assertFalse(rtb.compact_messages_in_place(msgs, trigger_chars=10000, keep_tail=1))
        self.assertTrue(rtb.compact_messages_in_place(msgs, trigger_chars=500, keep_tail=1))
        self.assertEqual(msgs[0]["content"], "sys")
        self.assertIn("...[compacted]", msgs[2]["content"])
        self.assertIn("...[compacted]", msgs[3]["content"])
        self.assertEqual(msgs[4]["content"], "recent_tail")

        class _LoopReadProvider:
            def __init__(self):
                self.seen = []

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.seen.append(messages)
                if len(self.seen) >= 13:
                    return {
                        "content": "",
                        "tool_calls": [{"id": "f", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "stop", "predicted_outcome": "ok"})}}],
                    }
                return {
                    "content": "",
                    "tool_calls": [{"id": f"r{len(self.seen)}", "type": "function", "function": {"name": "read_files", "arguments": json.dumps({"paths": ["/app/x.py"], "predicted_outcome": "read"})}}],
                }

        task = self._dummy_task()
        sb = _FakeSandbox(task)
        prov = _LoopReadProvider()
        fake_grade = {"passed": False, "reward": 0.0, "reward_source": "reward.txt", "missing_artifacts": [], "verifier_output": ""}
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(task, prov, mode="jepa_v5", protocol="tools", max_steps=15, max_stall_steps=15, sandbox=sb)
        tool_msgs = [m.get("content", "") for m in prov.seen[-1] if m.get("role") == "tool"]
        self.assertTrue(any("JEPA HARD GATE" in c for c in tool_msgs))
        self.assertEqual(res["stop_reason"], "finish")

    def test_hybrid_dual_model_critic_spec_architect_and_code_audit(self):
        class _FakeActor:
            def __init__(self):
                self.seen_messages = []
                self.step = 0

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.seen_messages.append(messages)
                self.step += 1
                if self.step == 1:
                    return {
                        "content": "",
                        "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "/app/out.txt", "content": "ok", "predicted_outcome": "wrote file"})}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    }
                if self.step == 2:
                    return {
                        "content": "",
                        "tool_calls": [{"id": "a2", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "done v1", "predicted_outcome": "ok"})}}],
                        "usage": {"prompt_tokens": 110, "completion_tokens": 15},
                    }
                return {
                    "content": "",
                    "tool_calls": [{"id": "a3", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"summary": "fixed after audit", "predicted_outcome": "ok"})}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15},
                }

        class _FakeCritic:
            def __init__(self):
                self.prompts = []

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.prompts.append((messages[0]["content"], messages[1]["content"]))
                if len(self.prompts) == 1:
                    return {
                        "content": "BLUEPRINT: Check /app/out.txt edge case.",
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 12},
                    }
                return {
                    "content": "DEFECT 1: Check newline handling in /app/out.txt.",
                    "tool_calls": [],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 18},
                }

        task = self._dummy_task()
        sb = _FakeSandbox(task)
        actor = _FakeActor()
        critic = _FakeCritic()
        fake_grade = {"passed": True, "reward": 1.0, "reward_source": "reward.txt", "missing_artifacts": [], "verifier_output": "1"}
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(
                task,
                actor,
                mode="jepa_v5",
                protocol="tools",
                max_steps=8,
                max_stall_steps=6,
                sandbox=sb,
                critic_provider=critic,
            )

        self.assertTrue(res["passed"])
        self.assertTrue(res["spec_architect_used"])
        self.assertTrue(res["adversarial_gate_triggered"])
        self.assertEqual(res["critic_calls"], 2)
        self.assertEqual(res["critic_input_tokens"], 100)
        self.assertEqual(res["actor_input_tokens"], 330)
        self.assertEqual(res["actual_input_tokens"], 430)
        self.assertIn("World-Model Spec-Architect Blueprint", actor.seen_messages[0][1]["content"])
        self.assertIn("=== FILE: /app/out.txt ===", critic.prompts[1][1])

    def test_layer0_isolation_audit_and_abort(self):
        task = self._dummy_task()
        sb = _FakeSandbox(task)
        sb.agent_cid = "fake-cid-123"
        sb.exec_cmd = lambda cmd, timeout=20.0: {"ok": True, "exit_code": 0, "output": "LEAK:/tests\n", "blocked": False}

        class _FakeProc:
            returncode = 0
            stdout = b"[]"
            stderr = b""

        with patch.object(rtb, "_run_subprocess", return_value=_FakeProc()):
            iso = rtb.verify_agent_isolation(sb)
        self.assertFalse(iso["ok"])
        self.assertIn("forbidden_path_present:/tests", iso["violations"])

        prov = _FakeProvider([])
        with patch.object(rtb, "_run_subprocess", return_value=_FakeProc()):
            res = rtb.run_task_episode(task, prov, mode="jepa_v5", protocol="tools", sandbox=sb)
        self.assertEqual(res["stop_reason"], "isolation_error")
        self.assertFalse(res["passed"])
        self.assertTrue(sb.cleaned)

    def test_layer0_token_budget_drift_and_trajectory_jsonl(self):
        class _DriftToolsProvider:
            def __init__(self):
                self.calls = 0

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.calls += 1
                fp = "fp_v1" if self.calls == 1 else "fp_v2"
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"c{self.calls}",
                            "type": "function",
                            "function": {
                                "name": "patch_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "/app/out.txt",
                                        "old_str": "a",
                                        "new_str": "b",
                                        "predicted_outcome": "update line",
                                    }
                                ),
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 400,
                        "completion_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 250},
                    },
                    "server_model": "DeepSeek-V4.1-Flash",
                    "system_fingerprint": fp,
                    "cached_tokens": 250,
                }

        task = self._dummy_task()
        sb = _FakeSandbox(task)
        prov = _DriftToolsProvider()
        fake_grade = {
            "passed": False,
            "reward": 0.0,
            "reward_source": "reward.txt",
            "missing_artifacts": [],
            "verifier_output": "",
            "verifier_sec": 1.25,
            "verifier_image_digest": "sha256:ver123",
        }
        with tempfile.TemporaryDirectory() as tmp:
            traj_dir = Path(tmp) / "traj"
            with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
                res = rtb.run_task_episode(
                    task,
                    prov,
                    mode="jepa_v5",
                    protocol="tools",
                    max_steps=10,
                    max_total_tokens=950,
                    trajectory_dir=traj_dir,
                    sandbox=sb,
                )
            self.assertEqual(res["stop_reason"], "token_budget_exceeded")
            self.assertEqual(prov.calls, 2)
            self.assertEqual(res["cached_input_tokens"], 500)
            self.assertEqual(res["server_models_seen"], ["DeepSeek-V4.1-Flash"])
            self.assertEqual(res["system_fingerprints_seen"], ["fp_v1", "fp_v2"])
            self.assertTrue(res["model_drift_detected"])
            self.assertEqual(res["verifier_sec"], 1.25)
            self.assertEqual(res["verifier_image_digest"], "sha256:ver123")
            self.assertEqual(len(res["system_prompt_sha256"]), 64)
            tpath = Path(res["trajectory_path"])
            self.assertTrue(tpath.exists())
            lines = [json.loads(ln) for ln in tpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["tool_name"], "patch_file")
            self.assertIn("--- /app/out.txt", lines[0]["diff_snippet"])
            self.assertEqual(lines[0]["cached_tokens"], 250)

    def test_frozen_heldout12_manifest_determinism_and_zero_dev_overlap(self):
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import build_heldout_manifest as bhm  # noqa: E402

        manifest_path = REPO_ROOT / "data" / "terminal_bench_v41_heldout12.json"
        self.assertTrue(manifest_path.exists())
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        rebuilt = bhm.build_heldout_manifest(count=12)
        self.assertEqual(saved["selected_count"], 12)
        self.assertEqual(saved["manifest_sha256"], rebuilt["manifest_sha256"])
        saved_ids = {t["task_id"] for t in saved["tasks"]}
        self.assertEqual(len(saved_ids & set(bhm.DEV_FAST5_IDS)), 0)
        self.assertEqual(len(saved["category_distribution"]), 7)

    def test_jepa_v8_l1_mode_project_state_tool_and_contract_gate(self):
        class _V8L1Provider:
            def __init__(self):
                self.step = 0
                self.seen_messages = []

            def chat_with_tools(self, messages, tools=None, max_tokens=None, temperature=0.1):
                self.seen_messages.append(list(messages))
                if tools is None:
                    return {
                        "content": "NO_CRITICAL_DEFECTS",
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    }
                self.step += 1
                if self.step == 1:
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "u1",
                                "type": "function",
                                "function": {
                                    "name": "update_project_state",
                                    "arguments": json.dumps(
                                        {
                                            "clauses_update": [
                                                {
                                                    "clause_id": "R1",
                                                    "impl_locus": "/app/out.txt",
                                                    "probe_name": "test_out",
                                                    "status": "verified",
                                                }
                                            ],
                                            "dataflows_update": [
                                                {
                                                    "field_name": "input_val",
                                                    "source": "/app/in.json",
                                                    "transform_locus": "/app/main.py",
                                                    "observable_output": "/app/out.txt",
                                                    "status": "verified",
                                                }
                                            ],
                                            "predicted_outcome": "ledger updated",
                                        }
                                    ),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 40},
                    }
                if self.step == 2:
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {
                                            "path": "/app/out.txt",
                                            "content": "verified",
                                            "predicted_outcome": "output written",
                                        }
                                    ),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 220, "completion_tokens": 30},
                    }
                if self.step == 3:
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "p1",
                                "type": "function",
                                "function": {
                                    "name": "write_spec_probe",
                                    "arguments": json.dumps(
                                        {
                                            "content": "print('PASS=6/6')",
                                            "run_command": "python3 /tmp/jepa_spec_probe.py",
                                            "predicted_outcome": "passes 6/6",
                                        }
                                    ),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 240, "completion_tokens": 35},
                    }
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "f1",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps({"summary": "done", "predicted_outcome": "complete"}),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 250, "completion_tokens": 20},
                }

        task = rtb.TaskSpec(
            task_id="v8l1-demo",
            task_dir=Path("/tmp/v8l1-demo"),
            category="Software",
            subcategory="CLI",
            instruction="The script MUST write `/app/out.txt` with exact value `verified`.",
            artifacts=["/app/out.txt"],
        )
        sb = _FakeSandbox(task, cmd_results=[{"ok": True, "exit_code": 0, "output": "PASS=6/6", "blocked": False}])
        prov = _V8L1Provider()
        fake_grade = {"passed": True, "reward": 1.0, "reward_source": "reward.txt", "missing_artifacts": [], "verifier_output": "1"}
        with patch.object(rtb, "grade_separate_verifier", return_value=fake_grade):
            res = rtb.run_task_episode(task, prov, mode="jepa_v8_l1", protocol="tools", max_steps=10, sandbox=sb)

        self.assertTrue(res["passed"])
        self.assertEqual(res["stop_reason"], "finish")
        self.assertEqual(res["project_state_updates"], 1)
        self.assertTrue(res["project_state_readiness"]["ready"])
        self.assertIn("Persistent Project State (`v8l1-demo`", prov.seen_messages[0][1]["content"])
        self.assertIn("5-Tier Evidence Hierarchy", prov.seen_messages[0][0]["content"])


if __name__ == "__main__":
    unittest.main()
