"""Stage 2 Equal-Budget Ablation Runner: Group C (Best-of-2) vs Group D (Lazy Fork) vs Group E (+Safety Gate Patch).

100% single lightweight model (`DeepSeek-V4.1-Flash`), zero hidden-test leakage, strict Harbor
separate-verifier grading, and Layer 0 isolation + fingerprint + semantic trajectory logging.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "packages" / "world-model" / "src"
BENCH_DIR = REPO_ROOT / "benchmarks"
for _p in (str(SRC_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_terminal_bench as rtb  # noqa: E402
from jepa_world_model.config import WorldModelConfig  # noqa: E402
from jepa_world_model.cross_world import (  # noqa: E402
    CandidateMetrics,
    ForkHypothesis,
    ProbeRecord,
    admit_cross_probe,
    build_hypothesis_generator_prompt,
    evaluate_monotonic_safety_gate,
    parse_fork_hypotheses,
    rank_candidates_lexicographic,
)
from jepa_world_model.llm import create_llm_provider  # noqa: E402
from jepa_world_model.semantic_contract import PersistentProjectState  # noqa: E402


def _read_container_file_raw(sb: rtb.DockerSandbox, container_path: str) -> str:
    """Read raw UTF-8 text of a file inside a running container (empty string if missing)."""
    if not sb.agent_cid:
        return ""
    proc = rtb._run_subprocess(
        ["docker", "exec", sb.agent_cid, "bash", "-lc", f'if [ -f "{container_path}" ]; then cat "{container_path}"; fi'],
        timeout=20.0,
    )
    if proc.returncode != 0:
        return ""
    return rtb._decode_bytes(proc.stdout)


def _write_and_run_probe_in_image(
    image_ref: str,
    probe_path: str,
    probe_source: str,
    run_command: str,
    *,
    cmd_timeout: float = 120.0,
    tag_prefix: str = "eval",
) -> tuple[int, float, str]:
    """Run one probe script inside a fresh disposable container spawned from `image_ref`."""
    cid = ""
    cname = f"tb41-s2-{tag_prefix}-{uuid.uuid4().hex[:8]}"
    try:
        rproc = rtb._run_subprocess(
            ["docker", "run", "-d", "--name", cname, image_ref, "sleep", "infinity"],
            timeout=60.0,
        )
        if rproc.returncode != 0:
            return 126, 0.0, f"failed to spawn container from {image_ref}"
        cid = rtb._decode_bytes(rproc.stdout).strip() or cname

        b64_payload = base64.b64encode(probe_source.encode("utf-8"))
        target_paths = [probe_path]
        for m_path in re.findall(r"(/tmp/[A-Za-z0-9_.\-/]+\.(?:py|sh|ts|js))", run_command):
            if m_path not in target_paths:
                target_paths.append(m_path)
        for tp in target_paths:
            wproc = rtb._run_subprocess(
                [
                    "docker",
                    "exec",
                    "-i",
                    cid,
                    "bash",
                    "-c",
                    'p="$1"; mkdir -p "$(dirname "$p")" && base64 -d > "$p"',
                    "_",
                    tp,
                ],
                input_bytes=b64_payload,
                timeout=30.0,
            )
            if wproc.returncode != 0:
                return 126, 0.0, f"failed writing probe {tp} into eval container"

        try:
            eproc = rtb._run_subprocess(
                ["docker", "exec", cid, "bash", "-lc", run_command],
                timeout=cmd_timeout,
            )
            combined = (rtb._decode_bytes(eproc.stdout) + "\n" + rtb._decode_bytes(eproc.stderr)).strip()
            _, score = rtb.parse_probe_score(eproc.returncode, combined)
            return eproc.returncode, score, rtb.truncate_output(combined, 1400)
        except Exception as exc:
            return 124, 0.0, f"probe timeout/error: {exc}"
    finally:
        if cid:
            rtb._run_subprocess(["docker", "rm", "-f", cid], timeout=30.0)


def _commit_container_snapshot(cid: str, tag: str) -> bool:
    proc = rtb._run_subprocess(["docker", "commit", cid, tag], timeout=90.0)
    return proc.returncode == 0


def _grade_snapshot_image(
    image_ref: str,
    task: rtb.TaskSpec,
    *,
    remove_verifier_image: bool = False,
) -> dict[str, Any]:
    """Spawn a temporary container from `image_ref`, run Harbor separate Verifier, and clean up."""
    temp_sb = rtb.DockerSandbox(task=task)
    temp_sb.agent_image = image_ref
    cname = f"tb41-s2-grade-{rtb.safe_docker_slug(task.task_id)}-{temp_sb.run_uid}"
    try:
        proc = rtb._run_subprocess(
            ["docker", "run", "-d", "--name", cname, image_ref, "sleep", "infinity"],
            timeout=60.0,
        )
        if proc.returncode != 0:
            return {
                "passed": False,
                "reward": 0.0,
                "reward_source": "grade_spawn_error",
                "missing_artifacts": [],
                "verifier_output": rtb._decode_bytes(proc.stderr),
                "verifier_sec": 0.0,
                "verifier_image_digest": "",
            }
        temp_sb.agent_cid = rtb._decode_bytes(proc.stdout).strip() or cname
        return rtb.grade_separate_verifier(temp_sb, task, remove_image=remove_verifier_image)
    finally:
        if temp_sb.agent_cid:
            rtb._run_subprocess(["docker", "rm", "-f", temp_sb.agent_cid], timeout=30.0)


def _run_world_branch(
    task: rtb.TaskSpec,
    llm_cfg: Any,
    *,
    world_id: str,
    mode: str,
    max_steps: int,
    task_timeout: float,
    max_net_tokens: int,
    max_total_tokens: int,
    cmd_timeout: float,
    temperature: float,
    extra_init_context: str,
    trajectory_dir: Path | None,
    base_image_override: str | None = None,
) -> dict[str, Any]:
    """Run one isolated world branch inside Docker, commit its final snapshot, and harvest probe scripts."""
    provider = create_llm_provider(llm_cfg)
    sb = rtb.DockerSandbox(task=task)
    snapshot_tag = f"tb41-s2-{rtb.safe_docker_slug(task.task_id)}-{world_id.lower()}-{sb.run_uid}"

    try:
        if base_image_override:
            sb.agent_image = base_image_override
            cname = f"tb41-s2-{rtb.safe_docker_slug(task.task_id)}-{world_id.lower()}-{sb.run_uid}"
            t0 = time.time()
            proc = rtb._run_subprocess(
                ["docker", "run", "-d", "--name", cname, base_image_override, "sleep", "infinity"],
                timeout=60.0,
            )
            sb.build_sec = round(time.time() - t0, 2)
            if proc.returncode != 0:
                return {"ok": False, "world_id": world_id, "error": rtb._decode_bytes(proc.stderr)}
            sb.agent_cid = rtb._decode_bytes(proc.stdout).strip() or cname
            sb.agent_image_digest = rtb.get_docker_image_digest(base_image_override)
        else:
            ok_start, start_msg = sb.start()
            if not ok_start:
                return {"ok": False, "world_id": world_id, "error": start_msg}

        iso = rtb.verify_agent_isolation(sb)
        if not iso["ok"]:
            return {"ok": False, "world_id": world_id, "error": f"isolation_error:{iso['violations']}", "isolation_audit": iso}

        recon_res = sb.exec_cmd(
            "pwd; ls -la; if [ -d /app ]; then echo '--- /app ---'; ls -la /app; fi; "
            "for b in python3 uv bun node cargo go gcc g++ rustc; do command -v $b >/dev/null && echo \"bin:$b\"; done",
            timeout=30.0,
        )
        w_traj = (trajectory_dir / world_id.lower()) if trajectory_dir is not None else None
        meta = rtb._run_tools_episode_loop(
            task,
            provider,
            sb,
            recon_res["output"],
            mode=mode,
            max_steps=max_steps,
            task_timeout=task_timeout,
            max_stall_steps=10,
            cmd_timeout=cmd_timeout,
            max_total_tokens=max_total_tokens,
            max_net_tokens=max_net_tokens,
            trajectory_dir=w_traj,
            extra_init_context=extra_init_context,
            temperature=temperature,
        )

        # Harvest all probe scripts written by this world before container cleanup
        probes_harvested: list[dict[str, str]] = []
        probe_recs = dict(meta.get("probe_records") or {})
        if not probe_recs and meta.get("probe_cmd"):
            probe_recs["/tmp/jepa_spec_probe.py"] = str(meta["probe_cmd"])
        for p_path, r_cmd in probe_recs.items():
            src = _read_container_file_raw(sb, p_path)
            if src.strip():
                probes_harvested.append({"probe_path": p_path, "run_command": r_cmd, "source": src})

        committed = _commit_container_snapshot(sb.agent_cid, snapshot_tag)
        return {
            "ok": committed,
            "world_id": world_id,
            "snapshot_image": snapshot_tag if committed else "",
            "agent_image": sb.agent_image,
            "agent_image_digest": sb.agent_image_digest,
            "build_sec": sb.build_sec,
            "isolation_audit": iso,
            "probes": probes_harvested,
            "meta": meta,
        }
    finally:
        sb.cleanup(remove_image=False)


def _sum_world_tokens(worlds: list[dict[str, Any]], extra_in: int = 0, extra_out: int = 0) -> dict[str, Any]:
    raw_in = extra_in + sum(int(w.get("meta", {}).get("actual_input_tokens", 0)) for w in worlds)
    raw_out = extra_out + sum(int(w.get("meta", {}).get("actual_output_tokens", 0)) for w in worlds)
    cached = sum(int(w.get("meta", {}).get("cached_input_tokens", 0)) for w in worlds)
    net = extra_in + extra_out + sum(int(w.get("meta", {}).get("net_effective_tokens", 0)) for w in worlds)
    models = sorted({m for w in worlds for m in (w.get("meta", {}).get("server_models_seen") or [])})
    fps = sorted({f for w in worlds for f in (w.get("meta", {}).get("system_fingerprints_seen") or [])})
    return {
        "actual_input_tokens": raw_in,
        "actual_output_tokens": raw_out,
        "est_input_tokens": raw_in,
        "est_output_tokens": raw_out,
        "cached_input_tokens": cached,
        "net_effective_tokens": net,
        "server_models_seen": models,
        "system_fingerprints_seen": fps,
        "model_drift_detected": len(models) > 1 or len(fps) > 1,
    }


def run_group_c_best_of_2(
    task: rtb.TaskSpec,
    llm_cfg: Any,
    *,
    total_net_tokens: int = 700000,
    max_raw_per_world: int = 4500000,
    total_timeout: float = 3600.0,
    max_steps_per_world: int = 75,
    cmd_timeout: float = 180.0,
    trajectory_dir: Path | None = None,
) -> dict[str, Any]:
    """Group C (Equal-Budget Best-of-2 Baseline): K=2 independent `jepa_v5` runs, self-probe selection."""
    started = time.time()
    per_world_net = max(50000, total_net_tokens // 2)
    per_world_timeout = max(300.0, total_timeout / 2.0)
    snapshots_to_clean: list[str] = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                _run_world_branch,
                task,
                llm_cfg,
                world_id="W1",
                mode="jepa_v5",
                max_steps=max_steps_per_world,
                task_timeout=per_world_timeout,
                max_net_tokens=per_world_net,
                max_total_tokens=max_raw_per_world,
                cmd_timeout=cmd_timeout,
                temperature=0.25,
                extra_init_context="",
                trajectory_dir=trajectory_dir,
            )
            f2 = pool.submit(
                _run_world_branch,
                task,
                llm_cfg,
                world_id="W2",
                mode="jepa_v5",
                max_steps=max_steps_per_world,
                task_timeout=per_world_timeout,
                max_net_tokens=per_world_net,
                max_total_tokens=max_raw_per_world,
                cmd_timeout=cmd_timeout,
                temperature=0.25,
                extra_init_context="",
                trajectory_dir=trajectory_dir,
            )
            w1, w2 = f1.result(), f2.result()

        for w in (w1, w2):
            if w.get("snapshot_image"):
                snapshots_to_clean.append(w["snapshot_image"])

        valid_worlds = [w for w in (w1, w2) if w.get("ok") and w.get("snapshot_image")]
        if not valid_worlds:
            return {
                "task_id": task.task_id,
                "category": task.category,
                "mode": "group_c_best_of_2",
                "passed": False,
                "reward": 0.0,
                "stop_reason": "world_error",
                "error": f"W1={w1.get('error')} W2={w2.get('error')}",
                "elapsed_sec": round(time.time() - started, 2),
                **_sum_world_tokens([w1, w2]),
            }

        # Self-probe selection (standard Best-of-2: NO cross-world probing)
        base_img = valid_worlds[0]["agent_image"]
        scored: list[tuple[tuple[int, float, int], dict[str, Any]]] = []
        for w in valid_worlds:
            admitted_self = 0
            best_score = float(w["meta"].get("best_probe_score") or 0.0)
            for idx, pr in enumerate(w.get("probes") or [], 1):
                b_exit, _, _ = _write_and_run_probe_in_image(
                    base_img, pr["probe_path"], pr["source"], pr["run_command"], cmd_timeout=90.0, tag_prefix="cbase"
                )
                s_exit, s_score, _ = _write_and_run_probe_in_image(
                    w["snapshot_image"], pr["probe_path"], pr["source"], pr["run_command"], cmd_timeout=90.0, tag_prefix="cself"
                )
                rec = admit_cross_probe(
                    probe_id=f"{w['world_id']}_P{idx}",
                    author_world=w["world_id"],
                    clause_id="SELF",
                    public_contract_target=pr["probe_path"],
                    scope="public_cli",
                    probe_path=pr["probe_path"],
                    run_command=pr["run_command"],
                    probe_source=pr["source"],
                    baseline_exit_code=b_exit,
                    author_exit_code=s_exit,
                    peer_exit_code=0,
                    author_score=s_score,
                )
                if rec.mutation_kill_passed:
                    admitted_self += 1
                    best_score = max(best_score, s_score)
            finished_clean = 1 if w["meta"].get("stop_reason") == "finish" else 0
            scored.append(((admitted_self, best_score, finished_clean), w))

        scored.sort(key=lambda item: item[0], reverse=True)
        winner = scored[0][1]
        grade = _grade_snapshot_image(winner["snapshot_image"], task)
        toks = _sum_world_tokens([w1, w2])
        return {
            "task_id": task.task_id,
            "category": task.category,
            "mode": "group_c_best_of_2",
            "passed": grade["passed"],
            "reward": grade["reward"],
            "reward_source": grade["reward_source"],
            "missing_artifacts": grade["missing_artifacts"],
            "verifier_output": grade["verifier_output"],
            "verifier_sec": grade.get("verifier_sec", 0.0),
            "selected_world": winner["world_id"],
            "worlds_summary": [
                {
                    "world_id": w["world_id"],
                    "stop_reason": w.get("meta", {}).get("stop_reason"),
                    "steps_used": w.get("meta", {}).get("steps_used"),
                    "best_probe_score": w.get("meta", {}).get("best_probe_score"),
                    "net_effective_tokens": w.get("meta", {}).get("net_effective_tokens"),
                }
                for w in (w1, w2)
            ],
            "steps_used": sum(int(w.get("meta", {}).get("steps_used", 0)) for w in (w1, w2)),
            "stop_reason": winner["meta"].get("stop_reason", "finish"),
            "elapsed_sec": round(time.time() - started, 2),
            **toks,
        }
    finally:
        for img in snapshots_to_clean:
            rtb._run_subprocess(["docker", "rmi", "-f", img], timeout=30.0)


def run_group_de_lazy_fork_and_patch(
    task: rtb.TaskSpec,
    llm_cfg: Any,
    *,
    total_net_tokens: int = 700000,
    max_raw_per_world: int = 4500000,
    total_timeout: float = 3600.0,
    max_steps_per_world: int = 70,
    cmd_timeout: float = 180.0,
    trajectory_dir: Path | None = None,
) -> dict[str, Any]:
    """Unified Paired Group D (V8'' Lazy Semantic Fork + Mutation-Killed Critic) & Group E (+Layer 4 Safety-Gated Patch)."""
    started = time.time()
    per_world_net = max(50000, int(total_net_tokens * 0.43))
    patch_net_budget = max(40000, int(total_net_tokens * 0.14))
    per_world_timeout = max(300.0, total_timeout * 0.44)
    snapshots_to_clean: list[str] = []

    # Step 0.5: Generate 2 mutually exclusive spec-grounded hypotheses H1 != H2
    hyp_in_tok = 0
    hyp_out_tok = 0
    base_sb = rtb.DockerSandbox(task=task)
    ok_base, base_msg = base_sb.start()
    if not ok_base:
        return {"error": base_msg, "group_d": None, "group_e": None}
    base_image = base_sb.agent_image
    try:
        iso0 = rtb.verify_agent_isolation(base_sb)
        if not iso0["ok"]:
            return {"error": f"isolation_error:{iso0['violations']}", "group_d": None, "group_e": None}
        init_snap = rtb._collect_workspace_snapshot(base_sb, [], max_chars=9000)
    finally:
        base_sb.cleanup(remove_image=False)

    ledger = PersistentProjectState.from_instruction(task.task_id, task.instruction)
    h_sys, h_usr = build_hypothesis_generator_prompt(
        task.task_id, task.instruction, ledger.render_compact_block(max_chars=2600), init_snap
    )
    planner = create_llm_provider(llm_cfg)
    raw_hyp = None
    if callable(getattr(planner, "chat_with_tools", None)):
        h_reply = planner.chat_with_tools(
            [{"role": "system", "content": h_sys}, {"role": "user", "content": h_usr}],
            tools=None,
            max_tokens=1600,
            temperature=0.2,
        )
        if isinstance(h_reply, dict):
            h_usage = h_reply.get("usage") if isinstance(h_reply.get("usage"), dict) else {}
            hyp_in_tok = int(h_usage.get("prompt_tokens") or 0)
            hyp_out_tok = int(h_usage.get("completion_tokens") or 0)
            h_text = str(h_reply.get("content") or h_reply.get("reasoning_content") or "")
            raw_hyp = rtb.extract_json_object(h_text)
    if raw_hyp is None:
        raw_hyp = planner.complete_json(h_sys, h_usr, max_tokens=1200)
        h_meta = getattr(planner, "last_response_meta", {}) or {}
        hyp_in_tok += int(h_meta.get("prompt_tokens") or 0)
        hyp_out_tok += int(h_meta.get("completion_tokens") or 0)
    hypotheses: list[ForkHypothesis] = parse_fork_hypotheses(raw_hyp, task.task_id)

    def _hyp_prompt_block(h: ForkHypothesis) -> str:
        return (
            f"### Layer 2 Assigned Semantic Fork Hypothesis (`{h.world_id}` / Clause `{h.clause_id}`)\n"
            f"- Core Hypothesis: {h.hypothesis}\n"
            f"- Spec Citation: {h.spec_quote}\n"
            f"- Repo Evidence: {h.repo_evidence}\n"
            "- Requirement: Write a thorough public-contract `/tmp/jepa_spec_probe.py` (with >=6 explicit assertions "
            "that FAIL on unfixed baseline and PASS on your fix) testing this hypothesis and all [MUST]/[SCHEMA] clauses."
        )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                _run_world_branch,
                task,
                llm_cfg,
                world_id="W1",
                mode="jepa_v8_l1",
                max_steps=max_steps_per_world,
                task_timeout=per_world_timeout,
                max_net_tokens=per_world_net,
                max_total_tokens=max_raw_per_world,
                cmd_timeout=cmd_timeout,
                temperature=0.15,
                extra_init_context=_hyp_prompt_block(hypotheses[0]),
                trajectory_dir=trajectory_dir,
            )
            f2 = pool.submit(
                _run_world_branch,
                task,
                llm_cfg,
                world_id="W2",
                mode="jepa_v8_l1",
                max_steps=max_steps_per_world,
                task_timeout=per_world_timeout,
                max_net_tokens=per_world_net,
                max_total_tokens=max_raw_per_world,
                cmd_timeout=cmd_timeout,
                temperature=0.2,
                extra_init_context=_hyp_prompt_block(hypotheses[1]),
                trajectory_dir=trajectory_dir,
            )
            w1, w2 = f1.result(), f2.result()

        for w in (w1, w2):
            if w.get("snapshot_image"):
                snapshots_to_clean.append(w["snapshot_image"])

        valid_worlds = [w for w in (w1, w2) if w.get("ok") and w.get("snapshot_image")]
        if not valid_worlds:
            err_row = {
                "task_id": task.task_id,
                "category": task.category,
                "passed": False,
                "reward": 0.0,
                "stop_reason": "world_error",
                "error": f"W1={w1.get('error')} W2={w2.get('error')}",
                "elapsed_sec": round(time.time() - started, 2),
                **_sum_world_tokens([w1, w2], hyp_in_tok, hyp_out_tok),
            }
            return {"group_d": {**err_row, "mode": "group_d_lazy_fork"}, "group_e": {**err_row, "mode": "group_e_safety_patch"}}

        # Layer 3: Mutation-Killed Cross-World Behavioral Critic (0 LLM tokens)
        all_probe_records: list[ProbeRecord] = []
        probe_sources_by_id: dict[str, dict[str, str]] = {}
        peer_fail_logs: dict[str, str] = {}

        if len(valid_worlds) == 2:
            pairs = [(valid_worlds[0], valid_worlds[1]), (valid_worlds[1], valid_worlds[0])]
        else:
            pairs = [(valid_worlds[0], valid_worlds[0])]

        for author_w, peer_w in pairs:
            wid = author_w["world_id"]
            for idx, pr in enumerate(author_w.get("probes") or [], 1):
                pid = f"{wid}_P{idx}"
                b_exit, _, _ = _write_and_run_probe_in_image(
                    base_image, pr["probe_path"], pr["source"], pr["run_command"], cmd_timeout=90.0, tag_prefix="dbase"
                )
                a_exit, a_score, _ = _write_and_run_probe_in_image(
                    author_w["snapshot_image"], pr["probe_path"], pr["source"], pr["run_command"], cmd_timeout=90.0, tag_prefix="dauth"
                )
                if peer_w["world_id"] != wid:
                    p_exit, p_score, p_out = _write_and_run_probe_in_image(
                        peer_w["snapshot_image"], pr["probe_path"], pr["source"], pr["run_command"], cmd_timeout=90.0, tag_prefix="dpeer"
                    )
                else:
                    p_exit, p_score, p_out = a_exit, a_score, ""

                rec = admit_cross_probe(
                    probe_id=pid,
                    author_world=wid,
                    clause_id=hypotheses[0].clause_id if wid == "W1" else hypotheses[1].clause_id,
                    public_contract_target=pr["probe_path"],
                    scope="public_cli",
                    probe_path=pr["probe_path"],
                    run_command=pr["run_command"],
                    probe_source=pr["source"],
                    baseline_exit_code=b_exit,
                    author_exit_code=a_exit,
                    peer_exit_code=p_exit,
                    author_score=a_score,
                    peer_score=p_score,
                )
                all_probe_records.append(rec)
                probe_sources_by_id[pid] = pr
                if rec.mutation_kill_passed and p_exit != 0:
                    peer_fail_logs[f"{peer_w['world_id']}::{pid}"] = p_out

        admitted = [r for r in all_probe_records if r.mutation_kill_passed]
        metrics_by_wid: dict[str, CandidateMetrics] = {}
        for w in valid_worlds:
            wid = w["world_id"]
            adm_passed = 0
            cross_passed = 0
            cross_total = 0
            failed_cross_ids: list[str] = []
            for r in admitted:
                if r.author_world == wid:
                    if r.author_exit_code == 0:
                        adm_passed += 1
                else:
                    cross_total += 1
                    if r.peer_exit_code == 0:
                        adm_passed += 1
                        cross_passed += 1
                    else:
                        failed_cross_ids.append(r.probe_id)
            metrics_by_wid[wid] = CandidateMetrics(
                world_id=wid,
                checkpoint_image=w["snapshot_image"],
                admitted_probes_passed=adm_passed,
                admitted_probes_total=len(admitted),
                own_probe_assertions=float(w["meta"].get("best_probe_score") or 0.0),
                cross_probes_passed=cross_passed,
                cross_probes_total=cross_total,
                mutation_killed_regressions=0,
                latent_energy=0.0,
                timed_out=(w["meta"].get("stop_reason") == "task_timeout"),
                net_tokens_used=int(w["meta"].get("net_effective_tokens") or 0),
                steps_used=int(w["meta"].get("steps_used") or 0),
                failed_cross_probe_ids=failed_cross_ids,
            )

        ranked = rank_candidates_lexicographic(list(metrics_by_wid.values()))
        best_m = ranked[0]
        best_w = next(w for w in valid_worlds if w["world_id"] == best_m.world_id)

        # Grade Group D (W_best before Layer-4 patch)
        grade_d = _grade_snapshot_image(best_w["snapshot_image"], task)
        toks_d = _sum_world_tokens([w1, w2], hyp_in_tok, hyp_out_tok)
        group_d_row = {
            "task_id": task.task_id,
            "category": task.category,
            "mode": "group_d_lazy_fork",
            "passed": grade_d["passed"],
            "reward": grade_d["reward"],
            "reward_source": grade_d["reward_source"],
            "missing_artifacts": grade_d["missing_artifacts"],
            "verifier_output": grade_d["verifier_output"],
            "verifier_sec": grade_d.get("verifier_sec", 0.0),
            "selected_world": best_m.world_id,
            "hypotheses": [
                {"world_id": h.world_id, "clause_id": h.clause_id, "hypothesis": h.hypothesis[:180]} for h in hypotheses
            ],
            "probes_evaluated": len(all_probe_records),
            "probes_admitted_mutation_kill": len(admitted),
            "probe_admission_details": [r.to_dict() for r in all_probe_records],
            "candidate_rankings": [m.to_dict() for m in ranked],
            "steps_used": sum(int(w.get("meta", {}).get("steps_used", 0)) for w in (w1, w2)),
            "stop_reason": best_w["meta"].get("stop_reason", "finish"),
            "elapsed_sec": round(time.time() - started, 2),
            **toks_d,
        }

        # Layer 4: Targeted Patch + 4-Tier Monotonic Safety Gate -> Group E
        patch_attempted = False
        safety_gate_res: dict[str, Any] = {"accepted": False, "admitted_probe_gain": 0, "reasons": ["no_failed_admitted_cross_probe"]}
        patch_w: dict[str, Any] | None = None
        grade_e = grade_d
        selected_e_world = best_m.world_id

        if best_m.failed_cross_probe_ids:
            patch_attempted = True
            target_pid = best_m.failed_cross_probe_ids[0]
            target_pr = probe_sources_by_id[target_pid]
            fail_log = peer_fail_logs.get(f"{best_m.world_id}::{target_pid}", "")
            patch_context = (
                "### Layer 4 Targeted Patch Directive (STRICT MINIMAL SURGICAL FIX)\n"
                f"Your current codebase (`{best_m.world_id}`) is the leading candidate, BUT an independent sibling "
                f"world's baseline-killing public-contract probe (`{target_pid}`) FAILED on your code:\n"
                f"- Probe Path: `{target_pr['probe_path']}` (command: `{target_pr['run_command']}`)\n"
                f"- Observed Failure on Your Code:\n```\n{fail_log[:1200]}\n```\n"
                f"- Failing Probe Source (public contract):\n```python\n{target_pr['source'][:2800]}\n```\n"
                "Apply ONLY the minimal surgical code fix needed to satisfy this public contract WITHOUT breaking any "
                "existing functionality or your own spec probe. Verify with `exec`, then call `finish`."
            )
            patch_w = _run_world_branch(
                task,
                llm_cfg,
                world_id="W_patch",
                mode="jepa_v8_l1",
                max_steps=16,
                task_timeout=480.0,
                max_net_tokens=patch_net_budget,
                max_total_tokens=1200000,
                cmd_timeout=cmd_timeout,
                temperature=0.1,
                extra_init_context=patch_context,
                trajectory_dir=trajectory_dir,
                base_image_override=best_w["snapshot_image"],
            )
            if patch_w.get("snapshot_image"):
                snapshots_to_clean.append(patch_w["snapshot_image"])

            if patch_w.get("ok") and patch_w.get("snapshot_image"):
                # Re-run ALL admitted probes from BOTH worlds on W* to enforce 4-tier monotonic gate
                p_passed = 0
                p_regressions = 0
                for r in admitted:
                    pr_obj = probe_sources_by_id[r.probe_id]
                    ex_code, _, _ = _write_and_run_probe_in_image(
                        patch_w["snapshot_image"],
                        pr_obj["probe_path"],
                        pr_obj["source"],
                        pr_obj["run_command"],
                        cmd_timeout=90.0,
                        tag_prefix="egate",
                    )
                    was_passing_on_best = (
                        (r.author_world == best_m.world_id and r.author_exit_code == 0)
                        or (r.author_world != best_m.world_id and r.peer_exit_code == 0)
                    )
                    if ex_code == 0:
                        p_passed += 1
                    elif was_passing_on_best:
                        p_regressions += 1

                patched_m = CandidateMetrics(
                    world_id="W_patch",
                    checkpoint_image=patch_w["snapshot_image"],
                    admitted_probes_passed=p_passed,
                    admitted_probes_total=len(admitted),
                    mutation_killed_regressions=p_regressions,
                    timed_out=(patch_w["meta"].get("stop_reason") == "task_timeout"),
                    net_tokens_used=int(patch_w["meta"].get("net_effective_tokens") or 0),
                    steps_used=int(patch_w["meta"].get("steps_used") or 0),
                )
                safety_gate_res = evaluate_monotonic_safety_gate(best_m, patched_m, min_gain=1)
                if safety_gate_res["accepted"]:
                    grade_e = _grade_snapshot_image(patch_w["snapshot_image"], task)
                    selected_e_world = "W_patch"

        all_w_e = [w1, w2] + ([patch_w] if patch_w is not None else [])
        toks_e = _sum_world_tokens(all_w_e, hyp_in_tok, hyp_out_tok)
        group_e_row = {
            **group_d_row,
            "mode": "group_e_safety_patch",
            "passed": grade_e["passed"],
            "reward": grade_e["reward"],
            "reward_source": grade_e["reward_source"],
            "missing_artifacts": grade_e["missing_artifacts"],
            "verifier_output": grade_e["verifier_output"],
            "verifier_sec": grade_e.get("verifier_sec", 0.0),
            "selected_world": selected_e_world,
            "patch_attempted": patch_attempted,
            "safety_gate": safety_gate_res,
            "steps_used": sum(int(w.get("meta", {}).get("steps_used", 0)) for w in all_w_e),
            "elapsed_sec": round(time.time() - started, 2),
            **toks_e,
        }
        return {"group_d": group_d_row, "group_e": group_e_row}
    finally:
        for img in snapshots_to_clean:
            rtb._run_subprocess(["docker", "rmi", "-f", img], timeout=30.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2 Equal-Budget Ablation (Group C vs Group D/E).")
    parser.add_argument("--arm", choices=("group_c", "group_de"), required=True)
    parser.add_argument("--tasks-root", type=Path, default=rtb.DEFAULT_TASKS_ROOT)
    parser.add_argument(
        "--task-id",
        type=str,
        default="bun-sourcemap-leak,cargo-flight-dispatch,data-anonymization,batched-eval-parity",
    )
    parser.add_argument("--total-net-tokens", type=int, default=700000)
    parser.add_argument("--max-raw-per-world", type=int, default=4500000)
    parser.add_argument("--task-timeout", type=float, default=3600.0)
    parser.add_argument("--max-steps-per-world", type=int, default=75)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--cmd-timeout", type=float, default=180.0)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--trajectory-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume from existing --output-json by skipping completed task_ids.")
    args = parser.parse_args(argv)

    cfg = WorldModelConfig.from_env(dotenv_path=args.env_file)
    cfg.use_llm_predictor = False
    cfg.llm.timeout_sec = max(10.0, float(args.timeout))
    if not create_llm_provider(cfg.llm).is_configured():
        print("[ERROR] Missing JEPA_API_KEY in .env", file=sys.stderr)
        return 2

    task_ids = [t.strip() for t in args.task_id.split(",") if t.strip()]
    print(
        f"Stage2 Arm={args.arm} Model={cfg.llm.model} Tasks={len(task_ids)} "
        f"TotalNetBudget={args.total_net_tokens} MaxRawPerWorld={args.max_raw_per_world} Resume={args.resume}"
    )

    rows_primary: list[dict[str, Any]] = []
    rows_secondary: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if args.resume and args.output_json.exists():
        try:
            prev = json.loads(args.output_json.read_text(encoding="utf-8"))
            if args.arm == "group_c":
                rows_primary = list(prev.get("results") or [])
            else:
                rows_primary = list(prev.get("group_d_results") or [])
                rows_secondary = list(prev.get("group_e_results") or [])
            completed_ids = {str(r.get("task_id")) for r in rows_primary if r.get("task_id")}
            if completed_ids:
                print(f"[RESUME] Loaded {len(completed_ids)} completed tasks from {args.output_json}: {sorted(completed_ids)}", flush=True)
        except Exception as exc:
            print(f"[RESUME WARN] Failed loading {args.output_json}: {exc}", file=sys.stderr)

    for idx, tid in enumerate(task_ids, 1):
        if tid in completed_ids:
            print(f"[{idx}/{len(task_ids)}] SKIP {args.arm} {tid} (already completed in output JSON)", flush=True)
            continue
        spec = rtb.load_task_spec(args.tasks_root / tid)
        print(f"[{idx}/{len(task_ids)}] START {args.arm} {tid} [{spec.category}] ...", flush=True)
        if args.arm == "group_c":
            row = run_group_c_best_of_2(
                spec,
                cfg.llm,
                total_net_tokens=args.total_net_tokens,
                max_raw_per_world=args.max_raw_per_world,
                total_timeout=args.task_timeout,
                max_steps_per_world=args.max_steps_per_world,
                cmd_timeout=args.cmd_timeout,
                trajectory_dir=(args.trajectory_dir / tid) if args.trajectory_dir else None,
            )
            rows_primary.append(row)
            status = "PASS" if row["passed"] else "FAIL"
            print(
                f"[{idx}/{len(task_ids)}] {status} group_c {tid} sel={row.get('selected_world')} "
                f"net_tok={row.get('net_effective_tokens')} raw_tok={row.get('actual_input_tokens',0)+row.get('actual_output_tokens',0)} "
                f"time={row.get('elapsed_sec')}s",
                flush=True,
            )
        else:
            out = run_group_de_lazy_fork_and_patch(
                spec,
                cfg.llm,
                total_net_tokens=args.total_net_tokens,
                max_raw_per_world=args.max_raw_per_world,
                total_timeout=args.task_timeout,
                max_steps_per_world=args.max_steps_per_world,
                cmd_timeout=args.cmd_timeout,
                trajectory_dir=(args.trajectory_dir / tid) if args.trajectory_dir else None,
            )
            rd, re_row = out["group_d"], out["group_e"]
            rows_primary.append(rd)
            rows_secondary.append(re_row)
            print(
                f"[{idx}/{len(task_ids)}] D={'PASS' if rd['passed'] else 'FAIL'}({rd.get('selected_world')}) "
                f"E={'PASS' if re_row['passed'] else 'FAIL'}({re_row.get('selected_world')}, patch={re_row.get('patch_attempted')}, gate={re_row.get('safety_gate',{}).get('accepted')}) "
                f"{tid} admitted_probes={rd.get('probes_admitted_mutation_kill')}/{rd.get('probes_evaluated')} "
                f"net_tok={re_row.get('net_effective_tokens')} time={re_row.get('elapsed_sec')}s",
                flush=True,
            )

        # Persist incrementally after every task so zero work is ever lost
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        if args.arm == "group_c":
            payload = {
                "arm": "group_c_best_of_2",
                "model": cfg.llm.model,
                "total_net_tokens_budget": args.total_net_tokens,
                "passed": sum(1 for r in rows_primary if r.get("passed")),
                "total": len(rows_primary),
                "results": rows_primary,
            }
        else:
            payload = {
                "arm": "group_de_paired",
                "model": cfg.llm.model,
                "total_net_tokens_budget": args.total_net_tokens,
                "group_d_passed": sum(1 for r in rows_primary if r.get("passed")),
                "group_e_passed": sum(1 for r in rows_secondary if r.get("passed")),
                "total": len(rows_primary),
                "group_d_results": rows_primary,
                "group_e_results": rows_secondary,
            }
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"DONE -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
