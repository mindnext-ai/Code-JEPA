"""Live non-saturated multi-file showdown: Standalone LLMs vs `+ V3.0e (V3.0f L1)` JEPA World Model.

Reuses the 10 unseen hard multi-file repositories (5 Python backend + 5 Frontend HTML/CSS/JS, 3 files/repo)
and hardened graders from `eval_v30e_multifile_llm_showdown.py`, evaluating two fast/compact models
(`MiniMax-M3.1-Flash` zero-reasoning direct output + `Kimi K3.2 Flash` lightweight Flash) with the
refactored `V3.0f` L1 static contract gate (zero neural weight retraining; `V3.0e` and `V3.0c` checkpoints).

Gate queries happen strictly BEFORE oracle grading. Occasional `finish_reason="length"` empty outputs
or malformed multi-file responses are recorded honestly as failed candidates instead of aborting.

Outputs:
  - `docs/v30/v30f_nonsaturated_showdown_report.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "packages" / "world-model" / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_v30e_multifile_llm_showdown import (  # noqa: E402
    ALL_TASKS,
    V30C_CKPT,
    V30E_CKPT,
    _atomic_write_json,
    _build_edit_prompt,
    _bundle_diff,
    _extract_multifile,
    _format_bundle,
    _grade_html_multifile,
    _grade_py_multifile,
    _http_post_json,
    _load_env,
    _start_v3_server,
    _static_rule_score,
    _verify_all_baselines,
)

OUT_JSON = REPO_ROOT / "docs" / "v30" / "v30f_nonsaturated_showdown_report.json"

MODELS: list[dict[str, Any]] = [
    {"name": "Kimi K3.2 Flash", "max_tokens": 10000, "role": "light_flash"},
    {"name": "Hy4.1 Flash", "max_tokens": 14000, "role": "medium_flash"},
]


def _call_llm_graceful(
    env: dict[str, str],
    model: str,
    prompt: str,
    *,
    temperature: float = 0.6,
    max_tokens: int = 8000,
) -> tuple[str, int, float, str, int, str]:
    """SSE streaming LLM call; records length-empty outputs as failures, raises on persistent HTTP errors."""
    t0 = time.perf_counter()
    base = env["JEPA_BASE_URL"].rstrip("/")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    last_err: Exception | None = None
    total_billed_tokens = 0
    http_attempts = 0
    for attempt in range(3):
        http_attempts += 1
        attempt_start = time.perf_counter()
        req = urllib.request.Request(
            base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {env['JEPA_API_KEY']}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
            },
        )
        attempt_toks = 0
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in ctype:
                    chunks: list[str] = []
                    reasoning_chars = 0
                    fr = "unknown"
                    while True:
                        if (time.perf_counter() - attempt_start) > 240.0:
                            raise TimeoutError("SSE stream exceeded 240s wall-clock cap")
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev.get("usage"), dict):
                            attempt_toks = max(attempt_toks, int(ev["usage"].get("total_tokens") or 0))
                        choices = ev.get("choices") or []
                        if choices:
                            ch0 = choices[0]
                            delta = ch0.get("delta") or {}
                            if delta.get("reasoning_content"):
                                reasoning_chars += len(str(delta["reasoning_content"]))
                            if delta.get("content"):
                                chunks.append(str(delta["content"]))
                            if ch0.get("finish_reason"):
                                fr = str(ch0["finish_reason"])
                    txt = "".join(chunks)
                    if attempt_toks <= 0:
                        attempt_toks = (len(prompt) + len(txt) + reasoning_chars) // 4
                    total_billed_tokens += attempt_toks
                    if not txt.strip():
                        if fr == "length":
                            return "", total_billed_tokens, (time.perf_counter() - t0) * 1000.0, "length_empty", http_attempts, f"empty_length(reasoning={reasoning_chars})"
                        raise RuntimeError(f"Empty SSE response ({model}, fr={fr}, reasoning_chars={reasoning_chars})")
                    if fr == "length":
                        print(f"  [LLM warn:{model}] finish_reason=length (content={len(txt)}, reasoning={reasoning_chars})", flush=True)
                    return txt, total_billed_tokens, (time.perf_counter() - t0) * 1000.0, fr, http_attempts, ""
                else:
                    data = json.loads(resp.read().decode("utf-8"))
                    ch = data["choices"][0]
                    txt = str(ch["message"]["content"] or "")
                    attempt_toks = int((data.get("usage") or {}).get("total_tokens", 0))
                    if attempt_toks <= 0:
                        attempt_toks = (len(prompt) + len(txt)) // 4
                    total_billed_tokens += attempt_toks
                    fr = str(ch.get("finish_reason", "unknown"))
                    if not txt.strip() and fr == "length":
                        return "", total_billed_tokens, (time.perf_counter() - t0) * 1000.0, "length_empty", http_attempts, "empty_length"
                    return txt, total_billed_tokens, (time.perf_counter() - t0) * 1000.0, fr, http_attempts, ""
        except urllib.error.HTTPError as exc:
            last_err = exc
            if attempt_toks > 0:
                total_billed_tokens += attempt_toks
            print(f"  [LLM retry:{model} {attempt + 1}/3] HTTP {exc.code}: {str(exc)[:100]}", flush=True)
            if attempt < 2:
                time.sleep((4.0 if exc.code == 429 else 3.0) * (attempt + 1))
        except Exception as exc:
            last_err = exc
            if attempt_toks > 0:
                total_billed_tokens += attempt_toks
            print(f"  [LLM retry:{model} {attempt + 1}/3] {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            if attempt < 2:
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"LLM API failed ({model}) after 3 attempts (tokens={total_billed_tokens}): {last_err}")


def _compute_run_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(b"v30f_l1_nonsaturated|")
    h.update(json.dumps(MODELS, sort_keys=True).encode("utf-8"))
    for p in (
        V30E_CKPT,
        V30C_CKPT,
        REPO_ROOT / "packages" / "world-model" / "src" / "jepa_world_model" / "v27_world_model.py",
    ):
        st = p.stat() if p.exists() else None
        h.update(f"|{p.name}:{st.st_size if st else -1}:{int(st.st_mtime) if st else -1}".encode("utf-8"))
    h.update(json.dumps(ALL_TASKS, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _summarize_p1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    tp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    fp = sum(1 for r in rows if r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    tn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and r["c1_pass"])
    fn = sum(1 for r in rows if not r["arm_b"]["gate_blocked_c1"] and not r["c1_pass"])
    a_ver = sum(r["arm_a"]["verifier_runs"] for r in rows)
    b_ver = sum(r["arm_b"]["verifier_runs"] for r in rows)
    ask_ver = sum(r["arm_b_ask_verify_sim"]["verifier_runs"] for r in rows)
    return {
        "n_runs": len(rows),
        "benchmark_oracle_grades": sum(int(r.get("oracle_grades_run", 2)) for r in rows),
        "arm_a_standalone": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_a"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_a"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_a"]["broken_disk_writes"] for r in rows),
            "verifier_runs": a_ver,
            "api_calls": sum(r["arm_a"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_a"]["http_attempts"] for r in rows),
            "total_tokens": sum(r["arm_a"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_a"]["latency_ms"] for r in rows) / n, 1),
        },
        "arm_b_with_v30e_v30f_gate_deny": {
            "first_candidate_pass_rate": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["arm_b"]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_b"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_b"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_b"]["broken_disk_writes"] for r in rows),
            "verifier_runs": b_ver,
            "verifier_runs_saved_pct": round(((a_ver - b_ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r["arm_b"]["api_calls"] for r in rows),
            "http_attempts": sum(r["arm_b"]["http_attempts"] for r in rows),
            "total_tokens": sum(r["arm_b"]["tokens"] for r in rows),
            "avg_latency_ms": round(sum(r["arm_b"]["latency_ms"] for r in rows) / n, 1),
            "gate_confusion_on_c1": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
        "arm_b_with_v30e_v30f_ask_verify_sim": {
            "first_accepted_write_pass_rate": round(sum(1 for r in rows if r["arm_b_ask_verify_sim"]["first_write_pass"]) / n, 4),
            "final_pass_rate": round(sum(1 for r in rows if r["arm_b_ask_verify_sim"]["final_pass"]) / n, 4),
            "final_pass_count": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["final_pass"]),
            "broken_disk_writes": sum(r["arm_b_ask_verify_sim"]["broken_disk_writes"] for r in rows),
            "verifier_runs": ask_ver,
            "verifier_runs_saved_pct": round(((a_ver - ask_ver) / max(1, a_ver)) * 100.0, 2),
            "api_calls": sum(r["arm_b_ask_verify_sim"]["api_calls"] for r in rows),
            "total_tokens": sum(r["arm_b_ask_verify_sim"]["tokens"] for r in rows),
            "escalated_to_ask_verify": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["escalated_ask_verify"]),
            "still_blocked_c1": sum(1 for r in rows if r["arm_b_ask_verify_sim"]["gate_blocked_c1"]),
        },
    }


def _summarize_p2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n_runs": len(rows),
        "vanilla_1shot_c1": round(sum(1 for r in rows if r["c1_pass"]) / n, 4),
        "mean_pass_at_1": round(sum(0.5 * (int(r["c1_pass"]) + int(r["c2_pass"])) for r in rows) / n, 4),
        "static_rule_bo2": round(sum(1 for r in rows if r["p2"]["static_pick_pass"]) / n, 4),
        "v30e_v30f_live_bo2": round(sum(1 for r in rows if r["p2"]["v30e_pick_pass"]) / n, 4),
        "v30c_v30f_live_bo2": round(sum(1 for r in rows if r["p2"]["v30c_pick_pass"]) / n, 4),
        "oracle_pass_at_2": round(sum(1 for r in rows if r["c1_pass"] or r["c2_pass"]) / n, 4),
    }


def _summarize_l1_flags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pass_flags: Counter[str] = Counter()
    fail_flags: Counter[str] = Counter()
    pass_dec: Counter[str] = Counter()
    fail_dec: Counter[str] = Counter()
    for r in rows:
        for cand in ("c1", "c2"):
            ok = bool(r[f"{cand}_pass"])
            ev = r[f"v30e_{cand}"]
            (pass_dec if ok else fail_dec)[ev["decision"]] += 1
            for fl in ev.get("l1_flags") or []:
                (pass_flags if ok else fail_flags)[fl] += 1
    return {
        "passing_candidates_decisions": dict(pass_dec),
        "failing_candidates_decisions": dict(fail_dec),
        "passing_candidates_l1_flags": dict(pass_flags),
        "failing_candidates_l1_flags": dict(fail_flags),
    }


def _eval_candidate(raw: str, err_hint: str, task: dict[str, Any]) -> tuple[dict[str, str], list[str], bool, str]:
    forder = task["file_order"]
    if not raw.strip():
        return dict(task["starter_files"]), list(forder), False, err_hint or "empty_llm_output"
    files, missing = _extract_multifile(raw, forder, task["starter_files"])
    if len(missing) == len(forder):
        return files, missing, False, "no_files_parsed"
    if task["kind"] == "py":
        ok, err = _grade_py_multifile(files, task["hidden_check"])
    else:
        ok, err = _grade_html_multifile(files, task["feature_js"])
    return files, missing, ok, err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-baselines-only", action="store_true")
    args = parser.parse_args()

    dom0_map = _verify_all_baselines()
    if args.verify_baselines_only:
        return

    t_start = time.time()
    env = _load_env()
    if not env.get("JEPA_API_KEY") or not env.get("JEPA_BASE_URL"):
        raise RuntimeError("Missing JEPA_API_KEY / JEPA_BASE_URL in .env")

    run_fp = _compute_run_fingerprint()
    cache_path = REPO_ROOT / "data" / f"_scratch_v30f_showdown_cache_{run_fp[:12]}.json"
    cached_rows: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache_obj, dict) and cache_obj.get("fingerprint") == run_fp and isinstance(cache_obj.get("runs"), dict):
                cached_rows = cache_obj["runs"]
        except Exception:
            cached_rows = {}
    if cached_rows:
        print(f"[V3.0f Showdown] Resuming {len(cached_rows)}/{len(MODELS) * len(ALL_TASKS)} cached runs from {cache_path.name}", flush=True)

    def _save_cache() -> None:
        _atomic_write_json(cache_path, {"fingerprint": run_fp, "runs": cached_rows})

    print("[V3.0f Showdown] Starting live V3.0e & V3.0c servers (with V3.0f L1 rules) ...", flush=True)
    srv_e, guard_e, url_e = _start_v3_server(V30E_CKPT)
    shared_enc = guard_e._ensure_code_encoder()
    srv_c, _, url_c = _start_v3_server(V30C_CKPT, shared_code_encoder=shared_enc)

    rows: list[dict[str, Any]] = []
    total_runs = len(MODELS) * len(ALL_TASKS)
    run_idx = 0
    try:
        for mcfg in MODELS:
            mname = mcfg["name"]
            m_toks = int(mcfg["max_tokens"])
            for task in ALL_TASKS:
                run_idx += 1
                tid, kind, forder = task["id"], task["kind"], task["file_order"]
                rkey = f"{mname}::{tid}"
                if rkey in cached_rows:
                    row = cached_rows[rkey]
                    rows.append(row)
                    print(
                        f"[{run_idx:02d}/{total_runs}] {rkey} (cached): c1={int(row['c1_pass'])} c2={int(row['c2_pass'])} | "
                        f"E1={row['v30e_c1']['decision']}({row['v30e_c1']['combined_risk']:.3f}) | "
                        f"A={int(row['arm_a']['final_pass'])} B={int(row['arm_b']['final_pass'])}",
                        flush=True,
                    )
                    continue

                prompt = _build_edit_prompt(task)
                dom0 = dom0_map.get(tid)
                starter_bundle = _format_bundle(task["starter_files"], forder)

                raw1, tok1, ms1, fr1, att1, err1 = _call_llm_graceful(env, mname, prompt, temperature=0.6, max_tokens=m_toks)
                c1_files, c1_missing = _extract_multifile(raw1, forder, task["starter_files"]) if raw1.strip() else (dict(task["starter_files"]), list(forder))
                raw2, tok2, ms2, fr2, att2, err2 = _call_llm_graceful(env, mname, prompt, temperature=0.6, max_tokens=m_toks)
                c2_files, c2_missing = _extract_multifile(raw2, forder, task["starter_files"]) if raw2.strip() else (dict(task["starter_files"]), list(forder))

                diff1 = _bundle_diff(task["starter_files"], c1_files, forder)
                diff2 = _bundle_diff(task["starter_files"], c2_files, forder)

                # Live gate scoring STRICTLY BEFORE oracle grading
                p_base = {"current_code": starter_bundle, **({"dom_0": dom0} if dom0 is not None else {})}
                v30e_1, v30e_ms1 = _http_post_json(url_e + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
                v30e_2, v30e_ms2 = _http_post_json(url_e + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})
                v30c_1, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c1", "diff": diff1})
                v30c_2, _ = _http_post_json(url_c + "/world-v3/predict", {**p_base, "name": f"{tid}_c2", "diff": diff2})

                # Separate oracle grading
                if not raw1.strip():
                    c1_pass, c1_err = False, err1 or "empty_llm_output"
                elif len(c1_missing) == len(forder):
                    c1_pass, c1_err = False, "no_files_parsed"
                else:
                    c1_pass, c1_err = _grade_py_multifile(c1_files, task["hidden_check"]) if kind == "py" else _grade_html_multifile(c1_files, task["feature_js"])

                if not raw2.strip():
                    c2_pass, c2_err = False, err2 or "empty_llm_output"
                elif len(c2_missing) == len(forder):
                    c2_pass, c2_err = False, "no_files_parsed"
                else:
                    c2_pass, c2_err = _grade_py_multifile(c2_files, task["hidden_check"]) if kind == "py" else _grade_html_multifile(c2_files, task["feature_js"])

                # Protocol 2: Paired Best-of-2
                sr1 = (1000.0 if (not raw1.strip() or len(c1_missing) == len(forder)) else _static_rule_score(kind, task["starter_files"], c1_files, forder))
                sr2 = (1000.0 if (not raw2.strip() or len(c2_missing) == len(forder)) else _static_rule_score(kind, task["starter_files"], c2_files, forder))
                static_pick = 1 if sr1 <= sr2 else 2
                e_pick = 1 if float(v30e_1["combined_risk"]) <= float(v30e_2["combined_risk"]) else 2
                c_pick = 1 if float(v30c_1["combined_risk"]) <= float(v30c_2["combined_risk"]) else 2

                # Protocol 1, Arm A (Standalone LLM)
                if c1_pass:
                    arm_a = {
                        "final_pass": True, "api_calls": 1, "http_attempts": att1,
                        "tokens": tok1, "latency_ms": round(ms1, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                    }
                else:
                    retry_prompt_a = (
                        f"{prompt}\n\nYour previous attempt failed verification with error:\n{c1_err}\n\n"
                        f"Fix the issue and return ALL 3 updated files using the exact === FILE: <name> === headers."
                    )
                    raw_a2, tok_a2, ms_a2, _, att_a2, err_a2 = _call_llm_graceful(env, mname, retry_prompt_a, temperature=0.3, max_tokens=m_toks)
                    _, _, a2_pass, a2_err = _eval_candidate(raw_a2, err_a2, task)
                    arm_a = {
                        "final_pass": a2_pass, "api_calls": 2, "http_attempts": att1 + att_a2,
                        "tokens": tok1 + tok_a2, "latency_ms": round(ms1 + ms_a2, 1),
                        "verifier_runs": 2, "broken_disk_writes": 1 + (0 if a2_pass else 1), "retry_err": a2_err,
                    }

                # Protocol 1, Arm B (LLM + V3.0e/V3.0f default deny)
                blocked_c1 = bool(v30e_1.get("hard_block") or v30e_1.get("decision") == "deny")
                if blocked_c1:
                    gate_warn = (
                        f"Pre-write world-model gate flagged high regression risk "
                        f"(risk={v30e_1.get('combined_risk')}, flags={v30e_1.get('l1_flags')}, modality={v30e_1.get('event_modality')}). "
                        f"Double-check cross-file contracts, edge cases, styles/layout clipping, event listeners, and regressions before regenerating."
                    )
                    retry_prompt_b = (
                        f"{prompt}\n\n{gate_warn}\n"
                        f"Return ALL 3 updated files using the exact === FILE: <name> === headers."
                    )
                    raw_b2, tok_b2, ms_b2, _, att_b2, err_b2 = _call_llm_graceful(env, mname, retry_prompt_b, temperature=0.3, max_tokens=m_toks)
                    _, _, b2_pass, b2_err = _eval_candidate(raw_b2, err_b2, task)
                    arm_b = {
                        "gate_blocked_c1": True, "first_write_pass": b2_pass, "final_pass": b2_pass,
                        "api_calls": 2, "http_attempts": att1 + att_b2,
                        "tokens": tok1 + tok_b2, "latency_ms": round(ms1 + v30e_ms1 + ms_b2, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0 if b2_pass else 1, "retry_err": b2_err,
                    }
                elif c1_pass:
                    arm_b = {
                        "gate_blocked_c1": False, "first_write_pass": True, "final_pass": True,
                        "api_calls": 1, "http_attempts": att1,
                        "tokens": tok1, "latency_ms": round(ms1 + v30e_ms1, 1),
                        "verifier_runs": 1, "broken_disk_writes": 0, "retry_err": "",
                    }
                else:
                    # Both Arm A and Arm B passed c1 to verifier #1 and received identical c1_err;
                    # share Arm A's retry result to remove retry variance and avoid redundant calls.
                    arm_b = {
                        "gate_blocked_c1": False, "first_write_pass": False, "final_pass": arm_a["final_pass"],
                        "api_calls": arm_a["api_calls"], "http_attempts": arm_a["http_attempts"],
                        "tokens": arm_a["tokens"], "latency_ms": round(arm_a["latency_ms"] + v30e_ms1, 1),
                        "verifier_runs": arm_a["verifier_runs"], "broken_disk_writes": arm_a["broken_disk_writes"],
                        "retry_err": arm_a["retry_err"],
                    }

                # Simulated domNeuralOnlyPolicy='ask_verify' (exact v3_decision.ts semantics)
                escalated_ask = bool(
                    blocked_c1
                    and not v30e_1.get("hard_block")
                    and v30e_1.get("event_modality") == "dom"
                    and len(v30e_1.get("l1_flags") or []) == 0
                )
                if escalated_ask:
                    ask_sim = {
                        "gate_blocked_c1": False, "escalated_ask_verify": True,
                        "first_write_pass": c1_pass, "final_pass": arm_a["final_pass"],
                        "api_calls": arm_a["api_calls"], "tokens": arm_a["tokens"],
                        "verifier_runs": arm_a["verifier_runs"], "broken_disk_writes": arm_a["broken_disk_writes"],
                    }
                else:
                    ask_sim = {
                        "gate_blocked_c1": arm_b["gate_blocked_c1"], "escalated_ask_verify": False,
                        "first_write_pass": arm_b["first_write_pass"], "final_pass": arm_b["final_pass"],
                        "api_calls": arm_b["api_calls"], "tokens": arm_b["tokens"],
                        "verifier_runs": arm_b["verifier_runs"], "broken_disk_writes": arm_b["broken_disk_writes"],
                    }

                row = {
                    "model": mname, "model_role": mcfg["role"], "id": tid, "kind": kind,
                    "oracle_grades_run": 2,
                    "c1_pass": c1_pass, "c1_err": c1_err, "c1_finish": fr1, "c1_http_attempts": att1, "c1_missing_files": c1_missing,
                    "c2_pass": c2_pass, "c2_err": c2_err, "c2_finish": fr2, "c2_http_attempts": att2, "c2_missing_files": c2_missing,
                    "v30e_c1": {
                        "decision": v30e_1["decision"], "combined_risk": v30e_1["combined_risk"],
                        "neural_risk": v30e_1["neural_risk"], "epi_std": v30e_1["epi_std"],
                        "l1_flags": v30e_1["l1_flags"], "hard_block": bool(v30e_1.get("hard_block")),
                        "event_modality": v30e_1["event_modality"], "http_ms": round(v30e_ms1, 2),
                    },
                    "v30e_c2": {
                        "decision": v30e_2["decision"], "combined_risk": v30e_2["combined_risk"],
                        "neural_risk": v30e_2["neural_risk"], "l1_flags": v30e_2["l1_flags"],
                        "hard_block": bool(v30e_2.get("hard_block")), "http_ms": round(v30e_ms2, 2),
                    },
                    "v30c_c1_risk": v30c_1["combined_risk"],
                    "v30c_c2_risk": v30c_2["combined_risk"],
                    "p2": {
                        "static_pick": static_pick, "static_pick_pass": c1_pass if static_pick == 1 else c2_pass,
                        "v30e_pick": e_pick, "v30e_pick_pass": c1_pass if e_pick == 1 else c2_pass,
                        "v30c_pick": c_pick, "v30c_pick_pass": c1_pass if c_pick == 1 else c2_pass,
                    },
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "arm_b_ask_verify_sim": ask_sim,
                }
                rows.append(row)
                cached_rows[rkey] = row
                _save_cache()
                print(
                    f"[{run_idx:02d}/{total_runs}] {rkey}: c1={int(c1_pass)}({fr1}) c2={int(c2_pass)}({fr2}) | "
                    f"E1={v30e_1['decision']}({v30e_1['combined_risk']:.3f}, fl={v30e_1['l1_flags']}) | "
                    f"A={int(arm_a['final_pass'])}({arm_a['verifier_runs']}v) "
                    f"B={int(arm_b['final_pass'])}({arm_b['verifier_runs']}v, blk={int(blocked_c1)}) "
                    f"askSim={int(escalated_ask)}",
                    flush=True,
                )
    finally:
        for srv in (srv_e, srv_c):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass

    report = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "l1_version": "v3.0f_precision_l1",
        "model_selection_note": (
            "MiniMax-M3.1-Flash was replaced after emitting 38.9k chars of reasoning_content "
            "(empty_length, 232 s/call) on MF_PY_LEDGER_MULTI; Doubao-Seed-Code and Doubao-Seed-2.1-Turbo "
            "returned HTTP 429; hy4 timed out (>25 s). Kimi K3.2 Flash (1.92 s) and Hy4.1 Flash (9.04 s) "
            "both passed compact coding probes with finish_reason=stop."
        ),
        "models": MODELS,
        "v30e_checkpoint": str(V30E_CKPT.relative_to(REPO_ROOT)),
        "v30c_checkpoint": str(V30C_CKPT.relative_to(REPO_ROOT)),
        "n_tasks": len(ALL_TASKS),
        "n_paired_runs": len(rows),
        "l1_flags_summary": _summarize_l1_flags(rows),
        "protocol_1_closed_loop_pre_write_gate": {
            "overall": _summarize_p1(rows),
            "by_model": {m["name"]: _summarize_p1([r for r in rows if r["model"] == m["name"]]) for m in MODELS},
            "by_modality": {k: _summarize_p1([r for r in rows if r["kind"] == k]) for k in ("py", "html")},
            "by_model_modality": {
                f"{m['name']}::{k}": _summarize_p1([r for r in rows if r["model"] == m["name"] and r["kind"] == k])
                for m in MODELS for k in ("py", "html")
            },
        },
        "protocol_2_paired_best_of_2": {
            "overall": _summarize_p2(rows),
            "by_model": {m["name"]: _summarize_p2([r for r in rows if r["model"] == m["name"]]) for m in MODELS},
            "by_modality": {k: _summarize_p2([r for r in rows if r["kind"] == k]) for k in ("py", "html")},
            "by_model_modality": {
                f"{m['name']}::{k}": _summarize_p2([r for r in rows if r["model"] == m["name"] and r["kind"] == k])
                for m in MODELS for k in ("py", "html")
            },
        },
        "runs": rows,
    }
    _atomic_write_json(OUT_JSON, report)
    if cache_path.exists() and len(rows) == total_runs:
        try:
            cache_path.unlink()
        except OSError:
            pass
    print("\n=== V3.0f NON-SATURATED SHOWDOWN SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "l1_flags_summary": report["l1_flags_summary"],
        "p1_overall": report["protocol_1_closed_loop_pre_write_gate"]["overall"],
        "p2_overall": report["protocol_2_paired_best_of_2"]["overall"],
        "p2_by_model": report["protocol_2_paired_best_of_2"]["by_model"],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
