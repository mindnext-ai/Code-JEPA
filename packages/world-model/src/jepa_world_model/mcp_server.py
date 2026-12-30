"""Zero-dependency pure-stdlib MCP JSON-RPC 2.0 stdio server for Code-JEPA V3.1.

Bridges any MCP-compatible coding agent (Antigravity, Claude Code, Cursor, Codex)
to a local Code-JEPA Guard HTTP server (`/health`, `/world-v3/predict`, `/world-v3/plan`).

Strictly writes ONLY JSON-RPC frames to stdout; all diagnostics go to stderr.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, TextIO

DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

DEFAULT_BLOCK_THRESHOLD = 0.72
DEFAULT_ASK_THRESHOLD = 0.55
DEFAULT_OOD_EPI_THRESHOLD = 3.0


def evaluate_write_policy(
    result: dict[str, Any],
    *,
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
    ask_threshold: float = DEFAULT_ASK_THRESHOLD,
    ood_epi_threshold: float = DEFAULT_OOD_EPI_THRESHOLD,
    dom_neural_only_policy: str = "ask_verify",
    use_attribution_gate: bool = False,
) -> dict[str, Any]:
    """Mirror exact `packages/dsh-jepa-plugin/src/v3_decision.ts` decision semantics."""
    combined = float(result.get("combined_risk") or 0.0)
    neural = float(result.get("neural_risk") or 0.0)
    epi = float(result.get("epi_std") or 0.0)
    hard_block = bool(result.get("hard_block"))
    flags = list(result.get("l1_flags") or [])
    modality = str(result.get("event_modality") or "code")
    ood_flagged = epi >= ood_epi_threshold

    attr = result.get("attribution") if isinstance(result.get("attribution"), dict) else None
    n_violations = int(attr.get("n_violations") or 0) if attr is not None else 0
    v_codes = [str(c) for c in (attr.get("violation_codes") or [])] if attr is not None else []
    repair_dirs = list(attr.get("repair_directives") or []) if attr is not None else []
    effective_risk = (
        max(combined, float(attr.get("attributed_combined_risk") or 0.0))
        if (use_attribution_gate and attr is not None and attr.get("attributed_combined_risk") is not None)
        else combined
    )
    code_tag = f" [Violations: {', '.join(v_codes)}]" if v_codes else ""
    repair_suffix = (
        f"{code_tag} | Repair: {'; '.join(str(x) for x in repair_dirs[:3])}"
        if repair_dirs
        else ""
    )

    if hard_block or effective_risk >= block_threshold:
        if (
            dom_neural_only_policy == "ask_verify"
            and modality == "dom"
            and not hard_block
            and len(flags) == 0
            and (not use_attribution_gate or n_violations == 0)
        ):
            out = {
                "action": "ask",
                "needs_post_verify": True,
                "ood_flagged": ood_flagged,
                "reason": (
                    f"Unflagged neural DOM alert routed to confirmation and post-write verification "
                    f"(risk={effective_risk:.4f}, neural={neural:.4f}, epi={epi:.4f}).{repair_suffix}"
                ),
            }
            if attr is not None:
                out["attribution"] = attr
            return out
        out = {
            "action": "deny",
            "needs_post_verify": False,
            "ood_flagged": ood_flagged,
            "reason": (
                f"Predicted high regression risk before write "
                f"(risk={effective_risk:.4f}, neural={neural:.4f}, mod={modality}, flags={flags}).{repair_suffix}"
            ),
        }
        if attr is not None:
            out["attribution"] = attr
        return out

    if effective_risk >= ask_threshold or len(flags) > 0 or (use_attribution_gate and n_violations > 0):
        out = {
            "action": "ask",
            "needs_post_verify": bool(modality == "dom" or ood_flagged),
            "ood_flagged": ood_flagged,
            "reason": (
                f"Elevated regression risk or structural L1 flag detected "
                f"(risk={effective_risk:.4f}, flags={flags}).{repair_suffix}"
            ),
        }
        if attr is not None:
            out["attribution"] = attr
        return out

    if ood_flagged:
        out = {
            "action": "allow",
            "needs_post_verify": True,
            "ood_flagged": True,
            "reason": f"Elevated epistemic uncertainty (epi={epi:.4f}); post-write verification scheduled.",
        }
        if attr is not None:
            out["attribution"] = attr
        return out

    out = {
        "action": "allow",
        "needs_post_verify": False,
        "ood_flagged": False,
        "reason": f"Low predicted regression risk (risk={effective_risk:.4f}).",
    }
    if attr is not None:
        out["attribution"] = attr
    return out


class GuardHttpBackend:
    """Thin stdlib HTTP client for a local Code-JEPA Guard Server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        auth_token: str = "",
        timeout_sec: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token.strip()
        self.timeout_sec = float(timeout_sec)

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.auth_token:
            hdrs["Authorization"] = f"Bearer {self.auth_token}"
        return hdrs

    def get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, method="GET", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Guard HTTP {exc.code} on GET {path}: {body[:240]}") from exc
        except Exception as exc:
            raise RuntimeError(f"Guard request failed on GET {path}: {exc}") from exc

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method="POST",
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Guard HTTP {exc.code} on POST {path}: {body[:240]}") from exc
        except Exception as exc:
            raise RuntimeError(f"Guard request failed on POST {path}: {exc}") from exc


def _shared_context_payload(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "current_code",
        "spec_text",
        "dom_0",
        "term_0",
        "term_num",
        "term_act_num",
        "current_image_path",
        "current_image_base64",
        "vis_global",
        "event_modality",
    ):
        if key in args and args[key] is not None:
            out[key] = args[key]
    return out


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "jepa_health",
        "description": (
            "Check local Code-JEPA Guard Server health, active checkpoint version "
            "(e.g. v3.1_code_cal_noisy_or), compute device, and available endpoints."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "jepa_predict_write",
        "description": (
            "Run the Code-JEPA V3.1 pre-write regression risk gate on a single unified diff "
            "before modifying disk files. Uses production dom_neural_only_policy='ask_verify' "
            "by default so unflagged neural-only DOM alerts escalate to verification while L1 "
            "and hard_block alerts deny."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["diff"],
            "properties": {
                "diff": {"type": "string", "description": "Unified diff text for the proposed edit."},
                "name": {"type": "string", "description": "Optional identifier for the candidate edit."},
                "current_code": {"type": "string", "description": "Optional current file/bundle source context."},
                "spec_text": {"type": "string", "description": "Optional natural-language task specification/contracts for V3.5 Spec-Contract-24 gating."},
                "dom_0": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional 20-d DOM probe feature vector for frontend edits.",
                },
                "event_modality": {
                    "type": "string",
                    "enum": ["auto", "code", "dom", "terminal", "visual"],
                    "default": "auto",
                },
                "dom_neural_only_policy": {
                    "type": "string",
                    "enum": ["ask_verify", "deny"],
                    "default": "ask_verify",
                },
                "block_threshold": {"type": "number", "default": DEFAULT_BLOCK_THRESHOLD},
                "ask_threshold": {"type": "number", "default": DEFAULT_ASK_THRESHOLD},
                "ood_epi_threshold": {"type": "number", "default": DEFAULT_OOD_EPI_THRESHOLD},
                "use_attribution_gate": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "jepa_rank_patches",
        "description": (
            "Rank multiple candidate patches (Best-of-N selection) by Code-JEPA V3.1 predicted "
            "regression risk using /world-v3/predict batch scoring. Recommended for code and "
            "frontend patch selection before running expensive tests."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["patches"],
            "properties": {
                "patches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "diff"],
                        "properties": {
                            "name": {"type": "string"},
                            "diff": {"type": "string"},
                            "current_code": {"type": "string"},
                            "spec_text": {"type": "string"},
                            "dom_0": {"type": "array", "items": {"type": "number"}},
                            "event_modality": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "current_code": {"type": "string"},
                "spec_text": {"type": "string"},
                "dom_0": {"type": "array", "items": {"type": "number"}},
                "event_modality": {
                    "type": "string",
                    "enum": ["auto", "code", "dom", "terminal", "visual"],
                    "default": "auto",
                },
                "block_threshold": {"type": "number", "default": DEFAULT_BLOCK_THRESHOLD},
                "ask_threshold": {"type": "number", "default": DEFAULT_ASK_THRESHOLD},
                "ood_epi_threshold": {"type": "number", "default": DEFAULT_OOD_EPI_THRESHOLD},
                "allow_blocked_fallback": {"type": "boolean", "default": False},
                "use_attribution_gate": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "jepa_plan_sequence",
        "description": (
            "Plan an H-step multi-action edit sequence using Code-JEPA V3.1 beam MPC over "
            "candidate diffs (/world-v3/plan), returning the lowest-risk approved sequence."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["candidates"],
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "diff"],
                        "properties": {
                            "name": {"type": "string"},
                            "diff": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "horizon": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
                "beam_width": {"type": "integer", "minimum": 1, "maximum": 16, "default": 4},
                "allow_repeat": {"type": "boolean", "default": False},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                "current_code": {"type": "string"},
                "spec_text": {"type": "string"},
                "dom_0": {"type": "array", "items": {"type": "number"}},
                "event_modality": {
                    "type": "string",
                    "enum": ["auto", "code", "dom", "terminal", "visual"],
                    "default": "auto",
                },
                "block_threshold": {"type": "number", "default": DEFAULT_BLOCK_THRESHOLD},
                "ask_threshold": {"type": "number", "default": DEFAULT_ASK_THRESHOLD},
                "ood_epi_threshold": {"type": "number", "default": DEFAULT_OOD_EPI_THRESHOLD},
            },
            "additionalProperties": False,
        },
    },
]


class _InvalidParamsError(ValueError):
    pass


class CodeJepaMCPServer:
    """Pure-stdlib MCP JSON-RPC 2.0 dispatcher backed by `GuardHttpBackend`."""

    def __init__(
        self,
        backend: GuardHttpBackend,
        *,
        server_name: str = "code-jepa-v31",
        server_version: str = "3.1.0",
        ensure_backend: Callable[[], None] | None = None,
    ) -> None:
        self.backend = backend
        self.server_name = server_name
        self.server_version = server_version
        self._ensure_backend = ensure_backend

    def _ready(self) -> None:
        if self._ensure_backend is not None:
            self._ensure_backend()

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "jepa_health":
            self._ready()
            return self.backend.get_json("/health")

        if name == "jepa_predict_write":
            if "diff" not in args or not isinstance(args.get("diff"), str):
                raise _InvalidParamsError("jepa_predict_write requires string field 'diff'")
            dom_pol = str(args.get("dom_neural_only_policy") or "ask_verify")
            if dom_pol not in ("ask_verify", "deny"):
                raise _InvalidParamsError("dom_neural_only_policy must be 'ask_verify' or 'deny'")
            self._ready()
            payload = {
                **_shared_context_payload(args),
                "name": str(args.get("name") or "staged_diff"),
                "diff": args["diff"],
            }
            raw = self.backend.post_json("/world-v3/predict", payload)
            pol = evaluate_write_policy(
                raw,
                block_threshold=float(args.get("block_threshold", DEFAULT_BLOCK_THRESHOLD)),
                ask_threshold=float(args.get("ask_threshold", DEFAULT_ASK_THRESHOLD)),
                ood_epi_threshold=float(args.get("ood_epi_threshold", DEFAULT_OOD_EPI_THRESHOLD)),
                dom_neural_only_policy=dom_pol,
                use_attribution_gate=bool(args.get("use_attribution_gate", False)),
            )
            return {
                "ok": True,
                "policy": pol,
                "prediction": raw,
            }

        if name == "jepa_rank_patches":
            patches = args.get("patches")
            if not isinstance(patches, list):
                raise _InvalidParamsError("jepa_rank_patches requires list field 'patches'")
            if not patches:
                return {
                    "ok": True,
                    "selected": None,
                    "ranked": [],
                    "rejected": [],
                    "all_blocked": False,
                    "needs_verification": False,
                    "reason": "No candidate patches provided.",
                }
            for i, item in enumerate(patches):
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("diff"), str):
                    raise _InvalidParamsError(f"patches[{i}] must contain string 'name' and 'diff'")
            block_t = float(args.get("block_threshold", DEFAULT_BLOCK_THRESHOLD))
            ask_t = float(args.get("ask_threshold", DEFAULT_ASK_THRESHOLD))
            epi_t = float(args.get("ood_epi_threshold", DEFAULT_OOD_EPI_THRESHOLD))
            allow_fb = bool(args.get("allow_blocked_fallback", False))
            use_attr_gate = bool(args.get("use_attribution_gate", False))

            self._ready()
            payload = {**_shared_context_payload(args), "patches": patches}
            raw = self.backend.post_json("/world-v3/predict", payload)
            def _risk_of(item: dict[str, Any]) -> float:
                base = float(item.get("combined_risk") or 0.0)
                if use_attr_gate and isinstance(item.get("attribution"), dict):
                    ac = item["attribution"].get("attributed_combined_risk")
                    if ac is not None:
                        return max(base, float(ac))
                return base
            ranked = list(raw.get("ranked") or [])
            ranked.sort(key=_risk_of)
            for idx, item in enumerate(ranked, 1):
                item["rank"] = idx
            eligible: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            for item in ranked:
                if bool(item.get("hard_block")) or _risk_of(item) >= block_t:
                    rejected.append(item)
                else:
                    eligible.append(item)
            if eligible:
                top = eligible[0]
                top_risk = _risk_of(top)
                needs_ver = bool(
                    float(top.get("epi_std") or 0.0) >= epi_t
                    or top_risk >= ask_t
                    or len(top.get("l1_flags") or []) > 0
                )
                return {
                    "ok": True,
                    "selected": top,
                    "ranked": ranked,
                    "rejected": rejected,
                    "all_blocked": False,
                    "needs_verification": needs_ver,
                    "reason": f"Selected lowest-risk eligible candidate '{top.get('name')}' (risk={top_risk:.4f}).",
                }
            fallback = ranked[0] if (allow_fb and ranked) else None
            blocked_dirs: list[str] = []
            for item in rejected:
                iattr = item.get("attribution") if isinstance(item.get("attribution"), dict) else None
                for d in (iattr.get("repair_directives") or []) if iattr else []:
                    ds = str(d)
                    if ds not in blocked_dirs:
                        blocked_dirs.append(ds)
            out_blocked: dict[str, Any] = {
                "ok": True,
                "selected": fallback,
                "ranked": ranked,
                "rejected": rejected,
                "all_blocked": len(ranked) > 0,
                "needs_verification": True,
                "reason": (
                    f"All {len(ranked)} candidate patch(es) exceeded risk threshold or triggered hard_block."
                    if ranked else "No candidate patches scored by V3.1."
                ),
            }
            if blocked_dirs:
                out_blocked["repair_directives"] = blocked_dirs[:6]
            return out_blocked

        if name == "jepa_plan_sequence":
            candidates = args.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise _InvalidParamsError("jepa_plan_sequence requires non-empty list field 'candidates'")
            for i, item in enumerate(candidates):
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("diff"), str):
                    raise _InvalidParamsError(f"candidates[{i}] must contain string 'name' and 'diff'")
            block_t = float(args.get("block_threshold", DEFAULT_BLOCK_THRESHOLD))
            ask_t = float(args.get("ask_threshold", DEFAULT_ASK_THRESHOLD))
            epi_t = float(args.get("ood_epi_threshold", DEFAULT_OOD_EPI_THRESHOLD))
            self._ready()
            payload = {
                **_shared_context_payload(args),
                "candidate_diffs": candidates,
                "horizon": int(args.get("horizon", 2)),
                "beam_width": int(args.get("beam_width", 4)),
                "allow_repeat": bool(args.get("allow_repeat", False)),
                "top_k": int(args.get("top_k", 5)),
            }
            raw = self.backend.post_json("/world-v3/plan", payload)
            best = raw.get("best_plan")
            has_l1 = bool(best and (best.get("l1_flags") or []))
            approved = bool(
                best
                and not best.get("any_hard_block")
                and not has_l1
                and float(best.get("max_risk") or 0.0) < block_t
                and not raw.get("incomplete")
            )
            step_epis = list((best or {}).get("step_epis") or [])
            needs_ver = bool(
                not best
                or raw.get("incomplete")
                or has_l1
                or float(best.get("max_risk") or 0.0) >= ask_t
                or any(float(e) >= epi_t for e in step_epis)
            )
            return {
                "ok": True,
                "approved": approved,
                "needs_verification": needs_ver,
                "selected_plan": best,
                "plans": raw.get("plans") or [],
                "response": raw,
            }

        raise _InvalidParamsError(f"Unknown tool: {name}")

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message; return response dict or None for notifications."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        method = msg["method"]
        req_id = msg.get("id")
        is_notification = "id" not in msg
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None if is_notification else {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "params must be an object"},
            }

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
            proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            result = {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.server_name, "version": self.server_version},
            }
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "ping":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return None if is_notification else {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS_SPEC},
            }

        if method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments")
            if targs is None:
                targs = {}
            if not isinstance(tname, str) or not isinstance(targs, dict):
                return None if is_notification else {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tools/call requires string 'name' and object 'arguments'"},
                }
            known = {t["name"] for t in TOOLS_SPEC}
            if tname not in known:
                return None if is_notification else {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tname}"},
                }
            try:
                out = self._call_tool(tname, targs)
                result = {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "structuredContent": out,
                    "isError": False,
                }
            except _InvalidParamsError as exc:
                return None if is_notification else {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                err_obj = {"ok": False, "error": str(exc)}
                result = {
                    "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False)}],
                    "structuredContent": err_obj,
                    "isError": True,
                }
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        return None if is_notification else {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        in_s = stdin if stdin is not None else sys.stdin
        out_s = stdout if stdout is not None else sys.stdout
        for raw_line in in_s:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_s.write(json.dumps(err, ensure_ascii=False) + "\n")
                out_s.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out_s.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_s.flush()
