# Code-JEPA V3.1.0 — Zero-Dependency MCP Server & Quickstart Guide

Code-JEPA `v3.1.0` exposes the local RTX 4060 `V3.1` world model (`data/code_jepa_v31_omni.pt`, Probabilistic Noisy-OR L1 fusion + surgical Code-Adapter calibration) over a **zero-dependency pure-stdlib MCP JSON-RPC 2.0 `stdio` server** compatible with Antigravity, Claude Code, Cursor, Codex, and other MCP coding agents.

## Architecture

```mermaid
flowchart LR
  A["Coding Agent (Antigravity / Claude Code / Cursor / Codex)"] -- "JSON-RPC 2.0 over stdio" --> M["scripts/code_jepa_mcp_server.py"]
  M -- "HTTP /health, /world-v3/predict, /world-v3/plan" --> G["scripts/rtx4060_jepa_guard_server.py (V3.1)"]
  G --> C["UniXcoder (code) + BGE (terminal) + DOM-20 + CLIP"]
  G --> W["data/code_jepa_v31_omni.pt (Noisy-OR + L1 contract gate)"]
```

## One-Command Quickstart

```powershell
# 1. Run end-to-end live stdio MCP smoke test (0 paid APIs)
.venv-torch\Scripts\python.exe scripts\code_jepa_quickstart.py --smoke --out docs\v30\v31_mcp_smoke_report.json

# 2. Start the persistent local V3.1 Guard HTTP server
.venv-torch\Scripts\python.exe scripts\code_jepa_quickstart.py --serve --host 127.0.0.1 --port 8765

# 3. Print ready-to-paste MCP client JSON configs
.venv-torch\Scripts\python.exe scripts\code_jepa_quickstart.py --print-mcp-config
```

## MCP Client Configuration

### External Server Mode (Recommended for low latency across sessions)

```json
{
  "mcpServers": {
    "code-jepa-v31": {
      "command": "<repo>/.venv-torch/Scripts/python.exe",
      "args": ["<repo>/scripts/code_jepa_mcp_server.py", "--server-url", "http://127.0.0.1:8765"]
    }
  }
}
```

### Single-Command Embedded Mode (`--in-process`)

```json
{
  "mcpServers": {
    "code-jepa-v31": {
      "command": "<repo>/.venv-torch/Scripts/python.exe",
      "args": ["<repo>/scripts/code_jepa_mcp_server.py", "--in-process", "--ckpt", "<repo>/data/code_jepa_v31_omni.pt"]
    }
  }
}
```

Optional environment variables: `JEPA_GUARD_URL`, `JEPA_AUTH_TOKEN`.

## Exposed MCP Tools

| Tool | Endpoint | Purpose | Key Defaults |
|---|---|---|---|
| `jepa_health` | `GET /health` | Report active checkpoint (`v3.1_code_cal_noisy_or`), device, and endpoints | None |
| `jepa_predict_write` | `POST /world-v3/predict` | Single-diff pre-write regression gate | `dom_neural_only_policy="ask_verify"`, `block_threshold=0.72`, `ask_threshold=0.55` |
| `jepa_rank_patches` | `POST /world-v3/predict` (`patches`) | Best-of-N candidate patch ranking before test execution | `allow_blocked_fallback=false` |
| `jepa_plan_sequence` | `POST /world-v3/plan` | H-step beam MPC action sequence planning | `horizon=2`, `beam_width=4`, `top_k=5` |

## Policy Semantics (`evaluate_write_policy`)

Matches `packages/dsh-jepa-plugin/src/v3_decision.ts`:
- `hard_block` or `combined_risk >= block_threshold` with L1 flags (or non-DOM modality): `action="deny"`.
- `combined_risk >= block_threshold` on `event_modality="dom"` with zero L1 flags and `hard_block=False` under default `dom_neural_only_policy="ask_verify"`: `action="ask"`, `needs_post_verify=true`.
- `combined_risk >= ask_threshold` or non-empty `l1_flags`: `action="ask"`.
- `epi_std >= 3.0`: sets `ood_flagged=true` and `needs_post_verify=true`.
- Empty/no-op diffs short-circuit in the Guard server with `action="allow"`, `is_noop=true`.

## `v3.1.0` Summary of Verified Capabilities & Known Limitations

- **Offline zero-leakage benchmarks (`PR #20`, merged at `3e0ffa6`)**: External Audit `9/9` F1–F4 ALL PASS, 18-arm unified matrix `Macro-4 = 0.9007`, `Macro-6 = 0.9315`, `S4` code-only OSS AUC `0.9227` (`+31.50 pp` vs `V3.0e`), `Loop A Pass@1 = 0.8333 / AUC = 0.8611 / Acc@0.5 = 0.7143`, `Loop B AUC = 0.9675 / FPR = 0.0213 / Prec = 0.9808`, `Loop C 6/6`, `Loop D ok: true`.
- **Live multi-model non-saturated showdown (`PR #22`, merged at `3c6d545`, `n=19` completed runs / `57` live candidates)**: Best-of-3 overall `0.4737 -> 0.6842` (`+21.05 pp`), Frontend `0.1429 -> 0.4286` (`+28.57 pp`, with `V3.1` code-only matching DOM and lifting code-only AUC `0.3625 -> 0.5500`), `ask_verify` `FP = 0`, L1 `0/30` passing-candidate false positives.
- **Known limitation (target for `V3.2`)**: On large 80–200-line greenfield feature additions, single-candidate `TPR@0.72` is `0.0000` on Python and HTML code-only modes (`jepa_rank_patches` Best-of-N selection and DOM-probed gating are the primary high-value entrypoints today).
