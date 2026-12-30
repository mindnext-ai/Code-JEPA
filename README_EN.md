# Code-JEPA / Omni-JEPA / Spatial-Hunk True-JEPA Research Archive

**[中文主文档 (Chinese README)](README.md) | English Version**

> **Hardware**: Single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** · Python 3.12 (`PyTorch 2.14.1+cu126`) · TypeScript (`Node 24`)  
> **Scientific Discipline**: Zero test-set leakage, zero commit-message/label shortcuts, strict `0%` repo/task/app overlap between train and OOD evaluation. **Positive results, negative results, falsified hypotheses, and known limitations are reported alongside raw JSON logs and screenshots.**

---

## 1. Latest Progress & Unified Zero-Leakage Benchmarks (Newest First)

> **Ordering convention**: Newest results always go at the **top** of this section; older benchmarks follow below in reverse chronological order. Section 2 (Phases 0–5) remains untouched as the historical chronicle.

### 1.1 (Latest) `V3.7` Real Multi-Directory OSS Historical PR Zero-Leakage Replay Benchmark & OSS Attribution Hardening (`0%` Overlap Across `54` Train Repos, `47` Verified PRs / `176` Candidates, Python `AUC 0.7239` / `PW 0.7697` / `Top-1 0.5714` / `FPR 0.0357`, Clean Specificity `0.8936`)

Executing Stage 2 (real multi-directory OSS historical PR zero-leakage replay benchmark) together with pure-stdlib attribution hardening for multi-directory OSS codebases on top of frozen `V3.5` weights ([code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt); zero new `.pt` checkpoints, `0.0` neural feature drift) using strict same-base (`B = sha^`) replay ([eval_v37_oss_pr_replay_benchmark.py](scripts/eval_v37_oss_pr_replay_benchmark.py); fully offline, `0` paid API calls):

1. **Zero-overlap dataset & same-base real execution verification** ([v37_oss_pr_replay_tasks.jsonl](data/v37_oss_pr_replay_tasks.jsonl), `2.257 MiB`):
   - Programmatic zero-leakage verification checks `54` prior training repositories with **`0` overlap** against the `6` benchmark repos; commit messages are sanitized (stripping hashes, `#PR` numbers, URLs, git trailers, and all test-file references, asserting zero test-path leakage).
   - **Execution-verified PR mining**: Python (`unittest`) verified `more-itertools/more-itertools` (`10` PRs / `33` candidates), `jmespath/jmespath.py` (`9` PRs, `5` multi-file / `36` candidates), and `hukkin/tomli` (`9` PRs / `35` candidates); TypeScript (Node `v24.22.0` native TS + zero-dep `vitest`/`testutils` shims) verified `markedjs/marked` (`9` PRs, `3` multi-file / `42` candidates) and `fabian-hiller/valibot` (`10` PRs, `2` multi-dir spanning `5` dirs / `30` candidates). Total: **`47` verified PRs (`10` multi-file, `2` multi-dir) and `176` verified candidates (`47` merged PR passes / `129` same-base failures)**. `yaml/pyyaml` yielded `0` standalone pure-Python pairs without compiled `libyaml`/`pytest` and is reported as such.
   - **Whole-file context alignment**: `current_code` uses whole-file non-truncating bundle packing capped at `96,000` chars (matching `dsh-jepa-plugin`'s `readCurrentCodeBundle`), eliminating mid-file `32 KB` slicing artifacts that caused false `PY_SYNTAX_ERROR` / `FE_JS_UNBALANCED` alerts.
2. **Pure-stdlib attribution hardening for multi-directory OSS repos** ([spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)):
   - `PY_STUB_OR_SILENT_EXCEPT` / `SPEC_UNFULFILLED_STUB` use `_py_func_stub_counts` (excluding `@abstractmethod` / `@overload`) with `_is_starter_skeleton` and delta-aware `pass`/silent `except` detection; `PY_SYNTAX_ERROR` and `FE_JS_UNBALANCED` enforce pre-edit parse/partial-hunk guards; `PY_BROKEN_LOCAL_IMPORT` uses path-aware resolution (relative imports, subpackage `__init__.py`, same-stem disambiguation across subdirectories, top-level `if`/`try`/`with` exports, star imports, and `__getattr__`); `PY_REMOVED_PUBLIC_SYMBOL` tracks defined symbols plus `__all__` on non-`__init__.py` modules (eliminating unused-import cleanup false positives); `_check_js_ts_balance_v37` adds nested `${...}` template literal support; `SPEC_MISSING_FILE` on partial multi-directory bundles flags only files deleted from `before_files`, and whole-file absence rules are gated on `has_all_touched_ctx`.
   - **Clean merged PR false-positive reduction (identical `96 KB` whole-file bundles)**: `PY_BROKEN_LOCAL_IMPORT` **`9 -> 0`**, `PY_SYNTAX_ERROR` **`7 -> 0`**, `PY_STUB_OR_SILENT_EXCEPT` **`3 -> 0`**, `FE_JS_UNBALANCED` **`1 -> 0`**, `SPEC_MISSING_SYMBOL` **`0`** (`-100%` across all five); overall clean zero-violation specificity improved `63.83% ->` **`89.36%` (`42/47`)**, Python `42.86% ->` **`85.71%` (`24/28`)**, TypeScript **`94.74%` (`18/19`)**.
3. **10-arm controlled evaluation matrix** ([v37_oss_pr_replay_report.json](docs/v30/v37_oss_pr_replay_report.json)):

| Slice | Policy | `n` (PR / Cand) | `ROC-AUC` | `Pairwise Acc` | `Top-1 Best-of-K` (Random) | `TPR@0.72` | `FPR@0.72` | `ECE` | Clean Spec | Est. CI Saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | `static_rule` | `47 / 176` | `0.5553` | `0.5543` | `0.3404` (`0.2947`) | `0.1318` | `0.0213` | `0.6420` | — | `+2.84%` |
| **Overall** | `v31_diff_only` | `47 / 176` | `0.5759` | `0.6240` | `0.3333` (`0.2947`) | `0.3101` | `0.2128` | `0.4442` | — | `+2.83%` |
| **Overall** | `v34_delta_ast` | `47 / 176` | `0.5515` | `0.6434` | `0.3830` (`0.2947`) | `0.3411` | `0.2979` | `0.4141` | — | `+5.52%` |
| **Overall** | `v35_ctx_spec` | `47 / 176` | `0.5707` | `0.6550` | **`0.4043`** (`0.2947`) | `0.2946` | `0.2553` | `0.4501` | — | **`+6.80%`** |
| **Overall** | `v36_pre_hardening_attr` | `47 / 176` | `0.5195` | `0.5891` | `0.3000` (`0.2947`) | `0.6357` | `0.5957` | **`0.3032`** | `0.6383` | `+0.48%` |
| **Overall** | **`v37_full_oss_attribution`** | `47 / 176` | **`0.6045`** | **`0.6628`** | **`0.4043`** (`0.2947`) | `0.4341` | `0.2553` | `0.3867` | **`0.8936`** | **`+6.80%`** |
| **Python (3 repos)** | `static_rule` | `28 / 104` | `0.5855` | `0.5855` | `0.3661` (`0.2911`) | `0.1711` | **`0.0000`** | `0.6058` | — | `+4.67%` |
| **Python (3 repos)** | `v35_ctx_spec` | `28 / 104` | `0.6638` | `0.7566` | **`0.5714`** (`0.2911`) | `0.1316` | **`0.0357`** | `0.5035` | — | **`+17.06%`** |
| **Python (3 repos)** | `v36_pre_hardening_attr` | `28 / 104` | `0.5806` | `0.6447` | `0.3964` (`0.2911`) | `0.7105` | `0.6071` | `0.2595` | `0.4286` | `+6.46%` |
| **Python (3 repos)** | **`v37_full_oss_attribution`** | `28 / 104` | **`0.7239`** | **`0.7697`** | **`0.5714`** (`0.2911`) | `0.3684` | **`0.0357`** | `0.3963` | **`0.8571`** | **`+17.06%`** |
| **Multi-File (`>=2`)** | `v35_ctx_spec` | `10 / 49` | `0.5731` | `0.5769` | **`0.3000`** (`0.2133`) | `0.1538` | **`0.1000`** | `0.5886` | — | **`+4.70%`** |
| **Multi-File (`>=2`)** | **`v37_full_oss_attribution`** | `10 / 49` | **`0.6321`** | **`0.6026`** | **`0.3000`** (`0.2133`) | `0.3590` | **`0.1000`** | `0.4923` | **`0.7000`** | **`+4.70%`** |
| **TS (2 repos)** | **`v37_full_oss_attribution`** | `19 / 72` | `0.4667` | `0.5094` | `0.1579` (`0.3000`) | `0.5283` | `0.5789` | `0.3941` | **`0.9474`** | `-8.32%` |

   - **Per-repo (`v37_full_oss_attribution`)**: `jmespath/jmespath.py` `AUC = 0.7449` / `PW = 0.7778` / `FPR = 0.0000` / `spec = 0.6667`; `more-itertools/more-itertools` `AUC = 0.7239` / `PW = 0.7174` / `FPR = 0.1000` / **`spec = 1.0000`**; `hukkin/tomli` `AUC = 0.7009` / `PW = 0.8077` / `FPR = 0.0000` / `spec = 0.8889`; `markedjs/marked` `AUC = 0.4714` / **`spec = 1.0000`**; `fabian-hiller/valibot` `AUC = 0.4600` / `spec = 0.9000`.
   - **Per-failure-variant (`v37_full_oss_attribution`)**: `fail_symbol_or_export_break` (`n=22`) pairwise win rate **`0.8636`** (`v31_diff_only` `0.9318`); `fail_unfulfilled_stub` (`n=42`) pairwise **`0.7381`** / `TPR@0.72 =` **`0.7143`**; `fail_partial_hunk_or_guard_drop` (`n=31`) pairwise `0.6129`; `fail_subtle_logic_flip` (`n=24`) pairwise `0.5208`; `fail_partial_file_drop` (`n=10`) pairwise `0.4000`.
4. **Live HTTP parity & regression verification (zero neural drift)**:
   - Local `create_rtx4060_server` `/world-v3/predict` parity check (`n=6` multi-file Python + TypeScript tasks): `ok = true`, `max_abs_http_vs_direct_diff = 0.0008`, `mean_latency_ms = 422.78` (`p95 = 1198.18 ms`, reflecting `96 KB` UniXcoder multi-hunk encoding).
   - `V3.6` offline parity: all `ROC-AUC` / `FPR` / `TPR` / `ECE` show zero regression; clean specificity stayed **`100%`** on Train/`V3.2`/`V3.4` and **improved on `Live72` from `80.00%` (`24/30`) to `86.67%` (`26/30`, removing `2/2` unused-import false positives)**; `v32_ood_44` fail recall remained `0.4062` and `train_296` `PY_BROKEN_LOCAL_IMPORT` fully recovered to `13/13`. Under the `_is_starter_skeleton` exemption for larger files, `train_296` recall shifted `0.5094 -> 0.4906`, `v34_ood_42` `0.4667 -> 0.4333`, and `live72` `bug_critical_recall` `0.1905 -> 0.1429` (`2` untouched large-file stubs).
   - Unit tests & smoke: Python **`117/117 OK`** (including all 8 multi-dir/partial-hunk/import-cleanup checks in `test_v37_oss_multidir_attribution_hardening`); TS plugin **`11/11 PASS`**; `code_jepa_quickstart.py --smoke` `ok: true`.
   - **Documented limitations (targeting `V3.8`)**: (1) `V3.0–V3.5` training corpora contained zero TypeScript libraries, leaving unseen TypeScript neural discrimination near random (`AUC 0.46–0.47`, `FPR 0.56–0.60`); (2) under terse natural commit messages lacking explicit symbol/exception contracts, pure semantic operator flips (`fail_subtle_logic_flip`, pairwise `0.5208`) and single-file drop subsets (`fail_partial_file_drop`, `0.4000`) remain hard to separate from static diffs alone.
- **Reports & corpus**: [v37_oss_pr_replay_report.json](docs/v30/v37_oss_pr_replay_report.json) · [v37_oss_pr_replay_tasks.jsonl](data/v37_oss_pr_replay_tasks.jsonl) · [eval_v37_oss_pr_replay_benchmark.py](scripts/eval_v37_oss_pr_replay_benchmark.py).

### 1.2 `V3.6` Structured Contract/AST Violation Attribution, Plugin/MCP Context Wiring & Live Multi-Turn Closed-Loop Repair (`0.0` Weight Changes, Clean Specificity `100%` / `Live72 80%`, Live Pass Rate `0.4167 -> 0.5000` / Python `0.5000 -> 0.6667`, `0` Regressions)

Executing Stage 1 (structured violation attribution and closed-loop repair) together with Stage 3 (`dsh-jepa-plugin` and MCP context/attribution wiring) on top of frozen `V3.5` weights ([code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt); zero new `.pt` checkpoints and zero changes to neural telemetry vectors):

1. **Pure-stdlib violation attribution & severity separation** ([spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)):
   - **4 live static-analysis fixes & `no-EOL` diff splitting**: (1) `_split_noeol_concat_diff` splits fused `-old+new` lines before both `L1` and AST reconstruction; (2) `PY_REMOVED_PUBLIC_SYMBOL` filters out underscore-prefixed private names; (3) `FE_STUB_OR_SILENT_CATCH` matches only comment-scoped uppercase `TODO` and `throw new Error("not implemented...")` (no longer flagging `todo` identifiers or `try/catch` guards); (4) `SPEC_MISSING_DATA_ATTR` accepts JS `dataset.<camelCase>` access and ignores prose compounds, while `SPEC_MISSING_ERROR_GUARD` ignores negated clauses and recognizes native `KeyError` subscripts.
   - **Critical floor vs advisory directives**: only unambiguous `critical` failures (`PY_SYNTAX_ERROR`, `PY_BROKEN_LOCAL_IMPORT`, `FE_JS_UNBALANCED`, `FE_CSS_UNBALANCED`, `FE_BROKEN_LOCAL_LINK`, `SPEC_UNFULFILLED_STUB` / `NotImplementedError`, `L1 hard_block`) raise `attributed_combined_risk` (floor `0.88`). Advisory `high` rules emit `repair_directives` / `repair_prompt` without inflating calibrated `V3.5` risk scores.
   - **End-to-end integration**: [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) attaches `attribution` on `/world-v3/predict` while preserving top-level `combined_risk` / `decision` compatibility (consistent non-`code`/`dom` L1 counts and explicit empty-string batch overrides); [mcp_server.py](packages/world-model/src/jepa_world_model/mcp_server.py) appends `| Repair: ...` on `deny`/`ask` and `all_blocked` and exposes optional `use_attribution_gate`; [dsh-jepa-plugin](packages/dsh-jepa-plugin/src/index.ts) enables `autoReadCurrentCode` (`96 KB` cap counted toward the `2 MiB` body budget), `defaultSpecText` / `resolveSpecText` (`96 KB` cap), `useAttributionGate` forwarding, and `repairDirectives` on `rankAndSelectPatchWithV3` when `allBlocked` is true.
2. **Offline zero-API attribution specificity & discrimination audit** ([v36_violation_attribution_repair_report.json](docs/v30/v36_violation_attribution_repair_report.json)):

| Dataset | Rows (Clean / Fail) | **Clean Specificity** | Fail Recall | Critical Recall | `V3.5 -> V3.6` `ROC-AUC` | `FPR@0.72` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train (`28` repos)** | `296` (`84 / 212`) | **`100.00%` (`84/84`)** | `50.94%` | `23.58%` | — | — | — |
| **`V3.2` Single-File OOD** | `44` (`12 / 32`) | **`100.00%` (`12/12`)** | `40.62%` | `18.75%` | `0.8255 -> 0.8255` | **`0.0000`** | **`0.1635`** |
| **`V3.4` Multi-File OOD** | `42` (`12 / 30`) | **`100.00%` (`12/12`)** | `46.67%` | `33.33%` | **`0.8056 -> 0.8111`** | **`0.0000`** | **`0.2355`** (`-3.36 pp`) |
| **Combined 8-repo macro** | `86` (`24 / 62`) | **`100.00%` (`24/24`)** | — | — | **`0.8155 -> 0.8183`** | **`0.0000`** | — |
| **`Live72` Overall DOM** | `72` (`30 / 42`) | **`80.00%` (`24/30`)** | `21.43%` | `19.05%` | **`0.7984 -> 0.7984`** | `0.0667` | `0.2133` |
| **`Live72` Overall code-only** | `72` (`30 / 42`) | **`80.00%` (`24/30`)** | `21.43%` | `19.05%` | **`0.6278 -> 0.6278`** | **`0.0000`** | `0.3329` |

   - `Live72` clean specificity improved **`+23.33 pp`** (`56.67% ->` **`80.00%`**); `V3.4` multi-file OOD `TPR@0.72` rose `0.3667 ->` **`0.4667` (`+10.00 pp`)**.
3. **Live `24`-run multi-turn attribution-guided closed-loop repair (`Kimi K3.2 Flash` + `GLM-5.3-Flash`, zero oracle leakage)**:
   - [eval_v36_violation_attribution_repair.py](scripts/eval_v36_violation_attribution_repair.py) executes all `/world-v3/predict` calls, violation attributions, repair prompt generation, and candidate selection strictly before oracle grading, sharing the exact same `c1` across all arms ([v36_live_repair_candidates.jsonl](data/v36_live_repair_candidates.jsonl), `544.9 s`, zero parse failures):

| Policy (Shared `c1`, `n=24`) | Overall Pass | Python (`n=12`) | HTML (`n=12`) | `GLM-5.3-Flash` | `Kimi K3.2 Flash` | Extra Calls | Broken Writes |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 1`: 1-shot Standalone** | `0.4167` (`10/24`) | `0.5000` | `0.3333` | `0.2500` | `0.5833` | `0` | `14` |
| **`Arm 2`: `+V3.5` Gate (`>=0.72`) + Blind Retry** | **`0.5000` (`12/24`)** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | **`3`** | **`12`** |
| **`Arm 2`: `+V3.5` Gate (`>=0.55`) + Blind Retry** | **`0.5000` (`12/24`)** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | `8` | **`12`** |
| **`Arm 4`: `+V3.6` Guided Repair (`<=2` turns)** | **`0.5000` (`12/24`)** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | `11` (`73,351` tok) | **`12`** |

   - **Verified repair trajectories**: `fixed_fail_to_pass = 2`, `regressed_pass_to_fail = 0`; both Python runs hitting critical attributions were repaired in **1 single guided turn (`r1`)** (`GLM-5.3-Flash::V31_PY_DAG_PLANNER`: `['PY_SYNTAX_ERROR', 'PY_REMOVED_PUBLIC_SYMBOL', 'SPEC_MISSING_SYMBOL']`, `risk 0.9915 -> 0.0289`; `GLM-5.3-Flash::V31_PY_RATE_QUOTA`: same violation codes, `risk 0.9944 -> 0.1255`), using only `2` extra calls (`9,970` tokens) on Python.
   - **Documented limitations**: on the `5` hard frontend state-machine failures (`MODAL_WIZARD`, `PIVOT_GRID`, `TIMELINE_ZOOM`, `TREE_CHECK`) with `n_violations = 0`, 1–2 risk-only regeneration turns did not yield passes and consumed `9` extra calls (`63,381` tokens). Stage 2 (`V3.7`) targets multi-directory OSS repo historical PR replay and runtime/test feedback integration.
4. **Regression verification (zero regression)**:
   - **Local review hardening**: `has_native_keyerr` now inspects runtime AST subscripts instead of raw brackets (preventing `dict[str, str]` type annotations from suppressing `KeyError` checks; train fail recall improved `50.00% ->` **`50.94%`** with zero clean false positives); `_split_noeol_concat_diff` restricts splitting strictly to the final base line; JS `throw new Error("Not Implemented")` supports case-insensitive and backtick matching; `FE_ZERO_EVENT_LISTENERS` / `FE_ZERO_DOM_MUTATIONS` report actual script filenames; `SPEC_UNFULFILLED_STUB` is deduplicated when `PY_STUB_OR_SILENT_EXCEPT` already covers `NotImplementedError`.
   - TS plugin tests **`11/11 PASS`** (`715.1 ms`, covering `V3.6` `96 KB` cap, `useAttributionGate`, and `rankAndSelectPatchWithV3` `repairDirectives`).
   - Python unit tests **`116/116 OK`** (`45.809 s`, adding `test_v36_structured_violation_attribution_and_mcp_policy`).
   - [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json): `suite4_http_smoke_test.ok = true` (`plan_latency_ms = 40.96`).
   - MCP CUDA smoke [v36_mcp_smoke_report.json](docs/v30/v36_mcp_smoke_report.json): `ok: true`, `v3.5_spec_contract_aware` (`12.26 s`).
- **Reports & logs**: [v36_violation_attribution_repair_report.json](docs/v30/v36_violation_attribution_repair_report.json) · [v36_live_repair_candidates.jsonl](data/v36_live_repair_candidates.jsonl) · [v36_mcp_smoke_report.json](docs/v30/v36_mcp_smoke_report.json).

### 1.3 `V3.5` Spec/Contract-Aware Context Modality (`Spec-Contract-24` + UniXcoder Semantic Alignment + `55`-Param Monotonic Residual Head, `9/9` Promotion, `0.0` Drift, 8-Repo OOD `FPR=0.0000`, `Live72` Overall DOM `0.6798 -> 0.7984` / Python `0.6508 -> 0.7556`)

Following Sequence A Direction 3 to address the spec-free ceiling identified in §1.3 and §1.4, `V3.5` adds an optional **`Spec-Contract-24` + UniXcoder NL-Code semantic alignment** context modality with a **sign-constrained `_MonotonicSpecResidualHead`** (**`55` trainable parameters total**: `code_spec_head = 25`, `code_spec_dom_head = 26`, `4` calibration scalars) on top of frozen `V3.4` weights (`data/code_jepa_v34_omni.pt`). All `V3.4` weights remain 100% frozen (`max_abs_v34_drift = 0.0`), predictions without `spec_text` / `code_spec` remain bit-identical to `V3.4`, and all evaluations use `0` paid API calls:

1. **Features & architecture** ([spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) / [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py)):
   - **`Spec-Contract-24` pure-stdlib telemetry**: parses explicit files, public symbols, exception types, `#id`, `.class`, `data-*` attributes, enum literals, interaction keywords, and numeric thresholds from natural-language `spec_text`, comparing reconstructed before/after multi-file bundles for missingness, error-guard deficit (`requires_error_guard` / `raise_deficit`), contract gain/regression, and stubs. Two extraction bugs were fixed before final training: word-boundary (`_STRICT_INTER_WORDS`) plus backtick-only (`_BT_INTER_WORDS`) interaction matching (eliminating substring hits such as `enter` inside `center`), and restricting JS `#id` checks to regressions on IDs already present in `before_js_src` (avoiding false missingness on HTML-only container IDs).
   - **UniXcoder multi-hunk NL-Code semantic alignment (`3` dims, zero extra models)**: reuses the loaded `microsoft/unixcoder-base` encoder to compute `[cos_mean, cos_max, cos_gain]` between `spec_emb` and diff/starter hunks. On the 28 train repos alone (zero OOD peeking), standalone inverted `ROC-AUC` reaches `0.5975` (All) / `0.5847` (PY) / `0.6266` (FE) / `0.7202` (DOM `n=40`).
   - **Sign-constrained `_MonotonicSpecResidualHead`**: enforces non-negative weights via `F.softplus` on `16` violation/missing/stub dims (omitting `untouched_files` so targeted single-file edits are not penalized), non-positive weights via `-F.softplus` on `6` fulfillment/recall/semantic-alignment dims, a signed `w_pure_py` term for zero-raise pure-computation Python specs, and a zero-initialized scalar gate `out_scale` (bit-exact `V3.4` parity at step 0). The DOM branch enables learnable `log_base_scale` damping for high-variance DOM base logits. An earlier unconstrained `LayerNorm(24)` MLP amplified sparse-vector noise and barely moved train CV (`0.7632 -> 0.7636`, DOM CV `0.6012 -> 0.6012`, `6/9` gates); it was discarded based strictly on train-only diagnostics.
   - **Integration**: `/world-v3/predict`, `/world-v3/plan`, MCP tools (`jepa_predict_write`, `jepa_rank_patches`, `jepa_plan_sequence`), and `OmniWorldV3BeamPlanner.plan_beam` accept optional `spec_text` and auto-discover `v3.5_spec_contract_aware`.
2. **36-repo spec-contract corpus & train-only 4-fold stratified Group-CV calibration**:
   - [build_v35_spec_contract_corpus.py](scripts/build_v35_spec_contract_corpus.py) attaches public-API/UI `spec_text` to all 28 `V3.2`/`V3.4` repos (pure-computation `MF_PY_RBAC_POLICY` and `GF_PY_OOD_MERKLE` do not demand raising errors) and adds 8 new 3-file training repos (`split="train"`, 4 Python + 4 Edge CDP HTML/CSS/JS, `0%` overlap with OOD and `Live72`), producing [v35_spec_contract_exec_corpus.jsonl](data/v35_spec_contract_exec_corpus.jsonl) (`382` rows: `pass=108`, `fail=274`, `train=296`, `ood=86`, `real_dom0=40`).
   - [train_v35_spec_contract_adapter.py](scripts/train_v35_spec_contract_adapter.py) runs strictly train-only 4-fold stratified Group-CV auto-calibration (`--target-oof-fpr 0.125`):
     - `Stage 1` (`code_spec_head`, `28` train repos, `n=296`): `ROC-AUC` improves `0.7632 ->` **`0.7734` (`+1.02 pp`)**, `Acc@0.5 = 0.7095`, `TPR@0.72 = 0.5094`, `FPR@0.72 = 0.1071`, `ECE = 0.1273`, auto-selected `nw=2.0` (`eff_T=1.0, eff_bias=0.6719`).
     - `Stage 2` (`code_spec_dom_head`, `4` `SC_FE` train repos, `n=40` real `dom_0`): `ROC-AUC` improves `0.6012 ->` **`0.6607` (`+5.95 pp`)**, `Acc@0.5 = 0.5750`, `TPR@0.72 = 0.3571`, `FPR@0.72 = 0.0833`, `ECE = 0.2490`, auto-selected `nw=2.0` (`eff_T=1.0, eff_bias=0.4898`). A train-only ablation confirmed `min_clamp=-2.0` is the 4-fold LORO DOM CV optimum (`-2.0: 0.6607` vs `-1.0: 0.6310` vs `-0.7: 0.6190` vs `0.0: 0.6131`).
   - Promoted **`9/9` aggregate non-regression gates** (`run_id=cfc8a915eb64`) as [code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt) (`92.77 MiB`, peak train VRAM `592.2 MiB`, `33.6 s`).
3. **Single- & multi-file synthetic OOD (`8` unseen repos, `n=86`, `0` leakage)**:

| Benchmark / Slice | `V3.4` (`no_spec`) `AUC` | **`V3.5 with_spec` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **`V3.2` Single-File OOD · All (`n=44`)** | `0.7917` | **`0.8255` (`+3.38 pp`)** | **`0.8182`** | `0.3438` | **`0.0000` (`0/12`)** | **`0.1641`** |
| **`V3.2` Single-File OOD · Python (`n=22`)** | `0.6771` | **`0.7083` (`+3.12 pp`)** | `0.6818` | `0.3750` | **`0.0000` (`0/6`)** | `0.1671` |
| **`V3.2` Single-File OOD · FE/JS (`n=22`)** | `0.9688` | **`0.9792` (`+1.04 pp`)** | **`0.9545`** | `0.3125` | **`0.0000` (`0/6`)** | `0.2628` |
| **`V3.4` Multi-File OOD · All (`n=42`)** | `0.7972` | **`0.8056` (`+0.84 pp`)** | **`0.6190`** | **`0.3667`** | **`0.0000` (`0/12`)** | **`0.2691` (`-7.04 pp`)** |
| **`V3.4` Multi-File OOD · Python (`n=22`)** | `0.8854` | **`0.8958` (`+1.04 pp`)** | **`0.6364`** | `0.3125` | **`0.0000` (`0/6`)** | **`0.2749`** |
| **`V3.4` Multi-File OOD · FE/JS (`n=20`)** | `0.7738` | `0.7381` | `0.6000` | **`0.4286`** | **`0.0000` (`0/6`)** | **`0.2975`** |
| **Combined 8-repo macro (`n=86`: `24` clean)** | `0.7944` | **`0.8155` (`+2.11 pp`)** | — | — | **`0.0000` (`0/24`)** | — |

4. **Strictly held-out `Live72` zero-API offline re-scoring (`no_spec` parity vs `with_spec`)**:

| `Live72` Slice (`24/24` Runs, `0` Paid API) | `V3.4` / `no_spec` `AUC` | **`V3.5 with_spec` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **Overall DOM mode (`n=72`: `30` pass / `42` fail)** | `0.6798` | **`0.7984` (`+11.86 pp`)** | `0.6806` | `0.2381` | `0.0667` | **`0.2133` (`-4.22 pp`)** |
| **Overall code-only (`n=72`, no DOM)** | `0.5992` | **`0.6278` (`+2.86 pp`)** | **`0.5833`** | **`0.2619`** | **`0.0000`** | **`0.3329` (`-4.73 pp`)** |
| **Python code-only (`n=36`: `21` pass / `15` fail)** | `0.6508` | **`0.7556` (`+10.48 pp`)** | `0.8056` | `0.5333` | **`0.0000`** | **`0.1458` (`-1.91 pp`)** |
| **HTML DOM mode (`n=36`: `9` pass / `27` fail)** | `0.6070` | `0.5391` | `0.5556` | `0.0741` | `0.2222` | **`0.2971`** |
| **HTML code-only (`n=36`, no DOM)** | `0.5062` | `0.4815` | **`0.3611`** | **`0.1111`** | **`0.0000`** | **`0.5346`** |

   - `Live72` `Best-of-3` (`n=24`): `V3.5 DOM = 0.4167`, `V3.5 code_only = 0.4167` (unchanged vs `V3.4`; below `Oracle = 0.5833`).
   - **Documented frontend sub-slice tradeoffs** (no OOD/`Live72` hyperparameter tuning applied): (1) `V3.4` multi-file FE/JS `AUC 0.7738 -> 0.7381` (with `TPR@0.72 0.2857 -> 0.4286`, `ECE 0.3635 -> 0.2975`, `FPR@0.72 = 0.0000`); (2) `Live72` HTML code-only `AUC 0.5062 -> 0.4815` (with improved `Acc@0.5`, `TPR@0.72`, and `ECE`); (3) within-slice `Live72` HTML DOM `AUC 0.6070 -> 0.5391` and `TPR@0.72 0.4444 -> 0.0741` because the train-optimal `log_base_scale` (~`0.135`) compresses high-variance DOM logits; that same damping aligns cross-modal scales and drives `Live72` overall DOM `AUC` from `0.6798` to **`0.7984`**.
5. **Full 8-suite verification matrix (zero regression, zero paid API)**:
   - **26-arm unified matrix** ([multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)): `v35_omni_l1` ties #1 with `v31–v34_omni_l1` (**`Macro-4 = 0.9007`, `Macro-6 = 0.9315`**; `S1=0.9120`, `S2=0.8333`, `S3=0.8917`, `S4=0.9657`, `S5=0.9864`, `S6=6/6`, `peak_vram_mb = 737.1`).
   - **External audit** ([v35_external_audit.json](docs/v30/v35_external_audit.json)): **`9/9` F1–F4 ALL `true`**, `quad_all4_auc = 0.9857`, `visual = 1.0`, `terminal = 0.8683`, `real_oss_ood_13apps_dom = 0.9709`, `more_itertools = 0.8750 / 0.8672`, `r_eff_raw = 14.35`, `peak_vram_mib = 685.0`.
   - **`H=2/3/4` long-horizon planning** ([v35_long_horizon_planning_report.json](docs/v30/v35_long_horizon_planning_report.json)): quad-modal unseen apps hold **`6/6` (`100%`)** at `H=2/3/4` (`p95 = 15.22 / 15.81 / 21.49 ms`); greenfield OOD `H=3` holds **`3/4` (`75%`) all-clean, `0.9167` mean clean-step fraction** under both `no_spec` (`p95 = 39.63 ms`) and `with_spec` (`p95 = 56.09 ms`; `GF_PY_OOD_MERKLE` `max_risk` drops from `0.9222` to `0.5582`).
   - **Loop A–D, `m30_3`, and MCP smoke** ([v35_llm_decision_loop_report.json](docs/v30/v35_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json) / [v35_mcp_smoke_report.json](docs/v30/v35_mcp_smoke_report.json)): active checkpoint `v3.5_spec_contract_aware`; `Loop A` (`43` live CI pairs) `Pass@1 = 0.8372`, `AUC = 0.8605`, `22.15%` full-CI saved (`15.39%` targeted, `p95 = 51.39 ms`); `Loop B` (`104` OOD edits) `AUC = 0.9675`, `TPR = 0.8947`, `FPR = 0.0213`, `90.38%` renders avoided (`p95 = 81.0 ms`); `Loop C` `6/6` (`p95 = 57.13 ms`); `Loop D` `ok: true`; `m30_3` `suite4_http_smoke_test.ok = true` (`plan_latency_ms = 27.35`); `stdio` MCP CUDA smoke `ok: true` (`16.52 s`).
   - **Unit tests**: TS plugin **`10/10 PASS`** (`830.7 ms`), Python **`115/115 OK`** (`37.184 s`; post-promotion `test_v30_omni_world_model.py` `17/17 OK` / `7.731 s`).
- **Reports & corpus**: [v35_spec_contract_report.json](docs/v30/v35_spec_contract_report.json) · [v35_spec_contract_exec_corpus.jsonl](data/v35_spec_contract_exec_corpus.jsonl) · [v35_long_horizon_planning_report.json](docs/v30/v35_long_horizon_planning_report.json) · [v35_external_audit.json](docs/v30/v35_external_audit.json) · [v35_llm_decision_loop_report.json](docs/v30/v35_llm_decision_loop_report.json) · [v35_mcp_smoke_report.json](docs/v30/v35_mcp_smoke_report.json).

### 1.4 `V3.4` Multi-File `Delta-AST-48` & Dual-Domain Structural Adapter (`12/12` Promotion, `0.0` Drift, Multi-File OOD `PY 0.6771 -> 0.8854` / `ALL 0.6583 -> 0.7972`, `Live72 PY 0.3905 -> 0.6508` / `DOM 0.5968 -> 0.6798`)

Following Sequence A Direction 2 to resolve the three multi-file failure modes exposed in §1.4 (partial/cross-file Python hunk fallback, unbounded frontend size bias, and the fixed `ev_head_only` logit offset between single-file and 3-file repos), `V3.4` introduces pure-stdlib **`48`-dim multi-file `Delta-AST` telemetry** and **decoupled dual-domain (Python + FE/JS/TS) adapters** on top of frozen `V3.1` weights (`data/code_jepa_v31_omni.pt`), trained and auto-calibrated strictly on train-only 4-fold stratified Group-CV (`max_abs_non_code_drift = 0.0`, `0` paid API calls):

1. **Architecture & features** ([spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) / [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py)):
   - **Python `[0:24]` hybrid multi-file `Delta-AST`**: preserves `V3.3`'s `log1p`-normalized layout aggregated over touched `.py` files only (avoiding sibling-file size shift); adds full-bundle cross-file deleted public symbol ratio (`vec[12]`) and broken local `from ... import ...` ratio (`vec[20]`); fixes full-file syntax error detection for hunk start `> 1`, empty-diff routing on Python bundles, and per-statement stub counting (`pass` / `...` / `NotImplementedError`) in `_py_ast_stats_for_file`.
   - **Unified `event_logit_scale` gating (`V3.4` only)**: because frozen `V3.1` `ev_head_only` exhibits a `-3.97` vs `-4.62` domain offset between single-file and 3-file Python training repos, enabling `enable_code_fe_ast_adapter=True` applies `g_scale * (ev_head_only + res_direct) + code_ast_head(py_ast)` via smooth `torch.tanh(code_ast_gate_strength)`. `V3.0–V3.3` keep `event_logit_scale=None` and remain bit-identical.
   - **FE/JS/TS `[24:48]` bounded integrity adapter**: adds zero-init `code_fe_ast_head: 24 -> 32 -> 1` covering JS/CSS delimiter balance, dangling DOM `id`/`class` reference ratios, removed HTML `id` / JS export ratios, broken local `<script>`/`<link>` links, one-sided deletion losses, and zero-content binary indicators (eliminating `log1p(count)` size-saturation bias).
   - **Backward compatibility**: `CODE_AST_DIM = 24` and `extract_code_ast_telemetry` remain unchanged; guard server, MCP server, quickstart, and evaluation scripts auto-discover `v3.4_delta_ast_multifile` and dispatch `48`-dim telemetry.
2. **12-repo 3-file full-stack corpus & train-only 4-fold stratified Group-CV calibration**:
   - [build_v34_multifile_fullstack_corpus.py](scripts/build_v34_multifile_fullstack_corpus.py) generated and executed `12/12` 3-file full-stack repos (`6` Python: `4 train / 2 ood`; `4` HTML/CSS/JS via headless Edge CDP: `3 train / 1 ood`; `2` Node.js CJS: `1 train / 1 ood`), producing [v34_multifile_fullstack_exec_corpus.jsonl](data/v34_multifile_fullstack_exec_corpus.jsonl) (`126` rows: `pass=36`, `fail=90`, `train=84`, `ood=42`).
   - [train_v34_delta_ast_multifile.py](scripts/train_v34_delta_ast_multifile.py) updated `309,287` parameters (Python `1,473` + FE/JS `307,810` + `4` calibration) with `--py-w-v28 0.0` (excluding noisy partial-hunk `v28` snippets from Stage A) and `--py-wd 0.10`:
     - `Stage A` (Python, `12` train repos, `132` rows, 4-fold stratified Group-CV): `OOF AUC = 0.7167` (vs `V3.3` `0.6771`), `Acc@0.5 = 0.5833`, `TPR@0.72 = 0.3125`, `FPR@0.72 = 0.0278`, `ECE = 0.2518`, fold gates `[0.7865, 0.7294, 0.7677, 0.7637]`; auto-selected `nw=4.0` (`eff_T=1.0, eff_bias=0.1391`), final `gate_strength = 0.7332`.
     - `Stage B` (FE/JS, `8` train repos, `84` rows, 4-fold stratified Group-CV): `OOF AUC = 0.8222`, `Acc@0.5 = 0.7262`, `TPR@0.72 = 0.5167`, `FPR@0.72 = 0.1250`, `ECE = 0.1688`; auto-selected `nw=3.0` (`eff_T=1.0, eff_bias=0.5201`).
   - Promoted **`12/12` gates** (`run_id=5fd009178fea`) as [code_jepa_v34_omni.pt](data/code_jepa_v34_omni.pt) (`92.76 MiB`, peak train VRAM `592.2 MiB`, `77.6 s`).
3. **Multi-file & single-file OOD evaluation (`8` unseen repos, `n=86`, `0` leakage)**:

| Benchmark / Slice | `V3.3` `ROC-AUC` | **`V3.4` `ROC-AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **`V3.4` Multi-File OOD · All (`n=42`: `30` fail / `12` pass)** | `0.6583` | **`0.7972` (`+13.89 pp`)** | `0.5952` | `0.3000` | **`0.0000` (`0/12`)** | `0.3400` |
| **`V3.4` Multi-File OOD · Python (`n=22`: `16` fail / `6` pass)** | `0.6771` | **`0.8854` (`+20.83 pp`)** | `0.5909` | `0.3125` | **`0.0000` (`0/6`)** | `0.3187` |
| **`V3.4` Multi-File OOD · FE/JS (`n=20`: `14` fail / `6` pass)** | `0.6667` | **`0.7738` (`+10.71 pp`)** | `0.6000` | `0.2857` | **`0.0000` (`0/6`)** | `0.3635` |
| **`V3.2` Single-File OOD · All (`n=44`: `32` fail / `12` pass)** | `0.8464` | `0.7917` | `0.7955` | `0.5000` | `0.2500` (`3/12`) | `0.1819` |
| **`V3.2` Single-File OOD · Python (`n=22`: `16` fail / `6` pass)** | `0.8229` | `0.6771` | `0.7273` | `0.6875` | `0.5000` (`3/6`) | `0.1504` |
| **`V3.2` Single-File OOD · FE/JS (`n=22`: `16` fail / `6` pass)** | `0.9271` | **`0.9688` (`+4.17 pp`)** | `0.8636` | `0.3125` | **`0.0000` (`0/6`)** | `0.2388` |
| **Combined 8-repo macro (`n=86`: `24` clean)** | `0.7524` | **`0.7944` (`+4.20 pp`)** | — | — | **`0.1250` (`3/24`)** | — |

   - **Known single-repo tradeoff**: all `3/6` false positives on `V3.2` single-file Python OOD originate from the `3` clean variants of `GF_PY_OOD_MERKLE`, which contains zero `raise` statements (`3/12 = 0.25` discrete step on the single-file slice). No repo-specific tuning was applied; both the 8-repo combined metric (`n_neg=24`) and held-out `Live72` results are reported in full.
4. **Strictly held-out `Live72` zero-API offline re-scoring (`V3.1 -> V3.2 -> V3.3 -> V3.4`)**:

| `Live72` Slice (`24/24` Runs, `0` Paid API) | `V3.1` `AUC` | `V3.2` `AUC` | `V3.3` `AUC` / `ECE` | **`V3.4` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall DOM mode (`n=72`: `30` pass / `42` fail)** | `0.6448` | `0.6218` | `0.5968` / `0.3262` | **`0.6798` (`+8.30 pp`)** | **`0.7083`** | **`0.4762`** | `0.0667` | **`0.2554`** |
| **Overall code-only (`n=72`, no DOM)** | `0.5171` | `0.5591` | `0.5464` / `0.4109` | **`0.5992` (`+5.28 pp`)** | **`0.5694`** | **`0.2143`** | **`0.0000`** | **`0.3752`** |
| **Python code-only (`n=36`: `21` pass / `15` fail)** | `0.4270` | `0.4698` | `0.3905` / `0.3003` | **`0.6508` (`+26.03 pp`)** | **`0.8056`** | **`0.5333`** | **`0.0000`** | **`0.1649`** |
| **HTML DOM mode (`n=36`: `9` pass / `27` fail)** | `0.6091` | `0.6091` | `0.6091` / `0.3522` | `0.6070` | `0.6111` | `0.4444` | `0.2222` | `0.3523` |
| **HTML code-only (`n=36`, no DOM)** | `0.3930` | `0.5556` | `0.5556` / `0.5215` | `0.5062` | `0.3333` | `0.0370` | **`0.0000`** | `0.5852` |

   - `Live72` `Best-of-3` (`n=24`): `V3.4 DOM = 0.4167`, `V3.4 code_only = 0.4167` (`+4.17 pp` vs `V3.3` `0.3750`).
   - **Remaining limitations (Direction 3 scope)**: HTML code-only semantic contract discrimination remains `0.5062` (`ECE = 0.5852`), and `Best-of-3` remains below `Oracle = 0.5833`, motivating Direction 3 (Spec/Contract-Aware context modality).
5. **Full 8-suite verification matrix (zero regression, zero paid API)**:
   - **24-arm unified matrix** ([multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)): `v34_omni_l1` ties #1 with `v31 / v32 / v33_omni_l1` (**`Macro-4 = 0.9007`, `Macro-6 = 0.9315`**; `S1=0.9120`, `S2=0.8333`, `S3=0.8917`, `S4=0.9657`, `S5=0.9864`, `S6=6/6`).
   - **External audit** ([v34_external_audit.json](docs/v30/v34_external_audit.json)): **`9/9` F1–F4 ALL `true`**, `quad_all4_auc = 0.9857`, `visual = 1.0`, `terminal = 0.8683`, `real_oss_ood_13apps_dom = 0.9709`, `more_itertools = 0.8750 / 0.8672`, `r_eff_raw = 14.35`, `peak_vram_mib = 685.0`.
   - **`H=2/3/4` long-horizon planning** ([v34_long_horizon_planning_report.json](docs/v30/v34_long_horizon_planning_report.json)): quad-modal unseen apps hold **`6/6` (`100%`)** at `H=2/3/4` (`p95 = 14.52 / 15.65 / 21.57 ms`); greenfield OOD `H=3` holds **`3/4` (`75%`) all-clean, `0.9167` mean clean-step fraction** (`p95 = 49.51 ms`), with all `3` all-clean repos dropping below the `0.72` deny threshold (`AUDIT_LOG 0.6099 -> 0.5190`, `MD_PREVIEW 0.7331 -> 0.5768`, `JSONPATH 0.8668 -> 0.6146`).
   - **Loop A–D, `m30_3`, and MCP smoke** ([v34_llm_decision_loop_report.json](docs/v30/v34_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json) / [v34_mcp_smoke_report.json](docs/v30/v34_mcp_smoke_report.json)): active checkpoint `v3.4_delta_ast_multifile`; `Loop A` (`42` live CI pairs) `Pass@1 = 0.8333`, `AUC = 0.8628`, `21.99%` full-CI saved (`11.19%` targeted, `p95 = 37.98 ms`); `Loop B` (`104` OOD edits) `AUC = 0.9675`, `TPR = 0.8947`, `FPR = 0.0213`, `90.38%` renders avoided (`p95 = 35.04 ms`); `Loop C` `6/6` (`p95 = 48.05 ms`); `Loop D` `ok: true`; `m30_3` `suite4_http_smoke_test.ok = true` (`plan_latency_ms = 25.77`); `stdio` MCP CUDA smoke `ok: true` (`6.89 s`).
   - **Unit tests**: TS plugin **`10/10 PASS`** (`648 ms`), Python **`114/114 OK`** (`29.784 s`).
- **Reports & corpus**: [v34_delta_ast_multifile_report.json](docs/v30/v34_delta_ast_multifile_report.json) · [v34_multifile_fullstack_exec_corpus.jsonl](data/v34_multifile_fullstack_exec_corpus.jsonl) · [v34_long_horizon_planning_report.json](docs/v30/v34_long_horizon_planning_report.json) · [v34_external_audit.json](docs/v30/v34_external_audit.json) · [v34_llm_decision_loop_report.json](docs/v30/v34_llm_decision_loop_report.json) · [v34_mcp_smoke_report.json](docs/v30/v34_mcp_smoke_report.json).

### 1.5 `V3.4-P1` Live Multi-Model Non-Saturated Showdown: `Standalone LLM` vs `+V3.1` vs `+V3.2` vs `+V3.3` (`24/24` Runs, `72/72` Live Candidates, `0` Skipped; Improved Calibration & Exposed Synthetic AST Shift)

Following Sequence A (live multi-model validation before further architecture changes) without modifying any shipped `V3.3` weights or production code, [eval_v33_live_llm_showdown.py](scripts/eval_v33_live_llm_showdown.py) evaluated **`Kimi K3.2 Flash`** and **`GLM-5.3-Flash`** across all `12` unseen 3-file repositories (`6` Python + `6` HTML/CSS/JS; `12/12` starters FAIL, `12/12` references PASS, `6/6` Edge CDP probes OK), completing **`24/24` paired runs and `72/72` live candidates (`30` pass / `42` fail, `0` skipped, `3709.8 s`)**. All world-model predictions ran strictly before oracle grading, and all `72` candidates are archived in [v33_live_showdown_candidates.jsonl](data/v33_live_showdown_candidates.jsonl) (`697.4 KiB`) for zero-API offline re-scoring in Directions 2 and 3.

1. **Protocol 3 · Discriminative power & calibration across `72` live candidates (positive and negative results reported honestly)**:

| Live Slice (`72` Candidates) | Metric | `V3.1` | `V3.2` | **`V3.3`** | `V3.3 no_ctx` |
|---|---|---:|---:|---:|---:|
| **Overall DOM mode (`n=72`: `30` pass / `42` fail)** | `ROC-AUC` / `Acc@0.5` | `0.6448` / `0.6111` | `0.6218` / `0.6111` | `0.5968` / **`0.6389`** | `0.4976` / `0.4306` |
| **Overall DOM mode** | `TPR@0.72` / `FPR@0.72` / `ECE` | `0.3095` / `0.0667` / `0.3694` | `0.3095` / `0.0667` / `0.3467` | **`0.3333`** / `0.0667` / **`0.3262`** | `0.0238` / `0.0000` / `0.5685` |
| **Overall code-only (`n=72`, no DOM)** | `ROC-AUC` / `Acc@0.5` | `0.5171` / `0.4306` | **`0.5591`** / `0.4444` | `0.5464` / **`0.5278`** | `0.4976` / `0.4306` |
| **Overall code-only** | `TPR@0.72` / `FPR@0.72` / `ECE` | `0.0238` / `0.0000` / `0.5693` | `0.0476` / `0.0000` / `0.4745` | **`0.0714`** / `0.0000` / **`0.4109`** | `0.0238` / `0.0000` / `0.5685` |
| **Python code-only (`n=36`: `21` pass / `15` fail)** | `ROC-AUC` / `Acc@0.5` / `ECE` | `0.4270` / `0.6111` / `0.3865` | **`0.4698`** / `0.6111` / `0.3418` | `0.3905` / **`0.6667`** / **`0.3003`** | `0.4302` / `0.6111` / `0.3826` |
| **HTML DOM mode (`n=36`: `9` pass / `27` fail)** | `ROC-AUC` / `TPR@0.72` / `FPR@0.72` | `0.6091` / `0.4444` / `0.2222` | `0.6091` / `0.4444` / `0.2222` | `0.6091` / `0.4444` / `0.2222` | — |
| **HTML code-only (`n=36`, no DOM)** | `ROC-AUC` / `Acc@0.5` / `ECE` | `0.3930` / `0.2500` / `0.7521` | **`0.5556`** / `0.2778` / `0.6240` | **`0.5556`** / **`0.3889`** / **`0.5215`** | `0.4136` / `0.2500` / `0.7544` |

2. **Protocol 2 · Candidate ranking (`24` paired runs, `k=3` / `k=2`)**:
   - `Best-of-3` (`n=24`): `1-shot = 0.4167`, `Mean Pass@1 = 0.4167`, `Oracle Pass@3 = 0.5833`, `static_rule = 0.5000`; `V3.1 DOM = 0.3750`, `V3.2 DOM = 0.4167`, `V3.3 DOM = 0.3750`; `V3.1 / V3.2 / V3.3 / V3.3 no_ctx` code-only all `0.3750`.
   - `Best-of-2` (`n=24`): `1-shot = 0.4167`, `Mean Pass@1 = 0.4167`, `Oracle Pass@2 = 0.5417`, `static_rule = 0.5000`; `V3.1 / V3.2 / V3.3` DOM all `0.3750`, `V3.3` code-only `0.3750`.
   - By model `Best-of-3`: `Kimi K3.2 Flash` (`n=12`) `1-shot = 0.5833`, `Oracle = 0.6667`, `V3.1 / V3.2 / V3.3 DOM = 0.5000`; `GLM-5.3-Flash` (`n=12`) `1-shot = 0.2500`, `Oracle = 0.5000`, `V3.2 DOM = 0.3333`, `V3.1 / V3.3 DOM = 0.2500`.
   - Note: unlike §1.7 (`n=19`, `5` GLM frontend runs missing, `Oracle = 0.7895`), this is a fresh full `24/24` harder live sample (`Oracle = 0.5833`).
3. **Protocol 1 · Pre-write gate (equal max-2 LLM budget, shared `c1`, `n=24`)**:
   - Standalone baseline: `first_write = 0.4167`, `final = 0.5000` (`12/24`), `broken_disk_writes = 26`, `verifier_runs = 38`.
   - **`+V3.3` default `ask_verify`**: `final = 0.5000` (`12/24`, zero false-positive blocks, `6` unflagged neural DOM alerts escalated to confirmation + post-write verify, `FP = 0`).
   - **`+V3.3` strict `deny` ablation**: `c1` confusion `TP=5 / FP=1 / TN=9 / FN=9` (identical across `V3.1`, `V3.2`, and `V3.3`), saving **`13.16%`** verifier runs (`38 -> 33`) and lowering `broken_disk_writes` from `26` to `22`; blind retry without oracle traceback yielded `final = 0.4583` (`11/24`).
4. **Key negative findings & direct motivation for `V3.4` Directions 2 and 3**:
   - **Verified context gain**: `V3.3` code-only outperforms `V3.3 no_ctx` overall (`AUC 0.5464 vs 0.4976`, `Acc@0.5 0.5278 vs 0.4306`, `ECE 0.4109 vs 0.5685`), and flagged the failing `GLM-5.3-Flash::V31_PY_DAG_PLANNER` `c1=0` at `0.688` (`V3.1=0.001`, `V3.2=0.003`, `V3.3 no_ctx=0.002`).
   - **Negative finding 1 (synthetic-to-live Python AST distribution shift)**: despite reaching `PY AUC = 0.8229` on offline synthetic greenfield repos, `V3.3` `PY code_only ROC-AUC` dropped from `0.4698` (`V3.2`) to **`0.3905`** on real `3,000–8,000`-char 3-file LLM patches. `ast_telemetry_summary` shows `21/21` passing Python candidates parsed cleanly, whereas `5/15` failing candidates triggered `safe_fallback` (bypassing `code_ast_head`), `3/15` hit `syntax_err`, and `7/15` parsed OK. Absolute AST counts overfit short single-file mutants instead of capturing `after - before` `Delta-AST`.
   - **Negative finding 2 (frozen DOM head & single L1 FP)**: `V3.1/V3.2/V3.3` share the same frozen DOM head (`HTML DOM AUC = 0.6091`), and `1` passing candidate triggered `css_clip`.
   - **Negative finding 3 (spec-free semantic ceiling)**: failures across `CRON_SCHED`, `EXPR_EVAL`, `PIVOT_GRID`, `TREE_CHECK`, `MODAL_WIZARD`, and `TIMELINE_ZOOM` stem from cross-file contract and state-machine logic not observable from diff-only telemetry without task specs/tests, directly motivating **Direction 2 (`Delta-AST` + JS/TS AST + multi-file corpus expansion)** and **Direction 3 (Spec/Contract-Aware context)**.
- **Reports & archive**: [v33_live_llm_showdown_report.json](docs/v30/v33_live_llm_showdown_report.json) · [v33_live_showdown_candidates.jsonl](data/v33_live_showdown_candidates.jsonl) (regression: Python `113/113 OK` / `32.242 s`, TS `10/10 PASS`).

### 1.6 `V3.3` Decoupled Python AST-24 Structural Adapter & Gated Semantic Context Adapter (`10/10` Promotion, `0.0` Drift, Live `tanh` Gate, Train-Only Nested Group-CV Auto-Calibration, Greenfield OOD `AUC 0.8464` / `PY 0.8229`, `H=3` All-Clean `50% -> 75%`)

Addressing the known `V3.2` limitation (frozen `125M` UniXcoder bottleneck on unseen Python single-character/operator flips with `FPR@0.72 = 0.5000`) plus the manual-review findings (partial-hunk AST collapse, dead clamp gradient, and calibration selection bias risk), `V3.3` was fully repaired and retrained on frozen `V3.1` weights (`data/code_jepa_v31_omni.pt`) with strictly zero OOD peeking (`max_abs_non_code_drift = 0.0`, `0` paid API calls):

1. **Falsification study & hardened pure-stdlib AST-24 telemetry**:
   - **Falsified hypothesis**: Top-2-Layer UniXcoder LoRA (`r=8`, layers 10–11 `q/v`) scored only **`OOF AUC = 0.4971`** on 4-fold Python train Group-CV (near random; discarded).
   - **AST-24 engineering fixes** ([spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)): added `_apply_unified_diff_to_source(current_code, diff_text)` (with `=== FILE: <name> ===` bundle-header stripping and `+-3`-line fuzzy context alignment); `extract_code_ast_telemetry(diff_text, current_code="")` strips GNU `diff -u` tab timestamps from `+++ ` headers, parses multi-file `.py` diffs independently, and avoids flagging unparseable partial hunks (`+new_start > 1`) without `current_code` as `SyntaxError` (falling back safely to `res_direct`). On all `110` greenfield Python rows, bundle reconstruction matches diff-only identically (`100` parsed OK / `10` real syntax errors). On a `60`-row `v28` partial Python hunk probe, `safe_fallback=27` rows hit **`FPR@0.72 = 0.0000`** (all `60` rows: `parsed_ok=27, syntax_err=8, safe_fallback=27`, `AUC = 0.9967`, `FPR@0.72 = 0.0667`, `TPR@0.72 = 0.9667`).
2. **Live smooth `tanh` gate, decoupled dual branch & strictly train-only nested Group-CV auto-calibration**:
   - **Architecture fixes** ([v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) / [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py)): replaced `clamp(0.0, 1.0)` (zero gradient at `0.0`) with smooth **`torch.tanh(self.code_ast_gate_strength)`** (exact `0.0` at init and gradient `1.0`); skipped `code_context_head` forward computation on pure-Python batches; updated `rollout()` to reuse `code_0` across `h >= 1` (matching `OmniWorldV3BeamPlanner.plan_beam`); hoisted `extract_code_ast_telemetry` import and plumbed `current_code` through both `/world-v3/predict` and `/world-v3/plan`.
   - **Zero-OOD-peeking auto-calibration** ([train_v33_ast_context_adapter.py](scripts/train_v33_ast_context_adapter.py)): removed the 1-repo validation holdout and manual negative weights in favor of a single universal `--target-oof-fpr 0.125` standard unweighted Platt sweep (`grid = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]`) on nested train-only Group-CV OOF logits:
     - `Stage A` (Python AST branch, `1,473` params, **8 train repos, `88` rows, 4-fold Group-CV**): `OOF AUC = 0.6771`, `Acc@0.5 = 0.6023`, `TPR@0.72 = 0.4062`, `FPR@0.72 = 0.1250`, `ECE = 0.2253`, fold gates `[0.788, 0.7489, 0.7895, 0.7959]`; auto-selected `nw=3.0` (`eff_T=1.0, eff_bias=0.7149`), final live **`gate_strength = 0.7575`**.
     - `Stage B` (FE/non-Python semantic branch, `306,929` params, **4 train repos, `44` rows, 4-fold LORO Group-CV**): `OOF AUC = 0.9375`, `Acc@0.5 = 0.8864`, `TPR@0.72 = 0.7812`, `FPR@0.72 = 0.0000`, `ECE = 0.1068`; auto-selected `nw=1.5` (`eff_T=1.0, eff_bias=0.9613`).
   - Updated `308,406` parameters total; promoted **`10/10` gates** (`run_id=c1754202acb9`) as [code_jepa_v33_omni.pt](data/code_jepa_v33_omni.pt) (`92.76 MiB`, peak train VRAM `592.2 MiB`, `73.6 s`).
3. **Domain-stratified greenfield OOD comparison (`4` unseen repos, `0` leakage)**:

| Greenfield OOD Slice | `V3.1` `ROC-AUC` | `V3.2` `ROC-AUC` / `FPR@0.72` | **`V3.3` `ROC-AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All (`n=44`: `32` fail / `12` pass)** | `0.5339` | `0.6953` / `0.2500` | **`0.8464` (`+31.25 pp` vs `V3.1`)** | **`0.7955`** | **`0.6562`** | **`0.1667` (`2/12`)** | **`0.1202`** |
| **Python Backend (`n=22`: `16` fail / `6` pass)** | `0.5625` | `0.6771` / `0.5000` | **`0.8229` (`+26.04 pp` vs `V3.1`)** | `0.6818` | **`0.6250`** | **`0.1667` (`1/6`)** | `0.1926` |
| **Frontend HTML/CSS/JS (`n=22`: `16` fail / `6` pass)** | `0.4583` | `0.9167` / `0.0000` | **`0.9271` (`+46.88 pp` vs `V3.1`)** | **`0.9091` (`20/22`)** | **`0.6875` (`11/16`)** | **`0.1667` (`1/6`)** | **`0.1378`** |
| **No-context gate check (`code=None`)** | `0.5391` | `0.5391` / `0.0000` | `0.5391` (bit-identical) | `0.2727` | `0.0000` | `0.0000` | `0.7046` |

4. **`H=2/3/4` long-horizon planning benchmark** ([v33_long_horizon_planning_report.json](docs/v30/v33_long_horizon_planning_report.json)):
   - Quad-modal unseen apps (`6` apps): `V3.1 / V3.2 / V3.3` all hold **`6/6` (`100%`) safe plans** at `H=2 / 3 / 4`; `V3.3` `p95` latencies are `20.19 ms / 17.13 ms / 24.37 ms`.
   - Greenfield OOD sequential `H=3` planning (`4` unseen repos): `V3.1` `0/4` (`0.5833` clean steps) → `V3.2` `2/4` (`0.7500`) → **`V3.3` `3/4` (`75.0%`), `0.9167` (`11/12`) mean clean-step fraction, `p95 = 57.51 ms`** (`3/3` clean on `GF_FE_OOD_AUDIT_LOG`, `GF_FE_OOD_MD_PREVIEW`, and `GF_PY_OOD_JSONPATH`; `2/3` on `GF_PY_OOD_MERKLE`).
5. **Full regression, 22-arm matrix, external audit, and MCP smoke (zero regression)**:
   - **22-arm unified matrix** ([multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)): `v33_omni_l1` ties #1 with `v32_omni_l1` and `v31_omni_l1` (**`Macro-4 = 0.9007`, `Macro-6 = 0.9315`**; `S1=0.9120`, `S2=0.8333`, `S3=0.8917`, `S4=0.9657`, `S5=0.9864`, `S6=6/6`).
   - **External audit** ([v33_external_audit.json](docs/v30/v33_external_audit.json)): **`9/9` F1–F4 ALL `true`**, `code_head_no_dom_auc = 0.9227`, `more_itertools = 0.8750`, `r_eff_raw = 14.35`, `peak_vram_mib = 685.0`.
   - **Loop A–D & `m30_3`** ([v33_llm_decision_loop_report.json](docs/v30/v33_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)): active checkpoint `v3.3_ast_ctx_cal`; `Loop A` (`43` live CI pairs) `Pass@1 = 0.8372`, `AUC = 0.8605`, `Acc@0.5 = 0.7093`, `Prec(deny) = 0.8148`, `22.21%` full-CI saved (`17.61%` targeted, `p95 = 58.94 ms`); `Loop B` (`104` OOD edits) `AUC = 0.9675`, `TPR = 0.8947`, `FPR = 0.0213`, `90.38%` renders avoided (`p95 = 54.09 ms`); `Loop C` `6/6` (`p95 = 83.68 ms`); `Loop D` `ok: true`; `m30_3` `suite4_http_smoke_test.ok = true`.
   - **Unit tests & live MCP smoke**: Python **`113/113 OK`** (`43.524 s`, covering tab-timestamped `+++`, partial-hunk fallback, `current_code` patching + bundle-header stripping, multi-file `.py` parsing, smooth `tanh` gradient at `0.0`, `rollout()` context reuse, and explicit `--ckpt` tag mapping), TS plugin **`10/10 PASS`**; live CUDA `stdio` MCP smoke [v33_mcp_smoke_report.json](docs/v30/v33_mcp_smoke_report.json) **`ok: true`** (`17.07 s`, `v3.3_ast_ctx_cal`).
- **Reports**: [v33_ast_context_adapter_report.json](docs/v30/v33_ast_context_adapter_report.json) · [v33_long_horizon_planning_report.json](docs/v30/v33_long_horizon_planning_report.json) · [v33_external_audit.json](docs/v30/v33_external_audit.json) · [v33_llm_decision_loop_report.json](docs/v30/v33_llm_decision_loop_report.json) · [v33_mcp_smoke_report.json](docs/v30/v33_mcp_smoke_report.json).

### 1.7 `V3.2` Gated Context-Aware Code-Adapter, 16-Repo Executable Greenfield Corpus, and `H=2/3/4` Long-Horizon Planning (`9/9` Promotion, `0.0` Drift, Frontend Greenfield OOD `AUC 0.9167`, `H=3` All-Clean `0% -> 50%`)

Continual upgrade on top of frozen `V3.1` weights (`data/code_jepa_v31_omni.pt`) with `100%` of non-context parameters frozen (`max_abs_non_code_drift = 0.0`) and `0` paid API calls:

1. **Zero-interference gated context architecture & cross-domain alignment**: Added `enable_code_context_adapter` in [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) (zero-init `code_context_head: 2328 -> 128 -> 32 -> 1`, `code_context_log_temp`, `code_context_logit_bias`) over explicit hybrid-pooled contrast `[ctx_feat, act_feat, act_feat - ctx_feat, topo_24]`, strictly gated on `code is not None` and `has_ctx = max(|act_feat - ctx_feat|) > 1e-4` (also fixing `OmniWorldV3BeamPlanner.plan_beam` to forward `code_0`). Calls with `code=None` or `code=act_code` remain bit-identical to `V3.1`. [train_v32_context_code_adapter.py](scripts/train_v32_context_code_adapter.py) updates only `306,931` parameters (`306,929` head + `2` calibration) across 4-way stratified greenfield batches, deterministic pre-edit contexts from `v28_train_diffs` and `oss_fe_fit`, and cross-domain clean/bug mean alignment (`w_align=0.10`), fitting context-only OOF Platt calibration on unseen internal validation groups (`v28_val=88`, `fe_val_bal=22`, `gf_val_bal=12`; `eff_T=1.0, eff_bias=0.3917, cal_neg_weight=1.8`). Promoted **`9/9` gates** (`run_id=f6f1e9f5022b`) as [code_jepa_v32_omni.pt](data/code_jepa_v32_omni.pt) (`92.75 MiB`).
2. **16-repo executable greenfield corpus (`0%` overlap)**: [build_v32_greenfield_corpus.py](scripts/build_v32_greenfield_corpus.py) verified `16/16` brand-new repos via real execution (`10` Python stdlib: `8 train / 2 ood`; `6` HTML/CSS/JS via headless Edge CDP: `4 train / 2 ood`), producing [v32_greenfield_exec_corpus.jsonl](data/v32_greenfield_exec_corpus.jsonl) (`176` rows: `pass=48`, `fail=128`, `train=132`, `ood=44`, including `cf5_compound` and `cf6_partial` variants).
3. **Domain-stratified greenfield OOD results & known limitation**:

| Greenfield OOD Slice (`4` Unseen Repos, `0` Leakage) | `V3.1` Baseline `ROC-AUC` | `V3.2` `ROC-AUC` | `Acc@0.5` | `TPR@0.72` | `FPR@0.72` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|
| **All (`n=44`: `32` fail / `12` pass)** | `0.5339` | **`0.6953` (`+16.14 pp`)** | `0.2955 -> 0.7045` | `0.0000 -> 0.3750` | `0.0000 -> 0.2500` | `0.6818 -> 0.2113` |
| **Frontend HTML/CSS/JS (`n=22`)** | `0.4583` | **`0.9167` (`+45.84 pp`)** | `0.6818` | `0.1250` | **`0.0000` (`0/6`)** | `0.2867` |
| **Python Backend (`n=22`)** | `0.5625` | **`0.6771` (`+11.46 pp`)** | `0.7273` | `0.6250` | **`0.5000` (`3/6`)** | `0.1685` |
| **No-context gate check (`code=None`)** | `0.5391` | `0.5391` (bit-identical) | `0.2727` | `0.0000` | `0.0000` | `0.7046` |

   - **Known limitation (for `V3.3`)**: Frozen `125M` UniXcoder representations remain bottlenecked on single-character/operator flips inside unseen 30–50-line Python algorithmic diffs (`PY` AUC improved `+11.46 pp`, but `FPR@0.72` remains `0.5000`, `3/6` clean implementations flagged high-risk). Multi-file frontend greenfield features reach `0.9167` AUC with `0.0000` FPR.
4. **`H=2/3/4` long-horizon planning benchmark** ([eval_v32_long_horizon_planning.py](scripts/eval_v32_long_horizon_planning.py) / [v32_long_horizon_planning_report.json](docs/v30/v32_long_horizon_planning_report.json)):
   - Quad-modal unseen apps (`6` apps): both `V3.1` and `V3.2` hold **`6/6` (`100%`) safe plans** at `H=2 / 3 / 4`; `V3.2` `p95` latencies are `14.26 ms / 17.24 ms / 17.16 ms`.
   - Greenfield OOD sequential `H=3` planning (`4` unseen repos with compound/partial bug distractors): `V3.1` scored `0/4` (`0.0%`) all-3-clean with `0.5833` mean clean-step fraction; **`V3.2` reached `2/4` (`50.0%`) all-3-clean and `0.7500` (`+16.67 pp`) mean clean-step fraction at `p95 = 36.41 ms`** (`3/3` clean on `GF_FE_OOD_AUDIT_LOG` and `GF_PY_OOD_JSONPATH`).
5. **Full regression, 20-arm matrix, external audit, and MCP smoke (bit-identical parity)**:
   - **20-arm unified matrix** ([multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)): added `v32_omni` / `v32_omni_l1`; `v32_omni_l1` ties #1 with `v31_omni_l1` (**`Macro-4 = 0.9007`, `Macro-6 = 0.9315`**; `S1=0.9120`, `S2=0.8333`, `S3=0.8917`, `S4=0.9657`, `S5=0.9864`, `S6=6/6`).
   - **External audit** ([v32_external_audit.json](docs/v30/v32_external_audit.json)): **`9/9` F1–F4 ALL `true`**, `code_head_no_dom_auc = 0.9227`, `more_itertools = 0.8750`, `r_eff_raw = 14.35`, `peak_vram_mib = 685.0`.
   - **Loop A–D & `m30_3`** ([v32_llm_decision_loop_report.json](docs/v30/v32_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)): active checkpoint `v3.2_ctx_greenfield_cal`; `Loop A` (`43` live CI pairs) `Pass@1 = 0.8372`, `AUC = 0.8605`, `Acc@0.5 = 0.7093`, `Prec(deny) = 0.8148`, `22.22%` full-CI saved (`p95 = 34.58 ms`); `Loop B` (`104` OOD edits) `AUC = 0.9675`, `TPR = 0.8947`, `FPR = 0.0213`, `90.38%` renders avoided (`p95 = 33.38 ms`); `Loop C` `6/6` (`p95 = 42.17 ms`); `Loop D` `ok: true`; `m30_3` `suite4_http_smoke_test.ok = true`.
   - **Unit tests & live MCP smoke**: Python **`111/111 OK`** (`35.797 s`), TS plugin **`10/10 PASS`**; live CUDA `stdio` MCP smoke [v32_mcp_smoke_report.json](docs/v30/v32_mcp_smoke_report.json) **`ok: true`** (`8.93 s`, `v3.2_ctx_greenfield_cal`).

### 1.8 `V3.1.0` Zero-Dependency `stdio` MCP Server, One-Command Quickstart / Smoke CLI, and Integration Docs (`110/110` Tests, Live CUDA `7.97 s` Smoke PASS)

Packaged the `V3.1` world model (`data/code_jepa_v31_omni.pt`, `9/9` External Audit, `Macro-6 0.9315`, live Best-of-3 `+21.05 pp` / frontend `+28.57 pp`) into a **zero-dependency pure-stdlib MCP JSON-RPC 2.0 `stdio` server** compatible with Antigravity, Claude Code, Cursor, Codex, and other MCP coding agents:

1. **Zero-dependency MCP server & CLI entrypoint**: [mcp_server.py](packages/world-model/src/jepa_world_model/mcp_server.py) and [code_jepa_mcp_server.py](scripts/code_jepa_mcp_server.py) support both external Guard HTTP proxy mode and single-command `--in-process` embedded mode, mirroring `v3_decision.ts` production semantics (`dom_neural_only_policy="ask_verify"`, `block_threshold=0.72`, `ask_threshold=0.55`, `ood_epi_threshold=3.0`) with optional `Bearer` auth across 4 tools: `jepa_health`, `jepa_predict_write`, `jepa_rank_patches`, and `jepa_plan_sequence`.
2. **One-command quickstart & smoke CLI**: [code_jepa_quickstart.py](scripts/code_jepa_quickstart.py) provides `--smoke`, `--serve`, and `--print-mcp-config`; also resolved a checkpoint-labeling bug where passing the default `data/code_jepa_v31_omni.pt` path reported its stem instead of `"v3.1_code_cal_noisy_or"`.
3. **Verification & documentation**:
   - Added [test_mcp_server.py](packages/world-model/tests/test_mcp_server.py) (JSON-RPC lifecycle/error codes, `ask_verify` vs `deny`, `Bearer` auth, all 4 tools, and subprocess `stdio` round-trip); Python unit tests **`110/110 OK`** (`34.65 s`), TS plugin tests **`10/10 PASS`**.
   - Live RTX 4060 `stdio` MCP smoke report [v31_mcp_smoke_report.json](docs/v30/v31_mcp_smoke_report.json) (**`ok: true`, `7.97 s`, `cuda`, `v3.1_code_cal_noisy_or`**): `empty_noop=allow (is_noop=true)`, `clean_html=allow (0.0)`, `bad_css_clip=deny (0.9997, ['css_clip'])`, `jepa_rank_patches` selected `clean_type_guard` and rejected `broken_silent_except`, and `jepa_plan_sequence` approved `['clean_add_badge', 'clean_ui_border']` (`max_risk=0.1584`).
   - Full architecture diagram, client JSON configs, and `v3.1.0` notes are documented in [V31_MCP_AND_QUICKSTART.md](docs/v30/V31_MCP_AND_QUICKSTART.md).

### 1.9 `V3.1` Live Multi-Model Non-Saturated Showdown: Standalone LLMs vs `+V3.0g` vs `+V3.1` (DOM & Code-Only, `Best-of-3 +21.05 pp`, Frontend `+28.57 pp`)

Constructed **12 brand-new unseen 3-file repositories** (6 pure-stdlib Python backend + 6 interactive HTML/CSS/JS frontend apps, strict `0%` overlap with training corpora, `S1–S6`, and prior tasks; [v31_live_showdown_tasks.py](scripts/v31_live_showdown_tasks.py) verified `12/12` starters FAIL, `12/12` references PASS, and `6/6` Edge CDP `dom_0` probes OK). [eval_v31_live_llm_showdown.py](scripts/eval_v31_live_llm_showdown.py) ran live head-to-head scoring across **`Kimi K3.2 Flash`** and **`GLM-5.3-Flash`** (`24` planned runs × `3` candidates; `GLM-5.3-Flash` timed out on 3/3 retries at run `20/24` and two independent `25s / 15s` pings, so all denominators strictly reflect the **`19` completed runs / `57` live scored candidates**: `12/12` Python + `7/12` Frontend). Every world-model prediction ran strictly before oracle grading.

| Protocol 2 · Candidate Ranking (`19` Live Runs, `k=3`) | Overall (`n=19`) | Python (`n=12`) | Frontend (`n=7`) | `Kimi K3.2 Flash` (`n=12`) | `GLM-5.3-Flash` (`n=7`) |
|---|---:|---:|---:|---:|---:|
| **Standalone 1-shot (`c1`)** | `0.4737` | `0.6667` | `0.1429` | `0.5833` | `0.2857` |
| **Standalone Mean Pass@1** | `0.5263` | `0.6944` | `0.2381` | `0.5833` | `0.4286` |
| **Static Rules Best-of-3** | `0.5789` | `0.8333` | `0.1429` | `0.5833` | `0.5714` |
| **`+V3.0g` Code-Only Best-of-3 (No DOM)** | `0.6316` | `0.8333` | `0.2857` | `0.5833` | `0.7143` |
| **`+V3.0g` DOM Best-of-3** | `0.6842` | `0.8333` | `0.4286` | `0.6667` | `0.7143` |
| **`+V3.1` Code-Only Best-of-3 (No DOM)** | **`0.6842` (`+21.05 pp`)** | **`0.8333`** | **`0.4286` (`+28.57 pp`)** | **`0.6667`** | **`0.7143`** |
| **`+V3.1` DOM Best-of-3** | **`0.6842` (`+21.05 pp`)** | **`0.8333`** | **`0.4286` (`+28.57 pp`)** | **`0.6667`** | **`0.7143`** |
| **Oracle Pass@3 Ceiling** | `0.7895` | `0.9167` | `0.5714` | `0.7500` | `0.8571` |

- **Protocol 2 · Best-of-2 (`n=19`)**: 1-shot `0.4737` / Mean Pass@1 `0.5263` / `V3.0g` Code-Only `0.5263` / **`V3.1` Code-Only `0.5789`** / **`V3.1` DOM `0.5789`** / Oracle `0.6316`.
- **Protocol 1 · Pre-write gate (equal max-2 LLM budget, shared `c1`, `n=19`)**:
  - Standalone baseline: `first_write 0.4737` / `final 0.7895` (`15/19`), `broken_disk_writes = 14`, `verifier_runs = 29`.
  - **`+V3.1` default `ask_verify`**: `final 0.7895` (`15/19`, zero false-positive blocks; `FP = 0`, `3` unflagged neural DOM alerts escalated to `ask_verify`), `verifier_runs = 29`.
  - **`+V3.1` strict `deny` ablation**: `c1` confusion `TP=3 / FP=0 / TN=9 / FN=7`, `first_write` lifted `0.4737 -> 0.5263`, verifier runs saved **`10.34%`** (`29 -> 26`), `broken_disk_writes` `14 -> 12`; blind retry without oracle traceback yielded `final 0.7368` (`14/19`).
- **Protocol 3 · Discriminative power across `57` live candidates (`30` pass / `27` fail)**:
  - **Zero L1 false positives**: passing-candidate L1 flags **`0/30`**; overall `FPR@0.72 = 1/30 = 3.33%`, catching `9/27` failing candidates at `deny` (`+2` at `ask`).
  - **Code-only frontend upgrade (no DOM probe)**: HTML `code-only` ROC-AUC improved from `0.3625` (`V3.0g`) to **`0.5500` (`V3.1`, `+18.75 pp`)**, matching DOM-mode Best-of-3 (`0.4286`).
  - **DOM-probed mode**: overall ROC-AUC `0.7722` (`V3.0g 0.7735`), HTML DOM ROC-AUC **`0.7375`** (`TPR@0.72 = 0.5625`, `FPR@0.72 = 0.2000`).
- **Honest limitations & implication for `V3.2`**:
  1. **Single-candidate recall gap on large greenfield feature additions**: on 80–200-line feature diffs, `V3.1` Python `TPR@0.72 = 0.0000` (`mean_risk_fail = 0.0894`, `AUC = 0.6473`) and HTML code-only `TPR@0.72 = 0.0000` (`mean_risk_fail = 0.0323`). `V3.1` delivers strong **Best-of-N relative ranking** and **DOM-probed gating**, whereas single-candidate greenfield logic-bug detection remains the primary gap for `V3.2`.
  2. **Upstream outage gap**: `5` `GLM-5.3-Flash` frontend tasks (`PIVOT_GRID`, `TREE_CHECK`, `MODAL_WIZARD`, `TIMELINE_ZOOM`, `CMD_PALETTE`) were skipped after persistent upstream timeouts and are recorded explicitly under `skipped_upstream_outage_runs`.
- **Report & scripts**: [v31_live_llm_showdown_report.json](docs/v30/v31_live_llm_showdown_report.json) · [v31_live_showdown_tasks.py](scripts/v31_live_showdown_tasks.py) · [eval_v31_live_llm_showdown.py](scripts/eval_v31_live_llm_showdown.py) (regression: Python `106/106 OK`, TS `10/10 PASS`).

### 1.10 `V3.1` Probabilistic Noisy-OR Orthogonal L1 Fusion & Surgical Code-Adapter Calibration (`9/9` External Audit, `Macro-4 0.9007`, `Macro-6 0.9315`, `code-only OSS AUC 0.9227`)

Two strictly zero-leakage upgrades on top of frozen `V3.0g` weights (`data/code_jepa_v30e_omni.pt`), with `0` paid API calls:

1. **Probabilistic Noisy-OR orthogonal L1 fusion**: upgraded `score_with_orthogonal_l1` in [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py), [eval_v30_external_audit.py](scripts/eval_v30_external_audit.py), and [eval_multiversion_unified_matrix.py](scripts/eval_multiversion_unified_matrix.py) from `max(nr, 0.55*nr + 0.45*l1_pen)` to `1.0 - (1.0 - nr) * (1.0 - l1_pen)` (`hard_block` remains `1.0`), eliminating L1 signal masking whenever `nr >= l1_pen`. All 16 legacy arms remain intact alongside `v31_omni` / `v31_omni_l1` (18-arm matrix).
2. **Surgical Code-Adapter continual training & `code=None` balanced Platt calibration**: [train_v31_code_adapter.py](scripts/train_v31_code_adapter.py) unfreezes only `code_direct_pool` + `code_direct_head` (`504,882` params, `max_abs_non_code_drift = 0.0`) with `L2-SP` anchoring (`weight_decay=0.0`, `l2_sp=2e-4`), frozen-`V3.0e` train-only logit distillation (`w_distill=0.60` across `c_tr`, `omni_tr_pairs`, `v28_tr_pairs`), and train-split OSS frontend diffs (`oss_tr` 128 + `v30e_clean_feature_dom_corpus` 96 + `quad_tr` 130, code-only `dom=None`, strictly `0%` overlap with `S1–S6` and the 10 showdown repos). Post-hoc Platt calibration is fit strictly on `code=None` logits over train-split `c_tr` + `v28_tr` + class-balanced `oss_fe` (`T=1.0, bias=-0.2699`, `min_temp=1.0`), passing **`8/8` promotion gates** (`run_id=26e863443918`) and atomically publishing [code_jepa_v31_omni.pt](data/code_jepa_v31_omni.pt) (`91.57 MiB`).

| Zero-Leakage Benchmark (RTX 4060, Offline, `0` Paid APIs) | `V3.0e` / `V3.0g` | **`V3.1` (Noisy-OR + Code-Adapter)** | Delta |
|---|---:|---:|---:|
| **Direct External Audit `F1–F4` Gates** | `8/9` | **`9/9` (First All-Pass)** | `+1` |
| **18-Arm Matrix · `Macro-4` (Neural / `+L1`)** | `0.8676` / `0.8746` | **`0.8739` / `0.9007` (First ≥ `0.90`)** | **`+2.61 pp`** |
| **18-Arm Matrix · `Macro-6` (Neural / `+L1`)** | `0.9095` / `0.9142` | **`0.9136` / `0.9315` (All-Time High)** | **`+1.73 pp`** |
| **`S1` 11-Repo Sealed Multi-Hunk (`acc` / `AUC`)** | `0.9120` / `0.9305` | **`0.9120` / `0.9312`** (`long 0.9372`) | `long +0.53 pp` |
| **`S2` M4-C2 24 Subtle Pairs (Neural / `+L1`)** | `0.7917` / `0.8125` | **`0.7917` / `0.8333`** (`AUC 0.7292 / 0.7517`) | **`+2.08 pp`** |
| **`S3` M1 CF-120 (Neural / `+L1`)** | `0.8000` / `0.8083` | **`0.8250` / `0.8917`** (`CF-1..4+L1 1.00`) | **`+8.34 pp`** |
| **`S4` 13 Unseen OSS Apps (`dom_head` / `code-only`)** | `0.9709` / `0.6077` | **`0.9709` / `0.9227`** (matrix `+L1 0.9657`) | **`+31.50 pp`** |
| **`S5` Quad `H=1` / `S6` `H=2` Planning** | `0.9864` / `6/6` | **`0.9864` / `6/6`** (`ECE 0.0123`, `r_eff 14.35`) | Zero forgetting |
| **`more_itertools` 16 Exec Pairs (External Audit)** | `0.8125` | **`0.8750`** (`AUC 0.8672`) | **`+6.25 pp`** |
| **Loop A (`42` Real Exec Python Pairs)** | `Pass@1 0.8333` / `AUC 0.8583` / `Acc@0.5 0.7143` | **`Pass@1 0.8333` / `AUC 0.8611` / `Acc@0.5 0.7143`** | `Prec(deny) 0.8148`, CI saved **`+21.96%`**, targeted **`+12.59%`**, `p95 39.44 ms` |
| **Loop B (`104` Real OSS DOM Rows)** | `AUC 0.9686` / `TPR 0.8772` / `FPR 0.0213` | **`AUC 0.9675` / `TPR 0.8947` / `FPR 0.0213`** | `Prec 0.9808` (`51 TP / 1 FP`), renders avoided **`90.38%`**, `p95 34.96 ms` |
| **Loop C / Loop D (Live Node Plugin E2E)** | `6/6` / `ok: true` | **`6/6` (`p95 50.34 ms`) / `ok: true`** | `clean_html=allow (0.0001)`, `bad_html=deny (0.9954)`, `plan_approved=true` |
| **Python / TS Unit Tests & VRAM** | `106/106` / `10/10` | **`106/106 OK` / `10/10 PASS`** | Audit peak `683.6 MiB`, train peak `702.2 MiB` |

- **Known limitations & calibration tradeoffs**:
  1. **Conservatism on bare 1-line `return`-expression mutations**: on `clean_float_cast` (`return a / b -> return float(a) / float(b)` without added guards), `V3.0e` already scored `0.6914–0.7347` and `V3.1` scored `0.9180`. However, the pairwise logit margin between `broken_silent_except` and `clean_float_cast` widened from `+2.47` (`V3.0e`) to `+3.43` (`V3.1`); [live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs) verifies `clean_type_guard` selection while separately asserting `rank_pair_top1="clean_float_cast"`. Defensive Python edits (`clean_guard_none`: `0.0007`, `clean_type_hint`: `0.1148`, `clean_docstring`: `0.0004`) stay low risk.
  2. **Large-scale unseen calibration check (`code=None` live mode, `8,261` patches)**: `S1` sealed 500 patches `AUC 0.9269` (`V3.0e 0.9264`), `Acc@0.5 0.8540` (`0.8480`), `TPR@0.72 0.7720` (`0.7680`); `c_ood` 7,761 patches `AUC 0.8273` (`0.8268`), `Acc@0.5 0.8476` (`0.8467`), `FPR@0.72 0.0179` (matched).
  3. **Rejected intermediate runs**: an initial unbalanced `code=ht` Platt fit skewed `bias_code` to `-0.5397`, dropping `Loop A Acc@0.5` to `0.6860`; overly strong L2-SP (`l2_sp=2e-3`) dropped `S2+L1` to `0.7917` (`7/8`, not promoted); `l2_sp=5e-4` reached `Macro-6 0.9343` / `S3+L1 0.9167` but dipped `S1` to `0.9040` (`7/8`, not promoted). The promoted `l2_sp=2e-4` run is the sole configuration passing both `8/8` promotion gates and `Loop A Acc@0.5 >= 0.70`.
  4. **Remaining gaps**: `CF-5` (`0.75`) and `CF-6` (`0.60`) remain the weakest counterfactual buckets, and `Loop A` single-patch `TPR(deny)` is `0.5238`, with misses concentrated on subtle semantic/boundary changes lacking static contract violations.
- **Reports**: [v31_code_adapter_report.json](docs/v30/v31_code_adapter_report.json) · [v31_external_audit.json](docs/v30/v31_external_audit.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json) (`36.3 s`) · [v31_llm_decision_loop_report.json](docs/v30/v31_llm_decision_loop_report.json) (`338.7 s`).

### 1.11 `V3.0g` Production Hardening: Default `ask_verify`, Empty-Diff No-Op Guard, and Isolated Single-Line `<style>` Strip Fix (`M4-C 21/21`, `Macro-6 0.9142`)

Applied 3 zero-retraining production hardening changes motivated directly by §1.11:

1. **Default plugin `domNeuralOnlyPolicy` switched to `'ask_verify'`**: [v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts) and [index.ts](packages/dsh-jepa-plugin/src/index.ts) now default to `'ask_verify'` (explicit `'deny'` remains supported), routing unflagged non-`hard_block` neural DOM alerts to confirmation + post-write verification while keeping L1-flagged and `hard_block` alerts strictly `'deny'`.
2. **Server empty/no-op diff guard**: [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) short-circuits `world_v3_predict` when `not txt` and `ev_mod != "terminal"`, returning `decision="allow"`, `combined_risk=0.0`, `is_noop=True` instead of feeding `"empty"` into the DOM/code heads (terminal telemetry calls with `diff=""` still run through the Terminal-Adapter).
3. **Single-line `<style>` strip check isolated strictly to L1**: added a `_CSS_PROP_RE.findall` check gated on `n_add > 0` inside `ct[7]` in [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) while keeping `topo_24` in [spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) bit-for-bit frozen (modifying `topo[22]` directly had shifted frozen neural inputs on legacy no-newline `S2` diffs, dropping `v30e_omni_l1` `Macro-6` from `0.9142` to `0.8968`; isolating to L1 preserves zero drift and reaches `21/21` L1 recall).

| Verification Suite (RTX 4060, Offline Zero-Leakage, `0` Paid APIs) | `V3.0f` (Before) | **`V3.0g` (After)** | Notes |
|---|---:|---:|---|
| **Python Unit Tests / TS Plugin Tests** | `106/106` / `10/10` | **`106/106 OK` / `10/10 PASS`** | Covers empty-diff no-op, `style_strip`, and default `ask_verify` |
| **`M4-C` 24 Subtle Pairs L1 Audit (Good FP / Hits)** | `0/24` / `19/21` | **`0/24` / `21/21` (`100%`)** | Single-line `<style>` strips (`S_UI_03` / `S_UI_08`) closed |
| **16-Arm Unified Matrix · `v30e_omni_l1` Macro-4 / Macro-6** | `0.8746` / `0.9142` | **`0.8746` / `0.9142`** | `S1=0.9120`, `S2=0.8125`, `S3=0.8083`, `S4=0.9658`, `S5=0.9864`, `S6=6/6` |
| **Direct External Audit `F1–F4`** | `8/9` | **`8/9`** | `dom_head=0.9709` (`+L1 0.9716`), `m4c2=0.7917/0.8125`, `r_eff=14.35`, `683.6 MiB` |
| **Loop A (`42` Real Exec Python Pairs)** | `0.8140` (`43` pairs) | **`Pass@1 0.8333` / `AUC 0.8583`** | Full CI saved **`+21.99%`** / targeted **`+10.43%`** / `p95=39.16 ms` |
| **Loop B (`104` Real OSS DOM Rows)** | `0.9686` / `0.9804` | **`AUC 0.9686` / `FPR 0.0213` / Prec `0.9804`** | Renders avoided `89.42%`, `p95=35.62 ms` |
| **Loop C / Loop D** | `6/6` / `ok: true` | **`6/6` (`p95 43.47 ms`) / `ok: true`** | `bad_html=deny`, `clean_html=allow` |

- **Reports**: [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json) (`37.8 s`, `737.1 MiB`) · [v30g_external_audit.json](docs/v30/v30g_external_audit.json) · [v30g_llm_decision_loop_report.json](docs/v30/v30g_llm_decision_loop_report.json) (`318.5 s`).

### 1.12 `V3.0f` L1 Static Contract Gate Precision Governance & Non-Saturated 2-Model Live Showdown (L1 FPs Eliminated, `ask_verify` Validated, `Best-of-2 +10.0 pp`)

Fixed the 5 overly broad L1 static contract rules uncovered in §1.12 (inference-only, zero neural weight retraining; [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) + positive/negative unit tests in [test_v27_m3.py](packages/world-model/tests/test_v27_m3.py)): **(1)** `signature_break` scoped by `(file_path, fn_name)`; **(2)** `silent_except` requires an adjacent `except ...: pass/...` block or JS empty `catch(){}`; **(3)** `silent_fallback` fires only inside an `except` block or when `raise` is removed in the same diff; **(4)** `css_clip` requires `overflow(-y)?: hidden/clip` paired within the same CSS rule block with tight height (`<=220px` or `0`) or `!important`; **(5)** `destructive_op` retains unconditional catastrophic ops (`TRUNCATE/DROP TABLE/DATABASE`, `rm -rf`, `shutil.rmtree`, `db|conn|table|localStorage|sessionStorage|indexedDB|cookies.clear()`), while plain `.clear()`/`.drop()` fires only when replacing a targeted deletion/update in the same hunk.

- **Offline zero-leakage regression verification (`0` paid APIs, zero recall loss)**:
  - Python unit tests **`106/106 OK`** (`30.95 s`), TS plugin tests **`10/10 PASS`**; 24 `M4-C` subtle pairs: **`good_fps = 0/24`**, L1 category recall **`19/21`** (`signature_break 3/3`, `silent_except 3/3`, `silent_fallback 2/2`, `destructive_op 3/3`, `css_clip 3/3`, `event_dropped 5/5`; 2 misses are pre-existing `topo[22]` single-line HTML `style_strip`).
  - 16-arm unified matrix ([multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json), `33.9 s`, `737.1 MiB`): `v30e_omni_l1` preserved **`Macro-4 0.8746` / `Macro-6 0.9142`** (`S1=0.9120`, `S2=0.8125`, `S3=0.8083`, `S4=0.9658`, `S5=0.9864`, `S6=6/6`).
  - Direct external audit ([v30f_external_audit.json](docs/v30/v30f_external_audit.json)): **`8/9` F1–F4 PASS** (`real_oss_ood_13apps_dom = 0.9709` / `+L1 0.9716`, `r_eff = 14.35`, `683.6 MiB`); sole miss remains `F1_no_neg_transfer_m1_l1_vs_0.9000` (`0.8083`).
  - Closed-loop A–D ([v30f_llm_decision_loop_report.json](docs/v30/v30f_llm_decision_loop_report.json), `307.7 s`): Loop A (`43` real executable Python pairs) **`Pass@1 0.8140` / `AUC 0.8561` / full CI saved `+20.67%` / targeted `+11.10%` / `p95 = 35.80 ms`** (`0` L1 FPs among `6` single-patch FPs); Loop B **`AUC 0.9686` / `FPR(deny) 0.0213` / Precision `0.9804` / renders avoided `89.42%` / `p95 = 34.88 ms`**; Loop C **`6/6` (`p95 = 47.68 ms`)**; Loop D **`ok: true`**.
- **Non-saturated multi-file live showdown (`10` repos × `2` models = `20` paired runs / `40` candidates, `2196.6 s`)**: reused the `10` unseen multi-file repos from §1.12 ([eval_v30f_nonsaturated_showdown.py](scripts/eval_v30f_nonsaturated_showdown.py) · [v30f_nonsaturated_showdown_report.json](docs/v30/v30f_nonsaturated_showdown_report.json)) with **`Kimi K3.2 Flash`** (`max_tokens=10000`) and **`Hy4.1 Flash`** (`max_tokens=14000`). Note: `MiniMax-M3.1-Flash` was replaced after emitting `38.9k` chars of `reasoning_content` (`empty_length`, `232 s/call`) on `MF_PY_LEDGER_MULTI`; `Doubao-Seed-Code`/`Doubao-Seed-2.1-Turbo` returned HTTP `429`; `hy4` timed out (`>25 s`). Gate queries executed strictly before oracle grading:

| Protocol & Metric (`20` Runs / Model / Policy) | Arm A · Standalone LLM | Arm B · `+V3.0e/V3.0f` (`deny`) | Arm B · `ask_verify` (Sim) |
|---|---:|---:|---:|
| **Overall (`20` runs) · `c1` Pass / Final Pass** | `15/20` / **`16/20` (`0.80`)** | `15/20` / `14/20` (`0.70`) | `15/20` / **`16/20` (`0.80`)** |
| **Overall · Verifier Runs / Broken Writes / API / Tokens** | `25` / `9` / `25` / `227,262` | `24` (`-4.0%`) / `10` / `28` / `270,250` | `25` / `9` / **`25` / `227,262`** |
| **Overall · `c1` Confusion (`TP / FP / TN / FN`)** | — | **`1 / 3 / 12 / 4`** (avg HTTP `271.92 ms`) | **`4/4` escalated (`0` blocked)** |
| **`Kimi K3.2 Flash` (`10` runs) · Final / `TP/FP/TN/FN`** | `10/10` / `11` calls (`31,043`) | **`10/10` / `0/0/9/1`** (`0` extra tokens) | `10/10` (`esc=0`) |
| **`Hy4.1 Flash` (`10` runs) · Final / `TP/FP/TN/FN`** | `6/10` / `14` calls (`196,219`) | `4/10` / `1/3/3/3` (`17` calls) | **`6/10` (`esc=4`)** |
| **Passing Cands (`30`) L1 Flags / `deny` FP (vs `V3.0c`)** | — | L1 **`1/30`** (`silent_fallback:1`); `deny` **`7/30` (HTML `7/17`)** | `V3.0c`: **`14/30` (HTML `14/17`)** |
| **Protocol 2 · Paired Best-of-2 (`20` runs overall)** | `Vanilla 0.75` / `Mean@1 0.75` | **`V3.0e+V3.0f 0.85` (`17/20`, `+10.0 pp`)** | `Static 0.85` / `V3.0c 0.90` / `Oracle 0.90` |

- **Honest limitations & key empirical takeaways**:
  1. **`V3.0f` nearly eliminated L1 noise**: across `40` multi-file candidates, L1 caused **`0` `deny/hard_block` FPs** and flagged only `1/30` passing candidates (`silent_fallback` `ask`), down sharply from §1.12 (`16/19` Python `ask` + `3/3` `c1` `deny` FPs).
  2. **`domNeuralOnlyPolicy='ask_verify'` decisively beat default `'deny'` live**: all `4` `Hy4.1 Flash` frontend `c1` `deny` alerts were unflagged neural-only DOM alerts. Strict `'deny'` regressed `DATA_GRID` (`0.9807`) and `DRAWER_NOTIF` (`0.9981`) on retry (`16/20 → 14/20`, `+18.92%` tokens), whereas `'ask_verify'` escalated all `4/4` cleanly with zero extra calls/tokens (`16/20`).
  3. **Paired Best-of-2 gained `+10.0 pp`**: on `Kimi K3.2 Flash`, `V3.0e+V3.0f` reached **`10/10` (`1.0000 = Oracle`)**, beating both `Vanilla` (`0.90`) and `Static` (`0.90`); overall `0.85` vs `0.75` `Vanilla`/`Mean@1`.
  4. **Honest failure breakdown**: of `10` failed candidates across `40`, `6` were `Hy4.1 Flash` `empty_length` (empty diff `""` after `14k` reasoning budget), `3` were `length` truncations (`SyntaxError`×2, `validation failed`×1), and `1` was a `finish_reason=stop` semantic bug (`Kimi::MF_PY_CACHE_TIER c1 AssertionError`, correctly outranked by `V3.0e` `0.0001 < 0.0002`). Empty diffs scored `1.0000` on `dom` modality, pointing to a clean empty-diff guard improvement for a future release.

### 1.13 Multi-File 2-Model Live Showdown: `V3.0e` Cuts Frontend False Positives by `58.8%` vs `V3.0c` (Honest Ceiling Effect & L1 Rule Attribution)

Evaluated standalone LLMs against LLMs paired with live localhost `data/code_jepa_v30e_omni.pt` (plus `data/code_jepa_v30c_omni.pt` as a Best-of-2 reference, gate queried strictly before oracle grading) on **10 unseen hard multi-file repositories** (`3` files/repo, `0%` train/OOD overlap: `5` Python backend repos in `=== FILE: <name> ===` format + `5` multi-file frontend apps `index.html / styles.css / app.js` with real 20-d `dom_0` probed via headless Edge CDP; `10/10` starter baselines and negative self-tests verified passing before any LLM call) × **2 reasoning models** (`DeepSeek-V4.1-Flash` `max_tokens=16000` + fast Flash baseline `GLM-5.3-Flash` `max_tokens=12000`, fallback after `Qwen3.8-Flash` timed out at `25.1 s`) = **`20` paired runs / `40` candidates** (`1762.3 s` elapsed; [eval_v30e_multifile_llm_showdown.py](scripts/eval_v30e_multifile_llm_showdown.py) · [v30e_multifile_llm_showdown_report.json](docs/v30/v30e_multifile_llm_showdown_report.json)):

| Protocol & Metric (`20` Paired Runs / Model / Modality) | Arm A · Standalone LLM | Arm B · `+ V3.0e` Pre-Write Gate | Delta / Notes |
|---|---:|---:|---|
| **Overall (`20` runs) · First-Cand / First-Write / Final Pass** | `1.0000` / `1.0000` / **`1.0000` (`20/20`)** | `1.0000` / `1.0000` / **`1.0000` (`20/20`)** | `c1` hit ceiling (`20/20`); only `2` `GLM` `c2` candidates failed |
| **Overall · Verifier/Render Runs / Broken Disk Writes** | `20` / `0` | `20` / `0` | Verifier runs saved: `0.0%`; avg HTTP gate latency **`282.98 ms`** |
| **Overall · API Calls / Total Tokens / Avg Latency** | `20` / `153,141` / `40.67 s` | `23` / `186,975` / `49.59 s` | `3` extra retries (`+33,834` tokens / **`+22.09%`**, `+8.93 s`) |
| **Overall · `c1` Gate Confusion (`TP / FP / TN / FN`)** | — | **`0 / 3 / 17 / 0`** | All `3` FPs carried L1 flags and occurred on `DeepSeek-V4.1-Flash` |
| **`DeepSeek-V4.1-Flash` (`10` runs) · `TP/FP/TN/FN` / Tokens** | `10` / `119,317` | `0 / 3 / 7 / 0` / `153,151` | `20/20` on `c1+c2`; FPs: `SCHEDULER_DAG`, `KANBAN_MODAL`, `DRAWER_NOTIF` |
| **`GLM-5.3-Flash` (`10` runs) · `TP/FP/TN/FN` / Tokens** | `10` / `33,824` | **`0 / 0 / 10 / 0`** / **`33,824`** | `0` extra API calls, `0` extra tokens, avg latency delta **`+0.22 s`** |
| **Neural-Only DOM `c1` `deny` FP (`10` frontend) vs `V3.0c`** | — | **`0/10` (`0.00%`)** | Total `V3.0e` frontend `c1` `deny`: `2/10` (both `css_clip`); `V3.0c`: **`8/10`** |
| **Passing Candidates (`c1+c2`, `38` total) `deny` FP: `V3.0e` vs `V3.0c`** | — | **`9/38` (PY `2/19`, HTML `7/19`)** | vs `V3.0c` **`19/38` (PY `2/19`, HTML `17/19`)**: frontend FPs cut **`58.8%`** |
| **Protocol 2 · Paired Best-of-2 (`20` runs overall)** | `Vanilla 1.0000` / `Mean@1 0.9500` | **`V3.0e Bo2 0.9500`** | `Static 1.0000`, `V3.0c Bo2 1.0000` (`0.9999` tie→`c1`), `Oracle 1.0000` |

- **Key engineering findings & honest limitations**:
  1. **`V3.0e` neural DOM fix confirmed live on multi-file frontend code**: On the `38` passing candidates, frontend `risk >= 0.72` alerts dropped from `V3.0c`'s `17/19` to **`7/19`** (`-58.8%`), with **`0/10`** neural-only DOM `deny` FPs on `c1` (`DATA_GRID` `ask 0.6073`, `FORM_WIZARD` `allow 0.1328`, `BUDGET_CHART` `allow 0.0019`, `GLM` `5/5` frontend zero-`deny`).
  2. **Residual FP bottleneck shifted from neural DOM head to L1 static rules**: All `3` `c1` `deny` FPs carried L1 flags — `MF_PY_SCHEDULER_DAG` (`neural=0.0006` overridden by `hard_block` with `['destructive_op', 'silent_except']`) and `MF_FE_KANBAN_MODAL` / `MF_FE_DRAWER_NOTIF` (`['css_clip']`). Consequently, simulated `domNeuralOnlyPolicy='ask_verify'` escalated `0/3` FPs. On Python passing candidates, `16/19` triggered `ask` (predominantly `silent_fallback`).
  3. **Paired Best-of-2 & failure analysis**: Both `GLM-5.3-Flash` `c2` failures were functional/contract errors: `MF_PY_CACHE_TIER` (`ValueError: not enough values to unpack (expected 3, got 2)`, correctly ranked by `V3.0e` `0.3376 < 0.3378`) and `MF_FE_DRAWER_NOTIF` (`feature=toast missing/hidden`, unflagged JS behavior omission where `V3.0e` scored `c1=0.4595 > c2=0.3676`).
- **Next technical focus**: Because frontier reasoning models saturated `c1 = 100%` on greenfield multi-file specs, next steps are **(a)** `V3.0f` L1 static detector precision cleanup (`css_clip`, `destructive_op`, `silent_fallback` on valid multi-file edits) and **(b)** introducing real failing-patch benchmarks (bug-fix repos / non-reasoning models) to measure non-zero `TP` and verifier savings.

### 1.14 V3.0e Surgical DOM-Adapter False-Positive Fix (Substantive Clean Feature Corpus + `min_temp=1.0`, Single-Model `Macro-6 0.9142` New High, Loop B Precision `0.9804`)

To resolve the frontend DOM-Adapter false positives uncovered in §1.14 (where `V3.0c/V3.0d`'s `T=0.4356` calibration trained only on trivial clean mutations triggered `deny(1.000)` on legitimate feature additions), built a **`174`-row real headless Edge-CDP-verified substantive clean feature corpus** ([build_v30e_clean_feature_dom_corpus.py](scripts/build_v30e_clean_feature_dom_corpus.py) → [v30e_clean_feature_dom_corpus.jsonl](data/v30e_clean_feature_dom_corpus.jsonl): filter bar, hidden `display:none` confirm modal, input form, sort toggle, theme toggle, live status badge; `96/96` train + `78/78` OOD `exec_fail=0`, strict `0%` overlap) and ran surgical DOM-only continual training from `data/code_jepa_v30d_omni.pt` ([train_v30e_dom_fp_fix.py](scripts/train_v30e_dom_fp_fix.py), `930,345` trainable params, `update_ema(..., dom_only=True)`, train-only Platt with **`min_temp=1.0`** → **`T=1.0, bias=-0.002`**, **`7/7` gates PASS**, atomically published to [code_jepa_v30e_omni.pt](data/code_jepa_v30e_omni.pt) `91.57 MiB`):

- **Server default & plugin escalation**: [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) now loads `v30e → v30d → v30c → v30`; [packages/dsh-jepa-plugin](packages/dsh-jepa-plugin/src/v3_decision.ts) adds optional `domNeuralOnlyPolicy?: 'deny' | 'ask_verify'` (default `'deny'` for backward compatibility; `'ask_verify'` routes unflagged non-`hard_block` neural DOM high-risk alerts to confirmation + post-write verification).

| Metric (RTX 4060, Offline Zero-Leakage, `0` Paid APIs) | `V3.0d` (Before) | **`V3.0e` (After, Default)** | Delta / Notes |
|---|---:|---:|---|
| **OOD Substantive Clean Features (`13` unseen apps, `78` rows) `deny` FP** | `28/78` (`35.90%`) | **`0/78` (`0.00%`)** | `ask+deny` FP `31/78 →` **`0/78`**; mean risk `0.3972 → 0.0004` |
| **`6` Reference Passing `FE_EDIT_*` Tasks (`0%` train exposure) `deny` FP** | `5/6` (`83.33%`) | **`1/6` (`16.67%`)** | Mean risk `0.8161 → 0.3253` (sole FP `FE_EDIT_INVOICE_CALC = 0.7328`, zero L1 flags) |
| **S4 · 13 Real OSS DOM (`104` rows) AUC / Acc@0.5 / ECE** | `0.9518` / `0.9135` / `0.0836` | **`0.9668` / `0.9231` / `0.0634`** | External audit `dom_head` rose to **`0.9709`** (`+L1 0.9716`) |
| **Loop B (`104` rows) ROC-AUC / `FPR(deny)` / Precision** | `0.9573` / `0.0851` (`4/47`) / `0.9286` | **`0.9686` / `0.0213` (`1/47`) / `0.9804`** | `TPR(deny) 0.8772`, `TPR(deny+ask) 0.9298`, renders avoided **`89.42%`**, `p95 = 34.80 ms` |
| **16-Arm Unified Matrix · Pure-Neural Macro-4 / Macro-6** | `0.8639` / `0.9072` | **`0.8676` / `0.9095`** | `S1–S3` identical to `V3.0d` |
| **16-Arm Unified Matrix · `+L1` Macro-4 / Macro-6 (New High)** | `0.8717` / `0.9125` | **`0.8746` / `0.9142`** | Beats `V3.0d+L1` (`0.9125`) and `Tri-Expert+L1` (`0.9015`) |
| **Direct External Audit F1–F4 / Max Non-DOM Drift** | `7/9` / `1.86e-09` | **`8/9`** / **`1.86e-09`** | `F3_ece_improved_on_quad` restored (`0.0123 == 0.0123`), `r_eff=14.35` |
| **Closed-Loop Loop C / Loop D** | `6/6` / `ok: true` | **`6/6` (`p95 53.70 ms`) / `ok: true`** | `clean_html=0.0001`, `bad_html=0.9916`, `py_write=0.7347`, `p95=14.43 ms` |

- **Honest remaining miss & minor tradeoffs**: Sole missed external audit gate remains `F1_no_neg_transfer_m1_l1_vs_0.9000: false` (`0.8083`); Loop B Tier-2 browser checks increased `4/104 → 11/104` (renders avoided `96.15% → 89.42%`); Loop A (`42` exec Python pairs) single-patch gate is unchanged (`Acc@0.5 0.7143`, `TPR deny 0.5476`, `Prec 0.7931`) with pairwise `Pass@1 0.8095` (`AUC 0.8577`, `-1` pair / `-0.0006` AUC vs `V3.0d`).
- **Verification & reports**: TS plugin **`10/10 PASS`**; Python suite **`105/105 OK`**; [eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) Exit `0` (`p95 = 15.53–66.63 ms`, `http_smoke ok: true`). Reports: [v30e_clean_feature_corpus_summary.json](docs/v30/v30e_clean_feature_corpus_summary.json) · [v30e_dom_fp_fix_report.json](docs/v30/v30e_dom_fp_fix_report.json) · [v30e_external_audit.json](docs/v30/v30e_external_audit.json) · [v30e_llm_decision_loop_report.json](docs/v30/v30e_llm_decision_loop_report.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json) (`37.2 s`, `737.1 MiB`).

### 1.15 Live 12-Task Head-to-Head: Standalone `DeepSeek-V4.1-Flash` vs `+ V3.0d` Predictor (Honest Ceiling Effect & Frontend DOM False Positives)

Evaluated standalone `DeepSeek-V4.1-Flash` against `DeepSeek-V4.1-Flash` paired with the live localhost `data/code_jepa_v30d_omni.pt` write gate (plus `data/code_jepa_v30c_omni.pt` as a Best-of-2 reference arm) on 12 unseen executable edit tasks (`6` Python backend + `6` interactive HTML/CSS/JS with real 20-d `dom_0` probed via headless Edge CDP; `12/12` starter baselines verified passing before LLM calls; `temperature=0.6`, `max_tokens=6000`, SSE streaming, total elapsed **`413.3 s`**; [eval_v30d_live_llm_showdown.py](scripts/eval_v30d_live_llm_showdown.py) · [v30d_live_llm_showdown_report.json](docs/v30/v30d_live_llm_showdown_report.json)):

| Protocol & Metric (12 Tasks Overall / By Modality) | Arm A · Standalone `DeepSeek-V4.1-Flash` | Arm B · `DeepSeek-V4.1-Flash + V3.0d` Pre-Write Gate | Delta / Notes |
|---|---:|---:|---|
| **Overall (`12` tasks) · First-Write / Final Pass Rate** | `1.0000` / **`1.0000` (`12/12`)** | `1.0000` / **`1.0000` (`12/12`)** | Hard ceiling effect (`24/24` across `c1` and `c2` passed) |
| **Overall · Verifier/Render Runs / Broken Disk Writes** | `12` / `0` | `12` / `0` | Verifier runs saved: `0.0%` |
| **Overall · API Calls / Total Tokens / Avg Latency** | `12` / `28,571` / `10.57 s` | `14` / `33,791` / `12.58 s` | `2` frontend false positives added `2` retries (`+5,220` tokens / `+18.27%`, `+2.01 s`) |
| **Overall · `c1` Gate Confusion (`TP / FP / TN / FN`)** | — | **`0 / 2 / 10 / 0`** | Zero buggy `c1` edits to catch; both FPs occurred on frontend |
| **Python (`6` tasks) · Confusion / API / Tokens** | `6` / `15,697` | **`0 / 0 / 6 / 0`** / `6` / `15,697` | `c1` risk `0.0001–0.0570` (`12/12` passing `c1+c2` cleanly allowed; avg overhead `257.7 ms`) |
| **Frontend (`6` tasks) · Confusion / API / Tokens** | `6` / `12,874` | `0 / 2 / 4 / 0` / `8` / `18,094` | `FE_EDIT_INVOICE_CALC` & `FE_EDIT_MODAL_CONFIRM` hit `deny(1.000)` on both `V3.0d` and `V3.0c` |
| **Protocol 2 · Paired Best-of-2 (`12` tasks)** | `Vanilla 1.0000` · `Mean@1 1.0000` | `Static 1.0000` · `V3.0d 1.0000` · `V3.0c 1.0000` | `Oracle@2 1.0000` (all sampled pairs passed) |

- **Empirical findings & next steps**:
  1. **Flagship LLM ceiling effect**: Given sufficient reasoning budget (`max_tokens=6000`), `DeepSeek-V4.1-Flash` solved `24/24` single-file edits (`c1` and `c2`), leaving zero natural failure headroom to separate Arm A from Arm B on final pass rate. Separating closed-loop gate benefit requires harder multi-file repository edits or weaker/smaller LLM arms. (Separately, in an excluded `max_tokens=2400` diagnostic run that suffered reasoning truncation, `V3.0d` ranked the valid candidate ahead of the truncated `SyntaxError` completion on both affected tasks: `0.0983` vs `0.0246` and `0.9682 deny` vs `0.0002 allow`.)
  2. **Actionable DOM-adapter false-positive discovery**: Across all `12` passing Python edits (`c1+c2`), `V3.0d` produced **`0/12` false positives** (`risk 0.0001–0.1781`). Across all `12` passing frontend feature-addition edits (`c1+c2`), both `V3.0d` and `V3.0c` produced **`5/12` `deny` false positives and `1/12` `ask`** (with zero L1 flags and `neural_risk=1.000` on `FE_EDIT_INVOICE_CALC` and `FE_EDIT_MODAL_CONFIRM` `c1`). This points to over-sharp calibration (`dom` `T=0.4356`) learned from `16` small OSS DOM mutation apps firing on legitimate feature additions (e.g., new `<input>` elements or `display:none` confirmation dialogs). Follow-up work should add legitimate frontend feature-addition negatives and recalibrate the `dom` head, or route unflagged high-risk DOM alerts through Tier-2 browser verification instead of hard-blocking.

### 1.16 V3.0d Surgical Terminal-Adapter & Code-Adapter Continual Training (Single-Model `Macro-6 0.9125` New High, `7/9` Direct External Audit Gates PASS, Single-Patch Gate Fixed)

Starting from `data/code_jepa_v30c_omni.pt` (preserved intact), added optional zero-initialized residual adapters while keeping shared representations, `dom_branch`, `vis_branch`, and the existing `event_heads["code"]` weights frozen in `.eval()`. Two-stage continual training ([train_v30d_term_code_adapters.py](scripts/train_v30d_term_code_adapters.py), elapsed **`68.5 s`**, peak VRAM **`1026.7 MiB`**, `0` browser renders, `0` paid APIs, `23,971,642` total params) passed **`7/7` promotion gates** and published [code_jepa_v30d_omni.pt](data/code_jepa_v30d_omni.pt) (`91.56 MiB`):

- **Stage 1 · Terminal-Adapter** (`973,170` trainable params: `event_heads["terminal"]`, `term_telemetry_head`, `next_branch_heads["term"]`): trained on `github_commits_bge_clean_v2.npz` train split (`0..21,915`) with train-only Platt calibration (`T=0.848, bias=0.0384`). `terminal_bge_5479` AUC rose from `0.6288` to **`0.8683`** (**`+0.0519`** vs `TB 4.1 P2` `0.8164`; `0.6112` without numeric telemetry; ECE `0.0514`). Leave-one-task-out diagnostic on `TB-4.1 Dev` (`5` tasks, `1,833` transitions, verified `0%` `heldout12` overlap) achieved mean AUC `0.6820` (folds `[0.6038, 0.7545, 0.6521, 0.5793, 0.8204]`).
- **Stage 2 · Code-Adapter** (`504,882` trainable params: zero-init residual `code_direct_pool` + `code_direct_head`): trained on full `c_tr` (`29,380` rows including unpaired `is_revert` rows), `5,750` `omni_v4` pairs, and `446` `v28_train_diffs` pairs (`12` repos, `0%` overlap with sealed), with train-only `T>=1.0` Platt calibration (`T=1.0, bias=-0.2353`). Maximum absolute DOM/Visual non-target drift is **`1.86e-09`**.
- **Serving, terminal alignment & backward compatibility**: [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) adds `term_num_dim=36`, `term_act_num_dim=20`, `enable_term_telemetry_adapter`, `enable_code_direct_adapter`, and zero-init `event_logit_bias` (legacy checkpoints load cleanly with `strict=True`), and threads `term_num` / `term_act_num` through `rollout()` and `OmniWorldV3BeamPlanner.plan_beam()`; [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) defaults to `v30d → v30c → v30`, rejects malformed/non-finite `term_num` / `term_act_num` with HTTP `400`, routes `auto` requests with terminal telemetry to `terminal` using zero-padded `384-d → 768-d` BGE action embeddings matching training, and exposes `term_num` / `term_act_num` in the TypeScript client ([client.ts](packages/dsh-jepa-plugin/src/client.ts), [types.ts](packages/dsh-jepa-plugin/src/types.ts)).

| Evaluation Suite & Metric (RTX 4060, Offline Zero-Leakage) | `V3.0c` (Previous Default) | **`V3.0d` (Current Default)** | Delta / Notes |
|---|---:|---:|---|
| **14-Arm Unified Matrix · Pure-Neural Macro-4 / Macro-6** | `0.7837` / `0.8538` | **`0.8639` / `0.9072`** | `+0.0802` / `+0.0534` (`0.9070` in [v30d_adapters_report.json](docs/v30/v30d_adapters_report.json)) |
| **14-Arm Unified Matrix · `+L1` Macro-4 / Macro-6 (New High)** | `0.8563` / `0.9022` | **`0.8717` / `0.9125`** | Beats `V3.0c+L1` and `Tri-Expert+L1` (`0.9015`); `S1 0.9120` / `S2 0.8125` / `S3 0.8083` / `S4 0.9541` / `S5 0.9879` / `S6 6/6` |
| **S2 · M4-C2 Subtle Regressions (`24` pairs) Neural / `+L1`** | `0.7083` / `0.7500` | **`0.7917` (`AUC 0.6892`) / `0.8125`** | Beats `V2.7c` (`0.7500`) |
| **S3 · M1 CF-120 (`120` pairs) Neural / `+L1`** | `0.5667` / `0.8333` | **`0.8000` (`AUC 0.6459`) / `0.8083`** | Neural **`+23.33 pp`**; `CF-1=1.00 / CF-2=1.00 / CF-3=0.65 / CF-4=0.50 / CF-5=0.70(+L1 0.75) / CF-6=0.95` |
| **External Audit · `Visual V2.6b (363)` / `Terminal BGE (5,479)`** | `1.0000` / `0.6288` | **`1.0000` / `0.8683`** | Direct audit `7/9` F1–F4 gates PASS (`r_eff=14.21`, `peak_vram=683.6 MiB`) |
| **External Audit · `13 Real OSS DOM` (`dom_head` / `code_no_dom`)** | `0.9601` / `0.4714` | **`0.9601` / `0.6077`** | Zero DOM drift; no-DOM code head `+0.1363` |
| **External Audit · `11 Sealed Repos` (`all_acc / all_auc / multi / long`)** | `0.9080 / 0.9364` | `0.8960 / 0.9225 / 0.9457 / 0.9460` | Unified matrix `S1` reports `0.9120 / 0.9302`; `more_itertools_16exec` rose to **`0.8125 / AUC 0.8633`** |
| **Loop A · Single-Patch Gate (`42` pairs, `ask=0.55 / block=0.72`)** | `Acc@0.5 0.5122` · `TPR deny 0.0000` · `deny+ask 0.0488` | **`Acc@0.5 0.7143` · `TPR deny 0.5476 (23/42)` · `deny+ask 0.6190 (26/42)` · `Prec 0.7931`** | Standalone gate calibration fixed; `FPR deny 0.1429 (6/42)` |
| **Loop A · Best-of-2 Pairwise Ranking (`42` pairs)** | `Pass@1 0.9268` · `AUC 0.8959` · CI `+28.17%` | `Pass@1 0.8333 (35/42)` · `AUC 0.8583` · CI `+21.91%` · Targeted `+7.83%` | `p95 = 37.73 ms` (single) / `57.92 ms` (2-cand); controls: `static_rule 0.7381`, `legacy /guard-diff 0.8810` |
| **Loops B / C / D (Zero-Browser)** | `0.9573` / `6/6` / `ok` | **`0.9573` (`96.15%` renders avoided, `p95 34.97 ms`) / `6/6` (`p95 46.75 ms`) / `ok: true`** | Loop D Python write gate denied risky edit (`risk=0.7347`, `p95=12 ms`) with disk preserved |

- **Honest gate misses & tradeoff**:
  1. **Direct external audit misses (`7/9` PASS)**: `F1_no_neg_transfer_m1_l1_vs_0.9000: false` (`V3.0d+L1` scores `0.8083` on `M1 CF-120` vs `0.8800` threshold; `CF-3=0.65` and `CF-4=0.50` remain below `V3.0c+L1`); after replacing stale `V30_REPORT` reads in [eval_v30_external_audit.py](scripts/eval_v30_external_audit.py) with direct checkpoint measurements, `F3_ece_improved_on_quad: false` (`ece_raw=0.0121` vs `ece_calibrated=0.0128` on the 78-row synthetic `quad_modal_ood` split, a `0.0007` delta inherited from `V3.0c` calibrating `dom` temperature `T=0.4356` strictly on the 16 real OSS DOM apps where real OSS DOM ECE improved `0.2284 → 0.0836`; `code_only_auc=0.9864`, `quad_all4_auc=0.9864`).
  2. **Loop A calibration vs pairwise ranking tradeoff**: `V3.0d` substantially fixes single-patch probability gating (`TPR deny` `0.0000 → 0.5476`, `Precision 0.7931`) at the cost of lower Best-of-2 pairwise ranking on the `42` executable Python pairs (`Pass@1 0.8333` vs `0.9268`, `7` pairwise failures). [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) remains archived intact for use as a Best-of-N ranking reference arm in the live LLM comparison.
- **Verification & reports**: `node --test packages/dsh-jepa-plugin/tests/plugin.test.ts` **`10/10 PASS`**; Python suite **`105/105 OK`** (incl. `test_v30d_adapters_backward_compat_and_isolation` and `test_v30d_server_terminal_validation_and_bge_routing`); [eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) Exit `0` (`p95 = 13.60–60.15 ms`, `http_smoke ok: true`). Reports: [v30d_adapters_report.json](docs/v30/v30d_adapters_report.json) · [v30d_external_audit.json](docs/v30/v30d_external_audit.json) · [v30d_llm_decision_loop_report.json](docs/v30/v30d_llm_decision_loop_report.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json) (`32.6 s`, `737.1 MiB`).

### 1.17 V3.0c Default Write-Gate Integration in `dsh-jepa-plugin` & Live Closed-Loop LLM Decision Benchmark

Integrated [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) as the default write-action decision gate and candidate ranker/planner in [packages/dsh-jepa-plugin](packages/dsh-jepa-plugin/src/index.ts) with explicit modality routing: **`write` actions route to `POST /world-v3/predict` (`POST /predict` adds `skip_legacy_patch_guard` to prevent double-scoring), while `shell` actions remain on `P2` + deterministic L1**. Added [v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts) (`evaluateWorldV3WriteDecision`, `DecisionTelemetryCollector`, `rankAndSelectPatchWithV3`, `planSequenceWithV3`) with `probeDom0`, base64 screenshot transport, `Bearer` authentication, and legacy visual-guard fallback. `DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD = 3.0` (512-d `z_shared` ensemble RMS delta-norm units) was calibrated strictly on `split == "train"` quantiles (`train_dom` `p90=2.9262`, `p95=3.2138`; `train_code_no_dom` `p95=2.8121`; zero OOD tuning).

Evaluated against a live localhost server ([eval_v30c_llm_decision_loop.py](scripts/eval_v30c_llm_decision_loop.py), `HF_HUB_OFFLINE=1`, `0` browser renders, `0` paid APIs, elapsed `235.7 s`):

| Closed-Loop Suite | Policy / Metric | Measured Result | HTTP `p95` |
|---|---|---:|---:|
| **Loop A · 41 Real Executable Python Pairs** (`more-itertools` 24 / `jmespath` 8 / `tomli` 9) | `blind_llm_50_50` | Pass@1 `0.5000` · Full-CI saved `0.00%` | — |
| | `static_rule_gate` | Pass@1 `0.7439` · AUC `0.7439` · Full-CI `+16.26%` · Targeted `+15.12%` | `0.12 ms/pair` |
| | `legacy_guard_diff_http` (`/guard-diff`) | Pass@1 `0.8780` · AUC `0.8424` · Full-CI `+24.70%` · Targeted `-1.32%` | `84.11 ms` (batch) |
| | **`v30c_live_http` (`/world-v3/predict`)** | **Pass@1 `0.9268` (`38/41`) · AUC `0.8959` · Full-CI `+28.17%` · Targeted `+11.60%`** | **`36.79 ms` (single) / `51.51 ms` (2-cand)** |
| **Loop B · 104 Real OSS Frontend DOM Edits** (13 unseen apps, `0%` overlap) | `static_rule_gate` | ROC-AUC `0.6278` · TPR(deny) `0.2982` · FPR `0.0426` | — |
| | **`v30c_live_dom_gate`** | **ROC-AUC `0.9573` (neural-only `0.9556`) · Acc@0.5 `0.9135` · TPR(deny) `0.9123` (`52/57`) · FPR `0.0851` (`4/47`) · Precision `0.9286` · TPR(deny+ask) `0.9474` · Renders avoided `96.15%`** | **`35.05 ms`** |
| **Loop C · 6 Unseen Quad-Modal Apps (`H=2` Plan)** | `POST /world-v3/plan` | **`6/6` (`100%`) safe plans** | **`48.99 ms`** |
| **Loop D · Live Node-to-Python E2E** ([live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs)) | Health + DOM deny + Python routing + Shell bypass + Rank + `H=2` plan | **`ok: true`** (blocked write preserved disk; `shellBypassedToP2=1`) | `11.99 ms` (write gate) |

- **Loop B per-flag recall (`deny` / `deny+ask`)**: `new_clip` (`n=11`) `0.8182 / 1.0000`; `lost_style` (`n=14`) `0.9286 / 0.9286`; `new_page_error` (`n=28`) `0.9643 / 0.9643`; `lost_interaction` (`n=6`) `0.8333 / 0.8333`; `lost_text` (`n=4`) `1.0000 / 1.0000`.
- **Honest calibration & error analysis for `V3.0d`**:
  1. **Code absolute-threshold under-confidence**: On Loop A, `v30c_live_http` achieves strong pairwise ranking (`Pass@1 0.9268`, `AUC 0.8959`), whereas standalone single-patch thresholding at `ask=0.55 / block=0.72` is conservative (`TPR deny = 0.0`, `TPR deny+ask = 0.0488`, `FPR deny = 0.0`, `pairwise_failures = 3`). In production, `V3.0c` is best used for **Best-of-N candidate ranking and frontend DOM pre-edit gating**; code-head probability calibration and non-L1 subtle guard-removal diffs remain targets for `V3.0d`.
  2. **`epi_std` empirical distribution**: Measured in 512-d `z_shared` delta RMS norm units (Loop A clean `p50=2.0001 / p95=2.2258`, buggy `p50=1.8096 / p95=2.3234`; Loop B clean `p50=2.0475 / max=2.9145`, buggy `p50=2.2629 / p95=3.4315`). Threshold `3.0` triggered `4/104` Tier-2 browser checks (`96.15%` renders avoided).
  3. **Verification**: TS plugin `9/9 PASS`, Python suite `102/102 OK`, `eval_v30_m30_3_planning.py` Exit `0` (`p95 = 12.00–52.77 ms`).
- Report & code: [v30c_llm_decision_loop_report.json](docs/v30/v30c_llm_decision_loop_report.json) · [eval_v30c_llm_decision_loop.py](scripts/eval_v30c_llm_decision_loop.py) · [v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts) · [live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs).

### 1.18 V3.0c Surgical DOM-Adapter Continual Training (`9/9` Gates PASS, Single-Model `Macro-6 0.9022` New High)

Starting from `data/code_jepa_v30_omni.pt` (preserved intact), two continual-training experiments incorporated the `16` real OSS DOM training apps (`128` rows, strict **`0%` overlap** with the `13` OOD apps; `0` browser renders, `0` paid APIs):

| Metric (Identical Zero-Leakage Audit Path) | `V3.0` (Baseline) | `V3.0b` (Full-Replay Control) | **`V3.0c` (DOM-Adapter, Promoted Default)** | `Tri-Expert+L1` Ref |
|---|---:|---:|---:|---:|
| **S4 · 13 Real OSS DOM (`104`, `code=None`) AUC** | `0.8626` | **`0.9731`** | `0.9518` (`+L1 0.9541`) | `0.9686` |
| S4 · Acc@0.5 / ECE | `0.7019` / `0.2284` | **`0.9519` / `0.0558`** | `0.9135` / `0.0836` | `0.9327` / — |
| S1 · Sealed 11 Repos (`250`) Acc / AUC | `0.9080` / `0.9364` | `0.9080` / `0.9389` | **`0.9080` / `0.9364` (0 drift)** | `0.8920` / `0.9275` |
| S2 · M4-C2 (`24`) Acc / `+L1` | `0.7083` / `0.7500` | `0.6250` / `0.7083` | `0.7083` / **`0.7500` (0 drift)** | **`0.7500`** |
| S3 · M1 CF-120 (`120`) Neural / `+L1` | `0.5667` / `0.8333` | `0.5833` / `0.7583` | `0.5667` / `0.8333` (0 drift) | **`0.8583`** |
| S5 · Quad H=1 (`78`, `code=None`) AUC / `cos_z_shared` | `0.9962` / `0.7866` | `0.9879` / **`0.8432`** | `0.9879` / `0.7988` | `0.9404` / — |
| S6 · Forward `H=2` Planning (`dom` / 4-modal) | `6/6` / `6/6` | `6/6` / `6/6` | **`6/6` / `6/6`** | `6/6` (greedy) |
| Retention · Visual V2.6b / 4-Repo Code / Term BGE | `1.0000` / `0.8254` / `0.6288` | `1.0000` / `0.8154` / `0.6198` | **`1.0000` / `0.8254` / `0.6288` (0 drift)** | — |
| Retention · `r_eff` / `kNN OOD` | `13.63` / `0.8627` | `13.91` / `0.8371` | **`14.21` / `0.8627`** | — |
| **Pure-Neural Macro-4 / Macro-6** | `0.7614` / `0.8403` | `0.7723` / `0.8462` | **`0.7837` / `0.8538`** | — |
| **`+L1` Macro-4 / Macro-6** | `0.8335` / `0.8883` | `0.8327` / `0.8865` | **`0.8563` / `0.9022` (New High)** | `0.8672` / `0.9015` |

- **Design rationale & hardening**:
  - `V3.0b` (full-parameter replay, [train_v30b_oss_dom_continual.py](scripts/train_v30b_oss_dom_continual.py), `183.8 s`, `976.2 MiB`) reached `S4 0.9731` and pure-neural `Macro-6 0.8462`, but adding `50%` `code_0=None` to Stream 3 shifted the `code` head distribution and `+L1` threshold (`S2/S3+L1` dip; `+L1 Macro-6 0.8865 < 0.8883`, `6/7` gates), so it is archived as an experimental control ([code_jepa_v30b_omni.pt](data/code_jepa_v30b_omni.pt)).
  - **`V3.0c` (surgical DOM-adapter, [train_v30c_dom_adapter_continual.py](scripts/train_v30c_dom_adapter_continual.py), `83.2 s`, `622.2 MiB`)** unfroze only `dom_branch`, `to_shared["dom"]`, `next_branch_heads["dom"]`, and `event_heads["dom"]` (`930,345 / 23,220,882` = `4.01%` params; train-only post-hoc `dom` `T=0.4356`) with `update_ema(..., dom_only=True)` keeping all non-DOM `target_enc` and `target_value_head` tensors bit-identical (`target_non_dom_preserved=true`; max unrounded non-DOM prediction drift **`1.86e-09`**). Because non-DOM paths never execute those submodules, `S1`, `S2`, `S3`, `Visual`, `Terminal`, `kNN OOD`, and the `43`-pair executable OSS benchmark (`0.8837 / AUC 0.8529`) incur zero forgetting. Passed **`9/9` gates**, published atomically to [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt), and promoted as default in [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) (with load-error fallback to `code_jepa_v30_omni.pt` and `weights_only=True` schema-checked loading across all model classes).
- Reports & checkpoints: [v30b_continual_report.json](docs/v30/v30b_continual_report.json) · [v30c_dom_adapter_report.json](docs/v30/v30c_dom_adapter_report.json) · [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) (`88.69 MiB`) · [code_jepa_v30b_omni.pt](data/code_jepa_v30b_omni.pt) (`88.69 MiB`).

### 1.19 Full-Lineage 12-Arm Unified Zero-Leakage Benchmark Matrix (`V1` → `V4` → `V2.7c/d` → `V2.8b` → `V2.9c` → Tri-Expert → `V3.0` → `V3.0c`)

Single-script strictly offline comparison across `12` arms and `6` zero-overlap OOD suites on **RTX 4060** (forced offline mode, `weights_only=True`, validated NPZ cache alignment, raw-diff routing, canonicalized diff headers, structural multi-file counting, atomic write, `0` browser renders, `0` paid APIs; elapsed **`34.0 s`**, peak VRAM **`737.1 MiB`**).

| Arm / Version | S1 Sealed 11 (`250`) | S1 Multi (`199`) | S1 Long>`1600c` (`191`) | S2 M4-C2 (`24`) | S3 M1 CF (`120`) | S4 Real OSS DOM 13 (`104`, AUC) | S5 Quad H=1 (`78`, AUC) | S6 H=2 Safe Plan (`6` apps) | **Macro-4** (S1–S4) | **Macro-6** (S1–S6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_rule` | `0.6160` | `0.6407` | `0.6361` | `0.6250` | `0.7708` | `0.6278` | `0.7830` | `6/6` (`1.0000`, greedy) | `0.6599` | `0.7371` |
| `v1_21m` | `0.9040` | `0.9296` | `0.9267` | `0.5833` | `0.6167` | `0.5457` | `0.2038` | `0/6` (`0.0000`, greedy) | `0.6624` | `0.4756` |
| `v4_5head` | `0.9120` | `0.9397` | `0.9372` | `0.3750` | `0.5000` | `0.5651` | `0.5155` | `0/6` (`0.0000`, greedy) | `0.5880` | `0.4779` |
| `v27c` | `0.8960` | `0.9095` | `0.8953` | `0.7083` | `0.6333` | `0.6432` | `0.4679` | `1/6` (`0.1667`, greedy) | `0.7202` | `0.5859` |
| `v27d_e2e_short` | **`0.9420`** | **`0.9573`** | **`0.9476`** | **`0.7500`** | `0.5917` | `0.6292` | `0.7192` | `6/6` (`1.0000`, greedy) | `0.7282` | `0.7720` |
| `v28b_multihunk` | `0.8840` | `0.9146` | `0.8901` | `0.5000` | `0.5750` | `0.5987` | `0.5789` | `6/6` (`1.0000`, greedy) | `0.6394` | `0.6894` |
| `v29c_dom` | `0.8720` | `0.8844` | `0.8586` | `0.5833` | `0.6500` | `0.9616` | `0.9381` | `6/6` (`1.0000`, greedy) | `0.7667` | `0.8342` |
| `tri_expert_l1` | `0.8920` | `0.9146` | `0.8901` | **`0.7500`** | **`0.8583`** | **`0.9686`** | `0.9404` | `6/6` (`1.0000`, greedy) | **`0.8672`** | `0.9015` |
| `v30_omni` | `0.9080` | `0.9397` | `0.9110` | `0.7083` | `0.5667` | `0.8626` | **`0.9962`** | **`6/6` (`1.0000`, beam no-L1)** | `0.7614` | `0.8403` |
| `v30_omni_l1` | `0.8880` | `0.9146` | `0.8848` | **`0.7500`** | `0.8333` | `0.8626` | **`0.9962`** | **`6/6` (`1.0000`, beam +L1)** | `0.8335` | `0.8883` |
| `v30c_omni` | `0.9080` | `0.9397` | `0.9110` | `0.7083` | `0.5667` | `0.9518` | `0.9879` | **`6/6` (`1.0000`, beam no-L1)** | `0.7837` | `0.8538` |
| **`v30c_omni_l1`** | `0.8880` | `0.9146` | `0.8848` | **`0.7500`** | `0.8333` | `0.9541` | `0.9879` | **`6/6` (`1.0000`, beam +L1)** | `0.8563` | **`0.9022`** |

- **Notes**: `V3.0` and `V3.0c` S5/S6 headline scores use full 4-modal inputs (`dom_0 + vis_0 + term_0`, `code_0=None`) with `steps_planned == 2` verified; ungated arms call `plan_beam(..., use_l1_gate=False)` and `*_l1` arms call `use_l1_gate=True`. Under code-only masked prior (`code_0=None`), both `V3.0` and `V3.0c` score S1 `0.9160 / AUC 0.9457`, S2 `0.6250 / AUC 0.5903`, S3 `0.4417 / AUC 0.5455`. Cross-reference Suite 7 (`43`-pair real executable Python stdlib benchmark in **§1.20**): `V3.0` / `V3.0c` rank 1st (`0.8837 / AUC 0.8529`, `+25.51%` projected full-CI time saved).
- Script & raw log: [eval_multiversion_unified_matrix.py](scripts/eval_multiversion_unified_matrix.py) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json).

### 1.20 V3.0 M30.3 Unified Planning Service (`POST /world-v3/predict` & `POST /world-v3/plan`) & Zero-Browser Multi-Step Benchmark

Completed milestone **`M30.3`** from [preregistration.yaml](docs/v30/preregistration.yaml): added `OmniWorldV3BeamPlanner` to [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) (`H=1..4`, batched expansion, `16d/20d` DOM compatibility, orthogonal L1 hard-block penalties), wired **`POST /world-v3/predict`** (single & batch ranking) and **`POST /world-v3/plan`** (zero-browser Beam-Search MPC) into [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) with `/health` metadata, and extended the TypeScript client [client.ts](packages/dsh-jepa-plugin/src/client.ts) / [types.ts](packages/dsh-jepa-plugin/src/types.ts) (`worldV3Predict()`, `worldV3RankPatches()`, `worldV3Plan()`). All legacy endpoints remain backward-compatible.

| Planning Benchmark (`6` unseen OOD full-stack apps, 0 browser renders, 0 paid APIs) | `V2.7c` 1-Step Greedy | `V2.9c` 1-Step Greedy (`dom_0`) | **`V3.0` (`code+dom_0`)** | **`V3.0` (Full 4-Modal)** |
|---|---:|---:|---:|---:|
| **Suite 1 · Forward `H=2` Safe Sequence (4 cands, 6 apps)** | `1/6` (`0.1667`) | `5/6` (`0.8333`) | **`6/6` (`1.0000`)** | **`6/6` (`1.0000`)** |
| **Suite 2 · `H=2` Repair-Recovery Ranking (18 trajectories)** | Step-1 `0.2500` / Step-2 `0.7361` (`3/6`) | Step-2 `0.9722` (`6/6`) | — | **`AUC 1.0000` (`6/6`)** |

| RTX 4060 Service Latency (3 warm-up + 20 timed calls, gate `p95 < 200 ms`) | `mean_ms` | `p50_ms` | **`p95_ms`** | `max_ms` | Gate |
|---|---:|---:|---:|---:|---|
| `world_v3_predict` (`code + dom_0`) | `11.66` | `11.46` | **`13.64`** | `14.31` | PASS |
| `world_v3_predict` (full 4-modal + local PNG CLIP) | `39.47` | `38.89` | **`42.22`** | `43.95` | PASS |
| `world_v3_plan` (`H=2` / 4 cands / `beam=4`, `code + dom_0`) | `24.30` | `23.79` | **`26.71`** | `30.84` | PASS |
| `world_v3_plan` (`H=2` / 4 cands / `beam=4`, full 4-modal + PNG) | `51.43` | `51.37` | **`54.26`** | `54.34` | PASS |

- **Scope note**: Suite 1 and Suite 2 use the `6` unseen OOD apps from the `V3.0` quad-modal corpus (`0%` app overlap, shared mutation templates); this benchmark validates end-to-end multi-step service correctness, trajectory ranking relative to legacy 1-step endpoints, and `< 55 ms` 4-modal latency on RTX 4060.
- **State isolation, deduplication & hardening**: Initial code state (`current_code`) is encoded separately from proposed diffs (when omitted, a neutral masked prior is used instead of candidate-set averaging, with exact real-hunk validity masks); `allow_repeat=False` deduplicates by canonical diff content, marks early-stopped plans `incomplete=true`, and returns clamped search limits and `steps_planned`; HTTP handlers enforce body/batch/diff size caps, authorized directory allowlisting for `current_image_path` (`403` outside allowlist, plus `current_image_base64` upload support), and optional Bearer auth (`JEPA_GUARD_API_TOKEN`).
- **Verification**: Live localhost HTTP roundtrip (`GET /health`, `POST /world-v3/predict` single & scrambled-batch ascending-risk verification, `POST /world-v3/plan` `22.75 ms` including `horizon=9→4` clamp check), unauthorized image path (`403`), and oversized batch (`400`) all passed; Python **`100/100 PASS`**; TypeScript **`7/7 PASS`**.
- Script & raw log: [eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) · [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json).

### 1.21 V3.0 Quad-Modal World Model (`OmniWorldJEPAV3`), V2.7d Leak-Free Short Expert & 43-Pair Real Executable OSS Benchmark

Executed Directions 1 → 2 → 3 end-to-end (zero paid APIs, zero Docker):

1. **Direction 1: `OmniWorldJEPAV3` unified 4-modal training** (`14.93M` params, **`806.9 MiB`** peak VRAM, [code_jepa_v30_omni.pt](data/code_jepa_v30_omni.pt) `88.69 MiB`, [v30_ablation_report.json](docs/v30/v30_ablation_report.json) · [v30_external_audit.json](docs/v30/v30_external_audit.json)):
   - **Synchronized 4-modal OOD (6 unseen apps / 78 H1 + 18 H2, `t=0` only)**: `code_only 0.9932` → `code+dom 0.9940` → `code+vis 0.9940` → **`quad_modal_all4 0.9947` (monotonic gain)**; `H=2` rollout **`1.0000`**; latent cosines `z_dom 0.9874 / z_vis 0.9964 / z_term 0.9968 / z_shared 0.7866`; `r_eff = 13.63`; `kNN OOD = 0.8627`. Corpus audit noted `bug_fe_empty_handler` `4/16` passing (all `layout=grid` multi-button/dynamic DOM) and `clean_ui_border` `1/16` failing (`CourseQueue` single CDP 600ms timing flake).
   - **Cross-modal retention & zero-shot transfer**: `visual V2.6b (363)` **`1.0000`**; `code 4-repo (7,761)` `AUC 0.8254 / 0.8215`; **zero-shot 13 real OSS DOM apps (0 real OSS DOM in train) `0.8787`** (`+0.1945` vs `V2.9` synthetic-only `0.6842`); `11` sealed external repos **`0.9080 / AUC 0.9400` (multi-file `0.9626`, long `>1600c` `0.9620`)**.
   - **Preregistered gates (`6/9` PASS, `3` F1 misses reported)**: Passed `F1_vis`, `F1_sealed11`, `F2`, `F3_reff`, `F3_ece`, `F4_vram`; missed `F1_m4c2` (`0.7083` vs `0.7500`), `F1_m1_l1` (`0.8333` vs `0.9000`), and `F1_term` (bare BGE `0.6288` vs `TB 4.1 P2 0.8164`, mismatched telemetry schema).

2. **Direction 2: `V2.7d` unfrozen `UniXcoder` top-3 short expert & header-shortcut fix** (`23.93M` trainable params, slimmed [code_jepa_v27d_e2e_short.pt](data/code_jepa_v27d_e2e_short.pt) `47.68 MiB`, [v27d_e2e_short_report.json](docs/v30/v27d_e2e_short_report.json)):
   - **Root-cause leak caught & fixed**: Initial `V2.7d` hit suspicious `1.0000 / 1.0000` on `4-repo OOD`, traced to a legacy **`+++ a/` before `--- b/` header swap** in `github_commits_corpus/*.jsonl` `reverse_bug` rows (verified **`0` leaks** in `v28_sealed_diffs.jsonl`, `v28_train_diffs.jsonl`, and all executable OSS benchmarks). After adding `_canonicalize_diff()` and retraining:
     - **11 sealed external repos (250 real pairs)**: jumped from `0.8480 / AUC 0.6235` to **`0.9400 / AUC 0.9507` (`235/250`, new all-time high)** (`+L1 0.9360`);
     - `4-repo OOD (962 pairs)` returned to realistic **`0.9127 / AUC 0.9183`**; `M4-C2` neural **`0.7500`** (`+L1 0.7083`); `M1 CF-120` `0.6042 / +L1 0.7708`.

3. **Direction 3: 43-pair multi-repo real executable Python stdlib OSS benchmark (`good_rc==0 && bad_rc!=0`)** ([eval_v30_multifile_exec_bench.py](scripts/eval_v30_multifile_exec_bench.py) · [multifile_exec_4repo_benchmark.json](docs/v30/multifile_exec_4repo_benchmark.json)):
   - Passing repos: `more-itertools/more-itertools` (`26/33`, `full_ci=17.8s`), `jmespath/jmespath.py` (`8/17`, `4` multi-file, `3` long), `hukkin/tomli` (`9/16`, `2` long); `yaml/pyyaml` (`0/19`, uses custom test runner rather than `unittest discover`, recorded honestly).

| Arm (canonical source-only diffs, 0 test peek, 0 paid APIs) | PairAcc | AUC | `short_single` (`n=33`) | `multi_or_long` (`n=10`) | Est. Full-CI Saved vs Blind | vs Both | Infer/Pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static_rule` | `0.7326` | `0.7326` | `0.7727` | `0.6000` | `+15.5%` | `+36.6%` | `0.2 ms` |
| `l1_gate_only` | `0.5116` | `0.5116` | — | — | `+0.8%` | `+25.6%` | `0.3 ms` |
| `v28b_multihunk_only` | `0.6744` | `0.7317` | — | — | `+11.6%` | `+33.7%` | `10.5 ms` |
| `v27d_e2e_short` (unfrozen top-3) | `0.7093` | `0.6341` | `0.7424` | `0.6000` | `+13.9%` | `+35.4%` | `11.6 ms` |
| `v29c_no_dom_only` | `0.7209` | `0.7426` | — | — | `+14.6%` | `+36.0%` | `17.6 ms` |
| `tri_expert_plus_l1` (live `/guard-diff-v29`) | `0.8372` | `0.8118` | `0.8485` | `0.8000` | `+22.4%` | `+41.8%` | `16.2 ms` |
| `v27c_only` | `0.8605` | `0.8102` | — | — | `+23.9%` | `+42.9%` | `17.6 ms` |
| `v30_omni_plus_l1` | `0.8721` | `0.8459` | — | — | `+24.7%` | `+43.5%` | `12.6 ms` |
| **`v30_omni_multihunk` (`OmniWorldJEPAV3`)** | **`0.8837` (`38/43`)** | **`0.8529`** | **`0.8788` (`0.8320`)** | **`0.9000` (`0.9300`)** | **`+25.5%`** | **`+44.1%`** | **`12.3 ms`** |

- **Per-repo (`V3.0` vs `static_rule`)**: `hukkin/tomli` **`1.0000` (`AUC 0.9506`)** vs `0.7222` · `jmespath/jmespath.py` **`0.8750` (`AUC 0.8594`)** vs `0.6875` · `more-itertools` **`0.8462` (`AUC 0.8417`)** vs `0.7500`. `V3.0` outperformed `static_rule` and every single-modal / single-hunk arm on all 3 executable repos, while `V2.7d` leads static sealed pairwise ranking (`0.9400 / 0.9507`).

### 1.22 Route 3: Real Executable OSS Regression Benchmark (`more-itertools`, Zero Paid APIs / Zero Docker)

Inside an isolated `E:`-drive copy of the sealed external repository `more-itertools/more-itertools` (`0%` overlap with all training corpora), we scanned `24` recent source+test historical commits and executed their targeted Python stdlib `unittest` `TestCase` suites—retaining only **`16/24` pairs strictly proven by real execution (`good_rc == 0` AND `bad_rc != 0` after reverting source files only to `c^`)**. `15` pairs are short single-file algorithmic fixes and `1` pair (`2b8d5cd`) exceeds `1600c` (strictly source-only diffs, zero test-file peeking, zero paid APIs):

| Arm (source-only `more_itertools/` diff, no DOM) | PairAcc | AUC | 1st-Shot Pass | Avg Test Runs | Time Saved vs Blind | Time Saved vs Run-Both |
|---|---:|---:|---:|---:|---:|---:|
| **`static_rule` (guard heuristic)** | **`0.7500`** | **`0.7500`** | **`0.7500`** | **`1.25`** | **`+13.98%`** | **`+34.12%`** |
| `l1_gate_only` (orthogonal L1) | `0.5000` | `0.5000` | `0.5000` | `1.50` | `-0.04%` | `+23.38%` |
| `v27c_only` (`diff[:1600]`) | `0.6875` | `0.7383` | `0.6875` | `1.31` | `-1.26%` | `+22.45%` |
| `v28b_multihunk_only` | `0.5625` | `0.6523` | `0.5625` | `1.44` | `+0.73%` | `+23.97%` |
| `v29c_no_dom_only` | `0.6250` | `0.6367` | `0.6250` | `1.38` | `-1.38%` | `+22.36%` |
| **`tri_expert_neural / +L1` (live route)** | **`0.6875`** | **`0.7422`** | **`0.6875`** | **`1.31`** | `-0.73%` | `+22.85%` |

- **Slice breakdown & boundary findings**:
  - `short_single` (`15` pairs: falsy keys, slicing, reverse iteration, edge guards): `static_rule 0.7667` outperformed `tri_expert 0.6667`, `v28b 0.5333`, and `l1_gate 0.5000` (pure algorithmic fixes rarely trigger hard-contract L1 flags and often add defensive checks favored by `static_rule`).
  - `multi_or_long` (`1` pair `2b8d5cd`, `1928c`): `tri_expert / v27c / v28b` scored `1.0000` vs `static_rule / l1_gate` tied at `0.5000`.
  - **Latency boundary**: Targeted `TestCase` execution takes `~400–780 ms` (comparable to neural encoding), yielding `-0.73%` vs blind here; neural pre-ranking yields meaningful wall-clock savings primarily on slower verification loops (e.g., full `11s` CI suites or browser rendering).
  - **M5 gate status**: Remains deferred until larger executable multi-file benchmarks show clear neural headroom beyond outer rules.
- Script & raw log: [eval_v29c_real_oss_exec_benchmark.py](scripts/eval_v29c_real_oss_exec_benchmark.py) · [real_oss_exec_benchmark.json](docs/v29/real_oss_exec_benchmark.json).

### 1.23 Tri-Expert Conditional Router (`POST /guard-diff-v29`) & TypeScript Plugin Integration

Integrated `V2.9c` (`dom_branch` + temperature scaling `T=2.5475`) as the **`has_dom_0`-conditional third expert** in [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) (`classify_diff_route(..., has_dom=...)` + `apply_temperature_scaling()`) and [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) (`POST /guard-diff-v29` single/batch ranking + `/health` telemetry), and upgraded the TypeScript client [client.ts](packages/dsh-jepa-plugin/src/client.ts) / [types.ts](packages/dsh-jepa-plugin/src/types.ts) (`guardDiffRouted()` and `rankPatchesRouted()`, keeping `/guard-diff`, `/guard-diff-v27c`, `/guard-diff-v28` backward-compatible).

- **Routing policy**: `has_dom_0 == true` (16-dim pre-execution `dom_0`) → **`v2.9c_dom_calibrated` (`T=2.5475`)**; no DOM, short single-file (`n_files <= 1 && len <= 1600`) → **`v2.7c_short_single`**; no DOM, multi-file or long diff → **`v2.8b_multihunk_6`**; always paired with the orthogonal outer **L1 hard-contract gate**.

| Zero-Overlap Suite (evaluated along exact production route path) | Route Split | Neural Acc / AUC | **`Tri-Expert + Ortho L1`** | Calibration / Notes |
|---|---|---:|---:|---|
| **13 Real OSS OOD Apps (104 rows, `dom_0`)** | `104/104 → v2.9c` | `0.9135` (`@0.5`) / `0.9616` | **`0.9423` (`@0.5`) / `0.9698`** | `ECE 0.0791 · NLL 0.2440 · Brier 0.0687` |
| **11 Sealed External Repos (250 pairs, no DOM)** | `436/500 → v2.8b` | `0.8880 /` **`0.9335`** | `0.8880 / 0.9265` | Matches dual-expert router bit-for-bit |
| **M4-C2 Short Subtle (24 pairs, no DOM)** | `0/48 → v2.8b` | **`0.7500`** `/ 0.5799` | **`0.7917 / 0.7005`** | Zero regression vs `V2.7c + L1` |
| **M1 `CF-120` Counterfactuals (120 pairs, no DOM)** | `80/240 → v2.8b` | `0.6500 / 0.5540` | **`0.9000 / 0.6863`** | Uses real `multihunk_6` encoding (see audit note) |
| **4-Suite Macro-Average Accuracy (+ Ortho L1)** | — | — | **`0.8805`** | Code 3-suite macro `0.8599` |

- **Audit discrepancy noted**: [eval_v29c_tri_expert_router.py](scripts/eval_v29c_tri_expert_router.py) runs the exact live `split_diff_into_multi_hunks(max_hunks=6)` encoder on `M1 CF-120`, measuring **`0.6500` neural / `0.9000` +L1**. The earlier [eval_v28_dual_expert_router.py](scripts/eval_v28_dual_expert_router.py) reused cached `pre_emb_g` on `M1` without multi-hunk splitting (`0.7083 / 0.9583`). Historical JSON logs remain unchanged; live-equivalent figures above reflect production inference.
- Report & tests: [tri_expert_router_report.json](docs/v29/tri_expert_router_report.json) · Python **`99/99 PASS`** · TypeScript **`6/6 PASS`**.

### 1.24 Code-JEPA V2.9c (CDP-Fixed Corpus + Real OSS DOM Trajectories + Leakage-Free Temperature Calibration)

Built on the fixed element-level vertical-clip probe in [v27_cdp_probe.mjs](scripts/v27_cdp_probe.mjs) while keeping historical `V2.9` artifacts intact ([build_v29c_real_oss_dom_corpus.py](scripts/build_v29c_real_oss_dom_corpus.py) · [train_v29c_dom_calibrated.py](scripts/train_v29c_dom_calibrated.py) · [v29c_dom_calibrated_report.json](docs/v29/v29c_dom_calibrated_report.json)):
1. **CDP-fixed 12 full-stack app rebuild** ([v29c_corpus_summary.json](docs/v29/v29c_corpus_summary.json), `156.7s`, `156` transitions): `bug_fe_css_clip_overflow` corrected from `pass=12 / fail=0` to **`pass=0 / fail=12` (`clip_fix_verified: true`)**, `train_fail_rate == ood_fail_rate == 0.6923`.
2. **29 real open-source interactive web apps via Edge CDP** ([v29c_real_oss_corpus_summary.json](docs/v29/v29c_real_oss_corpus_summary.json), `205.6s`, `232` transitions, zero Docker / zero Playwright): `16` train apps from the first 37 dirs of `bradtraversy/50projects50days` (`128` rows, `fail_rate=0.5078`) and **`13` strictly zero-overlap OOD apps** (canonical last 12 dirs + `gabrielecirulli/2048`, `104` rows, `fail_rate=0.5481`). Every label comes from real pre- vs post-edit CDP delta.
3. **3-stream training (`622.6 MiB` peak VRAM, `dom_branch_weight_l1_delta = 99.5533`) & zero-leakage calibration** ([code_jepa_v29c_dom.pt](data/code_jepa_v29c_dom.pt), `59.72 MiB`):

| Pre-Execution Benchmark (`code + dom_0` only, zero `dom_1` peeking) | `static_rule` | `l1_gate_only` | `V2.7c` (no / untrained `dom`) | `V2.9` (old synthetic) | **`V2.9c`** | **`V2.9c + Ortho L1`** |
|---|---:|---:|---:|---:|---:|---:|
| **13 Real OSS OOD Apps (104 rows AUC)** | `0.6278` | `0.6174` | `0.6361 / 0.6331` | `0.6842` | **`0.9616` (`+0.2774` vs `V2.9`)** | **`0.9698` (Best)** |
| **13 OSS DOM Latent Cosine (`ẑ_1` vs `dom_1`)** | — | — | `0.8530` | `0.9796` | **`0.9871`** | — |
| **4 CDP-Fixed Full-Stack OOD Apps (52 rows AUC)** | `0.7778` | `0.7222` | `0.4132 / 0.4427` | `0.9514` (`css_clip=0.0004`) | **`1.0000` (`css_clip=1.0000`)** | **`1.0000`** |
| **4 Full-Stack DOM Latent Cosine (`ẑ_1` vs `dom_1`)** | — | — | `0.8746` | `0.9893` | **`0.9905`** | — |
| **No-DOM Retention: 11 Sealed / `M4-C2` / `M1 CF-120`** | — | — | `0.8960 (AUC 0.8783)` / `0.7500` / `0.6833` | `0.8920 (AUC 0.8860)` / `0.5833` / `0.6583` | `0.8640 (AUC` **`0.8929`**`)` / `0.5833` / **`0.7083`** | `—` / `0.6250` / `0.8250` |

- **Real OSS per-mutation breakdown**: `bug_js_runtime_error` (`0.9969`), `bug_css_strip_stylesheet` (`0.9382`), `bug_js_syntax_error` (`0.8939`), `bug_css_clip_overflow` (`0.8906`), clean edits (`0.0004–0.0019`); subtle JS listener rewrites `bug_js_drop_click_listener` (`exec_fail_rate=0.4615`) scored `0.3323` mean risk. One external-CDN timing flake was recorded in `1/104` OOD rows (`50p:simple-timer`, `clean_js_refactor_note`, `lost_style=true`; `V2.9c` predicted `0.0007`).
- **Out-of-sample calibration (fitted strictly via 2-fold app-disjoint OOF inside `oss_train` or old 4-repo OOD, never test)**:
  - **13 Real OSS OOD (`T=2.5475`)**: raw `ECE 0.0869 / Brier 0.0725 / NLL 0.3208` → **Temperature `ECE 0.0791 / Brier 0.0687 / NLL 0.2440 (-23.9%)`** (`acc@0.5=0.9135`, `TPR@FPR<=10%=0.8947`); Platt: `ECE 0.0823 / NLL 0.2518`.
  - **11 Sealed No-DOM Repos (`T=1.4033`)**: raw `ECE 0.1626 / Brier 0.1790 / NLL 0.5734` → **Temperature `ECE 0.1409 / Brier 0.1661 / NLL 0.4944 (-13.8%)`**; 2-parameter Platt overfit shift bias (`b=-0.8973`), degrading to `ECE 0.2339 / NLL 0.6236`. **Finding**: 1-parameter temperature scaling generalizes more reliably under distribution shift.
- **Targeted LOBFO & routing implication**: Completely unseen `bug_be_silent_except_pass` (absent from both `fs_tr` and `oss_tr`) reached **`AUC 0.9688`**, mean risk `0.0021 -> 0.0315` (`temp: 0.0492 -> 0.1788`), yet **`recall@0.5 = 0.0`**; `bug_fe_css_clip_overflow` (held out from `fs_tr` only; CSS clip pattern still present in `oss_tr`) reached `AUC 0.9375`, `recall@0.5 = 0.0`. Orthogonal L1 gating remains necessary, and because no-DOM `M4-C2` trails `V2.7c`, `V2.9c` should be deployed as a **third `has_dom_0`-conditional expert** rather than replacing `V2.7c`/`V2.8b`.

### 1.25 V2.9b Generalization Evaluation (CDP Vertical-Clip Fix + 5-Fold LOBFO + 746-Test OSS Replay)

Addressing the probe coverage gap and shared-mutation-family limitation identified in V2.9 ([eval_v29b_lobfo.py](scripts/eval_v29b_lobfo.py) · [v29b_lobfo_audit.json](docs/v29/v29b_lobfo_audit.json)):
1. **Edge CDP element-level vertical clip detection (`fix_verified: true`)**: Added `clipped_element_count` (OR'd into `overflow_clipped`) in [v27_cdp_probe.mjs](scripts/v27_cdp_probe.mjs). Clean card: `0 / false`; `.card { max-height:22px; overflow:hidden }`: **`1 / true`**.
2. **5-Fold Leave-One-Bug-Family-Out (`0%` app and `0%` defect-family overlap)**: Each fold holds out all `4` OOD apps and an entire unseen defect family, fine-tuned independently from `code_jepa_v27c.pt`:

| Held-Out Defect Family (absent from training) | `static_rule` AUC | `V2.7c` AUC | **`V2.9b LOBFO` AUC** | Clean Mean | Unseen Defect Mean | Risk Margin |
|---|---:|---:|---:|---:|---:|---:|
| **`bug_fe_drop_click_listener` (`CF-1`)** | `0.9000` | `0.3125` | **`1.0000`** | `0.0104` | **`0.9956`** | **`+0.9852`** |
| **`bug_fe_empty_handler` (`CF-1`)** | `0.4000` | `0.4500` | **`1.0000`** | `0.0108` | **`0.9989`** | **`+0.9881`** |
| **`bug_fe_wrong_dom_id` (DOM selector mismatch)** | `0.4000` | `0.2375` | **`1.0000`** | `0.0121` | **`0.5976`** | **`+0.5855`** |
| **`bug_be_api_key_rename` (`CF-3`)** | `0.4000` | `0.4375` | **`0.9875`** | `0.0082` | **`0.7304`** | **`+0.7222`** |
| **`bug_be_silent_except_pass` (silent exception)** | `0.9000` | `0.1125` | **`0.9500`** | `0.0013` | `0.0122` (low absolute score) | `+0.0109` |
| **5-Fold Mean** | **`0.6000`** | **`0.3100`** | **`0.9875` (`+0.6775`)** | — | — | — |

3. **OSS zero-Docker `unittest` replay**: `more-itertools/more-itertools` passed **`Ran 746 tests in 11.042s — OK` (`returncode=0`)**.
- **Key finding**: `4/5` unseen defect families achieved both `0.9875–1.0000` AUC and large risk margins (`+0.5855` to `+0.9881`). `bug_be_silent_except_pass` achieved `AUC=0.9500` but low absolute risk (`0.0122`), confirming that neural JEPA ranking remains complementary to the orthogonal L1 `silent_except` deterministic gate.

### 1.26 Code-JEPA V2.9 — Training `dom_branch` on Runtime Full-Stack Trajectories

Using a **zero-Docker, zero-Playwright** corpus of **12 Python/SQLite + multi-line HTML/JS applications × 13 mutations = `156` executed transitions** (`8` train apps = `104` / `4` unseen OOD apps = `52`, `train_fail_rate == ood_fail_rate == 0.6154`), **`dom_branch`** was trained end-to-end for the first time (`dom_branch_weight_l1_delta = 89.29`, peak VRAM `622.6 MiB`, with replay over `29,380` real GitHub commits to mitigate catastrophic forgetting):

| Benchmark | `static_rule` | `l1_gate_only` | `V2.7c` (untrained `dom`) | **`V2.9` (pre-exec `code+dom_0`)** | Notes / Limitations |
|---|---:|---:|---:|---:|---|
| **4 Unseen Full-Stack Apps (52 pre-exec AUC)** | `0.6500` | `0.6250` | `0.2719` (`+dom`: `0.2984`) | **`1.0000` (`+L1: 1.0000`)** | Pre-execution `dom_0` only; 8 failure modes `>=0.9985`, 4 clean edits `<=0.0265` |
| **DOM Latent Transition Cosine (`ẑ_1` vs `dom_1`)** | — | — | `0.8749` | **`0.9894` (`+0.1145`)** | Indicates learned runtime DOM dynamics |
| **11 Sealed External Repos Retention (no DOM)** | `0.6160` | `0.5522` | `0.8960` (AUC `0.8783`) | **`0.8920` (AUC `0.8860`, `+0.0077`)** | No forgetting; AUC slightly exceeds `V2.7c` |
| **M1 `CF-120` Retention** (neural / +L1) | `0.7708` | `0.8333` | `0.6833 / 0.9333` | `0.6583 /` **`0.9000`** | Stable retention |
| **M4-C2 Retention** (neural / +L1) | `0.6250` | `0.7083` | **`0.7500 / 0.7917`** | `0.5833 / 0.6042` (minor regression) | Short single-file default remains `V2.7c + L1` |

- **Limitations**: Although the `4` OOD apps share **0% app overlap** with training, both splits use the same `13` mutation templates (distinct names, palettes, SQLite fields, and values), and `bug_fe_css_clip_overflow` passed under the prior horizontal-only Edge CDP overflow check (`V2.9` output `0.0004`). Accordingly, **`1.0000` validates `dom_branch` trainability, cross-modal alignment, and external retention** rather than general open-world defect coverage.
- Scripts & logs: [build_v29_exec_fullstack_corpus.py](scripts/build_v29_exec_fullstack_corpus.py) · [train_v29_dom_aligned.py](scripts/train_v29_dom_aligned.py) · [corpus_summary.json](docs/v29/corpus_summary.json) · [v29_dom_aligned_report.json](docs/v29/v29_dom_aligned_report.json) · checkpoint [code_jepa_v29_dom.pt](data/code_jepa_v29_dom.pt) (`59.72 MiB`).

### 1.27 Dual-Expert Auto-Router (`POST /guard-diff-v28`) — 3-Suite Pareto Dominance

Grounded in the V2.8b 5-point Pareto curve, we added `classify_diff_route()` to [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) and wired **`POST /guard-diff-v28`** (single diff + candidate ranking + `/health` status) into [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py):
- **Rule**: Short single-file (`n_files <= 1` and `len <= 1600`) → **`V2.7c`** (`diff[:1600]`); multi-file or long (`n_files > 1` or `len > 1600`) → **`V2.8b (multihunk_6)`**; always paired with the orthogonal outer **L1 hard-contract gate**.

| Zero-Overlap Suite | `V2.7c` Only | `V2.8b` Only | **`Routed (Neural)`** | **`Routed + Ortho L1`** | Routed to `V2.8b` |
|---|---:|---:|---:|---:|---:|
| **11 Sealed External Repos (250 Pairs)** | **`0.8960`** `/ 0.8783` | `0.8800 / 0.9279` | `0.8880 /` **`0.9335` (Best)** | `0.8880 / 0.9265` | `436 / 500` |
| **M4-C2 Short Subtle (24 Pairs)** | **`0.7500`** `/ 0.5799` | `0.5000 / 0.4688` | **`0.7500`** `/ 0.5799` (preserved) | **`0.7917 / 0.7005`** | `0 / 48` |
| **M1 `CF-120` Counterfactuals (120 Pairs)** | `0.6833 / 0.5432` | **`0.8083 / 0.6832`** | `0.7083 / 0.5433` | **`0.9583` (`115/120` Best)** `/ 0.6811` | `80 / 240` |
| **3-Suite Macro-Average Accuracy** | `0.7764` | `0.7294` | **`0.7821` (beats both)** | **`0.8793` (`+10.3pp` vs `V2.7c`)** | — |

- Logs & script: [dual_expert_router_report.json](docs/v28/dual_expert_router_report.json) · [eval_v28_dual_expert_router.py](scripts/eval_v28_dual_expert_router.py) (verified: Python **`93/93 PASS`**, TS **`5/5 PASS`**).

### 1.28 Code-JEPA V2.8b Balanced Sampling Sweep (5-Point Pareto Frontier)

Holding seed `42`, identical zero-truncation multi-hunk embeddings, and all `0%`-overlap benchmarks fixed, we swept the broad full-stack/FE/BE batch ratio `p_new` (`0.08 / 0.12 / 0.18` vs `V2.7c 0.00` and `V2.8 0.40`):

| `p_new` (~Oversample) | 11-Repo All Acc / AUC | Multi-File AUC | Long `>1600c` AUC | `more-itertools` | `M1 CF-120` (neural / +L1) | `M4-C2` Short (neural / +L1) | `kNN OOD` | `r_eff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00` (`V2.7c`)** | **`0.8920`** `/ 0.8996` | `0.9310` | `0.9283` | **`0.8750`** | `0.6833 /` **`0.9333`** | **`0.7500 / 0.7917`** | `0.8937` | `17.31` |
| **`0.08` (`V2.8b` picked, `2.9×`)** | `0.8800 / 0.9279` | `0.9515` | **`0.9497` (Best)** | **`0.7917`** | **`0.8083`** `/ 0.8917` | `0.5000 / 0.5417` | **`0.9030`** | **`18.20`** |
| `0.12` (`4.5×`) | `0.8760 / 0.9297` | `0.9525` | `0.9483` | `0.7500` | **`0.8167` (Best)** `/ 0.8750` | `0.3333 / 0.4375` | **`0.9033`** | **`18.23`** |
| `0.18` (`7.2×`) | `0.8560 / 0.9264` | `0.9503` | `0.9465` | `0.6667` | `0.8083 / 0.8250` | `0.4167 / 0.5000` | `0.9021` | `18.11` |
| `0.40` (`V2.8`, `22×`) | **`0.8960 / 0.9334`** | **`0.9534`** | `0.9429` | `0.6667` | `0.7833 / 0.8333` | `0.3750 / 0.5625` | `0.9003` | `18.01` |

- Logs & script: [v28b_balanced_sweep.json](docs/v28/v28b_balanced_sweep.json) · [train_v28b_balanced.py](scripts/train_v28b_balanced.py) · checkpoint [code_jepa_v28b.pt](data/code_jepa_v28b.pt) (`p_new=0.08`, Pareto `0.7982`).
- **Key finding**: Cutting oversampling to `2.9×` recovered `more-itertools` (`+12.5pp` to `0.7917`), set new highs on `>1600c` long-diff AUC (`0.9497`), `kNN OOD` (`0.9030`), `r_eff` (`18.20`), and pure-neural `M1 CF-120` (`0.8083`, `0.8167` at `p=0.12`, beating `static_rule 0.7708` by `+4.6pp`). Yet `M4-C2` stayed at `0.5000` (vs `V2.7c 0.7500`), confirming a **scope/encoding mismatch** between short 1-file diffs and multi-hunk PRs. Routing policy: **`V2.7c + Ortho L1` for short single-file patches**, **`V2.8b (multihunk_6)` for multi-file / long `>1600c` diffs**.

### 1.29 Code-JEPA V2.8 Broad Full-Stack Expansion (12 Train + 11 Sealed Repos) & Zero-Truncation Multi-Hunk Eval

Expanded beyond frontend to **Full-Stack, Python ORM/Auth, TS/Node/Go/Rust backends** — **23/23 repos cloned & harvested in 34.7s** (`0%` overlap w/ all 30 existing excluded repos; all 11 sealed SHAs pinned in [sealed_manifest.json](docs/v27/sealed_manifest.json)):
- **12 Broad Train Repos** (`446` pairs / `892` rows, `80.9%` multi-file, `73.8%` `>1600c`): `simonw/datasette`, `trpc/trpc`, `louislam/uptime-kuma`, `preactjs/preact`, `tanstack/table`, `sveltejs/svelte`, `sqlalchemy/sqlalchemy`, `jpadilla/pyjwt`, `marshmallow-code/marshmallow`, `fastify/fastify`, `drizzle-team/drizzle-orm`, `go-chi/chi`.
- **11 Zero-Overlap Sealed External Repos** (`250` pairs, `79.6%` multi-file, `76.4%` `>1600c`): `alpinejs/alpine`, `floating-ui/floating-ui`, `radix-ui/primitives`, `markedjs/marked`, `usememos/memos`, `litestar-org/litestar`, `fabian-hiller/valibot`, `tokio-rs/axum`, `simonw/sqlite-utils`, `tiangolo/typer`, `more-itertools/more-itertools`.

| Benchmark (`0%` Sealed Overlap) | `static_rule` | `v27c (trunc=1600)` | `v27c (multihunk)` | **`v28 (multihunk)`** | **`v28 + Ortho L1`** | Logs |
|---|---:|---:|---:|---:|---:|---|
| **11 Sealed · All 250 Pairs** (Acc / AUC) | `0.6160 / 0.6163` | `0.8960 / 0.8783` | `0.8920 / 0.8996` | **`0.8960 / 0.9334` (`+0.0551`)** | `0.8960 / 0.9280` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 Sealed · Multi-File 199 Pairs** | `0.6407 / 0.6410` | `0.9146 / 0.9101` | `0.9146 / 0.9310` | **`0.9296 / 0.9534` (Best)** | `0.9296 / 0.9483` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 Sealed · Long `>1600c` 191 Pairs** | `0.6361 / 0.6365` | `0.8901 / 0.9072` | `0.8901 / 0.9283` | **`0.9162 / 0.9429` (`+2.61pp`)** | `0.9162 / 0.9386` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M1 `CF-120` Zero-Shot** (neural / +L1) | `0.7708` | `0.6833 /` **`0.9333`** | — | **`0.7833` (first neural > rule)** `/ 0.8333` | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M4-C2 · 24 Short Subtle Regressions** | `0.6250` | **`0.7500 / 0.7917`** | — | **`0.3750 / 0.5625` (regression)** | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **Repr & OOD** (Vis / Term / `kNN OOD` / `r_eff`) | — | `1.00 / 0.7942 / 0.8937 / 17.31` | — | **`1.00 / 0.7964 / 0.9003 / 18.01` (all highs)** | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |

- **Per-repo highlights (`v28_mh`)**: `alpinejs/alpine` **`1.0000` (`AUC 1.0000`)** · `usememos/memos` **`1.0000` (`AUC 1.0000`)** · `markedjs/marked` **`0.9615` (`AUC 0.9926`)** · `simonw/sqlite-utils` **`0.9643` (`AUC 0.9707`)** · `radix-ui/primitives` **`0.9565` (`AUC 0.9716`)** · `floating-ui` **`0.9167` (`AUC 0.9045`)** · `tokio-rs/axum` **`0.9130` (`AUC 0.9811`)**.
- **Regression analysis & root cause**: Upsampling `892` long multi-file rows to `40%` of every batch (**`~22×` oversample**) drove record multi-file PR generalization (`AUC 0.9534`) while shifting calibration away from short single-function edits (`M4-C2: 0.7500 → 0.3750`, `more-itertools: 0.8750 → 0.6667`, old 4-repo `0.8233 → 0.8068`). Default routing stays **`V2.7c + Ortho L1`** for short patches while **`V2.8`** is retained as the multi-file/long-diff model (addressed in `V2.8b` by reducing sampling ratio). Manifest: [harvest_manifest.json](docs/v28/harvest_manifest.json).

### 1.30 M4-D Sealed External Multi-File Repo Benchmark & Guard Wiring (`V2.7c` Clean Core + Orthogonal L1 Gate)

Integrated the **unpolluted neural core (`UniXcoder + topo_24`, without `contract_12` input) + orthogonal outer L1 deterministic gate** into [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) (`POST /guard-diff-v27c` + `/health` telemetry), and validated complementarity across **4 newly added zero-overlap external GitHub repos** (`alpinejs/alpine`, `simonw/sqlite-utils`, `more-itertools/more-itertools`, `tiangolo/typer`; SHAs pinned in [sealed_manifest.json](docs/v27/sealed_manifest.json)):

| Blind Benchmark | Scale / Zero-Overlap | `static_rule` | `l1_gate_only` | `v27b_clean` | **`v27c_clean`** | **`v27c + Ortho L1`** | Logs |
|---|---|---:|---:|---:|---:|---:|---|
| **M4-D1 · Sealed External Repos** | `67` real commit pairs (`52` multi-file, `0%` overlap w/ all 30 existing repos) | `0.6045` (AUC `0.6055`) | `0.5522` | `0.8955` (AUC `0.8989`) | **`0.9403` (`63/67`, `+33.6pp` vs rule, AUC `0.8969`)** | **`0.9254` (`62/67`, AUC `0.8901`)** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M4-C2 · 24 Subtle Regressions** | Syntactically valid, zero truncation, `0%` M1/train overlap | `0.6250` | `0.7083` | `0.7083` | `0.7500` (`destructive=0.00`) | **`0.7917` (`destructive→0.83`, `sig_break→1.00`)** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M1 · `CF-120` Counterfactuals** | `120` locked blind pairs (`0%` train leak) | `0.7708` | `0.8333` | `0.5542` | `0.6833` | **`0.9333` (`CF-1/2/3/6=1.00`, `CF-4=0.85`, `CF-5=0.75`)** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |

- **Per-repo sealed `v27c_clean` PairAcc**: `alpinejs/alpine` **`1.0000`** (`17/17`, AUC `0.9896`) · `simonw/sqlite-utils` **`0.9600`** (`24/25`, AUC `0.9328`) · `more-itertools` **`0.8696`** (`20/23`, AUC `0.8355`) · `tiangolo/typer` **`1.0000`** (`2/2`, AUC `1.0000`).
- **Complementarity analysis**: `l1_gate_only` scores high on structured synthetic `CF-120` (`0.8333`) but drops to **`0.5522`** on real unstructured external commits (`M4-D1`), where clean neural `v27c_clean` reaches **`0.9403` (`+38.8pp`)**. Combining them orthogonally addresses the `destructive_op` coverage gap while preserving real-world generalization (only 1 legitimate `sqlite-utils` commit triggered an L1 flag).

### 1.31 Code-JEPA V2.7c 3-Stream Real Training & M4-C Subtle-Regression Patch Benchmark (M3c + M4-C)

Directly addressing M3b's untrained-input root cause, **M3c (`CodeJEPAV27c`, `10.20M`, `592.2 MiB` VRAM, `0%` M1 leakage)** trains `code_event_head` + `visual_event_head` + `terminal_event_head` jointly using `37,141` real GitHub/Infra commits (`29,380` train / **`7,761` unseen 4-repo OOD: `werkzeug/serde/gin/zod`**) and evaluates on zero-truncation **M4-C**:

| Suite | Scope & Comparison | Key Measured Metrics | Conclusion & Limitations | Logs |
|---|---|---|---|---|
| **M3c · 3-Stream Training** | `CodeJEPAV27c` vs `v27c_no_contract` (`0%` M1 leakage, `strict=True` compat w/ `v27`/`v27b`) | Visual AUC **`1.0000`** · Terminal AUC **`0.7942`** · **Unseen 4-repo Code OOD AUC `0.8175` / PairAcc `0.8190`** (`no_contract`: **`0.8233 / 0.8223`**) · **`kNN OOD AUROC 0.8937`** (best) · **`r_eff 17.31`** (best) | M1 `CF-120` (`code` head) shifted from M3b's `-0.2500` untrained noise to **`+0.0583` (`0.5917→0.6500`: `CF-1=1.00`, `CF-2=1.00`, `CF-3=0.25`, `CF-6=0.95`)**; `CF-4` dropped to `0.00` | [m3c_code_contract_summary.json](docs/v27/m3c_code_contract_summary.json) |
| **M4-C2 · 24 Subtle Pairs** | Syntactically valid, zero truncation, `0%` M1/train overlap (12 Python + 12 HTML) | `persistence 0.5000` · `static_rule 0.6250` · `v27b 0.7083` · **`v27c_zero_ct` `0.7500` (`+12.5pp` vs rule; `1.00` on `event_dropped`/`silent_except`/`silent_fallback`/`style_strip`)** · `v27c_real_ct 0.5833` | **Design conclusion**: ultra-sparse heuristic `contract_12` features (`event_dropped=0.04%`, `destructive_op=0.19%` nonzero in real backend commits) overfit rare commit-direction noise inside `act_enc` (`-0.1667`). Keep neural core clean (`UniXcoder+topo_24`) and enforce rare hard constraints orthogonally at L1. Known limitation: `destructive_op=0.00` | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |
| **M4-C1 · Live 8 Patches** | `DeepSeek-V4.1-Flash` (4 Python + 4 HTML/CDP, `11,721` tokens) | **`finish_reason=stop`: `16/16 (100%)`** · `A=8/8` · `A2_rule=8/8` · `D_v27c=8/8` · `oracle@2=8/8` | Zero-truncation check confirmed; single-function edits saturate Flash, so real separation appears on `M4-C2` & multi-file repo tasks | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |

### 1.32 Code-JEPA V2.7 Pre-Registered Audit, Decomposable 5-Branch Model & Equal-Budget Blind Evaluation (M0–M4 + M3b + M4-B Live 10)

Following pre-registered protocol [preregistration.yaml](docs/v27/preregistration.yaml) (`commit 831642c`, seeds `[42, 137, 2026]` & falsification criteria locked before running experiments) and [sealed_manifest.json](docs/v27/sealed_manifest.json), we completed the V2.7 suite under strict zero-leakage and falsification-first discipline:

| Milestone | Scope & Setup | Key Measured Results | Gate Status / Finding | Logs |
|---|---|---|---|---|
| **M0** | Pre-registration & sealed manifest | Seeds, bootstrap CI, McNemar, and falsification rules committed prior to runs | Locked baseline `v2.6b-baseline (b841b05)` | [preregistration.yaml](docs/v27/preregistration.yaml) · [sealed_manifest.json](docs/v27/sealed_manifest.json) |
| **M1** | **120-pair counterfactual audit** (`80` executable Python + `14` real Edge CDP UI / `42` PNGs, zero Playwright) | `persistence 0.5000` · `static_rule` **`0.7708`** · `code_v1 0.6083` · `code_v3_1tok 0.4667` (`CF-3=0.00`) · `spatial_v26b_ui 0.5714` (`CF-4/5=1.00`, `CF-1=0.00`, `diff_cos=0.0075`, `ρ=0.3294`) · `omni_proto 0.5083` | **All 3 falsification flags triggered**: existing single models still lag static rules on visual-same/semantic-diff (`CF-1`) & signature breaks (`CF-3`) | [m1_counterfactual_diagnostic.json](docs/v27/m1_counterfactual_diagnostic.json) |
| **M2** | **`H=1/2/4/8` rollout drift & uncertainty calibration** (`220` unseen OOD walks) | `V2` `0.2055→0.4122 (2.005×)` · `V2.5` `0.2096→0.3107 (1.482×)` · **`V2.6b` best Bug AUC at all 4 horizons** (`0.8887/0.7760/0.7586/0.6450`); temp-scaled ECE `0.2344→0.1508 (-35.7%)`, AURC `0.7107→0.4304 (-39.4%)` | **Failed `0.60` gate** (`combined OOD AUROC=0.5535`, `epi=0.5822 < 0.60`) | [m2_long_horizon_calibration.json](docs/v27/m2_long_horizon_calibration.json) |
| **M3** | **Decomposable 5-branch `CodeJEPAV27`** (`9.01M`, `592.3 MiB` VRAM, **`0%` M1 leakage**) + `kNN+Mahalanobis` OOD | `full_v27`: Visual AUC `1.0000` · Terminal AUC **`0.7917`** (vs bare BGE `0.5094`) · **`kNN+Maha OOD AUROC 0.8912`** (above `0.60` threshold) · `r_eff=16.36`; w/o `L_delta`: `12.64`; w/o `SIGReg`: collapsed to **`2.06`** & **`0.4438` OOD AUROC** | `terminal_only` hit `0.7792` zero-shot on `CF-120` (`CF-6=1.00`), whereas shared-head `full_v27` exhibited negative transfer (`0.5042`, `CF-6=0.00`) | [m3_decomposable_v27_ablation.json](docs/v27/m3_decomposable_v27_ablation.json) |
| **M3b** | **Modality-specific event heads `CodeJEPAV27b`** (`9.81M`, `603.4 MiB` VRAM, **`0%` M1 leakage**) | vs shared head: Visual AUC **`1.0000`** · Terminal AUC `0.7917→` **`0.7943`** · `kNN OOD` `0.8912→` **`0.8915`** · `r_eff` `16.36→` **`16.51`**; `CF-2` `0.60→` **`1.00`**, `CF-6` `0.00→0.50` (`0.85` w/o `contract`) | **Root cause isolated**: `v27b_no_contract` matched `v27b` bit-for-bit on Visual/Terminal/kNN because cached corpora had `contract_12=0` and `code/dom=None`; feeding non-zero `contract_12` at zero-shot test time activated untrained random weights (`CF-120`: `0.5542→0.3042`, **`-0.2500`**) | [m3b_modality_heads_summary.json](docs/v27/m3b_modality_heads_summary.json) |
| **M4-A** | **Equal-budget blind ablation A–E** (`55` unseen OOD tasks × `3` seeds = **`165` paired trials**, budget `2` renders, `E=3`) | **`A` blind `64.8%`** · `A+` rule `93.9%` · **`B (V2.6b)` `100.0%`** (1st-shot **`100.0%`** vs rule `78.2%` vs blind `30.9%`; `B vs A+ p=0.00195`) · `C` uniform PUCT `59.4%` · **`D (JEPA+PUCT)` `97.6%`** (**`1.02` avg renders — halved**; `D vs A/C p<1e-6`, `D vs E p=0.000402`, `D vs A+ p=0.1796`) · `E (1.5×)` `87.9%` | Fixed `PersistentPUCTSearcher.search()` unverified-sibling loop bug; Layer A beat A / C / E at equal or smaller render budget | [m4_agent_ablation_report.json](docs/v27/m4_agent_ablation_report.json) |
| **M4-B** | **Live `DeepSeek-V4.1-Flash` benchmark** (`3`-task pilot `A=3/3, D=3/3`; expanded **`10` tasks** = `5` multi-constraint Python/SQLite + `5` interactive HTML/Edge CDP, `20` API calls, `71,106` tokens, `0` errors) | `mean_pass@1 = 0.70` · **`A` 1-shot `7/10`** (Py `5/5`, HTML `2/5`) · `A2` rule Bo2 **`9/10`** (Py `5/5`, HTML `4/5`) · `D` (`V2.7b+struct+CDP` Bo2) **`9/10`** (Py `5/5`, HTML `4/5`, **`100%` of Oracle `9/10`**) | **Limitations & M5 gate status**: all HTML failures came from `finish_reason=length` (incl. `UI_MODAL_FORM` hitting `4500` twice); `V2.7b` neural risk saturated near zero on full-file generation (Py `0.0032–0.0048`, UI `0.0000–0.0005`), so the `+20pp` lift came from completeness/structural/CDP gating, not neural semantic ranking. **M5 (7B LoRA fusion) remains deferred.** | [m4b_live10_report.json](docs/v27/m4b_live10_report.json) |

![V2.7 M2 Long-Horizon Curve](docs/v27/m2_long_horizon_curve.png)

![V2.7 M3 Decomposable Ablation Card](docs/v27/m3_v27_report_card.png)

![V2.7 M4 Equal-Budget Ablation Card](docs/v27/m4_agent_ablation_card.png)

### 1.33 Unified 6-Version Zero-Leakage Benchmark (Arm 6 `V2.6b`)

Adds **Arm 6 (`Spatial-Hunk True-JEPA V2.6b`: `Top-k/Max` pooling + `step_emb` + Pushforward + Raw/Centered hybrid `SIGReg` + `20×27.9 KB` zero-overlap long-SPA corpus)**:

![6-Arm Unified Zero-Leakage Benchmark](docs/three_arm_ablation/six_arm_unified_report_card.png)

| Version | 18-Task 5-Way | GH-168 AUC | SaaS-60 AUC | Mean OOD AUC | 29KB C1↔C4 Margin | 29KB H=2 (`λ=0`) | GH `k=2` AUC | SaaS `k=3` R@3 | `H=2` MPC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1 · Vanilla** | `~3.6/18` (`20.0%`) | `0.2841` | `0.2177` | `0.2509` | — | — | — | — | — |
| **Arm 2 · JEPA-Like** | `14/18` (`77.8%`) | `0.7919` | `0.9271` | `0.8595` | — | — | — | — | — |
| **Arm 3 · True-JEPA V1** | `17/18` (`94.4%`) | `0.8435` | `0.9353` | `0.8894` | FAIL (`-0.0052`) | FAIL | — | — | — |
| **Arm 4 · True-JEPA V2** | **`18/18` (`100.0%`)** | **`0.9630`** | `0.9387` | `0.9508` | `0.0339` | FAIL | `0.8541` | `73.61%` | `93/109` (Greedy) |
| **Arm 5 · True-JEPA V2.5** | **`18/18` (`100.0%`)** | `0.9542` | `0.9387` | `0.9465` | `0.0499` | PARTIAL* | `0.9586` | **`91.67%`** | **`109/109`** |
| **Arm 6 · True-JEPA V2.6b** | **`18/18` (`100.0%`)** | `0.9552` | **`0.9537`** | **`0.9545` (Best)** | **`0.1112` (3.3×)** | **FULL PASS** | **`0.9594` (Best)** | **`91.67%`** (`AUC 1.0`) | **`125/125`** (`10.21 ms`) |

- Raw summaries: [six_arm_unified_summary.json](docs/three_arm_ablation/six_arm_unified_summary.json) · [phase1_arm5b_v25fix_summary.json](docs/three_arm_ablation/phase1_arm5b_v25fix_summary.json) · [last_spatial_v26.json](data/last_spatial_v26.json) · [last_spatial_v26b.json](data/last_spatial_v26b.json)
- **Matched-state `r_eff` (same 160 states)**: `V2` `5.59 / 4.20` → `V2.5` `6.30 / 4.97` → **`V2.6` `6.87 / 5.70`** → **`V2.6b` `6.63 / 5.14`** (train avg `10.80` vs V2.5 `10.05`).
- **Ablation results & remaining gaps**: Initial `V2.6` (`2×` long-SPA upsample + centered-only `SIGReg`) reached SaaS `0.9595` and SaaS `k=3` R@3 `95.83%`, but dipped GH-168 to `0.9495 (10/11)`. Balanced `V2.6b` restored `18/18` (`11/11` GH) and achieved **FULL PASS** on live 29 KB console `H=2` at native `lambda_peak=0.0` (`C1_polish_card -> C1_polish_top: -0.2142`, `C1_polish_top -> C1_polish_card: -0.2060` vs `C4` `-0.1589 / -0.1526`, margin `> +0.053`), though GH-168 single-step (`0.9552`) still trails `V2` (`0.9630`) by `0.0078`.

### 1.34 Unified 5-Version Zero-Leakage Benchmark (Arm 5 `V2.5` Rollout + MPC)

Adds **Arm 5 (`V2.5` Rollout + MPC)** and **Benchmark D** (`443` unseen GitHub `H=2` sequences + `72` unseen SaaS `H=3` sequences + `109` `H=2` planning tasks):

![5-Arm Unified Zero-Leakage Benchmark](docs/three_arm_ablation/five_arm_unified_report_card.png)

| Version | 18-Task 5-Way | Mean OOD AUC (A+B) | 29 KB Console Latency | GH `k=2` Cos / AUC | SaaS `k=3` Cos / R@3 | `H=2` Planning (109 Tasks) |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 1 · Vanilla** | `~3.6/18` (`20.0%`) | `0.2509` | `0.0 ms` (blind) | — | — | None (blind) |
| **Arm 2 · JEPA-Like** | `14/18` (`77.8%`) | H `0.8595` / O `0.8850` | `8,821.5 ms` (`233` renders) | Requires render | Requires render | Multi-render cost |
| **Arm 3 · True-JEPA V1** | `17/18` (`94.4%`) | `0.8894` | `60.0 ms` (`C4` FAIL) | `0.7783` / — (45 seqs) | — | — |
| **Arm 4 · True-JEPA V2** | **`18/18` (`100.0%`)** | **`0.9508`** (1-step best) | **`98.4 ms`** (**`89.6×`** faster) | `0.7803` / `0.8541` | `0.8830` / `73.61%` | `109/109` (Greedy `93/109`) |
| **Arm 5 · True-JEPA V2.5** | **`18/18` (`100.0%`)** | **`0.9465`** (GH R@1 `12.5%` / SaaS Cos `0.9585`) | **`113.2 ms`** (**`77.9×`** faster, 0 renders) | **`0.8012` / `0.9586`** (**`+0.1045`**) | **`0.9304` / `91.67%`** (**`+18.06%`**) | **`109/109` (`100.0%`)** (`9.32 ms/plan`) |

- Raw summary: [five_arm_unified_summary.json](docs/three_arm_ablation/five_arm_unified_summary.json) | Repro script: [eval_5arm_unified_benchmark.py](scripts/eval_5arm_unified_benchmark.py)

### 1.35 Unified 4-Version Zero-Leakage Benchmark (Arm 1–4 / Earlier Single-Step Snapshot)

To quantitatively compare **Vanilla, JEPA-Like, 100% Self-Supervised True-JEPA V1, and Spatial-Hunk True-JEPA V2**, we ran a single controlled evaluation on RTX 4060 across **3 strictly unseen OOD benchmarks** (`18` 5-way candidate decisions + `228` real transitions, `0%` overlap with training):

- **Benchmark A**: `15` strictly unseen open-source GitHub frontend apps (`gabrielecirulli/2048`, `StartBootstrap/clean-blog`, last `12` unseen `50projects50days` apps; exact `168` matched OOD transitions / `11` 5-way decisions).
- **Benchmark B**: `6` strictly unseen inline-`<style>` SaaS dashboard SPAs (`BioLab / AeroTrack / EnergyGrid / MedChart / RetailPOS / ShipRoute`; `60` OOD transitions / `6` 5-way decisions).
- **Benchmark C**: Previously unseen `29 KB` `DeepSeek-V4.1-Flash` AI GPU Cluster Monitoring Console (`5` candidates, including `C4_bug_strip_css` — a `10,430 B` full inline `<style>` deletion that caused V1 to misrank).

![4-Arm Unified Zero-Leakage Benchmark](docs/three_arm_ablation/four_arm_unified_report_card.png)

| Version | Mechanism / Supervision | 18-Task Unseen 5-Way Win Rate | Mean OOD AUC (A+B) | Next-Frame Cosine | Real Browser Renders | 29 KB Console 5-Cand Latency |
|---|---|---:|---:|---:|---:|---:|
| **Arm 1 · Vanilla** | No world model, blind pick | `~3.6/18` (`20.0%`) | `0.2509` | — | `0` | `0.0 ms` (cannot rank diffs) |
| **Arm 2 · JEPA-Like (Edge+Critic)** | Real headless Edge render + supervised `VisualUIQualityHead` | `14/18` (`77.8%`) | Head `0.8595` / Oracle `0.8850` | Oracle `1.000` | **`233`** | `8,821.5 ms` (picked `C1`, PASS) |
| **Arm 3 · Full True-JEPA V1** | 100% self-supervised (`17.0M`, `1×512` + `1800`-char clip) | `17/18` (`94.4%`) | `0.8894` | `0.8362` | **`0`** | `60.0 ms` (picked `C4`, **FAIL**) |
| **Arm 4 · Full True-JEPA V2** | 100% self-supervised (`10.89M`, `7×7` spatial + zero-truncation `12-Hunk`) | **`18/18` (`100.0%`)** | **`0.9508`** | **`0.8940`** | **`0`** | **`98.4 ms`** (picked `C1`, **`89.6×` faster**) |

- Raw summary: [four_arm_unified_summary.json](docs/three_arm_ablation/four_arm_unified_summary.json) | Repro script: [eval_4arm_unified_benchmark.py](scripts/eval_4arm_unified_benchmark.py)

---

## 2. Complete Research Chronicle (Phase 0 Early Direction → V1–V8 → True-JEPA V2)

### Phase 0: Early Exploration & Architectural Revision (External LLM Reviewer Deprecated)
Early in the project, we briefly evaluated using a **sub-flagship external LLM as a text-space patch reviewer** (asking one autoregressive LLM to critique another model's edits).
- **Structural limitations**: Autoregressive text review lacks a latent state encoder, shares the generator's failure modes, and introduces high API latency/cost—conflicting with JEPA's objective of low-latency prediction in abstract latent space.
- **Architectural pivot**: Following the design review ([Code-JEPA-V8-方案与评审报告.pdf](docs/Code-JEPA-V8-方案与评审报告.pdf), [code-jepa-v8pp-final-plan.md](docs/code-jepa-v8pp-final-plan.md)), we deprecated LLM-as-judge and transitioned to **L1 deterministic structural encoding with counterfactual execution probes**, **L2/L3 trainable latent predictors on RTX 4060 (EMA + FP32 `SIGReg`)**, and **self-supervised `Spatial-Hunk True-JEPA V2`**. Later, Run 5 (`Flash + Qwen4-Max` text Critic) empirically supported this pivot: despite reducing tokens by `35.2%`, text-only feedback did not raise pass rate on the 4 hardest tasks (`0/5`).

### Phase 1: Harness Evolution (V1–V8''-Final, 17+ Evaluation Rounds)

| Version | Benchmarks & Rounds | Raw Results | Key Discovery / Turning Point | Logs |
|---|---|---|---|---|
| **V1–V2** | Local 3-task / Live 2-task / Hard 2-task (3 rounds); Frontier R1 (5 repos, 10 runs); Frontier-Ultra R1 (5 hard repos, 10 runs) | Local `3/3` (`7 -> 2–5` steps, **`1.95×` faster**); Frontier R1 `ReAct 4/5` vs **`JEPA V2 5/5`**; Ultra R1 `JEPA V2` Public `4/5`, Hidden **`3/5 (60%)`** (`18/25`) | **Discovered "Public Mirage"**: models stop early once public tests pass while silently breaking hidden invariants. | [v2](data/last_v2_benchmark.json) · [r1](data/last_frontier_r1_baseline.json) · [ultra_r1](data/last_frontier_ultra_r1_baseline.json) |
| **V3** | Frontier-Ultra 5 hard repos (1 round) | Public **`5/5`**, Hidden **`4/5 (80%)`**, hidden assertions `18/25 ->` **`24/25 (96%)`** | **H-JEPA hierarchical milestones + Step-0 counterfactual probes** eliminated most Public Mirages. | [ultra_v3](data/last_frontier_ultra_v3.json) |
| **V4** | 10-repo offline 5-Fold CV (`285` transitions / `898` paired forks, 3 ablations) | Without `SIGReg`: `EffRank = 7.20–8.04 / 32`; with `SIGReg`: **`20.24 / 32`**; Pair Acc **`74.16%`** (`<0.5ms`); **Top-25% pre-pruning saved `75.44%` sandbox compute at `10/10` pass retention** | `SIGReg` prevented representation collapse, but inter-repo variance masked transition direction (`Fold 4 = 0.359`). | [v4_ablations](data/last_v4_ablations.json) · [Report](docs/code-jepa-v4-experiments.md) |
| **V5** | Offline 5-Fold (`373` transitions); Ultra 5 repos + targeted check; **TB 4.1 Docker Runs 1–3** (`7` + `5`×2) | Offline Hid-AUROC `0.6024 -> 0.6780`, **saved `80.16%` compute**; Ultra **`4/5 (96%)`** in **`1733.1s (-27.9%)`** (`reactive` hit `5/5`); TB 4.1: Run 1 (`0/7`) -> Run 2 (`0/5`) -> Run 3 (`tools + SpecProbe + docker commit`): **`1/5 (20.0%)`** (`embedding` PASS, `cargo 32/40`) | **`Delta-SIGReg` + RMSNorm Delta Critic** fixed Fold-4 Simpson's paradox; TB 4.1 exposed single-step static AST ceiling (`ast_flip`) and `1800s` timeout limits. | [v5_ablations](data/last_v5_ablations.json) · [ultra_v5](data/last_frontier_ultra_v5.json) · [tb_run3](data/last_terminal_bench_v41_fast5_v2.json) |
| **V6** | Offline 32/36 semantic AST-Diff; Ultra 5 repos; **TB 4.1 Run 4** (5 tasks) | Offline `AllPair Acc = 0.6709` (highest), AUROC slightly below `V5-Core`; Ultra `3/5 (23/25)`; TB 4.1 Run 4: repeatable **`1/5 (20.0%)`** (`data-anonymization` `-25.4%` tokens) | Static operator polarity counts cannot replace dynamic execution; frequent `52k` compaction (`163`×) broke KV cache (`13.77M` tokens). | [v6_ablations](data/last_v6_ablations.json) · [ultra_v6](data/last_frontier_ultra_v6.json) · [tb_run4](data/last_terminal_bench_v41_fast5_v3.json) |
| **V7** | **TB 4.1 Run 5** (`Flash` Actor + `Qwen4-Max` text Critic, 5 tasks) | Total tokens cut **`-35.2%`** (`13.77M -> 8.92M`, `Qwen4-Max` only `78k / 0.87%`); `cargo` peaked at **`37/40`**, rerun `0/5` (1 late TLS EOF) | **Refuted Hypothesis**: strong text-only Critic advice cannot bypass a weaker Actor's coding ceiling on complex multi-file invariants. | [tb_run5](data/last_terminal_bench_v41_fast5_v4_hybrid.json) · [TB4.1](docs/terminal-bench-v41-report.md) |
| **V8 / V8''-Final** | Stage 1 equal-budget `B0` vs `B1` (`5` tasks each); Stage 2 `Group C` (`2`) & `D/E` (`4`); **12-task frozen blind test** (`673` live steps) | `B0` vs `B1`: both **`1/5 (20.0%)`** (`V8-L1` `-3.7%` tokens); `Group C` `0/2`, `D/E` `0/4`; **12-task blind: `1/12 (8.33%)`** (`mvcc-lsm-compaction` PASS, live `P2 StepAUC = 0.7487`) | Mapped the exact ceiling of L1 orchestration on a single Flash model—motivating full transition to **RTX 4060 Neural World Models (Phases 2–4)**. | [b0](data/last_stage1_b0_v5.json) · [b1](data/last_stage1_b1_v8l1.json) · [heldout12](data/last_heldout12_v8_final.json) |

### Phase 2: RTX 4060 Neural World Models (`Code-JEPA V1 -> V2.1 -> V3 -> Omni V4` & `Terminal-JEPA P2`)
- **Sprint 1A / 1B** (`23.14M` `UniXcoder-768`, `27,395` commits): Unseen Go+TS **AUC `0.9171`**, **PairAcc `90.61%`**, zero-shot unseen Rust (`serde`) **PairAcc `87.85%`** ($r_{\text{eff}}=33.0$).
- **Sprint 2A / 2B** (`9.33M` `BGE-384` `P2`, `2,719` TB 4.1 steps across 17 tasks): 5-Fold GroupKFold **`StepAUC = 0.8164`** (`+34.9%` over rules `0.4677`, **`5.68×` Recall@10%**), winning **7/7 Leave-One-DOMAIN-Out** splits.
- **Sprint 3 → 4 → 5** (Sandbox & 1-Token Operator-Flip Improvements): Sprint 3 hit `10/10` sandbox Top-1 (`0.8981` AUC) while exposing a **`0/5` failure mode on same-line 1-token operator flips**; Sprint 4 (`Hunk-V2.1`) raised Go+TS 1-Token accuracy to `71.51%` (`3/5` sandbox); Sprint 5 (`Code-JEPA V3`, unfreezing top 3 `UniXcoder` layers) reached **`80.50%` Go+TS** and **`89.65%` zero-shot Rust (`AUC 0.9667`)**.
- **Omni-Code V4 (`4.47M` 5-Head)** across `37,141` commits (`7,761` OOD): **Mean OOD AUC `0.8947`**, `12/12 (100%)` PR blind audit. Full report: [code-jepa-rtx4060-empirical-report.md](docs/code-jepa-rtx4060-empirical-report.md) · [PDF](docs/Code-JEPA-RTX4060-终版实证研究报告.pdf).

### Phase 3: Omni-JEPA Visual World Model (Controlled Zero-Domain-Leak Comparisons)
- **Pelican on a Bicycle (3-Way Controlled SVG Comparison)**: `0.741` Vanilla vs `0.749` Blind Harness vs **`0.819` Omni Visual-JEPA**.
  ![Pelican 3-Way Comparison](docs/pelican_demo/pelican_omni_3way_compare.png)
- **1280×800 SaaS Risk Dashboard**: Vanilla (`0.504`, unrendered blank charts) vs **`Omni-JEPA` (`0.869`)**.
  ![Dashboard Comparison](docs/omni_showdown/dashboard_compare_side_by_side.png)

### Phase 4: True-JEPA V1 → Spatial-Hunk True-JEPA V2 (Self-Supervised)
- **True-JEPA V1** (`17.0M`, `1×512`, `0` risk labels, `0` browser renders): Achieved `0.8435` Bug AUC & `11/11` MPC on 15 unseen GitHub apps, and `StepAUC = 0.8103` via frozen linear probe on 17 terminal tasks—but **failed on `C4_bug_strip_css`** (`arm1_vanilla.html`, 29 KB SPA) because `diff[:1800]` / `320` tokens truncated inline `<style>` deletion.
  ![3-Arm Ablation](docs/three_arm_ablation/three_arm_unified_report_card.png)
- **Spatial-Hunk True-JEPA V2** (`10.89M`, `50×768` `[CLS]+7×7` spatial patches + `12-Hunk` zero-truncation Cross-Attention + 50/50 topology fusion + full-patch FP32 `SIGReg` keeping $r_{\text{eff}}=9.09$, recovering from `4.55`): Increased unseen GitHub Bug AUC from **`0.8435 -> 0.9630`** (`+0.1195`, outperforming the rendered-image Critic) and detected `C4`'s spatial deviation (`7×7` peak `18.193` vs `C1 6.105`) in `98.4 ms` with **0 browser renders**.
  ![V1 vs V2 Comparison](docs/three_arm_ablation/v1_vs_v2_revenge_card.png)
- **Spatial-Hunk True-JEPA V2.5 (Closed-Loop Multi-Step Rollout + Beam-Search MPC)**: Decoupled `encode_context` + `forward_step_latent`, added `rollout_latent` (no intermediate ground-truth images), `SpatialLatentMPCPlanner.plan_beam`, and `POST /plan-visual` (`data/spatial_true_jepa_v25.pt`, $r_{\text{eff}}=10.05$). Boosted unseen GitHub `k=2` Bug AUC **`0.8541 -> 0.9586`** (`+0.1045`), unseen SaaS `k=3` Cosine **`0.8830 -> 0.9304`** / R@3 **`73.61% -> 91.67%`**, achieved **`109/109 (100.0%)`** on `H=2` planning vs **`95/109 (87.2%)`** 1-step greedy (`88/88` repair-then-polish, `9.32 ms/plan`), while keeping single-step GitHub 168 OOD at **`0.9542` AUC (`11/11`)** and 29 KB console `C1` pick. *Known edge case*: on arbitrary unseen 2-step compositions on the 29 KB console with `lambda_peak=0.0`, Step 2 still slightly under-penalizes `C4_bug_strip_css`.
  ![V2.5 Rollout and MPC](docs/three_arm_ablation/v2_vs_v25_rollout_mpc_card.png)

### Phase 5: End-to-End Loop, V2.6b & Phase 3 (`PUCT-MCTS` + `Omni-H-JEPA`) Prototype
- **Phase 1 (`48e378a`)**: Added `topo[23]` mutual-exclusion gating and line-aligned `[-<style> deleted]` hunk tags in `spatial_true_jepa.py` (raising 29 KB `C4` energy `-0.0279 -> +0.0028` with 0 retrain); shared 9 frozen bottom `UniXcoder` layers in `jepa_patch_guard.py` (**saving `504.1 MiB` VRAM**); added full-file diffing & `defect_prompt`/`lambda_peak` passthrough in `rtx4060_jepa_guard_server.py`; wired `/imagine-visual`, `/plan-visual`, `base_png` lazy caching, on-demand `/guard-visual`, and **atomic file rollback** into `packages/dsh-jepa-plugin/` (`visual_loop.ts`, `5/5` tests passing).
- **Phase 2 (`791b9b6`)**: `Spatial-Hunk True-JEPA V2.6 / V2.6b` on expanded `20×27.9 KB` zero-overlap long-SPA corpus (`865` states / `1,460` edges / `2,631` `H=2` seqs) — see **§1.19** above.
- **Phase 3 (`b96aafc`)**:
  - `packages/world-model/src/jepa_world_model/puct_mcts.py`: Persistent cross-round `PUCT-MCTS` with JEPA priors & `cross_world.admit_cross_probe()` mutation-kill gating. On 20 misleading-test tasks: `depth1_greedy` `0/20 (0.0%)`, `uniform_mcts` & `jepa_puct_mcts` both `20/20 (100.0%)` (`3.50` vs `3.55` avg verifications; `jepa_puct_mcts` additionally pruned `19` low-score branches).
  - `packages/world-model/src/jepa_world_model/omni_h_jepa.py` & `scripts/train_omni_h_jepa_proto.py` ([last_phase3_omni_puct.json](data/last_phase3_omni_puct.json)): Unified `Code (768)` + `Terminal (384)` + `Visual (512)` latent world model (`9.93M` params, **`238.5 MiB` peak VRAM**, `28.3s`, $r_{\text{eff}}=13.88$). OOD `(Code+Visual)` fast cos **`0.9316`** / TD AUC **`0.9809`**; missing-modality `Visual-only` cos **`0.8895`** / TD AUC **`0.9736`**; slow `H=2` macro cos **`0.9431`**. *Known limitation*: trained with alternating modalities (no cloud Docker tri-modal pairs yet); bare BGE-384 Terminal TD AUC without `a_num` structural telemetry is `0.5094`.

---

## 3. Repository Structure & Reproduction
- `packages/world-model/` — Core Python JEPA engines (`true_jepa.py`, `spatial_true_jepa.py`, `omni_code_jepa.py`, `visual_ui_jepa.py`, `torch_terminal_jepa.py`, `puct_mcts.py`, `omni_h_jepa.py`, `v27_observer.py`, `uncertainty.py`, `v27_world_model.py`) & **`100/100` passing unit tests**.
- `packages/dsh-jepa-plugin/` — TypeScript DeepSeek Harness Cordis plugin with Tier 0–3 visual loop & atomic rollback (`7/7` tests passing).
- `scripts/` — Training, corpus builders, `eval_4arm_unified_benchmark.py`, `eval_5arm_unified_benchmark.py`, `build_spatial_v26_corpus.py`, `train_spatial_v26.py`, `train_omni_h_jepa_proto.py`, `v27_cdp_probe.mjs`, `eval_v27_*.py`, `train_v27_m3*.py`, and `rtx4060_jepa_guard_server.py`.
- `docs/` & `data/` — Full empirical reports (Markdown + PDF), screenshots, lightweight `last_*.json` / `docs/v27/*.json` / `docs/v28/*.json` / `docs/v29/*.json` / `*.jsonl` logs, and **all 29 trained JEPA checkpoints** (`26` `data/*.pt` + `3` `data/code_jepa_v*.npz`, all `< 95 MiB`; only `.env`, `vendor/`, and the 577 MB public `openai/clip-vit-base-patch32` base cache are excluded).
