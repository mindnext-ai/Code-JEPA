# Code-JEPA / Omni-JEPA / Spatial-Hunk True-JEPA 研究总库
### Research Archive: From Sub-Flagship Reviewer & V1–V8 Harness to 100% Self-Supervised Spatial-Hunk True-JEPA V2

**[中文完整版 (以下正文)](#一最新研究进展与统一零泄漏实测总览最新在前) | [English Full Version (README_EN.md)](README_EN.md)**

> **硬件平台 / Hardware**：单张 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** + Python 3.12 (`PyTorch 2.14.1+cu126`) + TypeScript (`Node 24`)  
> **研究原则 / Principles**：零测试集泄漏、零标签捷径、训练集与 OOD 测试集严格 `0%` 重叠（Zero leakage, zero shortcuts, strict `0%` train/test overlap）；**所有正向结果、负向结果、被证伪假设与已知局限均如实记录。**

---

## 一、最新研究进展与统一零泄漏实测总览（最新在前）

> **排版约定**：最新研究成果始终放在本节**最开头**，后续新增内容一律插入最前面，较早版本依次向后排列；下方 **第二部分（阶段 0–5）** 保持完整历史档案不动。

### 1.1（最新）`V3.7` 真实多目录开源仓库历史 PR 零泄漏回放基准与 OSS 归因加固（`54` 训练仓 `0%` 重叠、`47` 个实测 PR / `176` 条候选、Python `AUC 0.7239` / `PW 0.7697` / `Top-1 0.5714` / `FPR 0.0357`、洁净特异度 `0.8936`）

按既定路线完成阶段 2（真实多目录开源仓库历史 PR 零泄漏回放基准）及面向多目录 OSS 仓的纯标准库归因加固，在冻结 `V3.5` 权重（[code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt)，`0` 新增 `.pt` 文件、`0.0` 神经特征漂移）上执行严格同基线（`B = sha^`）历史 PR 回放评测（[eval_v37_oss_pr_replay_benchmark.py](scripts/eval_v37_oss_pr_replay_benchmark.py)，全离线、`0` 付费 API）：

1. **零重叠语料与同基线真实测试验证**（[v37_oss_pr_replay_tasks.jsonl](data/v37_oss_pr_replay_tasks.jsonl)，`2.257 MiB`）：
   - 程序化零泄漏核验覆盖 `54` 个历史训练仓，与 `6` 个评测仓 **`0` 重叠**；提交说明经脱敏（剔除哈希、`#PR` 编号、URL、Git trailer 与全部测试路径引用，断言零测试路径泄漏）。
   - **真实执行验证**：Python 经 `unittest` 验证 `more-itertools/more-itertools`（`10` PR / `33` 候选）、`jmespath/jmespath.py`（`9` PR 含 `5` 个多文件 / `36` 候选）、`hukkin/tomli`（`9` PR / `35` 候选）；TypeScript 经 Node `v24.22.0` 原生 TS + 零依赖 `vitest`/`testutils` shim 验证 `markedjs/marked`（`9` PR 含 `3` 个多文件 / `42` 候选）、`fabian-hiller/valibot`（`10` PR 含 `2` 个多目录跨 `5` 目录 / `30` 候选）。合计 **`47` 个实测 PR（`10` 个多文件、`2` 个多目录）与 `176` 条实测候选（`47` 个合并 PR 通过 / `129` 个同基线失败）**；`yaml/pyyaml` 在无预编译 `libyaml` 与 `pytest` 条件下产出 `0` 个独立通过 PR，如实记录。
   - **整文件上下文对齐**：`current_code` 改为与 `dsh-jepa-plugin` 一致的整文件不截断打包（`96,000` 字符上限，避免 `32 KB` 中途切片破坏 AST 导致虚假 `PY_SYNTAX_ERROR` / `FE_JS_UNBALANCED`）。
2. **面向真实多目录 OSS 的纯标准库归因加固**（[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)）：
   - `PY_STUB_OR_SILENT_EXCEPT` / `SPEC_UNFULFILLED_STUB` 改用 `_py_func_stub_counts` 仅统计非 `@abstractmethod` / `@overload` 函数体占位并结合 `_is_starter_skeleton` 与新增 `pass`/静默 `except` 增量判定；`PY_SYNTAX_ERROR` 与 `FE_JS_UNBALANCED` 均增加预编辑可解析/局部 hunk 豁免守卫；`PY_BROKEN_LOCAL_IMPORT` 升级为路径感知解析（支持相对导入、子包 `__init__.py`、多子目录同名模块消歧、顶层 `if`/`try`/`with` 导出、`import *` 与 `__getattr__`）；`PY_REMOVED_PUBLIC_SYMBOL` 对非 `__init__.py` 模块仅追踪本文件定义符号与 `__all__`（消除未使用导入清理误报）；新增支持嵌套 `${...}` 模板字面量的 `_check_js_ts_balance_v37`；多目录局部 bundle 下的 `SPEC_MISSING_FILE` 仅校验原 bundle 内被删除的文件，整文件缺失类规则受 `has_all_touched_ctx` 保护。
   - **同 `96 KB` 整文件 bundle 下加固前后洁净误报对比**：`PY_BROKEN_LOCAL_IMPORT` **`9 -> 0`**、`PY_SYNTAX_ERROR` **`7 -> 0`**、`PY_STUB_OR_SILENT_EXCEPT` **`3 -> 0`**、`FE_JS_UNBALANCED` **`1 -> 0`**、`SPEC_MISSING_SYMBOL` **`0`**（全部 `-100%`）；总体洁净零违约特异度由 `63.83%` 升至 **`89.36%`（`42/47`）**，Python 由 `42.86%` 升至 **`85.71%`（`24/28`）**，TypeScript 为 **`94.74%`（`18/19`）**。
3. **10 臂受控评测总表**（[v37_oss_pr_replay_report.json](docs/v30/v37_oss_pr_replay_report.json)）：

| 切片 | 策略 | `n`（PR / 候选） | `ROC-AUC` | `Pairwise Acc` | `Top-1 Best-of-K`（随机基线） | `TPR@0.72` | `FPR@0.72` | `ECE` | 洁净特异度 | 预估省 CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **总体** | `static_rule` | `47 / 176` | `0.5553` | `0.5543` | `0.3404`（`0.2947`） | `0.1318` | `0.0213` | `0.6420` | — | `+2.84%` |
| **总体** | `v31_diff_only` | `47 / 176` | `0.5759` | `0.6240` | `0.3333`（`0.2947`） | `0.3101` | `0.2128` | `0.4442` | — | `+2.83%` |
| **总体** | `v34_delta_ast` | `47 / 176` | `0.5515` | `0.6434` | `0.3830`（`0.2947`） | `0.3411` | `0.2979` | `0.4141` | — | `+5.52%` |
| **总体** | `v35_ctx_spec` | `47 / 176` | `0.5707` | `0.6550` | **`0.4043`**（`0.2947`） | `0.2946` | `0.2553` | `0.4501` | — | **`+6.80%`** |
| **总体** | `v36_pre_hardening_attr` | `47 / 176` | `0.5195` | `0.5891` | `0.3000`（`0.2947`） | `0.6357` | `0.5957` | **`0.3032`** | `0.6383` | `+0.48%` |
| **总体** | **`v37_full_oss_attribution`** | `47 / 176` | **`0.6045`** | **`0.6628`** | **`0.4043`**（`0.2947`） | `0.4341` | `0.2553` | `0.3867` | **`0.8936`** | **`+6.80%`** |
| **Python 3 仓** | `static_rule` | `28 / 104` | `0.5855` | `0.5855` | `0.3661`（`0.2911`） | `0.1711` | **`0.0000`** | `0.6058` | — | `+4.67%` |
| **Python 3 仓** | `v35_ctx_spec` | `28 / 104` | `0.6638` | `0.7566` | **`0.5714`**（`0.2911`） | `0.1316` | **`0.0357`** | `0.5035` | — | **`+17.06%`** |
| **Python 3 仓** | `v36_pre_hardening_attr` | `28 / 104` | `0.5806` | `0.6447` | `0.3964`（`0.2911`） | `0.7105` | `0.6071` | `0.2595` | `0.4286` | `+6.46%` |
| **Python 3 仓** | **`v37_full_oss_attribution`** | `28 / 104` | **`0.7239`** | **`0.7697`** | **`0.5714`**（`0.2911`） | `0.3684` | **`0.0357`** | `0.3963` | **`0.8571`** | **`+17.06%`** |
| **多文件（`>=2`）** | `v35_ctx_spec` | `10 / 49` | `0.5731` | `0.5769` | **`0.3000`**（`0.2133`） | `0.1538` | **`0.1000`** | `0.5886` | — | **`+4.70%`** |
| **多文件（`>=2`）** | **`v37_full_oss_attribution`** | `10 / 49` | **`0.6321`** | **`0.6026`** | **`0.3000`**（`0.2133`） | `0.3590` | **`0.1000`** | `0.4923` | **`0.7000`** | **`+4.70%`** |
| **TS 2 仓** | **`v37_full_oss_attribution`** | `19 / 72` | `0.4667` | `0.5094` | `0.1579`（`0.3000`） | `0.5283` | `0.5789` | `0.3941` | **`0.9474`** | `-8.32%` |

   - **分仓（`v37_full_oss_attribution`）**：`jmespath/jmespath.py` `AUC = 0.7449` / `PW = 0.7778` / `FPR = 0.0000` / `spec = 0.6667`；`more-itertools/more-itertools` `AUC = 0.7239` / `PW = 0.7174` / `FPR = 0.1000` / **`spec = 1.0000`**；`hukkin/tomli` `AUC = 0.7009` / `PW = 0.8077` / `FPR = 0.0000` / `spec = 0.8889`；`markedjs/marked` `AUC = 0.4714` / **`spec = 1.0000`**；`fabian-hiller/valibot` `AUC = 0.4600` / `spec = 0.9000`。
   - **分失败类别（`v37_full_oss_attribution`）**：`fail_symbol_or_export_break`（`n=22`）pairwise 胜率 **`0.8636`**（`v31_diff_only` `0.9318`）；`fail_unfulfilled_stub`（`n=42`）pairwise **`0.7381`** / `TPR@0.72 =` **`0.7143`**；`fail_partial_hunk_or_guard_drop`（`n=31`）pairwise `0.6129`；`fail_subtle_logic_flip`（`n=24`）pairwise `0.5208`；`fail_partial_file_drop`（`n=10`）pairwise `0.4000`。
4. **实机 HTTP 一致性与回归验证（零神经漂移）**：
   - 本地 `create_rtx4060_server` `/world-v3/predict` 实测校验（`n=6` 多文件 Python + TypeScript 任务）：`ok = true`，`max_abs_http_vs_direct_diff = 0.0008`，`mean_latency_ms = 422.78`（`p95 = 1198.18 ms`，含大文件 `96 KB` UniXcoder 多 hunk 编码）。
   - `V3.6` 离线回归校验：全部 `ROC-AUC` / `FPR` / `TPR` / `ECE` 零回退；`Train`/`V3.2`/`V3.4` 洁净特异度保持 **`100%`**，**`Live72` 洁净特异度由 `80.00%`（`24/30`）进一步升至 `86.67%`（`26/30`，消除 `2/2` 导入清理误报）**；`v32_ood_44` 违约召回保持 `0.4062`，`train_296` `PY_BROKEN_LOCAL_IMPORT` 完全恢复至 `13/13`；因 `_is_starter_skeleton` 放宽大骨架豁免，`train_296` 总召回为 `0.5094 -> 0.4906`、`v34_ood_42` 为 `0.4667 -> 0.4333`、`live72` `bug_critical_recall` 为 `0.1905 -> 0.1429`（仅 `2` 例未修改大文件占位未触发）。
   - 单测与冒烟：Python 全量 **`117/117 OK`**（含 `test_v37_oss_multidir_attribution_hardening` 全部 8 组多目录/局部 hunk/导入清理回归断言）；TS 插件 **`11/11 PASS`**；`code_jepa_quickstart.py --smoke` `ok: true`。
   - **已证实局限（面向 `V3.8`）**：（1）`V3.0–V3.5` 训练语料不含 TypeScript 库，导致未见 TypeScript 库神经判别力接近随机（`AUC 0.46–0.47`，`FPR 0.56–0.60`）；（2）在缺乏显式契约断言的简短自然提交说明下，纯语义运算符翻转（`fail_subtle_logic_flip`，pairwise `0.5208`）与删减单文件子补丁（`fail_partial_file_drop`，`0.4000`）仍难以仅凭静态补丁区分。
- **报告与语料**：[v37_oss_pr_replay_report.json](docs/v30/v37_oss_pr_replay_report.json) · [v37_oss_pr_replay_tasks.jsonl](data/v37_oss_pr_replay_tasks.jsonl) · [eval_v37_oss_pr_replay_benchmark.py](scripts/eval_v37_oss_pr_replay_benchmark.py)。

### 1.2 `V3.6` 结构化契约/AST 违约归因、插件/MCP 全链路联动与实机多轮闭环修复（`0.0` 权重改动、洁净特异度 `100%` / `Live72 80%`、`Live` 总体 `0.4167 -> 0.5000` / Python `0.5000 -> 0.6667`、`0` 回退）

按顺序推进阶段 1（结构化违约归因与闭环修复）与阶段 3（`dsh-jepa-plugin` / MCP 上下文与归因联动），在冻结 `V3.5` 权重（[code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt)，`0` 新增 `.pt` 文件、`0` 神经特征改动）上新增纯标准库 `extract_structured_violation_attribution` 与全链路工程接线：

1. **纯标准库违约归因与风险分级**（[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)）：
   - **修复 4 项实机静态分析噪声并补齐 `no-EOL` 拼接行拆分**：（1）`_split_noeol_concat_diff` 在 `L1` 与 AST 解析前拆分 `difflib.unified_diff` 因缺失尾换行产生的 `-old+new` 合并行；（2）`PY_REMOVED_PUBLIC_SYMBOL` 过滤下划线私有符号，仅保留公开符号；（3）`FE_STUB_OR_SILENT_CATCH` 仅匹配注释级大写 `TODO` 与 `throw new Error("not implemented...")`，不再误报 `todo` 标识符或 `try/catch`；（4）`SPEC_MISSING_DATA_ATTR` 同时识别 JS `dataset.<camelCase>` 访问并排除英文复合词，`SPEC_MISSING_ERROR_GUARD` 剥离否定子句并识别 `KeyError` 原生下标。
   - **严重/建议两级分离**：仅无歧义的 `critical` 缺陷（`PY_SYNTAX_ERROR`、`PY_BROKEN_LOCAL_IMPORT`、`FE_JS_UNBALANCED`、`FE_CSS_UNBALANCED`、`FE_BROKEN_LOCAL_LINK`、`SPEC_UNFULFILLED_STUB` / `NotImplementedError`、`L1 hard_block`）抬升 `attributed_combined_risk`（下限 `0.88`）；其余 `high` 项仅作为建议性 `repair_directives` / `repair_prompt` 输出，不抬升 `V3.5` 校准风险分。
   - **全链路接入**：[rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 在 `/world-v3/predict` 响应新增 `attribution` 字段并保留顶层 `combined_risk` / `decision` 向后兼容（非 `code`/`dom` L1 计数对齐、批量字段支持显式空串覆盖）；[mcp_server.py](packages/world-model/src/jepa_world_model/mcp_server.py) 在 `deny`/`ask` 与 `all_blocked` 时附带 `| Repair: ...` 并支持 `use_attribution_gate` 可选开关；[dsh-jepa-plugin](packages/dsh-jepa-plugin/src/index.ts) 默认自动读取可信根目录内预编辑文件 bundle（`autoReadCurrentCode`、`96 KB` 上限并纳入 `2 MiB` 请求体预算）、支持 `defaultSpecText` / `resolveSpecText`（`96 KB` 截断）与 `useAttributionGate` 透传，并在 `rankAndSelectPatchWithV3` 全拦时返回 `repairDirectives`。
2. **离线零 API 归因特异度与判别力审计**（[v36_violation_attribution_repair_report.json](docs/v30/v36_violation_attribution_repair_report.json)）：

| 数据集 | 样本（洁净 / 缺陷） | **洁净零违约特异度** | 缺陷违约召回率 | 严重违约召回率 | `V3.5 -> V3.6` `ROC-AUC` | `FPR@0.72` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **训练集（`28` 仓）** | `296`（`84 / 212`） | **`100.00%`（`84/84`）** | `50.94%` | `23.58%` | — | — | — |
| **`V3.2` 单文件 OOD** | `44`（`12 / 32`） | **`100.00%`（`12/12`）** | `40.62%` | `18.75%` | `0.8255 -> 0.8255` | **`0.0000`** | **`0.1635`** |
| **`V3.4` 多文件 OOD** | `42`（`12 / 30`） | **`100.00%`（`12/12`）** | `46.67%` | `33.33%` | **`0.8056 -> 0.8111`** | **`0.0000`** | **`0.2355`**（`-3.36 pp`） |
| **8 仓联合 macro** | `86`（`24 / 62`） | **`100.00%`（`24/24`）** | — | — | **`0.8155 -> 0.8183`** | **`0.0000`** | — |
| **`Live72` 总体 DOM** | `72`（`30 / 42`） | **`80.00%`（`24/30`）** | `21.43%` | `19.05%` | **`0.7984 -> 0.7984`** | `0.0667` | `0.2133` |
| **`Live72` 总体纯代码** | `72`（`30 / 42`） | **`80.00%`（`24/30`）** | `21.43%` | `19.05%` | **`0.6278 -> 0.6278`** | **`0.0000`** | `0.3329` |

   - `Live72` 洁净特异度较初版静态规则的 `56.67%`（`17/30`）提升 **`+23.33 pp`** 至 **`80.00%`（`24/30`）**；`V3.4` 多文件 OOD `TPR@0.72` 由 `0.3667` 升至 **`0.4667`（`+10.00 pp`）**。
3. **实机 `24` 组多轮归因闭环修复对照（`Kimi K3.2 Flash` + `GLM-5.3-Flash`，零 Oracle 泄漏）**：
   - [eval_v36_violation_attribution_repair.py](scripts/eval_v36_violation_attribution_repair.py) 严格在任何 Oracle 校验之前完成全部 `/world-v3/predict` 评分、归因提示生成与候选选优；所有模型均复用完全相同的 `c1`（归档于 [v36_live_repair_candidates.jsonl](data/v36_live_repair_candidates.jsonl)，共耗时 `544.9 s`，零解析失败）：

| 对照策略（共享 `c1`，`n=24`） | 总体通过率 | Python（`n=12`） | HTML（`n=12`） | `GLM-5.3-Flash` | `Kimi K3.2 Flash` | 额外调用 | 写坏盘数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 1`：单次直出 `1-shot`** | `0.4167`（`10/24`） | `0.5000` | `0.3333` | `0.2500` | `0.5833` | `0` | `14` |
| **`Arm 2`：`+V3.5` 门控（`>=0.72`）+ 盲重试** | **`0.5000`（`12/24`）** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | **`3`** | **`12`** |
| **`Arm 2`：`+V3.5` 门控（`>=0.55`）+ 盲重试** | **`0.5000`（`12/24`）** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | `8` | **`12`** |
| **`Arm 4`：`+V3.6` 归因定向闭环（`<=2` 轮修复）** | **`0.5000`（`12/24`）** | **`0.6667`** | `0.3333` | **`0.4167`** | `0.5833` | `11`（`73,351` tok） | **`12`** |

   - **闭环修复轨迹明细**：`fixed_fail_to_pass = 2`、`regressed_pass_to_fail = 0`；全部 2 例命中严重违约归因的 Python 失败候选均在 **1 轮（`r1`）内精准修复并通过**（`GLM-5.3-Flash::V31_PY_DAG_PLANNER`: `['PY_SYNTAX_ERROR', 'PY_REMOVED_PUBLIC_SYMBOL', 'SPEC_MISSING_SYMBOL']`, `risk 0.9915 -> 0.0289`；`GLM-5.3-Flash::V31_PY_RATE_QUOTA`: 同类违约，`risk 0.9944 -> 0.1255`）；Python 切片额外消耗仅 `2` 次调用、`9,970` tokens。
   - **已知局限如实记录**：在 `5` 例无静态 AST/契约违约（`n_violations = 0`）的复杂前端状态机失败任务（`MODAL_WIZARD`、`PIVOT_GRID`、`TIMELINE_ZOOM`、`TREE_CHECK`）上，仅凭风险分重生成 1–2 轮未能转化为通过，且占用了 `9` 次额外调用（`63,381` tokens）；后续阶段 2（`V3.7`）需引入真实多目录开源仓库历史 PR 回放与运行时/测试信号闭环。
4. **全套回归验证（零回退）**：
   - **纯标准库本地审查加固**：`has_native_keyerr` 改为 AST 检查运行期下标访问（不再把 `dict[str, str]` 类型注解误判为 `KeyError` 保护，训练集缺陷召回由 `50.00%` 升至 **`50.94%`** 且零洁净误报）；`_split_noeol_concat_diff` 仅对旧文件末行做缺失尾换行拆分；JS `throw new Error("Not Implemented")` 支持大小写无关与反引号；`FE_ZERO_EVENT_LISTENERS` / `FE_ZERO_DOM_MUTATIONS` 动态输出脚本文件名；`PY_STUB_OR_SILENT_EXCEPT` 已覆盖 `NotImplementedError` 时去重 `SPEC_UNFULFILLED_STUB`。
   - TS 插件单测 **`11/11 PASS`**（`715.1 ms`，覆盖 `V3.6` `96 KB` 截断上限、`useAttributionGate` 与 `rankAndSelectPatchWithV3` `repairDirectives`）。
   - Python 全量单测 **`116/116 OK`**（`45.809 s`，新增 `test_v36_structured_violation_attribution_and_mcp_policy`）。
   - [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)：`suite4_http_smoke_test.ok = true`（`plan_latency_ms = 40.96`）。
   - MCP CUDA 冒烟 [v36_mcp_smoke_report.json](docs/v30/v36_mcp_smoke_report.json)：`ok: true`，`v3.5_spec_contract_aware`（`12.26 s`）。
- **报告与语料**：[v36_violation_attribution_repair_report.json](docs/v30/v36_violation_attribution_repair_report.json) · [v36_live_repair_candidates.jsonl](data/v36_live_repair_candidates.jsonl) · [v36_mcp_smoke_report.json](docs/v30/v36_mcp_smoke_report.json)。

### 1.3`V3.5` 规格/契约感知上下文模态（`Spec-Contract-24` + UniXcoder 语义对齐 + `55` 参数单调残差头、`9/9` 晋升、`0.0` 漂移、8 仓联合 OOD `FPR=0.0000`、`Live72` 总体 DOM `0.6798 -> 0.7984` / Python `0.6508 -> 0.7556`）

遵循顺序 A 方向 3，针对 §1.3 与 §1.4 暴露的无规格契约判别上限，在冻结 `V3.4` 权重（`data/code_jepa_v34_omni.pt`）上新增可选的 **`Spec-Contract-24` + UniXcoder NL-Code 语义对齐**上下文模态与**符号约束单调残差适配器 `_MonotonicSpecResidualHead`**（总可训练参数 **`55`**：`code_spec_head = 25`、`code_spec_dom_head = 26`、`4` 个定标标量）。全部 `V3.4` 参数保持 100% 冻结（`max_abs_v34_drift = 0.0`）；当未提供 `spec_text` 或 `code_spec=None` 时与 `V3.4` 位级一致，全部评测 `0` 付费 API 调用：

1. **特征与架构设计**（[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) / [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py)）：
   - **`Spec-Contract-24` 纯标准库遥测**：从自然语言任务规格 `spec_text` 中抽取显式文件、公开符号、异常类型、`#id`、`.class`、`data-*` 属性、枚举字面量、交互约束与数值阈值，与重建后的修改前后多文件代码包比对缺失比例、守卫缺失（`requires_error_guard` / `raise_deficit`）、契约增益/回归与占位符状态；修复两项抽取噪声——将交互关键词改为词边界（`_STRICT_INTER_WORDS`）与反引号显式匹配（`_BT_INTER_WORDS`），避免子串误匹配（如 `center` 命中 `enter`），并将 JS `#id` 检查限定为 `before_js_src` 既有用例的回归检测，避免对 HTML 容器 ID 产生虚假缺失。
   - **UniXcoder 多 hunk NL-Code 语义对齐（`3` 维，零新增模型）**：复用已加载的 `microsoft/unixcoder-base` 计算 `spec_emb` 与 diff/starter hunks 的 `[cos_mean, cos_max, cos_gain]`。在严格零 OOD 窥探的 28 仓训练集上，单维反向 `ROC-AUC` 达 `0.5975`（总体）/ `0.5847`（PY）/ `0.6266`（FE）/ `0.7202`（DOM `n=40`）。
   - **符号约束 `_MonotonicSpecResidualHead`**：以 `F.softplus` 约束 `16` 个违约/缺失/占位符维度权重非负（剔除 `untouched_files` 避免惩罚单文件定向修复），以 `-F.softplus` 约束 `6` 个履约/召回/语义对齐维度权重非正，并附带纯计算零 `raise` Python 调节项 `w_pure_py` 与零初始化标量门控 `out_scale`（第 0 步与 `V3.4` 位级一致）；DOM 支路额外开启可学习 `log_base_scale` 以抑制高方差 DOM 基础 logit。首轮无约束 `LayerNorm(24)` MLP 因稀疏向量噪声放大与过拟合仅得 `6/9`（训练 CV `0.7632 -> 0.7636`，DOM CV `0.6012 -> 0.6012`），已按纯训练集诊断结果淘汰。
   - **工程接入**：服务端 `/world-v3/predict`、`/world-v3/plan`、MCP `jepa_predict_write` / `jepa_rank_patches` / `jepa_plan_sequence` 与 `OmniWorldV3BeamPlanner.plan_beam` 均支持可选 `spec_text` 并自动发现 `v3.5_spec_contract_aware`。
2. **36 仓规格契约语料与纯训练集 4 折分层 Group-CV 定标**：
   - [build_v35_spec_contract_corpus.py](scripts/build_v35_spec_contract_corpus.py) 为既有 28 个 `V3.2`/`V3.4` 仓库补齐基于公开 API/UI 的真实 `spec_text`（纯计算仓 `MF_PY_RBAC_POLICY`、`GF_PY_OOD_MERKLE` 如实不要求抛异常），并新增 8 个 3 文件训练仓（`split="train"`，4 Python + 4 Edge CDP HTML/CSS/JS，与 OOD 及 `Live72` 严格 `0%` 重叠），产出 [v35_spec_contract_exec_corpus.jsonl](data/v35_spec_contract_exec_corpus.jsonl)（`382` 条：`pass=108`、`fail=274`、`train=296`、`ood=86`、`real_dom0=40`）。
   - [train_v35_spec_contract_adapter.py](scripts/train_v35_spec_contract_adapter.py) 在严格零 OOD 窥探的训练集上完成 4 折分层 Group-CV 与自动定标（`--target-oof-fpr 0.125`）：
     - `Stage 1`（`code_spec_head`，`28` 训练仓、`n=296`）：`ROC-AUC` 由 `0.7632` 升至 **`0.7734`（`+1.02 pp`）**、`Acc@0.5 = 0.7095`、`TPR@0.72 = 0.5094`、`FPR@0.72 = 0.1071`、`ECE = 0.1273`，自动选中 `nw=2.0`（`eff_T=1.0, eff_bias=0.6719`）。
     - `Stage 2`（`code_spec_dom_head`，`4` 个 `SC_FE` 训练仓、`n=40` 真实 `dom_0`）：`ROC-AUC` 由 `0.6012` 升至 **`0.6607`（`+5.95 pp`）**、`Acc@0.5 = 0.5750`、`TPR@0.72 = 0.3571`、`FPR@0.72 = 0.0833`、`ECE = 0.2490`，自动选中 `nw=2.0`（`eff_T=1.0, eff_bias=0.4898`）；纯训练集 `log_base_scale` 下界消融确认 `min_clamp=-2.0` 为 4 折 LORO CV 最优点（`-2.0: 0.6607` vs `-1.0: 0.6310` vs `-0.7: 0.6190` vs `0.0: 0.6131`）。
   - 以 `run_id=cfc8a915eb64` 通过 **`9/9` 总体非退化晋升门禁**并原子发布 [code_jepa_v35_omni.pt](data/code_jepa_v35_omni.pt)（`92.77 MiB`，训练峰值显存 `592.2 MiB`，耗时 `33.6 s`）。
3. **单/多文件合成 OOD（`8` 个未见仓库，`n=86`，`0` 泄漏）**：

| 评测基准 / 切片 | `V3.4`（`no_spec`）`AUC` | **`V3.5 with_spec` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **`V3.2` 单文件 OOD · 总体（`n=44`）** | `0.7917` | **`0.8255`（`+3.38 pp`）** | **`0.8182`** | `0.3438` | **`0.0000`（`0/12`）** | **`0.1641`** |
| **`V3.2` 单文件 OOD · Python（`n=22`）** | `0.6771` | **`0.7083`（`+3.12 pp`）** | `0.6818` | `0.3750` | **`0.0000`（`0/6`）** | `0.1671` |
| **`V3.2` 单文件 OOD · FE/JS（`n=22`）** | `0.9688` | **`0.9792`（`+1.04 pp`）** | **`0.9545`** | `0.3125` | **`0.0000`（`0/6`）** | `0.2628` |
| **`V3.4` 多文件 OOD · 总体（`n=42`）** | `0.7972` | **`0.8056`（`+0.84 pp`）** | **`0.6190`** | **`0.3667`** | **`0.0000`（`0/12`）** | **`0.2691`（`-7.04 pp`）** |
| **`V3.4` 多文件 OOD · Python（`n=22`）** | `0.8854` | **`0.8958`（`+1.04 pp`）** | **`0.6364`** | `0.3125` | **`0.0000`（`0/6`）** | **`0.2749`** |
| **`V3.4` 多文件 OOD · FE/JS（`n=20`）** | `0.7738` | `0.7381` | `0.6000` | **`0.4286`** | **`0.0000`（`0/6`）** | **`0.2975`** |
| **8 仓库联合 macro（`n=86`：`24` 洁净）** | `0.7944` | **`0.8155`（`+2.11 pp`）** | — | — | **`0.0000`（`0/24`）** | — |

4. **严格留出 `Live72` 实机候选零 API 离线重评（`no_spec` 位级一致 vs `with_spec`）**：

| `Live72` 切片（`24/24` 运行，`0` 付费 API） | `V3.4` / `no_spec` `AUC` | **`V3.5 with_spec` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **总体 DOM 模式（`n=72`：`30` 通 / `42` 败）** | `0.6798` | **`0.7984`（`+11.86 pp`）** | `0.6806` | `0.2381` | `0.0667` | **`0.2133`（`-4.22 pp`）** |
| **总体纯代码模式（`n=72`，无 DOM）** | `0.5992` | **`0.6278`（`+2.86 pp`）** | **`0.5833`** | **`0.2619`** | **`0.0000`** | **`0.3329`（`-4.73 pp`）** |
| **Python 纯代码（`n=36`：`21` 通 / `15` 败）** | `0.6508` | **`0.7556`（`+10.48 pp`）** | `0.8056` | `0.5333` | **`0.0000`** | **`0.1458`（`-1.91 pp`）** |
| **HTML DOM 模式（`n=36`：`9` 通 / `27` 败）** | `0.6070` | `0.5391` | `0.5556` | `0.0741` | `0.2222` | **`0.2971`** |
| **HTML 纯代码（`n=36`，无 DOM）** | `0.5062` | `0.4815` | **`0.3611`** | **`0.1111`** | **`0.0000`** | **`0.5346`** |

   - `Live72` `Best-of-3`（`n=24`）：`V3.5 DOM = 0.4167`、`V3.5 code_only = 0.4167`（与 `V3.4` 持平，仍低于 `Oracle = 0.5833`）。
   - **已知前端子切片取舍如实记录**（未针对 OOD/`Live72` 做任何调参）：（1）`V3.4` 多文件 FE/JS `AUC 0.7738 -> 0.7381`（但 `TPR@0.72 0.2857 -> 0.4286`、`ECE 0.3635 -> 0.2975`、`FPR@0.72 = 0.0000`）；（2）`Live72` HTML 纯代码 `AUC 0.5062 -> 0.4815`（但 `Acc@0.5`、`TPR@0.72` 与 `ECE` 均改善）；（3）`Live72` HTML DOM 切片内 `AUC 0.6070 -> 0.5391`、`TPR@0.72 0.4444 -> 0.0741`，原因是纯训练集最优 `log_base_scale`（约 `0.135`）压缩了高方差 DOM logit 幅度；该阻尼同时消除了跨模态尺度失配，使 `Live72` 总体 DOM `AUC` 由 `0.6798` 大幅提升至 **`0.7984`**。
5. **全套 8 项回归验证（零回退、零付费 API）**：
   - **26 臂统一矩阵**（[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)）：`v35_omni_l1` 与 `v31–v34_omni_l1` 并列第 1（**`Macro-4 = 0.9007`、`Macro-6 = 0.9315`**，`S1=0.9120`、`S2=0.8333`、`S3=0.8917`、`S4=0.9657`、`S5=0.9864`、`S6=6/6`，`peak_vram_mb = 737.1`）。
   - **外部审计**（[v35_external_audit.json](docs/v30/v35_external_audit.json)）：**`9/9` F1–F4 全部 `true`**，`quad_all4_auc = 0.9857`、`visual = 1.0`、`terminal = 0.8683`、`real_oss_ood_13apps_dom = 0.9709`、`more_itertools = 0.8750 / 0.8672`、`r_eff_raw = 14.35`、`peak_vram_mib = 685.0`。
   - **`H=2/3/4` 长视野规划**（[v35_long_horizon_planning_report.json](docs/v30/v35_long_horizon_planning_report.json)）：四模态未见应用 `H=2/3/4` 均 **`6/6`（`100%`）**（`p95 = 15.22 / 15.81 / 21.49 ms`）；绿地 OOD `H=3` 在 `no_spec` 与 `with_spec` 下均保持 **`3/4`（`75%`）全净、平均洁净步 `0.9167`**（`no_spec p95 = 39.63 ms`、`with_spec p95 = 56.09 ms`，`with_spec` 下 `GF_PY_OOD_MERKLE` `max_risk` 由 `0.9222` 降至 `0.5582`）。
   - **Loop A–D、`m30_3` 与 MCP 冒烟**（[v35_llm_decision_loop_report.json](docs/v30/v35_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json) / [v35_mcp_smoke_report.json](docs/v30/v35_mcp_smoke_report.json)）：活跃权重 `v3.5_spec_contract_aware`；`Loop A`（`43` 对真实回归）`Pass@1 = 0.8372`、`AUC = 0.8605`、节省全量 CI `22.15%`（定向 `15.39%`，`p95 = 51.39 ms`）；`Loop B`（`104` 条 OOD 前端编辑）`AUC = 0.9675`、`TPR = 0.8947`、`FPR = 0.0213`、规避渲染 `90.38%`（`p95 = 81.0 ms`）；`Loop C` `6/6`（`p95 = 57.13 ms`）；`Loop D` `ok: true`；`m30_3` `suite4_http_smoke_test.ok = true`（`plan_latency_ms = 27.35`）；`stdio` MCP CUDA 冒烟 `ok: true`（`16.52 s`）。
   - **单元测试**：TS 插件 **`10/10 PASS`**（`830.7 ms`），Python 全量 **`115/115 OK`**（`37.184 s`，晋升后复测 `test_v30_omni_world_model.py` `17/17 OK` / `7.731 s`）。
- **报告与语料**：[v35_spec_contract_report.json](docs/v30/v35_spec_contract_report.json) · [v35_spec_contract_exec_corpus.jsonl](data/v35_spec_contract_exec_corpus.jsonl) · [v35_long_horizon_planning_report.json](docs/v30/v35_long_horizon_planning_report.json) · [v35_external_audit.json](docs/v30/v35_external_audit.json) · [v35_llm_decision_loop_report.json](docs/v30/v35_llm_decision_loop_report.json) · [v35_mcp_smoke_report.json](docs/v30/v35_mcp_smoke_report.json)。

### 1.4`V3.4` 多文件 `Delta-AST-48` 与双域结构适配器（`12/12` 晋升、`0.0` 漂移、多文件 OOD `PY 0.6771 -> 0.8854` / `ALL 0.6583 -> 0.7972`、`Live72 PY 0.3905 -> 0.6508` / `DOM 0.5968 -> 0.6798`）

遵循顺序 A 方向 2，针对 §1.4 暴露的三类多文件瓶颈（Python 局部/跨文件 hunk 退化、前端无界尺寸偏置、冻结 `V3.1` `ev_head_only` 单/多文件固定 logit 偏移），基于冻结 `V3.1` 权重（`data/code_jepa_v31_omni.pt`）引入纯标准库 **`48` 维多文件 `Delta-AST` 遥测**与**双域（Python + FE/JS/TS）解耦适配器**，在严格零 OOD 窥探的 4 折分层 Group-CV 上完成训练与自动定标（`max_abs_non_code_drift = 0.0`，全部评测 `0` 付费 API 调用）：

1. **架构与特征设计**（[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) / [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py)）：
   - **Python `[0:24]` 混合多文件 `Delta-AST`**：保留 `V3.3` 的 `log1p` 归一化结构布局（仅聚合被修改 `.py` 文件，避免未改兄弟文件引发尺度漂移）；在整包维度补充跨文件删除公开符号比例（`vec[12]`）与断链本地 `from ... import ...` 比例（`vec[20]`）；修复完整文件重构场景下行号 `> 1` 的语法错误漏检、空 diff 退出 Python 分支及 `_py_ast_stats_for_file` 逐语句占位符（`pass` / `...` / `NotImplementedError`）计数问题。
   - **统一 `event_logit_scale` 门控（仅 `V3.4` 生效）**：针对冻结 `V3.1` 基座 `ev_head_only` 在单文件与 3 文件训练仓之间的固定 logit 偏移（`-3.97` vs `-4.62`），当 `enable_code_fe_ast_adapter=True` 时由光滑 `torch.tanh(code_ast_gate_strength)` 统一门控 `g_scale * (ev_head_only + res_direct) + code_ast_head(py_ast)`；`V3.0–V3.3` 保持 `event_logit_scale=None` 位级一致。
   - **FE/JS/TS `[24:48]` 有界完整性适配器**：新增零初始化 `code_fe_ast_head: 24 -> 32 -> 1`，包含 JS/CSS 括号配平、悬空 DOM `id`/`class` 引用比例、删除 HTML `id` / JS 导出符号比例、本地 `<script>`/`<link>` 断链比例及单边删减损失与零内容二值指示器（消除 `log1p(count)` 尺寸饱和偏置）。
   - **保持兼容性**：`CODE_AST_DIM = 24` 与 `extract_code_ast_telemetry` 原样保留；服务、MCP、快速启动与评测脚本均自动识别 `v3.4_delta_ast_multifile` 并派发 `48` 维遥测。
2. **12 仓 3 文件全栈语料与纯训练集 4 折分层 Group-CV 定标**：
   - [build_v34_multifile_fullstack_corpus.py](scripts/build_v34_multifile_fullstack_corpus.py) 生成并实机验证 `12/12` 个 3 文件全栈仓库（`6` Python：`4 train / 2 ood`；`4` HTML/CSS/JS Edge CDP：`3 train / 1 ood`；`2` Node.js CJS：`1 train / 1 ood`），产出 [v34_multifile_fullstack_exec_corpus.jsonl](data/v34_multifile_fullstack_exec_corpus.jsonl)（`126` 条：`pass=36`、`fail=90`、`train=84`、`ood=42`）。
   - [train_v34_delta_ast_multifile.py](scripts/train_v34_delta_ast_multifile.py) 共更新 `309,287` 个参数（Python 分支 `1,473` + FE/JS 分支 `307,810` + `4` 校准参数），关闭含噪声局部 hunk 的 `--py-w-v28 0.0` 并使用 `--py-wd 0.10`：
     - `Stage A`（Python，`12` 训练仓、`132` 条 4-fold 分层 Group-CV）：`OOF AUC = 0.7167`（高于 `V3.3` 的 `0.6771`）、`Acc@0.5 = 0.5833`、`TPR@0.72 = 0.3125`、`FPR@0.72 = 0.0278`、`ECE = 0.2518`、`folds gate = [0.7865, 0.7294, 0.7677, 0.7637]`；自动选中 `nw=4.0`（`eff_T=1.0, eff_bias=0.1391`），最终 `gate_strength = 0.7332`。
     - `Stage B`（FE/JS，`8` 训练仓、`84` 条 4-fold 分层 Group-CV）：`OOF AUC = 0.8222`、`Acc@0.5 = 0.7262`、`TPR@0.72 = 0.5167`、`FPR@0.72 = 0.1250`、`ECE = 0.1688`；自动选中 `nw=3.0`（`eff_T=1.0, eff_bias=0.5201`）。
   - 以 `run_id=5fd009178fea` 通过 **`12/12` 晋升门禁**并原子发布 [code_jepa_v34_omni.pt](data/code_jepa_v34_omni.pt)（`92.76 MiB`，训练峰值显存 `592.2 MiB`，耗时 `77.6 s`）。
3. **多文件 OOD 与单文件 OOD 联合评测（`8` 个未见仓库，`n=86`，`0` 泄漏）**：

| 评测基准 / 切片 | `V3.3` `ROC-AUC` | **`V3.4` `ROC-AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| **`V3.4` 多文件 OOD · 总体（`n=42`：`30` 败 / `12` 通）** | `0.6583` | **`0.7972`（`+13.89 pp`）** | `0.5952` | `0.3000` | **`0.0000`（`0/12`）** | `0.3400` |
| **`V3.4` 多文件 OOD · Python（`n=22`：`16` 败 / `6` 通）** | `0.6771` | **`0.8854`（`+20.83 pp`）** | `0.5909` | `0.3125` | **`0.0000`（`0/6`）** | `0.3187` |
| **`V3.4` 多文件 OOD · FE/JS（`n=20`：`14` 败 / `6` 通）** | `0.6667` | **`0.7738`（`+10.71 pp`）** | `0.6000` | `0.2857` | **`0.0000`（`0/6`）** | `0.3635` |
| **`V3.2` 单文件 OOD · 总体（`n=44`：`32` 败 / `12` 通）** | `0.8464` | `0.7917` | `0.7955` | `0.5000` | `0.2500`（`3/12`） | `0.1819` |
| **`V3.2` 单文件 OOD · Python（`n=22`：`16` 败 / `6` 通）** | `0.8229` | `0.6771` | `0.7273` | `0.6875` | `0.5000`（`3/6`） | `0.1504` |
| **`V3.2` 单文件 OOD · FE/JS（`n=22`：`16` 败 / `6` 通）** | `0.9271` | **`0.9688`（`+4.17 pp`）** | `0.8636` | `0.3125` | **`0.0000`（`0/6`）** | `0.2388` |
| **8 仓库联合 macro（`n=86`：`24` 洁净）** | `0.7524` | **`0.7944`（`+4.20 pp`）** | — | — | **`0.1250`（`3/24`）** | — |

   - **已知单仓取舍如实记录**：`V3.2` 单文件 Python OOD 上的 `3/6` 误报全部来自同一无 `raise` 语句仓库 `GF_PY_OOD_MERKLE` 的 3 个洁净变体，在 `12` 条洁净切片上形成 `3/12 = 0.25` 的离散跳变；本项目未针对该仓库做任何特调，并在 8 仓库联合口径（`n_neg=24`）与真实 `Live72` 基准上保留完整诚实对比。
4. **严格留出 `Live72` 实机候选零 API 离线重评（`V3.1 -> V3.2 -> V3.3 -> V3.4`）**：

| `Live72` 切片（`24/24` 运行，`0` 付费 API） | `V3.1` `AUC` | `V3.2` `AUC` | `V3.3` `AUC` / `ECE` | **`V3.4` `AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **总体 DOM 模式（`n=72`：`30` 通 / `42` 败）** | `0.6448` | `0.6218` | `0.5968` / `0.3262` | **`0.6798`（`+8.30 pp`）** | **`0.7083`** | **`0.4762`** | `0.0667` | **`0.2554`** |
| **总体纯代码模式（`n=72`，无 DOM）** | `0.5171` | `0.5591` | `0.5464` / `0.4109` | **`0.5992`（`+5.28 pp`）** | **`0.5694`** | **`0.2143`** | **`0.0000`** | **`0.3752`** |
| **Python 纯代码（`n=36`：`21` 通 / `15` 败）** | `0.4270` | `0.4698` | `0.3905` / `0.3003` | **`0.6508`（`+26.03 pp`）** | **`0.8056`** | **`0.5333`** | **`0.0000`** | **`0.1649`** |
| **HTML DOM 模式（`n=36`：`9` 通 / `27` 败）** | `0.6091` | `0.6091` | `0.6091` / `0.3522` | `0.6070` | `0.6111` | `0.4444` | `0.2222` | `0.3523` |
| **HTML 纯代码（`n=36`，无 DOM）** | `0.3930` | `0.5556` | `0.5556` / `0.5215` | `0.5062` | `0.3333` | `0.0370` | **`0.0000`** | `0.5852` |

   - `Live72` `Best-of-3`（`n=24`）：`V3.4 DOM = 0.4167`、`V3.4 code_only = 0.4167`（相对 `V3.3` 的 `0.3750` 提升 `+4.17 pp`）。
   - **仍待解决（方向 3 范围）**：HTML 纯代码无 DOM 语义契约判别力仍受限于 `0.5062`（`ECE = 0.5852`），且 `Best-of-3` 尚未突破 `Oracle = 0.5833` 上限，需在后续方向 3 引入 Spec/Contract-Aware 上下文模态。
5. **全套 8 项回归验证（零回退、零付费 API）**：
   - **24 臂统一矩阵**（[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)）：`v34_omni_l1` 与 `v31 / v32 / v33_omni_l1` 并列第 1（**`Macro-4 = 0.9007`、`Macro-6 = 0.9315`**，`S1=0.9120`、`S2=0.8333`、`S3=0.8917`、`S4=0.9657`、`S5=0.9864`、`S6=6/6`）。
   - **外部审计**（[v34_external_audit.json](docs/v30/v34_external_audit.json)）：**`9/9` F1–F4 全部 `true`**，`quad_all4_auc = 0.9857`、`visual = 1.0`、`terminal = 0.8683`、`real_oss_ood_13apps_dom = 0.9709`、`more_itertools = 0.8750 / 0.8672`、`r_eff_raw = 14.35`、`peak_vram_mib = 685.0`。
   - **`H=2/3/4` 长视野规划**（[v34_long_horizon_planning_report.json](docs/v30/v34_long_horizon_planning_report.json)）：四模态未见应用 `H=2/3/4` 均 **`6/6`（`100%`）**（`p95 = 14.52 / 15.65 / 21.57 ms`）；绿地 OOD `H=3` 保持 **`3/4`（`75%`）全净、平均洁净步 `0.9167`**（`p95 = 49.51 ms`），且 3 个全净仓库 `max_risk` 均降至 `0.72` 拦截阈值以下（`AUDIT_LOG 0.6099 -> 0.5190`、`MD_PREVIEW 0.7331 -> 0.5768`、`JSONPATH 0.8668 -> 0.6146`）。
   - **Loop A–D、`m30_3` 与 MCP 冒烟**（[v34_llm_decision_loop_report.json](docs/v30/v34_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json) / [v34_mcp_smoke_report.json](docs/v30/v34_mcp_smoke_report.json)）：活跃权重 `v3.4_delta_ast_multifile`；`Loop A`（`42` 对真实回归）`Pass@1 = 0.8333`、`AUC = 0.8628`、节省全量 CI `21.99%`（定向 `11.19%`，`p95 = 37.98 ms`）；`Loop B`（`104` 条 OOD 前端编辑）`AUC = 0.9675`、`TPR = 0.8947`、`FPR = 0.0213`、规避渲染 `90.38%`（`p95 = 35.04 ms`）；`Loop C` `6/6`（`p95 = 48.05 ms`）；`Loop D` `ok: true`；`m30_3` `suite4_http_smoke_test.ok = true`（`plan_latency_ms = 25.77`）；`stdio` MCP CUDA 冒烟 `ok: true`（`6.89 s`）。
   - **单元测试**：TS 插件 **`10/10 PASS`**（`648 ms`），Python **`114/114 OK`**（`29.784 s`）。
- **报告与语料**：[v34_delta_ast_multifile_report.json](docs/v30/v34_delta_ast_multifile_report.json) · [v34_multifile_fullstack_exec_corpus.jsonl](data/v34_multifile_fullstack_exec_corpus.jsonl) · [v34_long_horizon_planning_report.json](docs/v30/v34_long_horizon_planning_report.json) · [v34_external_audit.json](docs/v30/v34_external_audit.json) · [v34_llm_decision_loop_report.json](docs/v30/v34_llm_decision_loop_report.json) · [v34_mcp_smoke_report.json](docs/v30/v34_mcp_smoke_report.json)。

### 1.5`V3.4-P1` 实机多模型非饱和对照：`Standalone LLM` vs `+V3.1` vs `+V3.2` vs `+V3.3`（`24/24` 完整运行、`72/72` 实机候选、`0` 跳过；校准持续改善并暴露合成 AST 分布偏移）

遵循顺序 A（先实机验证再做架构升级），在未修改任何 `V3.3` 权重与生产代码的前提下，复用 `12` 个完全未见的 3 文件硬基准仓（`6` Python + `6` HTML/CSS/JS，`12/12` starter 失败 / `12/12` 参考解通过 / `6/6` Edge CDP 探针正常），由 [eval_v33_live_llm_showdown.py](scripts/eval_v33_live_llm_showdown.py) 在 **`Kimi K3.2 Flash`** 与 **`GLM-5.3-Flash`** 上完成 **`24/24` 组配对运行、`72/72` 个实机候选（`30` 通过 / `42` 失败，`0` 跳过，耗时 `3709.8 s`）** 的实时对照；全部世界模型打分严格先于 Oracle 评测，且全量候选已归档至 [v33_live_showdown_candidates.jsonl](data/v33_live_showdown_candidates.jsonl)（`697.4 KiB`）供后续方向 2/3 零 API 离线重评。

1. **协议 3 · `72` 个实机候选判别力与校准度对比（正向与负向结果均如实记录）**：

| 评测切片（`72` 实机候选） | 指标 | `V3.1` | `V3.2` | **`V3.3`** | `V3.3 no_ctx` |
|---|---|---:|---:|---:|---:|
| **总体 DOM 模式（`n=72`：`30` 通 / `42` 败）** | `ROC-AUC` / `Acc@0.5` | `0.6448` / `0.6111` | `0.6218` / `0.6111` | `0.5968` / **`0.6389`** | `0.4976` / `0.4306` |
| **总体 DOM 模式** | `TPR@0.72` / `FPR@0.72` / `ECE` | `0.3095` / `0.0667` / `0.3694` | `0.3095` / `0.0667` / `0.3467` | **`0.3333`** / `0.0667` / **`0.3262`** | `0.0238` / `0.0000` / `0.5685` |
| **总体纯代码模式（`n=72`，无 DOM）** | `ROC-AUC` / `Acc@0.5` | `0.5171` / `0.4306` | **`0.5591`** / `0.4444` | `0.5464` / **`0.5278`** | `0.4976` / `0.4306` |
| **总体纯代码模式** | `TPR@0.72` / `FPR@0.72` / `ECE` | `0.0238` / `0.0000` / `0.5693` | `0.0476` / `0.0000` / `0.4745` | **`0.0714`** / `0.0000` / **`0.4109`** | `0.0238` / `0.0000` / `0.5685` |
| **Python 纯代码（`n=36`：`21` 通 / `15` 败）** | `ROC-AUC` / `Acc@0.5` / `ECE` | `0.4270` / `0.6111` / `0.3865` | **`0.4698`** / `0.6111` / `0.3418` | `0.3905` / **`0.6667`** / **`0.3003`** | `0.4302` / `0.6111` / `0.3826` |
| **HTML DOM 模式（`n=36`：`9` 通 / `27` 败）** | `ROC-AUC` / `TPR@0.72` / `FPR@0.72` | `0.6091` / `0.4444` / `0.2222` | `0.6091` / `0.4444` / `0.2222` | `0.6091` / `0.4444` / `0.2222` | — |
| **HTML 纯代码（`n=36`，无 DOM）** | `ROC-AUC` / `Acc@0.5` / `ECE` | `0.3930` / `0.2500` / `0.7521` | **`0.5556`** / `0.2778` / `0.6240` | **`0.5556`** / **`0.3889`** / **`0.5215`** | `0.4136` / `0.2500` / `0.7544` |

2. **协议 2 · 候选排序（`24` 组完整配对，`k=3` / `k=2`）**：
   - `Best-of-3`（`n=24`）：`1-shot = 0.4167`、`Mean Pass@1 = 0.4167`、`Oracle Pass@3 = 0.5833`、`static_rule = 0.5000`；`V3.1 DOM = 0.3750`、`V3.2 DOM = 0.4167`、`V3.3 DOM = 0.3750`；`V3.1 / V3.2 / V3.3 / V3.3 no_ctx` 纯代码均 `0.3750`。
   - `Best-of-2`（`n=24`）：`1-shot = 0.4167`、`Mean Pass@1 = 0.4167`、`Oracle Pass@2 = 0.5417`、`static_rule = 0.5000`；`V3.1 / V3.2 / V3.3` DOM 均 `0.3750`，`V3.3` 纯代码 `0.3750`。
   - 分模型 `Best-of-3`：`Kimi K3.2 Flash`（`n=12`）`1-shot = 0.5833`、`Oracle = 0.6667`、`V3.1 / V3.2 / V3.3 DOM = 0.5000`；`GLM-5.3-Flash`（`n=12`）`1-shot = 0.2500`、`Oracle = 0.5000`、`V3.2 DOM = 0.3333`、`V3.1 / V3.3 DOM = 0.2500`。
   - 注：与 §1.7 历史 `V3.1` 对照（`n=19`，缺少 `5` 题 GLM 前端，`Oracle = 0.7895`）不同，本次为全新随机采样的满额 `24/24` 更难样本集合（`Oracle = 0.5833`）。
3. **协议 1 · 写前门控（等预算 max-2 LLM 调用，共享 `c1`，`n=24`）**：
   - 单大模型基线：`first_write = 0.4167`、`final = 0.5000`（`12/24`）、`broken_disk_writes = 26`、`verifier_runs = 38`。
   - **`+V3.3` 默认 `ask_verify`**：`final = 0.5000`（`12/24`，零误拦回退，`6` 条纯神经 DOM 告警升级为确认与写后核验，`FP = 0`）。
   - **`+V3.3` 严格 `deny` 消融**：`c1` 混淆矩阵 `TP=5 / FP=1 / TN=9 / FN=9`（与 `V3.1`、`V3.2` 完全一致），节省校验次数 **`13.16%`**（`38 -> 33`），`broken_disk_writes` 由 `26` 降至 `22`；因盲重试缺少测试报错堆栈，`final = 0.4583`（`11/24`）。
4. **实机暴露的核心负向发现与 `V3.4` 方向 2/3 直接依据（如实记录）**：
   - **正向确认**：上下文适配器相对 `V3.3 no_ctx` 在总体纯代码上显著更优（`AUC 0.5464 vs 0.4976`、`Acc@0.5 0.5278 vs 0.4306`、`ECE 0.4109 vs 0.5685`）；在失败的 `GLM-5.3-Flash::V31_PY_DAG_PLANNER` `c1=0` 上，`V3.3` 给出 `0.688`（`V3.1=0.001`、`V3.2=0.003`、`V3.3 no_ctx=0.002`）。
   - **关键负向发现 1（Python AST-24 合成-实机分布偏移）**：虽然 `V3.3` 在离线绿地 OOD 达成 `PY AUC = 0.8229`，但在真实大模型生成的 3 文件 `3,000–8,000` 字符 Python 候选上，`PY code_only ROC-AUC` 由 `V3.2` 的 `0.4698` 降至 **`0.3905`**；`ast_telemetry_summary` 显示 `21/21` 通过候选全部 `parsed_ok`，而 `15` 个失败候选中 **`5/15` 触发 `safe_fallback`**（局部/截断 hunk 绕过了 AST 头）、`3/15` 为 `syntax_err`、`7/15` 为 `parsed_ok`。绝对 AST 计数对合成变异体（短小单文件）过拟合，且未能表征“修改前后相对结构变化（`Delta-AST`）”。
   - **关键负向发现 2（前端 DOM 头冻结与 L1 偶发误报）**：`V3.1/V3.2/V3.3` 共用同一冻结 DOM 头（HTML DOM `AUC = 0.6091`），且有 `1` 个通过候选触发 `css_clip` L1 标志。
   - **关键负向发现 3（无规格契约的纯语义逻辑上限）**：多例失败（如 `CRON_SCHED`、`EXPR_EVAL`、`PIVOT_GRID`、`TREE_CHECK`、`MODAL_WIZARD`、`TIMELINE_ZOOM`）涉及跨文件接口契约与多步状态机逻辑，无任务规格/测试契约输入时纯 diff 模型无法可靠区分，直接支持后续推进 **方向 2（`Delta-AST` + JS/TS AST + 扩容实机风格语料）** 与 **方向 3（Spec/Contract-Aware 上下文模态）**。
- **报告与归档**：[v33_live_llm_showdown_report.json](docs/v30/v33_live_llm_showdown_report.json) · [v33_live_showdown_candidates.jsonl](data/v33_live_showdown_candidates.jsonl)（回归单测：Python `113/113 OK` / `32.242 s`，TS `10/10 PASS`）。

### 1.6`V3.3` 解耦 Python AST-24 结构适配器与门控语义上下文适配器（`10/10` 晋升、`0.0` 漂移、光滑 `tanh` 门控、零 OOD 窥探嵌套 Group-CV 自动定标、绿地 OOD `AUC 0.8464` / `PY 0.8229`、`H=3` 全净 `50% -> 75%`）

针对 `V3.2` 已记录的瓶颈（冻结 `125M` UniXcoder 在未见 Python 单字符/运算符翻转上的 `FPR@0.72 = 0.5000`）以及首版审查发现的局部 hunk AST 退化、门控死梯度与校准选择偏差风险，完成彻底修复并基于冻结 `V3.1` 权重（`data/code_jepa_v31_omni.pt`）执行严格零 OOD 窥探的解耦双分支重训（`max_abs_non_code_drift = 0.0`，全部评测 `0` 付费 API 调用）：

1. **证伪实验与纯标准库 AST-24 遥测加固**：
   - **被证伪假设**：Top-2-Layer UniXcoder LoRA（`r=8`，layers 10–11 `q/v`）在 4-fold Python 训练 Group-CV 上仅得 **`OOF AUC = 0.4971`**（接近随机，已淘汰）。
   - **AST-24 工程修复**（[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py)）：新增 `_apply_unified_diff_to_source(current_code, diff_text)`（支持 `=== FILE: <name> ===` bundle 头剥离与 `±3` 行模糊上下文对齐）；`extract_code_ast_telemetry(diff_text, current_code="")` 截断 GNU `diff -u` `+++ ` 制表符时间戳、按文件独立解析多文件 Python diff，且对无 `current_code` 可重建的局部 hunk（`+new_start > 1`）不再误标 `SyntaxError`（回退至 `res_direct`），在 `v32_greenfield_exec_corpus.jsonl` 的 `110` 条 Python 样本上准确恢复为 `100` 正常解析 / `10` 真实语法错误缺陷；在 `v28` `60` 条真实局部 Python hunk 探针中，`safe_fallback=27` 集合 **`FPR@0.72 = 0.0000`**（全 `60` 条 `parsed_ok=27, syntax_err=8, safe_fallback=27`，`AUC = 0.9967`、`FPR@0.72 = 0.0667`、`TPR@0.72 = 0.9667`）。
2. **光滑 `tanh` 门控、解耦双分支与纯训练集嵌套 Group-CV 自动定标**：
   - **架构修复**（[v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) / [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py)）：将 `code_ast_gate_strength` 由 `clamp(0.0, 1.0)`（零点梯度恒为 `0`）替换为光滑 **`torch.tanh(self.code_ast_gate_strength)`**（初值 `0.0` 保持第 0 步位级一致且零点梯度为 `1.0`）；在 `ast_active` 整批 Python 场景下跳过无谓的 `code_context_head` 前向计算；修复 `rollout()` 在 `h >= 1` 时复用 `code_0`（与 `OmniWorldV3BeamPlanner.plan_beam` 语义对齐）；服务端顶部导入 `extract_code_ast_telemetry` 并在 `/world-v3/predict` 与 `/world-v3/plan` 透传 `current_code`。
   - **零 OOD 窥探自动定标**（[train_v33_ast_context_adapter.py](scripts/train_v33_ast_context_adapter.py)）：移除单仓验证集划分与手工负样本权重，统一使用 `--target-oof-fpr 0.125` 在全量训练集嵌套 Group-CV OOF 上执行标准无权 Platt 自动选参（`grid = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]`）：
     - `Stage A`（Python AST 分支，`1,473` 参数，**8 个训练仓、`88` 条 4-fold Group-CV**）：`OOF AUC = 0.6771`、`Acc@0.5 = 0.6023`、`TPR@0.72 = 0.4062`、`FPR@0.72 = 0.1250`、`ECE = 0.2253`、各折门控 `[0.788, 0.7489, 0.7895, 0.7959]`；自动选中 `nw=3.0`（`eff_T=1.0, eff_bias=0.7149`），最终 **`tanh` 门控强度 `gate_strength = 0.7575`**。
     - `Stage B`（前端/非 Python 语义分支，`306,929` 参数，**4 个训练仓、`44` 条 4-fold LORO Group-CV**）：`OOF AUC = 0.9375`、`Acc@0.5 = 0.8864`、`TPR@0.72 = 0.7812`、`FPR@0.72 = 0.0000`、`ECE = 0.1068`；自动选中 `nw=1.5`（`eff_T=1.0, eff_bias=0.9613`）。
   - 共更新 `308,406` 个参数，以 `run_id=c1754202acb9` 通过 **`10/10` 晋升门禁**并原子发布 [code_jepa_v33_omni.pt](data/code_jepa_v33_omni.pt)（`92.76 MiB`，训练峰值显存 `592.2 MiB`，耗时 `73.6 s`）。
3. **绿地 OOD 分域对比（`4` 个未见仓库，`0` 泄漏）**：

| 绿地 OOD 切片 | `V3.1` `ROC-AUC` | `V3.2` `ROC-AUC` / `FPR@0.72` | **`V3.3` `ROC-AUC`** | **`Acc@0.5`** | **`TPR@0.72`** | **`FPR@0.72`** | **`ECE`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **总体（`n=44`：`32` 缺陷 / `12` 洁净）** | `0.5339` | `0.6953` / `0.2500` | **`0.8464`（`+31.25 pp` vs `V3.1`）** | **`0.7955`** | **`0.6562`** | **`0.1667`（`2/12`）** | **`0.1202`** |
| **Python 后端（`n=22`：`16` 缺陷 / `6` 洁净）** | `0.5625` | `0.6771` / `0.5000` | **`0.8229`（`+26.04 pp` vs `V3.1`）** | `0.6818` | **`0.6250`** | **`0.1667`（`1/6`）** | `0.1926` |
| **前端 HTML/CSS/JS（`n=22`：`16` 缺陷 / `6` 洁净）** | `0.4583` | `0.9167` / `0.0000` | **`0.9271`（`+46.88 pp` vs `V3.1`）** | **`0.9091`（`20/22`）** | **`0.6875`（`11/16`）** | **`0.1667`（`1/6`）** | **`0.1378`** |
| **无上下文门控复核（`code=None`）** | `0.5391` | `0.5391` / `0.0000` | `0.5391`（位级一致） | `0.2727` | `0.0000` | `0.0000` | `0.7046` |

4. **`H=2/3/4` 长视野规划评测**（[v33_long_horizon_planning_report.json](docs/v30/v33_long_horizon_planning_report.json)）：
   - 四模态未见应用（`6` 个应用）：`V3.1 / V3.2 / V3.3` 在 `H=2 / 3 / 4` 均保持 **`6/6`（`100%`）安全规划率**；`V3.3` `p95` 延迟为 `20.19 ms / 17.13 ms / 24.37 ms`。
   - 绿地 OOD 顺序 `H=3` 规划（`4` 个未见仓库）：`V3.1` `0/4`（平均洁净步 `0.5833`）→ `V3.2` `2/4`（`0.7500`）→ **`V3.3` `3/4`（`75.0%`），平均洁净步占比 `0.9167`（`11/12` 步洁净），`p95 = 57.51 ms`**（`GF_FE_OOD_AUDIT_LOG`、`GF_FE_OOD_MD_PREVIEW`、`GF_PY_OOD_JSONPATH` 均达 `3/3` 全洁净；`GF_PY_OOD_MERKLE` 为 `2/3`）。
5. **全套回归、22 臂统一矩阵、外部审计与 MCP 实机冒烟（零回退）**：
   - **22 臂统一矩阵**（[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)）：`v33_omni_l1` 与 `v32_omni_l1`、`v31_omni_l1` 并列第一（**`Macro-4 = 0.9007`、`Macro-6 = 0.9315`**，`S1=0.9120`、`S2=0.8333`、`S3=0.8917`、`S4=0.9657`、`S5=0.9864`、`S6=6/6`）。
   - **外部审计**（[v33_external_audit.json](docs/v30/v33_external_audit.json)）：**`9/9` F1–F4 全部 `true`**，`code_head_no_dom_auc = 0.9227`，`more_itertools = 0.8750`，`r_eff_raw = 14.35`，`peak_vram_mib = 685.0`。
   - **Loop A–D 与 `m30_3`**（[v33_llm_decision_loop_report.json](docs/v30/v33_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)）：活跃权重 `v3.3_ast_ctx_cal`；`Loop A`（`43` 对真实 CI 回归）`Pass@1 = 0.8372`、`AUC = 0.8605`、`Acc@0.5 = 0.7093`、`Prec(deny) = 0.8148`、节省全量 CI `22.21%`（定向 `17.61%`，`p95 = 58.94 ms`）；`Loop B`（`104` 条 OOD 前端编辑）`AUC = 0.9675`、`TPR = 0.8947`、`FPR = 0.0213`、规避渲染 `90.38%`（`p95 = 54.09 ms`）；`Loop C` `6/6`（`p95 = 83.68 ms`）；`Loop D` `ok: true`；`m30_3` `suite4_http_smoke_test.ok = true`。
   - **单测与 MCP 实机冒烟**：Python 单测 **`113/113 OK`**（`43.524 s`，新增 `+++` 时间戳、局部 hunk 安全退化、`current_code` 完整重建与 bundle 头剥离、多文件解析、光滑 `tanh` 零点梯度、`rollout` 多步复用及显式 `--ckpt` 映射断言）、TS 插件单测 **`10/10 PASS`**；`stdio` MCP CUDA 冒烟 [v33_mcp_smoke_report.json](docs/v30/v33_mcp_smoke_report.json) **`ok: true`**（`17.07 s`，`v3.3_ast_ctx_cal`）。
- **报告**：[v33_ast_context_adapter_report.json](docs/v30/v33_ast_context_adapter_report.json) · [v33_long_horizon_planning_report.json](docs/v30/v33_long_horizon_planning_report.json) · [v33_external_audit.json](docs/v30/v33_external_audit.json) · [v33_llm_decision_loop_report.json](docs/v30/v33_llm_decision_loop_report.json) · [v33_mcp_smoke_report.json](docs/v30/v33_mcp_smoke_report.json)。

### 1.7`V3.2` 门控上下文感知 Code-Adapter、16 仓可执行绿地语料与 `H=2/3/4` 长视野规划（`9/9` 晋升、`0.0` 漂移、前端绿地 OOD `AUC 0.9167`、`H=3` 绿地全净 `0% -> 50%`）

基于 `V3.1` 冻结权重（`data/code_jepa_v31_omni.pt`）执行严格零泄漏增量升级，保持非上下文参数 `100%` 冻结（`max_abs_non_code_drift = 0.0`），全部评测 `0` 付费 API 调用：

1. **零干扰门控上下文架构与跨领域对齐**：在 [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) 新增 `enable_code_context_adapter`（零初始化 `code_context_head: 2328 -> 128 -> 32 -> 1`、`code_context_log_temp`、`code_context_logit_bias`），显式拼接混合池化特征对比 `[ctx_feat, act_feat, act_feat - ctx_feat, topo_24]`，并严格限定在 `code is not None` 且 `has_ctx = max(|act_feat - ctx_feat|) > 1e-4` 时激活（同时修复 `OmniWorldV3BeamPlanner.plan_beam` 漏传 `code_0` 的问题）；`code=None` 与 `code=act_code` 自状态调用均与 `V3.1` 位级一致。训练脚本 [train_v32_context_code_adapter.py](scripts/train_v32_context_code_adapter.py) 仅更新 `306,931` 个参数（`306,929` 头部 + `2` 校准参数），融合 4 路分层绿地语料、`v28_train_diffs` 真实编辑前上下文、`oss_fe_fit` 前端上下文与跨领域 clean/bug 均值对齐正则（`w_align=0.10`）；在未见内部验证组（`v28_val=88`、`fe_val_bal=22`、`gf_val_bal=12`）上拟合上下文专属 OOF Platt 校准（`eff_T=1.0, eff_bias=0.3917, cal_neg_weight=1.8`），以 `run_id=f6f1e9f5022b` 通过 **`9/9` 晋升门禁**并原子发布 [code_jepa_v32_omni.pt](data/code_jepa_v32_omni.pt)（`92.75 MiB`）。
2. **16 仓真实可执行绿地语料（`0%` 重叠）**：[build_v32_greenfield_corpus.py](scripts/build_v32_greenfield_corpus.py) 生成并实机验证 `16/16` 个全新仓库（`10` Python 后端：`8 train / 2 ood`；`6` HTML/CSS/JS 前端，经 headless Edge CDP 验证：`4 train / 2 ood`），产出 [v32_greenfield_exec_corpus.jsonl](data/v32_greenfield_exec_corpus.jsonl)（`176` 条：`pass=48`、`fail=128`、`train=132`、`ood=44`，含 `cf5_compound` 与 `cf6_partial` 复合缺陷变体）。
3. **绿地 OOD 分域结果与已知局限（如实记录）**：

| 绿地 OOD 切片（`4` 个未见仓库，`0` 泄漏） | `V3.1` 基线 `ROC-AUC` | `V3.2` `ROC-AUC` | `Acc@0.5` | `TPR@0.72` | `FPR@0.72` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|
| **总体（`n=44`：`32` 缺陷 / `12` 洁净）** | `0.5339` | **`0.6953`（`+16.14 pp`）** | `0.2955 -> 0.7045` | `0.0000 -> 0.3750` | `0.0000 -> 0.2500` | `0.6818 -> 0.2113` |
| **前端 HTML/CSS/JS（`n=22`）** | `0.4583` | **`0.9167`（`+45.84 pp`）** | `0.6818` | `0.1250` | **`0.0000`（`0/6`）** | `0.2867` |
| **Python 后端（`n=22`）** | `0.5625` | **`0.6771`（`+11.46 pp`）** | `0.7273` | `0.6250` | **`0.5000`（`3/6`）** | `0.1685` |
| **无上下文门控复核（`code=None`）** | `0.5391` | `0.5391`（位级一致） | `0.2727` | `0.0000` | `0.0000` | `0.7046` |

   - **已知局限（面向 `V3.3`）**：冻结 `125M` UniXcoder 在未见 Python 单文件 30–50 行算法实现中，对单字符/运算符翻转（如边界比较或守卫缺失）的表征可分性存在上限，导致 Python 绿地 OOD 切片虽有 `+11.46 pp` AUC 提升，但 `FPR@0.72` 仍为 `0.5000`（`3/6` 洁净实现被标高风险）；前端绿地多文件结构与事件监听缺陷则已达到 `0.9167` AUC 与 `0.0000` FPR。
4. **`H=2/3/4` 长视野规划评测**（[eval_v32_long_horizon_planning.py](scripts/eval_v32_long_horizon_planning.py) / [v32_long_horizon_planning_report.json](docs/v30/v32_long_horizon_planning_report.json)）：
   - 四模态未见应用（`6` 个应用）：`V3.1` 与 `V3.2` 在 `H=2 / 3 / 4` 均保持 **`6/6`（`100%`）安全规划率**，`V3.2` `p95` 延迟分别为 `14.26 ms / 17.24 ms / 17.16 ms`。
   - 绿地 OOD 顺序 `H=3` 规划（`4` 个未见仓库，含复合/局部缺陷候选）：`V3.1` 全 3 步洁净率为 `0/4`（`0.0%`）、平均洁净步占比 `0.5833`；**`V3.2` 提升至 `2/4`（`50.0%`）、平均洁净步占比 `0.7500`（`+16.67 pp`），`p95 = 36.41 ms`**（`GF_FE_OOD_AUDIT_LOG` 与 `GF_PY_OOD_JSONPATH` 达成 `3/3` 全洁净）。
5. **全套回归、统一矩阵、外部审计与 MCP 实机冒烟（位级无回退）**：
   - **20 臂统一矩阵**（[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)）：新增 `v32_omni` / `v32_omni_l1`；`v32_omni_l1` 与 `v31_omni_l1` 并列第一（**`Macro-4 = 0.9007`、`Macro-6 = 0.9315`**，`S1=0.9120`、`S2=0.8333`、`S3=0.8917`、`S4=0.9657`、`S5=0.9864`、`S6=6/6`）。
   - **外部审计**（[v32_external_audit.json](docs/v30/v32_external_audit.json)）：**`9/9` F1–F4 全部 `true`**，`code_head_no_dom_auc = 0.9227`，`more_itertools = 0.8750`，`r_eff_raw = 14.35`，`peak_vram_mib = 685.0`。
   - **Loop A–D 与 `m30_3`**（[v32_llm_decision_loop_report.json](docs/v30/v32_llm_decision_loop_report.json) / [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)）：活跃权重 `v3.2_ctx_greenfield_cal`；`Loop A`（`43` 对真实 CI 回归）`Pass@1 = 0.8372`、`AUC = 0.8605`、`Acc@0.5 = 0.7093`、`Prec(deny) = 0.8148`、节省全量 CI `22.22%`（`p95 = 34.58 ms`）；`Loop B`（`104` 条 OOD 前端编辑）`AUC = 0.9675`、`TPR = 0.8947`、`FPR = 0.0213`、规避渲染 `90.38%`（`p95 = 33.38 ms`）；`Loop C` `6/6`（`p95 = 42.17 ms`）；`Loop D` `ok: true`；`m30_3` `suite4_http_smoke_test.ok = true`。
   - **单测与 MCP 实机冒烟**：Python 单测 **`111/111 OK`**（`35.797 s`）、TS 插件单测 **`10/10 PASS`**；`stdio` MCP CUDA 冒烟 [v32_mcp_smoke_report.json](docs/v30/v32_mcp_smoke_report.json) **`ok: true`**（`8.93 s`，`v3.2_ctx_greenfield_cal`）。

### 1.8 `V3.1.0` 零依赖 `stdio` MCP Server、一键 Quickstart / Smoke CLI 与集成文档（`110/110` 单测、实机 CUDA `7.97 s` 冒烟全通）

将 `V3.1` 预测器（`data/code_jepa_v31_omni.pt`，外部审计 `9/9`、`Macro-6 0.9315`、实机 Best-of-3 `+21.05 pp` / 前端 `+28.57 pp`）封装为标准零外部依赖的 **MCP JSON-RPC 2.0 `stdio` 服务**，可直接接入 Antigravity、Claude Code、Cursor、Codex 等外部 coding agent：

1. **零依赖 MCP 协议层与入口**：[mcp_server.py](packages/world-model/src/jepa_world_model/mcp_server.py)（纯 Python 标准库）与 [code_jepa_mcp_server.py](scripts/code_jepa_mcp_server.py) 支持外部 Guard 服务代理模式与 `--in-process` 单命令嵌入式模式，严格对齐 `v3_decision.ts` 生产策略（默认 `dom_neural_only_policy="ask_verify"`、`block_threshold=0.72`、`ask_threshold=0.55`、`ood_epi_threshold=3.0`），并支持可选 `Bearer` 认证；暴露 `jepa_health`、`jepa_predict_write`、`jepa_rank_patches`、`jepa_plan_sequence` 共 4 个工具。
2. **一键 Quickstart 与端到端冒烟 CLI**：[code_jepa_quickstart.py](scripts/code_jepa_quickstart.py) 提供 `--smoke`、`--serve`、`--print-mcp-config` 三条命令；并修复了显式传默认权重路径 `data/code_jepa_v31_omni.pt` 时 `checkpoint_version` 回退为文件名 stem 的小缺陷，现准确报告 `"v3.1_code_cal_noisy_or"`。
3. **验证与文档**：
   - 新增 [test_mcp_server.py](packages/world-model/tests/test_mcp_server.py)（JSON-RPC 生命周期/错误码、`ask_verify` vs `deny`、`Bearer` 鉴权、4 工具与真实子进程 `stdio` 往返）；Python 全量单测 **`110/110 OK`**（`34.65 s`），TypeScript 插件单测 **`10/10 PASS`**。
   - RTX 4060 实机 `stdio` MCP 冒烟 [v31_mcp_smoke_report.json](docs/v30/v31_mcp_smoke_report.json)（**`ok: true`，`7.97 s`，`cuda`，`v3.1_code_cal_noisy_or`**）：`empty_noop=allow (is_noop=true)`、`clean_html=allow (0.0)`、`bad_css_clip=deny (0.9997, ['css_clip'])`、`jepa_rank_patches` 选中 `clean_type_guard` 并拒绝 `broken_silent_except`、`jepa_plan_sequence` 批准 `['clean_add_badge', 'clean_ui_border']`（`max_risk=0.1584`）。
   - 完整架构图、配置片段与 `v3.1.0` 说明见 [V31_MCP_AND_QUICKSTART.md](docs/v30/V31_MCP_AND_QUICKSTART.md)。

### 1.9 `V3.1` 实机多模型非饱和对照：单大模型 vs `+V3.0g` vs `+V3.1`（DOM 与纯代码双模式，`Best-of-3 +21.05 pp`、前端 `+28.57 pp`）

新建 **12 个完全未见的 3 文件硬基准仓库**（6 个纯标准库 Python 后端 + 6 个交互式前端 HTML/CSS/JS 应用，与训练集、`S1–S6` 及历史任务严格 `0%` 重叠；基线门禁 [v31_live_showdown_tasks.py](scripts/v31_live_showdown_tasks.py) 已验证 `12/12` starter 失败、`12/12` 参考解通过、`6/6` Edge CDP `dom_0` 探针正常），由 [eval_v31_live_llm_showdown.py](scripts/eval_v31_live_llm_showdown.py) 在 **`Kimi K3.2 Flash`** 与 **`GLM-5.3-Flash`** 上执行实时对照（计划 `24` 组 × `3` 候选；因 `GLM-5.3-Flash` 上游接口在第 `20/24` 题及随后的 `25s / 15s` 双次健康探针连续超时，以下分母严格按已完成的 **`19` 组配对运行 / `57` 个实机候选** 计算，`12/12` Python + `7/12` 前端）。所有世界模型打分严格在 Oracle 评测之前完成。

| 协议 2 · 候选排序（`19` 组非饱和实机运行，`k=3`） | 总体（`n=19`） | Python 后端（`n=12`） | 前端 HTML/CSS/JS（`n=7`） | `Kimi K3.2 Flash`（`n=12`） | `GLM-5.3-Flash`（`n=7`） |
|---|---:|---:|---:|---:|---:|
| **单大模型 1-shot（`c1`）** | `0.4737` | `0.6667` | `0.1429` | `0.5833` | `0.2857` |
| **单大模型 Mean Pass@1** | `0.5263` | `0.6944` | `0.2381` | `0.5833` | `0.4286` |
| **静态规则 Best-of-3** | `0.5789` | `0.8333` | `0.1429` | `0.5833` | `0.5714` |
| **`+V3.0g` 纯代码 Best-of-3（无 DOM）** | `0.6316` | `0.8333` | `0.2857` | `0.5833` | `0.7143` |
| **`+V3.0g` DOM Best-of-3** | `0.6842` | `0.8333` | `0.4286` | `0.6667` | `0.7143` |
| **`+V3.1` 纯代码 Best-of-3（无 DOM）** | **`0.6842`（`+21.05 pp`）** | **`0.8333`** | **`0.4286`（`+28.57 pp`）** | **`0.6667`** | **`0.7143`** |
| **`+V3.1` DOM Best-of-3** | **`0.6842`（`+21.05 pp`）** | **`0.8333`** | **`0.4286`（`+28.57 pp`）** | **`0.6667`** | **`0.7143`** |
| **Oracle Pass@3 上限** | `0.7895` | `0.9167` | `0.5714` | `0.7500` | `0.8571` |

- **协议 2 · Best-of-2（`n=19`）**：1-shot `0.4737` / Mean Pass@1 `0.5263` / `V3.0g` 纯代码 `0.5263` / **`V3.1` 纯代码 `0.5789`** / **`V3.1` DOM `0.5789`** / Oracle `0.6316`。
- **协议 1 · 写前门控（等预算 max-2 LLM 调用，共享 `c1`，`n=19`）**：
  - 单大模型基线：`first_write 0.4737` / `final 0.7895`（`15/19`），`broken_disk_writes = 14`，`verifier_runs = 29`。
  - **`+V3.1` 默认 `ask_verify`**：`final 0.7895`（`15/19`，零误拦回退；`FP = 0`，将 `3` 条纯神经 DOM 告警转入 `ask_verify`），`verifier_runs = 29`。
  - **`+V3.1` 严格 `deny` 消融**：`c1` 混淆矩阵 `TP=3 / FP=0 / TN=9 / FN=7`，`first_write` 由 `0.4737` 升至 **`0.5263`**，节省 `10.34%` 校验次数（`29 -> 26`），`broken_disk_writes` 由 `14` 降至 `12`；因盲重试无测试报错堆栈，`final` 为 `0.7368`（`14/19`）。
- **协议 3 · `57` 个实机候选判别力（`30` 通过 / `27` 失败）**：
  - **L1 静态规则误报清零**：通过候选 L1 标记 **`0/30`**；总体 `FPR@0.72 = 1/30 = 3.33%`，`deny` 捕获 `9/27` 失败候选（另 `ask` `2` 个）。
  - **纯代码前端显著升级（无 DOM 探针）**：HTML `code-only` ROC-AUC 由 `V3.0g` 的 `0.3625` 提升至 **`V3.1` 的 `0.5500`（`+18.75 pp`）**，并使 `V3.1` 纯代码 Best-of-3 在前端追平 DOM 模式（均 `0.4286`）。
  - **DOM 模式**：总体 ROC-AUC `0.7722`（`V3.0g 0.7735`），HTML DOM ROC-AUC **`0.7375`**（`TPR@0.72 = 0.5625`、`FPR@0.72 = 0.2000`）。
- **实测暴露的局限与 `V3.2` 定向方向（如实记录）**：
  1. **新建功能大 diff 的单候选绝对召回缺口**：在 80–200 行新增功能代码上，`V3.1` Python 单候选 `TPR@0.72 = 0.0000`（`mean_risk_fail = 0.0894`，`AUC = 0.6473`），HTML 纯代码 `TPR@0.72 = 0.0000`（`mean_risk_fail = 0.0323`）；说明当前模型在 **Best-of-N 相对排序** 与 **DOM 探针门控** 上有效，但对绿地新功能中的算法/状态机逻辑缺陷缺乏单样本绝对判别力。
  2. **上游接口缺口**：`5` 道 `GLM-5.3-Flash` 前端题（`PIVOT_GRID`、`TREE_CHECK`、`MODAL_WIZARD`、`TIMELINE_ZOOM`、`CMD_PALETTE`）因上游连续超时未纳入分母，已在报告字段 `skipped_upstream_outage_runs` 如实标注。
- **报告与代码**：[v31_live_llm_showdown_report.json](docs/v30/v31_live_llm_showdown_report.json) · [v31_live_showdown_tasks.py](scripts/v31_live_showdown_tasks.py) · [eval_v31_live_llm_showdown.py](scripts/eval_v31_live_llm_showdown.py)（回归测试：Python `106/106 OK`、TS `10/10 PASS`）。

### 1.10 `V3.1` 概率 Noisy-OR 正交 L1 融合与外科手术式 Code-Adapter 标定（外部审计 `9/9`、`Macro-4 0.9007`、`Macro-6 0.9315`、`code-only OSS AUC 0.9227`）

在 `V3.0g` 冻结权重（`data/code_jepa_v30e_omni.pt`）基础上完成两项严格零泄漏改进，全部 `0` 付费 API 调用：

1. **概率 Noisy-OR 正交 L1 融合**：将 [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py)（`score_with_orthogonal_l1`）、[eval_v30_external_audit.py](scripts/eval_v30_external_audit.py) 与 [eval_multiversion_unified_matrix.py](scripts/eval_multiversion_unified_matrix.py) 的融合公式由 `max(nr, 0.55*nr + 0.45*l1_pen)` 升级为独立概率并集 `1.0 - (1.0 - nr) * (1.0 - l1_pen)`（`hard_block` 仍置 `1.0`），消除神经分数高于 `l1_pen` 时静态合同门禁信号被吞噬的问题（矩阵保留全部 16 个旧臂，新增 `v31_omni` / `v31_omni_l1` 共 18 臂）。
2. **外科手术式 Code-Adapter 续训与 `code=None` 均衡 Platt 标定**：[train_v31_code_adapter.py](scripts/train_v31_code_adapter.py) 仅解冻 `code_direct_pool` 与 `code_direct_head`（`504,882` 参数，`max_abs_non_code_drift = 0.0`），使用 `L2-SP` 锚定（`weight_decay=0.0`，`l2_sp=2e-4`）、冻结 `V3.0e` 训练集 logit 蒸馏（`w_distill=0.60`，覆盖 `c_tr`、`omni_tr_pairs`、`v28_tr_pairs`）与训练集真实开源前端 diff（`oss_tr` 128 条 + `v30e_clean_feature_dom_corpus` 96 条 + `quad_tr` 130 条，均以 `dom=None` 纯代码模式输入，与 `S1–S6` 及 10 个实机仓库零重叠）。后验 Platt 标定严格在 `code=None` 几何与类别均衡 `oss_fe` 训练集子集上拟合（`T=1.0, bias=-0.2699`，`min_temp=1.0`），以 `run_id=26e863443918` 通过 **`8/8` 晋升门禁**并原子发布 [code_jepa_v31_omni.pt](data/code_jepa_v31_omni.pt)（`91.57 MiB`）。

| 零泄漏基准（RTX 4060，离线 `0` 付费 API） | `V3.0e` / `V3.0g` | **`V3.1`（Noisy-OR + Code-Adapter）** | 变化 |
|---|---:|---:|---:|
| **外部审计 `F1–F4` 证伪门禁** | `8/9` | **`9/9`（首次全通）** | `+1` |
| **18 臂统一矩阵 · `Macro-4`（纯神经 / `+L1`）** | `0.8676` / `0.8746` | **`0.8739` / `0.9007`（首次 ≥ `0.90`）** | **`+2.61 pp`** |
| **18 臂统一矩阵 · `Macro-6`（纯神经 / `+L1`）** | `0.9095` / `0.9142` | **`0.9136` / `0.9315`（历史最高）** | **`+1.73 pp`** |
| **`S1` 11 仓封存多 hunk（`acc` / `AUC`）** | `0.9120` / `0.9305` | **`0.9120` / `0.9312`**（`long 0.9372`） | `long +0.53 pp` |
| **`S2` M4-C2 24 对微妙回归（纯神经 / `+L1`）** | `0.7917` / `0.8125` | **`0.7917` / `0.8333`**（`AUC 0.7292 / 0.7517`） | **`+2.08 pp`** |
| **`S3` M1 CF-120（纯神经 / `+L1`）** | `0.8000` / `0.8083` | **`0.8250` / `0.8917`**（`CF-1..4+L1 1.00`） | **`+8.34 pp`** |
| **`S4` 13 个未见 OSS 应用（`dom_head` / `code-only`）** | `0.9709` / `0.6077` | **`0.9709` / `0.9227`**（矩阵 `+L1 0.9657`） | **`+31.50 pp`** |
| **`S5` 四模态 `H=1` / `S6` `H=2` 规划** | `0.9864` / `6/6` | **`0.9864` / `6/6`**（`ECE 0.0123`，`r_eff 14.35`） | 零遗忘 |
| **`more_itertools` 16 对可执行回归（外部审计）** | `0.8125` | **`0.8750`**（`AUC 0.8672`） | **`+6.25 pp`** |
| **Loop A（`42` 对真实可执行 Python 补丁）** | `Pass@1 0.8333` / `AUC 0.8583` / `Acc@0.5 0.7143` | **`Pass@1 0.8333` / `AUC 0.8611` / `Acc@0.5 0.7143`** | `Prec(deny) 0.8148`，CI 省时 **`+21.96%`**，定向 **`+12.59%`**，`p95 39.44 ms` |
| **Loop B（`104` 行真实 OSS DOM）** | `AUC 0.9686` / `TPR 0.8772` / `FPR 0.0213` | **`AUC 0.9675` / `TPR 0.8947` / `FPR 0.0213`** | `Prec 0.9808`（`51 TP / 1 FP`），免渲染 **`90.38%`**，`p95 34.96 ms` |
| **Loop C / Loop D（实时 Node 插件 E2E）** | `6/6` / `ok: true` | **`6/6` (`p95 50.34 ms`) / `ok: true`** | `clean_html=allow (0.0001)`，`bad_html=deny (0.9954)`，`plan_approved=true` |
| **Python / TS 单测与显存** | `106/106` / `10/10` | **`106/106 OK` / `10/10 PASS`** | 审计峰值 `683.6 MiB`，训练峰值 `702.2 MiB` |

- **已知局限与校准权衡（如实记录）**：
  1. **裸单行 `return` 表达式改写保守性**：在无新增前置校验的裸单行 `return` 变更（如 `clean_float_cast`: `return a / b -> return float(a) / float(b)`）上，`V3.0e` 已打分 `0.6914–0.7347`，`V3.1` 保守打分为 `0.9180`；但 `broken_silent_except` 与 `clean_float_cast` 的成对 logit 间隔由 `V3.0e` 的 `+2.47` 扩大至 `+3.43`，[live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs) 校验防御性补丁 `clean_type_guard` 入选的同时确认 `clean_float_cast` 仍保持成对排序第 1（`rank_pair_top1="clean_float_cast"`）。防御性 Python 补丁（`clean_guard_none`: `0.0007`、`clean_type_hint`: `0.1148`、`clean_docstring`: `0.0004`）均维持低风险。
  2. **未见补丁大规模校准复核（`code=None` 在线模式，共 `8,261` 条）**：`S1` 封存 500 条 `AUC 0.9269`（`V3.0e 0.9264`）、`Acc@0.5 0.8540`（`0.8480`）、`TPR@0.72 0.7720`（`0.7680`）；`c_ood` 7,761 条 `AUC 0.8273`（`0.8268`）、`Acc@0.5 0.8476`（`0.8467`）、`FPR@0.72 0.0179`（持平）。
  3. **早期失败实验留档**：初版 `code=ht` 非均衡 Platt 标定将 `bias_code` 压至 `-0.5397`，导致 `Loop A Acc@0.5` 降至 `0.6860`；强 L2-SP 版本（`l2_sp=2e-3`）使 `S2+L1` 降至 `0.7917`（`7/8` 未晋升）；`l2_sp=5e-4` 虽达 `Macro-6 0.9343` / `S3+L1 0.9167`，但 `S1` 降至 `0.9040`（`7/8` 未晋升）。最终晋升版 `l2_sp=2e-4` 为唯一通过 `8/8` 晋升门禁且 `Loop A Acc@0.5 >= 0.70` 的配置。
  4. **`S3` 剩余误差与 `Loop A` 漏报**：`CF-5`（`0.75`）与 `CF-6`（`0.60`）仍是反事实短板；`Loop A` 单补丁 `TPR(deny)` 为 `0.5238`，主要漏报集中在无静态合同违例的纯语义/边界算法变更。
- **报告**：[v31_code_adapter_report.json](docs/v30/v31_code_adapter_report.json) · [v31_external_audit.json](docs/v30/v31_external_audit.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)（`36.3 s`）· [v31_llm_decision_loop_report.json](docs/v30/v31_llm_decision_loop_report.json)（`338.7 s`）。

### 1.11 `V3.0g` 生产级加固：`ask_verify` 默认化、空 diff 无操作保护与单行 `<style>` strip 修复（`M4-C 21/21`、`Macro-6 0.9142`）

基于 §1.11 非饱和实机对照的 3 项直接工程结论完成零重训加固：

1. **插件默认策略切换为 `ask_verify`**：[v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts) 与 [index.ts](packages/dsh-jepa-plugin/src/index.ts) 将 `domNeuralOnlyPolicy` 默认值由 `'deny'` 调整为 `'ask_verify'`（仍支持显式传 `'deny'`），将无 L1 标志且非 `hard_block` 的纯神经 DOM 高风险告警路由至确认与写后核验，带 L1 标志或 `hard_block` 的告警仍严格 `'deny'`。
2. **服务端空/无操作 diff 保护**：[rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 在 `world_v3_predict` 中对 `ev_mod != "terminal"` 且 `diff` 为空的请求提前返回 `decision="allow"`、`combined_risk=0.0`、`is_noop=True`，避免 `dom` 头对空 diff 误报 `1.0000`（终端遥测 `diff=""` 仍正常走 Terminal-Adapter）。
3. **单行 `<style>` strip 检测严格隔离至 L1**：[v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) 的 `ct[7]` 新增基于 `_CSS_PROP_RE.findall` 与 `n_add > 0` 门控的单行 HTML `<style>` 剥离检测；[spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) 的 `topo_24` 保持逐位冻结（原因：§1.11 前的旧测试 `S2` 存在无尾换行单行 diff，若直接改 `topo[22]` 会使 `v30e_omni_l1` 的 `Macro-6` 由 `0.9142` 降至 `0.8968`；严格隔离至 L1 后既补齐 `21/21` 召回又零分布偏移）。

| 验证套件（RTX 4060，离线零泄漏，`0` 付费 API） | `V3.0f`（加固前） | **`V3.0g`（加固后）** | 备注 |
|---|---:|---:|---|
| **Python 全量单测 / TS 插件单测** | `106/106` / `10/10` | **`106/106 OK` / `10/10 PASS`** | 新增空 diff、`style_strip` 与默认 `ask_verify` 断言 |
| **`M4-C` 24 对微妙回归 L1 审计（good FP / 目标命中）** | `0/24` / `19/21` | **`0/24` / `21/21`（`100%`）** | 单行 `<style>` strip（`S_UI_03` / `S_UI_08`）补齐 |
| **16 变体统一矩阵 · `v30e_omni_l1` Macro-4 / Macro-6** | `0.8746` / `0.9142` | **`0.8746` / `0.9142`** | `S1=0.9120`、`S2=0.8125`、`S3=0.8083`、`S4=0.9658`、`S5=0.9864`、`S6=6/6` |
| **外部审计 `F1–F4` 直接重测** | `8/9` | **`8/9`** | `dom_head=0.9709`（`+L1 0.9716`），`m4c2=0.7917/0.8125`，`r_eff=14.35`，`683.6 MiB` |
| **Loop A（`42` 对真实可执行 Python 补丁）** | `0.8140` (`43` 对) | **`Pass@1 0.8333` / `AUC 0.8583`** | 全量 CI 省时 **`+21.99%`** / 定向 **`+10.43%`** / `p95=39.16 ms` |
| **Loop B（`104` 行真实 OSS DOM）** | `0.9686` / `0.9804` | **`AUC 0.9686` / `FPR 0.0213` / 精确率 `0.9804`** | 免渲染 `89.42%`，`p95=35.62 ms` |
| **Loop C / Loop D** | `6/6` / `ok: true` | **`6/6` (`p95 43.47 ms`) / `ok: true`** | `bad_html=deny`，`clean_html=allow` |

- **报告**：[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)（`37.8 s`、`737.1 MiB`）· [v30g_external_audit.json](docs/v30/v30g_external_audit.json) · [v30g_llm_decision_loop_report.json](docs/v30/v30g_llm_decision_loop_report.json)（`318.5 s`）。

### 1.12 `V3.0f` L1 静态合同门禁精度治理与非饱和双模型实机对照（L1 误报清零、`ask_verify` 实证止损、`Best-of-2 +10.0 pp`）

针对 §1.12 多文件实机对照中暴露的 5 处 L1 静态正则过粗问题（`0` 重训神经权重，仅修改纯推理期规则 [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) 并补充正/负单测 [test_v27_m3.py](packages/world-model/tests/test_v27_m3.py)）：**(1)** `signature_break` 按 `(file_path, fn_name)` 分文件索引；**(2)** `silent_except` 要求相邻 `except ...: pass/...` 块或 JS 空 `catch(){}`；**(3)** `silent_fallback` 仅在 `except` 块内或同 diff 删除 `raise` 时触发；**(4)** `css_clip` 要求同 CSS 规则块内 `overflow(-y)?: hidden/clip` 配对紧高度（`<=220px` 或 `0`）或 `!important`；**(5)** `destructive_op` 保留无条件高危（`TRUNCATE/DROP TABLE/DATABASE`、`rm -rf`、`shutil.rmtree`、`db|conn|table|localStorage|sessionStorage|indexedDB|cookies.clear()`），普通 `.clear()`/`.drop()` 仅在同 hunk 替换定向删除/更新时触发。

- **离线零泄漏回归验证（`0` 付费 API，全部无回退）**：
  - Python 全量单测 **`106/106 OK`**（`30.95 s`），TypeScript 插件单测 **`10/10 PASS`**；`M4-C` 24 对微妙回归审计：**`good_fps = 0/24`**，L1 目标类别命中 **`19/21`**（`signature_break 3/3`、`silent_except 3/3`、`silent_fallback 2/2`、`destructive_op 3/3`、`css_clip 3/3`、`event_dropped 5/5`；未命中 `2` 项为既有 `topo[22]` 单行 HTML `style_strip`）。
  - 16 变体统一矩阵（[multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)，`33.9 s`、`737.1 MiB`）：`v30e_omni_l1` 完整保持 **`Macro-4 0.8746` / `Macro-6 0.9142`**（`S1=0.9120`、`S2=0.8125`、`S3=0.8083`、`S4=0.9658`、`S5=0.9864`、`S6=6/6`）。
  - 外部审计（[v30f_external_audit.json](docs/v30/v30f_external_audit.json)）：**`8/9` F1–F4 通过**（`real_oss_ood_13apps_dom = 0.9709` / `+L1 0.9716`、`r_eff = 14.35`、`683.6 MiB`）；唯一未过项仍为 `F1_no_neg_transfer_m1_l1_vs_0.9000`（`0.8083`）。
  - 闭环 Loop A–D（[v30f_llm_decision_loop_report.json](docs/v30/v30f_llm_decision_loop_report.json)，`307.7 s`）：Loop A（`43` 对真实可执行 Python 补丁）**`Pass@1 0.8140` / `AUC 0.8561` / 全量 CI 省时 `+20.67%` / 定向 `+11.10%` / `p95 = 35.80 ms`**（`6` 例单补丁 FP 均无 L1 标志）；Loop B **`AUC 0.9686` / `FPR(deny) 0.0213` / 精确率 `0.9804` / 免渲染 `89.42%` / `p95 = 34.88 ms`**；Loop C **`6/6`（`p95 = 47.68 ms`）**；Loop D **`ok: true`**。
- **非饱和多文件实机对照（`10` 仓 × `2` 模型 = `20` 组 / `40` 候选，`2196.6 s`）**：复用 §1.12 全部 `10` 个多文件仓（[eval_v30f_nonsaturated_showdown.py](scripts/eval_v30f_nonsaturated_showdown.py) · [v30f_nonsaturated_showdown_report.json](docs/v30/v30f_nonsaturated_showdown_report.json)），选用轻量模型 **`Kimi K3.2 Flash`**（`max_tokens=10000`）与 **`Hy4.1 Flash`**（`max_tokens=14000`）；注：`MiniMax-M3.1-Flash` 因在 `MF_PY_LEDGER_MULTI` 输出 `38.9k` 字符推理耗尽长度且耗时 `232 s/次` 被替换，`Doubao-Seed-Code` / `Doubao-Seed-2.1-Turbo` 返回 HTTP `429`，`hy4` 超时。门禁查询严格先于 oracle 评测：

| 协议与指标（`20` 组 / 分模型 / 分策略） | Arm A · 单大模型 | Arm B · `+V3.0e/V3.0f` (`deny`) | Arm B · `ask_verify`（模拟） |
|---|---:|---:|---:|
| **总计（`20` 组）· `c1` 通过 / 最终通过** | `15/20` / **`16/20` (`0.80`)** | `15/20` / `14/20` (`0.70`) | `15/20` / **`16/20` (`0.80`)** |
| **总计 · 验证次数 / 坏写入 / API / Token** | `25` / `9` / `25` / `227,262` | `24` (`-4.0%`) / `10` / `28` / `270,250` | `25` / `9` / **`25` / `227,262`** |
| **总计 · `c1` 混淆矩阵 (`TP / FP / TN / FN`)** | — | **`1 / 3 / 12 / 4`**（HTTP 均 `271.92 ms`） | **`4/4` 纯神经 DOM 升级确认（`0` 拦截）** |
| **`Kimi K3.2 Flash`（`10` 组）· 最终 / `TP/FP/TN/FN`** | `10/10` / `11` 调用 (`31,043`) | **`10/10` / `0/0/9/1`** (`0` 额外 Token) | `10/10` (`esc=0`) |
| **`Hy4.1 Flash`（`10` 组）· 最终 / `TP/FP/TN/FN`** | `6/10` / `14` 调用 (`196,219`) | `4/10` / `1/3/3/3` (`17` 调用) | **`6/10` (`esc=4`)** |
| **通过候选（`30` 个）L1 标志 / `deny` FP（vs `V3.0c`）** | — | L1 **`1/30`**（`silent_fallback:1`）；`deny` **`7/30`（HTML `7/17`）** | `V3.0c` 为 **`14/30`（HTML `14/17`）** |
| **协议 2 · 成对 Best-of-2（`20` 组总计）** | `Vanilla 0.75` / `Mean@1 0.75` | **`V3.0e+V3.0f 0.85` (`17/20`, `+10.0 pp`)** | `Static 0.85` / `V3.0c 0.90` / `Oracle 0.90` |

- **诚实局限与核心发现**：
  1. **`V3.0f` 将 L1 噪音几乎清零**：`40` 个多文件候选中 L1 触发 **`0` 例 `deny/hard_block` FP**，通过候选上仅 `1/30` 触发 `silent_fallback` `ask`（较 §1.12 `16/19` Python `ask` 与 `3/3` `c1` `deny` FP 大幅收敛）。
  2. **`domNeuralOnlyPolicy='ask_verify'` 在实机上验证显著优于默认 `'deny'`**：`Hy4.1 Flash` 前端 `4` 例 `c1` `deny` 均为无 L1 标志的纯神经 DOM 告警；默认 `'deny'` 导致 `DATA_GRID`（`0.9807`）与 `DRAWER_NOTIF`（`0.9981`）在重试时退化失败（最终 `16/20 → 14/20`、Token `+18.92%`），而 `'ask_verify'` 全部 `4/4` 升级为确认与写后核验，零额外调用保持 `16/20`。
  3. **成对 Best-of-2 显著提升**：`Kimi K3.2 Flash` 上 `V3.0e+V3.0f` 达 **`10/10` (`1.0000 = Oracle`)**，超越 `Vanilla`（`0.90`）与 `Static`（`0.90`）；总体较 `Vanilla`/`Mean@1` 提升 **`+10.0 pp`**。
  4. **失败构成如实拆分**：`40` 个候选中共 `10` 例失败——`6` 例为 `Hy4.1 Flash` 耗尽 `14k` 推理预算的 `empty_length` 空 diff，`3` 例为 `length` 部分截断（`SyntaxError`×2、`validation failed`×1），仅 `1` 例为 `finish_reason=stop` 语义错误（`Kimi::MF_PY_CACHE_TIER c1 AssertionError`，`V3.0e` 以 `0.0001 < 0.0002` 正确选出 `c2`）。另观察到 `dom` 模式下空 diff 返回了 `1.0000` 风险，后续可在服务端增加空 diff 保护。

### 1.13 双模型 × 10 多文件仓库实机对照：`V3.0e` 较 `V3.0c` 将前端假阳性削减 `58.8%`（诚实记录天花板效应与 L1 静态规则误报）

在 **10 个严格未见的多文件仓库**（每仓 `3` 个文件、`0%` 训练/OOD 重叠：`5` 个 Python 后端仓 `=== FILE: <name> ===` 格式 + `5` 个多文件前端应用 `index.html / styles.css / app.js`，经无头 Edge CDP 采集真实 20 维 `dom_0`；`10/10` 初始基线与负向自测在调用 LLM 前全部通过）× **2 个推理模型**（主模型 `DeepSeek-V4.1-Flash` `max_tokens=16000`；快速 Flash 基线 `GLM-5.3-Flash` `max_tokens=12000`，因 `Qwen3.8-Flash` 探针超 `25.1 s` 超时回退）共 **`20` 组配对运行 / `40` 个候选补丁**（总耗时 **`1762.3 s`**）上，通过本地真实 HTTP 服务并行挂载 `data/code_jepa_v30e_omni.pt` 与参考臂 `data/code_jepa_v30c_omni.pt`（门禁查询严格先于 oracle 评测，零隐藏测试集泄漏），完成等预算写前门禁与成对 Best-of-2 实测（[eval_v30e_multifile_llm_showdown.py](scripts/eval_v30e_multifile_llm_showdown.py) · [v30e_multifile_llm_showdown_report.json](docs/v30/v30e_multifile_llm_showdown_report.json)）：

| 协议与指标（`20` 组配对运行 / 分模型 / 分模态） | Arm A · 单大模型 | Arm B · `+ V3.0e` 写前门禁 | 变化 / 备注 |
|---|---:|---:|---|
| **总计（`20` 组）· 首次候选 / 首次接受写入 / 最终通过率** | `1.0000` / `1.0000` / **`1.0000` (`20/20`)** | `1.0000` / `1.0000` / **`1.0000` (`20/20`)** | `c1` 全通（天花板效应）；`40` 候选中仅 `GLM` 的 `2` 个 `c2` 失败 |
| **总计 · 验证/渲染次数 / 破坏磁盘写入** | `20` / `0` | `20` / `0` | 节省验证率 `0.0%`；HTTP 门禁均耗时 **`282.98 ms`** |
| **总计 · API 调用 / 总 Token / 平均耗时** | `20` / `153,141` / `40.67 s` | `23` / `186,975` / `49.59 s` | 多耗 `3` 次重试（`+33,834` tokens / **`+22.09%`**、`+8.93 s`） |
| **总计 · `c1` 门禁混淆矩阵 (`TP / FP / TN / FN`)** | — | **`0 / 3 / 17 / 0`** | `3` 例 FP **全部**带 L1 标志且全部落在 `DeepSeek-V4.1-Flash` |
| **`DeepSeek-V4.1-Flash`（`10` 组）· `TP/FP/TN/FN` / Token** | `10` / `119,317` | `0 / 3 / 7 / 0` / `153,151` | `c1+c2` 为 `20/20`；`3` 例 FP 为 `SCHEDULER_DAG`、`KANBAN_MODAL`、`DRAWER_NOTIF` |
| **`GLM-5.3-Flash`（`10` 组）· `TP/FP/TN/FN` / Token** | `10` / `33,824` | **`0 / 0 / 10 / 0`** / **`33,824`** | `0` 额外 API 调用、`0` 额外 Token、均延迟仅 **`+0.22 s`** |
| **纯神经 DOM `c1` `deny` FP（`10` 组前端）/ `V3.0c` 对比** | — | **`0/10` (`0.00%`)** | `V3.0e` 前端总 `c1` `deny` 为 `2/10`（均含 `css_clip`），`V3.0c` 达 **`8/10`** |
| **通过候选（`c1+c2`，`38` 个）`deny` FP：`V3.0e` vs `V3.0c`** | — | **`9/38`（PY `2/19`，HTML `7/19`）** | 对比 `V3.0c` 的 **`19/38`（PY `2/19`，HTML `17/19`）**，前端 FP 降低 **`58.8%`** |
| **协议 2 · 成对 Best-of-2（`20` 组总计）** | `Vanilla 1.0000` / `Mean@1 0.9500` | **`V3.0e Bo2 0.9500`** | `Static 1.0000`、`V3.0c Bo2 1.0000`（并列 `0.9999` 取 `c1`）、`Oracle 1.0000` |

- **关键工程发现与诚实局限**：
  1. **`V3.0e` 神经 DOM 修复在真实多文件前端代码上得到实机验证**：在 `38` 个通过候选中，前端 `risk >= 0.72` 误报由 `V3.0c` 的 `17/19` 降至 **`7/19`**；`c1` 阶段纯神经 DOM `deny` 误报为 **`0/10`**（`DATA_GRID` `ask 0.6073`、`FORM_WIZARD` `allow 0.1328`、`BUDGET_CHART` `allow 0.0019`、`GLM` 前端 `5/5` 零 `deny`）。
  2. **当前剩余误报主因已从神经 DOM 头转移至 L1 静态正则**：`DeepSeek-V4.1-Flash` 的 `3` 例 `c1` `deny` FP 全部携带 L1 标志——`MF_PY_SCHEDULER_DAG`（`neural=0.0006` 但触发 `hard_block`、`['destructive_op', 'silent_except']`）以及 `MF_FE_KANBAN_MODAL` / `MF_FE_DRAWER_NOTIF`（均触发 `['css_clip']`）；因此模拟开启 `domNeuralOnlyPolicy='ask_verify'` 升级 `0/3` 例。此外 Python 通过候选中 `16/19` 触发 `ask`（多为 `silent_fallback`）。
  3. **成对 Best-of-2 与失败模式分析**：`GLM-5.3-Flash` 的 `2` 例 `c2` 失败分别为 `MF_PY_CACHE_TIER`（`ValueError: not enough values to unpack (expected 3, got 2)`，`V3.0e` 以 `0.3376 < 0.3378` 正确选出 `c1`）和 `MF_FE_DRAWER_NOTIF`（`feature=toast missing/hidden`，属于无 DOM 裁剪/崩溃的纯交互逻辑缺失，`V3.0e` 评分 `c1=0.4595 > c2=0.3676` 错选 `c2`）。
- **后续改进方向**：在单/多文件推理模型任务已达 `c1 = 100%` 天花板的前提下，下一步应聚焦 **(a)** `V3.0f` L1 静态规则精度治理（收敛 `css_clip`、`destructive_op`、`silent_fallback` 在合法多文件编辑上的误报）与 **(b)** 引入真实有失败率的 bug-fix / 非推理弱模型语料以测出真实 `TP` 与验证节省率。

### 1.14 V3.0e 手术式 DOM-Adapter 假阳性修复（实质性功能语料 + `min_temp=1.0`，单模型 `Macro-6 0.9142` 新高、`Loop B` 精确率 `0.9804`）

针对实机对照（§1.14）暴露的前端 DOM-Adapter 假阳性问题（`V3.0c/V3.0d` 仅在小型合成变更上拟合 `T=0.4356`，将合法功能新增误判为 `deny(1.000)`），在严格零重叠前提下构建了 **`174` 行真实无头 Edge CDP 验证的实质性前端功能语料**（[build_v30e_clean_feature_dom_corpus.py](scripts/build_v30e_clean_feature_dom_corpus.py) -> [v30e_clean_feature_dom_corpus.jsonl](data/v30e_clean_feature_dom_corpus.jsonl)，覆盖筛选栏、隐藏 `display:none` 确认弹窗、输入表单、排序切换、主题切换、状态徽章；`16` 训练应用 `96/96` 通过、`13` 未见 OOD 应用 `78/78` 通过、`0%` 重叠），并基于 `data/code_jepa_v30d_omni.pt`（原权重保留）执行仅更新 DOM 子模块的手术式续训（[train_v30e_dom_fp_fix.py](scripts/train_v30e_dom_fp_fix.py)，`930,345` 可训参数，`update_ema(..., dom_only=True)`，训练集 Platt 强制 `min_temp=1.0` 得 **`T=1.0, bias=-0.002`**，晋升门禁 **`7/7 PASS`**，原子发布至 [code_jepa_v30e_omni.pt](data/code_jepa_v30e_omni.pt) `91.57 MiB`）：

- **插件安全升级与服务端默认切换**：[rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 默认加载优先级调整为 `v30e → v30d → v30c → v30`；[packages/dsh-jepa-plugin](packages/dsh-jepa-plugin/src/v3_decision.ts) 新增可选策略 `domNeuralOnlyPolicy?: 'deny' | 'ask_verify'`（默认 `'deny'` 保持向后兼容，开启 `'ask_verify'` 时可将无 L1 标志且非 `hard_block` 的纯神经 DOM 高风险告警降级为确认 + 写后核验）。

| 评测指标（RTX 4060，离线零泄漏，`0` 付费 API） | `V3.0d`（修复前） | **`V3.0e`（修复后默认）** | 变化 / 备注 |
|---|---:|---:|---|
| **OOD 实质性前端功能集（`13` 未见应用，`78` 行）`deny` 假阳性率** | `28/78`（`35.90%`） | **`0/78`（`0.00%`）** | `ask+deny` FP 由 `31/78` 降至 **`0/78`**；均风险 `0.3972 → 0.0004` |
| **`6` 个参考通过 `FE_EDIT_*` 任务（`0%` 训练接触）`deny` 假阳性率** | `5/6`（`83.33%`） | **`1/6`（`16.67%`）** | 均风险 `0.8161 → 0.3253`（唯一超阈值 `FE_EDIT_INVOICE_CALC = 0.7328` 无 L1 标志） |
| **S4 · 13 真实 OSS DOM (`104` 行) AUC / Acc@0.5 / ECE** | `0.9518` / `0.9135` / `0.0836` | **`0.9668` / `0.9231` / `0.0634`** | 外部审计 `dom_head` 升至 **`0.9709`**（`+L1 0.9716`） |
| **闭环 Loop B (`104` 行) ROC-AUC / `FPR(deny)` / 精确率** | `0.9573` / `0.0851` (`4/47`) / `0.9286` | **`0.9686` / `0.0213` (`1/47`) / `0.9804`** | `TPR(deny) 0.8772`、`TPR(deny+ask) 0.9298`、免渲染 **`89.42%`**、`p95 = 34.80 ms` |
| **16 变体统一矩阵 · 纯神经 Macro-4 / Macro-6** | `0.8639` / `0.9072` | **`0.8676` / `0.9095`** | `S1–S3` 与 `V3.0d` 逐位一致 |
| **16 变体统一矩阵 · `+L1` Macro-4 / Macro-6（全库新高）** | `0.8717` / `0.9125` | **`0.8746` / `0.9142`** | 领先 `V3.0d+L1`（`0.9125`）与 `Tri-Expert+L1`（`0.9015`） |
| **外部审计 F1–F4 直接重测 / 非 DOM 最大漂移** | `7/9` / `1.86e-09` | **`8/9`** / **`1.86e-09`** | `F3_ece_improved_on_quad` 恢复通过（`0.0123 == 0.0123`），`r_eff=14.35` |
| **闭环 Loop C / Loop D** | `6/6` / `ok: true` | **`6/6` (`p95 53.70 ms`) / `ok: true`** | `clean_html=0.0001`、`bad_html=0.9916`、`py_write=0.7347`、`p95=14.43 ms` |

- **如实记录未过项与细微权衡**：外部审计唯一未过项仍为 `F1_no_neg_transfer_m1_l1_vs_0.9000: false`（`0.8083`）；Loop B 触发 Tier-2 浏览器复核由 `4/104` 升至 `11/104`（免渲染率 `96.15% → 89.42%`）；Loop A（`42` 对可执行 Python 补丁）单补丁门禁保持不变（`Acc@0.5 0.7143`、`TPR deny 0.5476`、`Prec 0.7931`），成对 `Pass@1` 为 `0.8095`（`AUC 0.8577`，较 `V3.0d` 差 1 对 / `0.0006` AUC）。
- **验证与报告**：TS 插件 **`10/10 PASS`**；Python 全量单测 **`105/105 OK`**；[eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) Exit `0`（`p95 = 15.53–66.63 ms`、`http_smoke ok: true`）。报告：[v30e_clean_feature_corpus_summary.json](docs/v30/v30e_clean_feature_corpus_summary.json) · [v30e_dom_fp_fix_report.json](docs/v30/v30e_dom_fp_fix_report.json) · [v30e_external_audit.json](docs/v30/v30e_external_audit.json) · [v30e_llm_decision_loop_report.json](docs/v30/v30e_llm_decision_loop_report.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)（`37.2 s`、`737.1 MiB`）。

### 1.15 单大模型 vs 大模型 + `V3.0d` 预测器 12 任务实机对照（诚实记录天花板效应与前端 DOM 假阳性）

在 12 个严格未见的可执行编辑任务（`6` 个 Python 后端 + `6` 个交互式 HTML/CSS/JS 前端，初始基线 `12/12` 通过，前端通过无头 Edge CDP 采集真实 20 维 `dom_0`）上，通过本地真实 HTTP 服务挂载 `data/code_jepa_v30d_omni.pt`（并并行挂载 `data/code_jepa_v30c_omni.pt` 作为 Best-of-2 参考臂），与单独运行 `DeepSeek-V4.1-Flash`（`temperature=0.6`、`max_tokens=6000`、SSE 流式，总耗时 **`413.3 s`**）开展等预算配对实测（[eval_v30d_live_llm_showdown.py](scripts/eval_v30d_live_llm_showdown.py) · [v30d_live_llm_showdown_report.json](docs/v30/v30d_live_llm_showdown_report.json)）：

| 协议与指标（12 任务总计 / 分模态） | Arm A · 单 `DeepSeek-V4.1-Flash` | Arm B · `DeepSeek-V4.1-Flash + V3.0d` 写前门禁 | 变化 / 备注 |
|---|---:|---:|---|
| **总计（`12` 任务）· 首次写入通过率 / 最终通过率** | `1.0000` / **`1.0000` (`12/12`)** | `1.0000` / **`1.0000` (`12/12`)** | 出现明显天花板效应（`c1` 与 `c2` 共 `24/24` 全部通过） |
| **总计 · 验证/渲染次数 / 破坏磁盘写入** | `12` / `0` | `12` / `0` | 节省验证率 `0.0%` |
| **总计 · API 调用次数 / 总 Token / 均耗时** | `12` / `28,571` / `10.57 s` | `14` / `33,791` / `12.58 s` | 因前端 `2` 例假阳性多消耗 `2` 次重试（`+5,220` tokens / `+18.27%`、`+2.01 s`） |
| **总计 · `c1` 门禁混淆矩阵 (`TP / FP / TN / FN`)** | — | **`0 / 2 / 10 / 0`** | 无漏检（`c1` 无失败样本）；`2` 例假阳性全在前端 |
| **Python 后端（`6` 任务）· 混淆矩阵 / API / Token** | `6` / `15,697` | **`0 / 0 / 6 / 0`** / `6` / `15,697` | `c1` 风险 `0.0001–0.0570`（`c1+c2` 全部 `12/12` 正确放行，均额外延迟 `257.7 ms`） |
| **前端 HTML/CSS/JS（`6` 任务）· 混淆矩阵 / API / Token** | `6` / `12,874` | `0 / 2 / 4 / 0` / `8` / `18,094` | `FE_EDIT_INVOICE_CALC` 与 `FE_EDIT_MODAL_CONFIRM` 均被 `V3.0d` 与 `V3.0c` 误判为 `deny(1.000)` |
| **Protocol 2 · 配对 Best-of-2（`12` 任务）** | `Vanilla 1.0000` · `Mean@1 1.0000` | `Static 1.0000` · `V3.0d 1.0000` · `V3.0c 1.0000` | `Oracle@2 1.0000`（全部候选均为通过样本） |

- **关键实证发现与后续改进指向**：
  1. **任务难度与推理模型天花板效应**：在充足推理预算（`max_tokens=6000`）下，`DeepSeek-V4.1-Flash` 在全部 12 个单文件编辑任务（`c1` 与 `c2` 共 `24/24`）一次通过，未能提供足够多的真实错误补丁来拉开 Arm A 与 Arm B 的最终通过率差异；需在多文件仓库级缺陷修复或引入弱/小模型对照时进一步评估闭环拦截收益。（另注：先前 `max_tokens=2400` 诊断运行因推理 token 耗尽发生截断，未纳入本表，但观察到在截断产生 `SyntaxError` 的 `2` 个样本上 `V3.0d` 均正确将通过候选排在首位：`0.0983` vs `0.0246` 与 `0.9682 deny` vs `0.0002 allow`。）
  2. **暴露真实前端 DOM-Adapter 过锐化假阳性**：在 `6` 个 Python 任务（`c1+c2` 共 `12` 个通过补丁）上，`V3.0d` 达成 **`0/12` 假阳性**（风险 `0.0001–0.1781`）；但在 `6` 个前端功能新增任务（`c1+c2` 共 `12` 个通过补丁）上，`V3.0d` 与 `V3.0c` 均给出 **`5/12` 假阳性 `deny` 与 `1/12` `ask`**（其中 `FE_EDIT_INVOICE_CALC` 与 `FE_EDIT_MODAL_CONFIRM` 的 `c1` 均无 L1 标志却触发 `neural_risk=1.000`）。原因指向 `V3.0c` DOM-Adapter 仅在 `16` 个小型开源 DOM 应用的合成变更上拟合了较锐利的温度参数 `T=0.4356`，对包含新 `<input>` / `display:none` 弹窗等合法功能编辑存在过自信误拦截。后续需扩充“合法前端功能新增”负样本并重校准 `dom` 头，或在 `dom` 模态高风险拦截前引入轻量级确定性/Tier-2 浏览器复核。

### 1.16 V3.0d 手术式 Terminal-Adapter 与 Code-Adapter 续训（单模型 `Macro-6 0.9125` 新高、`7/9` 外部审计直接实测通过、单补丁门禁校准修复）

基于 `data/code_jepa_v30c_omni.pt`（原权重保留未覆盖），在不改动共享表征、`dom_branch`、`vis_branch` 与既有 `event_heads["code"]` 权重（保持 `.eval()` 冻结）的前提下，新增可选零初始化残差适配器并分两阶段完成续训（[train_v30d_term_code_adapters.py](scripts/train_v30d_term_code_adapters.py)，耗时 **`68.5 s`**、峰值显存 **`1026.7 MiB`**、`0` 次浏览器渲染、`0` 次付费 API、`23,971,642` 总参数，晋升门禁 **`7/7 PASS`** 并发布至 [code_jepa_v30d_omni.pt](data/code_jepa_v30d_omni.pt) `91.56 MiB`）：

- **Stage 1 · Terminal-Adapter**（`973,170` 可训参数：`event_heads["terminal"]`、`term_telemetry_head`、`next_branch_heads["term"]`）：在 `github_commits_bge_clean_v2.npz` 训练集（`0..21,915`）上训练并仅于训练集拟合 Platt 校准（`T=0.848, bias=0.0384`）。`terminal_bge_5479` AUC 由 `0.6288` 提升至 **`0.8683`**（超出 `TB 4.1 P2` `0.8164` 基线 **`+0.0519`**；屏蔽数值遥测特征时为 `0.6112`；ECE `0.0514`）。另行在 `TB-4.1 Dev`（`5` 个任务、`1,833` 条转移、零 `heldout12` 重叠）执行留一任务交叉验证，均值 AUC 为 `0.6820`（各折 `[0.6038, 0.7545, 0.6521, 0.5793, 0.8204]`）。
- **Stage 2 · Code-Adapter**（`504,882` 可训参数：零初始化残差 `code_direct_pool` + `code_direct_head`）：在完整 `c_tr`（`29,380` 行，含未配对 `is_revert` 行）、`5,750` 对 `omni_v4` 与 `446` 对 `v28_train_diffs`（`12` 仓、与封存集 `0%` 重叠）上训练，并仅于训练集施加 `T>=1.0` Platt 校准（`T=1.0, bias=-0.2353`）。DOM/Visual 非目标路径最大绝对数值漂移仅 **`1.86e-09`**。
- **服务端默认加载、终端对齐与向后兼容**：[v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) 新增 `term_num_dim=36`、`term_act_num_dim=20`、`enable_term_telemetry_adapter`、`enable_code_direct_adapter` 与零初始化 `event_logit_bias`（旧权重 `strict=True` 无损兼容），并在 `rollout()` 与 `OmniWorldV3BeamPlanner.plan_beam()` 全链路透传 `term_num` / `term_act_num`；[rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 默认加载优先级调整为 `v30d → v30c → v30`，对非法/非有限 `term_num` / `term_act_num` 返回 HTTP `400`，在 `auto` 路由下存在终端数值遥测时优先选择 `terminal` 并使用 BGE `384-d` 零填充至 `768-d` 编码终端动作以对齐训练分布（同步补齐 TypeScript 客户端 [client.ts](packages/dsh-jepa-plugin/src/client.ts) 与 [types.ts](packages/dsh-jepa-plugin/src/types.ts) 序列化）。

| 评测套件与关键指标（RTX 4060，离线零泄漏） | `V3.0c`（前序默认） | **`V3.0d`（当前默认）** | 变化 / 备注 |
|---|---:|---:|---|
| **14 变体统一矩阵 · 纯神经 Macro-4 / Macro-6** | `0.7837` / `0.8538` | **`0.8639` / `0.9072`** | `+0.0802` / `+0.0534`（[v30d_adapters_report.json](docs/v30/v30d_adapters_report.json) 口径为 `0.9070`） |
| **14 变体统一矩阵 · `+L1` Macro-4 / Macro-6（全库新高）** | `0.8563` / `0.9022` | **`0.8717` / `0.9125`** | 领先 `V3.0c+L1` 与 `Tri-Expert+L1`（`0.9015`）；`S1 0.9120` / `S2 0.8125` / `S3 0.8083` / `S4 0.9541` / `S5 0.9879` / `S6 6/6` |
| **S2 · M4-C2 微扰回归 (`24` 对) 神经 / `+L1`** | `0.7083` / `0.7500` | **`0.7917` (`AUC 0.6892`) / `0.8125`** | 超越 `V2.7c`（`0.7500`） |
| **S3 · M1 CF-120 (`120` 对) 神经 / `+L1`** | `0.5667` / `0.8333` | **`0.8000` (`AUC 0.6459`) / `0.8083`** | 神经 **`+23.33 pp`**；`CF-1=1.00 / CF-2=1.00 / CF-3=0.65 / CF-4=0.50 / CF-5=0.70(+L1 0.75) / CF-6=0.95` |
| **外部审计 · `Visual V2.6b (363)` / `Terminal BGE (5,479)`** | `1.0000` / `0.6288` | **`1.0000` / `0.8683`** | 直接重测 `7/9` F1–F4 门禁通过（`r_eff=14.21`、`peak_vram=683.6 MiB`） |
| **外部审计 · `13 真实 OSS DOM` (`dom_head` / `code_no_dom`)** | `0.9601` / `0.4714` | **`0.9601` / `0.6077`** | DOM 零漂移，无 DOM 代码头提升 `+0.1363` |
| **外部审计 · `11 封存仓` (`all_acc / all_auc / multi / long`)** | `0.9080 / 0.9364` | `0.8960 / 0.9225 / 0.9457 / 0.9460` | 矩阵脚本（`s1` 口径）为 `0.9120 / 0.9302`；`more_itertools_16exec` 升至 **`0.8125 / AUC 0.8633`** |
| **闭环 Loop A · 单补丁门禁（`42` 对，绝对阈值 `ask=0.55 / block=0.72`）** | `Acc@0.5 0.5122` · `TPR deny 0.0000` · `deny+ask 0.0488` | **`Acc@0.5 0.7143` · `TPR deny 0.5476 (23/42)` · `deny+ask 0.6190 (26/42)` · `Prec 0.7931`** | 单补丁绝对风险校准问题显著改善；`FPR deny 0.1429 (6/42)` |
| **闭环 Loop A · Best-of-2 成对重排（`42` 对）** | `Pass@1 0.9268` · `AUC 0.8959` · CI `+28.17%` | `Pass@1 0.8333 (35/42)` · `AUC 0.8583` · CI `+21.91%` · 定向 `+7.83%` | `p95 = 37.73 ms`（单条）/ `57.92 ms`（2 候选）；对照：`static_rule 0.7381`、`legacy /guard-diff 0.8810` |
| **闭环 Loop B / C / D（零浏览器）** | `0.9573` / `6/6` / `ok` | **`0.9573` (`96.15%` 免渲染, `p95 34.97 ms`) / `6/6` (`p95 46.75 ms`) / `ok: true`** | Loop D 中 Python 写门禁成功拦截（`deny`, `risk=0.7347`, `p95=12 ms`），磁盘保持原状 |

- **如实记录未通过门禁与权衡取舍**：
  1. **外部审计直接重测未过项（`7/9` 通过）**：`F1_no_neg_transfer_m1_l1_vs_0.9000: false`（`V3.0d+L1` 在 `M1 CF-120` 为 `0.8083`，未达预注册阈值 `0.8800`；其中 `CF-3=0.65`、`CF-4=0.50` 仍低于 `V3.0c+L1`）；另将 [eval_v30_external_audit.py](scripts/eval_v30_external_audit.py) 中原读取旧报告的 F2/F3/F4 改为在目标权重上直接重算后，`F3_ece_improved_on_quad: false`（在 `78` 行合成 `quad_modal_ood` 上 `ece_raw=0.0121` vs `ece_calibrated=0.0128`，相差 `0.0007`，系 `V3.0c` 严格在 `16` 个真实 OSS DOM 训练集拟合 `dom` 温度 `T=0.4356` 所致——真实 OSS DOM OOD ECE 已由 `0.2284` 改善至 `0.0836`；同时 `code_only_auc=0.9864`、`quad_all4_auc=0.9864`）。
  2. **Loop A 校准与排序权衡**：`V3.0d` 显著修复了单补丁绝对概率门禁（`TPR deny` 从 `0.0000` 升至 `0.5476`、`Precision 0.7931`），但在 `42` 对真实 Python 补丁 Best-of-2 成对排序上较 `V3.0c` 回落（`Pass@1 0.8333` vs `0.9268`，`7` 个成对失败样例）；因此 [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) 完整归档保留，供后续在线对照实验作为 Best-of-N 排序参考臂使用。
- **验证与报告**：`node --test packages/dsh-jepa-plugin/tests/plugin.test.ts` **`10/10 PASS`**；Python 全量单元测试 **`105/105 OK`**（含 `test_v30d_adapters_backward_compat_and_isolation` 与 `test_v30d_server_terminal_validation_and_bge_routing`）；[eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) Exit `0`（`p95 = 13.60–60.15 ms`，`http_smoke ok: true`）。报告：[v30d_adapters_report.json](docs/v30/v30d_adapters_report.json) · [v30d_external_audit.json](docs/v30/v30d_external_audit.json) · [v30d_llm_decision_loop_report.json](docs/v30/v30d_llm_decision_loop_report.json) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)（`32.6 s`、`737.1 MiB`）。

### 1.17 V3.0c 接入 `dsh-jepa-plugin` 默认写操作门禁与实时闭环决策对照基准

将 [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) 作为默认写操作预检门禁与候选排序/规划器接入 [packages/dsh-jepa-plugin](packages/dsh-jepa-plugin/src/index.ts)，并按模态实施安全分流：**`write` 动作走 `POST /world-v3/predict`（服务端 `POST /predict` 新增 `skip_legacy_patch_guard` 避免重复打分），`shell` 动作保留在 `P2` + 确定性 L1 通道**。新增 [v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts)（含 `evaluateWorldV3WriteDecision`、`DecisionTelemetryCollector`、`rankAndSelectPatchWithV3` 与 `planSequenceWithV3`），支持 `probeDom0`、base64 截图透传、`Bearer` 鉴权与旧版视觉守卫回退。`DEFAULT_WORLD_V3_OOD_EPI_THRESHOLD = 3.0`（512 维 `z_shared` 集成 RMS 增量范数）严格依据训练集 `split == "train"` 分位数校准（`train_dom` `p90=2.9262`、`p95=3.2138`；`train_code_no_dom` `p95=2.8121`；零 OOD 泄漏）。

通过本地真实 HTTP 服务端（[eval_v30c_llm_decision_loop.py](scripts/eval_v30c_llm_decision_loop.py)，`HF_HUB_OFFLINE=1`、`0` 次浏览器渲染、`0` 次付费 API，总耗时 `235.7 s`）完成四项闭环实测：

| 闭环评测维度 | 对比策略 / 指标 | 核心实测结果 | HTTP `p95` 延迟 |
|---|---|---:|---:|
| **Loop A · 41 对真实可执行 Python 补丁重排**（`more-itertools` 24 / `jmespath` 8 / `tomli` 9） | `blind_llm_50_50` | Pass@1 `0.5000` · 全量 CI 省时 `0.00%` | — |
| | `static_rule_gate` | Pass@1 `0.7439` · AUC `0.7439` · 全量 CI `+16.26%` · 定向 `+15.12%` | `0.12 ms/pair` |
| | `legacy_guard_diff_http`（`/guard-diff`） | Pass@1 `0.8780` · AUC `0.8424` · 全量 CI `+24.70%` · 定向 `-1.32%` | `84.11 ms`（batch） |
| | **`v30c_live_http`（`/world-v3/predict`）** | **Pass@1 `0.9268` (`38/41`) · AUC `0.8959` · 全量 CI `+28.17%` · 定向 `+11.60%`** | **`36.79 ms`（单条）/ `51.51 ms`（2 候选）** |
| **Loop B · 104 次真实 OSS 前端 DOM 预检**（13 个未见应用，`0%` 重叠） | `static_rule_gate` | ROC-AUC `0.6278` · TPR(deny) `0.2982` · FPR `0.0426` | — |
| | **`v30c_live_dom_gate`** | **ROC-AUC `0.9573`（纯神经 `0.9556`）· Acc@0.5 `0.9135` · TPR(deny) `0.9123` (`52/57`) · FPR `0.0851` (`4/47`) · 精确率 `0.9286` · TPR(deny+ask) `0.9474` · 避免渲染 `96.15%`** | **`35.05 ms`** |
| **Loop C · 6 未见四模态应用 `H=2` 规划** | `POST /world-v3/plan` | **`6/6`（`100%`）安全规划** | **`48.99 ms`** |
| **Loop D · Node↔Python 实机 E2E 联调**（[live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs)） | 健康检查 + DOM 拦截 + Python 路由 + Shell 分流 + 候选重排 + `H=2` 规划 | **`ok: true`**（阻断写入后磁盘保持原状；`shellBypassedToP2=1`） | `11.99 ms`（写门禁） |

- **Loop B 分缺陷类型召回率（`deny` / `deny+ask`）**：`new_clip` (`n=11`) `0.8182 / 1.0000`；`lost_style` (`n=14`) `0.9286 / 0.9286`；`new_page_error` (`n=28`) `0.9643 / 0.9643`；`lost_interaction` (`n=6`) `0.8333 / 0.8333`；`lost_text` (`n=4`) `1.0000 / 1.0000`。
- **对 `V3.0d` 的诚实校准与误差分析**：
  1. **Code 模态绝对阈值欠校准**：`v30c_live_http` 在 Loop A 的成对排序能力强（`Pass@1 0.9268`、`AUC 0.8959`），但单补丁在绝对阈值 `ask=0.55 / block=0.72` 下召回偏保守（`TPR deny = 0.0`、`TPR deny+ask = 0.0488`、`FPR deny = 0.0`、`pairwise_failures = 3`）；当前更适合承担 **Best-of-N 候选重排与前端 DOM 预检门禁**，Code 绝对概率校准及微扰护栏移除检测（如未命中 L1 的短 `drop_guard` 样例）留待 `V3.0d` 专项改进。
  2. **`epi_std` 分布验证**：实测为 512 维 `z_shared` 增量 RMS 范数（Loop A clean `p50=2.0001 / p95=2.2258`，buggy `p50=1.8096 / p95=2.3234`；Loop B clean `p50=2.0475 / max=2.9145`，buggy `p50=2.2629 / p95=3.4315`）。按训练集阈值 `3.0` 仅触发 `4/104` 次 Tier-2 浏览器核验（避免 `96.15%` 渲染）。
  3. **单测验证**：TS 插件 `9/9 PASS`、Python 全量单元测试 `102/102 OK`、`eval_v30_m30_3_planning.py` Exit `0`（`p95 = 12.00–52.77 ms`）。
- 报告与代码：[v30c_llm_decision_loop_report.json](docs/v30/v30c_llm_decision_loop_report.json) · [eval_v30c_llm_decision_loop.py](scripts/eval_v30c_llm_decision_loop.py) · [v3_decision.ts](packages/dsh-jepa-plugin/src/v3_decision.ts) · [live_v30c_e2e.mjs](packages/dsh-jepa-plugin/tests/live_v30c_e2e.mjs)。

### 1.18 V3.0c 手术式 DOM-Adapter 续训（`9/9` 门禁全通、单一模型 `Macro-6 0.9022` 刷新全库新高）

基于 `data/code_jepa_v30_omni.pt`（未覆盖原权重），并入 `16` 个真实开源 DOM 应用训练集（`128` 行，与 `13` 个 OOD 应用严格 **`0%` 重叠**）执行两项续训对照实验（`0` 次浏览器渲染、`0` 次付费 API）：

| 指标（同路径零泄漏实测） | `V3.0`（基线） | `V3.0b`（全参回放对照） | **`V3.0c`（DOM-Adapter，已晋升默认）** | `Tri-Expert+L1` 参考 |
|---|---:|---:|---:|---:|
| **S4 · 13 真实 OSS DOM (`104`, `code=None`) AUC** | `0.8626` | **`0.9731`** | `0.9518`（`+L1 0.9541`） | `0.9686` |
| S4 · Acc@0.5 / ECE | `0.7019` / `0.2284` | **`0.9519` / `0.0558`** | `0.9135` / `0.0836` | `0.9327` / — |
| S1 · 封存 11 仓 (`250`) Acc / AUC | `0.9080` / `0.9364` | `0.9080` / `0.9389` | **`0.9080` / `0.9364`（零漂移）** | `0.8920` / `0.9275` |
| S2 · M4-C2 (`24`) Acc / `+L1` | `0.7083` / `0.7500` | `0.6250` / `0.7083` | `0.7083` / **`0.7500`（零漂移）** | **`0.7500`** |
| S3 · M1 CF-120 (`120`) 神经 / `+L1` | `0.5667` / `0.8333` | `0.5833` / `0.7583` | `0.5667` / `0.8333`（零漂移） | **`0.8583`** |
| S5 · 四模态 H=1 (`78`, `code=None`) AUC / `cos_z_shared` | `0.9962` / `0.7866` | `0.9879` / **`0.8432`** | `0.9879` / `0.7988` | `0.9404` / — |
| S6 · 前向 `H=2` 规划（`dom` / 四模态） | `6/6` / `6/6` | `6/6` / `6/6` | **`6/6` / `6/6`** | `6/6`（贪心） |
| 保持 · Visual V2.6b / 4 仓 Code / Terminal BGE | `1.0000` / `0.8254` / `0.6288` | `1.0000` / `0.8154` / `0.6198` | **`1.0000` / `0.8254` / `0.6288`（零漂移）** | — |
| 保持 · `r_eff` / `kNN OOD` | `13.63` / `0.8627` | `13.91` / `0.8371` | **`14.21` / `0.8627`** | — |
| **纯神经 Macro-4 / Macro-6** | `0.7614` / `0.8403` | `0.7723` / `0.8462` | **`0.7837` / `0.8538`** | — |
| **`+L1` Macro-4 / Macro-6** | `0.8335` / `0.8883` | `0.8327` / `0.8865` | **`0.8563` / `0.9022`（新高）** | `0.8672` / `0.9015` |

- **对照实验取舍与安全加固**：
  - `V3.0b`（全参回放，[train_v30b_oss_dom_continual.py](scripts/train_v30b_oss_dom_continual.py)，`183.8 s`、`976.2 MiB`）在 S4 达 `0.9731`，纯神经 Macro-6 提升至 `0.8462`，但 Stream 3 混入 `50%` `code_0=None` 改变了 `code` 头分布与 `+L1` 融合阈值，导致 S2/S3+L1 回退（`+L1 Macro-6 0.8865 < 0.8883`，门禁 `6/7`），故归档为对照权重 [code_jepa_v30b_omni.pt](data/code_jepa_v30b_omni.pt)。
  - **`V3.0c`（手术式 DOM-Adapter，[train_v30c_dom_adapter_continual.py](scripts/train_v30c_dom_adapter_continual.py)，`83.2 s`、`622.2 MiB`）** 仅解冻 `dom_branch`、`to_shared["dom"]`、`next_branch_heads["dom"]` 与 `event_heads["dom"]`（`930,345 / 23,220,882` = `4.01%` 参数，`dom` `T=0.4356` 仅在训练集拟合）并使用 `update_ema(..., dom_only=True)` 保持非 DOM `target_enc` 与 `target_value_head` 位级不变（`target_non_dom_preserved=true`，未舍入逐样本最大漂移 **`1.86e-09`**）。因非 DOM 推理路径完全不经过这些子模块，S1/S2/S3/Visual/Terminal/`kNN OOD` 及 43 对真实可执行 Python stdlib 基准（`0.8837 / AUC 0.8529`）保持零遗忘，门禁 **`9/9 PASS`** 后原子发布至 [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt) 并设为 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 默认 V3.0 权重（加载失败自动回退 `code_jepa_v30_omni.pt`；全部加载路径切换至 `weights_only=True` 并校验 schema）。
- 报告与权重：[v30b_continual_report.json](docs/v30/v30b_continual_report.json) · [v30c_dom_adapter_report.json](docs/v30/v30c_dom_adapter_report.json) · [code_jepa_v30c_omni.pt](data/code_jepa_v30c_omni.pt)（`88.69 MiB`）· [code_jepa_v30b_omni.pt](data/code_jepa_v30b_omni.pt)（`88.69 MiB`）。

### 1.19 全谱系 12 变体统一零泄漏评测矩阵（`V1` → `V4` → `V2.7c/d` → `V2.8b` → `V2.9c` → 三专家 → `V3.0` → `V3.0c`）

在 **RTX 4060** 上使用同一脚本（强制离线模式、`weights_only=True`、NPZ 缓存一致性校验、原始 diff 路由、规范化 Diff 头部、结构化多文件计数、原子写入、`0` 次浏览器渲染、`0` 次付费 API、`0%` 训练/测试重叠）评测 `12` 个变体 × `6` 个本地 OOD 套件；耗时 **`34.0 s`**，峰值显存 **`737.1 MiB`**。

| 版本 / 变体 | S1 封存11仓 (`250`对) | S1 多文件 (`199`) | S1 长>`1600c` (`191`) | S2 M4-C2 (`24`对) | S3 M1 CF (`120`对) | S4 13真实OSS DOM (`104`, AUC) | S5 四模态 H=1 (`78`, AUC) | S6 H=2 安全规划 (`6`应用) | **Macro-4** (S1–S4) | **Macro-6** (S1–S6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_rule` | `0.6160` | `0.6407` | `0.6361` | `0.6250` | `0.7708` | `0.6278` | `0.7830` | `6/6` (`1.0000`, 贪心) | `0.6599` | `0.7371` |
| `v1_21m` | `0.9040` | `0.9296` | `0.9267` | `0.5833` | `0.6167` | `0.5457` | `0.2038` | `0/6` (`0.0000`, 贪心) | `0.6624` | `0.4756` |
| `v4_5head` | `0.9120` | `0.9397` | `0.9372` | `0.3750` | `0.5000` | `0.5651` | `0.5155` | `0/6` (`0.0000`, 贪心) | `0.5880` | `0.4779` |
| `v27c` | `0.8960` | `0.9095` | `0.8953` | `0.7083` | `0.6333` | `0.6432` | `0.4679` | `1/6` (`0.1667`, 贪心) | `0.7202` | `0.5859` |
| `v27d_e2e_short` | **`0.9420`** | **`0.9573`** | **`0.9476`** | **`0.7500`** | `0.5917` | `0.6292` | `0.7192` | `6/6` (`1.0000`, 贪心) | `0.7282` | `0.7720` |
| `v28b_multihunk` | `0.8840` | `0.9146` | `0.8901` | `0.5000` | `0.5750` | `0.5987` | `0.5789` | `6/6` (`1.0000`, 贪心) | `0.6394` | `0.6894` |
| `v29c_dom` | `0.8720` | `0.8844` | `0.8586` | `0.5833` | `0.6500` | `0.9616` | `0.9381` | `6/6` (`1.0000`, 贪心) | `0.7667` | `0.8342` |
| `tri_expert_l1` | `0.8920` | `0.9146` | `0.8901` | **`0.7500`** | **`0.8583`** | **`0.9686`** | `0.9404` | `6/6` (`1.0000`, 贪心) | **`0.8672`** | `0.9015` |
| `v30_omni` | `0.9080` | `0.9397` | `0.9110` | `0.7083` | `0.5667` | `0.8626` | **`0.9962`** | **`6/6` (`1.0000`, 无L1束搜索)** | `0.7614` | `0.8403` |
| `v30_omni_l1` | `0.8880` | `0.9146` | `0.8848` | **`0.7500`** | `0.8333` | `0.8626` | **`0.9962`** | **`6/6` (`1.0000`, 含L1束搜索)** | `0.8335` | `0.8883` |
| `v30c_omni` | `0.9080` | `0.9397` | `0.9110` | `0.7083` | `0.5667` | `0.9518` | `0.9879` | **`6/6` (`1.0000`, 无L1束搜索)** | `0.7837` | `0.8538` |
| **`v30c_omni_l1`** | `0.8880` | `0.9146` | `0.8848` | **`0.7500`** | `0.8333` | `0.9541` | `0.9879` | **`6/6` (`1.0000`, 含L1束搜索)** | `0.8563` | **`0.9022`** |

- **补充说明**：`V3.0` 与 `V3.0c` 在 S5 主表与 S6 均使用真实四模态（`dom_0 + vis_0 + term_0`, `code_0=None`）并严格校验 `steps_planned == 2`；`v30_omni` / `v30c_omni` 的 S6 使用 `use_l1_gate=False`，`*_l1` 使用 `use_l1_gate=True`。纯代码 `code_0=None` 全掩码先验下，`V3.0` 与 `V3.0c` 均为 S1 `0.9160 / AUC 0.9457`、S2 `0.6250 / AUC 0.5903`、S3 `0.4417 / AUC 0.5455`。参考 **§1.20** 的 Suite 7（`43` 对真实 Python stdlib 可执行基准）：`V3.0` / `V3.0c` 排名第一（`0.8837 / AUC 0.8529`，`+25.51%` 预计全量 CI 省时）。
- 脚本与原始日志：[eval_multiversion_unified_matrix.py](scripts/eval_multiversion_unified_matrix.py) · [multiversion_unified_matrix.json](docs/v30/multiversion_unified_matrix.json)。

### 1.20 V3.0 M30.3 统一规划服务（`POST /world-v3/predict` & `POST /world-v3/plan`）与零浏览器多步规划实测

完成 [preregistration.yaml](docs/v30/preregistration.yaml) 中 **`M30.3`** 里程碑：在 [v30_omni_world_model.py](packages/world-model/src/jepa_world_model/v30_omni_world_model.py) 新增 `OmniWorldV3BeamPlanner`（支持 `H=1..4`、批量扩展、自动兼容 `16d/20d` DOM 与外层正交 L1 硬约束罚项），在 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 接入 **`POST /world-v3/predict`**（单条与批量排序）与 **`POST /world-v3/plan`**（零浏览器多步 Beam-Search MPC）并扩展 `/health`，同步升级 TypeScript 客户端 [client.ts](packages/dsh-jepa-plugin/src/client.ts) / [types.ts](packages/dsh-jepa-plugin/src/types.ts)（新增 `worldV3Predict()`、`worldV3RankPatches()`、`worldV3Plan()`）。全部既有接口保持向后兼容。

| 评测维度（`6` 个未见 OOD 全栈应用，零浏览器渲染，零付费 API） | `V2.7c` 单步贪心 | `V2.9c` 单步贪心 (`dom_0`) | **`V3.0` (`code+dom_0`)** | **`V3.0`（四模态全量）** |
|---|---:|---:|---:|---:|
| **Suite 1 · 前瞻 `H=2` 安全序列规划（4 候选，6 应用）** | `1/6` (`0.1667`) | `5/6` (`0.8333`) | **`6/6` (`1.0000`)** | **`6/6` (`1.0000`)** |
| **Suite 2 · `H=2` 修复恢复排序（18 条未见轨迹）** | Step-1 `0.2500` / Step-2 `0.7361` (`3/6`) | Step-2 `0.9722` (`6/6`) | — | **`AUC 1.0000` (`6/6`)** |

| RTX 4060 实测服务延迟（预热 3 次 + 计时 20 次，门禁 `p95 < 200 ms`） | `mean_ms` | `p50_ms` | **`p95_ms`** | `max_ms` | 门禁结果 |
|---|---:|---:|---:|---:|---|
| `world_v3_predict`（`code + dom_0`） | `11.66` | `11.46` | **`13.64`** | `14.31` | PASS |
| `world_v3_predict`（四模态全量 + 本地 PNG CLIP 编码） | `39.47` | `38.89` | **`42.22`** | `43.95` | PASS |
| `world_v3_plan`（`H=2` / 4 候选 / `beam=4`, `code + dom_0`） | `24.30` | `23.79` | **`26.71`** | `30.84` | PASS |
| `world_v3_plan`（`H=2` / 4 候选 / `beam=4`, 四模态全量 + PNG） | `51.43` | `51.37` | **`54.26`** | `54.34` | PASS |

- **局限性说明**：Suite 1 与 Suite 2 采用 `V3.0` 四模态语料中的 `6` 个未见应用（与训练集 `0%` 应用重叠，但共享变更模板）；本实验主要验证统一多步规划接口的端到端正确性、相对旧单步接口的序列排序优势以及 `< 55 ms` 四模态推理延迟。
- **状态隔离、去重与安全加固**：初始代码态（`current_code`）与候选动作 diff 严格分离编码（未传 `current_code` 时采用掩码先验而非候选均值，且仅对真实 hunk 置有效掩码）；`allow_repeat=False` 按规范化 diff 内容去重，提前终止方案标记 `incomplete=true` 并回传实际裁剪后的搜索上限与 `steps_planned`；服务端强制校验请求体/批量/单条 diff 长度上限、`current_image_path` 授权目录白名单（越权返回 `403`，支持 `current_image_base64` 上传）与可选 Bearer 鉴权（`JEPA_GUARD_API_TOKEN`）。
- **HTTP 回环冒烟与测试验证**：`GET /health`、`POST /world-v3/predict`（单条/乱序批量风险升序校验）、`POST /world-v3/plan`（`22.75 ms`，含 `horizon=9→4` 裁剪校验）、越权图片路径（`403`）与超限批量（`400`）均通过；Python 单元测试 **`100/100 PASS`**；TypeScript 插件测试 **`7/7 PASS`**。
- 脚本与原始日志：[eval_v30_m30_3_planning.py](scripts/eval_v30_m30_3_planning.py) · [m30_3_planning_report.json](docs/v30/m30_3_planning_report.json)。

### 1.21 V3.0 四模态统一世界模型（`OmniWorldJEPAV3`）、V2.7d 去泄漏短专家与 43 对真实开源可执行回归基准

完成 `V3.0` 统一训练与外部审计、旧语料头部泄漏定位修复（`V2.7d`），以及零重叠纯 Python stdlib 多仓可执行回归基准扩容（零付费 API、零 Docker）：

1. **方向 1：`OmniWorldJEPAV3` 四模态联合训练**（`14.93M` 参数、峰值显存 **`806.9 MiB`**、[code_jepa_v30_omni.pt](data/code_jepa_v30_omni.pt) `88.69 MiB`、[v30_ablation_report.json](docs/v30/v30_ablation_report.json) · [v30_external_audit.json](docs/v30/v30_external_audit.json)）：
   - **同步四模态 OOD（6 未见应用 / 78 H1 + 18 H2，仅输 `t=0`）**：`code_only 0.9932` → `code+dom 0.9940` → `code+vis 0.9940` → **`quad_modal_all4 0.9947`（单调增益）**；`H=2` 推演 **`1.0000`**；隐空间转移余弦 `z_dom 0.9874 / z_vis 0.9964 / z_term 0.9968 / z_shared 0.7866`；`r_eff = 13.63`；`kNN OOD = 0.8627`。语料审计如实记录：`bug_fe_empty_handler` `4/16` 通过（均为 `layout=grid` 多按钮/动态 DOM）、`clean_ui_border` `1/16` 失败（`CourseQueue` 单次 CDP 600ms 加载抖动）。
   - **跨模态保持与零样本迁移**：`visual V2.6b (363)` **`1.0000`**；`code 4-repo (7,761)` `AUC 0.8254 / 0.8215`；**零样本 13 真实开源 DOM 应用（训练未见任何真实开源 DOM）`0.8787`**（较 `V2.9` 合成版 `0.6842` 提升 **`+0.1945`**）；`11` 封存外部仓 **`0.9080 / AUC 0.9400`（多文件 `0.9626`、长 `>1600c` `0.9620`）**。
   - **F1–F4 预注册门禁结果（6/9 通过，3 条 F1 未通过如实报告）**：通过 `F1_vis`、`F1_sealed11`、`F2`、`F3_reff`、`F3_ece`、`F4_vram`；未通过 `F1_m4c2`（`0.7083` vs `V2.7c 0.7500`）、`F1_m1_l1`（`0.8333` vs `0.9000`）与 `F1_term`（裸 BGE `0.6288` vs `TB 4.1 P2 0.8164`，口径不同）。

2. **方向 2：`V2.7d` 解冻 `UniXcoder` 顶 3 层短专家与头部顺序泄漏修复**（`23.93M` 可训参数、精简后权重 [code_jepa_v27d_e2e_short.pt](data/code_jepa_v27d_e2e_short.pt) `47.68 MiB`、[v27d_e2e_short_report.json](docs/v30/v27d_e2e_short_report.json)）：
   - **审计发现并修复旧语料泄漏**：首次训练 `V2.7d` 时 `4-repo OOD` 出现异常 `1.0000 / 1.0000`，排查证实历史 `github_commits_corpus/*.jsonl` 的 `reverse_bug` 行存在 **`+++ a/` 位于 `--- b/` 之前的头部顺序捷径**（同时核查确认 **`v28_sealed_diffs.jsonl`、`v28_train_diffs.jsonl` 与全部真实可执行基准均为 `0` 泄漏**）。加入 `_canonicalize_diff()` 强制归一化后重训：
     - **11 封存外部仓（250 对真实提交）**：由泄漏时 `0.8480 / AUC 0.6235` 跃升至 **`0.9400 / AUC 0.9507`（`235/250`，全项目当前最高）**（`+L1 0.9360`）；
     - `4-repo OOD (962 对)` 恢复至真实 **`0.9127 / AUC 0.9183`**；`M4-C2` 纯神经 **`0.7500`**（`+L1 0.7083`）；`M1 CF-120` `0.6042 / +L1 0.7708`。

3. **方向 3：多仓零重叠纯 Python stdlib 真实可执行回归基准（`43` 对严格验证样本，`good_rc==0 && bad_rc!=0`）**（[eval_v30_multifile_exec_bench.py](scripts/eval_v30_multifile_exec_bench.py) · [multifile_exec_4repo_benchmark.json](docs/v30/multifile_exec_4repo_benchmark.json)）：
   - 覆盖 3 个实测有效仓：`more-itertools/more-itertools`（`26/33`、`full_ci=17.8s`）、`jmespath/jmespath.py`（`8/17`，含 `4` 对多文件、`3` 对长 diff）、`hukkin/tomli`（`9/16`，`2` 对长 diff）；`yaml/pyyaml`（`0/19`，因使用自定义测试入口无法通过 `unittest discover` 验证，如实标注）。

| 方案（纯源码规范化 diff，零测试泄漏，零付费 API） | PairAcc | AUC | `short_single` (`n=33`) | `multi_or_long` (`n=10`) | 预估全量 CI 省时 vs 盲选 | vs 双跑 | 推理耗时/对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static_rule` | `0.7326` | `0.7326` | `0.7727` | `0.6000` | `+15.5%` | `+36.6%` | `0.2 ms` |
| `l1_gate_only` | `0.5116` | `0.5116` | — | — | `+0.8%` | `+25.6%` | `0.3 ms` |
| `v28b_multihunk_only` | `0.6744` | `0.7317` | — | — | `+11.6%` | `+33.7%` | `10.5 ms` |
| `v27d_e2e_short`（解冻顶 3 层） | `0.7093` | `0.6341` | `0.7424` | `0.6000` | `+13.9%` | `+35.4%` | `11.6 ms` |
| `v29c_no_dom_only` | `0.7209` | `0.7426` | — | — | `+14.6%` | `+36.0%` | `17.6 ms` |
| `tri_expert_plus_l1`（线上 `/guard-diff-v29`） | `0.8372` | `0.8118` | `0.8485` | `0.8000` | `+22.4%` | `+41.8%` | `16.2 ms` |
| `v27c_only` | `0.8605` | `0.8102` | — | — | `+23.9%` | `+42.9%` | `17.6 ms` |
| `v30_omni_plus_l1` | `0.8721` | `0.8459` | — | — | `+24.7%` | `+43.5%` | `12.6 ms` |
| **`v30_omni_multihunk`（`OmniWorldJEPAV3`）** | **`0.8837`（`38/43`）** | **`0.8529`** | **`0.8788`（`0.8320`）** | **`0.9000`（`0.9300`）** | **`+25.5%`** | **`+44.1%`** | **`12.3 ms`** |

- **分仓 `V3.0` vs `static_rule`**：`hukkin/tomli` **`1.0000` (`AUC 0.9506`)** vs `0.7222` · `jmespath/jmespath.py` **`0.8750` (`AUC 0.8594`)** vs `0.6875` · `more-itertools` **`0.8462` (`AUC 0.8417`)** vs `0.7500`。**结论**：在 3 个零重叠真实开源可执行仓上，`V3.0` 全部超越 `static_rule` 与所有单模态/单 Hunk 模型（含 `V2.7d`），证实 **多 Hunk 注意力池化 + 四模态共享表征** 的跨仓泛化优势；`V2.7d` 则在静态真实提交成对排序（11 仓 **`0.9400 / 0.9507`**）上领先。

### 1.22 路线 3：封存开源仓真实单元测试回归基准（`more-itertools`，零付费 API / 零 Docker）

在 `100%` 封存外部仓 `more-itertools/more-itertools`（与全部训练集 `0%` 重叠）的 `E:` 盘隔离副本中，扫描近期 `24` 个同时修改源码与测试的真实历史提交，逐一执行变更关联的 Python stdlib `unittest` `TestCase`（严格保留**修复态 `good_rc==0` 且回退纯源码至父提交 `bad_rc!=0`** 的 **`16/24` 对真实可执行样本**，`15` 对短单文件 + `1` 对长 `>1600c` 提交 `2b8d5cd`，零测试文件信息泄漏，零付费 API）：

| 方案（仅输入 `more_itertools/` 源码 diff，零 DOM） | PairAcc | AUC | 首试通过率 | 平均单测轮次 | 相对盲选省时 | 相对双跑省时 |
|---|---:|---:|---:|---:|---:|---:|
| **`static_rule`（静态守卫规则）** | **`0.7500`** | **`0.7500`** | **`0.7500`** | **`1.25`** | **`+13.98%`** | **`+34.12%`** |
| `l1_gate_only`（正交 L1 门控） | `0.5000` | `0.5000` | `0.5000` | `1.50` | `-0.04%` | `+23.38%` |
| `v27c_only`（单模型 `diff[:1600]`） | `0.6875` | `0.7383` | `0.6875` | `1.31` | `-1.26%` | `+22.45%` |
| `v28b_multihunk_only` | `0.5625` | `0.6523` | `0.5625` | `1.44` | `+0.73%` | `+23.97%` |
| `v29c_no_dom_only` | `0.6250` | `0.6367` | `0.6250` | `1.38` | `-1.38%` | `+22.36%` |
| **`tri_expert_neural / +L1`（线上路由）** | **`0.6875`** | **`0.7422`** | **`0.6875`** | **`1.31`** | `-0.73%` | `+22.85%` |

- **分片与如实结论**：
  - `short_single`（`15` 对算法边界/falsy 键/切片修复）：`static_rule 0.7667` **高于** `tri_expert 0.6667`、`v28b 0.5333` 与 `l1_gate 0.5000`（纯算法逻辑修复极少触发 L1 硬约束标志，且防御性补丁增加守卫行利于 `static_rule`）；
  - `multi_or_long`（`1` 对长 diff `2b8d5cd` `1928c`）：`tri_expert / v27c / v28b` 均正确 (`1.0000`)，`static_rule` 与 `l1_gate` 均为平手 (`0.5000`)；
  - **耗时边界**：由于定向 `TestCase` 执行仅 `~400–780 ms`，与神经编码开销接近，短快测场景下神经排序相对盲选无明显墙钟省时（`-0.73%`）；神经预筛选的显著耗时收益主要出现在长耗时验证链路（如全量 `11s` CI 单测或浏览器渲染）。
  - **M5 门控状态**：结合四类基准全貌（多文件 PR `0.8880 / AUC 0.9335`、真实开源 DOM `0.9423 / AUC 0.9698`、短回归 `M4-C2 0.7917`、纯算法单测 `0.6875 vs 规则 0.7500`），**M5（7B LoRA 内部融合）维持暂缓**，建议后续优先补充多文件可执行仓库基准。
- 脚本与原始日志：[eval_v29c_real_oss_exec_benchmark.py](scripts/eval_v29c_real_oss_exec_benchmark.py) · [real_oss_exec_benchmark.json](docs/v29/real_oss_exec_benchmark.json)。

### 1.23 三专家条件路由服务（`POST /guard-diff-v29`）与 TypeScript 插件接入

将 `V2.9c`（`dom_branch` + 温度缩放 `T=2.5475`）作为 **`has_dom_0` 条件下的第三专家** 接入 [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py)（扩展 `classify_diff_route(..., has_dom=...)` 与 `apply_temperature_scaling()`）与 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py)（新增 **`POST /guard-diff-v29`** 单条/批量排序与 `/health` 状态字段），并同步升级 TypeScript 插件 [client.ts](packages/dsh-jepa-plugin/src/client.ts) / [types.ts](packages/dsh-jepa-plugin/src/types.ts)（新增 `guardDiffRouted()` 与 `rankPatchesRouted()`，完整保留旧 `/guard-diff`、`/guard-diff-v27c`、`/guard-diff-v28` 接口向后兼容）。

- **路由策略**：`has_dom_0 == true`（传入 16 维执行前 `dom_0`）→ **`v2.9c_dom_calibrated`（`T=2.5475`）**；无 DOM 且短单文件（`n_files <= 1 && len <= 1600`）→ **`v2.7c_short_single`**；无 DOM 且多文件或长 Diff → **`v2.8b_multihunk_6`**；外层统一叠加 **正交 L1 规则门控**。

| 零重叠基准套件（严格按服务端真实路由路径评测） | 路由分布 | 纯神经 Acc / AUC | **`三专家路由 + 正交 L1`** | 校准指标 / 备注 |
|---|---|---:|---:|---|
| **13 真实开源 OOD 应用（104 条, 含 `dom_0`）** | `104/104 → v2.9c` | `0.9135` (`@0.5`) / `0.9616` | **`0.9423` (`@0.5`) / `0.9698`** | `ECE 0.0791 · NLL 0.2440 · Brier 0.0687` |
| **11 仓外部封存（250 对, 无 DOM）** | `436/500 → v2.8b` | `0.8880 /` **`0.9335`** | `0.8880 / 0.9265` | 与双专家路由逐位一致 |
| **M4-C2 短函数隐性回归（24 对, 无 DOM）** | `0/48 → v2.8b` | **`0.7500`** `/ 0.5799` | **`0.7917 / 0.7005`** | 零回退，保持 `V2.7c + L1` 表现 |
| **M1 `CF-120` 反事实（120 对, 无 DOM）** | `80/240 → v2.8b` | `0.6500 / 0.5540` | **`0.9000 / 0.6863`** | 实测采用真实 `multihunk_6` 编码（详见下方核查） |
| **四套件宏平均准确率（+ 正交 L1）** | — | — | **`0.8805`** | 三纯代码套件宏均 `0.8599` |

- **复现审计发现（如实记录）**：本次 [eval_v29c_tri_expert_router.py](scripts/eval_v29c_tri_expert_router.py) 对 `M1 CF-120` 的 `v2.8b` 分支执行了与线上服务端完全一致的真实 `split_diff_into_multi_hunks(max_hunks=6)` 编码，实测为 **`0.6500`（纯神经）/ `0.9000`（+L1）**；而早期 [eval_v28_dual_expert_router.py](scripts/eval_v28_dual_expert_router.py) 因传入缓存 `pre_emb_g` 跳过了多 Hunk 拆分，报告值偏高（`0.7083 / 0.9583`）。历史 JSON 保持不动，以本次线上等价路径数据为准。
- 报告与验证：[tri_expert_router_report.json](docs/v29/tri_expert_router_report.json) · Python 单元测试 **`99/99 PASS`** · TypeScript 插件测试 **`6/6 PASS`**。

### 1.24 Code-JEPA V2.9c（CDP 修复版语料 + 真实开源 DOM 运行时轨迹 + 无泄漏温度校准）

基于修复元素级垂直裁切检测后的 [v27_cdp_probe.mjs](scripts/v27_cdp_probe.mjs)，在保留历史 `V2.9` 语料与权重不变的前提下完成三项实验（[build_v29c_real_oss_dom_corpus.py](scripts/build_v29c_real_oss_dom_corpus.py) · [train_v29c_dom_calibrated.py](scripts/train_v29c_dom_calibrated.py) · [v29c_dom_calibrated_report.json](docs/v29/v29c_dom_calibrated_report.json)）：
1. **CDP 垂直裁切修复版 12 全栈应用重建**（[v29c_corpus_summary.json](docs/v29/v29c_corpus_summary.json)，`156.7s`，`156` 条）：`bug_fe_css_clip_overflow` 由原 `pass=12 / fail=0` 修正为 **`pass=0 / fail=12`（`clip_fix_verified: true`）**，`train_fail_rate == ood_fail_rate == 0.6923`。
2. **29 个真实开源交互前端应用 Edge CDP 轨迹**（[v29c_real_oss_corpus_summary.json](docs/v29/v29c_real_oss_corpus_summary.json)，`205.6s`，`232` 条，无 Docker、无 Playwright）：`16` 个训练应用（`bradtraversy/50projects50days` 前 37 项中选取，`128` 条，`fail_rate=0.5078`）与 **`13` 个严格零重叠 OOD 应用**（末尾 12 项封存应用 + `gabrielecirulli/2048`，`104` 条，`fail_rate=0.5481`）；全部标签由执行前后真实 CDP 状态差分确定。
3. **三流联合训练（峰值显存 `622.6 MiB`，`dom_branch_weight_l1_delta = 99.5533`）与零泄漏概率校准**（[code_jepa_v29c_dom.pt](data/code_jepa_v29c_dom.pt)，`59.72 MiB`）：

| 评估基准（执行前 `code + dom_0` 预测，零 `dom_1` 泄漏） | `static_rule` | `l1_gate_only` | `V2.7c`（无 / 未训 `dom`） | `V2.9`（旧合成版） | **`V2.9c`** | **`V2.9c + 正交 L1`** |
|---|---:|---:|---:|---:|---:|---:|
| **13 个真实开源 OOD 应用（104 条 AUC）** | `0.6278` | `0.6174` | `0.6361 / 0.6331` | `0.6842` | **`0.9616`（`+0.2774` vs `V2.9`）** | **`0.9698`（当前最高）** |
| **13 开源 DOM 潜空间转移余弦 (`ẑ_1` vs `dom_1`)** | — | — | `0.8530` | `0.9796` | **`0.9871`** | — |
| **4 个修复版全栈 OOD 应用（52 条 AUC）** | `0.7778` | `0.7222` | `0.4132 / 0.4427` | `0.9514`（`css_clip` 误判 `0.0004`） | **`1.0000`（`css_clip=1.0000`）** | **`1.0000`** |
| **4 全栈 DOM 潜空间转移余弦 (`ẑ_1` vs `dom_1`)** | — | — | `0.8746` | `0.9893` | **`0.9905`** | — |
| **无 DOM 保持性：11 仓封存 / `M4-C2` / `M1 CF-120`** | — | — | `0.8960 (AUC 0.8783)` / `0.7500` / `0.6833` | `0.8920 (AUC 0.8860)` / `0.5833` / `0.6583` | `0.8640 (AUC` **`0.8929`**`)` / `0.5833` / **`0.7083`** | `—` / `0.6250` / `0.8250` |

- **真实开源分项表现**：`bug_js_runtime_error` (`0.9969`)、`bug_css_strip_stylesheet` (`0.9382`)、`bug_js_syntax_error` (`0.8939`)、`bug_css_clip_overflow` (`0.8906`)、三类正常变更 (`0.0004–0.0019`)；较难的真实 JS 事件监听修改 `bug_js_drop_click_listener`（实测 `exec_fail_rate=0.4615`）均值风险为 `0.3323`（低于错误类但高于正常变更）。另实测记录 `1/104` 噪声样本：`50p:simple-timer` 的 `clean_js_refactor_note` 因外部样式表 600ms 加载抖动触发 `lost_style=true`（`V2.9c` 风险输出 `0.0007`）。
- **无泄漏概率校准对比（仅用训练集内 2 折 OOF 或旧 4 仓 OOD 拟合，不接触测试集）**：
  - **13 真实开源 OOD（`T=2.5475`）**：原始 `ECE 0.0869 / Brier 0.0725 / NLL 0.3208` → **温度缩放 `ECE 0.0791 / Brier 0.0687 / NLL 0.2440 (-23.9%)`**（`acc@0.5=0.9135`, `TPR@FPR<=10%=0.8947`）；2 参数 Platt 为 `ECE 0.0823 / NLL 0.2518`。
  - **11 仓无 DOM 封存（`T=1.4033`）**：原始 `ECE 0.1626 / Brier 0.1790 / NLL 0.5734` → **温度缩放 `ECE 0.1409 / Brier 0.1661 / NLL 0.4944 (-13.8%)`**；Platt 因拟合偏置 `b=-0.8973` 在跨域分布下退化至 `ECE 0.2339 / NLL 0.6236`。**结论**：跨域场景下单参数温度缩放稳定性优于 Platt 缩放。
- **定向 LOBFO 复核与局限性**：`bug_be_silent_except_pass`（训练集中全栈与开源流均未出现，严格未见缺陷类型）AUC 升至 **`0.9688`**，均值风险由 `0.0021` 增至 `0.0315`（温度缩放后 `0.0492 -> 0.1788`），但 **`recall@0.5 = 0.0`**；`bug_fe_css_clip_overflow`（仅从 `fs_tr` 留出，开源流仍含同名 CSS 裁切模式）AUC `0.9375`，`recall@0.5 = 0.0`。因此**神经风险校准无法替代外层正交 L1 规则门控**；同时因无 DOM `M4-C2` 仍低于 `V2.7c`，`V2.9c` 应作为**`has_dom_0` 条件下的第三专家**接入路由（而非直接替换 `V2.7c`/`V2.8b`）。

### 1.25 V2.9b 泛化性验证（CDP 元素级垂直裁切检测 + 5 折 LOBFO + 开源单元测试回放）

针对 V2.9 中识别出的探针覆盖缺口与同模板族分布局限，完成三项补充验证（[eval_v29b_lobfo.py](scripts/eval_v29b_lobfo.py) · [v29b_lobfo_audit.json](docs/v29/v29b_lobfo_audit.json)）：
1. **Edge CDP 元素级垂直裁切检测（`fix_verified: true`）**：在 [v27_cdp_probe.mjs](scripts/v27_cdp_probe.mjs) 新增 `clipped_element_count` 并并入 `overflow_clipped`；实测正常卡片 `0` 裁切、`.card { max-height:22px; overflow:hidden }` 检出 `clipped_element_count=1 / overflow_clipped=true`。
2. **5 折 Leave-One-Bug-Family-Out（`0%` 应用重叠且 `0%` 缺陷类型重叠）**：每折同时留出 `4` 个未见 OOD 应用与**整类未见缺陷类型**，均从 `code_jepa_v27c.pt` 重新微调：

| 留出的未见缺陷类型（训练集中未出现） | `static_rule` AUC | `V2.7c` AUC | **`V2.9b LOBFO` AUC** | 正常样本均值风险 | 未见缺陷均值风险 | 风险差值 |
|---|---:|---:|---:|---:|---:|---:|
| **`bug_fe_drop_click_listener` (`CF-1`)** | `0.9000` | `0.3125` | **`1.0000`** | `0.0104` | **`0.9956`** | **`+0.9852`** |
| **`bug_fe_empty_handler` (`CF-1`)** | `0.4000` | `0.4500` | **`1.0000`** | `0.0108` | **`0.9989`** | **`+0.9881`** |
| **`bug_fe_wrong_dom_id` (DOM 选择器失配)** | `0.4000` | `0.2375` | **`1.0000`** | `0.0121` | **`0.5976`** | **`+0.5855`** |
| **`bug_be_api_key_rename` (`CF-3`)** | `0.4000` | `0.4375` | **`0.9875`** | `0.0082` | **`0.7304`** | **`+0.7222`** |
| **`bug_be_silent_except_pass` (异常静默忽略)** | `0.9000` | `0.1125` | **`0.9500`** | `0.0013` | `0.0122`（绝对值偏低） | `+0.0109` |
| **5 折均值** | **`0.6000`** | **`0.3100`** | **`0.9875`（`+0.6775`）** | — | — | — |

3. **开源仓库无 Docker `unittest` 回放**：`more-itertools/more-itertools` 执行 **`Ran 746 tests in 11.042s — OK`（`returncode=0`）**。
- **主要结论**：`V2.9` 在 `4/5` 个完全未见缺陷类型上兼具高 AUC（`0.9875–1.0000`）与较大风险差值（`+0.5855 ~ +0.9881`）；`bug_be_silent_except_pass` 的排序 AUC 为 `0.9500`，但绝对风险预测值仅 `0.0122`，表明神经 JEPA 排序仍需与外层正交 L1 `silent_except` 规则门控协同工作。

### 1.26 Code-JEPA V2.9 激活 `dom_branch`（全栈运行时三联轨迹与经验回放）

基于 **无 Docker、无 Playwright** 采集的 **12 个 Python/SQLite + 多行 HTML/JS 全栈示例应用 × 13 类变更 = `156` 条运行时执行轨迹**（`8` 个训练应用 `104` 条 / `4` 个未见 OOD 应用 `52` 条，`train_fail_rate == ood_fail_rate == 0.6154`），首次对 **`dom_branch`** 执行端到端训练（`dom_branch_weight_l1_delta = 89.29`，峰值显存 `622.6 MiB`，同步回放 `29,380` 条真实 GitHub 提交以抑制灾难性遗忘）：

| 评估维度 | `static_rule` | `l1_gate_only` | `V2.7c`（未训 `dom`） | **`V2.9`（执行前 `code+dom_0`）** | 说明与局限性 |
|---|---:|---:|---:|---:|---|
| **4 个未见全栈应用（52 条执行前 AUC）** | `0.6500` | `0.6250` | `0.2719`（含未训 `dom`: `0.2984`） | **`1.0000`（`+L1: 1.0000`）** | 仅输入执行前状态 `dom_0`；8 类失败均值 `>=0.9985`，4 类正常变更 `<=0.0265` |
| **DOM 潜空间转移余弦 (`ẑ_1` vs `dom_1`)** | — | — | `0.8749` | **`0.9894`（`+0.1145`）** | 表明 `dom_branch` 捕获了运行时 DOM 状态演化 |
| **11 仓外部封存保持性（无 DOM, 250 对）** | `0.6160` | `0.5522` | `0.8960` (AUC `0.8783`) | **`0.8920` (AUC `0.8860`, `+0.0077`)** | 未出现灾难性遗忘，AUC 略高于 `V2.7c` |
| **M1 `CF-120` 保持性（纯神经 / +L1）** | `0.7708` | `0.8333` | `0.6833 / 0.9333` | `0.6583 /` **`0.9000`** | 整体保持稳定 |
| **M4-C2 短回归保持性（纯神经 / +L1）** | `0.6250` | `0.7083` | **`0.7500 / 0.7917`** | `0.5833 / 0.6042`（小幅回落） | 短单文件补丁默认仍由 `V2.7c + L1` 处理 |

- **局限性说明**：尽管 `4` 个测试应用与训练集 **0% 应用重叠**，但两批应用共享同一组 `13` 类突变模板（仅应用名、配色、字段名与初值不同），且 `bug_fe_css_clip_overflow` 因该版本 CDP 探针仅检测水平溢出而被标注为 `pass`（`V2.9` 输出 `0.0004`）。因此 **`1.0000` 仅验证了 `dom_branch` 的可训练性、跨模态对齐能力与外部泛化保持性**，不能直接等同于对任意未见真实缺陷分布的泛化能力。
- 脚本与报告：[build_v29_exec_fullstack_corpus.py](scripts/build_v29_exec_fullstack_corpus.py) · [train_v29_dom_aligned.py](scripts/train_v29_dom_aligned.py) · [corpus_summary.json](docs/v29/corpus_summary.json) · [v29_dom_aligned_report.json](docs/v29/v29_dom_aligned_report.json) · 权重 [code_jepa_v29_dom.pt](data/code_jepa_v29_dom.pt)（`59.72 MiB`）。

### 1.27 双专家条件路由服务集成（`POST /guard-diff-v28`）与三套件联合评测

依据 V2.8b 的 5 点 Pareto 前沿，在 [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) 实现 `classify_diff_route()` 并集成至 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 的 **`POST /guard-diff-v28`**（支持单 Diff 评估与多候选排序，`/health` 输出路由状态）：
- **路由策略**：短单文件变更（`n_files <= 1` 且 `len <= 1600`）→ **`V2.7c`**（`diff[:1600]`）；多文件或长 Diff（`n_files > 1` 或 `len > 1600`）→ **`V2.8b (multihunk_6)`**；外层统一叠加 **正交 L1 规则门控**。

| 零重叠基准套件 | `V2.7c` 单模型 | `V2.8b` 单模型 | **`双专家路由（纯神经）`** | **`双专家路由 + 正交 L1`** | 路由至 `V2.8b` 比例 |
|---|---:|---:|---:|---:|---:|
| **11 仓外部封存（250 对）**（Acc / AUC） | **`0.8960`** `/ 0.8783` | `0.8800 / 0.9279` | `0.8880 /` **`0.9335`（当前最高）** | `0.8880 / 0.9265` | `436 / 500` |
| **M4-C2 短函数隐性回归（24 对）** | **`0.7500`** `/ 0.5799` | `0.5000 / 0.4688` | **`0.7500`** `/ 0.5799`（无损失） | **`0.7917 / 0.7005`** | `0 / 48` |
| **M1 `CF-120` 反事实（120 对）** | `0.6833 / 0.5432` | **`0.8083 / 0.6832`** | `0.7083 / 0.5433` | **`0.9583`（`115/120`，当前最高）** `/ 0.6811` | `80 / 240` |
| **三套件宏平均准确率** | `0.7764` | `0.7294` | **`0.7821`（高于单模型）** | **`0.8793`（较单 `V2.7c` `+10.3pp`）** | — |

- 原始数据与复现脚本：[dual_expert_router_report.json](docs/v28/dual_expert_router_report.json) · [eval_v28_dual_expert_router.py](scripts/eval_v28_dual_expert_router.py)（验证结果：Python **`93/93 PASS`**、TS **`5/5 PASS`**）。

### 1.28 Code-JEPA V2.8b 采样比例消融（5 点 Pareto 前沿）

固定随机种子 `42`、相同无截断多 Hunk 嵌入与全部 `0%` 重叠基准，仅调整新增多领域语料的批次占比 `p_new`（`0.08 / 0.12 / 0.18`，对照 `V2.7c 0.00` 与 `V2.8 0.40`）：

| `p_new` (约过采样倍数) | 11 仓全量 Acc / AUC | 11 仓多文件 AUC | 11 仓长 `>1600c` AUC | `more-itertools` | `M1 CF-120` (纯神经 / +L1) | `M4-C2` 短回归 (纯神经 / +L1) | `kNN OOD` | `r_eff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00` (`V2.7c`)** | **`0.8920`** `/ 0.8996` | `0.9310` | `0.9283` | **`0.8750`** | `0.6833 /` **`0.9333`** | **`0.7500 / 0.7917`** | `0.8937` | `17.31` |
| **`0.08` (`V2.8b` 选中, `2.9×`)** | `0.8800 / 0.9279` | `0.9515` | **`0.9497`（当前最高）** | **`0.7917`** | **`0.8083`** `/ 0.8917` | `0.5000 / 0.5417` | **`0.9030`** | **`18.20`** |
| `0.12` (`4.5×`) | `0.8760 / 0.9297` | `0.9525` | `0.9483` | `0.7500` | **`0.8167`（当前最高）** `/ 0.8750` | `0.3333 / 0.4375` | **`0.9033`** | **`18.23`** |
| `0.18` (`7.2×`) | `0.8560 / 0.9264` | `0.9503` | `0.9465` | `0.6667` | `0.8083 / 0.8250` | `0.4167 / 0.5000` | `0.9021` | `18.11` |
| `0.40` (`V2.8`, `22×`) | **`0.8960 / 0.9334`** | **`0.9534`** | `0.9429` | `0.6667` | `0.7833 / 0.8333` | `0.3750 / 0.5625` | `0.9003` | `18.01` |

- 原始数据与脚本：[v28b_balanced_sweep.json](docs/v28/v28b_balanced_sweep.json) · [train_v28b_balanced.py](scripts/train_v28b_balanced.py) · 权重 [code_jepa_v28b.pt](data/code_jepa_v28b.pt)（`p_new=0.08`，Pareto 综合得分 `0.7982`）。
- **实验结论**：将过采样倍率降至 `2.9×` 后，`more-itertools` 回升 **`+12.5pp`**（`0.6667→0.7917`）、`11` 仓 `>1600c` AUC 达 **`0.9497`**、`kNN OOD` 达 **`0.9030`**、`r_eff` 达 **`18.20`**、`M1 CF-120` 纯神经提升至 **`0.8083`（`p=0.12` 达 `0.8167`，优于规则基线 `+4.6pp`）**；但 `M4-C2` 仍停留在 **`0.5000`**（低于 `V2.7c` 的 `0.7500`），说明性能差异除采样比例外还源于**单文件短补丁与多 Hunk 长 PR 之间的编码与分布差异**，因而采用按变更规模区分的双专家路由方案。

### 1.29 Code-JEPA V2.8 多领域开源仓库扩容（12 训练 + 11 封存）与无截断多 Hunk 评测

将语料范围从前端扩展至**全栈、Python ORM/鉴权、TS/Node/Go/Rust 后端**，共在 **34.7s** 内批量拉取 **23/23** 个开源仓库（与全部 30 个既有排除仓库 **`0%` 重叠**，11 个封存仓 SHA 已记录于 [sealed_manifest.json](docs/v27/sealed_manifest.json)）：
- **12 个多领域训练仓**（`446` 对 / `892` 条，`80.9%` 多文件、`73.8%` `>1600c`）：`simonw/datasette`、`trpc/trpc`、`louislam/uptime-kuma`、`preactjs/preact`、`tanstack/table`、`sveltejs/svelte`、`sqlalchemy/sqlalchemy`、`jpadilla/pyjwt`、`marshmallow-code/marshmallow`、`fastify/fastify`、`drizzle-team/drizzle-orm`、`go-chi/chi`。
- **11 个零重叠外部封存测试仓**（`250` 对，`79.6%` 多文件、`76.4%` `>1600c`）：`alpinejs/alpine`、`floating-ui/floating-ui`、`radix-ui/primitives`、`markedjs/marked`、`usememos/memos`、`litestar-org/litestar`、`fabian-hiller/valibot`、`tokio-rs/axum`、`simonw/sqlite-utils`、`tiangolo/typer`、`more-itertools/more-itertools`。

| 评估维度（`0%` 封存重叠） | `static_rule` | `v27c (trunc=1600)` | `v27c (multihunk)` | **`v28 (multihunk)`** | **`v28 + 正交 L1`** | 原始日志 |
|---|---:|---:|---:|---:|---:|---|
| **11 仓封存 · 全量 250 对**（Acc / AUC） | `0.6160 / 0.6163` | `0.8960 / 0.8783` | `0.8920 / 0.8996` | **`0.8960 / 0.9334`（`+0.0551`）** | `0.8960 / 0.9280` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 仓封存 · 多文件 199 对**（Acc / AUC） | `0.6407 / 0.6410` | `0.9146 / 0.9101` | `0.9146 / 0.9310` | **`0.9296 / 0.9534`（当前最高）** | `0.9296 / 0.9483` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 仓封存 · 长 Diff `>1600c` 191 对** | `0.6361 / 0.6365` | `0.8901 / 0.9072` | `0.8901 / 0.9283` | **`0.9162 / 0.9429`（`+2.61pp`）** | `0.9162 / 0.9386` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M1 `CF-120` 零样本**（纯神经 / +L1） | `0.7708` | `0.6833 /` **`0.9333`** | — | **`0.7833`（纯神经高于规则）** `/ 0.8333` | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M4-C2 · 24 对短函数隐性回归** | `0.6250` | **`0.7500 / 0.7917`** | — | `0.3750 / 0.5625`（性能回退） | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **表征与 OOD**（Visual / Term / `kNN OOD` / `r_eff`） | — | `1.00 / 0.7942 / 0.8937 / 17.31` | — | **`1.00 / 0.7964 / 0.9003 / 18.01`** | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |

- **11 仓分仓结果（`v28_mh`）**：`alpinejs/alpine` **`1.0000` (`AUC 1.0000`)** · `usememos/memos` **`1.0000` (`AUC 1.0000`)** · `markedjs/marked` **`0.9615` (`AUC 0.9926`)** · `simonw/sqlite-utils` **`0.9643` (`AUC 0.9707`)** · `radix-ui/primitives` **`0.9565` (`AUC 0.9716`)** · `floating-ui` **`0.9167` (`AUC 0.9045`)** · `tokio-rs/axum` **`0.9130` (`AUC 0.9811`)**。
- **回退原因分析**：将 `892` 条长多文件样本按 **`40%` 批次占比（约 `22×` 过采样）** 混训，显著提升了多文件长 PR 泛化（`AUC 0.9534`），但改变了短单函数补丁的分数校准（`M4-C2: 0.7500 → 0.3750`、`more-itertools: 0.8750 → 0.6667`、旧 4 仓 `0.8233 → 0.8068`）。因此短补丁默认仍使用 `V2.7c + 正交 L1`，`V2.8` 作为多文件/长 Diff 模型保留（后续已在 `V2.8b` 中开展采样比例消融）。采集清单：[harvest_manifest.json](docs/v28/harvest_manifest.json)。

### 1.30 M4-D 外部封存多文件仓库评测与服务集成（`V2.7c` 神经核心 + 正交 L1 规则门控）

将 M3c/M4-C 验证有效的 **“纯净神经核心（`UniXcoder + topo_24`，不含 `contract_12` 输入）+ 外层正交 L1 确定性门控”** 集成至 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py)（新增 `POST /guard-diff-v27c` 与 `/health` 状态字段），并在 **4 个零重叠外部封存 GitHub 仓库**（`alpinejs/alpine`、`simonw/sqlite-utils`、`more-itertools/more-itertools`、`tiangolo/typer`，SHA 已登记于 [sealed_manifest.json](docs/v27/sealed_manifest.json)）上完成互补性评测：

| 盲测基准 | 规模 / 零重叠保证 | `static_rule` | `l1_gate_only` | `v27b_clean` | **`v27c_clean`** | **`v27c + 正交 L1`** | 原始日志 |
|---|---|---:|---:|---:|---:|---:|---|
| **M4-D1 · 外部封存真实仓库** | `67` 对真实提交（`52` 对多文件，`0%` 重叠全部 30 个既有仓） | `0.6045` (AUC `0.6055`) | `0.5522` | `0.8955` (AUC `0.8989`) | **`0.9403`（`63/67`, 较规则 `+33.6pp`, AUC `0.8969`）** | **`0.9254`（`62/67`, AUC `0.8901`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M4-C2 · 24 对隐性回归** | 语法合法、无截断、`0%` M1/训练重叠 | `0.6250` | `0.7083` | `0.7083` | `0.7500` (`destructive=0.00`) | **`0.7917`（`destructive→0.83`, `sig_break→1.00`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M1 · `CF-120` 反事实诊断** | `120` 对锁定盲测（`0%` 训练泄漏） | `0.7708` | `0.8333` | `0.5542` | `0.6833` | **`0.9333`（`CF-1/2/3/6` 全 `1.00`, `CF-4=0.85`, `CF-5=0.75`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |

- **外部封存分仓 `v27c_clean` PairAcc**：`alpinejs/alpine` **`1.0000`** (`17/17`, AUC `0.9896`) · `simonw/sqlite-utils` **`0.9600`** (`24/25`, AUC `0.9328`) · `more-itertools` **`0.8696`** (`20/23`, AUC `0.8355`) · `tiangolo/typer` **`1.0000`** (`2/2`, AUC `1.0000`)。
- **互补性分析**：`l1_gate_only` 在规则特征明显的合成 `CF-120` 上得分较高（`0.8333`），但在真实外部多文件提交（`M4-D1`）上仅为 **`0.5522`**，而神经模型 `v27c_clean` 达 **`0.9403`（`+38.8pp`）**；两者正交组合兼顾了 `destructive_op` 确定性拦截与真实代码泛化（仅 1 条正常 `sqlite-utils` 提交触发 L1 误报）。

### 1.31 Code-JEPA V2.7c 三模态联合训练与 M4-C 隐性回归补丁评测（M3c + M4-C）

针对 M3b 定位出的“未训练 `code_branch` 与 `contract_12` 输入列噪声”问题，**M3c (`CodeJEPAV27c`, `10.20M`, `592.2 MiB` VRAM, `0%` M1 泄漏)** 接入本地 `37,141` 条真实 GitHub/Infra 提交（`29,380` 训练 / **`7,761` 严格未见 4 仓 OOD：`werkzeug/serde/gin/zod`**）联合训练 `code_event_head`、`visual_event_head` 与 `terminal_event_head`，并在无截断 **M4-C** 上评估：

| 实验组 / 基准 | 对比对象与规模 | 关键实测指标 | 结论与局限 | 原始日志 |
|---|---|---|---|---|
| **M3c · 三模态联合训练** | `CodeJEPAV27c` vs `v27c_no_contract`（均 `0%` M1 泄漏，兼容旧 `v27/v27b`） | Visual OOD AUC **`1.0000`** · Terminal OOD AUC **`0.7942`** · **未见 4 仓真实提交 OOD AUC `0.8175` / PairAcc `0.8190`**（`no_contract`: **`0.8233 / 0.8223`**）· **`kNN OOD AUROC 0.8937`** · **`r_eff 17.31`** | M1 `CF-120`（`code` 头）由 M3b 未训练时的 `-0.2500` **变为 `+0.0583`（`0.5917→0.6500`：`CF-1=1.00`, `CF-2=1.00`, `CF-3=0.25`, `CF-6=0.95`）**；`CF-4` 降至 `0.00` | [m3c_code_contract_summary.json](docs/v27/m3c_code_contract_summary.json) |
| **M4-C2 · 24 对隐性回归盲测** | 语法合法、无截断、`0%` M1/训练重叠（12 Python + 12 HTML） | `persistence 0.5000` · `static_rule 0.6250` · `v27b 0.7083` · **`v27c_zero_ct` `0.7500`（较规则 `+12.5pp`；`event_dropped`/`silent_except`/`silent_fallback`/`style_strip` 四类均 `1.00`）** · `v27c_real_ct 0.5833` | **架构结论**：高稀疏启发式 `contract_12`（`event_dropped` 仅 `0.04%` 非零、`destructive_op` 仅 `0.19%`）输入神经 `act_enc` 易过拟合提交方向噪声（`-0.1667`）；因此保持神经核心仅使用 `UniXcoder+topo_24`，将低频硬约束置于外层正交 L1 门控。已知不足：`destructive_op=0.00` | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |
| **M4-C1 · Live 8 题紧凑补丁** | `DeepSeek-V4.1-Flash`（4 Python + 4 HTML/CDP，`11,721` Tokens） | **`finish_reason=stop`: `16/16 (100%)`** · `A=8/8` · `A2_rule=8/8` · `D_v27c=8/8` · `oracle@2=8/8` | 无截断验证通过；紧凑单函数修改已达 `Flash` 性能饱和区，模型区分度主要体现于 `M4-C2` 与多文件任务 | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |

### 1.32 Code-JEPA V2.7 预注册审计、可分解五分支世界模型与同预算盲测（M0–M4 + M3b + M4-B Live 10）

基于预注册协议 [preregistration.yaml](docs/v27/preregistration.yaml)（`commit 831642c`，实验前锁定种子 `[42, 137, 2026]` 与证伪条件）和封存清单 [sealed_manifest.json](docs/v27/sealed_manifest.json)，完成 V2.7 系列实验：

| 里程碑 | 核心内容与实验规模 | 关键实测指标 | 预注册门禁 / 结论 | 原始日志 |
|---|---|---|---|---|
| **M0** | 预注册协议与封存边界锁定 | 3 种子 / Bootstrap CI / McNemar / 证伪条件先于实验提交 | 通过：已锁定基线 `v2.6b-baseline (b841b05)` | [preregistration.yaml](docs/v27/preregistration.yaml) · [sealed_manifest.json](docs/v27/sealed_manifest.json) |
| **M1** | **120 对反事实诊断**（`80` 条可执行 Python + `14` 对真实 Edge CDP UI / `42` PNG，零 Playwright） | `persistence 0.5000` · `static_rule` **`0.7708`** · `code_v1 0.6083` · `code_v3_1tok 0.4667` (`CF-3=0.00`) · `spatial_v26b_ui 0.5714` (`CF-4/5=1.00`, `CF-1=0.00`, `diff_cos=0.0075`, `ρ=0.3294`) · `omni_proto 0.5083` | 触发 3 条证伪条件：现有单模型在“视觉不变、语义改变”（`CF-1`）与跨文件签名变更（`CF-3`）上仍弱于静态规则 | [m1_counterfactual_diagnostic.json](docs/v27/m1_counterfactual_diagnostic.json) |
| **M2** | **`H=1/2/4/8` 闭环漂移与不确定性校准**（`220` 条未见 OOD `H=8` 轨迹） | `V2` 误差 `0.2055→0.4122 (2.005×)` · `V2.5` `0.2096→0.3107 (1.482×)` · **`V2.6b` 全部 4 步长 Bug AUC 第一**（`H1=0.8887, H2=0.7760, H4=0.7586, H8=0.6450`）；温度校准 ECE `0.2344→0.1508 (-35.7%)`，AURC `0.7107→0.4304 (-39.4%)` | 未通过 `0.60` 门禁（`combined OOD AUROC=0.5535`, `epi=0.5822 < 0.60`） | [m2_long_horizon_calibration.json](docs/v27/m2_long_horizon_calibration.json) |
| **M3** | **可分解五分支 `CodeJEPAV27`**（`9.01M`, `592.3 MiB` VRAM, **`0%` M1 泄漏**）+ `kNN+Mahalanobis` OOD 检测 | `full_v27`: Visual OOD AUC `1.0000` · Terminal OOD AUC **`0.7917`**（vs 裸 BGE `0.5094`）· **`kNN+Maha OOD AUROC 0.8912`**（超过 `0.60` 阈值）· `r_eff=16.36`；去除 `L_delta` 后秩降至 `12.64`；去除 `SIGReg` 后秩坍缩至 **`2.06`**、**OOD AUROC 降至 `0.4438`** | `terminal_only` 在 `CF-120` 零样本达 `0.7792` (`CF-6=1.00`)，但共享单 `event_head` 的 `full_v27` 降至 `0.5042` (`CF-6=0.00`，存在负迁移) | [m3_decomposable_v27_ablation.json](docs/v27/m3_decomposable_v27_ablation.json) |
| **M3b** | **解耦双模态事件头 `CodeJEPAV27b`**（`9.81M`, `603.4 MiB` VRAM, **`0%` M1 泄漏**） | 相对 `shared_head`: Visual AUC **`1.0000`** · Terminal AUC `0.7917→` **`0.7943`** · `kNN OOD` `0.8912→` **`0.8915`** · `r_eff` `16.36→` **`16.51`**；`CF-2` `0.60→` **`1.00`**、`CF-6` `0.00→0.50`（去 `contract` 升至 `0.85`） | 根因定位：`v27b_no_contract` 与 `v27b` 的 Visual/Terminal/kNN 指标逐位一致——因缓存训练集中 `contract_12=0` 且 `code/dom=None`，零样本测试输入未训练特征列会引入随机权重噪声（`CF-120`: `0.5542→0.3042`, `-0.2500`） | [m3b_modality_heads_summary.json](docs/v27/m3b_modality_heads_summary.json) |
| **M4-A** | **同预算盲测消融 A–E**（`55` 未见 OOD 任务 × `3` 种子 = **`165` 配对试次**，预算 `2` 次渲染，`E=3`） | **`A` 盲选 `64.8%`** · `A+` 规则 `93.9%` · **`B (V2.6b)` `100.0%`**（首试 Top-1 **`100.0%`** vs 规则 `78.2%` vs 盲选 `30.9%`；`B vs A+ p=0.00195`）· `C` 纯 PUCT `59.4%` · **`D (JEPA+PUCT)` `97.6%`**（平均仅 **`1.02` 次渲染，减半**；`D vs A/C p<1e-6`, `D vs E p=0.000402`, `D vs A+ p=0.1796`）· `E (1.5×)` `87.9%` | 通过：同步修复 `PersistentPUCTSearcher.search()` 未验证子节点死循环缺陷；Layer A 在同预算下显著优于 A / C / E | [m4_agent_ablation_report.json](docs/v27/m4_agent_ablation_report.json) |
| **M4-B** | **Live `DeepSeek-V4.1-Flash` 端到端基准**（初测 `3` 题试点 `A=3/3, D=3/3`；扩展 **`10` 题** = `5` 多约束 Python/SQLite + `5` 交互 HTML/Edge CDP，`20` 次 API 调用，`71,106` Tokens，`0` 超时） | `mean_pass@1 = 0.70` · **`A` 单次盲选 `7/10`**（Py `5/5`, HTML `2/5`）· `A2` 静态规则 Bo2 **`9/10`**（Py `5/5`, HTML `4/5`）· `D` (`V2.7b+结构+CDP` Bo2) **`9/10`**（Py `5/5`, HTML `4/5`，**达到 Oracle 上界 `9/10`**） | 局限性与门禁状态：HTML 失败均源自 `finish_reason=length`（含 `UI_MODAL_FORM` 两次达到 `4500` 上限）；`V2.7b` 在从零全量文件生成上的 `jepa_risk` 接近饱和（Py `0.0032–0.0048`, UI `0.0000–0.0005`），本次 `+20pp` 主要来自完整性/结构/CDP 门控而非神经语义区分。**M5（7B LoRA 内部融合）暂缓解锁。** | [m4b_live10_report.json](docs/v27/m4b_live10_report.json) |

![V2.7 M2 长程闭环误差与不确定性校准](docs/v27/m2_long_horizon_curve.png)

![V2.7 M3 可分解五分支世界模型消融报告卡](docs/v27/m3_v27_report_card.png)

![V2.7 M4 同预算盲测消融报告卡](docs/v27/m4_agent_ablation_card.png)

### 1.33 全 6 版本统一零泄漏评测（Arm 6 `V2.6b` 与 Phase 1–3 进展）

新增 **Arm 6（`Spatial-Hunk True-JEPA V2.6b`：`Top-k/Max` 池化 + `step_emb` + Pushforward + Raw/Centered 混合 `SIGReg` + `20×27.9 KB` 长 SPA 零重叠扩容语料）**：

![全 6 版本统一零泄漏对比基准](docs/three_arm_ablation/six_arm_unified_report_card.png)

| 版本 | 18 场未见 5-Way | GH-168 AUC | SaaS-60 AUC | 均值 OOD AUC | 29KB C1↔C4 间隔 | 29KB H=2 (`λ=0`) | GH `k=2` AUC | SaaS `k=3` R@3 | `H=2` MPC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1 · 原版盲基线** | `~3.6/18` (`20.0%`) | `0.2841` | `0.2177` | `0.2509` | — | — | — | — | — |
| **Arm 2 · 类 JEPA** | `14/18` (`77.8%`) | `0.7919` | `0.9271` | `0.8595` | — | — | — | — | — |
| **Arm 3 · 全 JEPA V1** | `17/18` (`94.4%`) | `0.8435` | `0.9353` | `0.8894` | FAIL (`-0.0052`) | FAIL | — | — | — |
| **Arm 4 · 全 JEPA V2** | **`18/18` (`100.0%`)** | **`0.9630`** | `0.9387` | `0.9508` | `0.0339` | FAIL | `0.8541` | `73.61%` | `93/109` (贪心) |
| **Arm 5 · 全 JEPA V2.5** | **`18/18` (`100.0%`)** | `0.9542` | `0.9387` | `0.9465` | `0.0499` | PARTIAL* | `0.9586` | **`91.67%`** | **`109/109`** |
| **Arm 6 · 全 JEPA V2.6b** | **`18/18` (`100.0%`)** | `0.9552` | **`0.9537`** | **`0.9545`（当前最高）** | **`0.1112`（3.3×）** | **FULL PASS** | **`0.9594`（当前最高）** | **`91.67%`** (`AUC 1.0`) | **`125/125`** (`10.21 ms`) |

- 原始数据：[six_arm_unified_summary.json](docs/three_arm_ablation/six_arm_unified_summary.json) · [phase1_arm5b_v25fix_summary.json](docs/three_arm_ablation/phase1_arm5b_v25fix_summary.json) · [last_spatial_v26.json](data/last_spatial_v26.json) · [last_spatial_v26b.json](data/last_spatial_v26b.json)
- **同口径有效秩 `r_eff`（统一 160 状态实测，消除训练批口径差异）**：`V2` `5.59 / 4.20` → `V2.5` `6.30 / 4.97` → **`V2.6` `6.87 / 5.70`** → **`V2.6b` `6.63 / 5.14`**（`V2.6b` 训练批均值 `10.80` > `V2.5` `10.05`）。
- **消融结果与已知不足**：首轮 `V2.6`（`2×` 长 SPA 过采样 + 纯去中心化 `SIGReg`）在 SaaS 单步达 `0.9595`、SaaS `k=3` R@3 达 `95.83%`，但 GH-168 回落至 `0.9495 (10/11)`；`V2.6b` 恢复 `1×` 自然比例与混合 `SIGReg` 后恢复 `18/18`（GH `11/11`），并在 29 KB 控制台原生 `lambda_peak=0.0` 下实现 **FULL PASS**（`C1_polish_card -> C1_polish_top: -0.2142`、`C1_polish_top -> C1_polish_card: -0.2060`，领先 `C4` 组合 `-0.1589 / -0.1526` 超 **`+0.053`**），但 GH-168 单步仍略低于 `V2`（`0.9552` vs `0.9630`）。

### 1.34 全 5 版本统一零泄漏评测（Arm 5 `V2.5` 与基准 D 多步推演 / 规划）

新增 **基准 D（严格未见多步闭环 Rollout：`443` 条 GitHub `H=2` + `72` 条 SaaS `H=3` + `109` 场 `H=2` 序列规划）**，将 5 个版本在统一口径下进行对比：

![全 5 版本统一零泄漏对比基准](docs/three_arm_ablation/five_arm_unified_report_card.png)

| 版本 | 18 场单步 5-Way | 均值 OOD AUC (A+B) | 29 KB 控制台耗时 | GH `k=2` 闭环 Cos / AUC | SaaS `k=3` 闭环 Cos / R@3 | `H=2` 规划 (109 场) |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 1 · 原版模型（Vanilla）** | `~3.6/18` (`20.0%`) | `0.2509` | `0.0 ms`（盲选） | — | — | 无（盲选） |
| **Arm 2 · 类 JEPA（Edge+Critic）** | `14/18` (`77.8%`) | H `0.8595` / O `0.8850` | `8,821.5 ms`（`233` 次渲染） | 需重渲染 | 需重渲染 | 需多倍渲染 |
| **Arm 3 · 全 JEPA V1（1×512+截断）** | `17/18` (`94.4%`) | `0.8894` | `60.0 ms`（`C4` 误判） | `0.7783` / —（45 条） | — | — |
| **Arm 4 · 全 JEPA V2（7×7+12Hunk）** | **`18/18` (`100.0%`)** | **`0.9508`**（单步最强） | **`98.4 ms`**（快 **`89.6×`**） | `0.7803` / `0.8541` | `0.8830` / `73.61%` | `109/109`（1步贪心 `93/109`） |
| **Arm 5 · 全 JEPA V2.5（Rollout+MPC）** | **`18/18` (`100.0%`)** | **`0.9465`**（GH R@1 `12.5%` / SaaS Cos `0.9585`） | **`113.2 ms`**（快 **`77.9×`**，0 渲染） | **`0.8012` / `0.9586`**（**`+0.1045`**） | **`0.9304` / `91.67%`**（**`+18.06%`**） | **`109/109` (`100.0%`)**（`9.32 ms/场`） |

- 原始数据：[five_arm_unified_summary.json](docs/three_arm_ablation/five_arm_unified_summary.json) | 复现脚本：[eval_5arm_unified_benchmark.py](scripts/eval_5arm_unified_benchmark.py)
- 客观权衡：**V2** 保持单步 GitHub OOD AUC 最高（`0.9630`）；**V2.5** 以极小的单步 AUC 波动（`0.9542`，18/18 全部通过）换取多步闭环预测提升与 `H=2` Beam-Search MPC 规划能力。

### 1.35 全 4 版本统一零泄漏评测（Arm 1–4 / 早期单步基准）

为定量评估 **原版模型、类 JEPA、纯自监督全 JEPA V1 与架构升级后的全 JEPA V2 之间的性能差异**（*Vanilla vs JEPA-Like vs Full True-JEPA V1 vs Spatial-Hunk V2*），在 RTX 4060 上基于**与训练集 0% 重叠的 OOD 基准**进行了 4 版本统一对比（共 `18` 场 5-Way 候选决策 + `228` 条真实转换）：

- **基准 A (Benchmark A)**：`15` 个严格未见真实 GitHub 开源前端项目（`gabrielecirulli/2048`、`StartBootstrap/clean-blog`、`50projects50days` 末 12 个未见应用；精确对齐同一批 `168` 条 OOD 转移 / `11` 场 5-Way 决策）
- **基准 B (Benchmark B)**：`6` 个严格未见内联 `<style>` SaaS 仪表盘 SPA（`BioLab / AeroTrack / EnergyGrid / MedChart / RetailPOS / ShipRoute`；`60` 条 OOD 转移 / `6` 场 5-Way 决策）
- **基准 C (Benchmark C)**：全新未见过 `29 KB` `DeepSeek-V4.1-Flash` 生成的 AI GPU 集群监控控制台 `5` 候选实时决策（含 `10,430 B` 全量 `<style>` 删空退化补丁 `C4_bug_strip_css`）

![全 4 版本统一零泄漏对比基准](docs/three_arm_ablation/four_arm_unified_report_card.png)

| 版本 | 核心机制 / 监督方式 | 18 场未见 5-Way 准确率 | 均值 OOD AUC（基准 A+B） | 下一帧预测 Cos（均值） | 需真实浏览器渲染次数 | 29 KB 控制台 5 候选耗时 |
|---|---|---:|---:|---:|---:|---:|
| **Arm 1 · 原版模型（Vanilla）** | 无世界模型，盲选 | `~3.6/18`（`20.0%`） | `0.2509` | — | `0 次` | `0.0 ms`（无法区分 Diff） |
| **Arm 2 · 类 JEPA（Edge+Critic）** | 真实无头浏览器渲染 + 监督 `VisualUIQualityHead` | `14/18`（`77.8%`） | Head `0.8595` / Oracle `0.8850` | Oracle `1.000` | **`233 次`** | `8,821.5 ms`（选中 `C1`，正确） |
| **Arm 3 · 全 JEPA V1（全局+截断）** | 100% 纯自监督（`17.0M`，`1×512` + `1800` 截断） | `17/18`（`94.4%`） | `0.8894` | `0.8362` | **`0 次`** | `60.0 ms`（误选 `C4`，未通过） |
| **Arm 4 · 全 JEPA V2（7×7+12Hunk）** | 100% 纯自监督（`10.89M`，`7×7` 空间 + 零截断） | **`18/18`（`100.0%`）** | **`0.9508`** | **`0.8940`** | **`0 次`** | **`98.4 ms`**（选中 `C1`，快 **`89.6×`**） |

- 原始数据：[four_arm_unified_summary.json](docs/three_arm_ablation/four_arm_unified_summary.json) | 复现脚本：[eval_4arm_unified_benchmark.py](scripts/eval_4arm_unified_benchmark.py)

---

## 二、研究演进全历程（从早期探索到 Spatial-Hunk True-JEPA V2）

### 阶段 0：早期探索与方案调整（外部大模型文本评审路线 -> 转向潜在空间 JEPA）

在项目初期构思 JEPA 编程 Harness 时，曾短暂评估过一条**不匹配的方案**：**由次旗舰或外部大语言模型直接充当评审器（在文本 Token 空间评审另一模型生成的代码与状态演化）**。

- **该方案的结构性缺陷**：
  1. **同源误差与非潜空间建模**：在文本 Token 空间执行自回归评审缺乏显式状态编码器、跨模态潜空间因果预测与防坍缩正则化；
  2. **高延迟与高推理成本**：每次状态预演均需调用外部大模型推理，不符合 JEPA 在低维抽象状态空间执行毫秒级前瞻预测的目标。
- **方案调整**：经早期架构评审（见 [Code-JEPA-V8-方案与评审报告.pdf](docs/Code-JEPA-V8-方案与评审报告.pdf) 与 [code-jepa-v8pp-final-plan.md](docs/code-jepa-v8pp-final-plan.md)），项目终止了外部大模型评审路线，转而采用分层架构：**L1 确定性结构编码与反事实执行探针**、**L2/L3 本地 RTX 4060 可训练神经潜空间预测器（EMA + FP32 `SIGReg`）**，并进一步发展出 **纯自监督 `Spatial-Hunk True-JEPA V2`**。后续阶段 1 Run 5 中测试的 `Flash + Qwen4-Max 纯文本 Critic`（虽降低 Token 消耗 `-35.2%`，但未能提高 4 道难题通过率）从实证上印证了上述调整。

---

### 阶段 1：V1–V8''-Final 全版本演进、全部评测轮次与核心发现台账

从 V1 到 V8''-Final，项目累计完成 **17+ 轮次** 渐进式严格基准测试（由本地轻量合成仓库逐步扩展至零提示多文件沙盒，再扩展至官方 **Terminal-Bench 4.1 (`v4.1.0`)** 物理隔离 Docker 容器）。下表记录**各版本评测轮次、原始结果与主要发现（含已识别瓶颈与被证伪假设）**：

| 版本 | 评测基准与轮次 | 每次评测原始结果 | 重大发现 / 架构转折意义 | 数据日志 |
|---|---|---|---|---|
| **V1–V2** | ① 本地 3 题 + Live 2 题 + Hard 2 题（共 3 轮）<br>② Frontier R1（5 仓库，10 次）<br>③ Frontier-Ultra R1（5 零提示高难度仓库，10 次） | ① `3/3` / `2/2` / `2/2` 全过；3 题步数 `7 -> 2–5` 步（`-47.6%`），耗时 `130.8s -> 67.1s`（**提速 `1.95×`**）<br>② Frontier R1：`ReAct 4/5 (80%)` vs **`JEPA V2 5/5 (100%)`**<br>③ Ultra R1：`ReAct` Hidden `3/5` vs `JEPA V2` Public `4/5`、Hidden **`3/5 (60%)`**（`18/25` 断言） | 首次识别 **“Public Mirage（公开测试过拟合/误判）”**——公开测试全部通过时模型过早停止并引入隐藏边界回归；常规基准区分度不足，研究转向隐藏不变式验证。 | [v2](data/last_v2_benchmark.json) · [r1](data/last_frontier_r1_baseline.json) · [ultra_r1](data/last_frontier_ultra_r1_baseline.json) |
| **V3** | Ultra 5 高难度仓库端到端（1 轮） | Public **`5/5 (100%)`**，Hidden **`4/5 (80%)`**，隐藏断言从 `18/25 (72%)` 提升至 **`24/25 (96%)`** | 引入 **H-JEPA 分层约束 + Step-0 反事实世界探针**，显著减少公开测试通过但隐藏断言失败的情况。 | [ultra_v3](data/last_frontier_ultra_v3.json) |
| **V4** | 10 仓库真实沙盒离线 5-Fold CV + 消融（`285` 转移 / `898` 对分支，3 组实验） | ① 无 `SIGReg` 有效秩坍缩至 **`7.20–8.04 / 32`**；加 `SIGReg` 升至 **`20.24 / 32`**<br>② 5-Fold 未见仓库成对排序 **`74.16%`**（`<0.5ms`）<br>③ **仅保留 Top 25% 候选即可 `10/10 (100%)` 保留通过解（省 `75.44%` 沙盒算力）** | `SIGReg` 有效抑制了表征坍缩；同时暴露跨仓库方差掩盖状态转移方向的问题，导致跨仓库绝对阈值 AUROC 偏低（`0.5381`，`Fold 4 = 0.359`）。 | [v4_ablations](data/last_v4_ablations.json) · [详情](docs/code-jepa-v4-experiments.md) |
| **V5** | ① 离线 5-Fold 消融（`373` 转移，4 组实验）<br>② Ultra 5 高难度仓库端到端 + 定向 1 题<br>③ **TB 4.1 Docker 容器 Runs 1–3**（`7` 题 + `5` 题 × 2） | ① 离线：Hidden AUROC `0.6024 -> 0.6780`，Mirage AUROC `0.5262 -> 0.6052`，**省 `80.16%` 算力仍 `10/10` 命中**<br>② Ultra：`4/5 (80%)` / `24/25 (96%)`，总耗时由 `2404.3s` 降至 **`1733.1s (-27.9%)`**（定向测 `reactive` 首次 `5/5`）<br>③ TB 4.1：Run 1 (`0/7`, 18步太短) -> Run 2 (`0/5`, DSML/JSON 崩溃) -> Run 3（`tools + SpecProbe + docker commit`）：**`1/5 (20.0%)`**（`embedding` 全过，`cargo 32/40`） | **`Delta-SIGReg` + 平移不变 `RMSNorm` Delta Critic** 消除了 Fold-4 辛普森悖论；但在 TB 4.1 容器环境中，单步静态特征触及 `ast_flip` 算符翻转可分性上限，且多文件长程任务受限于 `1800s` 超时与协议格式。 | [v5_ablations](data/last_v5_ablations.json) · [ultra_v5](data/last_frontier_ultra_v5.json) · [tb_run3](data/last_terminal_bench_v41_fast5_v2.json) |
| **V6** | ① 离线 32/36 语义 AST-Diff 消融<br>② Ultra 5 高难度仓库（1 轮）<br>③ **TB 4.1 Run 4**（5 题，对抗门控 + `52k` 压缩） | ① 离线：`AllPair Acc = 0.6709`（最高），但 AUROC 略低于 `V5-Core`<br>② Ultra：`3/5`（`23/25`，耗时增至 `2385.9s`）<br>③ TB 4.1 Run 4：**`1/5 (20.0%)`**（可复现通过 `embedding`；`data-anonymization` 省 Token `-25.4%`） | **重要权衡发现**：静态算符极性计数无法替代动态执行语义；高频 `52k` 上下文压缩（163 次）会破坏 KV Cache 并推高总 Token（`13.77M`）。 | [v6_ablations](data/last_v6_ablations.json) · [ultra_v6](data/last_frontier_ultra_v6.json) · [tb_run4](data/last_terminal_bench_v41_fast5_v3.json) |
| **V7** | **TB 4.1 Run 5**（`Flash` Actor + `Qwen4-Max` 文本 Critic 混合双模型，5 题） | 总 Token 从 `13.77M` 降至 **`8.92M (-35.2%)`**（`Qwen4-Max` 仅耗 `78k / 0.87%`）；`cargo` 初跑最高达 **`37/40`**，重跑 `0/5`（`embedding` 晚期遇网关 TLS 中断） | **假设被证伪**：仅靠强文本 Critic 提供建议、由轻量 `Flash` 独立编写代码，无法突破复杂多文件不变式的生成上限；`6 步冷却压缩` 与首步规划仍有效降低了 Token 消耗。 | [tb_run5](data/last_terminal_bench_v41_fast5_v4_hybrid.json) · [TB4.1报告](docs/terminal-bench-v41-report.md) |
| **V8 / V8''-Final** | ① Stage 1 等预算 `B0 (V5)` vs `B1 (V8-L1)`（各 5 题）<br>② Stage 2 `Group C (Best-of-2)`（2 题）与 `Group D/E`（4 题）<br>③ **12 题全新冻结盲测**（`673` 实时步） | ① `B0` vs `B1` 均为 **`1/5 (20.0%)`**（`V8-L1` Token 微降 `3.7%`）<br>② `Group C` `0/2`、`Group D/E` `0/4`（700k 净 Token 预算耗尽）<br>③ **12 题盲测：`1/12 (8.33%)`**（`mvcc-lsm-compaction` 全过，实时 `P2` 探针线上 `StepAUC = 0.7487`） | **明确“L1 规则编排 + 单一轻量模型”的性能边界**：仅依赖外层控制流难以突破代码与多模态语义理解瓶颈，因而转向**阶段 2–4：在本地 RTX 4060 上训练代码与视觉神经世界模型**。 | [b0](data/last_stage1_b0_v5.json) · [b1](data/last_stage1_b1_v8l1.json) · [heldout12](data/last_heldout12_v8_final.json) |

---

### 阶段 2：RTX 4060 本地神经网络世界模型（Code-JEPA V1 -> V2.1 -> V3 -> V4 5-Head & Terminal-JEPA P2）

为了脱离昂贵外部 API 延迟，转向在本地 RTX 4060 上训练毫秒级轻量神经世界模型（严格 0% 仓库/任务重叠）：

| 冲刺实验 | 模型规模 & 编码器 | 严格 0% 重叠 OOD 评估协议 | 关键实测结果 |
|---|---|---|---|
| **Sprint 1A：跨仓库代码补丁世界模型** | `23.14M` Causal Transformer + `UniXcoder-768` + EMA + `SIGReg` | `27,395` 条 5 语言 GitHub 提交；**未见 Go (`cobra`) + TS (`vitest`)** (`3,153` 样本) | **AUC `0.9171`**、**PairAcc `90.61%`**、4 选 1 Top-1 **`83.18%`**、$r_{\text{eff}}=33.0$ |
| **Sprint 1B：跨语言零样本迁移** | `UniXcoder-768` vs `BGE-384` | 训练无 Rust，**纯零样本测未见 Rust (`serde`)** (`2,521` 样本) | `UniXcoder` PairAcc **`87.85%`**（超 `BGE` `+3.74%`），$r_{\text{eff}}=25.1$ |
| **Sprint 2A：17 任务终端动作风险模型** | `9.33M` `BGE-384` (`P2`) vs `P0` 规则 | 17 个 TB 4.1 任务、`2,719` 步，**5-Fold GroupKFold** | **`StepAUC = 0.8164`**（超 `P0` `0.4677` `+34.9%`），**`Rec@10%` 提升 `5.68×`** |
| **Sprint 2B：7 大全领域留一域迁移** | `15M` `UniXcoder-768` | Leave-One-DOMAIN-Out 盲测 | **7/7 领域均优于规则基线**（Media `0.8888`、Operations `0.8360`、Science `0.8175` 等） |
| **Sprint 3：零样本沙盒排序（缺陷定位）** | `23.14M` `UniXcoder-768` | 10 个本地可执行 Python 仓库（`36` 个候选补丁） | Top-1 **`10/10` (`100%`)**、AUC `0.8981`；等行数单 Token 算子翻转准确率较低（`0/5`） |
| **Sprint 4：Hunk-Attention V2.1** | `17.76M` 双头级联（含 `10,319` 对 1-Token 硬负样本） | 未见 Go+TS `1,183` 对 1-Token 负样本 + 沙盒 | 1-Token 准确率升至 **`71.51%`**；沙盒 1-Token 准确率 `0/5 -> 3/5` |
| **Sprint 5：Code-JEPA V3 端到端解冻** | `23.79M`（解冻 `UniXcoder` 顶 3 层 + Token Attn） | 未见 Go+TS `1,564` 对 + **零样本 Rust `1,150` 对** | Go+TS 1-Token **`80.50%`**（AUC `0.8706`）；**零样本 Rust 1-Token `89.65%`（AUC `0.9667`）** |
| **V4 多域 5-Head 扩展（Omni-Code）** | `4.47M` 5 头多任务（逻辑/安全/性能/Infra/重构） | 扩大语料至 **`37,141`** 条真实提交（`7,761` OOD 跨 `werkzeug/serde/gin/zod`） | **5-Head 均值 OOD AUC `0.8947`**（Infra/API `0.9706`、安全 `0.9540`）；12 场 PR 盲测 **`12/12` (`100%`)** |

- 实证总报告：[code-jepa-rtx4060-empirical-report.md](docs/code-jepa-rtx4060-empirical-report.md) · [PDF 原件](docs/Code-JEPA-RTX4060-终版实证研究报告.pdf)

---

### 阶段 3：Omni-JEPA 多模态视觉世界模型 & 生成质量直观对比

为赋予纯文本编码模型本地视觉表征与质量评估能力（CLIP ViT-B/32 + 16 维像素几何特征 + `VisualUIQualityHead`，约 `~350 MB` 显存，`~29 ms/图`），进行了零领域提示词泄漏的生成对比实验：

1. **SVG 生成（“鹈鹕骑单车”）三方受控对比**（相同 Prompt、相同温度、无领域提示词泄漏）：
   - `Vanilla DeepSeek-V4.1-Flash`（`0.741`） vs `盲搜索 Harness`（`0.749`） vs **`Omni Visual-JEPA`（`0.819`）**
   - 早期对比图：[pelican_compare_side_by_side.png](docs/pelican_demo/pelican_compare_side_by_side.png) | 无泄漏两方图：[pelican_fair_compare.png](docs/pelican_demo/pelican_fair_compare.png)

   ![SVG 三方受控对比](docs/pelican_demo/pelican_omni_3way_compare.png)

2. **1280×800 SaaS 仪表盘生成对比**：
   - 基线 `DeepSeek-V4.1-Flash` 存在图表区域渲染空白缺陷（`0.504`）；**`Omni-JEPA`** 在渲染与质量评估闭环下筛选并迭代至 **`0.869`**。

   ![SaaS 仪表盘对比](docs/omni_showdown/dashboard_compare_side_by_side.png)

---

### 阶段 4：从“类 JEPA”演进至纯自监督“全 JEPA V1 -> V2”

前 3 阶段大多采用 **“类 JEPA”** 范式（训练阶段引入风险或质量监督标签，或规划阶段调用真实 Edge 浏览器渲染）。随后依据联合嵌入预测架构（JEPA）原则构建了 **纯自监督 `True-JEPA`**（**训练阶段无风险标签、推理规划阶段零浏览器渲染**）：

1. **全 JEPA V1（`17.0M`, `1×512` 全局向量 + `diff[:1800]` 截断）与 3-Arm 消融局限**：
   - 在 `15` 个未见 GitHub 开源应用（`168` 条转移）上实现 **`0.8435` Zero-Browser Bug AUC** 与 **`11/11` 5-Way 决策**；在 `17` 任务终端纯自监督表征上，冻结线性探针达 `StepAUC = 0.8103`（接近全监督 `P2 = 0.8164`）。
   - **V1 局限性**：在 `29 KB` GPU 集群控制台（`arm1_vanilla.html`）上，V1 因仅编码 `diff[:1800]` / `320 tokens` 而截断了大段内联 `<style>` 删除信息，误选 `C4_bug_strip_css`（`-0.0509` < `C1 -0.0159`）。

   ![3-Arm 统一控制变量消融报告卡](docs/three_arm_ablation/three_arm_unified_report_card.png)

2. **Spatial-Hunk True-JEPA V2（`10.89M`, `7×7` 空间 Patch + `12-Hunk` 零截断 Cross-Attention）**：
   - **空间特征预测**：直接预测 CLIP ViT-B/32 的 `50×768`（`[CLS]` + `7×7` 空间 Patch）变化，在无浏览器渲染条件下输出 `7×7` 空间变化热力图。
   - **零截断多 Hunk 编码**：全量扫描 Diff 提取 24 维结构拓扑特征（与 Hunk 均值按 `50/50` 融合，避免多 Hunk 稀释），并跨首/中/尾采样最多 12 个 Hunk 执行 Cross-Attention。
   - **防坍缩正则化**：采用单位归一化 Patch JEPA 与全 Patch Token 级 FP32 `SIGReg`（`sigreg_weight=0.25`）。第 95 轮有效秩 $r_{\text{eff}} = 9.09$（较首版 `4.55` 与第 15 轮 `4.8` 单调回升，有效抑制坍缩趋势；但仍略低于预设的 `12.0` 参考阈值）。
   - **评测结果**：未见 GitHub Bug AUC 由 **`0.8435` 提升至 `0.9630`（`+0.1195`，高于真实浏览器渲染 Critic 的 `0.7919/0.8741`）**；在 29 KB 控制台上以 `98.4 ms`（0 浏览器渲染）识别出 `C4` 的大幅空间变化（7×7 Peak `18.193` vs `C1 6.105`），正确选择 **`C1_clean_polish`**。

   ![V1 vs V2 对比与 7x7 空间热力图](docs/three_arm_ablation/v1_vs_v2_revenge_card.png)

3. **Spatial-Hunk True-JEPA V2.5（多步闭环推演 Rollout + 潜空间 Beam-Search MPC 规划）**：
   - 将单步架构解耦为 `encode_context(p0)` 与 `forward_step_latent(z_cur, s_cur, ...)`，新增闭环 `rollout_latent(...)`（不使用中间真实截图）与 `SpatialLatentMPCPlanner.plan_beam(...)`，并在守护服务新增 **`POST /plan-visual`**（权重 [spatial_true_jepa_v25.pt](data/spatial_true_jepa_v25.pt)，`r_eff=10.05`，峰值显存 `1,458 MiB`）。
   - **闭环多步预测**：未见 GitHub `H=2 · k=2` Bug AUC 由 **`0.8541` 提升至 `0.9586`（`+0.1045`）**；未见 SaaS `H=3 · k=3` 余弦由 `0.8830` 升至 **`0.9304`**、R@3 由 `73.61%` 升至 **`91.67%`**。
   - **Beam-Search MPC 规划**：`109` 场未见 `H=2` 多步规划 **`109/109 (100.0%)`**（对照 1 步贪心 `95/109 = 87.2%`），`[修复→美化]` 组合 **`88/88 (100.0%)`**，平均 **`9.32 ms/场`**；单步 GitHub 168 OOD 维持 **`0.9542` AUC / `11/11`**，29 KB 控制台正确选择 **`C1_clean_polish`**。
   - **已知边界**：在 `/plan-visual` 烟测中，若对 29 KB 全新 SPA 拼接未见过的任意 2 步补丁且 `lambda_peak=0.0`，第 1 步偏好 `C1_polish_card`，但第 2 步 `C4_bug_strip_css` 的能量仍略低于 `C1_polish_top`（需补充长 SPA 多步组合语料或启用 `lambda_peak > 0`）。

   ![V2.5 多步闭环推演与 MPC 规划实测](docs/three_arm_ablation/v2_vs_v25_rollout_mpc_card.png)

---

### 阶段 5：工程闭环集成、V2.6b 改进与 Phase 3（`PUCT-MCTS` + `Omni-H-JEPA`）原型

- **Phase 1（`48e378a`）— 关键缺陷修复与 TS 插件闭环**：
  - 修复 [spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) 中 `topo[23]` 互斥门控并添加换行对齐 `<style>` 切片前缀（0 重训条件下使 29 KB 控制台 `C4` 能量由 `-0.0279` 升至 `+0.0028`，修正 `card->top` 与 `card->C4` 的相对排序；`lambda_peak <= 0.004` 保持 `109/109`，`>=0.005` 回落至 `108/109`）；
  - [jepa_patch_guard.py](scripts/jepa_patch_guard.py) 使 `V3` 与 `FrozenCodeEncoder` 共享底层 `9` 层冻结 `UniXcoder`，**减少显存占用 `504.1 MiB`**（`921.8 -> 417.7 MiB`）；
  - [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 支持 `write_file` 全量写自动 Unified Diff、`/imagine-visual` 透传 `defect_prompt` 与 `lambda_peak`，并默认按 `V2.6b -> V2.5 -> V2 -> V1` 优先级挂载权重；
  - [packages/dsh-jepa-plugin/](packages/dsh-jepa-plugin/) 新增 [visual_loop.ts](packages/dsh-jepa-plugin/src/visual_loop.ts)，实现 **Tier-0（`base_png` 懒缓存）→ Tier-1（`/imagine-visual` 写前门控）→ Tier-2（按需 `/guard-visual` 核验）→ Tier-3（原子文件回滚）** 闭环（`5/5` TS 测试通过）。
- **Phase 2（`791b9b6`）— `Spatial-Hunk True-JEPA V2.6 / V2.6b`**：详见上文 **§1.19 六版本统一评测**；新增 [build_spatial_v26_corpus.py](scripts/build_spatial_v26_corpus.py) 与 [train_spatial_v26.py](scripts/train_spatial_v26.py)。
- **Phase 3（`b96aafc`）— 持久化 `PUCT-MCTS` 与三模态统一 `Omni-H-JEPA` 原型**：
  - [puct_mcts.py](packages/world-model/src/jepa_world_model/puct_mcts.py)：实现支持跨轮回溯、JEPA 先验 PUCT 与 `cross_world.admit_cross_probe()` 突变检出准入的持久化搜索树。在 20 题误导性测试用例基准上：`depth1_greedy` `0/20 (0.0%)`，`uniform_mcts` 与 `jepa_puct_mcts` 均为 `20/20 (100.0%)`（平均验证 `3.50` vs `3.55` 次，`jepa_puct_mcts` 额外剪枝 `19` 个低分分支）。
  - [omni_h_jepa.py](packages/world-model/src/jepa_world_model/omni_h_jepa.py) & [train_omni_h_jepa_proto.py](scripts/train_omni_h_jepa_proto.py)（日志：[last_phase3_omni_puct.json](data/last_phase3_omni_puct.json)）：统一融合 `Code (768)` + `Terminal (384)` + `Visual (512)` 至 `d_model=512`（`9.93M` 参数、峰值显存仅 **`238.5 MiB`**、训练 `28.3s`、`r_eff=13.88`）。未见 OOD `(Code+Visual)` 快预测 cos **`0.9316`** / TD AUC **`0.9809`**；缺失 Code 模态（仅 Visual）cos **`0.8895`** / TD AUC **`0.9736`**；慢尺度 `H=2` 宏观 cos **`0.9431`**。
  - **局限性说明**：受限于本地尚无同一步 Docker `(Code+Terminal+Visual)` 三模态对齐轨迹，本原型采用交替多模态训练；裸 `BGE-384` 提交语义（未接入 `a_num` 结构特征与真实执行输出）在 Terminal 子任务上的 TD AUC 仅 **`0.5094`**，表明需要接入真实执行轨迹与结构遥测特征。

---

## 三、核心代码、报告与复现方式

### 关键源码目录
- **世界模型核心（Python）**：[`packages/world-model/src/jepa_world_model/`](packages/world-model/src/jepa_world_model/)
  - `true_jepa.py`（V1 纯自监督闭环推演）、`spatial_true_jepa.py`（V2 `7×7` 空间 + `12-Hunk` 零截断）
  - `omni_code_jepa.py`（5-Head 多域代码/基建）、`visual_ui_jepa.py`（CLIP + 16 维像素几何遥测）
  - `torch_terminal_jepa.py`（终端动作 P2 + FP32 `SIGReg`）、`encoder.py` / `predictor.py` / `cost.py` / `surprise.py`
- **训练与评测脚本**：[`scripts/`](scripts/)
  - `build_spatial_true_jepa_corpus.py` / `train_spatial_true_jepa_v2.py`
  - `eval_4arm_unified_benchmark.py` / `eval_3arm_controlled_ablation.py`
  - `rtx4060_jepa_guard_server.py`（本地统一 GPU 推理服务，含 `/guard-diff`、`/guard-diff-v27c`、`/guard-diff-v28`、`/guard-diff-v29`、`/world-v3/predict`、`/world-v3/plan`、`/guard-visual`、`/imagine-visual`、`/plan-visual`）
- **DeepSeek Harness TS 插件**：[`packages/dsh-jepa-plugin/`](packages/dsh-jepa-plugin/)
- **完整实验报告 & PDF**：[`docs/`](docs/)（含 [终版实证报告 PDF](docs/Code-JEPA-RTX4060-终版实证研究报告.pdf) 与全部原始日志 [`data/last_*.json`](data/)）

### 运行单元测试与本地服务

```powershell
# 1. Python 世界模型全量单元测试（当前 100 项全部通过；TS 插件 7/7 全部通过；共 29 个训练权重）
$env:PYTHONPATH = ".\packages\world-model\src"
.\.venv-torch\Scripts\python.exe -m unittest discover -s packages\world-model\tests -v

# 2. TypeScript Cordis 插件测试（Node 24 原生执行，7/7 通过）
node --test packages\dsh-jepa-plugin\tests\plugin.test.ts

# 3. 启动 RTX 4060 本地统一世界模型 HTTP 守护服务（127.0.0.1:8765）
.\.venv-torch\Scripts\python.exe scripts\rtx4060_jepa_guard_server.py
```

> **说明**：仓库已包含全部 **29 份自研训练好的 JEPA 模型权重**（**26 份** `data/*.pt` 与 **3 份** `data/code_jepa_v*.npz`，单文件均 `< 95 MiB`）、全部核心源码、评测脚本、实验日志（`data/last_*.json` / `docs/v27/*.json` / `docs/v28/*.json` / `docs/v29/*.json` / `*.jsonl`）、PDF 研究报告及全部测试对比截图；仅排除 `.env` 密钥、`vendor/` 第三方环境及 `577 MB` 公开预训练底座 `openai/clip-vit-base-patch32` 缓存。

本仓库仅供学习研究，未经作者许可不得复制、商用或用于参赛。
