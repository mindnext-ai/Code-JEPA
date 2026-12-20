# Code-JEPA / Omni-JEPA / Spatial-Hunk True-JEPA 研究总库
### Research Archive: From Sub-Flagship Reviewer & V1–V8 Harness to 100% Self-Supervised Spatial-Hunk True-JEPA V2

**[中文完整版 (以下正文)](#一最新研究进展与统一零泄漏实测总览最新在前) | [English Full Version (README_EN.md)](README_EN.md)**

> **硬件平台 / Hardware**：单张 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** + Python 3.12 (`PyTorch 2.14.1+cu126`) + TypeScript (`Node 24`)  
> **研究原则 / Principles**：零隐藏测试泄漏、零标签捷径、训练集与 OOD 测试集严格 `0%` 重叠（Zero leakage, zero shortcuts, strict `0%` train/test overlap）；**所有成功、失败、证伪假设与阶段性盲区均如实记录（All wins, failures, refuted hypotheses, and blind spots reported honestly）。**

---

## 一、最新研究进展与统一零泄漏实测总览（最新在前）

> **排版约定**：最新研究成果始终放在本节**最开头**，后续新增内容一律插入最前面，较早版本依次向后排列；下方 **第二部分（阶段 0–5）** 保持完整历史档案不动。

### 1.1（最新）V2.9b 三重严苛审计（CDP 垂直裁切修复 + 5 折 LOBFO + 746 项开源单测回放）

针对 V2.9 诚实指出的两处盲区与“同 Bug 模板族”质疑，完成三重加固与严苛验证（[eval_v29b_lobfo.py](scripts/eval_v29b_lobfo.py) · [v29b_lobfo_audit.json](docs/v29/v29b_lobfo_audit.json)）：
1. **Edge CDP 元素级垂直裁切修复（`fix_verified: true`）**：在 [v27_cdp_probe.mjs](scripts/v27_cdp_probe.mjs) 新增 `clipped_element_count` 并并入 `overflow_clipped`；实测干净卡片 `0` 裁切、`.card { max-height:22px; overflow:hidden }` 精准检出 `clipped_element_count=1 / overflow_clipped=true`。
2. **5 折 Leave-One-Bug-Family-Out（`0%` 应用重叠 且 `0%` Bug 模板族重叠！）**：每折同时留出 `4` 个未见 OOD 应用与**整类未见 Bug 族**，均从 `code_jepa_v27c.pt` 重新微调：

| 留出的整类未见 Bug 族（`0%` 见于训练） | `static_rule` AUC | `V2.7c` AUC | **`V2.9b LOBFO` AUC** | Clean 均值风险 | Unseen Bug 均值风险 | 风险间隔 |
|---|---:|---:|---:|---:|---:|---:|
| **`bug_fe_drop_click_listener` (`CF-1`)** | `0.9000` | `0.3125` | **`1.0000`** | `0.0104` | **`0.9956`** | **`+0.9852`** |
| **`bug_fe_empty_handler` (`CF-1`)** | `0.4000` | `0.4500` | **`1.0000`** | `0.0108` | **`0.9989`** | **`+0.9881`** |
| **`bug_fe_wrong_dom_id` (DOM 失配)** | `0.4000` | `0.2375` | **`1.0000`** | `0.0121` | **`0.5976`** | **`+0.5855`** |
| **`bug_be_api_key_rename` (`CF-3`)** | `0.4000` | `0.4375` | **`0.9875`** | `0.0082` | **`0.7304`** | **`+0.7222`** |
| **`bug_be_silent_except_pass` (吞异常)** | `0.9000` | `0.1125` | **`0.9500`** | `0.0013` | `0.0122`（**绝对值偏低!**） | `+0.0109` |
| **5 折均值** | **`0.6000`** | **`0.3100`** | **`0.9875`（`+0.6775`）** | — | — | — |

3. **真实开源仓零 Docker `unittest` 回放**：`more-itertools/more-itertools` 实跑 **`Ran 746 tests in 11.042s — OK`（`returncode=0`）**。
- **诚实收获**：`V2.9` 在 `4/5` 个**完全未见 Bug 族**上同时给出高 AUC（`0.9875–1.0000`）与大幅风险间隔（`+0.5855 ~ +0.9881`）；而 `bug_be_silent_except_pass` 虽排序 `AUC=0.9500`，绝对风险却仅 `0.0122`——**再次从实证角度证明：神经 JEPA 排序必须与外层正交 L1 `silent_except` 硬门控配合使用！**

### 1.2 Code-JEPA V2.9 首次激活 `dom_branch`（全栈真执行三联轨迹 + 防遗忘回放）

使用 **零 Docker、零 Playwright** 采集的 **12 个 Python/SQLite + 多行 HTML/JS 全栈微应用 × 13 真实变更 = `156` 条真实执行轨迹**（`8` 应用训练 `104` 条 / `4` 严格未见 OOD 应用测试 `52` 条，`train_fail_rate == ood_fail_rate == 0.6154`），首次真正训练并激活了此前一直空转的 **`dom_branch`**（`dom_branch_weight_l1_delta = 89.29`，峰值显存 `622.6 MiB`，同步回放 `29,380` 条真实 GitHub 提交防遗忘）：

| 评估维度 | `static_rule` | `l1_gate_only` | `V2.7c`（未训 `dom`） | **`V2.9`（执行前 `code+dom_0`）** | 备注 / 诚实边界 |
|---|---:|---:|---:|---:|---|
| **4 个未见全栈应用（52 条真执行 AUC）** | `0.6500` | `0.6250` | `0.2719`（含未训 `dom`: `0.2984`） | **`1.0000`（`+L1: 1.0000`）** | 零偷看 `dom_1`；8 类真失败均值 `>=0.9985`，4 类干净编辑 `<=0.0265` |
| **DOM 潜空间转移 cos (`ẑ_1` vs `dom_1`)** | — | — | `0.8749` | **`0.9894`（`+0.1145`）** | 验证 `dom_branch` 学到了真实运行态演化 |
| **11 仓外部封存保持（无 DOM, 250 对）** | `0.6160` | `0.5522` | `0.8960` (AUC `0.8783`) | **`0.8920` (AUC `0.8860`, `+0.0077`)** | **无灾难性遗忘**，AUC 略高于 `V2.7c` |
| **M1 `CF-120` 保持（纯神经 / +L1）** | `0.7708` | `0.8333` | `0.6833 / 0.9333` | `0.6583 /` **`0.9000`** | 保持稳健 |
| **M4-C2 短回归保持（纯神经 / +L1）** | `0.6250` | `0.7083` | **`0.7500 / 0.7917`** | `0.5833 / 0.6042`（诚实轻跌） | 默认短单文件门控仍用 `V2.7c + L1` |

- **重要诚实声明**：虽然 `4` 个测试应用与训练集 **0% 应用重叠**，但两批应用共用了同一组 `13` 类突变模板（不同应用名、配色、字段名与初值），且 `bug_fe_css_clip_overflow` 因现有 CDP 探针仅检水平溢出而标为 `pass`（`V2.9` 忠实输出 `0.0004`）。因此 **`1.0000` 是 `dom_branch` 可训练、可对齐且不破坏外部 11 仓泛化的概念验证**，不等同于对未见 Bug 模板族的 `100%` 泛化（下一步需做 **Leave-One-Bug-Family-Out** 与真实开源全栈 PR 回放）。
- 脚本与报告：[build_v29_exec_fullstack_corpus.py](scripts/build_v29_exec_fullstack_corpus.py) · [train_v29_dom_aligned.py](scripts/train_v29_dom_aligned.py) · [corpus_summary.json](docs/v29/corpus_summary.json) · [v29_dom_aligned_report.json](docs/v29/v29_dom_aligned_report.json) · 权重 [code_jepa_v29_dom.pt](data/code_jepa_v29_dom.pt)（`59.72 MiB`）。

### 1.3 双专家自动路由生产接线（`POST /guard-diff-v28`）与三套件 Pareto 占优实测

基于 V2.8b 5 点 Pareto 曲线，在 [v27_world_model.py](packages/world-model/src/jepa_world_model/v27_world_model.py) 新增 `classify_diff_route()` 并接入 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 的 **`POST /guard-diff-v28`**（支持单 Diff 与多候选排序，`/health` 暴露路由状态）：
- **路由规则**：短单文件（`n_files <= 1` 且 `len <= 1600`）→ **`V2.7c`**（`diff[:1600]`）；多文件或长 Diff（`n_files > 1` 或 `len > 1600`）→ **`V2.8b (multihunk_6)`**；外层统一叠加 **正交 L1 硬门控**。

| 零重叠基准套件 | `V2.7c` 单专家 | `V2.8b` 单专家 | **`双专家路由（纯神经）`** | **`双专家路由 + 正交 L1`** | 路由分布 (`V2.8b / 总条数`) |
|---|---:|---:|---:|---:|---:|
| **11 仓外部封存（250 对）**（Acc / AUC） | **`0.8960`** `/ 0.8783` | `0.8800 / 0.9279` | `0.8880 /` **`0.9335`（新高）** | `0.8880 / 0.9265` | `436 / 500` |
| **M4-C2 短函数隐性回归（24 对）** | **`0.7500`** `/ 0.5799` | `0.5000 / 0.4688` | **`0.7500`** `/ 0.5799`（零损保留） | **`0.7917 / 0.7005`** | `0 / 48` |
| **M1 `CF-120` 反事实（120 对）** | `0.6833 / 0.5432` | **`0.8083 / 0.6832`** | `0.7083 / 0.5433` | **`0.9583`（`115/120` 新高）** `/ 0.6811` | `80 / 240` |
| **三套件宏平均准确率** | `0.7764` | `0.7294` | **`0.7821`（双专家胜）** | **`0.8793`（`+10.3pp` vs 单 V2.7c）** | — |

- 原始数据与复现脚本：[dual_expert_router_report.json](docs/v28/dual_expert_router_report.json) · [eval_v28_dual_expert_router.py](scripts/eval_v28_dual_expert_router.py)（全量验证：Python **`93/93 PASS`**、TS **`5/5 PASS`**）。

### 1.4 Code-JEPA V2.8b 平衡采样比例扫描（5 点 Pareto 曲线与双专家路由依据）

固定种子 `42`、同一份无截断多 Hunk 嵌入与全部 `0%` 重叠基准，仅扫描新广覆盖全栈/FE/BE 批占比 `p_new`（`0.08 / 0.12 / 0.18`，对比 `V2.7c 0.00` 与 `V2.8 0.40`）：

| `p_new` (约过采样倍数) | 11 仓全量 Acc / AUC | 11 仓多文件 AUC | 11 仓长 `>1600c` AUC | `more-itertools` | `M1 CF-120` (纯神经 / +L1) | `M4-C2` 短回归 (纯神经 / +L1) | `kNN OOD` | `r_eff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00` (`V2.7c`)** | **`0.8920`** `/ 0.8996` | `0.9310` | `0.9283` | **`0.8750`** | `0.6833 /` **`0.9333`** | **`0.7500 / 0.7917`** | `0.8937` | `17.31` |
| **`0.08` (`V2.8b` 选中, `2.9×`)** | `0.8800 / 0.9279` | `0.9515` | **`0.9497`（新高）** | **`0.7917`** | **`0.8083`** `/ 0.8917` | `0.5000 / 0.5417` | **`0.9030`** | **`18.20`** |
| `0.12` (`4.5×`) | `0.8760 / 0.9297` | `0.9525` | `0.9483` | `0.7500` | **`0.8167`（新高）** `/ 0.8750` | `0.3333 / 0.4375` | **`0.9033`** | **`18.23`** |
| `0.18` (`7.2×`) | `0.8560 / 0.9264` | `0.9503` | `0.9465` | `0.6667` | `0.8083 / 0.8250` | `0.4167 / 0.5000` | `0.9021` | `18.11` |
| `0.40` (`V2.8`, `22×`) | **`0.8960 / 0.9334`** | **`0.9534`** | `0.9429` | `0.6667` | `0.7833 / 0.8333` | `0.3750 / 0.5625` | `0.9003` | `18.01` |

- 原始数据与脚本：[v28b_balanced_sweep.json](docs/v28/v28b_balanced_sweep.json) · [train_v28b_balanced.py](scripts/train_v28b_balanced.py) · 权重 [code_jepa_v28b.pt](data/code_jepa_v28b.pt)（`p_new=0.08`，Pareto 综合 `0.7982`）。
- **诚实科学结论**：降至 `2.9×` 过采样后，`more-itertools` 回升 **`+12.5pp`**（`0.6667→0.7917`）、`11` 仓 `>1600c` AUC 创 **`0.9497` 新高**、`kNN OOD` 创 **`0.9030`**、`r_eff` 创 **`18.20`**、`M1 CF-120` 纯神经飙升至 **`0.8083`（`p=0.12` 达 `0.8167`，超规则 `+4.6pp`）**；但 `M4-C2` 仍停留在 **`0.5000`**（未恢复至 `V2.7c` 的 `0.7500`），证实差距不仅来自过采样，也来自**单文件短补丁 vs 多 Hunk 长 PR 的编码/分布差异**。因此最务实的工程路由是：**短单文件（`<=1600c` 且单文件）走 `V2.7c + 正交 L1`，多文件/长 Diff 走 `V2.8b (multihunk_6)`**。

### 1.5 Code-JEPA V2.8 广覆盖全栈开源仓扩容（12 训练 + 11 封存）与无截断多 Hunk 评测

从前端扩展至**全栈、Python ORM/Auth、TS/Node/Go/Rust 后端**，以 **34.7s** 批量拉取 **23/23** 个热门开源仓（与全部 30 个既有排除仓 **`0%` 重叠**，11 个封存仓 SHA 已登记 [sealed_manifest.json](docs/v27/sealed_manifest.json)）：
- **12 个广覆盖训练仓**（`446` 对 / `892` 条，`80.9%` 多文件、`73.8%` `>1600c`）：`simonw/datasette`、`trpc/trpc`、`louislam/uptime-kuma`、`preactjs/preact`、`tanstack/table`、`sveltejs/svelte`、`sqlalchemy/sqlalchemy`、`jpadilla/pyjwt`、`marshmallow-code/marshmallow`、`fastify/fastify`、`drizzle-team/drizzle-orm`、`go-chi/chi`。
- **11 个零重叠外部封存盲测仓**（`250` 对，`79.6%` 多文件、`76.4%` `>1600c`）：`alpinejs/alpine`、`floating-ui/floating-ui`、`radix-ui/primitives`、`markedjs/marked`、`usememos/memos`、`litestar-org/litestar`、`fabian-hiller/valibot`、`tokio-rs/axum`、`simonw/sqlite-utils`、`tiangolo/typer`、`more-itertools/more-itertools`。

| 评估维度（`0%` 封存重叠） | `static_rule` | `v27c (trunc=1600)` | `v27c (multihunk)` | **`v28 (multihunk)`** | **`v28 + 正交 L1`** | 原始日志 |
|---|---:|---:|---:|---:|---:|---|
| **11 仓封存 · 全量 250 对**（Acc / AUC） | `0.6160 / 0.6163` | `0.8960 / 0.8783` | `0.8920 / 0.8996` | **`0.8960 / 0.9334`（`+0.0551`）** | `0.8960 / 0.9280` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 仓封存 · 多文件 199 对**（Acc / AUC） | `0.6407 / 0.6410` | `0.9146 / 0.9101` | `0.9146 / 0.9310` | **`0.9296 / 0.9534`（新高）** | `0.9296 / 0.9483` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **11 仓封存 · 长 Diff `>1600c` 191 对** | `0.6361 / 0.6365` | `0.8901 / 0.9072` | `0.8901 / 0.9283` | **`0.9162 / 0.9429`（`+2.61pp`）** | `0.9162 / 0.9386` | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M1 `CF-120` 零样本**（纯神经 / +L1） | `0.7708` | `0.6833 /` **`0.9333`** | — | **`0.7833`（纯神经首破规则）** `/ 0.8333` | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **M4-C2 · 24 对短函数隐性回归** | `0.6250` | **`0.7500 / 0.7917`** | — | **`0.3750 / 0.5625`（诚实回退！）** | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |
| **表征与 OOD**（Visual / Term / `kNN OOD` / `r_eff`） | — | `1.00 / 0.7942 / 0.8937 / 17.31` | — | **`1.00 / 0.7964 / 0.9003 / 18.01`（全创新高）** | — | [v28_broad_eval_report.json](docs/v28/v28_broad_eval_report.json) |

- **11 仓逐仓亮点（`v28_mh`）**：`alpinejs/alpine` **`1.0000` (`AUC 1.0000`)** · `usememos/memos` **`1.0000` (`AUC 1.0000`)** · `markedjs/marked` **`0.9615` (`AUC 0.9926`)** · `simonw/sqlite-utils` **`0.9643` (`AUC 0.9707`)** · `radix-ui/primitives` **`0.9565` (`AUC 0.9716`)** · `floating-ui` **`0.9167` (`AUC 0.9045`)** · `tokio-rs/axum` **`0.9130` (`AUC 0.9811`)**。
- **诚实回退与精确根因**：因将 `892` 条长多文件样本按 **`40%` 批占比（约 `22×` 过采样）** 混训，`V2.8` 在多文件长 PR 上大幅突破（`AUC 0.9534`），却偏移了短单函数校准（`M4-C2: 0.7500 → 0.3750`、`more-itertools: 0.8750 → 0.6667`、旧 4 仓 `0.8233 → 0.8068`）。因此**生产默认短补丁门控继续保留 `V2.7c + 正交 L1`**，`V2.8` 作为**多文件/长 Diff 专家模型**独立保留（后续可通过 `V2.8b` 降至 `10%` 比例或扩充自然提交量消除过采样）。采集清单：[harvest_manifest.json](docs/v28/harvest_manifest.json)。

### 1.6 M4-D 外部封存多文件真实仓库盲测 & 生产服务接线（`V2.7c` 纯净核 + 正交 L1 硬门控）

将 M3c/M4-C 胜出的 **“纯净神经核（`UniXcoder + topo_24`，零 `contract_12` 污染）+ 外层正交 L1 确定性硬门控”** 正式接入 [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py)（新增 `POST /guard-diff-v27c` 与 `/health` 遥测），并在 **4 个全新零重叠外部封存 GitHub 仓库**（`alpinejs/alpine`、`simonw/sqlite-utils`、`more-itertools/more-itertools`、`tiangolo/typer`，SHA 已登记 [sealed_manifest.json](docs/v27/sealed_manifest.json)）上完成互补性验证：

| 盲测基准 | 规模 / 零重叠保证 | `static_rule` | `l1_gate_only` | `v27b_clean` | **`v27c_clean`** | **`v27c + 正交 L1`** | 原始日志 |
|---|---|---:|---:|---:|---:|---:|---|
| **M4-D1 · 外部封存真实仓库** | `67` 对真实提交（`52` 对多文件，`0%` 重叠全部 30 个既有仓） | `0.6045` (AUC `0.6055`) | `0.5522` | `0.8955` (AUC `0.8989`) | **`0.9403`（`63/67`, `+33.6pp` vs 规则，AUC `0.8969`）** | **`0.9254`（`62/67`, AUC `0.8901`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M4-C2 · 24 对隐性回归** | 语法合法、零截断、`0%` M1/训练重叠 | `0.6250` | `0.7083` | `0.7083` | `0.7500` (`destructive=0.00`) | **`0.7917`（`destructive→0.83`, `sig_break→1.00`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |
| **M1 · `CF-120` 反事实诊断** | `120` 对锁定盲测（`0%` 训练泄漏） | `0.7708` | `0.8333` | `0.5542` | `0.6833` | **`0.9333`（`CF-1/2/3/6` 全 `1.00`, `CF-4=0.85`, `CF-5=0.75`）** | [m4d_sealed_external_report.json](docs/v27/m4d_sealed_external_report.json) |

- **外部封存逐仓 `v27c_clean` PairAcc**：`alpinejs/alpine` **`1.0000`** (`17/17`, AUC `0.9896`) · `simonw/sqlite-utils` **`0.9600`** (`24/25`, AUC `0.9328`) · `more-itertools` **`0.8696`** (`20/23`, AUC `0.8355`) · `tiangolo/typer` **`1.0000`** (`2/2`, AUC `1.0000`)。
- **诚实互补结论**：`l1_gate_only` 在规则化合成 `CF-120` 上很高（`0.8333`），但在真实混乱的外部多文件提交（`M4-D1`）上仅 **`0.5522`**，而纯净神经 `v27c_clean` 高达 **`0.9403`（`+38.8pp`）**；两者外层正交组合同时补齐了 `destructive_op` 盲区与真实代码泛化（仅 1 条正常 `sqlite-utils` 提交误触发 L1 旗标）。

### 1.7 Code-JEPA V2.7c 三路真实模态联合训练与 M4-C 隐性回归补丁盲测（M3c + M4-C）

针对 M3b 定位出的“未训练 `code_branch` / `contract_12` 噪声”根因，**M3c (`CodeJEPAV27c`, `10.20M`, `592.2 MiB` VRAM, `0%` M1 泄漏)** 直接接入本地 `37,141` 条真实 GitHub/Infra 提交（`29,380` 训练 / **`7,761` 严格未见 4 仓 OOD：`werkzeug/serde/gin/zod`**）联合训练 `code_event_head` + `visual_event_head` + `terminal_event_head`，并在无截断 **M4-C** 上实测：

| 实验组 / 基准 | 对比对象与规模 | 关键实测指标 | 诚实结论 | 原始日志 |
|---|---|---|---|---|
| **M3c · 三路真实训练** | `CodeJEPAV27c` vs `v27c_no_contract`（均 `0%` M1 泄漏，严格兼容旧 `v27/v27b`） | Visual OOD AUC **`1.0000`** · Terminal OOD AUC **`0.7942`** · **未见 4 仓真实提交 OOD AUC `0.8175` / PairAcc `0.8190`**（`no_contract`: **`0.8233 / 0.8223`**）· **`kNN OOD AUROC 0.8937`**（新高）· **`r_eff 17.31`**（新高） | ✅ M1 `CF-120`（`code` 头）由 M3b 未训练噪声时的 `-0.2500` **反转为 `+0.0583`（`0.5917→0.6500`：`CF-1=1.00`, `CF-2=1.00`, `CF-3=0.25`, `CF-6=0.95`）**；`CF-4` 跌至 `0.00` | [m3c_code_contract_summary.json](docs/v27/m3c_code_contract_summary.json) |
| **M4-C2 · 24 对隐性回归盲测** | 语法合法、零截断、`0%` M1/训练重叠（12 Python + 12 HTML） | `persistence 0.5000` · `static_rule 0.6250` · `v27b 0.7083` · **`v27c_zero_ct` `0.7500`（`+12.5pp` vs 规则，4 类满分：`event_dropped`/`silent_except`/`silent_fallback`/`style_strip` 全 `1.00`）** · `v27c_real_ct 0.5833` | 🔍 **关键架构定论**：稀疏启发式 `contract_12`（如 `event_dropped` 仅 `0.04%` 非零、`destructive_op` `0.19%`）塞入神经 `act_enc` 会过拟合后端提交方向噪声（`-0.1667`）；应保持神经核纯净（`UniXcoder+topo_24`），把稀缺硬约束放外层正交 L1 门控。`destructive_op=0.00` 为诚实盲区 | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |
| **M4-C1 · Live 8 题紧凑补丁** | `DeepSeek-V4.1-Flash`（4 Python + 4 HTML/CDP，`11,721` Tokens） | **`finish_reason=stop`: `16/16 (100%)`** · `A=8/8` · `A2_rule=8/8` · `D_v27c=8/8` · `oracle@2=8/8` | ✅ 零截断验证；紧凑单函数编辑已达 `Flash` 饱和区，真实区分度体现在 `M4-C2` 与多文件长程仓库任务 | [m4c_real_patch_report.json](docs/v27/m4c_real_patch_report.json) |

### 1.8 Code-JEPA V2.7 预注册审计、可分解五分支世界模型与同预算盲测（M0–M4 + M3b + M4-B Live 10）

基于预注册协议 [preregistration.yaml](docs/v27/preregistration.yaml)（`commit 831642c`，实验前锁定种子 `[42, 137, 2026]` 与证伪红线）和封存清单 [sealed_manifest.json](docs/v27/sealed_manifest.json)，我们以 **100% 零泄漏与证伪优先** 原则完成了 V2.7 全链路实验：

| 里程碑 | 核心内容与实验规模 | 关键实测指标 | 预注册门禁 / 诚实结论 | 原始日志 |
|---|---|---|---|---|
| **M0** | 预注册协议与封存边界锁定 | 3 种子 / Bootstrap CI / McNemar / 证伪红线先于实验提交 | ✅ 已锁定基线 `v2.6b-baseline (b841b05)` | [preregistration.yaml](docs/v27/preregistration.yaml) · [sealed_manifest.json](docs/v27/sealed_manifest.json) |
| **M1** | **120 对反事实诊断**（`80` 条可执行 Python + `14` 对真实 Edge CDP UI / `42` PNG，零 Playwright） | `persistence 0.5000` · `static_rule` **`0.7708`** · `code_v1 0.6083` · `code_v3_1tok 0.4667` (`CF-3=0.00`) · `spatial_v26b_ui 0.5714` (`CF-4/5=1.00`, `CF-1=0.00`, `diff_cos=0.0075`, `ρ=0.3294`) · `omni_proto 0.5083` | ⚠️ **3 条证伪红线触发**：现有单模型在“视觉不变、语义改变”（`CF-1`）与跨文件签名断裂（`CF-3`）上仍弱于静态规则 | [m1_counterfactual_diagnostic.json](docs/v27/m1_counterfactual_diagnostic.json) |
| **M2** | **`H=1/2/4/8` 闭环漂移与不确定性校准**（`220` 条未见 OOD `H=8` 轨迹） | `V2` 误差 `0.2055→0.4122 (2.005×)` · `V2.5` `0.2096→0.3107 (1.482×)` · **`V2.6b` 全部 4 步长 Bug AUC 第一**（`H1=0.8887, H2=0.7760, H4=0.7586, H8=0.6450`）；温度校准 ECE `0.2344→0.1508 (-35.7%)`，AURC `0.7107→0.4304 (-39.4%)` | ⚠️ **未通过 0.60 门禁**（`combined OOD AUROC=0.5535`, `epi=0.5822 < 0.60`） | [m2_long_horizon_calibration.json](docs/v27/m2_long_horizon_calibration.json) |
| **M3** | **可分解五分支 `CodeJEPAV27`**（`9.01M`, `592.3 MiB` VRAM, **`0%` M1 泄漏**）+ `kNN+Mahalanobis` OOD 检测 | `full_v27`: Visual OOD AUC `1.0000` · Terminal OOD AUC **`0.7917`**（vs 裸 BGE `0.5094`）· **`kNN+Maha OOD AUROC 0.8912`**（击穿 `0.60` 红线！）· `r_eff=16.36`；去 `L_delta` 秩跌至 `12.64`；去 `SIGReg` 秩坍缩至 **`2.06`**、**OOD AUROC 崩至 `0.4438`** | ⚠️ `terminal_only` 在 `CF-120` 零样本达 `0.7792` (`CF-6=1.00`)，但共享单 `event_head` 的 `full_v27` 跌至 `0.5042` (`CF-6=0.00`，负迁移) | [m3_decomposable_v27_ablation.json](docs/v27/m3_decomposable_v27_ablation.json) |
| **M3b** | **解耦双模态事件头 `CodeJEPAV27b`**（`9.81M`, `603.4 MiB` VRAM, **`0%` M1 泄漏**） | 相对 `shared_head`: Visual AUC **`1.0000`** · Terminal AUC `0.7917→` **`0.7943`** · `kNN OOD` `0.8912→` **`0.8915`** · `r_eff` `16.36→` **`16.51`**；`CF-2` `0.60→` **`1.00`**、`CF-6` `0.00→0.50`（去 `contract` 升至 `0.85`） | 🔍 **关键根因定位**：`v27b_no_contract` 与 `v27b` 的 Visual/Terminal/kNN 指标**逐位完全相同**——因缓存训练集中 `contract_12=0` 且 `code/dom=None`，零样本测试强行喂入未训练输入列注入了随机权重噪声（`CF-120`: `0.5542→0.3042`, **`-0.2500`**） | [m3b_modality_heads_summary.json](docs/v27/m3b_modality_heads_summary.json) |
| **M4-A** | **同预算严格盲测消融 A–E**（`55` 未见 OOD 任务 × `3` 种子 = **`165` 配对试次**，预算 `2` 次渲染，`E=3`） | **`A` 盲选 `64.8%`** · `A+` 规则 `93.9%` · **`B (V2.6b)` `100.0%`**（首试 Top-1 **`100.0%`** vs 规则 `78.2%` vs 盲选 `30.9%`；`B vs A+ p=0.00195`）· `C` 纯 PUCT `59.4%` · **`D (JEPA+PUCT)` `97.6%`**（平均仅 **`1.02` 次渲染，减半**；`D vs A/C p<1e-6`, `D vs E p=0.000402`, `D vs A+ p=0.1796`）· `E (1.5×)` `87.9%` | ✅ 同步修复 `PersistentPUCTSearcher.search()` 未验证子节点死循环 Bug；Layer A 在同预算下显著优于 A / C / E | [m4_agent_ablation_report.json](docs/v27/m4_agent_ablation_report.json) |
| **M4-B** | **Live `DeepSeek-V4.1-Flash` 端到端基准**（初测 `3` 题试点 `A=3/3, D=3/3`；扩展 **`10` 题** = `5` 多约束 Python/SQLite + `5` 交互 HTML/Edge CDP，`20` 次 API 调用，`71,106` Tokens，`0` 超时） | `mean_pass@1 = 0.70` · **`A` 单次盲选 `7/10`**（Py `5/5`, HTML `2/5`）· `A2` 静态规则 Bo2 **`9/10`**（Py `5/5`, HTML `4/5`）· `D` (`V2.7b+结构+CDP` Bo2) **`9/10`**（Py `5/5`, HTML `4/5`，**命中 `100%` Oracle `9/10`**） | ⚠️ **诚实边界与 M5 暂缓**：HTML 失败全部源自 `finish_reason=length`（含 `UI_MODAL_FORM` 双双撞到 `4500` 上限）；`V2.7b` 在“从空到全量文件”生成上的 `jepa_risk` 近饱和（Py `0.0032–0.0048`, UI `0.0000–0.0005`），本次 `+20pp` 来自完整性/结构/CDP 门控而非神经语义区分。**M5（7B LoRA 内部融合）继续保持门禁锁定。** | [m4b_live10_report.json](docs/v27/m4b_live10_report.json) |

![V2.7 M2 长程闭环误差与不确定性校准](docs/v27/m2_long_horizon_curve.png)

![V2.7 M3 可分解五分支世界模型消融报告卡](docs/v27/m3_v27_report_card.png)

![V2.7 M4 同预算盲测消融报告卡](docs/v27/m4_agent_ablation_card.png)

### 1.9 全 6 版本统一零泄漏评测（Arm 6 `V2.6b` 与 Phase 1–3 进展）

新增 **Arm 6（`Spatial-Hunk True-JEPA V2.6b`：`Top-k/Max` 池化 + `step_emb` + Pushforward + Raw/Centered 混合 `SIGReg` + `20×27.9 KB` 长 SPA 零重叠扩容语料）**：

![全 6 版本统一零泄漏对比基准](docs/three_arm_ablation/six_arm_unified_report_card.png)

| 版本 | 18 场未见 5-Way | GH-168 AUC | SaaS-60 AUC | 均值 OOD AUC | 29KB C1↔C4 间隔 | 29KB H=2 (`λ=0`) | GH `k=2` AUC | SaaS `k=3` R@3 | `H=2` MPC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1 · 原版盲基线** | `~3.6/18` (`20.0%`) | `0.2841` | `0.2177` | `0.2509` | — | — | — | — | — |
| **Arm 2 · 类 JEPA** | `14/18` (`77.8%`) | `0.7919` | `0.9271` | `0.8595` | — | — | — | — | — |
| **Arm 3 · 全 JEPA V1** | `17/18` (`94.4%`) | `0.8435` | `0.9353` | `0.8894` | FAIL (`-0.0052`) | FAIL | — | — | — |
| **Arm 4 · 全 JEPA V2** | **`18/18` (`100.0%`)** | **`0.9630`** | `0.9387` | `0.9508` | `0.0339` | FAIL | `0.8541` | `73.61%` | `93/109` (贪心) |
| **Arm 5 · 全 JEPA V2.5** | **`18/18` (`100.0%`)** | `0.9542` | `0.9387` | `0.9465` | `0.0499` | PARTIAL* | `0.9586` | **`91.67%`** | **`109/109`** |
| **Arm 6 · 全 JEPA V2.6b** | **`18/18` (`100.0%`)** | `0.9552` | **`0.9537`** | **`0.9545`（新高）** | **`0.1112`（3.3×）** | **FULL PASS** | **`0.9594`（新高）** | **`91.67%`** (`AUC 1.0`) | **`125/125`** (`10.21 ms`) |

- 原始数据：[six_arm_unified_summary.json](docs/three_arm_ablation/six_arm_unified_summary.json) · [phase1_arm5b_v25fix_summary.json](docs/three_arm_ablation/phase1_arm5b_v25fix_summary.json) · [last_spatial_v26.json](data/last_spatial_v26.json) · [last_spatial_v26b.json](data/last_spatial_v26b.json)
- **同口径有效秩 `r_eff`（统一 160 状态实测，消除训练批口径差异）**：`V2` `5.59 / 4.20` → `V2.5` `6.30 / 4.97` → **`V2.6` `6.87 / 5.70`** → **`V2.6b` `6.63 / 5.14`**（`V2.6b` 训练批均值 `10.80` > `V2.5` `10.05`）。
- **诚实记录的消融与短板**：首轮 `V2.6`（`2×` 长 SPA 过采样 + 纯去中心化 `SIGReg`）虽在 SaaS 单步达 `0.9595`、SaaS `k=3` R@3 达 `95.83%`，但 GH-168 轻跌至 `0.9495 (10/11)`；`V2.6b` 恢复 `1×` 自然比例与混合 `SIGReg` 后重返 `18/18`（GH `11/11`），并在 29 KB 控制台原生 `lambda_peak=0.0` 下实现 **FULL PASS**（`C1_polish_card -> C1_polish_top: -0.2142`、`C1_polish_top -> C1_polish_card: -0.2060`，全面领先 `C4` 组合 `-0.1589 / -0.1526` 超 **`+0.053`**），但 GH-168 单步仍微低于 `V2`（`0.9552` vs `0.9630`）。

### 1.10 全 5 版本统一零泄漏评测（Arm 5 `V2.5` 与基准 D 多步推演 / 规划）

新增 **基准 D（严格未见多步闭环 Rollout：`443` 条 GitHub `H=2` + `72` 条 SaaS `H=3` + `109` 场 `H=2` 序列规划）**，将 5 个版本统一拉齐对比：

![全 5 版本统一零泄漏对比基准](docs/three_arm_ablation/five_arm_unified_report_card.png)

| 版本 | 18 场单步 5-Way | 均值 OOD AUC (A+B) | 29 KB 控制台耗时 | GH `k=2` 闭环 Cos / AUC | SaaS `k=3` 闭环 Cos / R@3 | `H=2` 规划 (109 场) |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 1 · 原版模型（Vanilla）** | `~3.6/18` (`20.0%`) | `0.2509` | `0.0 ms`（盲选） | — | — | 无（盲选） |
| **Arm 2 · 类 JEPA（Edge+Critic）** | `14/18` (`77.8%`) | H `0.8595` / O `0.8850` | `8,821.5 ms`（`233` 次渲染） | 需重渲染 | 需重渲染 | 需多倍渲染 |
| **Arm 3 · 全 JEPA V1（1×512+截断）** | `17/18` (`94.4%`) | `0.8894` | `60.0 ms`（`C4` 误判） | `0.7783` / —（45 条） | — | — |
| **Arm 4 · 全 JEPA V2（7×7+12Hunk）** | **`18/18` (`100.0%`)** | **`0.9508`**（单步最强） | **`98.4 ms`**（快 **`89.6×`**） | `0.7803` / `0.8541` | `0.8830` / `73.61%` | `109/109`（1步贪心 `93/109`） |
| **Arm 5 · 全 JEPA V2.5（Rollout+MPC）** | **`18/18` (`100.0%`)** | **`0.9465`**（GH R@1 `12.5%` / SaaS Cos `0.9585`） | **`113.2 ms`**（快 **`77.9×`**，0 渲染） | **`0.8012` / `0.9586`**（**`+0.1045`**） | **`0.9304` / `91.67%`**（**`+18.06%`**） | **`109/109` (`100.0%`)**（`9.32 ms/场`） |

- 原始数据：[five_arm_unified_summary.json](docs/three_arm_ablation/five_arm_unified_summary.json) | 复现脚本：[eval_5arm_unified_benchmark.py](scripts/eval_5arm_unified_benchmark.py)
- 客观分工：**V2** 保持单步 GitHub OOD AUC 最高（`0.9630`）；**V2.5** 以极小的单步 AUC 波动（`0.9542`，18/18 仍满贯）换来多步闭环预测质变与 `H=2` Beam-Search MPC 规划能力。

### 1.11 全 4 版本统一零泄漏同台实测（Arm 1–4 / 早期单步基准）

为彻底回答 **“原版模型 vs 类 JEPA vs 100% 纯自监督全 JEPA V1 vs 架构升级后的全 JEPA V2 到底有多大差距”**（*Vanilla vs JEPA-Like vs Full True-JEPA V1 vs Spatial-Hunk V2*），我们在 RTX 4060 上用**同一批训练集 0% 重叠 OOD 基准**进行了 4 版本同台对比（共 `18` 场 5-Way 候选决策 + `228` 条真实转换）：

- **基准 A (Benchmark A)**：`15` 个严格未见真实 GitHub 开源前端项目（`gabrielecirulli/2048`、`StartBootstrap/clean-blog`、`50projects50days` 末 12 个未见应用；精确对齐同一批 `168` 条 OOD 转移 / `11` 场 5-Way 决策）
- **基准 B (Benchmark B)**：`6` 个严格未见内联 `<style>` SaaS 仪表盘 SPA（`BioLab / AeroTrack / EnergyGrid / MedChart / RetailPOS / ShipRoute`；`60` 条 OOD 转移 / `6` 场 5-Way 决策）
- **基准 C (Benchmark C)**：全新未见过 `29 KB` `DeepSeek-V4.1-Flash` 生成的 AI GPU 集群监控控制台 `5` 候选实时决策（含 `10,430 B` 全量 `<style>` 删空退化补丁 `C4_bug_strip_css`）

![全 4 版本统一零泄漏对比基准](docs/three_arm_ablation/four_arm_unified_report_card.png)

| 版本 | 核心机制 / 监督方式 | 18 场未见 5-Way 总胜率 | 均值 OOD AUC（基准 A+B） | 下一帧预测 Cos（均值） | 需真实浏览器渲染次数 | 29 KB 控制台 5 候选耗时 |
|---|---|---:|---:|---:|---:|---:|
| **Arm 1 · 原版模型（Vanilla）** | 无世界模型，盲选 | `~3.6/18`（`20.0%`） | `0.2509` | — | `0 次` | `0.0 ms`（无法区分 Diff） |
| **Arm 2 · 类 JEPA（Edge+Critic）** | 真实无头浏览器渲染 + 监督 `VisualUIQualityHead` | `14/18`（`77.8%`） | Head `0.8595` / Oracle `0.8850` | Oracle `1.000` | **`233 次`** | `8,821.5 ms`（选中 `C1`，正确） |
| **Arm 3 · 全 JEPA V1（全局+截断）** | 100% 纯自监督（`17.0M`，`1×512` + `1800` 截断） | `17/18`（`94.4%`） | `0.8894` | `0.8362` | **`0 次`** | `60.0 ms`（误选 `C4`，**失手**） |
| **Arm 4 · 全 JEPA V2（7×7+12Hunk）** | 100% 纯自监督（`10.89M`，`7×7` 空间 + 零截断） | **`18/18`（`100.0%`）** | **`0.9508`** | **`0.8940`** | **`0 次`** | **`98.4 ms`**（选中 `C1`，快 **`89.6×`**） |

- 原始数据：[four_arm_unified_summary.json](docs/three_arm_ablation/four_arm_unified_summary.json) | 复现脚本：[eval_4arm_unified_benchmark.py](scripts/eval_4arm_unified_benchmark.py)

---

## 二、研究演进全历程（从早期弯路到 Spatial-Hunk True-JEPA V2）

### 阶段 0：最早期探索与错误方向纠偏（次旗舰大模型评审路线 -> 及时止损回归 JEPA）

在项目最开始构思 JEPA 编程 Harness 时，曾短暂走过一条**错误方向**：**让“次旗舰/外部大模型”直接充当世界模型评审者（用自然语言大模型去 Review 另一套模型生成的代码与状态演化）**。

- **为什么是错误方向**：
  1. **同源盲区与非潜空间**：在 Token 空间让大模型“凭感觉写评审意见”，本质上仍是自回归文本对话，既没有状态编码器，也没有跨模态/潜空间因果预测与防坍缩机制；
  2. **高延迟与高成本不可持续**：每次状态预演都要触发昂贵的外部大模型推理，完全违背 JEPA“抽象状态空间毫秒级低成本推演”的初衷。
- **及时纠偏**：经早期方案深度评审（见 [Code-JEPA-V8-方案与评审报告.pdf](docs/Code-JEPA-V8-方案与评审报告.pdf) 与 [code-jepa-v8pp-final-plan.md](docs/code-jepa-v8pp-final-plan.md)），我们**立刻停掉“次旗舰大模型评审”路线并调整回正轨**——确立了分层推进路线：**L1 确定性结构编码 + 反事实执行探针**、**L2/L3 本地 RTX 4060 可训练神经潜空间预测器（EMA + FP32 `SIGReg`）**，并最终进化到 **100% 纯自监督 `Spatial-Hunk True-JEPA V2`**。后续阶段 1 Run 5 中顺带验证的 `Flash + Qwen4-Max 纯文本 Critic`（虽降耗 `-35.2%` 却未能提升 4 道难题通过率）也从实证角度再次印证了当初果断放弃“外部大模型评审路线”的正确性。

---

### 阶段 1：V1–V8''-Final 全版本演进、全部评测轮次与核心发现台账

从 V1 到 V8''-Final，我们累计进行了 **17+ 轮次** 渐进式严格基准测试（从本地玩具仓库一路升级到零提示多文件沙盒，再升级到官方 **Terminal-Bench 4.1 (`v4.1.0`)** 物理隔离 Docker 容器）。下表如实记录**每一代版本、评测多少次、每次结果与核心发现（含暴露的瓶颈与被证伪的假设）**：

| 版本 | 评测基准与轮次 | 每次评测原始结果 | 重大发现 / 架构转折意义 | 数据日志 |
|---|---|---|---|---|
| **V1–V2** | ① 本地 3 题 + Live 2 题 + Hard 2 题（共 3 轮）<br>② Frontier R1（5 仓库，10 次）<br>③ Frontier-Ultra R1（5 零提示难库，10 次） | ① `3/3` / `2/2` / `2/2` 全过；3 题步数 `7 -> 2–5` 步（`-47.6%`），耗时 `130.8s -> 67.1s`（**提速 `1.95×`**）<br>② Frontier R1：`ReAct 4/5 (80%)` vs **`JEPA V2 5/5 (100%)`**<br>③ Ultra R1：`ReAct` Hidden `3/5` vs `JEPA V2` Public `4/5`、Hidden **`3/5 (60%)`**（`18/25` 断言） | 首次发现 **“Public Mirage（公开测试幻觉）”**——公开测试全绿时，模型会提前停止并踩中隐藏边界回归；普通基准已无法区分能力代差，研究重心转向抗幻觉。 | [v2](data/last_v2_benchmark.json) · [r1](data/last_frontier_r1_baseline.json) · [ultra_r1](data/last_frontier_ultra_r1_baseline.json) |
| **V3** | Ultra 5 难库端到端（1 轮） | Public **`5/5 (100%)`**，Hidden **`4/5 (80%)`**，隐藏断言从 `18/25 (72%)` 跃升至 **`24/25 (96%)`** | 引入 **H-JEPA 分层约束 + Step-0 反事实世界探针**，直接消除了大部分“公开测试全绿即幻觉”问题。 | [ultra_v3](data/last_frontier_ultra_v3.json) |
| **V4** | 10 仓库真实沙盒离线 5-Fold CV + 消融（`285` 转移 / `898` 对分支，3 组实验） | ① 无 `SIGReg` 有效秩坍缩至 **`7.20–8.04 / 32`**；加 `SIGReg` 升至 **`20.24 / 32`**<br>② 5-Fold 未见仓库成对排序 **`74.16%`**（`<0.5ms`）<br>③ **仅保留 Top 25% 候选即可 `10/10 (100%)` 保留通过解（省 `75.44%` 沙盒算力）** | `SIGReg` 彻底抑制了表征坍缩；但暴露了“仓库间方差掩盖迁移方向”问题，导致跨仓库绝对阈值 AUROC 偏低（`0.5381`，`Fold 4 = 0.359`）。 | [v4_ablations](data/last_v4_ablations.json) · [详情](docs/code-jepa-v4-experiments.md) |
| **V5** | ① 离线 5-Fold 消融（`373` 转移，4 组实验）<br>② Ultra 5 难库端到端 + 定向 1 题<br>③ **TB 4.1 Docker 真容器 Runs 1–3**（`7` 题 + `5` 题 × 2） | ① 离线：Hidden AUROC `0.6024 -> 0.6780`，Mirage AUROC `0.5262 -> 0.6052`，**省 `80.16%` 算力仍 `10/10` 命中**<br>② Ultra：`4/5 (80%)` / `24/25 (96%)`，总耗时由 `2404.3s` 降至 **`1733.1s (-27.9%)`**（定向测 `reactive` 首次 `5/5`）<br>③ TB 4.1：Run 1 (`0/7`, 18步太短) -> Run 2 (`0/5`, DSML/JSON 崩溃) -> Run 3（`tools + SpecProbe + docker commit`）：**`1/5 (20.0%)`**（`embedding` 全过，`cargo 32/40`） | **`Delta-SIGReg` + 平移不变 `RMSNorm` Delta Critic** 根除了 Fold-4 辛普森悖论；但在 TB 4.1 真实容器中暴露：单步静态特征撞上 `ast_flip` 算符翻转贝叶斯天花板，且多文件长程任务仍受限于 1800s 超时与协议格式。 | [v5_ablations](data/last_v5_ablations.json) · [ultra_v5](data/last_frontier_ultra_v5.json) · [tb_run3](data/last_terminal_bench_v41_fast5_v2.json) |
| **V6** | ① 离线 32/36 语义 AST-Diff 消融<br>② Ultra 5 难库（1 轮）<br>③ **TB 4.1 Run 4**（5 题，对抗门 + `52k` 压缩） | ① 离线：`AllPair Acc = 0.6709`（最高），但 AUROC 略低于 `V5-Core`<br>② Ultra：`3/5`（`23/25`，耗时增至 `2385.9s`）<br>③ TB 4.1 Run 4：**`1/5 (20.0%)`**（可复现通过 `embedding`；`data-anonymization` 省 Token `-25.4%`） | **重要权衡发现**：静态算符极性计数无法替代动态执行语义；高频 `52k` 上下文压缩（163 次）会破坏 KV Cache 并推高总 Token（`13.77M`）。 | [v6_ablations](data/last_v6_ablations.json) · [ultra_v6](data/last_frontier_ultra_v6.json) · [tb_run4](data/last_terminal_bench_v41_fast5_v3.json) |
| **V7** | **TB 4.1 Run 5**（`Flash` Actor + `Qwen4-Max` 文本 Critic 混合双模型，5 题） | 总 Token 从 `13.77M` 锐减至 **`8.92M (-35.2%)`**（`Qwen4-Max` 仅花 `78k / 0.87%`）；`cargo` 初跑飙至 **`37/40`**，重跑 `0/5`（`embedding` 晚期遇网关 TLS 断流） | **核心科学假设被证伪**：仅靠外部超强文本 Critic 做审计建议、却让轻量 `Flash` 独自写代码，无法突破复杂多文件不变式的编码上限；`6 步冷却压缩` + 首步蓝图是极其有效的降本工程技巧。 | [tb_run5](data/last_terminal_bench_v41_fast5_v4_hybrid.json) · [TB4.1报告](docs/terminal-bench-v41-report.md) |
| **V8 / V8''-Final** | ① Stage 1 等预算 `B0 (V5)` vs `B1 (V8-L1)`（各 5 题）<br>② Stage 2 `Group C (Best-of-2)`（2 题）与 `Group D/E`（4 题）<br>③ **12 题全新冻结盲测**（`673` 实时步） | ① `B0` vs `B1` 均为 **`1/5 (20.0%)`**（`V8-L1` Token 微降 `3.7%`）<br>② `Group C` `0/2`、`Group D/E` `0/4`（700k 净 Token 预算耗尽）<br>③ **12 题盲测：`1/12 (8.33%)`**（`mvcc-lsm-compaction` 全过，实时 `P2` 探针线上 `StepAUC = 0.7487`） | **彻底摸清“L1 规则/文本编排 + 单一轻量模型”的天花板**：光靠外挂系统控制已不足以跨越代码与多模态语义理解鸿沟，必须转向**阶段 2–4：在本地 RTX 4060 上训练大规模真代码/视觉神经世界模型（`Code-JEPA -> Omni-JEPA -> Spatial-Hunk True-JEPA V2`）**！ | [b0](data/last_stage1_b0_v5.json) · [b1](data/last_stage1_b1_v8l1.json) · [heldout12](data/last_heldout12_v8_final.json) |

---

### 阶段 2：RTX 4060 本地神经网络世界模型（Code-JEPA V1 -> V2.1 -> V3 -> V4 5-Head & Terminal-JEPA P2）

为了脱离昂贵外部 API 延迟，转向在本地 RTX 4060 上训练毫秒级轻量神经世界模型（严格 0% 仓库/任务重叠）：

| 冲刺实验 | 模型规模 & 编码器 | 严格 0% 重叠 OOD 评估协议 | 关键实测结果 |
|---|---|---|---|
| **Sprint 1A：跨仓库代码补丁世界模型** | `23.14M` Causal Transformer + `UniXcoder-768` + EMA + `SIGReg` | `27,395` 条 5 语言 GitHub 提交；**未见 Go (`cobra`) + TS (`vitest`)** (`3,153` 样本) | **AUC `0.9171`**、**PairAcc `90.61%`**、4 选 1 Top-1 **`83.18%`**、$r_{\text{eff}}=33.0$ |
| **Sprint 1B：跨语言零样本迁移** | `UniXcoder-768` vs `BGE-384` | 训练无 Rust，**纯零样本测未见 Rust (`serde`)** (`2,521` 样本) | `UniXcoder` PairAcc **`87.85%`**（超 `BGE` `+3.74%`），$r_{\text{eff}}=25.1$ |
| **Sprint 2A：17 任务终端动作风险模型** | `9.33M` `BGE-384` (`P2`) vs `P0` 规则 | 17 个 TB 4.1 任务、`2,719` 步，**5-Fold GroupKFold** | **`StepAUC = 0.8164`**（超 `P0` `0.4677` `+34.9%`），**`Rec@10%` 提升 `5.68×`** |
| **Sprint 2B：7 大全领域留一域迁移** | `15M` `UniXcoder-768` | Leave-One-DOMAIN-Out 盲测 | **7/7 领域全部碾压规则基线**（Media `0.8888`、Operations `0.8360`、Science `0.8175` 等） |
| **Sprint 3：零样本沙盒排序（暴露盲区）** | `23.14M` `UniXcoder-768` | 10 个本地可执行 Python 仓库（`36` 个候选补丁） | Top-1 **`10/10` (`100%`)**、AUC `0.8981`；**诚实暴露“等行数 1-Token 算子翻转”几乎完全失灵（`0/5`）** |
| **Sprint 4：Hunk-Attention V2.1** | `17.76M` 双头级联（含 `10,319` 对 1-Token 硬负样本） | 未见 Go+TS `1,183` 对 1-Token 陷阱 + 沙盒 | 1-Token 准确率升至 **`71.51%`**；沙盒 1-Token 胜率 `0/5 -> 3/5` |
| **Sprint 5：Code-JEPA V3 端到端解冻** | `23.79M`（解冻 `UniXcoder` 顶 3 层 + Token Attn） | 未见 Go+TS `1,564` 对 + **零样本 Rust `1,150` 对** | Go+TS 1-Token **`80.50%`**（AUC `0.8706`）；**零样本 Rust 1-Token `89.65%`（AUC `0.9667`）** |
| **V4 多域 5-Head 扩展（Omni-Code）** | `4.47M` 5 头多任务（逻辑/安全/性能/Infra/重构） | 扩大语料至 **`37,141`** 条真实提交（`7,761` OOD 跨 `werkzeug/serde/gin/zod`） | **5-Head 均值 OOD AUC `0.8947`**（Infra/API `0.9706`、安全 `0.9540`）；12 场 PR 盲测 **`12/12` (`100%`)** |

- 实证总报告：[code-jepa-rtx4060-empirical-report.md](docs/code-jepa-rtx4060-empirical-report.md) · [PDF 原件](docs/Code-JEPA-RTX4060-终版实证研究报告.pdf)

---

### 阶段 3：Omni-JEPA 多模态视觉世界模型 & 生成质量直观对比

为让纯文本编码模型拥有本地“视觉双眸”（CLIP ViT-B/32 + 16 维像素几何遥测 + `VisualUIQualityHead`，约 `~350 MB` 显存，`~29 ms/图`），我们做了严格零领域提示词泄漏的生成对比实验：

1. **“鹈鹕骑单车” SVG 绝对公平零泄漏三方对决**（相同 Prompt、相同温度、Zero Domain Leak）：
   - `Vanilla DeepSeek-V4.1-Flash`（`0.741`） vs `盲搜索 Harness`（`0.749`） vs **`Omni Visual-JEPA`（`0.819`）**
   - 早期域框架对比图：[pelican_compare_side_by_side.png](docs/pelican_demo/pelican_compare_side_by_side.png) | 严格零泄漏两方图：[pelican_fair_compare.png](docs/pelican_demo/pelican_fair_compare.png)

   ![鹈鹕骑单车三方公平对决](docs/pelican_demo/pelican_omni_3way_compare.png)

2. **1280×800 企业级风险监控 SaaS 仪表盘对比**：
   - 原版 `DeepSeek-V4.1-Flash` 出现隐性图表空白缺陷（`0.504`）；**`Omni-JEPA`** 在真实渲染+质量头闭环反馈下选优并精修至 **`0.869`**。

   ![SaaS 仪表盘对决](docs/omni_showdown/dashboard_compare_side_by_side.png)

---

### 阶段 4：从“类 JEPA”进化到 100% 纯自监督“全 JEPA V1 -> V2”

前 3 阶段大多属于 **“类 JEPA”**（训练时用了风险/质量监督标签，或规划时调用了真实 Edge 浏览器渲染）。随后我们严格遵循 Yann LeCun 原教旨路线构建了 **100% 纯自监督 `True-JEPA`**（**训练阶段 0 风险标签、推理规划阶段 0 浏览器渲染**）：

1. **全 JEPA V1（`17.0M`, `1×512` 全局向量 + `diff[:1800]` 截断）与 3-Arm 消融暴露的缺陷**：
   - 在 `15` 个未见 GitHub 开源应用（`168` 条转移）上实现 **`0.8435` Zero-Browser Bug AUC** 与 **`11/11` 5-Way 决策**；在 `17` 任务终端纯自监督表征上，冻结线性探针达 `StepAUC = 0.8103`（逼近全监督 `P2 = 0.8164`）。
   - **诚实暴露 V1 盲区**：在全新生成的 `29 KB` AI GPU 集群控制台（`arm1_vanilla.html`）上，V1 因仅编码 `diff[:1800]` / `320 tokens` 丢失了大段内联 `<style>` 删除信息，导致误选 `C4_bug_strip_css`（`-0.0509` < `C1 -0.0159`）。

   ![3-Arm 统一控制变量消融报告卡](docs/three_arm_ablation/three_arm_unified_report_card.png)

2. **Spatial-Hunk True-JEPA V2（`10.89M`, `7×7` 空间 Patch + `12-Hunk` 零截断 Cross-Attention）完成复仇**：
   - **空间网格化**：直接预测 CLIP ViT-B/32 的 `50×768`（`[CLS]` + `7×7` 空间 Patch）变化，可输出无需打开浏览器的 `7×7` 像素扰动热力图。
   - **零截断多 Hunk**：全量扫描 diff 提取 24 维纯结构拓扑（与 Hunk 均值按 `50/50` 融合，防 12-Hunk 稀释）并跨首/中/尾采样最多 12 个 Hunk 做 Cross-Attention。
   - **防坍缩**：采用单位归一化 Patch JEPA + 全 Patch Token 级 FP32 `SIGReg`（`sigreg_weight=0.25`）。第 95 轮有效秩 $r_{\text{eff}} = 9.09$（从首版坍缩的 `4.55` 及第 15 轮 `4.8` 单调回升，彻底抑制坍缩趋势；但仍略低于预设的 `12.0` 理想阈值）。
   - **复仇战绩**：未见 GitHub Bug AUC 由 **`0.8435` 跃升至 `0.9630`（`+0.1195`，反超真实浏览器渲染 Critic `0.7919/0.8741`）**；在 29 KB 控制台上于 `98.4 ms`（0 浏览器）精准识别 `C4` 的空间剧变（7×7 Peak `18.193` vs `C1 6.105`），稳稳命中 **`C1_clean_polish`**！

   ![V1 vs V2 复仇对决与 7x7 空间热力图](docs/three_arm_ablation/v1_vs_v2_revenge_card.png)

3. **Spatial-Hunk True-JEPA V2.5（补齐多步闭环推演 Rollout + 潜空间 Beam-Search MPC 动作规划）**：
   - 将单步架构解耦为 `encode_context(p0)` + `forward_step_latent(z_cur, s_cur, ...)`，新增闭环 `rollout_latent(...)`（绝不偷看中间真实截图）与 `SpatialLatentMPCPlanner.plan_beam(...)`，并在守护服务新增 **`POST /plan-visual`**（权重 [spatial_true_jepa_v25.pt](data/spatial_true_jepa_v25.pt)，`r_eff=10.05`，峰值显存 `1,458 MiB`）。
   - **闭环多步预测**：未见 GitHub `H=2 · k=2` Bug AUC 由 **`0.8541` 跃升至 `0.9586`（`+0.1045`）**；未见 SaaS `H=3 · k=3` 余弦由 `0.8830` 升至 **`0.9304`**、R@3 由 `73.61%` 升至 **`91.67%`**。
   - **Beam-Search MPC 规划**：`109` 场未见 `H=2` 多步规划 **`109/109 (100.0%)`**（vs 1 步贪心 `95/109 = 87.2%`），`[修复→美化]` 组合 **`88/88 (100.0%)`**，平均 **`9.32 ms/场`**；单步 GitHub 168 OOD 维持 **`0.9542` AUC / `11/11`**，29 KB 控制台命中 **`C1_clean_polish`**。
   - **诚实边界发现**：在 `/plan-visual` 烟测中，若对 29 KB 全新 SPA 强行拼接从未组合过的任意 2 步补丁且 `lambda_peak=0.0`，第 1 步仍偏好 `C1_polish_card`，但第 2 步 `C4_bug_strip_css` 的能量仍略低于 `C1_polish_top`（需补充更多长 SPA 多步组合语料或启用 `lambda_peak > 0`）。

   ![V2.5 多步闭环推演与 MPC 规划实测](docs/three_arm_ablation/v2_vs_v25_rollout_mpc_card.png)

---

### 阶段 5：工程闭环、V2.6b 根治与 Phase 3（`PUCT-MCTS` + `Omni-H-JEPA`）原型

- **Phase 1（`48e378a`）— 止血修复与 TS 插件闭环**：
  - 修复 [spatial_true_jepa.py](packages/world-model/src/jepa_world_model/spatial_true_jepa.py) 中 `topo[23]` 互斥门控并添加换行对齐 `<style>` 切片前缀（0 重训令 29 KB 控制台 `C4` 能量由 `-0.0279` 升至 `+0.0028`，反转 `card->top` vs `card->C4`；`lambda_peak <= 0.004` 保持 `109/109`，`>=0.005` 回落至 `108/109`）；
  - [jepa_patch_guard.py](scripts/jepa_patch_guard.py) 让 `V3` 与 `FrozenCodeEncoder` 共享底层 `9` 层冻结 `UniXcoder`，**净省 `504.1 MiB` 显存**（`921.8 -> 417.7 MiB`）；
  - [rtx4060_jepa_guard_server.py](scripts/rtx4060_jepa_guard_server.py) 补齐 `write_file` 全量写自动 Unified Diff、`/imagine-visual` 透传 `defect_prompt` 与 `lambda_peak`，并默认优先挂载 `V2.6b -> V2.5 -> V2 -> V1`；
  - [packages/dsh-jepa-plugin/](packages/dsh-jepa-plugin/) 新增 [visual_loop.ts](packages/dsh-jepa-plugin/src/visual_loop.ts)，打通 **Tier-0（`base_png` 懒缓存）→ Tier-1（`/imagine-visual` 写前拦截）→ Tier-2（按需 `/guard-visual` 核验）→ Tier-3（物理原子回滚）** 全闭环（`5/5` TS 测试通过）。
- **Phase 2（`791b9b6`）— `Spatial-Hunk True-JEPA V2.6 / V2.6b`**：详见上文 **§1.3 六版本统一评测**；新增 [build_spatial_v26_corpus.py](scripts/build_spatial_v26_corpus.py) 与 [train_spatial_v26.py](scripts/train_spatial_v26.py)。
- **Phase 3（`b96aafc`）— 持久化 `PUCT-MCTS` 与三模态统一 `Omni-H-JEPA` 原型**：
  - [puct_mcts.py](packages/world-model/src/jepa_world_model/puct_mcts.py)：实现支持跨轮回溯、JEPA 先验 PUCT 与 `cross_world.admit_cross_probe()` 突变杀伤准入的持久化搜索树。在 20 题欺骗陷阱基准上：`depth1_greedy` `0/20 (0.0%)`，`uniform_mcts` 与 `jepa_puct_mcts` 均为 `20/20 (100.0%)`（平均验证 `3.50` vs `3.55` 次，`jepa_puct_mcts` 额外剪枝 `19` 个低分分支）。
  - [omni_h_jepa.py](packages/world-model/src/jepa_world_model/omni_h_jepa.py) & [train_omni_h_jepa_proto.py](scripts/train_omni_h_jepa_proto.py)（日志：[last_phase3_omni_puct.json](data/last_phase3_omni_puct.json)）：统一融合 `Code (768)` + `Terminal (384)` + `Visual (512)` 至 `d_model=512`（`9.93M` 参数、峰值显存仅 **`238.5 MiB`**、训练 `28.3s`、`r_eff=13.88`）。未见 OOD `(Code+Visual)` 快预测 cos **`0.9316`** / TD AUC **`0.9809`**；缺失 Code 模态（仅 Visual）cos **`0.8895`** / TD AUC **`0.9736`**；慢尺度 `H=2` 宏观 cos **`0.9431`**。
  - **诚实范围与短板**：受限于本地尚无同一步 Docker `(Code+Terminal+Visual)` 三联对齐轨迹，本原型采用交替多模态训练；裸 `BGE-384` 提交语义（未接入 `a_num` 结构特征与真实执行输出）在 Terminal 子任务上的 TD AUC 仅 **`0.5094`**，印证了大规模真实 Docker 执行轨迹与结构遥测的必要性。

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
  - `rtx4060_jepa_guard_server.py`（本地统一 GPU 守护路由，含 `/guard-diff`、`/guard-visual`、`/imagine-visual`）
- **DeepSeek Harness TS 插件**：[`packages/dsh-jepa-plugin/`](packages/dsh-jepa-plugin/)
- **完整实验报告 & PDF**：[`docs/`](docs/)（含 [终版实证报告 PDF](docs/Code-JEPA-RTX4060-终版实证研究报告.pdf) 与全部原始日志 [`data/last_*.json`](data/)）

### 运行单元测试与本地服务

```powershell
# 1. Python 世界模型全量单元测试（当前 93 项全部通过；TS 插件 5/5 全部通过；共 26 个训练权重）
$env:PYTHONPATH = ".\packages\world-model\src"
.\.venv-torch\Scripts\python.exe -m unittest discover -s packages\world-model\tests -v

# 2. TypeScript Cordis 插件测试（Node 24 原生执行，5/5 通过）
node --test packages\dsh-jepa-plugin\tests\plugin.test.ts

# 3. 启动 RTX 4060 本地统一世界模型 HTTP 守护服务（127.0.0.1:8765）
.\.venv-torch\Scripts\python.exe scripts\rtx4060_jepa_guard_server.py
```

> **说明**：仓库已包含全部 **26 份自研训练好的 JEPA 模型权重**（**23 份** `data/*.pt` 与 **3 份** `data/code_jepa_v*.npz`，单文件均 `< 95 MiB`）、全部核心源码、评测脚本、实验日志（`data/last_*.json` / `docs/v27/*.json` / `docs/v28/*.json` / `docs/v29/*.json` / `*.jsonl`）、PDF 研究报告及全部测试对比截图；仅排除 `.env` 密钥、`vendor/` 第三方环境及 `577 MB` 公开预训练底座 `openai/clip-vit-base-patch32` 缓存。
