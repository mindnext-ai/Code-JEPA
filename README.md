# Code-JEPA / Omni-JEPA / Spatial-Hunk True-JEPA 研究总库

> **硬件平台**：单张 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** + Python 3.12 (`PyTorch 2.14.1+cu126`) + TypeScript (`Node 24`)  
> **研究原则**：零隐藏测试泄漏、零标签捷径、训练集与 OOD 测试集严格 `0%` 仓库/任务/应用重叠；**所有成功、失败、证伪假设与阶段性盲区均如实记录并附原始 JSON 数据与实测截图。**

---

## 一、全 4 版本统一零泄漏同台实测总览（终点快照）

为彻底回答 **“原版模型 vs 类 JEPA vs 100% 纯自监督全 JEPA V1 vs 架构升级后的全 JEPA V2 到底有多大差距”**，我们在 RTX 4060 上用**同一批训练集 0% 重叠 OOD 基准**进行了 4 版本同台对比（共 `18` 场 5-Way 候选决策 + `228` 条真实转换）：

- **基准 A**：`15` 个严格未见真实 GitHub 开源前端项目（含 `gabrielecirulli/2048`、`StartBootstrap/clean-blog`、`50projects50days` 末 12 个未见应用；精确对齐同一批 `168` 条 OOD 转移 / `11` 场 5-Way 决策）
- **基准 B**：`6` 个严格未见内联 `<style>` SaaS 仪表盘 SPA（`BioLab / AeroTrack / EnergyGrid / MedChart / RetailPOS / ShipRoute`；`60` 条 OOD 转移 / `6` 场 5-Way 决策）
- **基准 C**：全新未见过 `29 KB` `DeepSeek-V4.1-Flash` 生成的 AI GPU 集群监控控制台 `5` 候选实时决策（含 `10,430 B` 全量 `<style>` 删空退化补丁 `C4_bug_strip_css`）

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

### 阶段 1：Agent Harness 工程化演进（V1–V8''-Final）与 Terminal-Bench 4.1 真实容器评测（含证伪结论）

最初基于 DeepSeek Harness (`dsh`) 构建 AST 依赖图状态编码、Fork-JEPA 多方案对比、能量门控与意外度因果记忆（`packages/world-model/` + `packages/dsh-jepa-plugin/`），随后在官方 **Terminal-Bench 4.1** 隔离 Docker 沙盒中进行多轮真实容器评测（`DeepSeek-V4.1-Flash` 基座）：

| 轮次 / 架构版本 | 核心改动 | 5 个快速真实容器任务通过率 | Token / 关键发现与教训 |
|---|---|---:|---|
| **Run 1（低步数基线 `max_steps=18`）** | 串行基线 | `0/7`（含构建超时） | 18 步上限远不足以完成真实容器工程任务 |
| **Run 2（V5 初版 `json` 模式 `max_steps=80`）** | 缓存镜像 + Working Memory + 并行 | `0/5` | 暴露 DeepSeek 原生 DSML/非 JSON 崩溃（`llm_error`），`bun-sourcemap-leak` 升至 `28/37` |
| **Run 3（V5 `tools` + Spec-to-Probe + 自动存档点）** | 原生 Function Calling + `/tmp/jepa_spec_probe.py` + `docker commit` | **`1/5`（`20.0%`）** | `0` 崩溃；`embedding-drift-monitor` 首次官测 **PASS**；`cargo-flight-dispatch` 跃升至 `32/40` |
| **Run 4（V6 对抗门控 + 分块压缩）** | `AdversarialGate` + `StuckPivot` + 上下文压缩 | **`1/5`（`20.0%`）** | 连续可复现通过 `embedding-drift-monitor`；`data-anonymization` Token 降 `25.4%` |
| **Run 5（V7 混合双模型 `Flash` Actor + `Qwen4-Max` Critic）** | `Qwen4-Max` 在关键节点做代码级审计建议（仅占 `0.87%` Token） | `0/5`（`cargo` 峰值 `37/40`，1 题网关 TLS 断流） | 总 Token 由 `13.77M` 降至 **`8.92M`（-35.2%）**；**证伪核心假设**——仅靠强文本 Critic 提建议而保留弱 Actor 独自改代码，无法突破复杂多文件不变量上限 |

- 详尽实验记录：[terminal-bench-v41-report.md](docs/terminal-bench-v41-report.md) | 理论与 V4–V8 方案：[code-jepa-theory.md](docs/code-jepa-theory.md)、[code-jepa-v8pp-final-plan.md](docs/code-jepa-v8pp-final-plan.md)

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
# 1. Python 世界模型全量单元测试（当前 77 项全部通过）
$env:PYTHONPATH = ".\packages\world-model\src"
.\.venv-torch\Scripts\python.exe -m unittest discover -s packages\world-model\tests -v

# 2. TypeScript Cordis 插件测试（Node 24 原生执行，4/4 通过）
node --test packages\dsh-jepa-plugin\tests\plugin.test.ts

# 3. 启动 RTX 4060 本地统一世界模型 HTTP 守护服务（127.0.0.1:8765）
.\.venv-torch\Scripts\python.exe scripts\rtx4060_jepa_guard_server.py
```

> **说明**：为遵守 GitHub 单文件 `100 MB` 限制与密钥安全规范，仓库未提交 `.env`、`vendor/` 第三方基准环境及 `.pt` / `.npz` / `.bin` 大体积权重缓存；所有核心源码、评测脚本、实验日志（`data/last_*.json`）、PDF 研究报告及全部测试对比截图均已完整收录。
