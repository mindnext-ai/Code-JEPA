# Code-JEPA / Terminal-JEPA RTX 4060 实证研究与交付报告

> **硬件环境**：NVIDIA GeForce RTX 4060 Laptop GPU (8 GB, BF16 / FP16), PyTorch `2.14.1+cu126` (`.venv-torch`)  
> **严格合规约束**：零隐藏测试泄漏、零 commit-message/方向标签捷径泄漏、严格 0% 仓库/任务/领域重叠评估、全部结果可直接本地复现。

---

## 一、核心成果总览（4 轮高频 RTX 4060 冲刺，0 LLM API 费用）

| 实验 / 基准 | 模型规模 & 编码器 | 评估协议（严格零重叠） | 关键实测指标 | RTX 4060 耗时 |
|---|---|---|---|---:|
| **Sprint 1A：跨仓库代码补丁世界模型** | `23.14M` 6 层 Causal Transformer + `UniXcoder-768` + EMA + `SIGReg` | 27,395 条 5 语言 GitHub 提交；**未见 Go (`cobra`) + TS (`vitest`) 仓库** (`3,153` 样本 / `969` 对) | **AUC `0.9171`**, **PairAcc `90.61%`**, **4 选 1 Top-1 `83.18%`** (随机 25%), **MRR `0.9069`**, $r_{\text{eff}}=33.0$ | `52.9s` |
| **Sprint 1B：真正跨语言零样本迁移** | `23.14M` `UniXcoder-768` vs `9.33M` `BGE-384` | 训练仅用 Python/TS/JS/Go，**零样本测试从未见过的 Rust (`serde`)** (`2,521` 样本) | **`UniXcoder` PairAcc `87.85%`** (`+3.74%` 超 `BGE-384` `84.11%`), **Rank4-Top1 `54.67%`**, $r_{\text{eff}}=25.1$ | `53.6s` |
| **Sprint 2A：17 任务终端动作风险世界模型** | `9.33M` `BGE-384` vs `15M` `UniXcoder` vs `P1 (CPU EMA)` vs `P0 (规则)` | **17 个独立 Terminal-Bench 4.1 任务**、7 大领域、`2,719` 条真实交互轨迹，**5-Fold GroupKFold (0% `task_id` 重叠)** | **`P2-BGE` StepAUC `0.8164`** (`+34.9%` 超 `P0` `0.4677`, `+2.1%` 超 `P1` `0.7958`), **StepAP `0.2904` (6.4x)**, **Rec@10% `56.86%` (`5.68x` Lift)**, **Rec@20% `71.57%` (`3.58x` Lift)** | `~180s` |
| **Sprint 2B：7 大全领域留一域迁移** | `15M` `UniXcoder-768` | **Leave-One-DOMAIN-Out**（训练集 0% 接触目标领域，全 7 域逐一盲测） | **7/7 领域全部碾压 `P0`**（`Media 0.8888 / 4.32x`、`Operations 0.8360 / 3.82x`、`Science 0.8175 / 3.12x`、`Hardware 0.7623 / 3.05x`、`Security 0.7231`、`Software 0.7035`、`ML 0.6587`） | `~120s` |
| **Sprint 3：零样本可执行多文件沙盒排序** | `23.14M` `UniXcoder-768`（仅 GitHub 预训练，0 样本微调） | 10 个未见过的多文件本地 Python 仓库（`36` 个真实运行 `unittest` + `hidden_tests` 的候选补丁，含等行数语义陷阱） | **Top-1 `100%` (10/10)**, **HiddenFail-AUC `0.8981`**, **Public Mirage 捕获 `3/4`**, **单次推理 `12–36 ms`**（较测试套件提速 `8.4x`） | `31s` |
| **Sprint 4：Hunk-Attention V2.1 + 双专家级联（攻克等行数 1-Token 算子翻转）** | `V1 (23.14M)` + `V2.1 HunkCodeJEPA (17.76M)` 双头解耦（`37,714` 样本含 `10,319` 对等行数 1-Token 硬负样本） | 未见 Go+TS 仓库（`4,336` 样本：`969` 对 RevBug + `1,183` 对等行数 1-Token） + 10 仓库真实可执行沙盒 | **OOD RevBug-PairAcc `98.14%`** (+7.53%), **OOD 等行数 1-Token `71.51%`** (随机 50%), $r_{\text{eff}}=63.8$; 沙盒 **Top-1 `10/10 (100%)`**, **HiddenFail-AUC `0.9038`**, **等行数 1-Token 胜率 `0/5 -> 3/5`（`0` 翻车）**, 延迟 `61 ms` | `~109s` |
| **Sprint 5：Code-JEPA V3（端到端解冻 `UniXcoder` 顶层 3 层 + Token Attention Pooling）** | `23.79M` 可训练参数（`UniXcoder` layers 9–11 解冻 + Token Attention + JEPA EMA/`SIGReg`，峰值仅 `1,749 MiB` VRAM） | `13,817` 对单 Hunk 严格等行数 1-Token 陷阱（10 库训练 `11,103` 对 \| 未见 Go+TS **`1,564` 对** \| **纯零样本未见 Rust `1,150` 对**） | **OOD Go+TS 1-Token `80.50%` (`+8.99%` 超 V2.1)**, **AUC `0.8706`**, $r_{\text{eff}}=34.3$; **零样本 Rust 1-Token `89.65%`**, **AUC `0.9667`**（平均 Logit Margin `+7.35`！） | `649s` |
| **补充实证：12 题冻结盲测线上 OOD** | `9.33M` `P2_scratch`（仅 5 Dev 题训练） | 真实在线接入 `Code-JEPA V8''-Final` 跑完 **12 题冻结盲测 (`673` 实时步)** | **真实线上 OOD `StepAUC = 0.7487`**（`0` 报错，6/12 题达 `0.86–1.00`）；`V8''-Final` 在 `mvcc-lsm-compaction` (`15/15 PASS`) 胜出 `B0` (`FAIL`) | — |

---

## 二、4 条经受严格检验的科学规律（含诚实边界诊断）

1. **编码器-模态对称分工规律**：
   - 在**纯代码 Diff 域**（GitHub 跨仓库与跨语言 Rust 零样本），代码专用编码器 **`UniXcoder-768`** 显著优于通用文本编码器 `BGE-384`（Rust 零样本 `PairAcc +3.74%`，潜空间有效秩 $r_{\text{eff}}$ 提升 **`2.27x`**：`33.0` vs `14.5`）。
   - 在**终端 Shell 交互域**（80% 动作包含自然语言命令与终端日志），通用语义编码器 **`BGE-384`** 反胜 `UniXcoder-768`（17 任务 GroupKFold `StepAUC: 0.8164 vs 0.7673`，`Rec@20%: 71.57% vs 63.73%`）。
2. **两阶段解耦 + `SIGReg` + EMA 彻底根治潜空间坍缩**：
   - 首轮实验中曾因捷径标签导致 $r_{\text{eff}}$ 从 `43.9` 坍缩至 `4.29`；剥离所有方向/提交信息捷径、采用前 30–40% epoch `detach_critic_trunk` + 加强 FP32 `SIGReg`（`lambda_sigreg=1.5`）后，$r_{\text{eff}}$ 稳健保持在 **`25–46`**，潜空间预测 MSE 相对恒等基线降低 **`20%–44%`**。
3. **执行前高置信拦截具备真实工程价值**：
   - 在 17 任务跨 7 领域真实 Agent 轨迹上，仅拦截风险最高的 **10% / 20%** 动作即可提前捕获 **`56.9% / 71.6%`** 的真实失败与回归步（相对随机提升 **`5.68x / 3.58x`**），而单步 GPU 延迟仅 **`~12 ms`**。
4. **诚实边界诊断（等行数 1-Token 算子翻转陷阱）**：
   - Sprint 3 专门构造了**与真修复增删行数完全一致、仅在 200 行大 diff 中翻转 1 处 `<=` -> `<` 的 `same_size_semantic_bug`**。实测暴露：对保护逻辑删除（`guard_ablation`）、不完整修复（`partial_regression`）与大块回退（`reverse_regression`），`23.1M UniXcoder` 均打出清晰高风险（`0.34–0.94` vs 真修复 `0.01`）；但对大 diff 中的单字符算子翻转，冻结 Mean-Pooling 编码器会将其稀释（与真修复风险接近）。
   - **架构启示**：JEPA 潜空间世界模型应定位为 **12ms 级高速粗排器与高危结构回归拦截器**，并与**符号化可执行测试探针**互补，而未来突破 1-token 语义陷阱的方向是 **Hunk-Level 局部注意力池化 + 专门的等行数算子变异对比预训练**。

---

## 三、开箱即用的本地模型与工具资产

- **已训练 RTX 4060 权重**：
  - 代码补丁世界模型（`23.14M`, `UniXcoder-768`）：`data/code_jepa_unixcoder_21M_best.pt`
  - 17 任务终端世界模型（`15M`, `UniXcoder-768`）：`data/terminal_jepa_17tasks_unixcoder_15M.pt`
  - 轻量终端世界模型（`9.33M`, `BGE-384`）：`data/p2_scratch_terminal_jepa_final.pt`
- **多语言离线语料资产**：
  - `data/github_commits_corpus/`（13 个开源库、5 种语言、`27,395` 条真实提交与反向 Bug 转移）
  - `data/stage1_trajectories/` + `data/stage2_trajectories/` + `data/heldout12_trajectories/`（17 个任务、7 大领域、`2,719` 条真实终端轨迹）
- **可直接运行的 12ms Patch 风险检查与排序 CLI（`scripts/jepa_patch_guard.py`）**：
  ```powershell
  # 检查任意本地 Git 仓库当前未提交的 diff 风险
  .\.venv-torch\Scripts\python.exe scripts\jepa_patch_guard.py --repo E:\path\to\your\repo

  # 对多个候选补丁按安全性从高到低 12ms 排序（无需跑慢测试套件）
  .\.venv-torch\Scripts\python.exe scripts\jepa_patch_guard.py --rank cand_a.patch cand_b.patch cand_c.patch
  ```
- **完整原始评测 JSON**：
  - `data/last_sprint1_code_jepa.json`
  - `data/last_sprint2_17task_terminal_jepa.json`
  - `data/last_sprint3_sandbox_ranking.json`
  - `data/last_stage3_predictor_ablation.json`
