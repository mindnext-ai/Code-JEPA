# Code-JEPA V4（阶段 R3）连续潜空间与 SIGReg 消融实验报告

> **实验脚本**：[run_v4_ablations.py](file:///e:/Desktop/software/jepa-agent/benchmarks/run_v4_ablations.py)
> **原始数据**：[last_v4_ablations.json](file:///e:/Desktop/software/jepa-agent/data/last_v4_ablations.json) ｜ **模型权重**：`data/code_jepa_v4_weights.npz`
> **核心实现**：[features.py](file:///e:/Desktop/software/jepa-agent/packages/world-model/src/jepa_world_model/features.py) · [dataset.py](file:///e:/Desktop/software/jepa-agent/packages/world-model/src/jepa_world_model/dataset.py) · [neural_jepa.py](file:///e:/Desktop/software/jepa-agent/packages/world-model/src/jepa_world_model/neural_jepa.py)

---

## 1. 真实沙盒执行语料统计（Zero Feature Leakage）

跨全部 **10 个**高难软件工程基准仓库（5 个标准 Frontier + 5 个 Frontier-Ultra），每个候选补丁均先在修改前提取纯静态前置特征（$x_s \in \mathbb{R}^{28}, x_a \in \mathbb{R}^{24}$，**严禁触碰任何测试输出**），再在隔离影子沙盒中真实执行 `tests/` 与事后注入的 `hidden_tests/`：

- **覆盖仓库数**：`10`
- **真实执行转移数**：`285` 条（`hidden_passed = 94`，`hidden_failed = 191`）
- **公开测试通过数**：`149` 条，其中包含 **`56` 条真实可执行的 Public Mirage**（100% 通过公开测试但踩中隐藏回归）
- **同父状态成对反事实分支（Paired Forks）**：`898` 对，其中 **`249` 对**为同源困难幻觉对（双方均过公开测试，仅一方通过隐藏测试）

---

## 2. 实验 A：SIGReg 各向同性防坍缩消融

在全量 `285` 条真实代码转移上对比 3 种表征学习配置（潜空间维数 $d = 32$，180 轮 Adam）：

| 训练配置 | 有效秩 $\text{EffRank}(Z)$ / 32 | 平均维方差 $\text{MeanVar}$ | 非对角协方差 RMS | 潜空间预测 MSE |
| :--- | :---: | :---: | :---: | :---: |
| `no_sg_no_sigreg`（无 Stop-Grad + 无 SIGReg） | `8.04 / 32` | **`0.0706`（方差坍缩）** | `0.0267` | `0.001151`（平凡拟合） |
| `sg_no_sigreg`（Stop-Grad + 无 SIGReg） | `7.20 / 32` | `0.7977` | `0.3212`（高维冗余耦合） | `0.071615` |
| **`sg_sigreg_lejepa`（Code-JEPA V4）** | **`20.24 / 32`（2.8x 提升）** | **`0.9412`（近各向同性）** | **`0.1415`（去相关 2.27x）** | `0.261145` |

**结论**：真实代码表征空间若不加 $\mathcal{L}_{\text{SIGReg}}$，无论有无 Stop-Grad，有效秩均退化到 `7.2–8.0 / 32`；加入 SIGReg 后有效秩单调攀升至 **`20.24 / 32`**，且方差逼近 `1.0`、维度间相关性大幅下降。

---

## 3. 实验 B：严格 5-Fold 跨仓库留出盲测（0% 仓库重叠）

按仓库严格划分 5 折交叉验证（每折留出 2 个从未见过的仓库，特征标准化仅在训练集拟合），**完全屏蔽测试执行**，仅凭纯前向潜空间预测 $E_\psi(z_t + P_\phi(z_t, x_a), z_t)$ 在 `< 0.5 ms` 内打分：

| 模型配置 | 盲测隐藏失败 AUROC | 盲测 Public Mirage AUROC | 未见仓库同源成对排序准确率 | 单折推理耗时 |
| :--- | :---: | :---: | :---: | :---: |
| 随机基线 | `0.5000` | `0.5000` | `50.0%` | — |
| `ablation_no_sigreg` | **`0.6426`** | **`0.5919`** | `73.05% (656/898)` | `0.46 ms` |
| **`code_jepa_v4_sigreg`** | `0.6254` | `0.5381` | **`74.16% (666/898)`** | **`0.44 ms`** |

各留出折细节（`code_jepa_v4_sigreg`）：
- Fold 1 (`dag-scheduler-16`, `mini-sql-3vl-18`)：Pair Acc **`92.22%`**，AUROC `0.6559`
- Fold 2 (`closure-vm-compiler-18`, `mvcc-kv-store-16`)：Pair Acc **`77.78%`**，AUROC `0.5691`
- Fold 3 (`ledger-idempotency-14`, `reactive-glitch-graph-18`)：Pair Acc `65.56%`，AUROC `0.5048`
- Fold 4 (`crdt-rga-sync-18`, `rbac-policy-compiler-15`)：Pair Acc `53.93%`，AUROC `0.3590`（说明跨语义领域差异极强的 2 个仓库仍存在跨域校准漂移）
- Fold 5 (`lru-ttl-cache-15`, `wal-crash-recovery-18`)：Pair Acc **`81.11%`**，AUROC **`0.7291`**

**诚实科研诊断**：
1. 在**同源候选排序**（`Unseen Pair Acc = 74.16%`）与表征秩（`20.24`）上，SIGReg 版本均领先；
2. 但在跨仓库全局混排的 `Blind Public-Mirage AUROC` 上，`sigreg`（`0.5381`）略低于 `no_sigreg`（`0.5919`）——原因在于：① $\lambda_{\text{SIGReg}}=0.6$ 在小样本（~228 条训练转移）下把 `PredMSE` 推高到 `0.261`，在 `critic_grad_to_encoder=False` 严格自监督探测约束下，增加了 Critic 对跨仓库能量绝对标度的拟合难度；② 28 维静态前置特征尚无法刻画 `crdt`（Lamport 因果序）等深层语义差异。

---

## 4. 实验 C：潜空间预剪枝算力-准确率帕累托前沿

在全部 10 个未见留出仓库上，先用 `Code-JEPA V4` 潜空间能量 $E_\psi(\hat{z}_{t+1})$ 对候选补丁预排序，仅将低能量 Top-K% 候选送入昂贵的隔离影子沙盒验证：

| 保留候选比例 | 节省沙盒计算量 | 仍保留隐藏全过补丁的仓库数 | 保留率 | 选中最优真实能量 |
| :---: | :---: | :---: | :---: | :---: |
| **`25.0%`** | **`75.44%`** | **`10 / 10`** | **`100.0%`** | **`0.0000`** |
| `40.0%` | `60.35%` | `10 / 10` | `100.0%` | `0.0000` |
| `50.0%` | `49.82%` | `10 / 10` | `100.0%` | `0.0000` |
| `75.0%` | `24.56%` | `10 / 10` | `100.0%` | `0.0000` |
| `100.0%` | `0.00%` | `10 / 10` | `100.0%` | `0.0000` |

**结论**：虽然跨域绝对能量阈值校准还有很大提升空间，但基于同源成对排名损失训练的 Fork-JEPA Critic 已经在 **`< 0.5 ms`** 推理开销下实现 **砍掉 `75.4%` 沙盒执行仍 100%（`10/10`）保住隐藏测试全通过解** 的极优帕累托点。
