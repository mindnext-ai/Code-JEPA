# Code-JEPA 理论与架构规范（R0）：面向 `DeepSeek-V4.1-Flash` 逼近 `GPT-6.3 Astra` 级软件工程能力的研究蓝图

> **研究定位**：本规范锁定 `jepa-agent` 从 V2（符号依赖图 + 单步影子预执行）向 **V3（H-JEPA 分层长视距规划 + 反事实探针 + 影子树搜索）** 与 **V4（连续潜空间神经 Code-JEPA + SIGReg + Fork-JEPA Critic）** 演进的数学定义、架构协议与可证伪实验标准。

---

## 1. 北极星目标与能力代差解剖（`DeepSeek-V4.1-Flash` $\to$ `GPT-6.3 Astra`）

### 1.1 目标标尺：`GPT-6.3 Astra` 的工程能力画像
`GPT-6.3 Astra`（OpenAI 2026 年 12 月旗舰推理模型）在重度 Agentic 软件工程与长程推理基准上确立了当前行业前沿基线：
- **Terminal-Bench 4.1**：`67.3%`（端到端环境操作、诊断与长程修复）
- **FrontierCode-AA 2.0**：`48.4%`（高难度多文件跨模块软件工程）
- **Vals Code Migration v1.1**：`89.6%`（复杂约束下的系统级代码迁移）
- **核心特征**：可调节高推理深度（Medium/High/Xhigh）、长程上下文一致性保持（Persistent Reasoning）、在测试不完备时主动验证隐式契约、极高的单次提交可信度（Pass@1）。

### 1.2 能力代差分解表
在 V2 的 16–20 文件且公开测试完备的基准上，原生 `DeepSeek-V4.1-Flash + ReAct` 已经能够达到 100% 通过率——这说明 V2 基准尚未触及 `Flash` 与超旗舰之间的真实断层。两者真正的差距集中在以下 5 个维度：

| 差距维度 | `GPT-6.3 Astra` 级超旗舰表现 | `DeepSeek-V4.1-Flash` 典型失效模式 | JEPA + 世界模型搜索的可弥补度 |
| :--- | :--- | :--- | :--- |
| **1. 隐式不变量与无测试边界** | 即使仓库只有冒烟测试，也能心智推演并发竞态、幂等冲突、原子回滚与边界值 | **“公开测试幻觉（Public Mirage）”**：公开测试一绿即停，踩中隐藏边界与契约退化 | **极高**：反事实探针主动生成证伪输入 + 潜空间能量头把关 |
| **2. 长视距规划（15–40 步）** | 跨多文件改动全程保持架构不变量与全局依赖约束 | 步数拉长后发生目标漂移，“修东墙拆西墙” | **极高**：H-JEPA 宏观里程碑锁定全局不变式，约束微观编辑 |
| **3. 非近视根因推理与回溯** | 发现假设错误时及时止损，切换结构性方案 | 陷入局部症状补丁（Symptom Patch），在死胡同上不断叠加特判 | **高**：多步影子 Beam/MCTS 搜索 + 高惊奇度快照回溯 |
| **4. 行动前状态推演直觉** | 落笔前已评估高扇入模块的级联副作用 | 先写入、后靠外部报错试错，浪费轮次与上下文 | **中高**：连续潜空间预测器 $P_\phi$ 零代码运行预演 + 能量剪枝 |
| **5. 极冷门长尾先验 / 原创数学直觉** | 参数规模内蕴含深厚冷门领域与前沿理论知识 | 基座未见过的冷门协议或极深奥推导易卡壳 | **低（基座物理天花板）**：世界模型搜索无法凭空创造不存在的参数知识 |

### 1.3 核心科学假设（Pass@K $\to$ Pass@1 折叠杠杆）
`DeepSeek-V4.1-Flash` 拥有显著优于旗舰模型的低延迟与低成本吞吐优势，且大量复杂任务中，正确思路已经存在于其条件分布的 **Pass@8 / Pass@16** 中。
**核心假设**：通过 **H-JEPA 分层约束 + 反事实世界探针 + 潜空间能量引导的多分支测试时搜索（Test-Time World-Model Search）**，能够把 `DeepSeek-V4.1-Flash` 原本分散在多次采样中的工程能力，稳定收敛为接近 `GPT-6.3 Astra` 的 **Pass@1 可靠性**，在可验证工程领域消除 **75%–85%** 的代差。

---

## 2. Code-JEPA 正式数学规范

不同于传统自回归语言模型“在 Token 空间自说自话”的思维链，Code-JEPA 将代码仓库抽象为可预测、可评估能量的演化系统。

### 2.1 状态编码器 $E_\theta$ 与抽象潜状态 $z_t$
给定步 $t$ 的仓库快照 $s_t$，编码器 $E_\theta(s_t) \to z_t \in \mathbb{R}^d$ 提取不依赖表面格式噪音的紧凑表征，由以下正交子向量拼接并经投影头映射至统一潜空间：
1. **结构拓扑特征 $h_{\text{topo}}(s_t)$**：模块 AST 符号表、函数/类签名哈希、跨文件调用图邻接统计（Fan-in / Fan-out 中心度、强连通分量、局部目标子图距离）。
2. **语义与契约状态特征 $h_{\text{contract}}(s_t)$**：文档契约关键字、异常类型分布、原子性/幂等性/持久化/边界检查结构模式。
3. **验证与失败签名特征 $h_{\text{diag}}(s_t)$**：公开测试状态向量、堆栈追踪异常类型、最近一次修改的 AST Diff 粒度特征（增删分支数、循环深度变化、异常捕获变化）。

在 V3 阶段 $E_\theta$ 输出高信息密度的结构化张量；在 V4 阶段 $E_\theta$ 为可端到端训练的 MLP / 图投影网络，输出连续向量 $z_t \in \mathbb{R}^d$（如 $d=128$ 或 $256$）。

### 2.2 动作表示 $a_t$
单步或宏步编辑动作 $a_t$ 编码为动作特征向量 $\phi_a(a_t)$：
- `target_files` 及其结构拓扑权重（受影响符号数与最大 Fan-in）；
- `ast_delta_signature`（新增/修改/删除的函数、条件分支、异常抛出、锁/状态变更数量）；
- `macro_intent`（探索/根因定位/局部修补/全局重构/回滚）。

### 2.3 连续潜空间转移预测器 $P_\phi$
预测器仅在抽象潜空间中进行“心智预演”，不生成原始代码 Token：
$$\hat{z}_{t+1} = P_\phi(z_t, \phi_a(a_t), z_{\text{macro}})$$
其中 $z_{\text{macro}}$ 为 H-JEPA 上层提供的当前阶段里程碑约束向量。

### 2.4 LeJEPA / LeWorldModel 双项防坍缩损失（无需 EMA 目标编码器）
为避免神经网络直接学出“所有状态映射为同一个常数向量”的平凡解，采用两项极简且数学可证的防坍缩目标：
$$\mathcal{L}_{\text{JEPA}}(\theta, \phi) = \mathbb{E}_{(s_t, a_t, s_{t+1})} \left[ \| P_\phi(E_\theta(s_t), a_t) - \text{sg}(E_\theta(s_{t+1})) \|_2^2 \right] + \lambda \cdot \mathcal{L}_{\text{SIGReg}}(Z)$$
其中 $\text{sg}(\cdot)$ 表示 Stop-Gradient；对于一个批次潜表征矩阵 $Z \in \mathbb{R}^{B \times d}$（按维中心化为 $\tilde{Z} = Z - \bar{Z}$，协方差矩阵 $C = \frac{1}{B - 1}\tilde{Z}^\top \tilde{Z}$），**SIGReg（Sketched / Spectral Isotropic Gaussian Regularization）** 正则项为：
$$\mathcal{L}_{\text{SIGReg}}(Z) = \underbrace{\|\bar{Z}\|_2^2}_{\text{零均值}} + \alpha_v \underbrace{\sum_{j=1}^{d} \big(\text{Var}(Z_{:,j}) - 1\big)^2}_{\text{单位方差防收缩}} + \alpha_c \underbrace{\sum_{i \neq j} C_{ij}^2}_{\text{各向同性去相关}}$$
配合随机正交切片投影（Sliced 1D Gaussianity / Kurtosis 对齐），确保潜空间各向同性分布且保持高 **有效秩（Effective Rank）**：
$$\text{EffRank}(Z) = \exp\!\left(-\sum_{k=1}^{d} p_k \log p_k\right), \quad p_k = \frac{\sigma_k(C)}{\sum_m \sigma_m(C)}$$
当有效秩出现陡降时立即报警坍缩。

### 2.5 Fork-JEPA 成对反事实能量 Critic $E_\psi$
在影子沙盒并行分支中，同一基准状态 $s_t$ 常常产生“表面都能跑通基础检查，但一个满足隐式契约 $a^+$、另一个破坏隐藏不变量 $a^-$”的**同源正负对** $(z_t, a^+, a^-)$。
能量头 $E_\psi(\hat{z}_{t+1}, z_g) \to \mathbb{R}_{\ge 0}$ 使用边际排序损失（Margin Ranking Loss）训练，直接惩罚隐式回归：
$$\mathcal{L}_{\text{rank}}(\psi) = \mathbb{E}_{(z_t, a^+, a^-, z_g)} \left[ \max\!\big(0,\; m + E_\psi(P_\phi(z_t, a^+), z_g) - E_\psi(P_\phi(z_t, a^-), z_g)\big) \right]$$

### 2.6 三元耦合世界总能量函数
系统判定一次候选修改是否优于当前状态、是否值得保留，由三元耦合能量决定（越低越好）：
$$E_{\text{total}}(\hat{s}_{t+1}, g) = w_{\text{pub}} E_{\text{pub}}(\hat{s}_{t+1}) + w_{\text{cf}} E_{\text{cf}}(\hat{s}_{t+1}, \mathcal{P}_{\text{cf}}) + w_{\text{lat}} E_\psi(\hat{z}_{t+1}, z_g)$$
- $E_{\text{pub}}$：公开测试退化与失败惩罚（出现旧通过测试回归时施加硬惩罚 $+\infty$ 或高阈值一票否决）；
- $E_{\text{cf}}$：反事实世界探针集 $\mathcal{P}_{\text{cf}}$ 的证伪失败率与不变量违规罚分；
- $E_\psi(\hat{z}_{t+1}, z_g)$：连续潜空间能量头给出的隐式回归风险预测。

### 2.7 惊奇度信号（Surprise）与在线巩固
实际落盘或验证后，观测真实后继态 $s_{t+1}$ 与实际结果 $E_{\text{actual}}$，计算双重惊奇度：
$$\Delta_t = \| E_\theta(s_{t+1}) - \hat{z}_{t+1} \|_2 + \alpha \left| E_{\text{actual}} - E_{\text{pred}} \right|$$
- 若 $\Delta_t \ge \tau_{\text{rollback}}$：立即触发分支回滚或树搜索剪枝；
- 若出现“低预测能量但高实际惊奇度”（即漏报了隐式边界），该轨迹自动标记为 **Hard Negative** 存入回放缓冲与因果记忆库，用于后续在线蒸馏与探针库增强。

---

## 3. 架构演进路线（V2 $\to$ V3 $\to$ V4 $\to$ V5）

| 版本 | 状态表征与编码器 | 预测与评估机制 | 搜索与规划深度 | 记忆与进化 | 目标里程碑 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V2（现状）** | AST 符号图 + Goal 局部子图压缩 | 规则门控 + 单步影子跑仓库既有 `unittest` | 单步贪心 (`shadow_fork_apply`) | 静态 JSONL 轨迹与规则记忆 | 提速 1.95x，减少 47.6% 步数 |
| **V3（R2 阶段）** | 符号图 + 显式不变量契约向量 | **公开测试 + 反事实探针 $\mathcal{P}_{\text{cf}}$ + 影子沙盒** | **H-JEPA 宏观里程碑 + 多步 Beam/Tree 搜索与快照回溯** | 反事实失败模式抽取 | 在 R1 隐藏测试基准上实现大幅跃升 |
| **V4（R3 阶段）** | **连续潜向量 $z_t = E_\theta(s_t) \in \mathbb{R}^d$** | **神经 $P_\phi$ + SIGReg + Fork-JEPA 能量 Critic $E_\psi$** | 潜空间能量先验剪枝 + 精选高价值分支进沙盒 | 离线训练 + 隐式回归盲测 AUROC 验证 | 实现真 JEPA 潜空间预测 |
| **V5（长期）** | 跨仓库统一代码世界编码器 | 潜空间推演为主、沙盒抽检为辅 | 自适应动态预算分配（类 Astra Effort 控制） | 高惊奇度在线蒸馏（Surprise Distillation） | 逼近 `GPT-6.3 Astra` 综合水准 |

### 3.1 H-JEPA 分层长视距规划与回溯伪代码（V3/V4 核心引擎）

```text
输入: 仓库初始状态 s_0, 任务目标 goal, 不变量契约 I, 最大探索预算 B
初始化:
  1. 提取抽象世界图与重点子图; 生成独立反事实探针集 P_cf(s_0, goal, I)
  2. Macro-JEPA 生成全局架构里程碑计划 M = [m_1, m_2, ..., m_K]
     (每个里程碑 m_k 绑定目标模块子集、前置依赖顺序与不可破坏契约)
  3. 初始化搜索束 Beam = [(s_0, z_0, E_total(s_0), history=[])]

for step = 1 .. MaxMacroSteps:
  candidate_states = []
  for (s, z, E_cur, hist) in Beam:
    # A. 仅在局部聚焦简报与当前里程碑 m_k 约束下生成 K 个差异化补丁方案
    actions = FlashCoder.propose_diverse_forks(s, m_k, failed_counterexamples, K=3)

    # B. 若 V4 潜空间预测器可用，先在潜空间低成本过滤明显高能量坏分支
    for a in actions:
      z_hat = P_phi(z, a)
      E_lat = E_psi(z_hat, z_goal)
      if lat_pruning_enabled and E_lat > tau_prune:
        continue

      # C. 影子沙盒隔离执行: 公开测试 + 反事实探针 P_cf
      s_next, pub_res, cf_res = ShadowSandbox.evaluate(s, a, P_cf)
      E_next = w_pub * E_pub(pub_res) + w_cf * E_cf(cf_res) + w_lat * E_lat
      surprise = compute_surprise(E_theta(s_next), z_hat, E_next, E_lat)

      # D. 硬约束: 禁止任何公开测试回归; 高惊奇度记录负样本
      if pub_res.has_regression:
        record_hard_negative(s, a, reason="public_regression")
        continue
      if pub_res.all_passed and not cf_res.all_passed:
        record_hard_negative(s, a, reason="public_mirage_caught_by_cf")

      candidate_states.append((s_next, E_theta(s_next), E_next, hist + [(a, cf_res.failures)]))

  if candidate_states is empty:
    # 触发回溯: 回退到上一个低能量历史快照，并注入失败反例切换思路
    Beam = SnapshotStack.backtrack_and_replan(MacroPlanner, failure_trace)
    continue

  # 保留总能量最低的 Top-W 状态进入下一束，若出现全部反事实与公开测试全绿则收敛落盘
  Beam = select_top_w(candidate_states, W=beam_width)
  if Beam[0].pub_passed and Beam[0].cf_passed:
    return apply_winning_snapshot(Beam[0].s)
```

### 3.2 反事实探针的“防自举循环论证”协议（Anti-Circularity Protocol）
如果让同一个弱模型“自己改代码，再自己写个测试自夸通过”，极易陷入“自己出题自己考、共同盲区漏检”的伪验证。Code-JEPA V3 强制执行以下隔离规则：
1. **信息源正交**：探针生成器 $G_{\text{cf}}$ **严禁读取候选补丁的具体实现代码**；它只能读取：① 函数原始签名与 AST 类型注解；② 仓库 Docstring 契约规范；③ 下游真实调用方（`services/`）的调用形态；④ 任务不变量与历史失败签名。
2. **基于领域公理的生成器模板（Axiomatic Probe Families）**：优先针对软件工程高频隐式失效族自动实例化测试：
   - **冲突与幂等族**：同 Key 同参数重复请求 vs 同 Key 异参数冲突检测；
   - **失败原子性与非污染族**：前置条件满足 $\to$ 中途抛异常/失败 $\to$ 校验状态无脏写、锁/Key 未被污染、重试可恢复；
   - **图与隔离族**：环检测前置性、钻石依赖消歧、快照隔离不可见后发提交、写-写冲突全体回滚；
   - **代数不变量与属性随机检验（Property-Based）**：守恒律（总余额守恒）、单调性（缓存容量上限与统计一致）、幂等律、边界极限（0、负值、空串、多级前缀碰撞、未知角色失败闭合 Fail-Closed）。
3. **差分执行**：用反事实探针同时测试修改前 $s_t$ 与修改后 $\hat{s}_{t+1}$，明确区分“新引入回归”与“原有未修复缺陷”。

---

## 4. 可证伪实验与评估协议

### 4.1 严禁作弊与防泄露原则
- Agent 在执行期间**绝对不可见** `hidden_tests/` 目录，任务描述与不变量中不得直接泄露隐藏测试的具体输入样本或断言数字；
- 仅在 Agent 宣布完成或步数耗尽后，评测脚本才向临时沙盒注入 `hidden_tests/` 并运行 `python -B -m unittest` 进行独立裁决。

### 4.2 核心量化指标体系
1. **Hidden Test Pass Rate（隐藏测试全通过率 — 第一黄金指标）**：衡量真实工程交付质量，对标旗舰模型的 Pass@1 可靠性；
2. **Public Mirage Rate（公开测试幻觉率）**：$\mathbb{P}(\text{Public Pass} \land \neg \text{Hidden Pass})$，直接度量模型被残缺测试“哄骗停手”的程度；
3. **Hidden Assertion Score**：隐藏测试逐条通过百分比（观察部分修复与深度改进）；
4. **效率与算力账本**：总步数、Coder LLM 调用次数、影子拒绝/拦截次数、总耗时与总费用；
5. **（V4 神经 JEPA 专属）Blind Regression AUROC & Effective Rank**：
   - 在**完全屏蔽隐藏测试**时，仅靠 $E_\psi(\hat{z}_{t+1}, z_g)$ 对影子分支预测“是否破坏隐藏测试”的排序能力（AUROC）；
   - 有无 $\mathcal{L}_{\text{SIGReg}}$ 下的潜空间 $\text{EffRank}(Z)$ 对比曲线。

### 4.3 R1 阶段基线校准门槛（Calibration Gate）
在进入 V3 架构开发前，必须先跑通 R1 隐藏测试基准：
- **预期与准入门槛**：5 道多模块 Frontier-Hard 题目的参考解答必须达到 **100% Public & Hidden 通过**；同时原生 `DeepSeek-V4.1-Flash + ReAct` 在严格隐藏测试上的全通过率应落在 **$\le 40\%$（0/5 至 2/5）** 且暴露明显的 **Public Mirage**。若基线仍然轻松拿到 80%+，则说明基准难度不足以衡量通往 `GPT-6.3 Astra` 的台阶，必须继续加难后再进入 R2。
