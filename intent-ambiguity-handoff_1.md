# Intent Ambiguity 项目：对话交接文档

> 来源：2026-11-22 在 Claude app 里的一次讨论。这是整理后的交接稿，不是逐字记录。
> 用途：作为 Claude Code session 的起始 context。
> 注意：文中所有示例数字（相似度、概率、熵）都是为演示编的，不是实验结果。

## 1. 项目目标

做 query understanding：对 user intent 建模，从而**量化 query 的 ambiguity**。

核心定义（用户提出）：ambiguity 的本质是 **context-conditioned 的熵**，即 H(Z | query, context)，Z 是 intent。

要求：计算要 smooth、准确、高效，方法上最好 novel。准确最重要。

## 2. 当前方案（讨论收敛后的版本）

落地任务选 **text-to-SQL**。理由：intent 有形式化定义（一条 SQL 的等价类），intent space 封闭，有现成 benchmark。

### 2.1 Intent space：按维度组织的基底（用户提出的方向）

- 把 SQL 分解成元模板。所有 query 是基底的组合。
- 基底分成若干**维度**。**维度内互斥，维度间可自由组合**。
- 一个完整 intent = 每个维度各选一个。

示例（表 `orders`，列 `amount`、`order_date`、`ship_date`）：

| 维度 | 选项 |
|---|---|
| 按哪个日期筛选 | 下单日期 / 发货日期 / 不筛选 |
| 统计粒度 | 总计 / 按客户 / 按月 |
| 统计什么 | 金额总和 / 订单数量 / 平均金额 |

### 2.2 匹配方式：embedding match（用户明确要求）

- **不让模型输出概率，不做多次采样。**
- 离线：每个基底配一句标准描述，做 embedding，存起来。
- 在线：query 做 embedding，和各基底算相似度。
- 每个维度内部：权重 = softmax(相似度 / τ)。τ 是唯一要调的参数，用标注数据定。
- 每个维度单独算熵。总 ambiguity = 各维度熵之和。

### 2.3 歧义 vs 叠加的判定（用户提出的规则）

- **互斥的多个基底同时得分高 → ambiguous。**
- 不互斥的多个基底同时得分高 → 多 intent 叠加。
- 各维度各有一个明确高分 → 正常的组合 intent，不是歧义。

示例：
- "上个月的订单总额"：日期维度上 下单日期 0.55 / 发货日期 0.43 → 歧义，且定位在日期维度，可直接生成澄清问题。
- "上个月的订单总额和数量"：总额与数量是叠加；日期维度仍有歧义。一句话可以同时是两者。

流程顺序：**先拆分叠加，再对每个子 intent 算 ambiguity**。顺序反了会把叠加误判成高歧义。

## 3. 设计时要注意的点（Claude 的建议，尚未验证）

1. **哪些维度互斥是设计决定。** "订单总额和数量"两个都要；"分别按下单日期和发货日期统计"也是。建议每个维度加显式选项"多个都要"。
2. **每个维度必须穷尽。** 要有"不涉及"选项，否则 softmax 会在不相关选项里强行分配权重，产生虚假的熵。
3. **互斥必须是语义互斥。** 同义的基底（"金额总和"与"销售额合计"）放在同一维度会制造假歧义。可用执行结果检查并合并。
4. **维度之间不完全独立。** 选了"按客户"后可选列会变。熵直接相加有偏差。第一版可先忽略。
5. **通用 embedding 可能分不开同维度的选项。** 两句描述只差一两个词时向量几乎重合。大概率要微调：把同维度的其他选项当 hard negative。
6. **区分"离好几个都近"和"离谁都远"。** 前者是歧义；后者是超出数据库范围，看最高相似度是否很低。
7. **熵要在执行语义层面算。** JOIN 与子查询、IN 与 EXISTS 是同一 intent。候选 SQL 执行后结果相同的应合并。最好在多份数据库实例上执行，避免碰巧相同。
8. **"模型拿不准"不等于"用户有歧义"。** 两者要分开打分（参考 CLUES）。
9. **值类的歧义不在模板里。** "最近"是几天、"top"按什么排，候选不是闭集，要单独处理。

### 叠加 vs 歧义的补充判据（Claude 提出，备选）

- **证据是否重叠**：词级别匹配（late interaction）。各 intent 靠不同的词匹配上 → 叠加；争夺同一段文字 → 歧义。
- **残差测试**：从 query 向量减去最匹配 intent 解释掉的部分，剩余还能匹配第二个 → 叠加；基本不剩 → 歧义。等价于比较重建误差：只用 A、只用 B、同时用 A 和 B。三者差不多 → 可替代 → 歧义；同时用明显更好 → 互补 → 叠加。

## 4. 讨论过但目前搁置的方向

| 方向 | 内容 | 状态 |
|---|---|---|
| Bayesian inversion | p(z\|q,c) ∝ p(z\|c) · p_LLM(q\|z,c)^α，用 token logprob 给 likelihood 打分 | 用户认为 prior 不扎实，搁置 |
| LLM attention 读出 | intent space 作为前缀，一次前向，读 query 对各 intent 的 attention | 用户提出；可作为 embedding match 之后的增强 |
| 可训练 pointer head | 冻结 LLM，在 hidden state 上训一个小的 pointer 层，用 KL 对齐真实分布 | Claude 建议；需要带分布标签的数据 |
| Prototype soft token | K 个 prototype 向量作为 soft token 输入 LLM | Claude 建议；未采纳 |
| Similarity-sensitive entropy | H_K = −Σ pᵢ log Σⱼ Kᵢⱼ pⱼ，避免硬聚类 | 在维度化设计下，由"语义互斥 + 执行合并"部分替代 |

## 5. 未决问题

1. 基底是**手工设计**还是**从现有 SQL 数据自动归纳**？（手工更干净但难迁移；归纳相反。）
2. 有没有真实 query log 或行为数据？
3. 能否拿到模型的 token logprobs / hidden states？（决定 attention 与 pointer head 路线是否可行。）
4. 表和列很多时，基底数量如何控制？（建议：骨架与列描述分开匹配。）
5. 维度间依赖如何建模？

## 6. 建议的第一批实验

1. **最小可行实验**：现成 embedding 模型 + 手工基底，在 AMBROSIA 上跑，看歧义 query 与明确 query 的熵能否分开。分不开则说明必须微调。
2. **三分类测试**：单一明确 / 叠加 / 歧义。歧义样本用 AMBROSIA 和 AmbiQT；叠加样本可参考 MixATIS、MixSNIPS（**凭记忆，未核实**）。
3. **定位能力**：维度级的熵能否指到标注的歧义来源。
4. **Baseline**：采样 + 执行聚类；INTENT-SIM；CLUES。
5. **评估指标**：除 ambiguous/unambiguous 的 AUROC 外，与人工标注的解读分布比较熵的 rank correlation。

## 7. Novelty 判断（搜索不穷尽，动手前需再查）

- 用 SQL 结构做不确定性估计已有先例（SCF、节点级估计），但目标是"SQL 对不对"，不是"intent 分布是什么"。
- CLUES 做了 ambiguity 与 instability 的分解，是最直接的对比对象。
- "维度化互斥基底 + embedding match + 按维度的熵 + 执行等价合并"这个组合没有搜到。

## 8. 参考文献

### Ambiguity 量化与不确定性分解
- INTENT-SIM (Zhang & Choi), Clarify When Necessary: https://arxiv.org/pdf/2311.09469
- Input Clarification Ensembling (Hou et al., ICML 2024): https://arxiv.org/abs/2311.08718
- Spectral Uncertainty (AAAI 2026): https://arxiv.org/pdf/2509.22272
- From Answers to Interpretations (2026-09): https://arxiv.org/pdf/2609.04543
- Detect Before You Disambiguate (AACL 2026): https://aclanthology.org/2026.aacl-long.256.pdf
- AU-Probe: https://arxiv.org/pdf/2601.17284
- Kernel Language Entropy (NeurIPS 2024): https://arxiv.org/abs/2405.20003
- Reasoning about Intent for Ambiguous Requests: https://arxiv.org/pdf/2511.10453

### 澄清与决策
- CLAMBER: https://arxiv.org/abs/2405.12063
- ClarifyMT-Bench: https://arxiv.org/html/2512.21120
- SAGE-Agent / ClarifyBench: https://arxiv.org/html/2511.08798
- Knowing but Not Showing (Su & Cardie, 2026-05): https://arxiv.org/abs/2605.25284
- RSA 视角的 clarify-or-commit: https://arxiv.org/pdf/2601.06407
- CLIPS（LLM 做 likelihood 的 goal inference）: https://arxiv.org/pdf/2402.17930

### IR 传统
- Unsupervised Question Clarity Prediction: https://arxiv.org/pdf/2208.04882
- Zef-CNP: https://arxiv.org/abs/2503.00179

### Attention 作为相关性信号
- ICR, Attention in LLMs Yields Efficient Zero-Shot Re-Rankers (ICLR 2025): https://arxiv.org/abs/2410.02642
- QRHead (EMNLP 2025): https://arxiv.org/abs/2506.09944
- CoRe heads: https://arxiv.org/abs/2510.02219

### Intent 表征
- GEN Encoder（点击日志弱监督）: https://arxiv.org/abs/1907.10710
- NMIR, Learning Multiple Intent Representations (CIKM 2021): https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=1441
- MRL, Multivariate Representation Learning: https://arxiv.org/pdf/2304.14522

### Text-to-SQL ambiguity
- AMBROSIA (NeurIPS 2024 D&B): https://arxiv.org/abs/2406.19073
- AmbiQT (Bhaskar et al., 2023)（未取到链接）
- CLUES（ambiguity vs instability）: https://arxiv.org/abs/2602.12015
- CLARITY (ACL 2026 industry): https://arxiv.org/html/2604.22313
- Sub-clause Frequency 校准: https://arxiv.org/abs/2505.23804
- Node-Level Uncertainty in LLM-Generated SQL: https://arxiv.org/pdf/2511.13984
- 黑盒 ambiguity 检测（VLDB 2026 AIDB workshop）: https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf
- BIRD-INTERACT: https://arxiv.org/pdf/2510.05318
- AmbiSQL: https://arxiv.org/html/2508.15276
