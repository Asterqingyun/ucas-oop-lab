# Mandol 融合索引增强（方向 2.2）— 最终报告

> 本页是**唯一的主文档**，覆盖最终交付：**生产改动（P1–P6）**、**四个实验（E1–E4）**，
> 以及作为 E4 证据来源的 **QA 端到端两代评测（Q0/Q1/Q1c/Q2）**。
> 数字全部来自冻结产物与离线重算工具（`tools/build_*.py`），`tools/final_acceptance.py`
> 会离线重算并逐字段比对（§7）。
> **conv-26 始终是开发集**，conv-30/41/42 是确认集，两类数字分开报。
> 逐轮细节、日志与实现见各专项报告与 `p001/`（§8 索引）——本页只放结论与口径。

---

## 0. 一页结论

1. **生产侧交付了 6 处窄改动（P1–P6）**：条件树协议贯通、Plan 保真、递归执行与 trace、
   post-filter 的 fetch 下限、`speaker` 入属性词表、**取消 in-filter（路由改为单阈值 T 的 Pre/Post）**。
   每处都有独立补丁、测试与 oracle 对账（249/249 测试、70/70 oracle、等价性 6/6）。
2. **E1（硬条件检索能力）**：给定正确条件，增强臂在 K=50 上 R@50 **0.2404 → 0.7000**、
   Purity **0.3363 → 1.0000**、RER **0.4212 → 0.9989**（shortfall 0 → 1）。
3. **E2（过滤策略与阈值）**：9 个阈值行里 `[0.20, 0.50]` 完全平坦（R@50 0.7000、RER 0.9989、
   shortfall 1）；**动态路由相对"总是 pre-filter"没有被测出任何质量或效率收益**
   （R@1/5/10 完全相同、R@50 差 −0.0002、e2e P50 差 <1%）；always-post 明显更差（浅池）。
4. **E3（条件解析质量）**：规则解析器触发 91.9%、**保留 83.3% 标注证据**、整题丢证 20.3%、
   候选缩 55.3%；**LLM 解析器（忠实抽取）更激进也更伤证据**（98.1% / 77.7% / 23.3% / 60.0%）；
   **加了"弃证感知"要求后回到规则解析器的水平**（87.9% / **83.1%** / **19.9%** / 53.3%），
   且只做减法（0 题新增条件）。
5. **E4（端到端 QA）**：确认集宏平均 Acc@1 —— D0 0.5430 / **D1 0.6250** / D2 0.6090 / D3 0.6152。
   配对差分：D1−D0 **+0.0914**（不跨 0）；**D2−D1 −0.0093、D3−D1 −0.0066、D3−D2 +0.0026
   （三个 CI 全部跨 0 ⇒ 两个 LLM 臂与规则解析器打平）**；D2−D0 +0.0821、D3−D0 +0.0848。
6. **不能宣称的**：不能宣称复合条件层在端到端 QA 上带来整体提升；不能宣称动态路由有价值；
   不能把 E3 的改进说成 E4 的改进（E3 修好了证据保留，QA 收益不显著）；
   不能跨会话比较 A0 的绝对指标。

---

## 1. 生产改动（P1–P6）

| 轮 | 提交 | 改动 | 关键验证 |
|---|---|---|---|
| **P1** | `2946578` | `Constraint` 树改为**协议遍历**（`is_composite/children/walk/leaves`），复合节点不再继承基类 | 测试 208 → 211；oracle 70/70 不变 |
| **P2** | `50ed92c` | `Plan` **如实保留条件树**（不再压平）：63 条平坦 / 7 条递归 | oracle 分布逐字不变 |
| **P3** | `5592c32` | 嵌套结构进入**执行与 trace**；`opaque` 集合段求值 6 条（全部来自 `Not` 包装） | 路由与 P2 一致 |
| **P4** | `4ac37c9` | post-filter 的 fetch 下限 `post_fetch_depth(top_k, over_fetch, universe)`；`POST_FETCH_FLOOR_MULTIPLIER = 4` | A1_auto R@50 0.6880 → **0.7000**，shortfall 13 → **1** |
| **P5** | `614cd64` | `DEFAULT_ATTRIBUTES` 加 `speaker` | 8 套测试 245 → **249**；`AttrCond("speaker",…)` 从**静默空集**变为可用 |
| **P6** | `7b1f8c9` | **取消 `in_filter`**：`PRE_FILTER_MAX`/`POST_FILTER_MIN` + 三档 → **`ROUTING_THRESHOLD = 0.3` + 两档**；`FilterRouting` 5 值 → 4 值；`Plan.pre_filter_max/post_filter_min` → `routing_threshold` | 等价性 **6/6**（§2.1）；测试 249/249；oracle 70/70 |

**P5 的两个重要决定**（都写在代码注释里）：

- 未索引属性 + `MissingPolicy.EXCLUDE` = **空候选集且不报错**——这是 `speaker` 缺失长期没被发现的原因，
  现在有一条测试钉住这个危险行为。
- **故意不把 `speaker` 镜像进** `tools/build_constraint_queries.ATTRIBUTE_SOURCES`：
  那张表被 `generate()` **枚举**，加进去会**静默改写此前三轮的查询集与路由**。

---

## 2. 检索侧：E1 与 E2（70 条合成条件查询，conv-26）

### 2.1 P6 的等价性（先证明"取消 in_filter"不改任何执行）

`tools/verify_routing_collapse.py`（6/6）：从冻结的 70 条 per-tower 记录重算两种规则的标签 ——
**post 集合相同（23）、估计 post 集合相同（34）、被改标签的恰好是那 47 条 `in_filter`、
`routing_changed` 仍是 15 条、`plan_over_fetch` 逐条不变、每条查询走的 `Executor.run` 分支不变**。
合并宇宙下的分布同时由 `1 pre / 65 in / 4 post` 变为 **`66 pre / 4 post`**。

> 为什么可以删：在这套代码里 `pre` 与 `in` 是**同一次调用**（一次 scoped 搜索，`candidate_uids` 下推），
> 第二个常量只是给一个改不了的行为贴标签。

**E1 复跑对账**（用最终 P4+P6 代码重跑 `run_routing_experiment.py`，产物 `experiments/e1_rerun/`）：
`A2_scoped` 与冻结 **70/70**、`A1_auto`（复跑=最终生产）与冻结 `A1c_floor200` **70/70**、
`A3_post_F200/F500` **各 70/70**、与冻结 **pre-P4** 的 `A1_auto` 差 17 条（正是 4K 下限救回的那些）、
630 行路由标签里**没有 `in_filter`**、复跑出的 E1 表与下表**逐位相同**。

### 2.2 E1：硬条件检索能力（最终生产配置）

`baseline = A0_legacy`（无硬条件），`enhanced = A1c_floor200`（= P4 的 4K 下限 + P6 单阈值 T=0.30 的生产行为）。

| K | Baseline Recall | Enhanced Recall | Baseline Purity | Enhanced Purity | Baseline RER | Enhanced RER |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0090 | **0.0653** | 0.4143 | **1.0000** | 0.4143 | **1.0000** |
| 5 | 0.0479 | **0.2407** | 0.4029 | **1.0000** | 0.4029 | **1.0000** |
| 10 | 0.0895 | **0.3834** | 0.4029 | **1.0000** | 0.4057 | **1.0000** |
| 50 | 0.2404 | **0.7000** | 0.3363 | **1.0000** | 0.4212 | **0.9989** |

`shortfall` 0 → **1**；实测路由 **47 `pre_filter` + 23 `post_filter`**。

> **口径**：`Purity@K = |top-K ∩ GT| / min(K, returned)`（返回项里合格的比例）。
> 70 条里有 **36 条 |GT| < 50**，此时 `precision@K`（分母恒为 K）会把"没有那么多合格项可返回"
> 记成"混进了不合格项"（enhanced 的 K=50：purity **1.0000** vs precision **0.6646**）。两个口径都算、分别存放。

### 2.3 E2：过滤策略与路由阈值消融

每条查询一次强制 pre（`A2_scoped`）+ 一次强制 post（`A3_post_F200`，F=4K=200），
按阈值对**实测**择性二选一；耗时取各臂 3 轮记录。

| T | #pre | R@1 | R@10 | R@50 | RER@50 | short | set P50 | e2e P50 | e2e P95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0 | 0.0631 | 0.3122 | 0.5673 | 0.8653 | 34 | 0.484 | 651.0 | 1786.8 |
| 0.02 | 11 | 0.0649 | 0.3566 | 0.6167 | 0.9147 | 25 | 0.471 | 652.6 | 1786.8 |
| 0.05 | 26 | 0.0649 | 0.3797 | 0.6735 | 0.9715 | 13 | 0.474 | 647.4 | 1786.8 |
| 0.10 | 35 | 0.0653 | 0.3834 | 0.6973 | 0.9958 | 6 | 0.488 | 650.6 | 1786.8 |
| 0.20 | 45 | 0.0653 | 0.3834 | 0.7000 | 0.9989 | 1 | 0.481 | 650.6 | 1778.3 |
| **0.30** | 47 | 0.0653 | 0.3834 | 0.7000 | 0.9989 | 1 | 0.481 | 650.6 | 1778.3 |
| 0.50 | 56 | 0.0653 | 0.3834 | 0.7000 | 0.9989 | 1 | 0.495 | 650.6 | 1778.9 |
| 0.70 | 63 | 0.0653 | 0.3834 | 0.7002 | 1.0000 | 0 | 0.495 | 657.6 | 1777.5 |
| 1.00 | 70 | 0.0653 | 0.3834 | 0.7002 | 1.0000 | 0 | 0.495 | 657.6 | 1778.9 |

**自校验**：`T=0.30` 那一行与生产臂 `A1c_floor200` **逐位一致 70/70**（其余八行因此可信）；
`T=0` 恒 post、`T=1` 恒 pre 按构造成立。

**结论（对动态路由不利，如实记录）**：相对 always-pre，动态路由的 R@1/R@5/R@10 **完全相同**、
R@50 低 **0.0002**（1 条查询）、多 1 条 shortfall；e2e P50 差 **<1%**（647–658 ms），
`set_phase` 仅 0.47–0.50 ms（占 e2e 0.07%）。always-post 明显更差（R@50 0.5673、34 条 shortfall），
**损失来自浅池不是机制**。
**边界**：单会话、70 条、每塔 484/680/226 的小库、单机预热 3 轮 —— 十万级库上需重测。

---

## 3. QA 端到端：E3 与 E4

### 3.1 E3：条件解析质量（755 条有标注证据的问题）

755 = conv-26 197 + conv-30 105 + conv-41 193 + conv-42 260。
TR=#{给出硬条件}/N；ERR=Σ|G∩C|/Σ|G|；EER=#{|G∩C|=0}/N；CRR=mean(1−|C|/|U|)（放弃过滤时 C=U）。

| 解析方法 | TR | ERR↑ | EER↓ | CRR↑ |
|---|---:|---:|---:|---:|
| C0 无条件 | 0.0% | 100.0% | 0.0% | 0.0% |
| C1 规则解析器（`qa-parser-v1`） | 91.9% | **83.3%** | 20.3% | 55.3% |
| C2 LLM 解析器（忠实抽取） | 98.1% | 77.7% | 23.3% | **60.0%** |
| **C3 LLM 解析器（弃证感知）** | 87.9% | 83.1% | **19.9%** | 53.3% |

**C3 是用户提出的那条要求**：对每条准备提取的条件，先判断"是否存在不满足该条件、
但仍能正确回答问题的记忆"；存在或拿不准就不许当硬条件，必要时返回空条件 —— **只改解析器一侧**。
结果：**只做减法**（C2 触发而 C3 放弃 79 题 = 10.4%、规格不同 6 题、都放弃 14 题、
**C3 单独触发 0 题**），并把 C2 伤掉的证据保留率**拉回规则解析器的水平**（77.7% → 83.1%）。
模型 `deepseek-v4-flash`、温度 0、`json_format`；prompt 只含**问题原文 + 说话人词表 + 字段清单**，
不传答案、不传证据、不传记忆内容；条件类型限定 Speaker / Event Time / AND / Abstain。

> 一条被校验器挡下的模型输出：conv-42 qid 136 给出 `0001-01-01 .. 2022-07-10`
> （`timestamp()` 在 Windows 抛 `OSError [Errno 22]`）→ **拒绝该条件降级 abstain**（不夹逼），
> 并用存下的 `raw` 零调用修正（`--revalidate`）。

### 3.2 E4：端到端 QA（沿用 E3 的 755 条问题）

D0 = 原始语义检索；D1 = 规则 + 融合索引；D2 = LLM + 融合索引；D3 = LLM 弃证感知 + 融合索引。
回答器/判决器 `deepseek-v4-pro`、温度 0、预算 15,000 字符整单元截断（配置 `q2-answer-v3`）。

**表一 证据检索效果（Recall@K，确认集会话宏平均）**

| 方法 | Recall@1 | Recall@10 | Recall@50 |
|---|---:|---:|---:|
| D0 原始语义检索 | 0.3358 | 0.7034 | **0.8713** |
| D1 规则 + 融合索引 | **0.3925** | 0.6386 | 0.7304 |
| D2 LLM + 融合索引 | 0.3880 | 0.6411 | 0.7262 |
| D3 LLM弃证感知 + 融合索引 | 0.3920 | **0.6440** | **0.7424** |

**表二 最终问答效果（Accuracy@K，确认集会话宏平均）**

| 方法 | Accuracy@1 | Accuracy@10 | Accuracy@50 |
|---|---:|---:|---:|
| D0 原始语义检索 | 0.5430 | 0.7924 | **0.8516** |
| D1 规则 + 融合索引 | **0.6250** | **0.7955** | 0.8224 |
| D2 LLM + 融合索引 | 0.6090 | 0.7848 | —（未购买 K=50 答案 cell） |
| D3 LLM弃证感知 + 融合索引 | 0.6152 | 0.7937 | — |

**配对差值**（同一问题、同一 judge、4000 次 bootstrap，种子 20260714）：

| 指标 | D1−D0 | D2−D1 | D3−D1 | D3−D2 | D2−D0 | D3−D0 |
|---|---:|---:|---:|---:|---:|---:|
| Acc@1 | **+0.0914** [+0.0662,+0.1166] | −0.0093 [−0.0199,+0.0013] | −0.0066 [−0.0159,+0.0013] | +0.0026 [−0.0053,+0.0106] | **+0.0821** [+0.0570,+0.1086] | **+0.0848** [+0.0609,+0.1099] |
| Acc@10 | +0.0093 [−0.0119,+0.0291] | −0.0079 [−0.0199,+0.0040] | −0.0040 [−0.0119,+0.0040] | +0.0040 [−0.0066,+0.0159] | +0.0013 [−0.0212,+0.0238] | +0.0053 [−0.0159,+0.0265] |

**为什么两个 LLM 臂与规则解析器打平**（`p001/q4/c1_c3_compare.log`）：
**85.1%（644 题）上两套解析器给出的条件完全相同**（归一化后），答案 cell 就是同一个；
差异集中在它们真正不同的那 ~10% 题上（条件不同 10 题、规则触发而 LLM 放弃 42 题、
LLM 触发而规则放弃 10 题）。按子集看：同条件 0.6646/0.6693、规则触发而 LLM 放弃 0.5750/0.6000、
LLM 触发而规则放弃 0.2000/0.1000、都放弃 0.2941/0.2941（D3/D1）。

**D2 真正改动检索上下文的 97 个 cell（6.4%）是最差的一组**（K=1：39 个里 5 个答对、acc 0.1282；
K=10：58 个、acc 0.4310）。

### 3.3 更正记录：答案复用的缓存键（2026-12-21）

第一次算出的 D2 数值（Acc@1 0.5120、相对 D1 −9.5pp、四会话全负）**是错的**。
"太整齐"促使我按"两套解析器是否给同一条件"拆解，发现 **同一条件的 644 题上下文逐字相同、
判决却有 121 条不同** → 拷贝源不是这道题自己的 cell。
**根因**：复用缓存键只有 `(k, 渲染后上下文)`；K=1 时上下文是**单条记忆**，不同问题常检索到同一条 top-1
→ 键碰撞 → **D2 330 个 / D3 301 个 cell 跨题复制了答案与判决**。
**修法**：键改为 `(k, 问题文本, 上下文)`；两条臂删记录重跑（付费 cell D2 97、D3 31）；
审计确认只剩 2 个跨题复用且都是**同一问题 + 同一 gold 的重复题**（合法）。
**回归测试** `p001/q4/test_reuse_cell.py`。**下表与 §3.2 的全部数字都是更正后的。**

### 3.4 作为 E4 证据来源的两代 QA 评测（Q0–Q2，历史）

- **Q0**（`ec20f9c`）：先判可行性 —— R1 证据↔QA 链接 PASS、R2 标准答案 PASS（附规则）、
  R3 条件来源 FAIL、R4 回答器 FAIL；所以不能直接开 QA。
- **Q1**（`c6966c7`）：冻结只读问句解析器 `qa-parser-v1`（speaker / time / all_of / else abstain），
  先量证据检索。conv-26：ΔR@1 **+0.1113**、ΔR@10 −0.1189、ΔR@50 −0.1904；
  归因三类桶（`triggered_kept` 135 / `triggered_evicted` 48 / `abstain` 14，**abstain 与基线逐条相同**）；
  证据单元保留 203/251；驱逐集中在对抗题。
- **Q1c**（`8c4b90d` → `b696ab4`）：三个确认会话，**词表是样本绑定只读资源** `sample-speakers-v1`
  （小名规则要求 ≥95% 大写占比），在**看到任何检索数字之前**冻结。确认集宏：
  R@1 **+0.0566（+,+,+）**、R@10 −0.0648、R@50 −0.1483；七条机制 **4/4 复现**，幅度随会话变化。
- **Q2**（`8a75008`）：把检索差异送到回答层。Acc@1 逐会话 +0.1168 / +0.0667 / +0.1140 / +0.0654
  ⇒ 确认集宏 **+0.0820（+,+,+）**；K=10 +0.0031；K=50 −0.0292。
  **为什么 Q1 的深层损失没有传导**：A0 在"标注证据没进上下文"时仍有 47/76（62%）答对；
  驱逐桶里证据召回掉 0.52–0.79、准确率只掉 0.04–0.13。
  口径：`A_oracle_scope` 在检索里是上界、在回答里**不是** → 改名"证据-only 诊断臂"；
  K=50 被预算截断（**请求 50、实际交付 ~35–42 单元**）；生成失败不当作答错；5,285 cell、0 失败 cell。
  **Q2 的 D0/D1 两臂就是 E4 的 D0/D1**（P6 证明执行逐位不变，故可复用）。

---

## 4. 成本

| 阶段 | 花费 |
|---|---|
| 三个确认会话建塔（L0/L1/L2，1,744 次调用） | 约 **¥2–3** |
| Q2（5,285 cell，含 conv-42 重跑 ¥24.91） | 约 **¥46–48** |
| 四实验付费部分（C2 755 次 + C3 757 次解析；D2/D3 的付费 cell：55+97+24+31 ≈ 207 个 → 414 次回答/判决） | 约 **¥5–8** |
| 合计 | **约 ¥55–60（精确金额以最终账单为准）** |

省钱的机制：**渲染后上下文与既有 cell 逐字相同 → 精确复用**（键含 k、问题、上下文），
D2/D3 共 3,020 个 cell 中只有 207 个真正调用；其余 2,813 个是复用。

---

## 5. 已知限制（必须随报告一起读）

1. **只有一个回答器/判决器**（`deepseek-v4-pro`）。与论文（gpt-4.1-mini/4o-mini）**不能比绝对准确率**，
   只做本轮臂间比较。
2. **判决噪声未量化**；且更正记录里暴露了**同一上下文在不同跑次判决不同**的现象（121/644），
   这也是 reuse 必须谨慎的原因之一。
3. **cat 5 的准确率主要测拒绝率**（上下文越少越容易说"没有信息"），不宜当能力指标。
4. **建库模型与 conv-26 不同**（conv-26 用 `qwen-3.5-plus-thinking`，确认会话用 DeepSeek）：
   跨会话**不比较 A0 的绝对指标**；证据是会话内配对差与机制方向。
5. **只有 3 个确认会话**；K=10 的 +0.0031 与 D2/D3 的差分都落在噪声里。
6. **K=50 被预算截断**（~35–42 单元），不是严格的 K=50。
7. **D2/D3 只买了 K=1 与 K=10 的答案 cell**；其 K=50 的 recall 取自检索记录（`recall@50_source="retrieval"`）。
8. **延迟结论只来自 E2 的那一次测量**（同一 P4/P6 路径、单机预热 3 轮）；Q2/E4 没有计时。
9. **复合条件层在 LoCoMo QA 粒度上没有杠杆**（Q0 R3），端到端测到的是"回归/机制"而非"层贡献"。
10. **E3 的指标评的是"解析结果对检索任务的有效性"**，不是条件语义的"正确性"（没有人工标注的条件树）。
11. **"两个 LLM 臂与规则解析器打平"的机制是高度重合**（85% 同条件），不是"各自都很准"。
12. **E1/E2 只在一个会话、70 条查询、每塔 484/680/226 的小库上测**；动态路由的结论受此约束。

---

## 6. 复现入口（全部离线，除标"付费"的两条）

```powershell
set PYTHONUTF8=1 ; set HF_HUB_OFFLINE=1 ; set TRANSFORMERS_OFFLINE=1
cd D:\learning\oop\core-hub\Mandol

# 生产侧不变量
.venv\Scripts\python.exe tools\verify_index_against_oracle.py     # 70/70, 63 flat / 7 recursive, opaque 6, pre 66 / post 4
.venv\Scripts\python.exe tools\verify_routing_collapse.py         # P6 等价性 6/6
foreach ($f in 'test_planner','test_operators','test_query_layer','test_index_layer',
               'test_metrics','test_wiring','test_time_fields','test_tower_space_map') {
    .venv\Scripts\python.exe "tests\$f.py" }                      # 249/249

# 四张表（离线重算；acceptance 的检查 J 就是这三条）
.venv\Scripts\python.exe tools\build_e1_e2_tables.py --json experiments\e1_e2\tables.json
.venv\Scripts\python.exe tools\build_e3_tables.py    --json experiments\e3\tables.json
.venv\Scripts\python.exe tools\build_e4_tables.py    --json experiments\e4\tables.json

# 冻结件与历史评测
.venv\Scripts\python.exe tools\build_qa_conditions.py --sample conv-26 --check
.venv\Scripts\python.exe tools\aggregate_confirmation.py --records-dir experiments\q1_confirm
.venv\Scripts\python.exe tools\aggregate_q2.py --records-dir experiments\q2
.venv\Scripts\python.exe tools\final_acceptance.py                # 41/41，见 §7

# 付费步骤（本轮已运行完毕；重跑需要 API key）
#   tools\run_e3_llm_parse.py --session <id> [--variant evict-safe] [--assemble|--revalidate]
#   tools\run_qa_evidence_eval.py --sample <id> [--arms C3_llm --llm-conditions ...]
#   tools\run_qa_answer_eval.py --session <id> --arms C3_llm --k 1 --k 10 --resume
#   tools\run_routing_experiment.py --sample conv-26 --out experiments\e1_rerun
```

---

## 7. 最终验收（`tools/final_acceptance.py`，离线，**41/41**）

```
A 四个会话 config_sha256 == 冻结配置                4/4 OK
B 无 errored cell（字段 + 答案文本扫描）              4/4 OK
C aggregate_q2 重算与 q2_macro.json 逐字节一致        2/2 OK
D cell 总数 5,285                                   5/5 OK
E 预算内且无半条截断（K=50 被截断为 ~35–42 单元）      12/12 OK
F src/ 零改动于评测轮；改过 src 的只有 P1–P6 生产轮    9/9 OK
G 8 套测试 249/249                                  OK
H repo 与 p001 无 API key 形 token                   OK
I experiments/q2 内无失败产物残留                     OK
J E1–E4 三份 tables.json 离线重算逐字段一致           3/3 OK（本轮新增）
```

另：`verify_index_against_oracle.py` 70/70；`verify_routing_collapse.py` 6/6；
E1 复跑对账 70/70（`p001/q4/e1_rerun_compare.log`）；reuse 审计
（`p001/q4/audit_reuse_bug.log`：跨题复用 D2 2 / D3 2，且皆为同题同 gold 的重复题）。

---

## 8. 交付索引

**主文档与配套文档（`docs/`，评审副本在 `p001/`）**

| 报告 | 评审副本 | 内容 |
|---|---|---|
| `docs/final-report.md`（本页） | `p001/final-report.md` | 主文档：P1–P6 + E1–E4（含 C3/D3、更正记录）+ Q0–Q2 证据来源 |
| `docs/technical-reference.md` | `p001/technical-reference.md` | 代码级参考（已同步 P6） |
| `docs/planning-layer.md` | `p001/planning-layer.md` | 规划层：对象建模 / 成本 / 预估 / 解释 |
| `docs/data-access-layer.md` | `p001/data-access-layer.md` | 数据访问层：信息隐藏 / 依赖倒置 |
| `docs/execution-result-observability.md` | `p001/execution-result-observability.md` | `ExecutionResult` 字段表与可观察性边界 |
| `README_new.md`（仓库根） | — | 新增模块的说明：做了什么 / 怎么用 / 怎么评测 |

> **历史专项报告已按审阅要求删除**（`four-experiment-report` / `four-experiment-plan` /
> `routing-thresholds-ablation` / `e1a` / `e1b` / `e2` / `p4-post-fetch-floor` / `qa0` /
> `q1-evidence-retrieval` / `q1-confirmation-protocol` / `q1-confirmation` / `q2-answer-quality`
> 共 12 份）。它们的**内容已并入本页**，原文仍可在 git 历史里取回：
> `git show 327a7e5:docs/<name>.md`。对应的机读产物（`experiments/e1a` 等）与
> 逐轮审查说明（`p001/diff1.md` … `diff9.md`）全部保留。

**逐轮审查说明**：`p001/diff1.md` … `p001/diff9.md`

**机读产物**：`experiments/e1_e2/tables.json`、`experiments/e3/{tables.json,llm,llm3}`、
`experiments/e4/{tables.json,evidence,evidence3,conv-*,d3}`、`experiments/e1_rerun/`、
以及历史上的 `e1a`、`e1b`、`e2`、`q1`、`q1_confirm`、`q2`

**冻结件（`data/`，不进仓库，sha256 记在报告与 manifest）**：
`qa_conditions_conv*.jsonl`、`sample-speakers-conv*.json`、`gt_conv*_evidence.jsonl`、
**`e3_llm_conditions_conv*.jsonl`（C2）**、**`e3_llm3_conditions_conv*.jsonl`（C3）**

**工具**：`verify_index_against_oracle.py`、`verify_routing_collapse.py`、
`build_e1_e2_tables.py`、`build_e3_tables.py`、`build_e4_tables.py`、
`run_e3_llm_parse.py`、`run_qa_evidence_eval.py`、`run_qa_answer_eval.py`、
`run_routing_experiment.py`、`run_cost_experiment.py`、`run_evaluation.py`、
`build_qa_conditions.py`、`build_sample_speakers.py`、`aggregate_q2.py`、`aggregate_confirmation.py`、
`final_acceptance.py`、`q2_config.json`

**提交链**

```
ba7ac46 P0 → 2946578 P1 → 50ed92c P2 → 5592c32 P3 → e8caa9c E1a → 8945f9b E1b
82cca21 E2 → 4ac37c9 P4 → ec20f9c Q0 → 614cd64 P5 → c6966c7 Q1 → 8c4b90d Q1c协议
→ b696ab4 Q1c确认 → 8a75008 Q2 → 33ef761/0498b2c/64d3756 docs → 0074053 技术参考
→ b1fd324/87d4b49/b23d034/8ce37d7/b3366c1 源码问答 → 9a21d2f/cb0ba98 数据访问层
→ 6d5ed0c/4cdf7f1 规划层 → 7b1f8c9 P6 → 3e43a29 四实验E1/E2 → a0c911f E3/E4离线
→ 08ff082/7638284/04ce726/9b1d9f1/9d972d0 C2/D2 就绪 → e3c7760 E3/E4 完成
→ 1e92abd E1 复跑 → 271be95 C3/D3 + 复用键修复（最终提交见 p001/00_manifest.md）
```

---

## 9. 不在本轮范围（可选后续）

三塔 parity、其余 6 个会话的 E3/E4、换更强回答器复核判决噪声、把 K=50 预算提到 ~25,000 字符重跑
（得到真正的 K=50）、D2/D3 的 K=50 答案 cell、十万级库上的 E2 重测（动态路由在更大规模上是否划算）、
E3 的人工定性抽查（30–50 条）。
