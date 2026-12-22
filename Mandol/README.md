# README_new —— 融合索引增强模块（Mandol / 方向 2.2）

> 本文件只讲**新增的融合索引增强模块**：做了什么、怎么用、怎么评测、结果与限制。
> 原项目的说明见 `README_old.md` / `README_CN.md`；结论与实验细节见 `docs/final-report.md`；
> 代码级参考见 `docs/technical-reference.md`。
>
> 一句话：**在原有"按空间成员关系检索 + 仅析取"的基础上，把结构化硬条件（属性 / 图关系 / 时间）
> 与其任意合取、析取组合接进检索管线，并配一个"先算集合、再决定怎么检索"的查询规划器。**
> 原有软检索通道、召回后端与对外接口保持不变；`constraints=None` 时行为与基线逐位相同。

---

## 1. 实现了什么

### 1.1 四条核心能力

- **将记忆检索从仅支持空间成员关系，扩展到可以根据记忆属性、图中关系、语义相似性、时间条件等条件来进行检索，其中时间条件可以是事件时间或记录时间。**
- **从仅有析取关系扩展到可以支持任意合取、析取关系**（并可带 `Not` 取反）。
- **实现查询规划，即对给定的条件组合，系统需能选择候选集的生成方式与执行顺序而非固定单一路径。如当某个条件筛选后剩余候选较少时，先执行该条件。**
- **检索效果不低于原基线；维护成本上，尽量不破坏现有接口、召回后端等；并报告访问开销。**

对应的实现位置（都在 `src/mandol/query/`）：

| 能力 | 代码 |
|---|---|
| 条件协议与遍历（新增节点不改基类） | `constraints.py`：`Constraint`（`is_composite/children/walk/leaves`）、`AttrCond`、`TimeRange`、`GraphHop`、`Not`、`ConstraintSet`（`all_of` / `any_of`） |
| 属性 / 时间 / 图的索引与"能力缺失"语义 | `attr_index.py`（postings）、`time_index.py`（按轴排序 + 区间）、`memory_context.py`（`SemanticMemoryContext`）、`context.py`（`ConstraintContext` 协议） |
| 集合段算子与成本 | `operators.py`：`AttributeFilter` / `TimeFilter` / `GraphExpand` / `VectorSearch` |
| **查询规划** | `planner.py`：`Planner`、`Plan`、`SetPhaseNode`（成本视图）、`FilterRouting`、`_over_fetch`、单阈值路由 `ROUTING_THRESHOLD = 0.3` |
| 执行与可观察性 | `executor.py`：`Executor.run(plan)` / `execute(...)`、`ExecutionResult`（候选集 + trace + 实测路由 + notes + prune）、`post_fetch_depth`（4K 下限） |
| 检索侧接线 | `core/semantic_graph.py::constraint_context()` 与 `query()` |

### 1.2 综合结论（按实验读数）

综合上述实验结果，**融合索引增强模块能够有效提高硬条件检索的准确性和召回率，保证返回的记忆满足指定约束。**

在自然语言问答场景下，**当检索数量较少时，硬条件过滤能够排除部分无关记忆，提高正确证据的排名，从而改善问答准确率。
然而，随着检索数量增加，解析器引入的错误约束可能导致正确证据被提前排除，限制召回率的进一步提升。
引入弃证感知机制后，证据保留率有所改善，但最终问答准确率的提升并不显著。**

消融实验表明，**前过滤能够有效缓解后过滤导致的候选数量不足问题，设置过取数量下限也能够进一步减少召回损失。
不过，在当前数据规模下，动态路由相较于固定前过滤尚未表现出明显的性能优势。**

---

## 2. 怎样使用

### 2.1 一条复合查询（Python）

```python
from mandol.query import (
    AttrCond, TimeRange, GraphHop, TimeAxis, all_of, any_of, Not,
    MemoryQuery, Planner, Executor,
)

# 1) 硬条件：任意合取 / 析取 / 取反；属性、时间、图关系都能混着写
cond = all_of(
    AttrCond("speaker", "Caroline"),          # 属性（speaker 已入属性词表）
    TimeRange(axis=TimeAxis.EVENT,
              start=datetime(2023, 5, 8), end=datetime(2023, 5, 9)),   # 事件时间窗
    any_of(
        AttrCond("memory_level", "L0"),
        Not(AttrCond("session_id", "session_9")),
    ),
)

# 2) 一条查询 = 软（语义文本）+ 硬（条件树）+ 检索规格
query = MemoryQuery(semantic_text="When did Caroline go to the group?",
                    constraints=cond, top_k=10)

# 3) 规划（只读倒排规模做成本/择性估计，不执行任何约束）
plan = Planner(ctx).plan(query)         # ctx 来自 graph.constraint_context()
print(plan.as_dict())                   # 路由、估计择性、过取深度、递归计划树、notes

# 4) 执行，拿到结果 + 证据
result = Executor(ctx, retriever).run(plan)
result.hits                             # 最终命中
result.candidates                       # 合格单元集合（集合段产物）
result.routing / result.estimated_routing / result.routing_changed
result.trace                            # 每步算子、成本、输入/输出规模、耗时
result.notes                            # 为什么这么安排 / 结果为何被削短
```

### 2.2 走生产入口（一条龙）

```python
graph = SemanticGraph.load_graph("<conv-xx 快照目录>")
result = graph.query(query)                    # 规划 + 执行 + 检索
plan   = graph.query(query, plan_only=True)    # 只看计划，不检索
```

`graph.constraint_context()` 负责建（并缓存、按 `_data_version` 自动重建）索引上下文；
`mandol.query` 与 `faiss` / `rustworkx` / 模型**无 import 依赖**（局部 import 接线）。

### 2.3 条件能表达什么

| 条件 | 写法 | 语义要点 |
|---|---|---|
| 属性 | `AttrCond("speaker", "Caroline")` | 未索引属性 + `MissingPolicy.EXCLUDE` → **空集且不报错**（有用例钉住）；`KEEP` 则保留缺该属性的单元 |
| 时间 | `TimeRange(axis=TimeAxis.EVENT \| RECORD, start, end)` | **轴必须显式给**（两轴覆盖互补）；区间半开 `[start, end)`；`record` 轴在 conv-26 上 `distinct=1` → 退化，`resolution_note` 会提醒 |
| 图 | `GraphHop(seed_uid, hops, rel_types=..., direction=..., max_neighbors_per_hop=...)` | 结果是**候选集**不是打分通道；有扇出上限（契约的一部分） |
| 逻辑 | `all_of(...)` / `any_of(...)` / `Not(...)` / 直接 `ConstraintSet` | 任意嵌套；`Not` 的三值取反由 `Constraint.evaluate` 决定，不再展开成过滤器 |

### 2.4 路由与过取（唯一阈值）

```
ρ = |候选集| / |当前宇宙|
ρ ≤ ROUTING_THRESHOLD(0.3)  → pre-filter：把候选集下推为 candidate_uids，只在合格集内检索
ρ >  0.3                    → post-filter：全局检索后过滤，必须**过取**
over_fetch = max(top_k, min(ceil(top_k / ρ̂), top_k * 20))     （只在 post 时非零）
post 实际请求深度 = post_fetch_depth(top_k, over_fetch, universe)
                  = min(universe, max(top_k, over_fetch, 4 * top_k))   ← P4 的 4K 下限
```

* 阈值可用 `Planner(ctx, routing_threshold=T)` 覆盖并**随 `Plan` 携带**；
  `T=0` 恒 post、`T=1` 恒 pre（消融用）。
* 计划里的路由是**估计**；集合段跑完后执行器按**实测**择性重判，不一致会写进
  `ExecutionResult.notes` 与 `routing_changed`。
* `execute()`（不经 `Plan`）只提供候选集 / trace / 剪枝 / hits，**没有路由判定**。

### 2.5 可观察性（排查"为什么结果这么少"）

`ExecutionResult` 的 `candidates / hits / trace / routing / estimated_routing / notes / prune /
opaque_evaluations` 能回答六个问题：合格集是否为空、检索跑没跑/在哪个作用域、剪枝是否砍短、
post 全局截断是否凑不满 `top_k`、计划估计是否判错路由、树是否真的被下推
（`used_tree_evaluation` + `opaque_evaluations`）。
盲区（已记录在 `docs/execution-result-observability.md`）：**未索引属性与"无匹配"在结果上不可区分**；
`fetch` 与实际择性未进字段（只在 `notes` 文本里）；`trace` 的 `elapsed_ms` 缺 `external_scope` 一步。

---

## 3. 怎样评测

全部评测脚本在 `tools/`，产物在 `experiments/`。**除两条标"付费"的解析/回答步骤外都能离线复算。**

```powershell
set PYTHONUTF8=1 ; set HF_HUB_OFFLINE=1 ; set TRANSFORMERS_OFFLINE=1
cd <repo>

# --- 一致性 / 回归（离线） ---------------------------------------------------
python tools/verify_index_against_oracle.py     # 70/70；63 平坦 / 7 递归；opaque 6；pre 66 / post 4
python tools/verify_routing_collapse.py         # P6 等价性 6/6（取消 in_filter 不改任何执行）
foreach ($f in 'test_planner','test_operators','test_query_layer','test_index_layer',
               'test_metrics','test_wiring','test_time_fields','test_tower_space_map') {
  python "tests\$f.py" }                        # 8 套 249/249
python tools/final_acceptance.py                # 41/41（含 J：三份 tables.json 离线重算逐字段一致）

# --- 四个实验（离线出表） ----------------------------------------------------
python tools/build_e1_e2_tables.py --json experiments\e1_e2\tables.json   # E1 检索能力 + E2 阈值消融
python tools/build_e3_tables.py    --json experiments\e3\tables.json      # E3 条件解析质量
python tools/build_e4_tables.py    --json experiments\e4\tables.json      # E4 端到端 QA

# --- 付费步骤（需要 DEEPSEEK_API_KEY；本仓库已完成，重跑才会花钱） -----------
python tools/run_routing_experiment.py --sample conv-26 --out experiments\e1_rerun  # 本地检索，不付费
python tools/run_e3_llm_parse.py --session <id> [--variant evict-safe] [--assemble|--revalidate]
python tools/run_qa_evidence_eval.py --sample <id> [--arms C3_llm --llm-conditions <file>]
python tools/run_qa_answer_eval.py --session <id> --arms C3_llm --k 1 --k 10 --resume
```

### 3.1 四个实验各测什么

| 实验 | 问题 | 数据 | 指标 |
|---|---|---|---|
| **E1** 硬条件检索能力 | 给定正确条件，能否准确检索？ | 70 条合成条件查询 + Oracle 标准集合（conv-26，1,390 单元） | Recall@K / Purity@K / RER@K（K=1,5,10,50） |
| **E2** 过滤策略与阈值消融 | 需要动态路由吗？阈值合理吗？ | 同上 70 条 | R@50、RER@50、shortfall、set/score/e2e 分阶段耗时 |
| **E3** 条件解析质量 | LLM 能否从自然语言提出**有用且不伤证据**的硬条件？ | 755 条有标注证据的 QA（4 会话） | TR / ERR↑ / EER↓ / CRR↑ |
| **E4** 端到端 QA | 组合起来能否改善问答？ | 同上 755 条 | 证据 Recall@K、回答 Accuracy@K、配对 bootstrap CI |

### 3.2 关键结果（详细表见 `docs/final-report.md`）

**E1（最终生产配置，baseline → enhanced）**

| K | Recall | Purity | RER |
|---:|---:|---:|---:|
| 1 | 0.0090 → **0.0653** | 0.4143 → **1.0000** | 0.4143 → **1.0000** |
| 10 | 0.0895 → **0.3834** | 0.4029 → **1.0000** | 0.4057 → **1.0000** |
| 50 | 0.2404 → **0.7000** | 0.3363 → **1.0000** | 0.4212 → **0.9989** |

**E2**：阈值 `[0.20, 0.50]` 完全平坦（R@50 0.7000、RER 0.9989、shortfall 1）；
**动态路由相对 always-pre 无可测的质量或效率收益**（e2e P50 差 <1%）；always-post 明显更差（浅池），
而 **4K 下限把 shortfall 从 13 降到 1**。

**E3**（四臂）：规则解析器 TR 91.9% / ERR 83.3% / EER 20.3% / CRR 55.3%；
LLM 忠实抽取 98.1% / 77.7% / 23.3% / 60.0%；**LLM + 弃证感知 87.9% / 83.1% / 19.9% / 53.3%**
（只做减法：0 题新增条件）。

**E4**（确认集宏平均 Acc@1）：D0 0.5430 · **D1 0.6250** · D2 0.6090 · D3 0.6152。
配对差分 D1−D0 **+0.0914**（不跨 0）；D2−D1 −0.0093、D3−D1 −0.0066、D3−D2 +0.0026（**CI 全跨 0**）。

### 3.3 评测纪律（写论文/报数时请照着做）

* **两个分母两个指标**：`Purity@K = |top-K∩GT| / min(K, returned)`；`precision@K` 分母恒为 K。
  70 条查询里 36 条 |GT|<50，两者 K=50 时是 1.0000 vs 0.6646 —— 不要混用。
* **比值型指标要连分母（universe/context）一起引用**：同一个 70 条在每塔上下文下是
  47 `pre_filter` + 23 `post_filter`，在合并宇宙（1,390）下是 66 `pre` + 4 `post`。
* `trace` 里的 `elapsed_ms` 只能做**步骤间对照**，不能当端到端延迟；`over_fetch` 是**请求深度**。
* 判断"树被下推"要看 `opaque_evaluations == 0`，不是 `used_tree_evaluation`。
* 回答层复用：**只有 (k, 问题, 上下文) 三者全等才可复用**（早期键只含 (k, 上下文) →
  330/301 个 cell 跨题复制答案，已修复并重跑；见 `p001/q4/test_reuse_cell.py`）。

---

## 4. 目录与产物

```
src/mandol/query/            新增/改动的查询层（protocol/索引/算子/planner/executor）
src/mandol/core/semantic_graph.py   constraint_context() 与 query() 接线
tests/                       8 套 249 条（含 planner/operators/query_layer/index_layer）
tools/                       评测与对账脚本（见 §3）；build_e1_e2 / build_e3 / build_e4 出表
docs/                        final-report.md（主）、technical-reference.md、3 份设计文档
experiments/                 e1_e2/ e3/ e4/ e1_rerun/ + 历史 e1a/ e1b/ e2/ q1*/ q2/
data/                        冻结件（条件、词表、证据映射、LLM 条件）；不进 git，sha 记在报告
```

机读产物：`experiments/{e1_e2,e3,e4}/tables.json`（`final_acceptance.py` 检查 J 会离线重算并比对）。

---

## 5. 已知限制（与结果一起读）

1. 动态路由的结论只在**单会话、70 条查询、每塔 484/680/226 的小库**上成立；更大规模需重测。
2. **E1/E2 的 K=50 是"请求 50、实际交付 ~35–42 单元"**（Q2 上下文预算截断，与 E1 无关）。
3. 两个 LLM 臂与规则解析器"打平"，机制是**85.1% 的题两套解析器给出同一条件**，不是各自都准。
4. **弃证感知**修好了证据保留率，但 QA 收益不显著（+0.0026，CI 跨 0）。
5. D2/D3 的答案层只买了 K=1 与 K=10；K=50 的 recall 来自检索记录。
6. 单回答器/单判决器（`deepseek-v4-pro`）、判决噪声未量化；跨会话不比较基线绝对值。
7. 复合条件层在 LoCoMo QA 粒度上杠杆有限（Q0 R3）；端到端测到的是回归/机制而非"层贡献"。
8. E3 的指标评的是**解析结果对检索任务的有效性**，不是条件语义的正确性。
