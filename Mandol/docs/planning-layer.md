# 查询规划层：`Planner`、`Plan`、`SetPhaseNode`

> 范围：纯说明文档。本轮**不改 `src/`、不调用付费模型**。结论来自
> ① 直接读 `src/mandol/query/planner.py`（604 行）、`memory_query.py`、`executor.py` 的读 Plan 处、
> ② 离线演示 `p001/q4/planning_layer_demo.py`（A–H 八节，日志同名 `.log`）、
> ③ 冻结的 70 条查询记录（`experiments/e1a/routing.jsonl.gz`）与 `not_tally.log`。
>
> 一句话：**规划层只做三件事——把请求变成一份不可变的计划（对象建模）、
> 给这份计划算成本与择性（成本分析/预估）、把"为什么这么安排"写下来（计划解释）；
> 它一行结果都不算，执行器也一行计划树都不读（关注点分离）。**

---

## 0. 三件套的关系

```
MemoryQuery（聚合根：soft 文本 + 硬约束树 + 检索规格）
      │  Planner.plan(query)          ← 只读 postings 大小、estimate_selectivity；
      ▼                                从不 evaluate 任何约束
Plan（frozen：routing / constraint / set_operators / scoring / top_k /
       estimated_selectivity / over_fetch / external_uids / notes /
       routing_threshold / set_phase_root)
      │  ├─ set_phase_root : SetPhaseNode  ← 递归树（条件的结构 + 每节点成本）
      │  ├─ set_operators  : Operator[]    ← 平坦成本视图（P2 之前的老视图）
      │  └─ notes                          ← 计划自己的解释文字
      ▼  Executor.run(plan)               ← 只读 9 个字段；【不读】计划树与算子表
ExecutionResult（测量结果 + 实测路由 + trace）
```

**执行器从不读 `set_phase_root` / `set_operators`**（演示 §H 的静态扫描结果）：
计划树是**计划解释**的内容，不是执行指令。这正是"换一棵计划树不会改变执行结果"
（前一轮 A/B/C/D 四臂逐位一致）的代码级原因。

---

## 1. 这一层有谁

| 名字 | 类型 | 职责（论文口径） |
|---|---|---|
| `Planner` | 类（持有 `ctx` + 两个阈值） | 把 `MemoryQuery` 变成 `Plan`；`explain(query)` 给报告用 |
| `Plan` | **frozen dataclass**（12 字段 + 1 property + `as_dict()`） | 一次查询的**调度决定 + 预估 + 解释**，不可变、可序列化、可落盘 |
| `SetPhaseNode` | **frozen dataclass**（5 种 `kind`） | 集合段条件的**递归计划树**节点：结构 + 成本 + 为什么不知道 |
| `FilterRouting` | `str, Enum`（**4 值**，P6 去掉 `in_filter`） | 路由决定：`none / skip / pre_filter / post_filter` |
| `_cost_sort_key` / `_and_or_cost` / `_build_set_phase_node` / `_is_flat_plan` | 模块级函数 | 成本规则与建树的**唯一实现处** |
| `set_phase_cost` / `order_set_phase_children` | 公开函数 | 把成本模型**借给执行器**（同一个数字、同一套排序） |
| `MAX_OVERFETCH = 20` | 常量 | over-fetch 的上界倍数 |
| `ROUTING_THRESHOLD` | 来自 `policies.py`（P6 起单阈值 0.3） | 阈值**唯一定义处**；由 `Planner(..., routing_threshold=)` 传入并**随 `Plan` 携带** |

---

## 2. 对象建模（Object Modeling）

### 2.1 `Plan`：一个请求的"调度决定 + 预估 + 解释"合一

12 个字段（`dataclasses.fields` 顺序）：
`routing`、`constraint`、`set_operators`、`scoring`、`top_k`、`estimated_selectivity`、
`over_fetch`、`external_uids`、`notes`、`routing_threshold`、`set_phase_root`
——外加一个**派生 property** `set_phase_order`（= `set_operators` 的 `describe()` 元组）
和 `as_dict()`。

建模上的六个决定：

1. **不可变（frozen）**。演示 §A：`plan.routing = None` → `FrozenInstanceError`。
   计划会被多方读取（执行器、报告、评测落盘），不可变才不会"读着读着变了"。
2. **派生值不存字段**。`set_phase_order` 是 property —— 与 `set_operators` 不可能不一致
   （同一手法在 `ExecutionResult` 上也用过）。
3. **两种视图共存，docstring 指明谁是权威**。
   - `set_phase_root` = **条件的结构**（`AND(A, OR(B, C))` 是 AND 带一个 OR 孩子）；
   - `set_operators` / `set_phase_order` = **老的成本/兼容视图**（`AND(A, OR(B,C))` 与
     `AND(A,B,C)` 在这里**压平成同一串**）。
     诚实地写在字段注释里："kept because costing and compatibility diagnostics use it,
     not because it describes the tree"。
4. **命名即口径**。`as_dict()` 里递归树叫 `set_phase`，平坦列表叫
   `set_phase_legacy_flat` —— docstring 写明理由：**把平坦列表放在 `set_phase` 下会被读成
   "三个并行步骤"，而那正是这一层要消除的误读。**
5. **阈值随计划携带**（`routing_threshold`）。执行器的**实测**重判要用
   同一套阈值；否则"配置了自定义阈值的规划器会被执行器悄悄覆盖"。
6. **计划可单独产出**。`semantic_graph.query(..., plan_only=True)` 只返回 `Plan`，
   不跑检索——这是"计划是可审查对象"的接口级证据。

### 2.2 `SetPhaseNode`：受不变式保护的递归树节点

```python
@dataclass(frozen=True)
class SetPhaseNode:
    label: str
    kind: str                      # leaf | and | or | not | composite
    cost: Optional[float] = None   # None = 未知，绝不强制成 0.0
    children: Tuple["SetPhaseNode", ...] = ()
    note: Optional[str] = None     # 为什么未知 / 为什么是 composite
```

**三条不变式由 `__post_init__` 强制**（演示 §C 逐个触发）：

| 不变式 | 违反时 |
|---|---|
| `kind` ∈ 5 种之一 | `ValueError: SetPhaseNode.kind must be one of ['and','composite','leaf','not','or']` |
| leaf 不能有孩子 | `ValueError: SetPhaseNode leaf cannot have children, got 1` |
| 非 leaf 必须至少一个孩子 | `ValueError: SetPhaseNode(and) needs at least one child; …` |

**它明确不是什么**（docstring 三条）：不持有 `CandidateSet`、建树**从不求值约束**；
不是"已执行步骤"的记录（那是 `ExecutionResult.trace`）；**不是语义权威**
（答案由 `Constraint` 决定）。

**两种"不知道"分开表达**：`kind="not"`（取反不是过滤器，没有物理成本可替）与
`kind="composite"`（规划器没有这个复合节点的组合语义，但**孩子全部保留**）。
演示 §D 实测的三种 `cost=None`：

```
自定义叶子（无物理算子）  kind=leaf       cost=None  note=no physical set-phase operator for CustomLeaf…
Not 包装（取反不是过滤器） kind=not        cost=None  note=negation cost unknown…
未识别复合节点            kind=composite  cost=None  note=unrecognised composite CustomComposite: children are preserved…
```

`flat_leaves()` 的定位写在 docstring 里：**"a flat view for costing and auditing only —
it is not the logical execution order"**。演示 §C 里 `OR(AND(L1,fact), L1)` 的
`flat_leaves()` 返回 3 个叶子（`L1, L1, fact`）——结构被故意丢掉，因为它的用途只是对账 `operators_for`。

### 2.3 建树是"永不失败的尽力描述"

`_build_set_phase_node` 的 docstring：**不认识就保留、掉孩子才是错**。
- 不认识的叶子 → 保留位置、成本 `None`、note 说明"没有物理算子"；
- `Not` → 保留 wrapper（否则会把择性取反与答案一起报错）；
- `ConstraintSet` → 按 `op` 定 `and/or`，孩子**按成本排序**后再算总成本；
- 不认识的复合 → `composite`，孩子全留。

一句话：**一份描述不完整的计划仍然是有用的计划；一份漏掉部分条件的计划不是。**

---

## 3. 成本分析

### 3.1 成本从哪来（只在算子处算一次）

| 算子 | `cost(ctx)` | 量级 |
|---|---|---|
| `AttributeFilter` | `len(attr_match_ids(...))`（**posting 大小**） | 6 / 40 / … |
| `AttributeFilter`（未索引属性） | `1.0`（查表落空，不是扫描） | 1.0 |
| `TimeFilter` | `log2(n) + n // 8`（两次二分 + 切片） | 12.0 |
| `GraphExpand` | `BASE_COST(2000.0) × hops`（遍历成本预先不可知） | 2000.0 |

### 3.2 三条规则

1. **`None` 不等于 `0.0`**。docstring："'unknown' and 'free' are different claims,
   and a sum over them would silently become wrong"。未知必须带 `note` 说明原因。
2. **未知排最后**（`_cost_sort_key = (cost is None, cost or 0.0)`）。
   docstring 写明：**不能让未知成本看起来最便宜而抢到计划视图的最前面**。
   演示 §D 的排序实测：`[leaf 6.0, leaf 12.0, leaf 2000.0, leaf unknown]`。
3. **只做求和**（`_and_or_cost`）。有一个孩子未知 → 整体未知（note 报"k of n subtree(s)
   have no known cost"）。**不建模"AND 会让后面的孩子变便宜"**——docstring：
   "that would be a second cost model invented here, and the rule for it belongs with
   the executor that actually runs the chain"。

演示读数：`AND(L1, fact)` → 孩子 `[6.0, 40.0]` → `cost = 46.0`；
含一个未知叶子时 → `cost = None`，note `aggregate cost unknown: 1 of 4 subtree(s)`。

### 3.3 成本模型只有一份

`set_phase_cost(constraint, ctx)` 与 `order_set_phase_children(children, ctx)` 是**给执行器的借用口**，
它们与 `Plan` 树用同一个 builder、同一个排序键：

- 演示 §E：`order_set_phase_children(OR 的两个孩子)` 得到成本顺序 `[6.0, 46.0]`
  **与 plan 树的子节点成本顺序一致**（`True`）；`set_phase_cost(all_of(L1,fact)) == 46.0`
  **与 `plan.set_phase_root.cost` 逐位相同**。
- 为什么强调这一点：`order_set_phase_children` 的 docstring 写明——
  "an executor that sorted by its own rule would eventually order work differently
  from the plan it reports"。**两个实现 = 两份真相 = 报告和执行迟早对不上。**

---

## 4. 预估与路由

### 4.1 择性从叶子往上算 —— 叶子其实是**精确**的，近似只发生在复合处

- `AttrCond`：`attr_match_ids(...).size / universe`（**读 posting 大小**）；未索引 →
  `KEEP ? 1.0 : 0.0`；`KEEP` 还要把"没带这个属性的单元"补进来。
- `TimeRange`：`time_range_ids(...).size / universe`（两次二分，**不是**打分行上的猜）。
- `GraphHop`：**故意保守返回 1.0**（docstring：遍历的基数在 `max_neighbors_per_hop`
  封顶前无界，返回 1.0 会让规划器把它排到最后——"不是偷懒"）。
- `Not`：`1 - child`（**不求值子节点**）。
- `ConstraintSet`：**独立性乘积**（`AND` 相乘、`OR` 用补集），并在 `notes` 里
  写上"correlated predicates make this an estimate only"。
- 外部作用域：`_external_ratio = |candidate_uids| / universe`，`estimate *= ratio`，
  并写一条 note。

> 值得单独记一句：**叶子层的"估计"其实是精确的**（一次查表/二分就能拿到真实基数，
> 代价低到可以每次都算）。所以本层真正的近似只有两处：**复合节点的独立性乘积**，
> 以及 **`GraphHop` 故意不估**。下面 §4.3 的实测分布正好证实了这一点。

演示 §F 的四行实测：

```
L1 (rho 0.10)                        est=0.1000  routing=pre_filter  over_fetch=0
L1 AND fact (0.10 x 0.667 = 0.067)   est=0.0667  routing=pre_filter  over_fetch=0
fact AND opinion（不可能同时成立）      est=0.2222  routing=pre_filter  over_fetch=0
L1 + 外部作用域 20/60                  est=0.0333  routing=pre_filter  over_fetch=0
```

### 4.2 路由与 over-fetch

- `_routing_for(sel)`（**P6 起单阈值**）：`sel ≤ routing_threshold → pre_filter`，否则 `post_filter`。
  阈值来自 `policies.py`（0.3），由 `Planner(..., routing_threshold=)` 传入、随 `Plan` 携带。
  演示 §F（ρ=0.10）：`T=0.30 → pre_filter`；`T=0.05 → post_filter (over_fetch=50)`；
  `T=0.0` 恒 post、`T=1.0` 恒 pre（E2 的两个固定策略），且 `plan.routing_threshold` 如实记录。
- `_over_fetch(top_k, sel) = max(top_k, min(ceil(top_k/sel), top_k*MAX_OVERFETCH))`，
  **只在 `post_filter` 路由时非零**。演示 §F（`top_k=10`）：
  `sel=0.5 → 20`、`sel=0.3 → 34`、`sel=0.05 → 200`（封顶 `10×20`）、`sel=0.0 → 10`。

### 4.3 估计只驱动调度（实测反例 + 70 条的精确归因）

演示 §F 的第三行被我拿去跑了执行器：

```
plan.routing = pre_filter  →  result.routing = skip   candidates=0   routing_changed=True
```

两个**互斥**谓词的独立性乘积给出 0.222（`pre_filter`），而实测交集是空集（`skip`）。
这正是"估计是调度提示、实测才是结论"的现成例子，也是 `Plan.routing` 与
`ExecutionResult.routing` 必须分成两个字段的理由。

**冻结 70 条上的归因**（`p001/q4/routing_changed_tally.log`，按类别 × 估计→实测）：

| 类别 | 条数 | 估计→实测 | 被推翻 |
|---|---|---|---|
| `attr` | 32 | 28 `in→in`、4 `post→post` | **0** |
| `time` + `time_record` | 9 | 9 `post→post` | **0** |
| `graph` | 7 | **7 `post→in`** | **7** |
| `conjunction` | 14 | 5 `in→in`、4 `post→post`、4 `post→in`、1 `in→post` | **5** |
| `boolean` | 8 | 1 `in→in`、4 `post→post`、2 `post→in`、1 `in→post` | **3** |

也就是说 15 次"估计被推翻"**全部**来自两类原因，且能与 §4.1 一一对上：

- **7 次 = `GraphHop` 故意不估**（返回 1.0 → 估 `post_filter`，实测 `pre_filter`；P6 前的记录里写作 `in_filter`）；
- **8 次 = 独立性乘积**（`conjunction` 5 + `boolean` 3）。

而 **41 条纯叶子查询（`attr` 32 + `time` 9）一次都没被推翻**——因为叶子的择性
本来就是精确查表出来的。这条分布是"叶子精确、复合近似"的实测证据。

---

## 5. 计划解释

### 5.1 `Plan.notes` 的六类（触发器全在 planner 里）

| note | 触发条件 |
|---|---|
| `no structural constraints: legacy soft-only path` | `query.constraints is None` |
| `flat set-phase operator list unavailable (…)` | `operators_for` 抛 `ConstraintEvaluationError`（有叶子没有物理算子） |
| `selectivity multiplied across set members, assuming independence…` | 条件是 `ConstraintSet` |
| `axis event averages 8.8 units per distinct stamp; expect a coarse (bucket-level) selection` | `TimeFilter.resolution_note`：压缩比 ≥ 5.0（读数是**每塔上下文** 484/55；合并宇宙为 707/75 = 9.427） |
| `axis record has 680 units but only 1 distinct stamp(s): this predicate cannot discriminate…` | 同上：`distinct < 2`（退化轴） |
| `set_phase_root describes the condition's logical structure and cost view, not executed steps…` | `not _is_flat_plan(root)`（嵌套或取反） |
| `post-filter over-fetches F hits to expect K survivors at selectivity S; results may still be short…` | `routing == post_filter` |
| `estimate includes the external candidate scope (r of the universe)` | `candidate_uids` 存在 |

### 5.2 `as_dict()` 与 `explain()`

- `Plan.as_dict()`：`routing / top_k / estimated_selectivity / over_fetch /
  set_phase(树) / set_phase_legacy_flat / scoring / external_uids / notes`。
- `Planner.explain(query)` = `plan.as_dict()` **加上** `ctx`（能力表，
  来自 `SemanticMemoryContext.explain()`，靠 `hasattr` 兜底）。
  演示 §G 实测：`info["ctx"] = {universe: 60, graph: True, index_bytes: …,
  attributes: {…}, time_axes: {…}}` —— 报告里一句话就能说明
  "这份计划是在什么数据能力下做出来的"。

### 5.3 生产数据上的计划解释（70 条冻结查询）

| 计划侧 note | 次数 |
|---|---|
| `post-filter over-fetches F hits…` | **34** |
| `selectivity multiplied … assuming independence` | **27** |
| `axis event averages 8.8 units per distinct stamp…` | **12** |
| `set_phase_root describes the condition's logical structure…`（嵌套/取反） | **7** |
| `axis record has 680 units but only 1 distinct stamp(s)…` | **2** |
| `flat set-phase operator list unavailable…` | **0** |

**"0"这一格有信息量**：`p001/q4/not_tally.log` 统计了 70 条条件树——
**`Not` 节点共 6 个、没有物理算子的叶子 0 个**。所以：
执行侧 `opaque_evaluations = 6`（每查询 1 个）**全部来自 `Not` 包装**，
而不是"自定义叶子"；计划侧"平坦表不可用"的 note 也**从未触发**（因为没有那种叶子）。
两个"不寻常"来自不同原因，不能混为一谈。

> 顺带：`notes` 的产生者是分层的——**计划侧**（独立性 27、退化轴 14、过取计划 34、嵌套结构提示 7）
> 与**执行侧**（`routing revised …` 15 次、`post-filter returned m of k …` 13 次）
> 各写各的，最后汇进 `Plan.notes` / `ExecutionResult.notes`。
> （`prune kept …` 在评测里 **0 次**——评测路径没有配置剪枝器。）
> 这也是关注点分离在"解释文字"上的体现。

---

## 6. 关注点分离（Separation of Concerns）

**三条界线，每条都能被机器检查**：

1. **规划不执行**（演示 §B）。做法：给一个 `evaluate()` 一被调用就抛异常的
   自定义叶子 / 复合节点，然后照常 `Planner.plan()` —— **正常完成**；
   同一条 `Plan` 交给 `Executor.run()` 才抛。数据访问计数也印证：
   规划阶段只 `attr_match_ids ×2`、`total_units ×1`（**只读 posting 大小**），
   执行阶段才有 `uids_for_int_ids` 等。
2. **执行不读计划树**（演示 §H 的静态扫描）。`executor.py` 从 `Plan` 读到的字段：
   `constraint, external_uids, notes, over_fetch, routing_threshold,
   routing, scoring, top_k`（9 个）；**从不读** `set_operators`、`set_phase_root`
   （以及派生 property `set_phase_order`）。且 `routing` 只当标签、会立刻被实测覆盖；
   `estimated_selectivity` 只用于写 note。
   → **计划树/算子表属于"计划解释"，不属于"执行指令"。**
3. **成本模型只有一份**（演示 §E）。`set_phase_cost` / `order_set_phase_children`
   让执行器复用规划的规则；`_and_or_cost` 拒绝自造第二个模型；
   `Planner._is_flat_plan` 与 `Executor._is_flat` 回答相关但**不同**的问题，
   docstring 明确写"neither may be derived from the other"。

另外两条"归属明确"：
- **阈值住在 `policies.py`**，`Planner` 传入、`Plan` 携带、执行器读取 —— 三层不会各有一份数字。
- **两种路由各记一份**：`Plan.routing`（估计）与 `ExecutionResult.routing`（实测），
  不同就写 note（70 条里响了 15 次）。

---

## 7. 论文可用表述 + 措辞纪律

> 查询规划层由三个对象构成：`Planner`（无状态策略，读上下文与阈值，产出一份计划）、
> `Plan`（不可变值对象：路由决定、预估择性、过取深度、外部作用域、解释性注记，
> 以及集合段条件的递归计划树）、`SetPhaseNode`（计划树节点：结构、成本、
> 以及"成本为何未知"的说明，其合法性由三条不变式在构造时强制）。
> 成本模型只定义一次（由物理算子的 `cost` 提供，按父节点求和或整体置为未知），
> 并通过 `set_phase_cost` / `order_set_phase_children` 借给执行器，
> 使"报告里讲的成本规则"与"实际执行的工作顺序"是同一套规则。
> 择性估计自叶子向上按独立性乘积聚合（含外部作用域的缩放），只用于决定路由与过取深度；
> 一旦集合段真正执行，路由由实测择性重新判定，两者不一致会被记录——
> 在 70 条结构查询上这一不一致出现 15 次。
> 计划与执行的分工是可检验的：规划阶段从不求值任何约束（只读取倒排表规模），
> 而执行器从不读取计划树或算子表，只使用约束树本身、文本、`top_k`、
> 阈值与过取深度——因此计划树可以被替换而不改变执行结果，它承担的是**解释**而非**指令**。

措辞纪律：
- 说"计划可审查/可解释"，不说"最优计划"——本层只做**一种**成本规则与**一次**路由判定。
- `over_fetch` 是**请求深度**，不是实测打分工作量。
- `estimated_selectivity` 是**提示**（独立性假设），任何"提升"结论都不能建立在它上面。
- 46.0 / 6.0 / 2000.0 是**排序用的成本代理**，不是时间测量。

---

## 8. 改进建议（不在本轮实现范围）

1. `_and_or_cost` 可加"未知成本的上/下界"（区间而非标量），让未知节点也能参与排序而不被推到末尾。
2. `Plan` 里补 `routing_thresholds_source` 或直接带 `policies` 版本/哈希，
   使报告能注明"这次判定用的是哪一版阈值"。
3. `_is_flat_plan` 与 `Executor._is_flat` 的差异值得写一条测试钉住（现在只靠 docstring 约定）。
4. `Planner` 目前只在 `semantic_graph.query()` 里被实例化；若将来引入多条路由策略
   （例如按塔定制阈值），应把它做成可注入的 **Strategy**，而 `Plan` 已经为此留好了字段。

---

## 9. 复现入口

```powershell
cd D:\learning\oop\p001\q4
cmd /c 'set "PYTHONUTF8=1" && D:\learning\oop\core-hub\Mandol\.venv\Scripts\python.exe planning_layer_demo.py > planning_layer_demo.log 2>&1'
```

- 演示脚本 / 日志：`p001/q4/planning_layer_demo.py` / `planning_layer_demo.log`（A–H 八节）
- `Not` 节点与无算子叶子的清点：`p001/q4/not_tally.log`
- 源码：`src/mandol/query/planner.py`（`SetPhaseNode` 83–174、`_cost_sort_key` 176–184、
  `_and_or_cost` 187–203、`_build_set_phase_node` 206–288、`_cached_set_phase_node` 291–304、
  `set_phase_cost` 307–318、`order_set_phase_children` 321–340、`_is_flat_plan` 343–356、
  `FilterRouting` 359–375、`Plan` 378–439、`Planner` 442–604）
- 阈值：`src/mandol/query/policies.py`（`ROUTING_THRESHOLD`，P6 起单阈值）
- 执行器读取 Plan 的位置：`src/mandol/query/executor.py` `run()` 653–763
