# 变化九：执行结果对象与可观察性（`ExecutionResult`）

> 范围：纯说明文档。本轮**不改 `src/`、不调用付费模型**，所有数字来自
> ① 直接读源码、② 离线 stub 演示（`p001/q4/execution_result_demo.py`）、
> ③ 已冻结的 70 条查询记录（`experiments/e1a/routing.jsonl.gz`、`experiments/e2/quality.jsonl.gz`）。
>
> 一句话：**把"返回一堆 hits"改成"返回一个带证据的结果对象"**——结果之外，
> 还返回它**是怎么被算出来的**，以及**它在哪一步被削短了**。

---

## 0. 变化前后

**变化前**（`Executor` 的返回就是一个命中列表）：

```python
hits = executor.run(...)        # List[ScoredHit]
```

拿到这个列表，你只能回答"结果是什么"，不能回答"为什么只有这么少 / 为什么空了 /
这次检索到底在哪个作用域里跑的 / 计划猜的路由对不对"。

**变化九之后**（`src/mandol/query/executor.py`，frozen dataclass）：

```python
@dataclass(frozen=True)
class ExecutionResult:
    """What one execution produced, plus the evidence of how."""

    candidates: CandidateSet
    hits: List[ScoredHit] = field(default_factory=list)
    trace: List[ExecutionStep] = field(default_factory=list)
    used_tree_evaluation: bool = False
    routing: Optional[Any] = None
    estimated_routing: Optional[Any] = None
    notes: Tuple[str, ...] = field(default=())
    prune: Optional[PruneOutcome] = None
    opaque_evaluations: int = 0
```

两个入口都返回它：`Executor.run(plan)`（计划驱动，生产路径）与
`Executor.execute(constraint, semantic_text, top_k)`（无计划，直连入口）。

---

## 1. 字段表

| 字段 | 类型 | 含义（论文口径） |
|---|---|---|
| `candidates` | `CandidateSet` | 集合段产出的**合格单元集合**；带 `size` / `universe_size` / `selectivity` / `int_ids`。它既是事实也是"下一个阶段的输入规模"。 |
| `hits` | `List[ScoredHit]` | 打分段（+ 可选剪枝）后的**最终有序结果**，每项 `(uid, score, method)`。 |
| `trace` | `List[ExecutionStep]` | **有序**步骤记录。每步记 `phase`（`set`/`score`/`prune`）、`operator`（可读描述）、`cost`（估计成本）、`input_size`、`output_size`、`elapsed_ms`、`note`。 |
| `used_tree_evaluation` | `bool` | **没走平坦快速路径**：树是嵌套的，或含本层无法表达为算子的节点。 |
| `opaque_evaluations` | `int` | 有多少个节点被**整棵交给** `Constraint.evaluate` 求值（"绕过算子表"的次数）。 |
| `routing` | `FilterRouting` | **实测**路由：集合段跑完之后，按真实候选数重新判定。 |
| `estimated_routing` | `FilterRouting` | 计划阶段的**估计**路由（从 `Plan.routing` 抄进来，便于对照）。 |
| `notes` | `Tuple[str, ...]` | 人类可读的证据串；`plan.notes` 也会被继承进来。 |
| `prune` | `Optional[PruneOutcome]` | 剪枝的完整记录：`selected` / `pool_before` / `pool_after_eligibility` / `dropped_ineligible` / `leaked`，另有 `eligibility_respected` 属性。 |

`used_tree_evaluation` 与 `opaque_evaluations` 必须**成对读**：
`(True, 0)` = 递归展开、没有交出任何节点；`(True, n)` = 递归了但 n 个节点被整体
交给 `Constraint.evaluate`；`(False, 0)` = 走了平坦快速路径。

三个**派生属性**（不存字段，从已有字段算出来，避免两份真相）：

```python
@property
def candidate_uids_size(self) -> int:      return self.candidates.size

@property
def set_phase_cost(self) -> float:         return sum(s.cost for s in self.trace if s.phase == "set")

@property
def routing_changed(self) -> bool:
    return (self.routing is not None and self.estimated_routing is not None
            and self.routing is not self.estimated_routing)
```

`as_dict()` 是**边界序列化**：把候选数/宇宙/选择率/两种路由/`routing_changed`/命中
（uid、score、method）/`used_tree_evaluation`/`opaque_evaluations`/`set_phase_cost`/
`prune`/`notes`/`trace` 一次性摊平成 JSON 友好的字典，并在**这里**才做四舍五入
（selectivity 6 位、cost 与 elapsed_ms 3 位）。内部保持全精度，落盘才截断。

---

## 2. 六个"结果不足"的诊断问题

一个只返回 `hits` 的接口，面对"结果太少 / 空 / 可疑"时回答不了下面六个问题。
变化九把每一个都映射到一个**字段**（而不是一句日志）：

| # | 诊断问题 | 靠什么回答 | 判定信号 |
|---|---|---|---|
| 1 | **合格集本身是不是空的？**（约束把集合清空了） | `candidates.size`、`routing == SKIP`、`notes` | `routing=skip` + note `"eligible set is empty: recall skipped"`；`trace` 里**没有** `score` 步 |
| 2 | **检索到底跑没跑、在哪个作用域跑的？** | `trace` 的 `score` 步：`operator`（含 `top_k`）、`input_size`、`note` | 无约束时 `input=universe` 且 note `"no structural constraint: recall ran unscoped"`；POST 时 note `"post-filtered"` |
| 3 | **是不是剪枝把结果砍短了？** | `prune`（`pool_before` → `selected`）、`notes`、`trace` 的 `prune` 步 | note `"prune kept k of n recalled hits"`；`prune.eligibility_respected`（`leaked == 0`） |
| 4 | **是不是 post 路由的全局截断没凑满 `top_k`？** | `notes` + `hits` 长度 + `trace` 的 `score.top_k` | note `"post-filter returned m of k requested: survivors ranked below the global cut of F"` |
| 5 | **是不是计划的"独立性假设"把路由判错了？** | `routing` vs `estimated_routing` 与 `routing_changed` | note `"routing revised from X to Y: measured selectivity a vs estimated b"` |
| 6 | **树是被完整下推了，还是绕过算子表整棵求值了？** | `used_tree_evaluation` + `opaque_evaluations` + `trace` 里的 `opaque(...)` 步 | 嵌套全叶子：`tree=True, opaque=0`；含自定义叶子：`tree=True, opaque=1` + note `"no physical operator for this leaf type (CustomLeaf)"` |

**离线演示（合成上下文 + 桩检索器，无模型调用）**：脚本
`p001/q4/execution_result_demo.py`，日志 `p001/q4/execution_result_demo.log`，
每个场景只让**一种**失败模式占主导。

| 场景 | 对应问题 | 观测到的关键读数 |
|---|---|---|
| **S1** `memory_level=L9`（属性已索引，但没有单元有这个值） | 1 | `candidates=0/200`、`routing=skip`、`hits=0`、note `eligible set is empty: recall skipped`、`trace` 只有集合段一步 |
| **S2** `topic=cats`（属性**根本没被索引**） | 1（见 §3 的盲区） | 与 S1 逐字段相同（除 `trace` 里的约束文本） |
| **S3** 合格集 10/50（ρ=0.20 ≤ T=0.30 → pre），剪枝器只留 1 条 | 3 | `routing=pre_filter`、`prune={'selected':1,'pool_before':5,...}`、note `prune kept 1 of 5 recalled hits` |
| **S4** POST（ρ=0.40 > T），全局截断 20 里只有 3 个合格 | 4 | `hits=3`、note `post-filter returned 3 of 5 requested: survivors ranked below the global cut of 20` |
| **S5** 两个叶子各 0.50/0.55、实际联合 0.50 | 5 | 估计 `pre_filter (0.2750)` → 实测 `post_filter (0.5000)`、`routing_changed=True`、note `routing revised from pre_filter to post_filter` |
| **S6a** 嵌套 `OR(AND(a,b), c)`，全是已知叶子 | 6 | `used_tree_evaluation=True`、`opaque_evaluations=0`、`trace` 有 `and(2 children)`/`or(2 children)` 步 |
| **S6b** 同结构但一个叶子是调用方自定义谓词 | 6 | `used_tree_evaluation=True`、`opaque_evaluations=1`、`trace` 有 `opaque(custom(x))` 步、note 说明"没有物理算子" |
| **S7** `constraint=None`（纯语义检索） | 2 | `routing=none`、`set_phase_cost=0`、`score` 步 `input=60`（= 宇宙）、检索器收到 `candidate_uids=None` |

> S6a/S6b 的对比就是那句 docstring 的实证："**`used_tree_evaluation` 说的是
> '我们递归了'，`opaque_evaluations` 说的是'我们放弃了某个节点'，这两件事不是同一句话。**"

**生产数据上的分布（70 条冻结查询，每塔独立上下文 = 484 / 680 / 226）**：
`opaque_evaluations` 是 `0`×64、`1`×6；`used_tree_evaluation` 是 `True`×7、`False`×63；
`routing_changed` 15/70（13 条 `post→in`、2 条 `in→post`）；实测路由 47 `in` / 23 `post`
（0 `pre`、0 `skip`）；`notes` 出现在 **42/70** 条查询上
（`post-filter over-fetch 计划` 34、`独立性假设注意` 27、`routing revised` 15、
`post-filter 截断不足` 13、时间轴提示 14、`set_phase_root describes...` 7）。

> **引用 routing 计数必须写明 universe。** 同样这 70 条约束，换成**合并宇宙 1 390**
> 复算（`tools/verify_index_against_oracle.py` 的 Planner→Executor 段），实测分布变成
> **1 `pre` / 65 `in` / 4 `post`**。因为 ρ = |cand| / universe，分母换了，
> 阈值 0.3 两侧的归属就跟着换。两组数字都对，**不是**一处笔误——
> 但混用就是错的。

---

## 3. 可观察性的边界（诚实清单）

**①"空集"无法归因。** S1 与 S2 除了 `trace` 里的约束文本之外**逐字段相同**：
`AttrCond` 对"属性未被索引"和"没有单元取这个值"都返回空 `CandidateSet`（`MissingPolicy.EXCLUDE`），
**没有任何字段**记录 `unindexed` 这个事实。这正是 P5 的根因。要修，得让
`CandidateSet` 或集合段步骤带上一个"能力缺失"的原因码，而不是靠人去比对约束文本。

**②`fetch` 不是字段。** post 分支实际向检索器请求的深度
（`post_fetch_depth(top_k, over_fetch, universe)`）只出现在
`trace` 的 `score` 步 `top_k` 和 note 字符串里，`ExecutionResult` 没有结构化的
`fetch` 字段。结果是评测脚本只能从**别的对象**上重新推导它：
`tools/run_routing_experiment.py` 写的是
`requested_fetch = int(getattr(plan, "over_fetch", 0) or TOP_K)`——读的是 `Plan`，
不是 `ExecutionResult`。

**③`estimated_selectivity` 只在 note 里。** 它存在于 `Plan`；结果对象里只以
`"estimated 0.2750"` 这种文本形式出现在 `routing revised` 的 note 中。

**④`elapsed_ms` 的口径。** 集合段/打分段/剪枝步各自在 `time.perf_counter()`
两侧测了一次并写入该步，但 `run()` 里**为外部作用域追加的那一步**
（`external_scope(N uids)`）没有计时，落在默认值 `0.0`。所以 `trace` 可以做
"哪一步慢"的对照，**不能**当成端到端延迟的权威测量——本课题因此也从不从
`ExecutionResult` 声称"延迟没有增加"。

**⑤`notes` 是给人读的字符串。** 需要机器读时必须重解析；它适合当"审计线索"，
不适合当"统计口径"。评测因此把关键读数同时存进了记录字段
（`routing_changed`、`shortfall`、`requested_fetch`、`eligible_survivors` 等）。

**⑥28 条"零 note"不是没发生事。** notes 只在需要解释的路径上写；无约束、
无剪枝、路由没变、也没截断不足的查询就是安静的。`42/70` 有 note，
不等于 `28/70` 什么都没做。

---

## 4. Result Object 惯用法（可写进方法章）

1. **返回"结果 + 证据"，而不是只返回答案。** 结果对象把"执行过程的可解释性"
   变成 API 契约的一部分：不记 `trace`/`notes` 就不是完整的结果。
2. **frozen dataclass + 默认值**：结果不可变，可安全地传给评测、写进记录、被多方读取；
   可选部分用 `field(default_factory=...)` 或 `None`，避免"半个结果"。
3. **派生值用 `@property`，不存字段**（`candidate_uids_size`、`set_phase_cost`、
   `routing_changed`）：单一数据源，不可能与字段不一致。
4. **命名记录替代"更宽的元组"。** `SetPhaseOutcome` 的 docstring 把这条原则写明：
   > "A named record rather than a wider tuple, because the set phase now reports
   > *three* independent facts and both entry points have to pass all of them through."

   同样的手法用在 `ExecutionStep`、`PruneOutcome`、`ExecutionResult`。
5. **执行期的可变簿记不进结果。** `_TreeRun`（`opaque_evaluations` 计数器 +
   `cost_cache` 字典）是递归求值过程中的可变累加器，只在收尾时把**数字**抄进
   `ExecutionResult`；结果对象里没有任何可变容器被后续代码继续改。
6. **在边界上序列化、在边界上取整**（`as_dict()`）。
7. **每一处"静默"都换成一句 note。** 截断不足、剪枝砍短、路由被推翻、空集跳过、
   无约束全局检索——五种情况以前都是"结果就是少了几条"，现在都有一句可引用的话。

---

## 5. Plan 与 ExecutionResult 的分离（估计 / 实测）

| | `Plan`（`planner.py`） | `ExecutionResult`（`executor.py`） |
|---|---|---|
| 语义 | **意图与预估**，不查数据 | **事实与证据**，全部来自这次执行 |
| 路由 | `routing`（估计，由叶选择率相乘得出） | `routing`（**实测**，集合段之后按真实候选数重判） |
| 选择率 | `estimated_selectivity` | `candidates.selectivity`（真实） |
| 过取 | `over_fetch`（仅估到 POST 时非零） | 不在结果里（见 §3②） |
| 结构 | `set_phase_root` / `set_operators` / `set_phase_order` | `trace`（真正跑过的步骤） |

**执行器实际从 `Plan` 读的东西只有这些**：
`constraint`、`external_uids`、`scoring.semantic_text`、`top_k`、
`routing_threshold`（缺省回落到 `policies`；P6 起单阈值）、
`routing`（**只当标签**，会立刻被实测值覆盖）、`over_fetch`、
`estimated_selectivity`（**只用于写 note**）、`notes`。
`set_phase_root` / `set_operators` / `set_phase_order` **从不被读**——
这是前一轮用 A/B/C/D 四臂对比验证过的（计划树最小化前后，执行结果逐位一致）。

**分离带来的三件事**：
- 估计错了可以被**发现而不是掩盖**：`routing_changed` + 那句 note 就是"独立性假设
  错到什么程度"的具体度量。本轮 70 条里它响了 15 次。
- 计划可以替换/覆盖，而**结果契约不变**：`run()` 只承诺"执行这棵树 + 按实测路由调度"。
- 评测可以**把两边一起落盘**并逐条对照（E2 的 `estimated_route` / `measured_route`
  就是在做这件事）。

**代价，也是要注意的**：`execute()` 不走 `Plan`，因此
`routing` / `estimated_routing` 是 `None`、`routing_changed` 恒 `False`、
也没有 post 分支（`run()` 里的 POST 逻辑它没有）。所以
**"能观察路由"这件事只在计划驱动路径上成立**；直连入口只提供候选集、trace、剪枝与 hits。

---

## 6. 论文可用表述（建议口径 + 措辞纪律）

> 我们把执行器的返回类型从命中列表改成了 `ExecutionResult`：除了最终命中，它还携带
> 集合段的候选集合、逐步骤的执行轨迹（算子、估计成本、输入/输出规模、单步耗时）、
> 计划估计路由与实测路由、剪枝的资格守卫记录，以及一组把"结果被削短的原因"写成
> 可引用句子的诊断信息。这样做的目的不是"多加日志"，而是让**每一个结果不足的
> 情形都能被归因**：空合格集、剪枝、post-filter 的全局截断、被推翻的路由估计、
> 以及树是否真的被下推（`used_tree_evaluation` 与 `opaque_evaluations` 分别回答
> "是否递归"和"是否交回通用求值"）。执行轨迹给出的是**每一步的请求规模与请求深度**；
> 我们据此可以判断调度是否按预期发生，但**不据此声称端到端延迟**。

措辞纪律（与前几轮一致）：
- 说"可归因/可解释"，不说"零开销"；说"未测到明显增加的延迟"，不说"免费"。
- `trace` 里的 `top_k` 是**请求深度**，不是实测打分工作量。
- `opaque_evaluations = 6`（70 条里 6 条各 1 个）是**事实陈述**，不是"性能指标"。
- 不要把 `used_tree_evaluation=True` 说成"树被下推了"——下推与否要看
  `opaque_evaluations` 是否为 0。

---

## 7. 改进建议（不在本轮实现范围）

1. 给 `CandidateSet` / 集合段步骤加**原因码**（`unindexed_attribute` vs `no_match`），
   消掉 §3① 的盲区——这是 P5 那类静默失败的根治方式。
2. 把 `fetch`（实际请求深度）与 `estimated_selectivity` **提升为字段**
   （`requested_fetch: Optional[int]`、`estimated_selectivity: Optional[float]`），
   让 `as_dict()` 可被机器直接消费，评测不必再回读 `Plan`。
3. 给 `external_scope` 那一步补计时，使 `trace` 的时间口径一致。
4. 让 notes 带**类型标签**（`("routing_revised", {...})`），文本留给渲染层——
   保持"人能读"与"机器能算"两不误。

---

## 8. 复现入口

```powershell
$env:PYTHONUTF8 = "1"
# 离线 stub 演示（无模型调用，约 1 秒）
& D:\learning\oop\core-hub\Mandol\.venv\Scripts\python.exe `
    D:\learning\oop\p001\q4\execution_result_demo.py `
    *> D:\learning\oop\p001\q4\execution_result_demo.log
```

- 演示脚本：`p001/q4/execution_result_demo.py`；日志：`p001/q4/execution_result_demo.log`
- 生产 tally：`p001/q4/notes_tally.log`（notes 分类）、`p001/q4/prod_tally.log`（路由/短少/最小候选数）
- 源码：`core-hub/Mandol/src/mandol/query/executor.py`
  （`ExecutionStep` 145–166、`SetPhaseOutcome` 169–182、`_TreeRun` 185–192、
  `ExecutionResult` 195–263、`run()` 653–763、`execute()` 767–792）、
  `retriever_adapter.py`（`PruneOutcome` 91–112）
