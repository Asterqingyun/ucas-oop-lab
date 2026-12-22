# Mandol 融合索引增强 — 技术参考（代码级）

> 这份文档是给"以后要改这套代码的人"看的：**机制怎么工作、关键代码在哪、为什么这么写**。
> 结论与实验数字见 `final-report.md` 与各专项报告；本页只讲**实现与代码**。
> 全部代码片段复制自当前仓库（基线 `dsh/q2-answer-quality`）。

---

## 0. 全景：一次复合查询从 question 到 hits

```
MemoryQuery(semantic_text, constraints, top_k, methods, fusion, rerank)
      │
      ▼  Planner.plan()                      ← 只估计，不查数据
Plan(routing, constraint, estimated_selectivity, over_fetch, set_phase_root, ...)
      │
      ▼  Executor.run()                      ← 集合段 + 打分段
  1) 集合段 run_set_phase(constraint)  ──► CandidateSet（合格单元集合）
  2) 用【实测】selectivity 重新决定路由（估计可能被推翻）
  3) 打分段 run_score_phase(text, scope) ──► ScoredHit[]
  4) 可选剪枝 _run_prune(hits, candidates) ← 只能对输入取子集（守卫）
  5) post 路由只保留合格单元、按 top_k 截断
      │
      ▼
ExecutionResult(candidates, hits, trace, routing, estimated_routing, notes, prune, opaque_evaluations)
```

三条不变式（每一轮都在验证）：

1. **估计只用于调度**：`Plan.routing` 是估计，`ExecutionResult.routing` 才是实测；
   两者不同会写进 `notes`。
2. **集合段与打分段是两件事**：集合段是纯集合运算；打分段才碰检索后端。
3. **剪枝有守卫**：`PruneAdapter` 在资格集之后再作用，**只能丢合格单元的子集**，绝不引入不合格单元。

---

## 1. 约束层（`src/mandol/query/constraints.py`）

### 1.1 协议（P1）：遍历不认具体类型

```python
class Constraint(ABC):
    def is_composite(self) -> bool:
        """Whether this node combines other constraints."""
        return False

    @property
    def children(self) -> Tuple["Constraint", ...]:
        """Direct children in declaration order; empty for leaves."""
        return ()

    def walk(self) -> Iterator["Constraint"]:
        """Yield every node of this subtree, self first (pre-order).

        The single traversal implementation in the layer: it recurses through
        ``children``, which is why it never mentions a concrete node type.
        """
        yield self
        for child in self.children:
            yield from child.walk()

    def leaves(self) -> List["Constraint"]:
        """Yield the non-composite predicates, i.e. the ones with real cost."""
        return [c for c in self.walk() if not c.is_composite]
```

复合节点只声明两件事（`ConstraintSet`：`is_composite=True` + `children` 返回字段元组；
`Not`：`is_composite=True` + `children` 返回 `(self.child,)`）。
**新增一个复合节点不需要改基类**——测试 `test_new_composite_node_needs_no_base_class_change`
用仓库外定义的新节点验证过这一点。

### 1.2 叶子算子与"缺失值"语义

```python
class MissingPolicy(str, Enum):
    EXCLUDE = "exclude"   # 闭世界：没有这个值 = 不匹配
    KEEP    = "keep"      # 开世界：没有这个值 = 不适用，保留该单元

class AttrCond(Constraint):
    attr: str; value: Any; op: str = "eq"
    missing: MissingPolicy = MissingPolicy.EXCLUDE
```

`AttrCond.evaluate` 的核心（也是 P5 那个"静默空集"的来源）：

```python
def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
    universe = ctx.total_units
    matched = np.empty(0, dtype=np.int64)
    indexed = False
    for value in self._values():
        hit = ctx.attr_match_ids(self.attr, value)
        if hit is None:            # ← 这个属性**根本没被索引**
            indexed = False
            break
        indexed = True
        matched = np.union1d(matched, np.asarray(hit, dtype=np.int64))
    if not indexed:
        # capability absent entirely -> the policy decides
        return (CandidateSet.full(universe)
                if self.missing is MissingPolicy.KEEP
                else CandidateSet.empty(universe))     # ← EXCLUDE 时是空集，且不报错
```

> **这是 P5 的根因**：`speaker` 不在 `DEFAULT_ATTRIBUTES` 里 → 未索引 → `EXCLUDE` → **空候选集**。
> "属性没索引"和"没有单元有这个值"在返回值上不可区分。
> 测试 `test_attrcond_on_an_unindexed_attribute_is_silently_empty` 把这两个分支都钉住了。

### 1.3 时间轴与区间

```python
class TimeRange(Constraint):
    axis: TimeAxis                # 必须显式给：EVENT 或 RECORD
    start: Optional[datetime] = None
    end:   Optional[datetime] = None
    missing: MissingPolicy = MissingPolicy.EXCLUDE
```
`__post_init__` 拒绝 `start >= end`，并要求至少一个端点（区间是半开 `[start, end)`）。
**轴必须由调用方命名**，因为覆盖是互补的：hierarchical/episodic 有 event 时间，
entity-relation 有 record 时间——"哪个字段能解析就用哪个"不是一个有意义的默认。

### 1.4 `Not` 的估计（P3）：绝不求值子节点

```python
def estimate_selectivity(self, ctx: ConstraintContext) -> float:
    """A conservative estimate that never evaluates the child.

    The old version computed ``self.evaluate(ctx).size / total``, which meant
    *planning* ran the query -- a layer violation ...
    """
    if self.missing is MissingPolicy.KEEP:          # 开世界否定就是普通补集
        return max(0.0, min(1.0, 1.0 - self.child.estimate_selectivity(ctx)))
    if ctx.total_units == 0:
        return 0.0
    return 1.0        # EXCLUDE：未知区域不是单个选择率能表达的 → 保守 1.0
```

`ConstraintSet` 的估计是**乘积**（假设独立）：

```python
if self.op is LogicalOp.AND:
    result = 1.0
    for child in self.children:
        result *= child.estimate_selectivity(ctx)
    return float(max(0.0, min(1.0, result)))
```

> 独立性假设意味着**估计可能被实测推翻**——这正是执行器要"实测后重新路由"的原因。

---

## 2. 规划器（`src/mandol/query/planner.py`）

> 规划层的对象建模（`Plan` 12 字段 + 1 property、`SetPhaseNode` 三条不变式）、
> 成本分析三规则、预估与路由（含 70 条的 `routing_changed` 归因）、
> 计划解释与关注点分离的三条界线，见 `planning-layer.md`；本节只讲机制要点。

### 2.1 集合段树（P2）：Plan 如实保留条件树

```python
@dataclass(frozen=True)
class SetPhaseNode:
    label: str
    kind: str                                     # leaf | and | or | not | composite
    cost: Optional[float] = None                  # None = 未知，绝不强制成 0.0
    children: Tuple["SetPhaseNode", ...] = ()
    note: Optional[str] = None
```

（`kind` 的 5 个取值是 `SET_PHASE_KINDS = {leaf, and, or, not, composite}`；
三条不变式由 `__post_init__` 强制：`kind` 必须合法、leaf 不能有孩子、
非 leaf 至少要有一个孩子。）

`SetPhaseNode` 存在的意义：`Plan` 不再把条件树压平成叶子列表（P2 之前那样做是"说谎"——
`Plan` 声称描述查询但其实丢了树形）。代价是叶子要排序：

```python
def _cost_sort_key(node: SetPhaseNode) -> Tuple[bool, float]:
    """Known costs ascending, unknown costs last, ties in declaration order.

    ``sorted`` is stable, so the last component (declaration order) needs no key.
    Putting unknown costs *last* rather than first is deliberate: an unknown cost
    must not be allowed to look like the cheapest predicate and win the front of
    the plan view.
    """
    return (node.cost is None, 0.0 if node.cost is None else float(node.cost))
```

复合节点的成本是**求和**，且只在所有子树成本已知时才算得出：

```python
def _and_or_cost(children: Tuple[SetPhaseNode, ...]) -> Tuple[Optional[float], Optional[str]]:
    """Sum the children's costs, or report the aggregate as unknown."""
    costs = [child.cost for child in children]
    if any(cost is None for cost in costs):
        unknown = sum(1 for cost in costs if cost is None)
        return None, (f"aggregate cost unknown: {unknown} of {len(costs)} subtree(s) "
                      f"have no known cost")
    return float(sum(costs)), None
```

`_cached_set_phase_node` 的 memo 是 `id(constraint) -> (constraint, node)`（存着 `constraint`
本身，防止 id 被回收后错配）。**`Planner.plan()` 并不用它**——`plan()` 调
`_build_set_phase_node(query.constraints, self.ctx)`，不带 cache，所以计划输出与 P2 逐位一致；
这个 memo 只被 `set_phase_cost` / `order_set_phase_children` 经
`_TreeRun.cost_cache` 使用（70 条查询上 139 个约束节点、0 个重复 id → 0 次命中）。

### 2.2 路由阈值（唯一定义处：`policies.py`，P6 起只有一个）

```python
ROUTING_THRESHOLD = 0.3     # ρ ≤ 0.3 → pre-filter（候选集内检索）；ρ > 0.3 → post-filter
```

P6 之前是两阈值三档（`PRE_FILTER_MAX = 0.001` / `POST_FILTER_MIN = 0.3` + `IN_FILTER`）。
"pre" 与 "in" 在这套代码里是**同一次调用**（一次 scoped 搜索，`candidate_uids` 下推），
所以第二个常量只是给一个改不了的行为贴标签——已删除。
`Planner(ctx, routing_threshold=0.0)` = 恒 post、`= 1.0` = 恒 pre（E2 的两个固定策略）。

`MAX_OVERFETCH = 20`（over-fetch 的上界倍数）定义在 **`planner.py`**，不在 `policies.py`。

### 2.3 过取算术

```python
def _over_fetch(self, top_k: int, selectivity: float) -> int:
    """How many hits to pull so that ``top_k`` survive a post-filter."""
    if selectivity <= 0.0:
        return top_k
    needed = int(math.ceil(top_k / selectivity))
    return max(top_k, min(needed, top_k * MAX_OVERFETCH))
```

### 2.4 估计路由

```python
def _routing_for(self, selectivity: float) -> FilterRouting:
    if selectivity <= self.routing_threshold: return FilterRouting.PRE_FILTER
    return FilterRouting.POST_FILTER
```
阈值可由 `Planner(..., routing_threshold=...)` 覆盖，
**plan 记录自己那一份**（`Plan.routing_threshold`），执行器读 plan 的值——自定义阈值的 planner 不会被静默覆盖。

---

## 3. 执行器（`src/mandol/query/executor.py`）

### 3.1 P4：post-filter 的 fetch 下限

```python
POST_FETCH_FLOOR_MULTIPLIER = 4

def post_fetch_depth(top_k: int, over_fetch: int, universe: int) -> int:
    """How deep a post-filter should fetch.

    Four clauses, each answering a measured failure:
    * ``top_k``      -- never fetch less than the caller asked for;
    * ``over_fetch`` -- a larger estimate-driven over-fetch must not be
                        squeezed back down by the floor;
    * ``4 * top_k``  -- the floor itself, which rescues the "estimated
                        pre_filter, measured post_filter, over_fetch == 0" case;
    * ``min(universe, ...)`` -- never ask for more units than exist.
    """
    return min(int(universe),
               max(int(top_k), int(over_fetch),
                   POST_FETCH_FLOOR_MULTIPLIER * int(top_k)))
```

为什么需要它：`plan.over_fetch` 由**估计**选择率算出；当估计说 `pre_filter`（`over_fetch == 0`）
而**实测**说 `post_filter` 时，post 分支此前只取 `top_k` 条——**不可能比基线多**。
实测（conv-26，70 条）里 9 条查询与基线**完全相同**、13 条返回不足。
加下限后 A1_auto R@50 0.6880 → **0.7000**，shortfall 13 → **1**，与 E2 的 `floor200` 逐位相同。

### 3.2 实测路由（估计可能被推翻）

```python
measured_routing = getattr(plan, "routing", None)
if getattr(plan, "constraint", None) is not None:
    if candidates.is_empty():
        measured_routing = FilterRouting.SKIP
    else:
        measured_routing = _routing_for(
            candidates.selectivity,
            getattr(plan, "routing_threshold", None),
        )
    estimated = getattr(plan, "routing", None)
    if estimated is not None and estimated is not measured_routing:
        notes.append(f"routing revised from {estimated.value} to "
                     f"{measured_routing.value}: measured selectivity "
                     f"{candidates.selectivity:.4f} vs estimated ...")
```

### 3.3 三个分支（含"零约束不要下推 scope"）

```python
if measured_routing is FilterRouting.SKIP:
    notes.append("eligible set is empty: recall skipped")
elif measured_routing is FilterRouting.POST_FILTER:
    fetch = post_fetch_depth(top_k, int(getattr(plan, "over_fetch", 0) or 0),
                             self.ctx.total_units)
    hits, score_trace = self.run_score_phase(semantic_text, None,
                                             top_k=fetch, filter_to=candidates)
elif measured_routing is FilterRouting.NONE:
    # No structural half at all, so the eligible set *is* the universe.
    # Passing that CandidateSet as the scope asks every backend to build and
    # intersect a candidate_uids filter that cannot exclude anything:
    # identical answer, measurable waste.  ``scope=None`` is the request it means.
    hits, score_trace = self.run_score_phase(
        semantic_text, None, top_k=top_k,
        note="no structural constraint: recall ran unscoped")
else:                                          # PRE_FILTER：在资格集内检索
    hits, score_trace = self.run_score_phase(semantic_text, candidates, top_k=top_k)

hits, prune_outcome, prune_trace = self._run_prune(hits, candidates)  # 剪枝有守卫
...
if measured_routing is FilterRouting.POST_FILTER:
    if len(hits) < top_k:               # 返回不足要写进 notes，不能静默
        notes.append(f"post-filter returned {len(hits)} of {top_k} requested: "
                     f"survivors ranked below the global cut of {fetch}")
    hits = hits[:top_k]
```

### 3.4 集合段求值：平坦 / 递归 / 复合 / opaque（P3）

| 方法 | 什么时候走 | 说明 |
|---|---|---|
| `_run_flat` | 整棵树只有一种逻辑算子（`_is_flat` 返回 `AND`/`OR`） | 退化成一次叶子集合的并/交，最快 |
| `_run_tree` | 树形结构混合算子 | 递归求值，按 `SetPhaseNode` 的结构 |
| `_run_composite` | 节点声明 `is_composite` 但没有专用算子 | 走 `children` 递归 |
| `_run_opaque` | 叶子没有对应 `Operator` | **直接调 `constraint.evaluate`** 并把它计入 `opaque_evaluations` |

`opaque_evaluations` 是一个可观察量：它统计"绕过了算子表直接求值"的次数。
在冻结的 70 条查询上它恒为 **6**——三轮（P2 → P3 → P4）都没变。

### 3.5 结果对象：`ExecutionResult`（变化九）

`run()` / `execute()` 返回的不是命中列表，而是一个 frozen dataclass
（`candidates` / `hits` / `trace` / `used_tree_evaluation` / `routing` / `estimated_routing` /
`notes` / `prune` / `opaque_evaluations`，派生属性 `candidate_uids_size` /
`set_phase_cost` / `routing_changed`，以及 `as_dict()`）。它把"结果被削短的原因"
变成可引用的证据：空合格集、剪枝、post-filter 全局截断、被推翻的估计路由、
树是否真的被下推。**字段表、六个诊断问题的映射、可观察性的盲区（未索引属性无法归因、
`fetch` 与 `estimated_selectivity` 只在 note 文本里）见 `execution-result-observability.md`。**

---

## 4. 上下文与属性词表（`src/mandol/query/memory_context.py`，P5）

> 数据访问层的两条设计原则（信息隐藏 / 依赖倒置）、协议面、能力表读数、
> 三个可互换实现与协议渗漏点，见 `data-access-layer.md`；本节只讲 P5 的属性词表。

```python
DEFAULT_ATTRIBUTES = (
    "memory_level", "content_type", "summary_type", "is_structured",
    "entity_type", "node_type", "fact_type", "memory_type",
    "speaker",          # ← P5
)

def default_attribute_getter(unit: Any) -> Dict[str, Any]:
    """Read the known filter attributes off a unit, ``raw_data`` first."""
    raw = getattr(unit, "raw_data", None) or {}
    meta = getattr(unit, "metadata", None) or {}
    out: Dict[str, Any] = {}
    for attr in DEFAULT_ATTRIBUTES:
        value = raw.get(attr)
        if value is None:
            value = meta.get(attr)
        if isinstance(value, _SCALARS):     # 列表/字典不能当 postings key
            out[attr] = value
    return out
```

**P5 的第二个决定（重要）**：`speaker` **没有**镜像进
`tools/build_constraint_queries.ATTRIBUTE_SOURCES`。那张表被 `generate()` **枚举**：

```python
# tools/build_constraint_queries.py
# NOTE (P5): this table is deliberately NOT kept in step with
# ``mandol.query.memory_context.DEFAULT_ATTRIBUTES`` any more.  Adding ``speaker``
# here also changes what :func:`generate` enumerates: the attribute/boolean query
# generator walks this mapping, so the E1a/E1b/E2 query set silently grew from 70
# to 72 rows and the routing split moved from 1/65/4 to 1/66/5.
```

> 教训：**往共享注册表加字段之前，先查谁在枚举它**，不要只查谁在读它。

---

## 5. QA 评测三件套（`tools/`）

### 5.1 Q0 就绪检查（`tools/check_qa_readiness.py`）

判定四关：R1 证据↔QA 链接、R2 gold 字段、R3 条件来源、R4 回答器。
三态判词是这一段的核心设计：

```python
def line(label, head, *notes): ...

if answerer.get("chat_models"):        line("R4 answerer", "PASS", ...)
elif answerer.get("credentials"):      line("R4 answerer", "PASS", ...)
elif not answerer.get("probed"):       line("R4 answerer", "UNDECIDED",
                                            "the outbound probe was skipped ...")
elif answerer.get("network_ok"):       line("R4 answerer", "OPEN", ...)
else:                                  line("R4 answerer", "FAIL", ...)
```

**"没测"不能写成"测到了否"**——跳过探针时判 `UNDECIDED`，不是 `FAIL`。
网络探针每主机重试 N 次并打印 `k/N attempts reached`（一次成功不算"有网络"）。

### 5.2 Q1 只读问句解析器（`tools/build_qa_conditions.py`）

```python
RULES_VERSION = "qa-parser-v1"
# 别名表来自样本冻结文件，没有内建默认值
AliasMap = Mapping[str, Sequence[str]]

def parse_question(question: str, aliases: AliasMap) -> Dict[str, Any]:
    """Parse one question into a condition spec.  The only input is the text."""
    names, spans = _person_spans(question, aliases)
    dates = _date_spans(question)

    rules, children, abstain_reason = [], [], None

    if len(names) == 1:                                   # 规则 S：恰好一个人名
        rules.append("speaker")
        children.append({"kind": "attr", "attr": "speaker", "op": "eq", "value": names[0]})
    elif len(names) > 1:
        abstain_reason = "speaker_ambiguous"

    anchored = []
    unanchored = False
    for span in dates:
        rng = _range_for(span)                            # 规则 T：可锚定日期
        if rng is None:
            unanchored = True
            continue
        anchored.append(rng)

    if len(set(anchored)) > 1:
        abstain_reason = abstain_reason or "multiple_dates"
        anchored = []
    elif anchored:
        start, end = anchored[0]
        rules.append("time")
        children.append({"kind": "time_range", "axis": "event",
                         "start": start.isoformat(), "end": end.isoformat()})
    elif dates and unanchored and abstain_reason is None:
        abstain_reason = "date_without_year"

    if abstain_reason is None and not children:
        abstain_reason = "no_condition"
    if abstain_reason is not None:
        children, rules = [], []                          # 弃权时**不发条件**

    constraint = (None if not children else
                  children[0] if len(children) == 1 else
                  {"kind": "all_of", "children": children})
    return {"rule_version": RULES_VERSION, "rules": rules, "constraint": constraint,
            "abstain": constraint is None, "abstain_reason": abstain_reason,
            "spans": {...}, "persons": names}
```

`schema→Constraint` 的重建（Q1 工具与 Q2 工具共用）：

```python
def condition_from_spec(spec):
    if not spec: return None
    if spec["kind"] == "attr":
        return AttrCond(spec["attr"], spec["value"], op=spec.get("op", "eq"))
    if spec["kind"] == "time_range":
        return TimeRange(axis=TimeAxis(spec["axis"]),
                         start=datetime.fromisoformat(spec["start"]),
                         end=datetime.fromisoformat(spec["end"]))
    if spec["kind"] == "all_of":
        return all_of(*[condition_from_spec(c) for c in spec["children"]])
```

**冻结**：写字节（`write_bytes`）+ sha256 sidecar，`--check` 逐字节复现。
（`write_text` 在 Windows 会把 `\n` 换成 `\r\n`，让"解析结果哈希"与"文件哈希"对不上。）

### 5.3 样本绑定词表（`tools/build_sample_speakers.py`）

```python
MIN_ALIAS_LENGTH = 3
MIN_ALIAS_OCCURRENCES = 2
MIN_CAPITALIZED_SHARE = 0.95        # ← 挡掉 "And"（conv-44，大写占比 0.021）

def build_inventory(sample_id, sample):
    declared, facts = participant_inventory(sample)     # speaker_a / speaker_b
    turns = _dialogues(sample["conversation"])
    transcript = " ".join(str(t.get("text") or "") for t in turns)
    words = re.findall(r"\b[A-Za-z][A-Za-z']{2,}\b", transcript)
    counts = Counter(w.lower() for w in words)
    caps = Counter(w.lower() for w in words if w[0].isupper())

    people = []
    for name in declared:
        aliases = [{"alias": name, "source": "declared_participant"}]
        for length in range(MIN_ALIAS_LENGTH, len(name)):
            prefix = name[:length]
            if any(prefix.lower() == m.lower() or m.lower().startswith(prefix.lower())
                   or prefix.lower().startswith(m.lower()) for m in declared if m != name):
                continue
            total = counts.get(prefix.lower(), 0)
            if total < MIN_ALIAS_OCCURRENCES:
                continue
            share = caps.get(prefix.lower(), 0) / total
            if share < MIN_CAPITALIZED_SHARE:            # ← 关键过滤
                continue
            aliases.append({"alias": prefix, "source": "diminutive_in_transcript",
                            "occurrences": total, "capitalized_share": round(share, 4)})
        people.append({"name": name, "aliases": aliases})
    return {...}      # 含 never_read 清单：问题/答案/证据/快照/检索输出
```

### 5.4 Q2 回答与判决（`tools/run_qa_answer_eval.py`）

**上下文渲染（两次修出来的）**：

```python
def build_context(uids, unit_text, config):
    """Render the context, truncating at **whole-unit** boundaries.

    A plain ``joined[:budget]`` slice was wrong ...: at K=50 every context was cut
    at exactly 6000 characters, which kept ~24 units ...
    """
    budget = int(config["context"]["char_budget"])
    sep = config["context"]["join"]
    lines, included, used = [], [], 0
    for uid in uids:
        line = unit_text.get(uid, f"[unknown unit] {uid}")
        extra = len(line) + (len(sep) if lines else 0)
        if used + extra > budget:
            break
        lines.append(line); included.append(uid); used += extra
    return sep.join(lines), included
```

`load_unit_text` 的字段顺序是**语义问题**：

```python
for field in field_order:          # ["text_content", "message", "original_text"]
    value = raw.get(field)
    if isinstance(value, str) and value.strip():
        text = value; break
```
`text_content` 优先——它是**检索通道索引的那段文本**，并且含 `blip_caption` / `image_keywords`
（conv-26 有 116 个单元的答案在图像 caption 里；只给 `original_text` 时证据臂自己答不出）。

**失败识别与重试（402 事故之后加的）**：

```python
ERROR_MARKERS = ("Generation failed", "Error code", "Insufficient Balance",
                 "insufficient_quota", "rate limit", "Rate limit",
                 "Service Unavailable")

def generate_checked(client, *, prompt, temperature, max_tokens, json_format,
                     attempts=3):
    """One model call with retries; returns ``(text, error)``."""
    last = ""
    for attempt in range(attempts):
        try:
            out = client.generate_answer(prompt=prompt, temperature=temperature,
                                         max_tokens=max_tokens, json_format=json_format)
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            text = "" if out is None else str(out)
            if text.strip() and not looks_like_error(text):
                return text, None
            last = text.strip() or "<empty response>"
        if attempt < attempts - 1:
            time.sleep(2.0 ** attempt)
    return last, f"generation_failed: {last[:240]}"
```

**单 cell 的判分与归因**（`evaluate_cell` 摘要）：

```python
answer_raw, answer_error = generate_checked(client_answer, prompt=render(
    config["answer_prompt"], context=context, question=question), ...)
if answer_error is not None:
    # Do NOT judge a failed generation: judging the error string both wastes a
    # call and turns an infrastructure fault into a "wrong answer".
    return {..., "judge_correct": None, "judge_label": "ERROR",
            "attribution": "errored", "error": answer_error}

answer, reasoning = parse_answer(answer_raw)
if category == 5:
    judge_prompt = render(config["judge_prompt_adversarial"], question=question,
                          response=answer or answer_raw,
                          reasoning=(reasoning or "No reasoning provided")[:500],
                          adversarial_answer=gold, context=context[:1000])
else:
    judge_prompt = render(config["judge_prompt_normal"], question=question,
                          gold=gold, response=answer or answer_raw)
judge_raw, judge_error = generate_checked(client_judge, prompt=judge_prompt, ...)

# 归因：错误答案分成"证据没进上下文"与"证据进了但读错"两类
coverage = ("all" if gt_uids <= set(context_uids) else
            "partial" if in_context else "none")
attribution = ("evidence_in_context" if coverage in ("all", "partial")
               else "evidence_missing")
```

判定 label 解析（照搬仓库的稳健解析）：

```python
def parse_label(text):
    if "{" in text and "}" in text:
        try:
            label = str(json.loads(text[text.find("{"):text.rfind("}") + 1])
                        .get("label", "")).strip().upper()
            if label in ("CORRECT", "WRONG"):
                return label == "CORRECT", label
        except json.JSONDecodeError:
            pass
    upper = text.upper()
    if "CORRECT" in upper and "WRONG" not in upper:
        return True, "CORRECT"
    return False, "WRONG"
```

### 5.5 冻结配置（`tools/q2_config.json`，`q2-answer-v3`）

| 键 | 值 |
|---|---|
| `answerer` / `judge` | `deepseek-v4-pro`，temperature 0，max_tokens 400 / 100，json_format |
| `context.field_order` | `["text_content", "message", "original_text"]`，每单元 ≤1200 字符 |
| `context.char_budget` | **15000**（v2 是 6000，会把 K=50 截到 ~24 单元） |
| `k_values` | primary 10 / sensitivity 50 / shallow 1 |
| `answer_prompt` | "Use only the CONTEXT … 若不足就回答 `No information available` … 返回 JSON `{"answer","reasoning"}`" |
| `judge_prompt_normal` | 仓里 `llm_grader` 的原 prompt（cat 1–4，gold=`qa[].answer`） |
| `judge_prompt_adversarial` | 仓里 `llm_judge_adversarial` 的原 prompt（cat 5，gold=`qa[].adversarial_answer`） |

`gold_for` 的分派：
```python
category = int(qa_item.get("category") or 0)
if category == 5:
    return str(qa_item.get("adversarial_answer") or ""), category, qa_item.get("answer")
return ("" if qa_item.get("answer") is None else str(qa_item["answer"])), category, None
```

**检索不重跑**：Q2 读 Q1 冻结记录里的 `hit_uids`，`K` 是同一份排序的截断。
所以 Q1↔Q2 之间不可能漂移。

### 5.6 最终验收（`tools/final_acceptance.py`）

离线一条命令复算全部数字并核对交付不变量（**38/38**）：

| 组 | 检查 |
|---|---|
| A | 四会话 `manifest.config_sha256` == `tools/q2_config.json` 的 sha |
| B | 无 `errored` cell（字段 + 答案/判决文本扫描） |
| C | `aggregate_q2.py` 重算与 `q2_macro.json` **逐字节**一致 |
| D | cell 计数 1379/735/1351/1820，合计 5,285 |
| E | 预算内、无半条截断；**K=50 截断率如实报出**（34.8/41.7/38.4/41.2 单元） |
| F | 评测轮 `src/` 零改动（E1a/E1b/E2/Q0/Q1/Q1c/Q1confirm 逐个核对） |
| G | 8 套测试全绿（249） |
| H | 无 `sk-` 形 token（正则带 lookbehind，避免 `task-`/`ask-` 误报） |
| I | `experiments/q2` 内无失败产物 |

---

## 6. 指标与统计（评测工具共用）

- `Recall@K = |top-K ∩ GT| / |GT|`；`P@K`；`nDCG@K`；`MRR`；`Purity = 命中/返回数`；
- 上界 `ideal@K = min(K,|GT|)/|GT|`；随机地板 `floor = K/N`；
- `RER = R@K / ideal@K`；`HC = (R@K − floor)/(ideal − floor)`；
- 报告用**均值之比**（ratio of means），不是逐查询比值的均值；
- 配对差异用**按查询自助法**（bootstrap，4000 次，种子固定）给 95% CI：

```python
def _paired_delta(left, right, metric_path, *, seed=20260714, boots=4000):
    """Paired per-query delta (left - right) with a bootstrap 95% CI.

    The interval is obtained by resampling *queries*, not by repeating timed runs.
    """
```

Q2 的配对比较是**逐题二值**：`improved` / `tied` / `worsened` 直接数。

---

## 7. 复现命令（按需选，注意付费边界）

```powershell
set PYTHONUTF8=1 ; set HF_HUB_OFFLINE=1 ; set TRANSFORMERS_OFFLINE=1
cd D:\learning\oop\core-hub\Mandol

# ---- 离线（不花钱）----
.venv\Scripts\python.exe tools\final_acceptance.py                 # 38/38
.venv\Scripts\python.exe tools\aggregate_q2.py --records-dir experiments\q2
.venv\Scripts\python.exe tools\aggregate_confirmation.py --records-dir experiments\q1_confirm
.venv\Scripts\python.exe tools\verify_index_against_oracle.py      # 70/70, 63/7, opaque 6
.venv\Scripts\python.exe tools\build_qa_conditions.py --sample conv-26 --check
.venv\Scripts\python.exe tools\build_sample_speakers.py --sample conv-26 --check
.venv\Scripts\python.exe tools\check_qa_readiness.py --network-check
.venv\Scripts\python.exe tools\run_qa_answer_eval.py --session conv-26 --k 10 --dry-run
foreach ($f in 'test_planner','test_operators','test_query_layer','test_index_layer',
               'test_metrics','test_wiring','test_time_fields','test_tower_space_map') {
    .venv\Scripts\python.exe "tests\$f.py" }                        # 249/249

# ---- 需要 API key、会付费（本轮交付不再执行）----
# 建塔：python -m benchmark_locomo.dataset_maker.locomo_hierarchical_content_maker.step1_generate_l0_graph ...
# Q1  : tools\run_qa_evidence_eval.py --sample <id> --evidence data\gt_<id>_evidence.jsonl
# Q2  : tools\run_qa_answer_eval.py --session <id> --k 10 --k 50 --k 1
# 检索实验（合成查询集）：run_routing_experiment.py / run_fetch_source_experiment.py / run_cost_experiment.py
```

---

## 8. 文件索引

**生产代码（`src/mandol/query/`）**

| 文件 | 内容 |
|---|---|
| `constraints.py` | `Constraint` 协议、`AttrCond`、`TimeRange`、`GraphHop`、`Not`、`ConstraintSet`、`all_of/any_of` |
| `policies.py` | `MissingPolicy`、`TimeAxis`、`LogicalOp`、`ROUTING_THRESHOLD`（P6 起单阈值） |
| `planner.py` | `SetPhaseNode`、成本模型、`FilterRouting`、`Plan`、`Planner.plan/_over_fetch` |
| `executor.py` | `post_fetch_depth`、`_routing_for`、`run_set_phase`/`run_score_phase`/`run`、`_run_flat/_run_tree/_run_composite/_run_opaque`、`_run_prune` |
| `memory_context.py` | `DEFAULT_ATTRIBUTES`（含 `speaker`）、`default_attribute_getter`、`SemanticMemoryContext` |
| `operators.py` | 算子表（`Operator`）、`operators_for` |
| `retriever_adapter.py` | `SmartSearchRetrieverAdapter`、`PruneAdapter`、`ScoredHit` |
| `metrics.py` | `QueryScore`、`aggregate`（R@K、RER、HC、ideal、floor） |

**工具（`tools/`）**：`check_qa_readiness.py`、`build_qa_conditions.py`、`build_sample_speakers.py`、
`run_qa_evidence_eval.py`、`analyze_q1.py`、`aggregate_confirmation.py`、`verify_confirmation_session.py`、
`preflight_qa_session.py`、`write_build_provenance.py`、`run_qa_answer_eval.py`、`q2_config.json`、
`aggregate_q2.py`、`final_acceptance.py`、`verify_index_against_oracle.py`、`verify_evidence_mapping.py`、
`run_routing_experiment.py`、`run_fetch_source_experiment.py`、`run_cost_experiment.py`

**产物**：`experiments/{e1a,e1b,e2,q1,q1_confirm,q2}/`；冻结件在 `data/`（不进仓库，sha 记在文档与 manifest）

**说明文档**：`final-report.md`（主文档：P1–P6 + E1–E4）、`technical-reference.md`（本页，代码级）、
`execution-result-observability.md`（`ExecutionResult` 字段表、六个"结果不足"诊断问题
与可观察性的边界）、`data-access-layer.md`（`SemanticMemoryContext` 与索引：
信息隐藏 / 依赖倒置）、`planning-layer.md`（`Planner`/`Plan`/`SetPhaseNode`：
对象建模 / 成本分析 / 预估 / 计划解释、关注点分离）、以及仓库根的 `README_new.md`。
历史专项报告（`e1a/e1b/e2/p4/qa0/q1*/q2/routing-thresholds-ablation/four-experiment-*` 共 12 份）
已按审阅要求删除、内容并入 `final-report.md`，原文仍可取回：`git show 327a7e5:docs/<name>.md`。

---

## 9. 改动这些代码时最容易踩的坑（都是我自己踩过的）

1. **未索引属性 = 空候选集且不报错**（`EXCLUDE` 默认）。加新属性记得同时看
   `memory_context.DEFAULT_ATTRIBUTES` 与工具侧的表，并写一条测试把"空集"行为钉住。
2. **共享注册表可能被枚举**：`ATTRIBUTE_SOURCES` 被 `generate()` 遍历，加字段会改前三轮的查询集。
3. **`Executor(ctx, None).run_score_phase` 静默返回 `[]`**：没有 retriever 时不会报错。
4. **`str.format` 不能用于含 JSON 花括号的 prompt**：用单趟 `{token}` 替换。
5. **Windows 上 `write_text` 会把 `\n` 变成 `\r\n`**：冻结文件要 `write_bytes` 并哈希字节。
6. **`sorted(["l0_m","l0_meta_only"])`**：短前缀在前，不要凭直觉写期望值。
7. **`[System.IO.File]` 用相对路径**：PowerShell 的 `cd` 不改进程工作目录。
8. **PowerShell 的反引号是转义符**：在 .ps1 / 命令里贴 markdown 反引号会毁文件；
   脚本要 ASCII-only（路径里的中文用 junction 绕开）。
9. **`LLMClient` 失败返回字符串而非抛异常**：任何"把回答当真值"的地方都要先 `looks_like_error`。
10. **上界的判据是 `recall/ideal = 1.0`**，不是 `recall = 1.0`；而且同一个臂在检索里是上界、
    在回答里不是——"上界"是相对度量而言的。
11. **预算/截断/取前 K 这类参数，要把生效值记进记录**（`context_units`），否则
    "声明的 K"与"读者看到的 K"会悄悄分叉。
12. **只读公开 API**：读私有容器会制造假阴性（我把三个正常索引判成 FAIL 过）。
