# 数据访问层：`SemanticMemoryContext` 与各类索引

> 范围：纯说明文档。本轮**不改 `src/`、不调用付费模型**。所有结论来自
> ① 直接读源码（`src/mandol/query/{context,memory_context,attr_index,time_index,candidate_set}.py`）、
> ② 离线演示 `p001/q4/data_access_layer_demo.py`（A–H 八节，日志同名 `.log`）、
> ③ 生产快照上的能力表读数（`tools/verify_index_against_oracle.py` 打印）。
>
> 一句话：这一层把"**记忆里有哪些单元、它们的属性/时间/图关系在哪里**"封成**七个方法 + 一个单元数属性**，
> 让上层（约束、算子、规划器、执行器）**只依赖一个协议**，不依赖任何索引结构、
> 不依赖 `faiss` / `rustworkx` / 模型。两条设计原则就落在两句话上：
> **信息隐藏**——结构、映射、陈旧性都关在里面；**依赖倒置**——上层依赖 `ConstraintContext`
> 这个抽象，具体实现（生产 / 内存参考 / 手写）可以互换。

---

## 0. 这一层有谁

| 文件 | 角色 | 说明 |
|---|---|---|
| `query/context.py` | **协议** `ConstraintContext`（`@runtime_checkable`，7 方法 + 1 属性）+ `InMemoryConstraintContext`（纯 Python 参考实现）+ `ConstraintEvaluationError` + `NeighborFn` 类型 | 上层唯一允许依赖的东西 |
| `query/memory_context.py` | **生产实现** `SemanticMemoryContext` + `DEFAULT_ATTRIBUTES` / `default_attribute_getter` + `structural_neighbor_fn`（图适配） | 面向 `MemoryUnit` / `SemanticMap` |
| `query/attr_index.py` | `AttributeIndex`：`attr -> {value: sorted int64 postings}` + `known` + `inherit()` | 离散属性 |
| `query/time_index.py` | `TimeIndex`：每条轴的 `(stamps, ids)` 有序对 + `AxisResolution` | 时间区间 |
| `query/candidate_set.py` | `CandidateSet`：层内流动的**唯一**值对象（sorted/unique `int64`） | 契约的"货币" |
| `core/semantic_graph.py` | 接线点 `constraint_context()`（**局部 import**，缓存 + 版本驱动重建） | 这一层与上面唯一的接缝 |

协议面（上层能依赖的全部）：

```python
@runtime_checkable
class ConstraintContext(Protocol):
    @property
    def total_units(self) -> int: ...
    def int_ids_for_uids(self, uids) -> np.ndarray: ...
    def uids_for_int_ids(self, int_ids) -> List[str]: ...
    def attr_known_ids(self, attr) -> Optional[np.ndarray]: ...
    def attr_match_ids(self, attr, value) -> Optional[np.ndarray]: ...
    def time_known_ids(self, axis) -> Optional[np.ndarray]: ...
    def time_range_ids(self, axis, start, end) -> Optional[np.ndarray]: ...
    def graph_neighbor_uids(self, seed_uid, rel_types, hops, direction, cap) -> Optional[List[str]]: ...
```

三族能力各**两个**方法：`known_*`（"谁带着这个属性/时间轴"）与 `match_*`/`range_ids`
（"谁匹配这个值/区间"）。为什么要两个——见 §2。

---

## 1. "统一的数据访问能力"具体统一了什么

**一张能力表 = 一次 `explain()`。** 生产上下文自己就知道"我能筛什么、筛不动什么"，
不需要上层去试探或猜：

```python
def explain(self) -> Dict[str, Any]:
    return {
        "universe": len(self._dense_to_uid),
        "attributes": {attr: {"cardinality": ..., "known": ..., "inherited_from": ...} for attr in ...},
        "time_axes":   {axis.value: self._time_index.resolution(axis).as_dict() for axis in TimeAxis},
        "graph": self.neighbor_fn is not None,
        "index_bytes": self._attr_index.nbytes() + self._time_index.nbytes(),
    }
```

真实读数（conv-26 快照，合并宇宙 **1 390** 单元，`verify_index_against_oracle.py` 输出）：

```
content_type     cardinality=  2  known=   65
entity_type      cardinality= 13  known=  680
fact_type        cardinality= 14  known=  226
memory_level     cardinality=  3  known=  484
memory_type      cardinality=  1  known=  226
node_type        cardinality=  2  known=  680
speaker          cardinality=  2  known=  419      ← P5 之后才在这里
axis[event ]    units=  707 distinct=  75 compression=  9.427
axis[record]    units=  680 distinct=   1 compression=680.000
index bytes   : 66,672
```

这张表本身就是论文里可引的一句话：**索引只占 65 KB，且能力是"可枚举的"**——
`record` 轴 `distinct=1`（680 条只有一个时间戳）说明这条轴上的范围谓词**不能区分任何东西**，
`AxisResolution.is_degenerate` 会把它标出来，`TimeFilter.resolution_note()` 会把它写进计划说明。
（"返回一大坨"不是 bug，"假装它很有选择性"才是。）

**统一在哪里**：

| 统一点 | 做法 |
|---|---|
| 三种能力一个入口 | 属性 / 时间 / 图都通过同一个 `ctx` 取值，约束不必知道背后是 postings、有序数组还是 rustworkx |
| 一个值对象 | 所有查询都返回 `int64` 数组 → `CandidateSet` 直接消费；三种消费者（FAISS `IDSelectorBatch`、BM25/SPLADE 倒排裁剪、精确扫描）共用同一表示 |
| 一种"缺失"语义 | `None`（能力缺失）与空数组（有能力、没命中）被明确区分，交 `MissingPolicy` 裁决 |
| 一处陈旧性处理 | `_ensure_fresh()` 按 `version_source._data_version` 自动重建（且从**活数据**重读单元列表） |
| 一份能力自述 | `explain()` 给计划/报告用；`Planner.explain()` 直接把它塞进 `info["ctx"]` |

---

## 2. 信息隐藏（Encapsulation / Information Hiding）

**藏起来的是什么**（`SemanticMemoryContext` 的私有面）：

```
_dense_to_uid   List[str]     稠密 int_id → uid   （"位置就是 id"这个约定只在内部成立）
_uid_to_dense   Dict[str, int] 反向表
_attr_index     AttributeIndex
_time_index     TimeIndex
_built_version  Optional[int]  建库时看到的数据版本
_uid_of() / _current_version() / _ensure_fresh() / _rebuild()   私有方法
```

对外只剩：协议 8 个成员 + 两个只读索引句柄（`attribute_index` / `time_index`）+ `explain()` + `refresh()`。

**四条具体的隐藏，每条都被演示验证（`p001/q4/data_access_layer_demo.log`）**：

1. **`int_id` 的稠密化与双向映射**（§E）。层内只有 `int64`：`CandidateSet.int_ids`
   `dtype=int64, sorted&unique=True`。字符串只出现在三处边界：
   `int_ids_for_uids`（进）、`uids_for_int_ids`（出）、`graph_neighbor_uids(seed_uid=…)`
   （图能力按 uid 定义，是唯一例外）。这样"位置即 id"的假设可以随时换实现，
   而上层的集合运算一行不变。
2. **`None` vs 空数组**（§D）。`attr_match_ids` 的三种返回：
   `int64[6]`（有能力、命中 6）、`int64[0]`（有能力、没命中）、`None`（**能力缺失**）。
   同一个未索引属性，两个缺失策略给出完全不同的答案：
   `MissingPolicy.EXCLUDE → 0 / 24`、`MissingPolicy.KEEP → 24 / 24`（演示 §D 实测）。
   **这个区分是本课题 P5 那类静默失败的防线**：`speaker` 不在词表里 → `None` → `EXCLUDE`
   → 空集；看起来像"没人说过话"。
3. **陈旧性**（§F）。编辑活数据并 `_data_version += 1` 之后，同一个 `ctx` 的答案
   从 6 变 7，**调用方什么都没做**（`_ensure_fresh` 在每个协议方法入口检查版本）。
   `_rebuild` 还专门从 `version_source.memory_units` **重读**单元列表——
   docstring 写明：否则版本号会"生效"而答案依旧错。
4. **构建期与查询期的分离**。`AttributeIndex.build` / `inherit` / `TimeIndex.build`
   是**构建期**操作（`inherit` 把实体塔的 hub 级属性沿图展开一次，物化进 postings，
   使查询期保持纯查表）；查询期只有 `match_ids` / `known_ids` / `range_ids`。

**诚实的一半：这一层的"隐藏"是约定 + 不变式 + 私有字段，不是强制访问控制。**
两个索引都是 `frozen dataclass`，字段（`postings` / `known` / `inherited_from`）
**可读**——藏的不是"可读性"，而是"**语义**"：postings 必须**排序去重 `int64`**（`_sorted_ids`
是唯一构造入口）、`known` 与 `postings` 必须同源、时间数组必须按 stamp 升序且半开区间。
全仓库只有一处越过门面读内部：`tools/probe_prod_attributes.py` 读 `ctx._attr_index`
（带 `hasattr` 兜底）——而它要的东西 `explain()` 已经给了。

---

## 3. 依赖倒置（Dependency Inversion）

**先看谁依赖谁**（演示 §A 是对 `src/mandol/query/` 实际 import 语句的机器检查）：

| 模块 | import `ConstraintContext` | import `SemanticMemoryContext` |
|---|---|---|
| `constraints.py` | ✅ | ❌ |
| `operators.py` | ✅ | ❌ |
| `planner.py` | ✅ | ❌ |
| `executor.py` | ✅ | ❌ |
| `candidate_set.py` | ✅（仅 `TYPE_CHECKING`） | ❌ |

`memory_context.py` 只从 `.context` 取 `ConstraintEvaluationError` 与 `NeighborFn`
（类型）。**具体实现只在两个地方被接上**：`query/__init__.py` 的再导出，
以及 `SemanticGraph.constraint_context()` 里的**局部 import**——

```python
def constraint_context(self, refresh: bool = False):
    from ..query import SemanticMemoryContext, structural_neighbor_fn   # 局部 import
    ...
    context = SemanticMemoryContext.from_semantic_map(
        self.semantic_map, neighbor_fn=structural_neighbor_fn(self))
```

docstring 说明了理由：**`mandol.query` 必须保持与 `faiss` / `rustworkx` 无关，
依赖只能朝这个方向、且只在调用时存在**。

**三个可互换实现（演示 §B / §C 实测）**：

| 实现 | 内部结构 | 同一条 `AttrCond(memory_level=L1)` 的候选集 |
|---|---|---|
| `InMemoryConstraintContext`（参考实现） | 纯 dict + `uids` 列表 | 6 个，`u18…u23` |
| `SemanticMemoryContext`（生产） | `MemoryUnit` 列表 + `AttributeIndex`/`TimeIndex` | 6 个，`u18…u23` |
| **手写 `TinyContext`**（演示里 14 行，不继承、不 import mandol） | `{uid: {attr: value}}` | 6 个，`u18…u23` |

三者 `isinstance(·, ConstraintContext)` 都为 `True`（协议 `@runtime_checkable`，
**靠结构而不是继承**），三者插进 `Executor` 得到**同一个候选集**，
而约束/算子/规划器/执行器**一行都不用改**。

**能力缺失必须显式失败**（这条也是 DIP 的另一面：抽象不能假装什么都能做）：

```
GraphHop on TinyContext -> ConstraintEvaluationError:
  "GraphHop cannot be evaluated: the context exposes no graph. ..."
```

`ConstraintEvaluationError` 的 docstring 把理由写死了：静默返回空集会让
"图没加载"和"这个种子没有邻居"变成同一个答案，而这正是谓词层要防的静默退化。

**依赖倒置换来的最硬一条证据：用"另一个协议实现"当测试预言机。**
`tools/verify_index_against_oracle.py` 拿 `build_constraint_queries.py` 里
**独立写的 dict 版上下文**（它自己从快照里抽字段，不碰 `AttributeIndex`/`TimeIndex`）
作为 ground truth，与生产索引逐条对账：

```
queries checked: 70   by category: {'attr': 32, 'time': 8, 'time_record': 1,
                                    'graph': 7, 'conjunction': 14, 'boolean': 8}
executor: 63 cost-ordered flat plan(s), 7 recursive tree plan(s)
opaque set-phase evaluations: 6
VERDICT: OK   every query reproduces the oracle ground truth exactly
```

**没有 DIP 就没有这个对账**：只有当"上下文"是一个可替换的抽象，
才能拿另一个实现当预言机来验证这一个实现（70/70 精确一致）。
副产品是测试可以完全不加载 `faiss`/`rustworkx`/模型：`test_query_layer` 52 条
+ `test_index_layer` 35 条 = **87 条**测试都在这一层的协议上进行。

**两处渗漏（诚实清单）**：协议之外只有两个属性访问，都用 `hasattr`/`getattr` 兜底，
**都只影响计划里的说明文字、不参与候选集计算**：

| 位置 | 代码 | 作用 | 对没有该属性的实现 |
|---|---|---|---|
| `operators.py:145` | `index = getattr(ctx, "time_index", None)` | `TimeFilter.resolution_note()` 的粒度诊断 | 返回 `None`（无提示） |
| `planner.py:603` | `info["ctx"] = self.ctx.explain() if hasattr(self.ctx, "explain") else None` | 把能力表塞进 `Planner.explain()` | `None` |

---

## 4. 成本模型也走同一个协议

算子不问"数据在哪"，只问协议（演示 §G 实测，24 单元的玩具集）：

| 算子 | `cost(ctx)` 实现 | 实测值 | 说明 |
|---|---|---|---|
| `AttributeFilter(memory_level=L1)` | `len(attr_match_ids(...))` | 6.0 | **postings 大小**，不是扫描量 |
| `AttributeFilter(topic=cats)`（未索引） | `hit is None → 1.0` | 1.0 | "**查表落空**"，不是"扫描 24 条" |
| `TimeFilter` | `log2(n) + n // 8` | 7.0 | 两次二分 + 切片 |
| `GraphExpand` | `BASE_COST × hops`（`2000.0`） | 2000.0 | 遍历成本**预先不可知** → 大常数让它排最后 |

这正是"统一访问能力"的另一个好处：**规划器的成本模型与索引实现解耦**，
换实现（或手写 `TinyContext`）成本模型照样工作，排序键不会因为数据结构变化而失准。

---

## 5. 论文可用表述 + 措辞纪律

> 我们把结构侧的数据访问收敛到一个只读协议 `ConstraintContext`：它用七个方法
> 表达三族能力（属性 / 时间 / 图），每个能力都区分"能力缺失（`None`）"与
> "有能力但没命中（空数组）"，后者由缺失策略决定语义。生产实现
> `SemanticMemoryContext` 把 `int_id` 稠密映射、倒排 `postings`、按轴排序的时间数组
> 与重建生命周期全部隐藏在其后，只暴露协议与一张自述能力表 `explain()`；
> 上层的约束、算子、规划器与执行器**没有任何一处引用具体实现**，
> 因此同一组查询可以在内存参考实现、生产索引实现与独立写的字典预言机三种实现上运行，
> 并以前两者与后者的逐条一致（70/70）作为交叉验证。数据侧三条不变式——
> `postings` 有序去重、时间区间半开、候选集为 `int64` 有序唯一——由构造入口统一保证。

措辞纪律：
- 说"**可替换的协议**"，不说"强制封装"——索引是 frozen 值对象，字段可读，藏的是语义与不变式。
- `cost = 1.0` 表示"查表落空"，**不等于**"这次查询零成本"。
- `axis[record] distinct=1` 是**数据事实**，不是实现缺陷；引用时间谓词的"选择性"必须提分辨率。
- 70/70 是 **70 条结构查询**在 **conv-26** 上的对账，不是全库/全会话结论。

---

## 6. 改进建议（不在本轮实现范围）

1. 把 `explain()` 收进协议（或定义子协议 `SelfDescribingContext`），
   让 `hasattr` 兜底变成类型契约的一部分；同时 `TimeFilter.resolution_note`
   可以改为通过协议取"轴分辨率"，去掉 `getattr(ctx, "time_index")`。
2. `tools/probe_prod_attributes.py` 改用 `ctx.explain()`，不再读 `_attr_index`。
3. `AttributeIndex.postings` / `known` 改为只读视图或方法化（`values_of(attr)`），
   把"排序去重 int64"从约定升级为不可绕过。
4. "能力缺失"目前只在 `None` 里，可考虑让 `ConstraintContext` 附带一个原因码
   （`unindexed_attribute` vs `no_match`）——这同时也是变化九那条"空集无法归因"盲区的解法。

---

## 7. 复现入口

```powershell
cd D:\learning\oop\p001\q4
cmd /c 'set "PYTHONUTF8=1" && D:\learning\oop\core-hub\Mandol\.venv\Scripts\python.exe data_access_layer_demo.py > data_access_layer_demo.log 2>&1'
```

> PowerShell 里用 `*>` 重定向会把中文按控制台代码页转码（日志变乱码）；
> 用 `cmd /c "... > file"` 可以保住 UTF-8 字节。

- 演示脚本 / 日志：`p001/q4/data_access_layer_demo.py` / `data_access_layer_demo.log`（A–H 八节）
- 能力表读数：`tools/verify_index_against_oracle.py` 的输出（本页 §1 那张表）
- 源码：`src/mandol/query/context.py`（协议 74–118、参考实现 139–219）、
  `memory_context.py`（`SemanticMemoryContext` 122–350、`structural_neighbor_fn` 357–440）、
  `attr_index.py`（`build` 75–110、`inherit` 112–153、查表 155–190）、
  `time_index.py`（`build` 112–166、`range_ids` 188–206、`resolution` 215–225）、
  `candidate_set.py`、`core/semantic_graph.py`（`constraint_context` 1049–1070、`query` 1072–1123）
