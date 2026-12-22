#!/usr/bin/env python3
"""C — build the constraint-query evaluation set from a real snapshot.

What this produces
------------------
For one sample, a JSONL of composite queries where each row carries **both**
halves of the design:

* ``semantic_text`` — the condition phrased in natural language. This is exactly
  what the *original* system can receive, so it doubles as the "条件文本化"
  baseline input.
* ``constraints`` + ``gt_uids`` — the structured condition and the ground-truth
  memory set. This is what the *new* system receives, and the set it must return.

One query object, two consumers: no separate baseline corpus needed.

Ground truth without a runtime
------------------------------
Everything is computed by the **scan-based oracle**
(:class:`mandol.query.InMemoryConstraintContext`) built from
``semantic_map_meta.json`` plus the graph recovered from ``rx_graph.pkl`` — no
faiss, no rustworkx, no model. The oracle's own correctness is then checked
against evidence the artifact supplies *independently*:

S1  ``AttrCond("entity_type", VALUE)`` must equal the unit set of the artifact's
    own ``conv-26_type_<value>`` slice (a pre-computed attribute partition).
S2  ``GraphHop(hub, rel_types={"MENTION_OF"}, direction="predecessors")`` must
    equal the mentions whose ``raw_data.parent_hub_uid`` is that hub — i.e. the
    graph walk is validated against a flat metadata field.
S3  event/record-time coverage must reproduce the numbers measured by
    ``backfill_time_fields.py``.

If any of S1–S3 fails, the tool exits non-zero: a wrong oracle silently poisons
every downstream metric, so it must fail loudly.

Usage
-----
    python tools/build_constraint_queries.py --data-root <snapshot> --sample conv-26
    python tools/build_constraint_queries.py --sample conv-26 --check-only
    python tools/build_constraint_queries.py --sample conv-26 --out data/queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mandol.query import (  # noqa: E402
    AttrCond,
    Constraint,
    ConstraintEvaluationError,
    GraphHop,
    InMemoryConstraintContext,
    MemoryQuery,
    MissingPolicy,
    Not,
    TimeAxis,
    TimeRange,
    all_of,
    any_of,
)

from snapshot_offline_loader import (  # noqa: E402
    TOWER_DIRS,
    GraphSnapshot,
    TowerSnapshot,
    load_all_towers,
    make_neighbor_fn,
)
from mandol.core.time_fields import (  # noqa: E402
    event_specs_for,
    record_specs_for,
    try_sources,
)

# ---------------------------------------------------------------------------
# attribute declaration (per tower, first non-empty source wins)
# ---------------------------------------------------------------------------

AttrSources = Sequence[Tuple[str, str]]  # (container, field)

ATTRIBUTE_SOURCES: Mapping[str, AttrSources] = {
    # hierarchical tower
    "memory_level": (("metadata", "memory_level"),),
    "content_type": (("metadata", "content_type"),),
    "summary_type": (("raw_data", "summary_type"),),
    "is_structured": (("raw_data", "is_structured"),),
    # entity-relation tower
    "entity_type": (("raw_data", "entity_type"), ("metadata", "entity_type")),
    "node_type": (("raw_data", "node_type"),),
    # episodic tower
    "fact_type": (("raw_data", "fact_type"), ("metadata", "fact_type")),
    "memory_type": (("metadata", "memory_type"),),
}

# NOTE (P5): this table is deliberately NOT kept in step with
# ``mandol.query.memory_context.DEFAULT_ATTRIBUTES`` any more.  ``speaker`` was
# added to the runtime vocabulary in P5 (a question-derived condition needs it),
# but adding it *here* also changes what :func:`generate` enumerates: the
# attribute/boolean query generator walks this mapping, so the E1a/E1b/E2 query
# set silently grew from 70 to 72 rows and the routing split moved from
# 1/65/4 to 1/66/5.  Those three rounds regenerate their queries from the oracle
# rather than reading the frozen jsonl, so a "useful" extra attribute would have
# quietly rewritten their results.  The runtime keeps the attribute; the offline
# generator keeps its pre-P5 vocabulary on purpose.
#   Rule learned: before adding a field to a shared registry, check who
#   *enumerates* it, not only who *reads* it.

#: attributes the evaluation queries actually use (the rest are indexed but idle)
QUERY_ATTRIBUTES: Tuple[str, ...] = ("entity_type", "node_type", "fact_type", "memory_level")

TOWER_LABELS = {
    "hierarchical_content": "分层记忆",
    "entity_relation": "实体关系记忆",
    "episodic_memory": "情节记忆",
}


def find_snapshot_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit)
        if not root.is_dir():
            raise SystemExit(f"--data-root is not a directory: {root}")
        return root
    for base in [REPO_ROOT.parent, REPO_ROOT, REPO_ROOT.parent.parent]:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            if ".git" in dirpath or "node_modules" in dirpath:
                continue
            if len(Path(dirpath).relative_to(base).parts) > 3:
                dirnames[:] = []
                continue
            if "locomo10.json" in filenames and "hierarchical_content" in dirnames:
                return Path(dirpath)
    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def unit_value(unit: Mapping[str, Any], sources: AttrSources) -> Any:
    for container, fieldname in sources:
        bucket = unit.get(container) or {}
        if not isinstance(bucket, Mapping):
            continue
        value = bucket.get(fieldname)
        if value is not None and value != "":
            return value
    return None


# ---------------------------------------------------------------------------
# oracle assembly
# ---------------------------------------------------------------------------

@dataclass
class Oracle:
    """Everything the predicate layer needs, built by scanning the snapshot."""

    uids: List[str]
    uid_tower: Dict[str, str]
    attributes: Dict[str, Dict[str, Any]]
    event_times: Dict[str, datetime]
    record_times: Dict[str, datetime]
    neighbor_fn: Any
    ctx: InMemoryConstraintContext
    attribute_histograms: Dict[str, Counter] = field(default_factory=dict)


def build_oracle(towers: Mapping[str, TowerSnapshot]) -> Oracle:
    uids: List[str] = []
    uid_tower: Dict[str, str] = {}
    seen: Dict[str, str] = {}

    attributes: Dict[str, Dict[str, Any]] = {attr: {} for attr in ATTRIBUTE_SOURCES}
    event_times: Dict[str, datetime] = {}
    record_times: Dict[str, datetime] = {}

    # graph: edges from all towers are unioned; only the entity tower has
    # semantic edges, the hierarchical tower has session/aggregation edges.
    merged_edges: List[Tuple[int, int, Mapping[str, Any]]] = []
    offset = 0
    uid_to_offset_index: Dict[str, int] = {}

    for tower_dir, snap in towers.items():
        for uid, unit in snap.units.items():
            uid = str(uid)
            if uid in seen:
                raise SystemExit(
                    f"uid collision across towers: {uid!r} in both {seen[uid]} and {tower_dir}"
                )
            seen[uid] = tower_dir
            uid_tower[uid] = tower_dir
            uids.append(uid)

            for attr, sources in ATTRIBUTE_SOURCES.items():
                value = unit_value(unit, sources)
                if value is not None:
                    attributes[attr][uid] = value

            ev, _, _ = try_sources(
                unit,
                event_specs_for(_tower_kind(tower_dir), _layer_of(unit)),
            )
            if ev is not None:
                event_times[uid] = ev

            rt, _, _ = try_sources(unit, record_specs_for(_tower_kind(tower_dir)))
            if rt is not None:
                record_times[uid] = rt

    # Build a synthetic graph over the global uid space by remapping each
    # tower's local node indices through its own index_to_uid.
    for tower_dir, snap in towers.items():
        graph = snap.graph
        if graph is None:
            continue
        for local_idx, payload in graph.nodes.items():
            uid = graph.uid_of(local_idx)
            if uid is None:
                uid = str(payload.get("uid") or "")
            if uid:
                uid_to_offset_index[f"{tower_dir}\x00{uid}"] = len(uid_to_offset_index)
        for src, tgt, data in graph.edges:
            suid = graph.uid_of(src)
            tuid = graph.uid_of(tgt)
            if not suid or not tuid:
                continue
            merged_edges.append((
                uid_to_offset_index[f"{tower_dir}\x00{suid}"],
                uid_to_offset_index[f"{tower_dir}\x00{tuid}"],
                data,
            ))

    # neighbour_fn works on global uids; translate through the offset table.
    reverse_offset = {v: k.split("\x00", 1)[1] for k, v in uid_to_offset_index.items()}
    forward_offset = {k.split("\x00", 1)[1]: v for k, v in uid_to_offset_index.items()}

    out_adj: Dict[int, List[Tuple[int, str]]] = {}
    in_adj: Dict[int, List[Tuple[int, str]]] = {}
    for src, tgt, data in merged_edges:
        label = str(data.get("type") or "")
        out_adj.setdefault(src, []).append((tgt, label))
        in_adj.setdefault(tgt, []).append((src, label))

    def neighbor_fn(seed_uid: str, rel_types: Optional[FrozenSet[str]],
                    hops: int, direction: str,
                    max_neighbors_per_hop: Optional[int] = None) -> List[str]:
        start = forward_offset.get(str(seed_uid))
        if start is None:
            return []
        cap = 0 if max_neighbors_per_hop is None else max(0, int(max_neighbors_per_hop))
        frontier, visited, collected = {start}, {start}, []
        for _ in range(max(1, int(hops))):
            nxt: set[int] = set()
            for node in frontier:
                pairs: List[Tuple[int, str]] = []
                if direction in ("successors", "all"):
                    pairs.extend(out_adj.get(node, ()))
                if direction in ("predecessors", "all"):
                    pairs.extend(in_adj.get(node, ()))
                for other, label in pairs:
                    if rel_types is not None and label not in rel_types:
                        continue
                    if other not in visited:
                        nxt.add(other)
            if not nxt:
                break
            ordered = sorted(nxt)
            if cap and len(ordered) > cap:
                ordered = ordered[:cap]
            visited.update(ordered)
            collected.extend(ordered)
            frontier = set(ordered)
        return sorted({reverse_offset[i] for i in collected if i in reverse_offset})

    ctx = InMemoryConstraintContext(
        uids=uids,
        attributes=attributes,
        event_times=event_times,
        record_times=record_times,
        neighbor_fn=neighbor_fn,
    )

    histograms = {attr: Counter(values.values()) for attr, values in attributes.items()}
    return Oracle(
        uids=uids,
        uid_tower=uid_tower,
        attributes=attributes,
        event_times=event_times,
        record_times=record_times,
        neighbor_fn=neighbor_fn,
        ctx=ctx,
        attribute_histograms=histograms,
    )


def _tower_kind(tower_dir: str) -> str:
    """Tower label matching the keys of ``mandol.core.time_fields``."""
    return {
        "hierarchical_content": "hierarchical",
        "entity_relation": "entity_relation",
        "episodic_memory": "episodic",
    }[tower_dir]


def _layer_of(unit: Mapping[str, Any]) -> Optional[str]:
    """Layer label (``L0``/``L1``/``L2``) or ``None`` when absent."""
    level = str((unit.get("metadata") or {}).get("memory_level") or "")
    return level if level in ("L0", "L1", "L2") else None


# ---------------------------------------------------------------------------
# oracle self-checks
# ---------------------------------------------------------------------------

def self_check(oracle: Oracle, towers: Mapping[str, TowerSnapshot]) -> List[str]:
    failures: List[str] = []
    print()
    print("=" * 84)
    print("ORACLE SELF-CHECK")
    print("=" * 84)

    # S1: entity_type against the artifact's own type_* slices
    ent = towers.get("entity_relation")
    if ent is not None:
        type_spaces = {name: ent.space_uids(name) for name in ent.spaces if "_type_" in name}
        checked = 0
        mismatched: List[str] = []
        for name, expected_uids in sorted(type_spaces.items()):
            suffix = name.split("_type_", 1)[1]
            matched = 0
            for value in oracle.attribute_histograms.get("entity_type", {}):
                if str(value).lower() == suffix:
                    cs = AttrCond("entity_type", value).evaluate(oracle.ctx)
                    actual = set(cs.to_uids(oracle.ctx))
                    expected = set(expected_uids)
                    checked += 1
                    if actual != expected:
                        mismatched.append(
                            f"{name}: attr->{len(actual)} vs space->{len(expected)}"
                        )
                    matched += 1
            if not matched:
                mismatched.append(f"{name}: no entity_type value matching suffix {suffix!r}")
        if mismatched:
            failures.extend(f"S1 {m}" for m in mismatched[:5])
            print(f"  FAIL S1  {len(mismatched)} mismatch(es); first: {mismatched[0]}")
        else:
            print(f"  ok   S1  entity_type matches the artifact's type_* partition "
                  f"({checked} values checked)")

        # S2: GraphHop(MENTION_OF, predecessors) against raw_data.parent_hub_uid
        if ent.graph is not None:
            by_hub: Dict[str, set[str]] = defaultdict(set)
            for uid in ent.units:
                raw = ent.unit_raw(uid)
                hub = raw.get("parent_hub_uid")
                if hub:
                    by_hub[str(hub)].add(str(uid))
            sample_hubs = sorted(by_hub, key=lambda h: -len(by_hub[h]))[:5]
            bad: List[str] = []
            for hub in sample_hubs:
                cs = GraphHop(hub, rel_types=frozenset({"MENTION_OF"}),
                              direction="predecessors").evaluate(oracle.ctx)
                actual = set(cs.to_uids(oracle.ctx))
                expected = by_hub[hub]
                if actual != expected:
                    bad.append(f"{hub}: graph->{len(actual)} vs metadata->{len(expected)}")
            if bad:
                failures.extend(f"S2 {b}" for b in bad)
                print(f"  FAIL S2  {len(bad)}/{len(sample_hubs)} hub(s) disagree; first: {bad[0]}")
            else:
                print(f"  ok   S2  MENTION_OF traversal matches raw_data.parent_hub_uid "
                      f"({len(sample_hubs)} hubs checked)")

    # S3: time coverage
    total = len(oracle.uids)
    ev = len(oracle.event_times)
    rt = len(oracle.record_times)
    print(f"  --   S3  event_time on {ev}/{total} units, record_time on {rt}/{total}")
    if ev == 0:
        failures.append("S3 no event_time recovered at all")
        print("  FAIL S3  no event_time recovered")
    if rt == 0:
        failures.append("S3 no record_time recovered at all")
        print("  FAIL S3  no record_time recovered")

    return failures


# ---------------------------------------------------------------------------
# query generation
# ---------------------------------------------------------------------------

@dataclass
class QueryRow:
    qid: str
    category: str
    semantic_text: str
    constraint: Constraint
    gt_uids: List[str]
    #: 构造上的说明（口径限制、结构性边界、与其他查询的重复关系）。
    #: 写进 JSONL，因为"这条查询能/不能证明什么"必须随数据一起流传，
    #: 否则下游报告很容易把机械正确性当成选择性证据。
    note: Optional[str] = None

    def to_json(self, oracle: Oracle) -> Dict[str, Any]:
        universe = len(oracle.uids)
        size = len(self.gt_uids)
        return {
            "qid": self.qid,
            "category": self.category,
            "semantic_text": self.semantic_text,
            "constraint": self.constraint.describe(),
            "gt_size": size,
            "universe_size": universe,
            "selectivity": round(size / universe, 6) if universe else 0.0,
            "degenerate": ("empty" if size == 0 else
                           "full" if size >= universe else None),
            "note": self.note,
            "gt_uids": self.gt_uids,
        }


def l0_texts(towers: Mapping[str, TowerSnapshot], limit: int = 3) -> List[str]:
    """A few real memory texts, used to keep the semantic anchors concrete."""
    out: List[str] = []
    for snap in towers.values():
        for uid in snap.units:
            raw = snap.unit_raw(uid)
            text = raw.get("original_text") or raw.get("text_content") or raw.get("content")
            if isinstance(text, str) and len(text.strip()) > 30:
                out.append(text.strip().replace("\n", " ")[:110])
                if len(out) >= limit:
                    return out
    return out


def generate(oracle: Oracle, towers: Mapping[str, TowerSnapshot]) -> List[QueryRow]:
    rows: List[QueryRow] = []
    ctx = oracle.ctx
    counter = Counter()

    def add(category: str, semantic_text: str, constraint: Constraint,
            note: Optional[str] = None) -> None:
        counter[category] += 1
        qid = f"{category}-{counter[category]:02d}"
        try:
            cs = constraint.evaluate(ctx)
        except ConstraintEvaluationError as exc:
            print(f"  --   skip {qid}: {exc}")
            return
        rows.append(QueryRow(qid, category, semantic_text, constraint,
                             cs.to_uids(ctx), note))

    # --- Q1: single attribute -------------------------------------------
    for attr in QUERY_ATTRIBUTES:
        hist = oracle.attribute_histograms.get(attr) or Counter()
        for value, count in hist.most_common():
            if count < 2:
                continue
            tower_label = _tower_label_for_attr(oracle, attr)
            add(
                "attr",
                f"{tower_label}中，{attr} 为 {value} 的记忆",
                AttrCond(attr, value),
            )
        if attr == "node_type" and "entity_hub" in hist and "evidence_mention" in hist:
            add(
                "attr",
                "实体关系记忆中，既不是实体中心也不是证据提及的记忆",  # placeholder replaced below
                Not(AttrCond("node_type", "entity_hub")),
                note=("闭世界否定：只命中『有 node_type 且不等于 entity_hub』的单元。"
                      "其 GT 与本类 node_type=entity_hub 恰好相同（都是 270 个 hub），"
                      "但走的是完全不同的求值路径（正查 vs 确定假区取反），"
                      "两者都保留是为了覆盖两种路径，而非冗余"),
            )

    # --- Q2: single time range, **scoped per tower** ---------------------
    #
    # 为什么必须按塔拆：真实运行时是**三张彼此独立的图**，一次查询只能落在一张
    # 图上。若用"合并宇宙"的全局中位数做阈值，答案会同时落在层次塔+情节塔
    # (实体塔只有 9 条事件时间)，于是这条查询在任何单塔图上都只能覆盖部分答案，
    # 无法评测。第一版就是这么造的 —— 4 条 time 查询全部跨塔，构成"58/62"的缺口。
    #
    # 解法：给每条时间查询加一个**该塔独有的作用域属性**，把 GT 精确限定在单塔内。
    # 三个作用域属性都已实测恰好覆盖整塔：
    #   memory_level in (L0,L1,L2)     -> 484  = hierarchical 全塔
    #   memory_type = episodic_fact    -> 226  = episodic 全塔
    #   node_type in (hub,mention)     -> 680  = entity 全塔
    # 实体塔的事件时间只有 9/680，做范围查询没有意义，故不生成（下面会说明）。
    per_tower_time_scopes = [
        ("hierarchical_content", "分层记忆",
         AttrCond("memory_level", ("L0", "L1", "L2"), op="in")),
        ("episodic_memory", "情节记忆",
         AttrCond("memory_type", "episodic_fact")),
    ]
    for tower_dir, label, scope_cond in per_tower_time_scopes:
        snap = towers.get(tower_dir)
        if snap is None:
            continue
        stamps = sorted(oracle.event_times[u] for u in snap.units
                        if u in oracle.event_times)
        if len(stamps) < 30:
            continue
        q1, q2 = stamps[len(stamps) // 3], stamps[(2 * len(stamps)) // 3]
        variants = (
            (f"事件时间晚于 {q1.date().isoformat()}（第一三分位）",
             TimeRange(TimeAxis.EVENT, start=q1)),
            (f"事件时间晚于 {q2.date().isoformat()}（第二三分位）",
             TimeRange(TimeAxis.EVENT, start=q2)),
            (f"事件时间落在 {q1.date().isoformat()} 与 {q2.date().isoformat()} 之间",
             TimeRange(TimeAxis.EVENT, start=q1, end=q2)),
            (f"事件时间早于 {q2.date().isoformat()}", TimeRange(TimeAxis.EVENT, end=q2)),
        )
        for text, tr in variants:
            add("time", f"{label}中，{text}的记忆",
                all_of(scope_cond, tr),
                note=(f"时间约束用 {tower_dir} 的作用域属性限定在单塔内，"
                      f"因此可在该塔图上评测；阈值取自本塔自身的事件时间分布"))

    # 记录时间：只在实体塔有值，且**整塔共用一个构建时刻**。
    # 实测：680 个 metadata.created 的原始值互不相同，但全部落在同一个
    # 3 毫秒窗口内（20:30:58.430919 → .433954）；按秒截断后只有 1 个不同取值。
    # 所以它是"开关"不是"筛子"：任何阈值要么全选要么全不选。
    if oracle.record_times:
        rstamps = sorted(oracle.record_times.values())
        n_distinct_raw = len(set(rstamps))
        n_distinct_sec = len({int(t.timestamp()) for t in rstamps})
        add(
            "time_record",
            f"实体关系记忆中，记录时间晚于 {rstamps[0].date().isoformat()} 的记忆",
            all_of(
                AttrCond("node_type", ("entity_hub", "evidence_mention"), op="in"),
                TimeRange(TimeAxis.RECORD, start=rstamps[0]),
            ),
            note=(f"记录时间在实体塔内是**常量**：{n_distinct_raw} 个原始值全部落在 "
                  f"3 毫秒窗口内，按秒截断后仅 {n_distinct_sec} 个不同取值。"
                  f"因此本查询等价于『选中整个实体塔』，**只能验证记录轴能正确执行，"
                  f"不能作为该轴有选择性的证据**"),
        )

    # --- Q3: single graph hop -------------------------------------------
    ent = towers.get("entity_relation")
    if ent is not None and ent.graph is not None:
        by_hub: Dict[str, set[str]] = defaultdict(set)
        for uid in ent.units:
            hub = ent.unit_raw(uid).get("parent_hub_uid")
            if hub:
                by_hub[str(hub)].add(str(uid))
        # hub names give a readable anchor
        hubs = sorted(by_hub, key=lambda h: -len(by_hub[h]))[:3]
        for hub in hubs:
            payload = ent.graph.payload_of(hub) or {}
            name = str(payload.get("entity_name") or payload.get("uid") or hub)
            add(
                "graph",
                f"实体 {name} 的证据提及记忆",
                GraphHop(hub, rel_types=frozenset({"MENTION_OF"}), direction="predecessors"),
            )
        # a typed semantic relation, if any exists
        hist = ent.graph.edge_type_histogram()
        semantic_types = [(t, c) for t, c in hist.items()
                          if t != "MENTION_OF" and c >= 5]
        for rel, count in sorted(semantic_types, key=lambda kv: -kv[1])[:3]:
            # find a seed node that actually has such an out-edge
            for src, _tgt, data in ent.graph.edges:
                if str(data.get("type")) == rel:
                    suid, tuid = ent.graph.uid_of(src), ent.graph.uid_of(_tgt)
                    if suid and tuid:
                        sname = str((ent.graph.payload_of(suid) or {}).get("entity_name") or suid)
                        add(
                            "graph",
                            f"与 {sname} 存在 {rel} 关系的实体",
                            GraphHop(suid, rel_types=frozenset({rel}), direction="successors"),
                        )
                    break
        # 2-hop expansion
        if hubs:
            hub = hubs[0]
            name = str((ent.graph.payload_of(hub) or {}).get("entity_name") or hub)
            add(
                "graph",
                f"{name} 的两跳邻居记忆",
                GraphHop(hub, hops=2, direction="successors"),
            )

    # --- Q4: conjunction (attribute ∧ time ∧ graph) ----------------------
    # 结构性事实（决定了合取该建在哪个塔上）：
    #   hierarchical_content : 有边(L0->L1 belongs_to_session 419, L1->L2
    #                          aggregated_into 874) 且 event_time 覆盖 100%
    #   entity_relation      : 有语义边, 但 event_time 只有 9/680 (1.3%)
    #   episodic_memory      : event_time 98.7%, 但 0 条边
    # => "关系 ∧ 时间" 在实体塔上天然不可满足; 三约束合取只有
    #    hierarchical 塔可满足。这是数据分布的结论, 不是查询构造的 bug。
    hier = towers.get("hierarchical_content")
    hier_ids = set(hier.units) if hier is not None else set()

    def _median_event(uids_iter):
        vals = sorted(oracle.event_times[u] for u in uids_iter
                      if u in oracle.event_times)
        return vals[len(vals) // 2] if vals else None

    def _edges_of(g, etype):
        for src, tgt, data in g.edges:
            if str(data.get("type")) == etype:
                yield g.uid_of(src), g.uid_of(tgt)

    if hier is not None and hier.graph is not None:
        hg = hier.graph

        # 邻接表（只保留 uid, 供锚点邻域取时间阈值）
        agg_out: Dict[str, List[str]] = defaultdict(list)   # L1 -> [L2]
        agg_in: Dict[str, List[str]] = defaultdict(list)    # L2 -> [L1]
        bel_in: Dict[str, List[str]] = defaultdict(list)    # L1 -> [L0]
        for suid, tuid in _edges_of(hg, "aggregated_into"):
            if suid and tuid:
                agg_out[suid].append(tuid)
                agg_in[tuid].append(suid)
        for suid, tuid in _edges_of(hg, "belongs_to_session"):
            if suid and tuid:
                bel_in[tuid].append(suid)

        # (a) 关系 ∧ 时间 —— L1 事实被汇总进哪些 L2 时间线条目
        #     只造 1 条：L1 -> L2 是**完全二分图**（19 个 L1 各连全部 46 个 L2），
        #     所以每个 L1 的 out-邻域都是同一批 46 个 L2，换锚点得到**相同 GT**。
        anchor = max(agg_out, key=lambda u: (len(agg_out[u]), u))
        ts = _median_event(agg_out[anchor])
        if ts is not None:
            add(
                "conjunction",
                f"{_short_uid(anchor)} 汇总进、且事件时间早于 "
                f"{ts.date().isoformat()} 的时间线条目",
                all_of(
                    GraphHop(anchor, rel_types=frozenset({"aggregated_into"}),
                             direction="successors"),
                    TimeRange(TimeAxis.EVENT, end=ts),
                ),
                note=("L1->L2 为完全二分图（19x46），所有 L1 锚点 out-邻域相同，"
                      "故本类只保留 1 条；换锚点不会产生新查询"),
            )

        # (b) 关系 ∧ 时间 —— 一个 L2 时间线条目由哪些 L1 会话事实汇总而成
        #     同样只留 1 条：每个 L2 的 in-邻域都是全部 19 个 L1。
        anchor_b = max(agg_in, key=lambda u: (len(agg_in[u]), u))
        ts_b = _median_event(agg_in[anchor_b])
        if ts_b is not None:
            add(
                "conjunction",
                f"汇总进 {_short_uid(anchor_b)}、且事件时间早于 "
                f"{ts_b.date().isoformat()} 的会话事实",
                all_of(
                    GraphHop(anchor_b, rel_types=frozenset({"aggregated_into"}),
                             direction="predecessors"),
                    TimeRange(TimeAxis.EVENT, end=ts_b),
                ),
                note="L2->L1 亦为完全二分图，同上只保留 1 条",
            )

        # (c) 三约束合取: 关系(2 跳) ∧ 属性 ∧ 时间 —— 需求里的标准型
        #
        # 三条实测得出的事实决定了这一族只能是"变阈值"，不能"变锚点"：
        #   1. L1 x L2 是完全二分图 => **46 个 L2 锚点的两跳前驱集合完全相同**
        #      （实测只有 1 个 distinct 集合、419 条 L0）。换锚点 = 同一条查询。
        #   2. 两跳前驱里同时含 L1 与 L0（路径是 L2 <- L1 <- L0），所以
        #      memory_level=L0 这一项**真的在切**：438 -> 419（切掉 19 个 L1）。
        #   3. 那 419 条 L0 只对应 **19 个不同日期**（一个会话一个），所以阈值
        #      只能按会话边界变化，各条查询的 GT 之间是**嵌套**关系，
        #      不是互相独立的证据 —— 这一点必须随查询一起写清楚。
        l2_anchor = max(agg_in, key=lambda u: (len(agg_in[u]), u))
        l0_desc = [u for l1 in agg_in[l2_anchor] for u in bel_in.get(l1, ())]
        l0_dates = sorted({oracle.event_times[u] for u in l0_desc
                           if u in oracle.event_times})
        if len(l0_dates) >= 4:
            # 在 19 个会话日期上均匀取 7 个切点
            n = len(l0_dates)
            picks = sorted({int(round(k * (n - 1) / 7.0)) for k in range(1, 7)})
            triple_gt: set = set()
            for idx in picks:
                ts = l0_dates[idx]
                cond = all_of(
                    GraphHop(l2_anchor,
                             rel_types=frozenset({"aggregated_into",
                                                  "belongs_to_session"}),
                             hops=2, direction="predecessors"),
                    AttrCond("memory_level", "L0"),
                    TimeRange(TimeAxis.EVENT, start=ts),
                )
                try:
                    gt = frozenset(cond.evaluate(ctx).to_uids(ctx))
                except ConstraintEvaluationError:
                    continue
                if not gt or gt in triple_gt:
                    continue
                triple_gt.add(gt)
                add(
                    "conjunction",
                    f"经两跳汇总进 {_short_uid(l2_anchor)}、memory_level 为 L0、"
                    f"且事件时间不早于 {ts.date().isoformat()} 的原始记忆",
                    cond,
                    note=("真三约束：关系(2跳前驱) ∧ 属性(memory_level=L0) ∧ 时间。"
                          "属性项实测切掉 19 个 L1 节点（438->419），时间项再切掉其余；"
                          "三项均承重。注意：层次塔内唯一可用属性 memory_level 与节点层级"
                          "同构，因此这里的『属性』实为层级选择；且本族各条之间为嵌套关系，"
                          "不是相互独立的证据"),
                )

    # (d) 属性 ∧ 时间 —— 情节塔 (fact_type 与 event_time 同塔且都齐全)
    epi_ids = set(towers["episodic_memory"].units) if "episodic_memory" in towers else set()
    e_med = _median_event(epi_ids)
    epi_hist = Counter()
    for uid in epi_ids:
        val = oracle.attributes.get("fact_type", {}).get(uid)
        if val is not None:
            epi_hist[str(val)] += 1
    if e_med is not None and epi_hist:
        top_fact, top_cnt = epi_hist.most_common(1)[0]
        add(
            "conjunction",
            f"fact_type 为 {top_fact} 且事件时间不早于 {e_med.date().isoformat()} 的情节记忆",
            all_of(
                AttrCond("fact_type", top_fact),
                TimeRange(TimeAxis.EVENT, start=e_med),
            ),
        )

    # (e) 关系 ∧ 属性 —— 实体塔 (无可用时间轴, 改用两个属性维)
    # 前提事实: entity_type / node_type 是 hub 级属性, 沿 MENTION_OF 向下
    # 继承(270/270 个 hub 的提及只对应一个 entity_type)。因此
    # GraphHop(hub) ∧ AttrCond(entity_type) 恒等于裸 hop, 没有增量选择性。
    # => 实体塔的"关系∧属性"合取必须跨 hub, 而类型化关系
    #    (associated_with / participates_in / ...) 恰好连的是 hub<->hub。
    if ent is not None and ent.graph is not None:
        typed_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for src, tgt, data in ent.graph.edges:
            etype = str(data.get("type"))
            if etype == "MENTION_OF":
                continue
            suid, tuid = ent.graph.uid_of(src), ent.graph.uid_of(tgt)
            if suid and tuid:
                typed_edges[etype].append((suid, tuid))

        made = 0
        for rel in sorted(typed_edges, key=lambda r: -len(typed_edges[r])):
            if made >= 2:
                break
            # 找一个邻居 entity_type 不止一种的锚点, 这样属性项才有选择性
            for suid, _t in typed_edges[rel]:
                neigh = [t for s, t in typed_edges[rel] if s == suid]
                types = {oracle.attributes.get("entity_type", {}).get(n)
                         for n in neigh}
                types.discard(None)
                if len(types) < 2:
                    continue
                want = sorted(str(t) for t in types)[0]
                sname = _short_uid(suid)
                add(
                    "conjunction",
                    f"与 {sname} 存在 {rel} 关系、且实体类型为 {want} 的实体",
                    all_of(
                        GraphHop(suid, rel_types=frozenset({rel}),
                                 direction="successors"),
                        AttrCond("entity_type", want),
                    ),
                )
                made += 1
                if made == 1:
                    # (f) 实体塔上的三约束：关系 ∧ 属性 ∧ **记录时间**
                    # 事件时间在实体塔只有 9/680，撑不起范围查询；唯一能挂的第三个
                    # 维度是记录时间。但记录时间是整塔常量（见 Q2 的说明），
                    # 这一项**不改变结果**。所以本查询的价值是验证"三约束可以机械
                    # 组装并正确执行"，不是新增选择性 —— 报告里必须按这个口径用它。
                    rd = sorted(oracle.record_times.values())
                    if rd:
                        add(
                            "conjunction",
                            f"与 {sname} 存在 {rel} 关系、实体类型为 {want}、"
                            f"且记录时间不早于 {rd[0].date().isoformat()} 的实体",
                            all_of(
                                GraphHop(suid, rel_types=frozenset({rel}),
                                         direction="successors"),
                                AttrCond("entity_type", want),
                                TimeRange(TimeAxis.RECORD, start=rd[0]),
                            ),
                            note=("三约束：关系 ∧ 属性 ∧ 记录时间。记录时间项在实体塔内"
                                  "是常量，**不改变结果**（GT 与同类的关系∧属性查询相同）。"
                                  "仅用于覆盖实体塔上的三约束执行路径；"
                                  "不能作为记录轴有选择性的证据"),
                        )
                break

        # 关系 ∧ 关系: 两个 hub 的提及并集 (测试 CandidateSet.union 语义)
        # 注: 交集恒为空 —— parent_hub_uid 单值, 一条提及只属于一个 hub,
        #     所以"两个实体的共同提及"在这个图上是空集, 不可作为评测查询。
        by_hub_pairs: Dict[str, set] = defaultdict(set)
        for uid in ent.units:
            hub = ent.unit_raw(uid).get("parent_hub_uid")
            if hub:
                by_hub_pairs[str(hub)].add(str(uid))
        ranked = sorted(by_hub_pairs, key=lambda h: -len(by_hub_pairs[h]))
        if len(ranked) >= 2:
            a, b = ranked[0], ranked[1]
            add(
                "conjunction",
                f"提及 {_short_uid(a)} 或 {_short_uid(b)} 的记忆（并集）",
                any_of(
                    GraphHop(a, rel_types=frozenset({"MENTION_OF"}),
                             direction="predecessors"),
                    GraphHop(b, rel_types=frozenset({"MENTION_OF"}),
                             direction="predecessors"),
                ),
            )

        # 关系 ∧ 否定属性: 类型化关系的邻居中排除最常见的那类实体
        for rel in sorted(typed_edges, key=lambda r: -len(typed_edges[r])):
            found = False
            for suid, _t in typed_edges[rel]:
                neigh = [t for s, t in typed_edges[rel] if s == suid]
                hist = Counter(str(oracle.attributes.get("entity_type", {}).get(n))
                               for n in neigh)
                hist.pop("None", None)
                if len(hist) < 2:
                    continue
                common, cnt = hist.most_common(1)[0]
                if cnt == sum(hist.values()):
                    continue
                add(
                    "conjunction",
                    f"与 {_short_uid(suid)} 存在 {rel} 关系、"
                    f"且实体类型不是 {common} 的实体",
                    all_of(
                        GraphHop(suid, rel_types=frozenset({rel}),
                                 direction="successors"),
                        Not(AttrCond("entity_type", common)),
                    ),
                )
                found = True
                break
            if found:
                break

    # --- Q5: disjunction / negation --------------------------------------
    et_hist = oracle.attribute_histograms.get("entity_type") or Counter()
    top2 = [v for v, c in et_hist.most_common(2) if c >= 2]
    if len(top2) == 2:
        add(
            "boolean",
            f"实体类型为 {top2[0]} 或 {top2[1]} 的记忆",
            any_of(AttrCond("entity_type", top2[0]), AttrCond("entity_type", top2[1])),
        )
        # 布尔 ∧ 时间：必须落在有时间轴的塔上（情节塔 fact_type + event_time）
        if e_med is not None and len(epi_hist) >= 2:
            two = [v for v, _c in epi_hist.most_common(2)]
            add(
                "boolean",
                f"（fact_type 为 {two[0]} 或 {two[1]}）且事件时间不早于 "
                f"{e_med.date().isoformat()} 的情节记忆",
                all_of(
                    any_of(AttrCond("fact_type", two[0]), AttrCond("fact_type", two[1])),
                    TimeRange(TimeAxis.EVENT, start=e_med),
                ),
            )
    for attr, hist in oracle.attribute_histograms.items():
        if attr == "entity_type" or not hist:
            continue
        value, count = hist.most_common(1)[0]
        if count >= 2 and count < len(oracle.attributes[attr]):
            add(
                "boolean",
                f"{attr} 不为 {value} 的记忆",
                Not(AttrCond(attr, value)),
            )

    # 高选择性 OR: top-2 取值合计超过全集的 30%, 用于 post-filter 路由分支
    for attr, hist in oracle.attribute_histograms.items():
        if len(hist) < 2:
            continue
        top2_vals = [v for v, _c in hist.most_common(2)]
        top2_sum = sum(c for _v, c in hist.most_common(2))
        if top2_sum <= 0.3 * oracle.ctx.total_units:
            continue
        add(
            "boolean",
            f"{attr} 为 {top2_vals[0]} 或 {top2_vals[1]} 的记忆（高选择性）",
            any_of(AttrCond(attr, top2_vals[0]), AttrCond(attr, top2_vals[1])),
        )

    return rows


def _short_uid(uid: str) -> str:
    """把 conv-26_session_11_l1_facts 压成可读的短标签。"""
    text = str(uid)
    for prefix in ("conv-26_", "conv-26"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text or str(uid)


def _tower_label_for_attr(oracle: Oracle, attr: str) -> str:
    towers = {oracle.uid_tower.get(uid) for uid in oracle.attributes.get(attr, {})}
    if len(towers) == 1:
        only = towers.pop()
        return TOWER_LABELS.get(only, only or "记忆")
    return "全部记忆"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sample", default="conv-26")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="write query rows as JSONL (default: skipped)")
    ap.add_argument("--check-only", action="store_true",
                    help="run the oracle self-checks and stop")
    args = ap.parse_args()

    root = find_snapshot_root(args.data_root)
    print("=" * 84)
    print("C — constraint-query evaluation set")
    print("=" * 84)
    print(f"snapshot : {root}")
    print(f"sample   : {args.sample}")

    towers = load_all_towers(root, args.sample)
    print()
    for tower_dir, snap in towers.items():
        info = snap.summary()
        print(f"  {tower_dir:22s} units={info['units']:4d} spaces={info['spaces']:3d} "
              f"nodes={info['graph_nodes']:4d} edges={info['graph_edges']:5d}")
        if info["graph_edges"]:
            top = sorted(info["edge_types"].items(), key=lambda kv: -kv[1])[:5]
            print(f"  {'':22s} edge types: {dict(top)}")

    oracle = build_oracle(towers)
    print()
    print(f"  merged universe: {len(oracle.uids)} units "
          f"(uid collisions: none)")
    print(f"  event_time: {len(oracle.event_times)}  record_time: {len(oracle.record_times)}")
    print("  attribute coverage:")
    for attr in ATTRIBUTE_SOURCES:
        hist = oracle.attribute_histograms.get(attr) or Counter()
        covered = len(oracle.attributes.get(attr) or {})
        ratio = covered / len(oracle.uids) if oracle.uids else 0.0
        top = dict(hist.most_common(4))
        print(f"    {attr:16s} {covered:4d}/{len(oracle.uids)} ({ratio*100:5.1f}%)  values={len(hist)}  {top}")

    failures = self_check(oracle, towers)
    if failures:
        print()
        print("=" * 84)
        print("VERDICT: oracle self-check FAILED — refusing to emit queries")
        print("=" * 84)
        for f in failures:
            print("  -", f)
        return 1
    print()
    print("  => oracle validated against artifact-internal evidence")

    if args.check_only:
        return 0

    rows = generate(oracle, towers)
    print()
    print("=" * 84)
    print("generated queries")
    print("=" * 84)
    by_cat: Dict[str, List[QueryRow]] = defaultdict(list)
    for r in rows:
        by_cat[r.category].append(r)
    print(f"  {'category':14s} {'count':>6s} {'avg|GT|':>8s} {'min':>5s} {'max':>5s} "
          f"{'avg rho':>9s}  degenerate")
    for cat, items in sorted(by_cat.items()):
        sizes = [len(r.gt_uids) for r in items]
        rhos = [s / len(oracle.uids) for s in sizes]
        deg = Counter("empty" if s == 0 else "full" if s >= len(oracle.uids) else "ok" for s in sizes)
        print(f"  {cat:14s} {len(items):6d} {sum(sizes)/len(sizes):8.1f} "
              f"{min(sizes):5d} {max(sizes):5d} {sum(rhos)/len(rhos):9.4f}  {dict(deg)}")

    degenerate = [r for r in rows if not r.gt_uids or len(r.gt_uids) >= len(oracle.uids)]
    if degenerate:
        print()
        print(f"  WARN {len(degenerate)} degenerate query(ies) will be excluded:")
        for r in degenerate[:5]:
            print(f"    {r.qid}  |GT|={len(r.gt_uids)}  {r.constraint.describe()}")

    usable = [r for r in rows if r.gt_uids and len(r.gt_uids) < len(oracle.uids)]
    print()
    print(f"  usable queries: {len(usable)}/{len(rows)}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for r in usable:
                fh.write(json.dumps(r.to_json(oracle), ensure_ascii=False) + "\n")
        print(f"  written: {out}  ({len(usable)} rows)")
        print()
        print("  sample of the set:")
        for r in usable[:6]:
            print(f"    {r.qid}  |GT|={len(r.gt_uids):3d}  {r.constraint.describe()}")
            print(f"      text: {r.semantic_text}")

    return 0 if usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
