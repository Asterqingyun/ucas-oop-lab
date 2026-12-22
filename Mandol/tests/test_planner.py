"""Tests for the P5 planner: routing, plans, and measured re-decision.

Standalone runner (no pytest in this environment)::

    python tests/test_planner.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.query import (  # noqa: E402
    SET_PHASE_KINDS,
    AttrCond,
    CandidateSet,
    Constraint,
    ConstraintSet,
    Executor,
    FilterRouting,
    GraphHop,
    LogicalOp,
    MemoryQuery,
    MissingPolicy,
    Not,
    Planner,
    SemanticMemoryContext,
    SetPhaseNode,
    TimeAxis,
    TimeRange,
    all_of,
    any_of,
)
from mandol.query.planner import MAX_OVERFETCH  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def make_units():
    return [
        MemoryUnit(uid="l0_a", raw_data={"content_type": "message"},
                   metadata={"memory_level": "L0"}, event_time="2023-05-08"),
        MemoryUnit(uid="l0_b", raw_data={"content_type": "message"},
                   metadata={"memory_level": "L0"}, event_time="2023-08-14"),
        MemoryUnit(uid="epi", raw_data={"fact_type": "EVENT"},
                   metadata={"memory_level": "L1"}, event_time="2023-06-01"),
        MemoryUnit(uid="hub", raw_data={"entity_type": "PERSON",
                                        "node_type": "entity_hub"}),
    ]


def make_ctx():
    return SemanticMemoryContext.from_units(make_units())


class RankingRetriever:
    """Fixed global ranking; records how it was called."""

    def __init__(self, order=("l0_a", "epi", "l0_b", "hub")):
        self.order = list(order)
        self.calls = []

    def search(self, query, top_k=10, **kwargs):
        self.calls.append({"top_k": top_k, "candidate_uids": kwargs.get("candidate_uids")})
        pool = kwargs.get("candidate_uids")
        if pool is None:
            ranked = self.order
        else:
            allowed = set(pool)
            ranked = [u for u in self.order if u in allowed]

        order = self.order

        class R:
            def __init__(self, uid):
                self.unit = type("U", (), {"uid": uid})()
                # higher score == earlier in the fixed ranking
                self.score = 1.0 / (1 + order.index(uid))
                self.method = type("M", (), {"value": "fake"})()

        return [R(u) for u in ranked[:top_k]]


# ---------------------------------------------------------------------------
# routing decisions
# ---------------------------------------------------------------------------

def test_no_constraints_is_the_legacy_path():
    ctx = make_ctx()
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="anything"))
    assert plan.routing is FilterRouting.NONE
    assert plan.set_operators == ()
    assert plan.constraint is None
    assert "legacy" in plan.notes[0]


def test_routing_follows_the_single_selectivity_threshold():
    """P6: one threshold, two regimes (rho <= T -> pre, rho > T -> post)."""
    ctx = make_ctx()
    # 4 units: a 2-unit filter is rho=0.5, a 4-unit one rho=1.0
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"))

    # thresholds tight around 0.5 so both branches are reachable on a tiny fixture
    assert Planner(ctx, routing_threshold=0.6).plan(query).routing \
        is FilterRouting.PRE_FILTER
    assert Planner(ctx, routing_threshold=0.5).plan(query).routing \
        is FilterRouting.PRE_FILTER                 # rho == T belongs to pre
    assert Planner(ctx, routing_threshold=0.49).plan(query).routing \
        is FilterRouting.POST_FILTER
    # the extremes are the two fixed strategies E2 pins
    assert Planner(ctx, routing_threshold=0.0).plan(query).routing \
        is FilterRouting.POST_FILTER
    assert Planner(ctx, routing_threshold=1.0).plan(query).routing \
        is FilterRouting.PRE_FILTER
    assert not hasattr(FilterRouting, "IN_FILTER")


def test_estimated_selectivity_matches_the_constraint():
    ctx = make_ctx()
    condition = AttrCond("memory_level", "L0")
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=condition))
    assert abs(plan.estimated_selectivity - condition.estimate_selectivity(ctx)) < 1e-9
    assert abs(plan.estimated_selectivity - 0.5) < 1e-9


def test_external_scope_shrinks_the_estimate():
    ctx = make_ctx()
    query = MemoryQuery(
        semantic_text="q",
        constraints=AttrCond("memory_level", "L0"),
        candidate_uids=frozenset({"l0_a", "epi"}),   # half the universe
    )
    plan = Planner(ctx).plan(query)
    assert abs(plan.estimated_selectivity - 0.25) < 1e-9     # 0.5 * 0.5
    assert plan.external_uids == frozenset({"l0_a", "epi"})
    assert any("external candidate scope" in n for n in plan.notes)


def test_set_membership_adds_an_independence_caveat():
    ctx = make_ctx()
    condition = all_of(
        AttrCond("memory_level", "L0"),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 7, 1)),
    )
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=condition))
    assert any("independence" in n for n in plan.notes)


def test_degenerate_time_axis_gets_a_warning():
    """F30: one distinct stamp means the estimate must not drive routing."""
    units = [
        MemoryUnit(uid="x", raw_data={}, event_time="2023-05-08"),
        MemoryUnit(uid="y", raw_data={}, event_time="2023-05-08"),
    ]
    ctx = SemanticMemoryContext.from_units(units)
    plan = Planner(ctx).plan(MemoryQuery(
        semantic_text="q",
        constraints=TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)),
    ))
    assert any("distinct" in n for n in plan.notes)


def test_set_operators_are_ordered_cheapest_first():
    ctx = make_ctx()
    condition = all_of(
        GraphHop("hub"),
        AttrCond("memory_level", "L0"),
    )
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=condition))
    assert plan.set_phase_order[0].startswith("attr(")
    assert plan.set_phase_order[-1].startswith("graph(")


# ---------------------------------------------------------------------------
# over-fetch for post-filtering
# ---------------------------------------------------------------------------

def test_post_filter_over_fetches_by_the_inverse_of_selectivity():
    ctx = make_ctx()
    query = MemoryQuery(
        semantic_text="q",
        constraints=AttrCond("memory_level", "L0"),   # rho = 0.5
        top_k=4,
    )
    plan = Planner(ctx, routing_threshold=0.3).plan(query)
    assert plan.routing is FilterRouting.POST_FILTER
    assert plan.over_fetch == 8          # ceil(4 / 0.5)


def test_over_fetch_arithmetic_and_cap():
    """``ceil(top_k / rho)``, bounded so a hopeless plan cannot fetch forever."""
    planner = Planner(make_ctx())
    assert planner._over_fetch(top_k=100, selectivity=0.5) == 200
    assert planner._over_fetch(top_k=100, selectivity=1.0) == 100
    assert planner._over_fetch(top_k=100, selectivity=0.0) == 100      # guard
    assert planner._over_fetch(top_k=100, selectivity=0.001) == 100 * MAX_OVERFETCH


def test_pre_filter_does_not_over_fetch():
    ctx = make_ctx()
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"))
    plan = Planner(ctx, routing_threshold=0.9).plan(query)
    assert plan.routing is FilterRouting.PRE_FILTER
    assert plan.over_fetch == 0


# ---------------------------------------------------------------------------
# plan inspection
# ---------------------------------------------------------------------------

def test_plan_as_dict_is_reportable():
    ctx = make_ctx()
    plan = Planner(ctx).plan(MemoryQuery(
        semantic_text="find it", constraints=AttrCond("memory_level", "L0"), top_k=5
    ))
    info = plan.as_dict()
    assert info["routing"] in {r.value for r in FilterRouting}
    assert info["top_k"] == 5
    assert info["set_phase_legacy_flat"] and info["set_phase_legacy_flat"][0].startswith("attr(")
    assert info["scoring"] and "top_k=5" in info["scoring"]
    assert isinstance(info["notes"], list)


def test_planner_explain_includes_context_capabilities():
    ctx = make_ctx()
    info = Planner(ctx).explain(MemoryQuery(
        semantic_text="q", constraints=AttrCond("memory_level", "L0")
    ))
    assert info["ctx"]["universe"] == 4
    assert "memory_level" in info["ctx"]["attributes"]


# ---------------------------------------------------------------------------
# execution of a plan
# ---------------------------------------------------------------------------

def test_executor_skips_recall_when_nothing_is_eligible():
    ctx = make_ctx()
    retriever = RankingRetriever()
    query = MemoryQuery(
        semantic_text="q",
        constraints=all_of(AttrCond("memory_level", "L0"), AttrCond("memory_level", "L1")),
    )
    result = Executor(ctx, retriever).run(Planner(ctx).plan(query))
    assert result.routing is FilterRouting.SKIP
    assert result.hits == []
    assert retriever.calls == []          # never called


def test_pre_filter_pushes_the_scope_down():
    ctx = make_ctx()
    retriever = RankingRetriever()
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"), top_k=2)
    plan = Planner(ctx, routing_threshold=0.9).plan(query)
    result = Executor(ctx, retriever).run(plan)
    assert retriever.calls[0]["candidate_uids"] is not None
    assert sorted(retriever.calls[0]["candidate_uids"]) == ["l0_a", "l0_b"]
    assert {h.uid for h in result.hits} <= {"l0_a", "l0_b"}


def test_post_filter_recalls_globally_then_discards():
    ctx = make_ctx()
    retriever = RankingRetriever(order=("epi", "l0_a", "hub", "l0_b"))
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"), top_k=2)
    plan = Planner(ctx, routing_threshold=0.3).plan(query)
    assert plan.routing is FilterRouting.POST_FILTER
    result = Executor(ctx, retriever).run(plan)

    # global recall: no candidate scope was passed
    assert retriever.calls[0]["candidate_uids"] is None
    # only eligible survivors remain, and order is preserved
    assert [h.uid for h in result.hits] == ["l0_a", "l0_b"]
    assert result.routing is FilterRouting.POST_FILTER


def test_post_filter_reports_a_short_result():
    """A short post-filter result is reported, not hidden.

    P4 note: the post branch now floors its fetch at ``4 * top_k``, so the old
    4-unit fixture -- where shrinking ``over_fetch`` to 2 made the cut bite -- can
    no longer come up short at all (the floor is 8, capped at the 4-unit universe,
    so everything gets fetched).  The fixture is therefore widened to 40 units,
    where the floor is still a real cut.  What is asserted is unchanged: a
    genuinely short result must say so in ``notes``.
    """
    units = [MemoryUnit(uid=f"u{i}",
                        raw_data={"content_type": "target" if i < 2 else "other"})
             for i in range(40)]
    ctx = SemanticMemoryContext.from_units(units)
    # the two eligible units rank last, so an 8-deep global fetch misses them
    retriever = RankingRetriever(
        order=tuple(f"u{i}" for i in range(2, 40)) + ("u0", "u1")
    )
    query = MemoryQuery(semantic_text="q",
                        constraints=AttrCond("content_type", "target"), top_k=2)
    plan = Planner(ctx, routing_threshold=0.01).plan(query)
    assert plan.routing is FilterRouting.POST_FILTER
    # shrink over-fetch below the floor so the cut still bites at 4 * top_k = 8
    import dataclasses as _dc
    plan = _dc.replace(plan, over_fetch=2)
    result = Executor(ctx, retriever).run(plan)

    # the floor is a real cut here (8 of 40), not the whole universe
    assert retriever.calls[-1]["top_k"] == 8
    assert len(result.hits) < 2
    assert any("post-filter returned" in n for n in result.notes)


def test_routing_is_revised_when_the_estimate_was_wrong():
    """The plan's selectivity is an estimate; execution re-decides on the truth."""
    import dataclasses as _dc

    ctx = make_ctx()
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"))
    plan = Planner(ctx).plan(query)
    # 2 of 4 units -> rho 0.5 -> post_filter under the default thresholds
    assert plan.routing is FilterRouting.POST_FILTER

    # pretend the planner had estimated a tiny set; execution must correct it
    stale = _dc.replace(plan, routing=FilterRouting.PRE_FILTER)
    result = Executor(ctx, RankingRetriever()).run(stale)
    assert result.routing is FilterRouting.POST_FILTER
    assert result.estimated_routing is FilterRouting.PRE_FILTER
    assert result.routing_changed is True
    assert any("routing revised" in n for n in result.notes)


def test_external_scope_is_intersected_before_scoring():
    ctx = make_ctx()
    retriever = RankingRetriever()
    query = MemoryQuery(
        semantic_text="q",
        constraints=AttrCond("memory_level", "L0"),
        candidate_uids=frozenset({"l0_a", "epi"}),
        top_k=5,
    )
    result = Executor(ctx, retriever).run(Planner(ctx).plan(query))
    assert sorted(result.candidates.to_uids(ctx)) == ["l0_a"]
    assert any(step.operator.startswith("external_scope(") for step in result.trace)


def test_result_as_dict_carries_both_routings():
    ctx = make_ctx()
    query = MemoryQuery(semantic_text="q", constraints=AttrCond("memory_level", "L0"), top_k=2)
    result = Executor(ctx, RankingRetriever()).run(Planner(ctx).plan(query))
    info = result.as_dict()
    assert info["routing"] is not None
    assert info["estimated_routing"] is not None
    assert "routing_changed" in info and "notes" in info


# ---------------------------------------------------------------------------
# recursive set-phase plan tree (P2)
# ---------------------------------------------------------------------------
#
# The point of these tests is *structure*, not leaf counts: a flat list cannot
# distinguish AND(A, OR(B, C)) from AND(A, B, C), so comparing counts would pass
# while the plan still lied.


def _constraint_shape(node):
    """Structural signature of a condition tree: kind + label, children sorted.

    Siblings are sorted because the plan view is allowed to reorder them by cost,
    so a shape comparison must not assume declaration order survives.  What must
    survive is the *nesting*.
    """
    if not node.is_composite:
        return ("leaf", node.describe())
    if isinstance(node, Not):
        # single child wrapped in a tuple, so the signature has the same shape as
        # a plan node's (kind, children) -- Not is a wrapper, not a label
        return ("not", (_constraint_shape(node.child),))
    children = tuple(sorted(_constraint_shape(c) for c in node.children))
    if isinstance(node, ConstraintSet):
        kind = "and" if node.op is LogicalOp.AND else "or"
        return (kind, children)
    return ("composite", children)


def _plan_shape(node):
    """Structural signature of a plan tree, comparable with ``_constraint_shape``."""
    if node is None:
        return None
    if node.is_leaf:
        return ("leaf", node.label)
    return (node.kind, tuple(sorted(_plan_shape(c) for c in node.children)))


def _depth(node) -> int:
    if node.is_leaf:
        return 1
    return 1 + max(_depth(child) for child in node.children)


class _CustomLeaf(Constraint):
    """A predicate with no physical operator. Defined only in tests."""

    def evaluate(self, ctx):
        return CandidateSet(ctx.int_ids_for_uids(["l0_a"]), ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 0.5

    def describe(self) -> str:
        return "custom[only_l0_a]"


def test_plan_tree_mirrors_three_level_nesting():
    """A - nesting survives: shape must match the condition tree level by level."""
    ctx = make_ctx()
    a = AttrCond("memory_level", "L0")
    b = AttrCond("memory_level", "L1")
    c = AttrCond("content_type", "message")
    d = TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1))
    cond = all_of(any_of(a, all_of(b, c)), d)      # AND( OR(a, AND(b, c)), d )

    root = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=cond)).set_phase_root
    assert root is not None
    assert _plan_shape(root) == _constraint_shape(cond)

    # spelled out, so a shape-matcher bug cannot hide a wrong tree
    assert root.kind == "and"
    assert _depth(root) == 4                       # and -> or -> and -> leaf
    ors = [c for c in root.children if c.kind == "or"]
    assert len(ors) == 1
    inner_ands = [c for c in ors[0].children if c.kind == "and"]
    assert len(inner_ands) == 1
    assert len(inner_ands[0].children) == 2
    assert all(leaf.is_leaf for leaf in inner_ands[0].children)


def test_plan_tree_keeps_the_not_wrapper():
    """A - Not(A) must not be displayed as a bare A."""
    ctx = make_ctx()
    inner = AttrCond("fact_type", "EVENT")
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=Not(inner)))
    root = plan.set_phase_root

    assert root.kind == "not"
    assert root.label == "NOT"
    assert not root.is_leaf
    assert len(root.children) == 1
    assert root.children[0].is_leaf
    assert root.children[0].label == inner.describe()
    # a wrapper is not a filter operator: its cost must stay unknown
    assert root.cost is None
    assert root.note and "negation" in root.note
    assert _plan_shape(root) == _constraint_shape(Not(inner))


def test_plan_tree_keeps_a_not_around_a_composite():
    """A - Not(OR(A, B)) keeps both the wrapper and the subtree."""
    ctx = make_ctx()
    inner = any_of(AttrCond("fact_type", "EVENT"), AttrCond("fact_type", "STATE"))
    cond = Not(inner)
    root = Planner(ctx).plan(
        MemoryQuery(semantic_text="q", constraints=cond)
    ).set_phase_root

    assert root.kind == "not"
    assert root.children[0].kind == "or"
    assert len(root.children[0].children) == 2
    assert _plan_shape(root) == _constraint_shape(cond)


def test_plan_tree_separates_or_from_the_and_level():
    """B - the boolean-02 shape: (fact_type=A OR fact_type=B) AND time."""
    ctx = make_ctx()
    either = any_of(AttrCond("fact_type", "EVENT"), AttrCond("fact_type", "STATE"))
    when = TimeRange(TimeAxis.EVENT, start=datetime(2023, 5, 1))
    cond = all_of(either, when)
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=cond))
    root = plan.set_phase_root

    # root is AND with exactly two children -- not three parallel steps
    assert root.kind == "and"
    assert len(root.children) == 2

    ors = [c for c in root.children if c.kind == "or"]
    assert len(ors) == 1
    assert len(ors[0].children) == 2
    assert all(c.is_leaf for c in ors[0].children)
    # leaf labels are the stable condition descriptions (Constraint.describe()),
    # not the operator descriptions -- those stay in the legacy flat view
    assert sorted(c.label for c in ors[0].children) == [
        "fact_type=EVENT",
        "fact_type=STATE",
    ]

    # the time predicate stays at the AND level, not inside the OR
    others = [c for c in root.children if c.kind != "or"]
    assert len(others) == 1
    assert others[0].is_leaf
    assert others[0].label == when.describe()

    # the legacy flat view still lists three leaves; that is precisely why it
    # cannot be read as the execution plan
    info = plan.as_dict()
    assert len(info["set_phase_legacy_flat"]) == 3
    assert info["set_phase"]["kind"] == "and"
    assert sorted(c["kind"] for c in info["set_phase"]["children"]) == ["leaf", "or"]


def test_planner_degrades_on_a_leaf_without_an_operator():
    """C - an unsupported leaf degrades the flat view, never the plan."""
    ctx = make_ctx()
    cond = all_of(_CustomLeaf(), AttrCond("memory_level", "L0"))
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=cond))

    # the leaf keeps its place in the tree, with an honest unknown cost
    leaves = plan.set_phase_root.flat_leaves()
    custom = [n for n in leaves if n.label.startswith("custom[")]
    assert len(custom) == 1
    assert custom[0].cost is None                 # None, not 0.0
    assert custom[0].note and "no physical set-phase operator" in custom[0].note

    # the AND aggregate is unknown too, and says why
    assert plan.set_phase_root.cost is None
    assert plan.set_phase_root.note and "aggregate cost unknown" in plan.set_phase_root.note

    # the flat view degrades and is reported as degraded
    assert plan.set_operators == ()
    assert any("flat set-phase operator list unavailable" in n for n in plan.notes)
    assert any("set_phase_root still carries" in n for n in plan.notes)

    # still inspectable, still serialisable
    info = plan.as_dict()
    assert info["set_phase"]["kind"] == "and"
    assert info["set_phase_legacy_flat"] == []

    # the executor is unchanged and still answers by evaluating the tree
    result = Executor(ctx).execute(constraint=cond)
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)


def test_no_constraint_plan_has_no_set_phase_root():
    """D - the legacy soft-only path has no structural plan at all."""
    ctx = make_ctx()
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q"))
    assert plan.set_phase_root is None
    info = plan.as_dict()
    assert info["set_phase"] is None
    assert info["set_phase_legacy_flat"] == []


def test_plan_as_dict_is_json_serialisable():
    """D - no custom objects survive as_dict()."""
    ctx = make_ctx()
    cond = all_of(
        any_of(AttrCond("fact_type", "EVENT"), AttrCond("fact_type", "STATE")),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 5, 1)),
    )
    info = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=cond)).as_dict()
    text = json.dumps(info, ensure_ascii=False)
    assert '"set_phase"' in text
    assert '"set_phase_legacy_flat"' in text
    assert '"kind": "and"' in text
    # round-trips, i.e. plain dicts/lists/primitives only
    assert json.loads(text)["set_phase"]["kind"] == "and"


def test_set_phase_node_is_exported_and_validates_its_kind():
    assert isinstance(SetPhaseNode("x", "leaf"), SetPhaseNode)
    assert "leaf" in SET_PHASE_KINDS and "composite" in SET_PHASE_KINDS
    try:
        SetPhaseNode("x", "nonsense")
    except ValueError as exc:
        assert "kind must be one of" in str(exc)
    else:                                          # pragma: no cover
        raise AssertionError("expected ValueError for an unknown kind")
    try:
        SetPhaseNode("x", "leaf", children=(SetPhaseNode("y", "leaf"),))
    except ValueError as exc:
        assert "cannot have children" in str(exc)
    else:                                          # pragma: no cover
        raise AssertionError("expected ValueError for a leaf with children")


# ---------------------------------------------------------------------------
# planning must not execute (P3)
# ---------------------------------------------------------------------------

class _ExplodingLeaf(Constraint):
    """A predicate whose evaluate() fails loudly: planning must never call it."""

    def __init__(self):
        self.calls = 0

    def evaluate(self, ctx):
        self.calls += 1
        raise AssertionError("estimate_selectivity must not evaluate the child")

    def estimate_selectivity(self, ctx):
        return 0.4

    def describe(self) -> str:
        return "exploding"


def test_not_estimate_selectivity_never_evaluates():
    """F - EXCLUDE returns the conservative 1.0 and touches nothing."""
    ctx = make_ctx()
    leaf = _ExplodingLeaf()
    cond = Not(leaf)

    assert cond.estimate_selectivity(ctx) == 1.0
    assert leaf.calls == 0


def test_not_estimate_selectivity_uses_the_complement_for_keep():
    """F - KEEP can be derived from the child's own estimate alone."""
    ctx = make_ctx()
    leaf = _ExplodingLeaf()
    cond = Not(leaf, missing=MissingPolicy.KEEP)

    assert abs(cond.estimate_selectivity(ctx) - 0.6) < 1e-9
    assert leaf.calls == 0


def test_not_estimate_selectivity_on_an_empty_universe():
    """F - empty universe still short-circuits to 0.0."""
    empty_ctx = SemanticMemoryContext.from_units([])
    leaf = _ExplodingLeaf()

    assert Not(leaf).estimate_selectivity(empty_ctx) == 0.0
    assert Not(leaf, missing=MissingPolicy.KEEP).estimate_selectivity(empty_ctx) == 0.0
    assert leaf.calls == 0


def test_planner_does_not_execute_a_not_condition():
    """F - plan() must be answerable without running the query."""
    ctx = make_ctx()
    leaf = _ExplodingLeaf()
    plan = Planner(ctx).plan(
        MemoryQuery(semantic_text="q", constraints=Not(leaf))
    )

    assert leaf.calls == 0
    assert plan.set_phase_root is not None
    assert plan.set_phase_root.kind == "not"
    # the conservative EXCLUDE estimate routes as "almost nothing filtered"
    assert plan.estimated_selectivity == 1.0
    assert plan.routing is FilterRouting.POST_FILTER


def test_not_estimate_no_longer_drives_routing_from_a_real_evaluation():
    """F - the estimate is conservative, so it is the *plan* that changes."""
    ctx = make_ctx()
    cond = Not(AttrCond("fact_type", "EVENT"))
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="q", constraints=cond))

    # 1.0 is the honest value: closed-world negation cannot be derived from the
    # child's selectivity, so the planner is told "assume no filtering".
    assert plan.estimated_selectivity == 1.0
    assert plan.routing is FilterRouting.POST_FILTER
    # and that is an *estimate*: the measured routing is recomputed from the real
    # candidate set and is unaffected.
    result = Executor(ctx).run(plan)
    assert result.routing is not FilterRouting.POST_FILTER
    assert result.routing_changed


# ---------------------------------------------------------------------------
# standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
