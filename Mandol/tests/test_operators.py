"""Tests for the P4 operator/executor layer.

Standalone runner (no pytest in this environment)::

    python tests/test_operators.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.query import (  # noqa: E402
    POST_FETCH_FLOOR_MULTIPLIER,
    AttrCond,
    AttributeFilter,
    CandidateSet,
    Constraint,
    ConstraintEvaluationError,
    Executor,
    FilterRouting,
    GraphExpand,
    GraphHop,
    MissingPolicy,
    Not,
    OperatorKind,
    Plan,
    SemanticMemoryContext,
    TimeAxis,
    TimeFilter,
    TimeRange,
    VectorSearch,
    all_of,
    any_of,
    operator_for_leaf,
    operators_for,
    post_fetch_depth,
)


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


def neighbor_fn(seed, rel_types, hops, direction, max_neighbors_per_hop=200):
    edges = {"a": ["m1", "m2"], "hub": ["m1"]}
    return edges.get(seed, [])


def make_ctx():
    return SemanticMemoryContext.from_units(make_units(), neighbor_fn=neighbor_fn)


# ---------------------------------------------------------------------------
# operator classification
# ---------------------------------------------------------------------------

def test_operators_are_classified_into_two_phases():
    assert AttributeFilter(AttrCond("memory_level", "L0")).kind is OperatorKind.SET
    assert TimeFilter(TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1))).kind is OperatorKind.SET
    assert GraphExpand(GraphHop("hub")).kind is OperatorKind.SET
    assert VectorSearch(semantic_text="q").kind is OperatorKind.SCORING


def test_graph_expand_is_the_most_expensive_set_operator():
    """Traversal cost is unknowable up front, so it must sort last.

    Same reasoning as ``GraphHop.estimate_selectivity() == 1.0``: one conservative
    number expresses both "unknowable" and "do it last".
    """
    ctx = make_ctx()
    graph = GraphExpand(GraphHop("hub"))
    attr = AttributeFilter(AttrCond("memory_level", "L0"))
    time = TimeFilter(TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)))
    assert graph.cost(ctx) > attr.cost(ctx)
    assert graph.cost(ctx) > time.cost(ctx)
    assert GraphExpand(GraphHop("hub", hops=2)).cost(ctx) > graph.cost(ctx)


def test_attr_cost_uses_posting_size():
    ctx = make_ctx()
    small = AttributeFilter(AttrCond("memory_level", "L1"))   # 1 unit
    big = AttributeFilter(AttrCond("memory_level", "L0"))     # 2 units
    assert small.cost(ctx) < big.cost(ctx)


def test_unindexed_attribute_is_cheap_not_a_full_scan():
    """A capability miss answers from the policy, so it touches no posting."""
    ctx = make_ctx()
    op = AttributeFilter(AttrCond("not_indexed", "x"))
    assert op.cost(ctx) == 1.0


def test_operators_for_flattens_leaves_only():
    condition = all_of(
        AttrCond("memory_level", "L0"),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 7, 1)),
        any_of(AttrCond("fact_type", "EVENT"), AttrCond("entity_type", "PERSON")),
    )
    ops = operators_for(condition)
    assert len(ops) == 4
    assert sum(1 for o in ops if isinstance(o, AttributeFilter)) == 3
    assert sum(1 for o in ops if isinstance(o, TimeFilter)) == 1


# ---------------------------------------------------------------------------
# set phase
# ---------------------------------------------------------------------------

def test_set_phase_matches_tree_evaluation_for_flat_and():
    """Cost ordering must not change the answer -- only the work done."""
    ctx = make_ctx()
    condition = all_of(
        AttrCond("memory_level", "L0"),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 7, 1)),
        AttrCond("content_type", "message"),
    )
    result = Executor(ctx).execute(constraint=condition)
    expected = condition.evaluate(ctx)
    assert set(result.candidates.int_ids) == set(expected.int_ids)
    assert result.used_tree_evaluation is False


def test_set_phase_orders_cheapest_first():
    ctx = make_ctx()
    condition = all_of(
        GraphHop("hub"),                                  # expensive
        AttrCond("memory_level", "L0"),                   # cheap
    )
    result = Executor(ctx).execute(constraint=condition)
    assert len(result.trace) == 2
    # the attribute filter must run before the graph hop
    assert result.trace[0].operator.startswith("attr(")
    assert result.trace[1].operator.startswith("graph(")


def test_set_phase_short_circuits_on_empty():
    ctx = make_ctx()
    condition = all_of(
        AttrCond("memory_level", "L0"),
        AttrCond("memory_level", "L1"),      # mutually exclusive -> empty
        GraphHop("hub"),                     # should never run
    )
    result = Executor(ctx).execute(constraint=condition)
    assert result.candidates.is_empty()
    assert all(not s.operator.startswith("graph(") for s in result.trace)


def test_set_phase_matches_tree_for_flat_or():
    ctx = make_ctx()
    condition = any_of(
        AttrCond("memory_level", "L1"),
        AttrCond("entity_type", "PERSON"),
    )
    result = Executor(ctx).execute(constraint=condition)
    assert set(result.candidates.int_ids) == set(condition.evaluate(ctx).int_ids)


def test_nested_tree_is_executed_recursively_not_flattened():
    """Flattening ``AND(a, OR(b, c))`` would change the answer, so it must not.

    This replaces the pre-P3 ``..._falls_back_to_authoritative_evaluation``: the
    invariant it protects (the answer equals authoritative evaluation, and the flat
    fast path is not taken) is unchanged, but the mechanism is no longer a single
    black-box step.
    """
    ctx = make_ctx()
    condition = all_of(
        AttrCond("memory_level", "L0"),
        any_of(AttrCond("fact_type", "EVENT"), AttrCond("content_type", "message")),
    )
    result = Executor(ctx).execute(constraint=condition)
    expected = condition.evaluate(ctx)
    assert set(result.candidates.int_ids) == set(expected.int_ids)
    assert result.used_tree_evaluation is True

    ops = [step.operator for step in result.trace]
    assert not any(op.startswith("tree(") for op in ops)   # no whole-tree black box
    assert any(op.startswith("and(") for op in ops)
    assert any(op.startswith("or(") for op in ops)
    assert result.opaque_evaluations == 0                   # expanded, not opaque


def test_not_tree_also_falls_back():
    ctx = make_ctx()
    condition = Not(AttrCond("memory_level", "L0"))
    result = Executor(ctx).execute(constraint=condition)
    assert set(result.candidates.int_ids) == set(condition.evaluate(ctx).int_ids)
    assert result.used_tree_evaluation is True


def test_no_constraint_means_full_universe():
    ctx = make_ctx()
    result = Executor(ctx).execute()
    assert result.candidates.is_full()
    assert result.trace == []


def test_single_leaf_uses_the_operator_path_with_a_trace():
    """A bare leaf is a flat AND of one -- it must not lose its operator trace."""
    ctx = make_ctx()
    condition = AttrCond("memory_level", "L0")
    result = Executor(ctx).execute(constraint=condition)
    assert result.used_tree_evaluation is False
    assert len(result.trace) == 1
    assert result.trace[0].operator.startswith("attr(")
    assert set(result.candidates.int_ids) == set(condition.evaluate(ctx).int_ids)


# ---------------------------------------------------------------------------
# score phase
# ---------------------------------------------------------------------------

class FakeRetriever:
    """Scores uid length; records the scope it was given."""

    def __init__(self):
        self.seen_candidate_uids = "not called"

    def search(self, query, top_k=10, **kwargs):
        self.seen_candidate_uids = kwargs.get("candidate_uids")
        pool = kwargs.get("candidate_uids")
        if pool is None:
            pool = ["l0_a", "epi", "hub"]

        class R:
            def __init__(self, uid, score):
                self.unit = type("U", (), {"uid": uid})()
                self.score = score
                self.method = type("M", (), {"value": "fake"})()

        return [R(uid, float(len(uid))) for uid in list(pool)[:top_k]]


def test_score_phase_receives_the_candidate_scope():
    """The scope must be pushed down, not applied after retrieval."""
    ctx = make_ctx()
    retriever = FakeRetriever()
    condition = AttrCond("memory_level", "L0")
    result = Executor(ctx, retriever).execute(
        constraint=condition, semantic_text="anything", top_k=5
    )
    assert retriever.seen_candidate_uids is not None
    assert sorted(retriever.seen_candidate_uids) == ["l0_a", "l0_b"]
    assert {h.uid for h in result.hits} <= {"l0_a", "l0_b"}
    assert result.hits and all(h.method == "fake" for h in result.hits)


def test_empty_scope_skips_the_retriever_entirely():
    ctx = make_ctx()
    retriever = FakeRetriever()
    condition = all_of(AttrCond("memory_level", "L0"), AttrCond("memory_level", "L1"))
    result = Executor(ctx, retriever).execute(
        constraint=condition, semantic_text="anything"
    )
    assert result.candidates.is_empty()
    assert result.hits == []
    # never called, because there was nothing eligible to score
    assert retriever.seen_candidate_uids == "not called"


def test_no_retriever_means_no_score_phase():
    ctx = make_ctx()
    result = Executor(ctx).execute(constraint=AttrCond("memory_level", "L0"),
                                   semantic_text="anything")
    assert result.hits == []
    assert all(step.phase == "set" for step in result.trace)


def test_no_semantic_text_means_no_score_phase():
    ctx = make_ctx()
    retriever = FakeRetriever()
    result = Executor(ctx, retriever).execute(constraint=AttrCond("memory_level", "L0"))
    assert result.hits == []
    assert retriever.seen_candidate_uids == "not called"


def test_no_constraint_sends_no_candidate_scope_to_the_retriever():
    """``FilterRouting.NONE`` means "no filter", which is not "filter by universe".

    Handing over a full-universe CandidateSet produces the same hits, but forces
    the backend to build and intersect a ``candidate_uids`` list that cannot
    exclude anything.  Asserting on the *request* is the only way to see the
    difference -- the answer is identical by design.
    """
    from mandol.query.planner import Planner

    from mandol.query.memory_query import MemoryQuery

    ctx = make_ctx()
    retriever = FakeRetriever()
    plan = Planner(ctx).plan(MemoryQuery(semantic_text="anything", constraints=None))
    result = Executor(ctx, retriever).run(plan)

    assert result.candidates.is_full()          # the set phase still says "universe"
    assert retriever.seen_candidate_uids is None  # but nothing was pushed down
    assert result.hits                          # recall still happened
    score_steps = [s for s in result.trace if s.phase == "score"]
    assert score_steps and "unscoped" in (score_steps[0].note or "")


def test_pruner_runs_behind_the_eligibility_guard():
    """The prune stage must be reachable, and confined to eligible hits."""
    ctx = make_ctx()
    retriever = FakeRetriever()

    def keep_last(items):
        # deliberately hostile: re-insert an ineligible uid and drop one eligible
        return list(items[1:]) + [_IneligibleHit()]

    result = Executor(ctx, retriever, pruner=keep_last).execute(
        constraint=AttrCond("memory_level", "L0"), semantic_text="anything", top_k=5
    )
    assert result.prune is not None
    assert result.prune.pool_after_eligibility == 2       # l0_a + l0_b
    assert result.prune.leaked == 1                       # the bogus uid
    assert result.prune.eligibility_respected is False
    assert all(h.uid in {"l0_a", "l0_b"} for h in result.hits)   # enforced
    assert any(step.phase == "prune" for step in result.trace)


def test_without_a_pruner_the_prune_phase_is_absent():
    ctx = make_ctx()
    result = Executor(ctx, FakeRetriever()).execute(
        constraint=AttrCond("memory_level", "L0"), semantic_text="anything"
    )
    assert result.prune is None
    assert all(step.phase != "prune" for step in result.trace)


class _IneligibleHit:
    """A hit whose uid is outside every fixture candidate set."""

    uid = "not_eligible"
    score = 99.0
    method = None


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------

def test_trace_records_sizes_and_reports_cost():
    ctx = make_ctx()
    condition = all_of(AttrCond("memory_level", "L0"),
                       AttrCond("content_type", "message"))
    result = Executor(ctx).execute(constraint=condition)
    info = result.as_dict()
    assert info["candidates"] == 2
    assert info["universe"] == 4
    assert len(info["trace"]) == 2
    first = info["trace"][0]
    assert set(first) >= {"phase", "operator", "cost", "input", "output", "elapsed_ms", "note"}
    assert first["input"] == 4          # AND starts from the full universe
    assert first["output"] == 2
    assert result.set_phase_cost > 0


def test_trace_marks_the_phase_of_every_step():
    ctx = make_ctx()
    retriever = FakeRetriever()
    result = Executor(ctx, retriever).execute(
        constraint=AttrCond("memory_level", "L0"), semantic_text="q", top_k=3
    )
    phases = [s.phase for s in result.trace]
    assert phases[0] == "set"
    assert phases[-1] == "score"


# ---------------------------------------------------------------------------
# degradation warnings
# ---------------------------------------------------------------------------

def test_time_filter_warns_on_a_bucketed_axis():
    """F30/F31: a coarse axis can hold the right answer and still be useless."""
    ctx = make_ctx()
    dense = TimeFilter(TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)))
    assert dense.resolution_note(ctx) is None      # 3 units, 3 distinct stamps

    # a context with one shared stamp: 2 units, 1 distinct -> degenerate
    units = [
        MemoryUnit(uid="x", raw_data={}, event_time="2023-05-08"),
        MemoryUnit(uid="y", raw_data={}, event_time="2023-05-08"),
    ]
    flat = SemanticMemoryContext.from_units(units)
    note = dense.resolution_note(flat)
    assert note is not None and "distinct" in note


# ---------------------------------------------------------------------------
# vector search in isolation
# ---------------------------------------------------------------------------

def test_vector_search_reports_empty_scope_without_calling_the_retriever():
    ctx = make_ctx()
    retriever = FakeRetriever()
    empty = CandidateSet.empty(ctx.total_units)
    hits = VectorSearch("q", top_k=5).execute(retriever, ctx, scope=empty)
    assert hits == []
    assert retriever.seen_candidate_uids == "not called"


def test_vector_search_without_scope_does_not_pass_candidate_uids():
    ctx = make_ctx()
    retriever = FakeRetriever()
    VectorSearch("q", top_k=5).execute(retriever, ctx, scope=None)
    assert retriever.seen_candidate_uids is None


# ---------------------------------------------------------------------------
# operators_for: the flat view, and what it deliberately does not carry (P2)
# ---------------------------------------------------------------------------

def _reference_flat_view(constraint):
    """The pre-P2 flat view, reimplemented from ``isinstance`` checks.

    Kept as an independent reference so "unchanged on known trees" is a measured
    claim rather than an inspection.  It is *not* the implementation -- it is the
    thing the implementation must still agree with.
    """
    from mandol.query.constraints import ConstraintSet as _Set, Not as _Not

    pairs = (
        (AttrCond, AttributeFilter),
        (TimeRange, TimeFilter),
        (GraphHop, GraphExpand),
    )
    out = []
    for node in constraint.walk():
        if isinstance(node, (_Set, _Not)):
            continue
        for leaf_type, operator_type in pairs:
            if isinstance(node, leaf_type):
                out.append(operator_type(node))
                break
    return out


class _NoOperatorLeaf(Constraint):
    """A predicate type this layer has no physical operator for."""

    def evaluate(self, ctx):
        return CandidateSet(ctx.int_ids_for_uids(["l0_a"]), ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 0.5

    def describe(self) -> str:
        return "noop[only_l0_a]"


def test_flat_view_is_unchanged_on_known_trees():
    """D - same count, same types, same order as before P2."""
    trees = {
        "single leaf": AttrCond("memory_level", "L0"),
        "and of two": all_of(GraphHop("hub"), AttrCond("memory_level", "L0")),
        "and with nested or": all_of(
            AttrCond("memory_level", "L0"),
            any_of(AttrCond("content_type", "message"),
                   AttrCond("fact_type", "EVENT")),
        ),
        "not wrapping a leaf": Not(AttrCond("fact_type", "EVENT")),
        "not wrapping an or": Not(any_of(AttrCond("fact_type", "EVENT"),
                                        AttrCond("fact_type", "STATE"))),
        "time and attr": all_of(
            TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)),
            AttrCond("memory_level", "L0"),
        ),
    }
    for name, tree in trees.items():
        actual = operators_for(tree)
        expected = _reference_flat_view(tree)
        assert [type(op).__name__ for op in actual] == [
            type(op).__name__ for op in expected
        ], name
        assert [op.describe() for op in actual] == [
            op.describe() for op in expected
        ], name


def test_flat_view_does_not_carry_structure_or_complement_knowledge():
    """The flat list flattens structure and drops the negation, by design.

    Both facts are asserted so the docstring's warning is enforced: if the flat
    view ever started claiming to represent the tree, these would break.
    """
    nested = all_of(
        AttrCond("memory_level", "L0"),
        any_of(AttrCond("content_type", "message"), AttrCond("fact_type", "EVENT")),
    )
    flat_nested = operators_for(nested)
    flat_plain = operators_for(
        all_of(AttrCond("memory_level", "L0"),
               AttrCond("content_type", "message"),
               AttrCond("fact_type", "EVENT"))
    )
    # indistinguishable: three leaves either way
    assert [op.describe() for op in flat_nested] == [op.describe() for op in flat_plain]

    # Not(X) yields X's operator unchanged -- no complement knowledge
    plain = operators_for(AttrCond("fact_type", "EVENT"))
    negated = operators_for(Not(AttrCond("fact_type", "EVENT")))
    assert [op.describe() for op in negated] == [op.describe() for op in plain]


def test_operator_for_leaf_is_the_single_mapping_and_may_say_no():
    assert isinstance(operator_for_leaf(AttrCond("memory_level", "L0")),
                      AttributeFilter)
    assert isinstance(
        operator_for_leaf(TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1))),
        TimeFilter,
    )
    assert isinstance(operator_for_leaf(GraphHop("hub")), GraphExpand)
    assert operator_for_leaf(_NoOperatorLeaf()) is None

    # the flat view turns "no operator" into an error the caller must handle
    try:
        operators_for(all_of(_NoOperatorLeaf(), AttrCond("memory_level", "L0")))
    except ConstraintEvaluationError as exc:
        assert "no operator defined for" in str(exc)
    else:                                          # pragma: no cover
        raise AssertionError("expected ConstraintEvaluationError")


# ---------------------------------------------------------------------------
# recursive set-phase execution (P3)
# ---------------------------------------------------------------------------
#
# The nested path used to be one black-box step.  These tests pin down what
# replaced it: per-node work, per-level short circuit, one evaluation per node,
# and an honest count of the nodes that stayed opaque.

class _CountingLeaf(Constraint):
    """A custom leaf (no physical operator) that counts its evaluations."""

    def __init__(self, uids, label="counted"):
        self._uids = tuple(uids)
        self._label = label
        self.calls = 0

    def evaluate(self, ctx):
        self.calls += 1
        return CandidateSet(ctx.int_ids_for_uids(self._uids), ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 0.5

    def describe(self):
        return self._label


class _FullLeaf(Constraint):
    """A custom leaf that matches every unit -- used to trigger an OR short circuit."""

    def __init__(self):
        self.calls = 0

    def evaluate(self, ctx):
        self.calls += 1
        return CandidateSet.full(ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 1.0

    def describe(self):
        return "full"


class _CustomComposite(Constraint):
    """A composite whose combination semantics this layer does not know."""

    def __init__(self, *kids):
        self._kids = tuple(kids)

    @property
    def is_composite(self):
        return True

    @property
    def children(self):
        return self._kids

    def evaluate(self, ctx):
        return CandidateSet(ctx.int_ids_for_uids(["hub"]), ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 0.25

    def describe(self):
        return "custom_composite(" + ", ".join(k.describe() for k in self._kids) + ")"


def test_recursive_answers_match_authoritative_evaluation():
    """A - every nested shape answers exactly what Constraint.evaluate answers."""
    ctx = make_ctx()
    ex = Executor(ctx)
    a = AttrCond("memory_level", "L0")
    b = AttrCond("fact_type", "EVENT")
    c = AttrCond("content_type", "message")
    d = TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1))

    cases = {
        "AND(A, OR(B, C))": all_of(a, any_of(b, c)),
        "three levels": all_of(any_of(a, all_of(b, d)), c),
        "AND nesting OR": all_of(any_of(b, c), d),
        "OR nesting AND": any_of(all_of(a, b), d),
        "AND with Not": all_of(Not(b), c),
        "OR with Not": any_of(Not(a), b),
        "Not EXCLUDE root": Not(a),
        "Not KEEP root": Not(a, missing=MissingPolicy.KEEP),
        "Not around composite": Not(any_of(a, b)),
        "Not KEEP around composite": Not(any_of(a, b), missing=MissingPolicy.KEEP),
        "custom leaf inside AND": all_of(_CountingLeaf(["l0_a"]), a),
        "custom composite": _CustomComposite(a, b),
    }
    for name, cond in cases.items():
        got = ex.execute(constraint=cond).candidates
        want = cond.evaluate(ctx)
        # full id sets, not just sizes: equal cardinality with different members
        # is exactly the failure a size comparison would hide
        assert set(got.int_ids) == set(want.int_ids), name
        assert got.universe_size == want.universe_size, name


def test_nested_trace_shows_structure_instead_of_one_black_box():
    """B - AND(A, OR(B, C)) is three leaf steps under two named composites."""
    ctx = make_ctx()
    cond = all_of(
        AttrCond("memory_level", "L0"),
        any_of(AttrCond("fact_type", "EVENT"), AttrCond("content_type", "message")),
    )
    result = Executor(ctx).execute(constraint=cond)
    ops = [step.operator for step in result.trace]

    assert len(result.trace) > 1
    # the old shape is gone
    assert not any(op.startswith("tree(") for op in ops)

    # the leaves were individually observed
    assert any(op == "attr(fact_type=EVENT)" for op in ops)
    assert any(op == "attr(content_type=message)" for op in ops)
    assert any(op == "attr(memory_level=L0)" for op in ops)

    # grouping is visible: exactly one AND and one OR, so the three leaves are not
    # reported as three root-level AND steps
    assert sum(op.startswith("and(") for op in ops) == 1
    assert sum(op.startswith("or(") for op in ops) == 1
    or_index = next(i for i, op in enumerate(ops) if op.startswith("or("))
    assert [ops[or_index - 2], ops[or_index - 1]] == [
        "attr(fact_type=EVENT)", "attr(content_type=message)",
    ]

    # fully expanded: recursed, nothing opaque
    assert result.used_tree_evaluation is True
    assert result.opaque_evaluations == 0


def test_not_trace_is_an_explicit_authoritative_opaque_step():
    """B - Not is not disguised as an ordinary filter."""
    ctx = make_ctx()
    cond = Not(AttrCond("fact_type", "EVENT"))
    result = Executor(ctx).execute(constraint=cond)

    assert len(result.trace) == 1
    step = result.trace[0]
    assert step.operator == f"opaque({cond.describe()})"
    assert step.note and "authoritative Not wrapper" in step.note
    assert result.opaque_evaluations == 1
    assert result.used_tree_evaluation is True


def test_and_short_circuits_inside_the_recursive_path():
    """C - an empty intersection stops the level; the rest is not evaluated."""
    ctx = make_ctx()
    empty = _CountingLeaf([], label="empty")
    expensive = _CountingLeaf(["l0_a"], label="expensive")
    cond = all_of(empty, expensive)          # both unknown cost -> declaration order

    result = Executor(ctx).execute(constraint=cond)

    assert empty.calls == 1
    assert expensive.calls == 0             # never ran
    assert result.candidates.is_empty()
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)
    and_step = next(s for s in result.trace if s.operator.startswith("and("))
    assert "1/2 children evaluated" in and_step.note
    assert "short-circuited" in and_step.note


def test_or_short_circuits_inside_the_recursive_path():
    """C - a full union stops the level; the rest is not evaluated."""
    ctx = make_ctx()
    everything = _FullLeaf()
    expensive = _CountingLeaf(["l0_a"], label="expensive")
    cond = any_of(everything, expensive)

    result = Executor(ctx).execute(constraint=cond)

    assert everything.calls == 1
    assert expensive.calls == 0
    assert result.candidates.is_full()
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)


def test_short_circuit_also_works_inside_a_nested_subtree():
    """C - short circuit is per level, so an inner OR can stop its outer AND."""
    ctx = make_ctx()
    inner_a = _CountingLeaf([], label="inner_a")
    inner_b = _CountingLeaf([], label="inner_b")
    outer = _CountingLeaf(["l0_a"], label="outer")
    cond = all_of(any_of(inner_a, inner_b), outer)

    result = Executor(ctx).execute(constraint=cond)

    assert inner_a.calls == 1 and inner_b.calls == 1
    assert outer.calls == 0                 # outer AND saw an empty child and stopped
    assert result.candidates.is_empty()
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)


def test_executor_orders_by_the_plan_cost_view_not_its_own():
    """D - known ascending, unknown last, ties in declaration order."""
    from mandol.query.planner import order_set_phase_children

    ctx = make_ctx()
    cheap = AttrCond("fact_type", "EVENT")          # cost 1
    cheap2 = AttrCond("content_type", "message")    # cost 2
    expensive = GraphHop("hub")                     # cost 2000
    unknown = _CountingLeaf(["l0_a"], label="unknown")

    ordered = order_set_phase_children((expensive, unknown, cheap, cheap2), ctx)

    # known costs ascending (1, 2, 2000), then everything unknown
    assert [type(c).__name__ for c in ordered] == [
        "AttrCond", "AttrCond", "GraphHop", "_CountingLeaf",
    ]
    assert ordered[0] is cheap
    assert ordered[1] is cheap2
    assert ordered[2] is expensive
    assert ordered[3] is unknown           # unknown cost never wins an early slot

    # equal costs keep declaration order, in both directions
    same_a = AttrCond("memory_level", "L0")         # cost 2
    same_b = AttrCond("content_type", "message")    # cost 2
    assert order_set_phase_children((same_a, same_b), ctx) == (same_a, same_b)
    assert order_set_phase_children((same_b, same_a), ctx) == (same_b, same_a)


def test_recursive_step_order_follows_the_same_cost_view():
    """D - ordering changes work order only, never the answer."""
    ctx = make_ctx()
    graph = GraphHop("hub")
    attr = AttrCond("memory_level", "L0")
    cond = all_of(Not(AttrCond("fact_type", "EVENT")), graph, attr)
    result = Executor(ctx).execute(constraint=cond)

    leaf_ops = [s.operator for s in result.trace
                if s.operator.startswith(("attr(", "graph("))]
    assert leaf_ops[-1].startswith("graph(")        # 2000 sorts after the postings
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)


def test_trace_recording_never_re_evaluates_a_node():
    """E - a node appears in the trace because it ran, not because we ran it again."""
    ctx = make_ctx()
    leaf = _CountingLeaf(["l0_a"], label="once")
    cond = all_of(leaf, AttrCond("memory_level", "L0"))

    result = Executor(ctx).execute(constraint=cond)

    assert leaf.calls == 1                                  # recorded from the result
    assert sum(1 for s in result.trace if s.operator == "opaque(once)") == 1
    assert result.opaque_evaluations == 1


def test_a_root_not_costs_exactly_one_opaque_evaluation():
    """E - the wrapper is authoritative; its child is not counted as a second node."""
    ctx = make_ctx()
    inner = _CountingLeaf(["epi"], label="inner")
    cond = Not(inner)

    result = Executor(ctx).execute(constraint=cond)

    assert inner.calls == 1              # false_region evaluates the child once
    assert result.opaque_evaluations == 1   # one opaque node: the Not itself
    assert len(result.trace) == 1


def test_flat_path_reports_zero_opaque_evaluations():
    """E - the flat fast path is fully expanded by definition."""
    ctx = make_ctx()
    result = Executor(ctx).execute(
        constraint=all_of(GraphHop("hub"), AttrCond("memory_level", "L0"))
    )
    assert result.used_tree_evaluation is False
    assert result.opaque_evaluations == 0
    assert result.as_dict()["opaque_evaluations"] == 0


# ---------------------------------------------------------------------------
# P4: post-filter fetch floor
# ---------------------------------------------------------------------------
#
# ``over_fetch`` comes from the *estimated* selectivity.  When the estimate says
# ``pre_filter`` (so ``over_fetch == 0``) but the measurement routes the query to
# ``POST_FILTER``, the post branch used to fetch exactly ``top_k`` -- and a
# post-filter cannot return eligible units that never entered its pool.

class _RecordingRetriever:
    """Records the exact call the score phase makes; returns no hits."""

    def __init__(self):
        self.calls = []

    def search(self, query, top_k=10, **kwargs):
        self.calls.append(
            {"top_k": top_k, "candidate_uids": kwargs.get("candidate_uids")}
        )
        return []

    @property
    def last(self):
        return self.calls[-1]


def _big_ctx(n_units, rare=3):
    """A synthetic context big enough for a fetch floor to be observable.

    ``fact_type`` splits the universe in half (so a query on it selects rho=0.5
    and routes to post_filter); ``content_type`` marks a handful of units (so a
    query on it selects rho~0.01 and routes to pre_filter).
    """
    units = []
    for i in range(n_units):
        raw = {"fact_type": "EVENT" if i % 2 == 0 else "STATE"}
        if i < rare:
            raw["content_type"] = "rare"
        units.append(MemoryUnit(uid=f"u{i}", raw_data=raw))
    return SemanticMemoryContext.from_units(units)


def _post_plan(constraint, *, top_k=50, over_fetch=0,
               routing=FilterRouting.POST_FILTER):
    return Plan(
        routing=routing,
        constraint=constraint,
        scoring=VectorSearch(semantic_text="q", top_k=top_k),
        top_k=top_k,
        estimated_selectivity=0.5,
        over_fetch=over_fetch,
    )


def test_post_fetch_gets_a_floor():
    """1 - an ordinary post plan fetches at least 4 * top_k."""
    ctx = _big_ctx(300)
    retriever = _RecordingRetriever()
    result = Executor(ctx, retriever).run(
        _post_plan(AttrCond("fact_type", "EVENT"), top_k=50, over_fetch=50)
    )
    assert result.routing is FilterRouting.POST_FILTER
    assert retriever.last["top_k"] == 200
    assert retriever.last["candidate_uids"] is None     # post still filters after


def test_floor_covers_the_measured_reroute_gap():
    """2 - estimated pre_filter, measured post_filter, over_fetch == 0."""
    ctx = _big_ctx(300)
    retriever = _RecordingRetriever()
    result = Executor(ctx, retriever).run(
        _post_plan(AttrCond("fact_type", "EVENT"), top_k=50, over_fetch=0,
                   routing=FilterRouting.PRE_FILTER)
    )
    # the plan said pre_filter, the measurement said post_filter
    assert result.routing is FilterRouting.POST_FILTER
    assert result.routing_changed is True
    # ... and the fetch is no longer degraded to top_k
    assert retriever.last["top_k"] == 200


def test_a_larger_over_fetch_is_not_squeezed_down():
    """3 - the floor must never reduce an estimate-driven over-fetch."""
    ctx = _big_ctx(1000)
    retriever = _RecordingRetriever()
    Executor(ctx, retriever).run(
        _post_plan(AttrCond("fact_type", "EVENT"), top_k=50, over_fetch=500)
    )
    assert retriever.last["top_k"] == 500


def test_fetch_never_exceeds_the_universe():
    """4 - a small tower is not asked for more units than it has."""
    ctx = _big_ctx(120)
    retriever = _RecordingRetriever()
    Executor(ctx, retriever).run(
        _post_plan(AttrCond("fact_type", "EVENT"), top_k=50, over_fetch=0)
    )
    assert ctx.total_units == 120
    assert retriever.last["top_k"] == 120


def test_floor_scales_with_top_k():
    """5 - the floor is relative, not a literal 200."""
    assert POST_FETCH_FLOOR_MULTIPLIER == 4
    assert post_fetch_depth(10, 0, 1000) == 40
    assert post_fetch_depth(50, 0, 1000) == 200
    assert post_fetch_depth(50, 500, 1000) == 500
    assert post_fetch_depth(50, 0, 120) == 120
    assert post_fetch_depth(50, 0, 0) == 0              # degenerate universe

    ctx = _big_ctx(1000)
    retriever = _RecordingRetriever()
    Executor(ctx, retriever).run(
        _post_plan(AttrCond("fact_type", "EVENT"), top_k=10, over_fetch=0)
    )
    assert retriever.last["top_k"] == 40


def test_other_routing_paths_are_untouched():
    """6 - scoped, legacy and SKIP keep their exact call parameters."""
    ctx = _big_ctx(300)

    # pre_filter -> scoped: the scope is pushed down and the depth stays top_k
    retriever = _RecordingRetriever()
    result = Executor(ctx, retriever).run(
        _post_plan(AttrCond("content_type", "rare"), top_k=50, over_fetch=0,
                   routing=FilterRouting.PRE_FILTER)
    )
    assert result.routing is FilterRouting.PRE_FILTER
    assert retriever.last["top_k"] == 50
    assert retriever.last["candidate_uids"] == ["u0", "u1", "u2"]

    # legacy (no constraint) -> unscoped, depth stays top_k
    retriever = _RecordingRetriever()
    Executor(ctx, retriever).execute(constraint=None, semantic_text="q", top_k=50)
    assert retriever.last["top_k"] == 50
    assert retriever.last["candidate_uids"] is None

    # empty candidates -> SKIP, the retriever is never called
    retriever = _RecordingRetriever()
    result = Executor(ctx, retriever).execute(
        constraint=AttrCond("content_type", "nothing"), semantic_text="q", top_k=50
    )
    assert result.candidates.is_empty()
    assert retriever.calls == []


def test_floor_does_not_touch_candidates_or_measured_routing():
    """7 - the floor changes only how deep the score phase asks."""
    ctx = _big_ctx(300)
    cond = AttrCond("fact_type", "EVENT")
    retriever = _RecordingRetriever()
    result = Executor(ctx, retriever).run(_post_plan(cond, top_k=50, over_fetch=0))

    # the set phase is not a fetch-depth decision
    assert set(result.candidates.int_ids) == set(cond.evaluate(ctx).int_ids)
    # measured routing is recomputed from the candidate set, so it cannot move
    assert result.routing is FilterRouting.POST_FILTER
    # and the post step still reports the same shape: one score step
    score_steps = [s for s in result.trace if s.phase == "score"]
    assert len(score_steps) == 1
    assert score_steps[0].note == "post-filtered"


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
