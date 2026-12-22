#!/usr/bin/env python3
"""Tests for :mod:`mandol.query` — the predicate layer.

Runs under pytest or standalone:

    python tests/test_query_layer.py

Only ``numpy`` is required (a Mandol dependency); no faiss, rustworkx, torch or
model downloads. This is the whole point of the ``ConstraintContext`` protocol:
the logic is verifiable before the runtime exists.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from mandol.query import (  # noqa: E402
    AttrCond,
    CandidateSet,
    Constraint,
    ConstraintEvaluationError,
    ConstraintSet,
    GraphHop,
    InMemoryConstraintContext,
    LogicalOp,
    MemoryQuery,
    MissingPolicy,
    Not,
    TimeAxis,
    TimeRange,
    all_of,
    any_of,
)


# ---------------------------------------------------------------------------
# fixture: a tiny but structurally realistic memory
# ---------------------------------------------------------------------------
#
#   uid          tower-ish     entity_type   fact_type   event       record
#   l0_a         hierarchical  -             -           2023-05-08  2026-07-31
#   l0_b         hierarchical  -             -           2023-08-14  2026-07-31
#   epi_a        episodic      -             EVENT       2023-05-08  2026-07-31
#   epi_b        episodic      -             STATE       2023-06-01  (none)
#   ent_person   entity        PERSON        -           (none)      2026-07-31
#   ent_object   entity        OBJECT        -           (none)      (none)
#
#  "node_type" is indexed for the entity tower only; l0_* has no entity_type at
#  all, which is exactly the "attribute not applicable" case MissingPolicy exists
#  for.

UIDS = ["l0_a", "l0_b", "epi_a", "epi_b", "ent_person", "ent_object"]

EVENT = {
    "l0_a": datetime(2023, 5, 8),
    "l0_b": datetime(2023, 8, 14),
    "epi_a": datetime(2023, 5, 8),
    "epi_b": datetime(2023, 6, 1),
}
RECORD = {
    "l0_a": datetime(2026, 7, 31),
    "l0_b": datetime(2026, 7, 31),
    "epi_a": datetime(2026, 7, 31),
    "ent_person": datetime(2026, 7, 31),
}

# graph: ent_person --related--> ent_object ; ent_person --other--> epi_a
EDGES = {
    "ent_person": [("related", "ent_object"), ("other", "epi_a")],
    "ent_object": [],
    "epi_a": [],
}


def neighbor_fn(seed, rel_types, hops, direction, max_neighbors_per_hop=200):
    """1-hop walker over EDGES; ``rel_types`` filters edge labels."""
    out, frontier = set(), {seed}
    for _ in range(hops):
        nxt = set()
        for node in frontier:
            for label, target in EDGES.get(node, []):
                if rel_types is not None and label not in rel_types:
                    continue
                nxt.add(target)
        out |= nxt
        frontier = nxt
    return sorted(out)


def make_ctx(*, with_graph=True, entity_type_indexed=True, node_type_indexed=True):
    attrs = {}
    if entity_type_indexed:
        attrs["entity_type"] = {"ent_person": "PERSON", "ent_object": "OBJECT"}
    if node_type_indexed:
        attrs["node_type"] = {
            "ent_person": "entity_hub",
            "ent_object": "entity_hub",
            "epi_a": "evidence_mention",
        }
    attrs["fact_type"] = {"epi_a": "EVENT", "epi_b": "STATE"}
    return InMemoryConstraintContext(
        uids=UIDS,
        attributes=attrs,
        event_times=EVENT,
        record_times=RECORD,
        neighbor_fn=neighbor_fn if with_graph else None,
    )


# ---------------------------------------------------------------------------
# CandidateSet: invariants and algebra
# ---------------------------------------------------------------------------

def test_candidate_set_canonicalises_input():
    cs = CandidateSet(np.array([3, 1, 3, 2]), 5)
    assert cs.int_ids.tolist() == [1, 2, 3]
    assert cs.size == 3
    assert cs.selectivity == 3 / 5


def test_candidate_set_rejects_out_of_universe_ids():
    try:
        CandidateSet([0, 9], 5)
    except ValueError as exc:
        assert "outside universe" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_candidate_set_rejects_negative_ids():
    try:
        CandidateSet([-1, 0], 5)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_full_and_empty_are_identities():
    full = CandidateSet.full(4)
    empty = CandidateSet.empty(4)
    s = CandidateSet([1, 2], 4)

    assert s.intersect(full) == s
    assert full.intersect(s) == s
    assert s.union(empty) == s
    assert empty.union(s) == s
    assert s.intersect(empty) == empty
    assert s.union(full) == full
    assert full.complement() == empty
    assert empty.complement() == full


def test_set_algebra_matches_python_sets():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = set(rng.choice(30, size=int(rng.integers(0, 20)), replace=False).tolist())
        b = set(rng.choice(30, size=int(rng.integers(0, 20)), replace=False).tolist())
        ca = CandidateSet(sorted(a), 30)
        cb = CandidateSet(sorted(b), 30)
        assert set(ca.intersect(cb).int_ids.tolist()) == (a & b)
        assert set(ca.union(cb).int_ids.tolist()) == (a | b)
        assert set(ca.complement().int_ids.tolist()) == set(range(30)) - a
        assert set(ca.difference(cb).int_ids.tolist()) == (a - b)


def test_mixing_universes_is_rejected():
    try:
        CandidateSet([0], 5).intersect(CandidateSet([0], 6))
    except ValueError as exc:
        assert "different universes" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_contains():
    cs = CandidateSet([2, 4], 10)
    assert cs.contains(2) and cs.contains(4)
    assert not cs.contains(3) and not cs.contains(-1)


# ---------------------------------------------------------------------------
# AttrCond
# ---------------------------------------------------------------------------

def test_attr_eq_matches_only_units_carrying_the_value():
    ctx = make_ctx()
    cs = AttrCond("entity_type", "PERSON").evaluate(ctx)
    assert cs.to_uids(ctx) == ["ent_person"]


def test_attr_in_is_the_union_of_values():
    ctx = make_ctx()
    cs = AttrCond("entity_type", ["PERSON", "OBJECT"], op="in").evaluate(ctx)
    assert sorted(cs.to_uids(ctx)) == ["ent_object", "ent_person"]


def test_attr_exclude_missing_drops_units_without_the_attribute():
    """Default policy: closed world — l0_* has no entity_type, so it is excluded."""
    ctx = make_ctx()
    cs = AttrCond("entity_type", "PERSON", missing=MissingPolicy.EXCLUDE).evaluate(ctx)
    assert cs.to_uids(ctx) == ["ent_person"]


def test_attr_keep_missing_retains_units_that_lack_the_attribute():
    """Open world: 'entity_type = PERSON, or this unit has no entity_type at all'."""
    ctx = make_ctx()
    cs = AttrCond("entity_type", "PERSON", missing=MissingPolicy.KEEP).evaluate(ctx)
    got = sorted(cs.to_uids(ctx))
    # ent_person matches by value; l0_a/l0_b/epi_a/epi_b/ent_object have no
    # entity_type entry -> kept. ent_object has entity_type=OBJECT -> excluded.
    assert got == ["ent_person", "epi_a", "epi_b", "l0_a", "l0_b"]


def test_attr_unindexed_attribute_exclude_matches_nothing():
    ctx = make_ctx(entity_type_indexed=False)
    cs = AttrCond("entity_type", "PERSON").evaluate(ctx)
    assert cs.is_empty()


def test_attr_unindexed_attribute_keep_matches_everything():
    ctx = make_ctx(entity_type_indexed=False)
    cs = AttrCond("entity_type", "PERSON", missing=MissingPolicy.KEEP).evaluate(ctx)
    assert cs.is_full()


def test_attr_rejects_unsupported_operator():
    for bad in ("ne", "gt", "contain"):
        try:
            AttrCond("entity_type", "PERSON", op=bad)
        except ValueError as exc:
            assert "must be 'eq' or 'in'" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for op={bad}")


def test_attr_in_rejects_scalar_and_empty():
    try:
        AttrCond("entity_type", "PERSON", op="in")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for scalar with op='in'")
    try:
        AttrCond("entity_type", [], op="in")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty in-list")


# ---------------------------------------------------------------------------
# TimeRange
# ---------------------------------------------------------------------------

def test_time_range_event_axis():
    ctx = make_ctx()
    cs = TimeRange(TimeAxis.EVENT, start=datetime(2023, 6, 1)).evaluate(ctx)
    assert sorted(cs.to_uids(ctx)) == ["epi_b", "l0_b"]


def test_time_range_is_half_open():
    ctx = make_ctx()
    # [2023-05-08, 2023-06-01) must include the 05-08 units but exclude epi_b
    cs = TimeRange(TimeAxis.EVENT, start=datetime(2023, 5, 8),
                   end=datetime(2023, 6, 1)).evaluate(ctx)
    assert sorted(cs.to_uids(ctx)) == ["epi_a", "l0_a"]


def test_time_range_axes_are_independent():
    """Record axis only exists for 4 of 6 units in the fixture."""
    ctx = make_ctx()
    rec = TimeRange(TimeAxis.RECORD, start=datetime(2026, 1, 1)).evaluate(ctx)
    assert sorted(rec.to_uids(ctx)) == ["ent_person", "epi_a", "l0_a", "l0_b"]

    evt = TimeRange(TimeAxis.EVENT, start=datetime(2026, 1, 1)).evaluate(ctx)
    assert evt.is_empty()  # nothing happened in 2026 in this fixture


def test_time_range_exclude_missing_drops_units_without_a_stamp():
    ctx = make_ctx()
    cs = TimeRange(TimeAxis.RECORD, start=datetime(2026, 1, 1),
                   missing=MissingPolicy.EXCLUDE).evaluate(ctx)
    assert "ent_object" not in cs.to_uids(ctx)

    cs_keep = TimeRange(TimeAxis.RECORD, start=datetime(2026, 1, 1),
                        missing=MissingPolicy.KEEP).evaluate(ctx)
    assert "ent_object" in cs_keep.to_uids(ctx)


def test_time_range_requires_an_axis_and_a_bound():
    try:
        TimeRange(TimeAxis.EVENT)
    except ValueError as exc:
        assert "at least one of start/end" in str(exc)
    else:
        raise AssertionError("expected ValueError")
    try:
        TimeRange("event", start=datetime(2023, 1, 1))  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-TimeAxis")


def test_time_range_rejects_reversed_bounds():
    try:
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 6, 1), end=datetime(2023, 5, 1))
    except ValueError as exc:
        assert "must be before" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_time_range_unindexed_axis_follows_policy():
    ctx = InMemoryConstraintContext(uids=UIDS)  # no times at all
    assert TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)).evaluate(ctx).is_empty()
    assert TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1),
                     missing=MissingPolicy.KEEP).evaluate(ctx).is_full()


# ---------------------------------------------------------------------------
# GraphHop
# ---------------------------------------------------------------------------

def test_graph_hop_one_hop():
    ctx = make_ctx()
    cs = GraphHop("ent_person").evaluate(ctx)
    assert sorted(cs.to_uids(ctx)) == ["ent_object", "epi_a"]


def test_graph_hop_filters_by_relation_type():
    ctx = make_ctx()
    cs = GraphHop("ent_person", rel_types=frozenset({"related"})).evaluate(ctx)
    assert cs.to_uids(ctx) == ["ent_object"]


def test_graph_hop_is_a_candidate_set_not_a_score():
    """The predicate must not invent relevance scores — it only narrows."""
    ctx = make_ctx()
    cs = GraphHop("ent_person").evaluate(ctx)
    assert isinstance(cs, CandidateSet)
    assert cs.int_ids.dtype == np.int64


def test_graph_hop_without_graph_raises_instead_of_returning_empty():
    """Missing capability must be loud: an empty set would look like 'no neighbours'."""
    ctx = make_ctx(with_graph=False)
    try:
        GraphHop("ent_person").evaluate(ctx)
    except ConstraintEvaluationError as exc:
        assert "no graph" in str(exc)
    else:
        raise AssertionError("expected ConstraintEvaluationError")


def test_graph_hop_validation():
    for kwargs in ({"seed_uid": ""}, {"seed_uid": "x", "hops": 0},
                   {"seed_uid": "x", "direction": "sideways"}):
        try:
            GraphHop(**kwargs)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


# ---------------------------------------------------------------------------
# ConstraintSet / Not: nesting, short circuit, selectivity
# ---------------------------------------------------------------------------

def test_and_is_intersection():
    ctx = make_ctx()
    cond = all_of(
        AttrCond("entity_type", "PERSON"),
        TimeRange(TimeAxis.RECORD, start=datetime(2026, 1, 1)),
    )
    assert cond.evaluate(ctx).to_uids(ctx) == ["ent_person"]


def test_or_is_union():
    ctx = make_ctx()
    cond = any_of(
        AttrCond("fact_type", "EVENT"),
        AttrCond("entity_type", "OBJECT"),
    )
    assert sorted(cond.evaluate(ctx).to_uids(ctx)) == ["ent_object", "epi_a"]


def test_not_is_closed_world_by_default():
    """Negation only matches units whose value is *known* and different.

    ``entity_type`` is indexed for ent_person/ent_object only, so the four
    remaining units are UNKNOWN, not "not PERSON".  A plain set complement would
    wrongly report 5 matches instead of 1 -- that is the inflation this policy
    prevents.
    """
    ctx = make_ctx()
    cond = Not(AttrCond("entity_type", "PERSON"))
    assert cond.evaluate(ctx).to_uids(ctx) == ["ent_object"]


def test_not_keep_missing_is_the_plain_complement():
    ctx = make_ctx()
    cond = Not(AttrCond("entity_type", "PERSON"), missing=MissingPolicy.KEEP)
    got = sorted(cond.evaluate(ctx).to_uids(ctx))
    assert "ent_person" not in got
    assert len(got) == len(UIDS) - 1


def test_nested_boolean_structure():
    """AND(OR(a, b), NOT(c)) — the shape the requirement actually needs."""
    ctx = make_ctx()
    cond = all_of(
        any_of(AttrCond("fact_type", "EVENT"), AttrCond("entity_type", "OBJECT")),
        Not(AttrCond("node_type", "entity_hub")),
    )
    # OR gives {epi_a, ent_object}; NOT(entity_hub) removes ent_object AND
    # ent_person; epi_a has node_type=evidence_mention so it survives.
    assert cond.evaluate(ctx).to_uids(ctx) == ["epi_a"]


def test_and_short_circuits_on_empty():
    ctx = make_ctx()

    class Exploding(Constraint):
        called = False

        def evaluate(self, ctx):  # noqa: ARG002
            Exploding.called = True
            return CandidateSet.empty(len(UIDS))

        def estimate_selectivity(self, ctx):  # noqa: ARG002
            return 0.0

        def describe(self):
            return "exploding()"

    cond = all_of(Exploding(), AttrCond("entity_type", "PERSON"))
    assert cond.evaluate(ctx).is_empty()
    assert Exploding.called


def test_or_short_circuits_on_full():
    ctx = make_ctx()

    class Full(Constraint):
        def evaluate(self, ctx):
            return CandidateSet.full(len(UIDS))

        def estimate_selectivity(self, ctx):
            return 1.0

        def describe(self):
            return "full()"

    cond = any_of(Full(), AttrCond("entity_type", "PERSON"))
    assert cond.evaluate(ctx).is_full()


def test_same_operator_nesting_is_flattened():
    cond = all_of(
        AttrCond("a", 1),
        all_of(AttrCond("b", 2), AttrCond("c", 3)),
    )
    assert isinstance(cond, ConstraintSet)
    assert cond.op is LogicalOp.AND
    assert len(cond.children) == 3


def test_single_child_collapses():
    leaf = AttrCond("entity_type", "PERSON")
    assert all_of(leaf) is leaf
    assert any_of(leaf) is leaf


def test_constraint_set_needs_two_children():
    try:
        ConstraintSet(LogicalOp.AND, (AttrCond("a", 1),))
    except ValueError as exc:
        assert "at least 2 children" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_selectivity_and_assumes_independence():
    ctx = make_ctx()
    a = AttrCond("entity_type", "PERSON")     # 1/6
    b = AttrCond("fact_type", "EVENT")        # 1/6
    assert abs(a.estimate_selectivity(ctx) - 1 / 6) < 1e-9
    both = all_of(a, b)
    assert abs(both.estimate_selectivity(ctx) - (1 / 6) * (1 / 6)) < 1e-9

    either = any_of(a, b)
    assert abs(either.estimate_selectivity(ctx) - (1 - (5 / 6) * (5 / 6))) < 1e-9


def test_graph_hop_selectivity_is_conservative():
    ctx = make_ctx()
    # can't know cardinality without traversing -> planner must schedule it last
    assert GraphHop("ent_person").estimate_selectivity(ctx) == 1.0


def test_not_selectivity_is_conservative_and_never_evaluates():
    """P3 replaced the evaluated estimate with a conservative one.

    This assertion previously expected ``1/6`` for the closed-world case, because
    the estimate used to be computed by *running* the negation.  Estimation is
    advisory and must not execute the query, so:
    EXCLUDE -> 1.0 (unsupportable, so assume nothing is filtered);
    KEEP    -> the child's own complement estimate, which is derivable.
    """
    ctx = make_ctx()
    a = AttrCond("entity_type", "PERSON")
    # closed world: the definitely-false region needs the child's unknowns and
    # combination semantics, so no number can be justified -> conservative 1.0
    assert Not(a).estimate_selectivity(ctx) == 1.0
    # open world: negation is the plain complement, derivable from the child
    assert abs(Not(a, missing=MissingPolicy.KEEP).estimate_selectivity(ctx)
               - (1 - 1 / 6)) < 1e-9


def test_describe_is_stable_and_readable():
    cond = all_of(
        AttrCond("entity_type", "PERSON"),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 6, 1)),
        GraphHop("ent_person"),
        Not(AttrCond("fact_type", "STATE")),
    )
    text = cond.describe()
    for token in ("entity_type=PERSON", "time[event in", "graph[hop(ent_person", "not("):
        assert token in text, (token, text)


def test_walk_and_leaves():
    cond = all_of(
        AttrCond("a", 1),
        Not(AttrCond("b", 2)),
    )
    nodes = list(cond.walk())
    assert len(nodes) == 4  # AND, AttrCond(a), Not, AttrCond(b)
    leaves = cond.leaves()
    assert len(leaves) == 2
    assert all(not isinstance(x, (ConstraintSet, Not)) for x in leaves)


# ---------------------------------------------------------------------------
# composite traversal protocol
# ---------------------------------------------------------------------------
#
# Traversal and classification must go through the protocol (``is_composite`` /
# ``children``) rather than through ``isinstance`` checks in the base class.
# These three helpers are only defined in tests, which is the point: nothing in
# ``constraints.py`` knows they exist.

class _MinimalLeaf(Constraint):
    """Smallest legal leaf: implements the three abstract members and nothing else."""

    def __init__(self, label: str) -> None:
        self.label = label

    def evaluate(self, ctx):
        return CandidateSet.empty(ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 0.0

    def describe(self) -> str:
        return f"minimal[{self.label}]"


class _FakeComposite(Constraint):
    """A composite node the base class has never heard of.

    It exists to prove the protocol is genuinely open: declaring
    ``is_composite`` / ``children`` is enough to be traversed and classified
    correctly, with no edit to ``Constraint.walk`` or ``Constraint.leaves``.
    """

    def __init__(self, *kids: Constraint) -> None:
        self._kids = tuple(kids)

    @property
    def is_composite(self) -> bool:
        return True

    @property
    def children(self):
        return self._kids

    def evaluate(self, ctx):
        return CandidateSet.full(ctx.total_units)

    def estimate_selectivity(self, ctx):
        return 1.0

    def describe(self) -> str:
        return "fake(" + ", ".join(k.describe() for k in self._kids) + ")"


def test_leaf_protocol_defaults_without_declaring_anything():
    """A - the defaults must describe a leaf, so leaf types declare nothing."""
    ctx = make_ctx()
    leaf = _MinimalLeaf("x")

    assert leaf.is_composite is False
    assert leaf.children == ()

    walked = list(leaf.walk())
    assert len(walked) == 1
    assert walked[0] is leaf

    leaves = leaf.leaves()
    assert len(leaves) == 1
    assert leaves[0] is leaf
    # and it is still a usable constraint, not just a traversal stub
    assert leaf.evaluate(ctx).is_empty()


def test_new_composite_node_needs_no_base_class_change():
    """B - the protocol is open: a test-only composite classifies correctly."""
    a, b, c = (AttrCond("k", v) for v in ("a", "b", "c"))
    inner = all_of(b, c)                      # a real ConstraintSet subtree
    root = _FakeComposite(a, inner)

    assert root.is_composite is True
    assert len(root.children) == 2

    # pre-order: parent, then the first subtree in full, then the second
    order = list(root.walk())
    assert len(order) == 5
    assert order[0] is root
    assert order[1] is a
    assert order[2] is inner
    assert order[3] is b
    assert order[4] is c

    # the fake composite is not a leaf; the three real predicates are, in order
    leaves = root.leaves()
    assert len(leaves) == 3
    assert leaves[0] is a
    assert leaves[1] is b
    assert leaves[2] is c
    assert all(not leaf.is_composite for leaf in leaves)


def test_existing_traversal_behaviour_is_unchanged():
    """C - the shapes already in use keep their exact walk/leaves order."""
    # 1) a bare Not: not a leaf itself, its child is
    inner = AttrCond("fact_type", "STATE")
    negated = Not(inner)
    assert negated.is_composite is True
    assert negated.children == (inner,)
    assert [n is negated for n in negated.walk()] == [True, False]
    assert list(negated.walk())[1] is inner
    assert negated.leaves() == [inner]

    # 2) AND(A, OR(B, C)): grandchildren reachable, leaf order preserved
    a, b, c = (AttrCond("k", v) for v in ("a", "b", "c"))
    nested = all_of(a, any_of(b, c))
    assert [type(n).__name__ for n in nested.walk()] == [
        "ConstraintSet", "AttrCond", "ConstraintSet", "AttrCond", "AttrCond",
    ]
    assert nested.leaves() == [a, b, c]

    # 3) same-operator flattening still produces one flat node with N children
    flat = all_of(a, all_of(b, c))
    assert isinstance(flat, ConstraintSet)
    assert len(flat.children) == 3
    assert flat.is_composite is True
    assert len(list(flat.walk())) == 4        # set + 3 leaves
    assert flat.leaves() == [a, b, c]



def test_operator_sugar():
    ctx = make_ctx()
    cond = AttrCond("entity_type", "PERSON") & TimeRange(
        TimeAxis.RECORD, start=datetime(2026, 1, 1))
    assert isinstance(cond, ConstraintSet)
    assert cond.evaluate(ctx).to_uids(ctx) == ["ent_person"]

    assert isinstance(~AttrCond("a", 1), Not)


# ---------------------------------------------------------------------------
# MemoryQuery
# ---------------------------------------------------------------------------

def test_memory_query_accepts_a_bare_leaf_constraint():
    # a single leaf is *not* wrapped: a one-child ConstraintSet is illegal
    q = MemoryQuery("who did we meet?", constraints=AttrCond("entity_type", "PERSON"))
    assert isinstance(q.constraints, Constraint)
    assert not isinstance(q.constraints, ConstraintSet)
    assert q.has_constraints
    assert len(list(q.iter_constraints())) == 1
    assert q.semantic_text == "who did we meet?"
    assert len(q.leaf_constraints()) == 1


def test_memory_query_without_constraints_is_the_legacy_path():
    q = MemoryQuery("who did we meet?")
    assert not q.has_constraints
    assert q.leaf_constraints() == []
    assert "(no structural constraint)" in q.describe()


def test_memory_query_validation():
    for kwargs in ({"semantic_text": "   "}, {"semantic_text": "x", "top_k": 0}):
        try:
            MemoryQuery(**kwargs)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")

    try:
        MemoryQuery("x", constraints="not-a-constraint")  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError")


def test_memory_query_is_immutable():
    q = MemoryQuery("x")
    try:
        q.top_k = 5  # type: ignore[misc]
    except Exception:
        pass
    else:
        raise AssertionError("MemoryQuery should be frozen")


def test_memory_query_leaf_count_drives_planning():
    q = MemoryQuery(
        "who?",
        constraints=all_of(
            AttrCond("entity_type", "PERSON"),
            TimeRange(TimeAxis.EVENT, start=datetime(2023, 1, 1)),
            Not(AttrCond("fact_type", "STATE")),
        ),
    )
    assert len(q.leaf_constraints()) == 3


def test_memory_query_end_to_end():
    """The requirement's canonical query, expressed as one object.

    "memories that happened after 2023-05-01, are graph neighbours of ent_person
     through the `other` relation, and are typed EVENT" -> exactly epi_a.
    """
    ctx = make_ctx()
    q = MemoryQuery(
        "the architecture change we discussed",
        constraints=all_of(
            TimeRange(TimeAxis.EVENT, start=datetime(2023, 5, 1)),
            GraphHop("ent_person", rel_types=frozenset({"other"})),
            AttrCond("fact_type", "EVENT"),
        ),
        top_k=5,
    )
    assert q.has_constraints
    survivors = q.constraints.evaluate(ctx)
    assert set(survivors.to_uids(ctx)) == {"epi_a"}
    assert q.as_dict()["leaf_constraint_count"] == 3


# ---------------------------------------------------------------------------
# standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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
