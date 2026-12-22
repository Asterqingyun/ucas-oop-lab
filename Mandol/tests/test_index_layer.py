"""Tests for the P2 index layer: AttributeIndex / TimeIndex / SemanticMemoryContext.

Standalone runner (no pytest in this environment)::

    python tests/test_index_layer.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.query import (  # noqa: E402
    AttrCond,
    AttributeIndex,
    CandidateSet,
    GraphHop,
    MissingPolicy,
    Not,
    SemanticMemoryContext,
    TimeAxis,
    TimeIndex,
    TimeRange,
    all_of,
    structural_neighbor_fn,
)
from mandol.query.attr_index import AttributeIndex as _AI  # noqa: E402
from mandol.query.context import ConstraintEvaluationError  # noqa: E402
from mandol.query.time_index import AxisResolution  # noqa: E402


# ---------------------------------------------------------------------------
# AttributeIndex
# ---------------------------------------------------------------------------

UID_TO_INT = {"a": 0, "b": 1, "c": 2, "d": 3}


def make_attr_index() -> AttributeIndex:
    return AttributeIndex.build(
        [
            ("a", {"entity_type": "PERSON", "node_type": "entity_hub"}),
            ("b", {"entity_type": "PERSON", "node_type": "evidence_mention"}),
            ("c", {"entity_type": "OBJECT", "node_type": "evidence_mention"}),
            ("d", {"fact_type": "EVENT"}),
        ],
        UID_TO_INT,
    )


def test_attr_match_and_known():
    idx = make_attr_index()
    assert list(idx.match_ids("entity_type", "PERSON")) == [0, 1]
    assert list(idx.match_ids("entity_type", "OBJECT")) == [2]
    # 'd' has no entity_type -> absent from known, and absent from any posting
    assert list(idx.known_ids("entity_type")) == [0, 1, 2]


def test_attr_absent_value_is_empty_not_none():
    """The distinction the MissingPolicy machinery depends on."""
    idx = make_attr_index()
    got = idx.match_ids("entity_type", "NOT_A_VALUE")
    assert got is not None
    assert got.size == 0


def test_attr_unindexed_attribute_returns_none():
    idx = make_attr_index()
    assert idx.match_ids("nope", "x") is None
    assert idx.known_ids("nope") is None
    assert idx.is_indexed("nope") is False


def test_attr_unhashable_value_is_rejected_at_build_time():
    try:
        AttributeIndex.build([("a", {"tags": ["x", "y"]})], UID_TO_INT)
    except TypeError as exc:
        assert "unhashable" in str(exc)
    else:
        raise AssertionError("expected TypeError for a list-valued attribute")


def test_attr_unhashable_probe_returns_empty():
    idx = make_attr_index()
    got = idx.match_ids("entity_type", ["PERSON"])
    assert got is not None and got.size == 0


def test_attr_drops_uids_missing_from_the_int_id_space():
    idx = AttributeIndex.build(
        [("a", {"k": "v"}), ("ghost", {"k": "v"})], {"a": 0}
    )
    assert list(idx.match_ids("k", "v")) == [0]
    assert list(idx.known_ids("k")) == [0]


def test_attr_histogram_values_cardinality():
    idx = make_attr_index()
    assert idx.histogram("entity_type") == {"PERSON": 2, "OBJECT": 1}
    assert idx.values("entity_type")[0] == "PERSON"      # most frequent first
    assert idx.cardinality("entity_type") == 2
    assert idx.attributes() == ["entity_type", "fact_type", "node_type"]


def test_attr_inherit_expands_hub_level_attribute_through_graph():
    """F23: ``entity_type`` lives on the hub and is inherited by its mentions.

    Indexing it on hubs only and expanding once gives exactly the same postings
    as indexing every mention, without storing the value 680 times.
    """
    mentions = {
        "PERSON": ["person_hub", "m1", "m2"],
        "OBJECT": ["object_hub", "m3"],
    }
    idx = AttributeIndex.build(
        [("person_hub", {"entity_type": "PERSON"}),
         ("object_hub", {"entity_type": "OBJECT"})],
        {"person_hub": 0, "m1": 1, "m2": 2, "object_hub": 3, "m3": 4},
    )
    expanded = idx.inherit(
        "entity_type_of_mention",
        "entity_type",
        lambda value: mentions[value],
        {"person_hub": 0, "m1": 1, "m2": 2, "object_hub": 3, "m3": 4},
    )
    assert list(expanded.match_ids("entity_type_of_mention", "PERSON")) == [0, 1, 2]
    assert list(expanded.match_ids("entity_type_of_mention", "OBJECT")) == [3, 4]
    assert expanded.inherited_from["entity_type_of_mention"] == "entity_type"
    # the source attribute is untouched
    assert list(idx.match_ids("entity_type", "PERSON")) == [0]


def test_attr_inherit_requires_an_indexed_source():
    idx = make_attr_index()
    try:
        idx.inherit("x", "not_indexed", lambda v: [], UID_TO_INT)
    except KeyError:
        return
    raise AssertionError("expected KeyError")


# ---------------------------------------------------------------------------
# TimeIndex
# ---------------------------------------------------------------------------

TIMES = {
    "a": datetime(2023, 5, 8),
    "b": datetime(2023, 6, 1),
    "c": datetime(2023, 8, 14),
}


def test_time_range_is_half_open_on_both_ends():
    idx = TimeIndex.build(event_times=TIMES, uid_to_int_id=UID_TO_INT)
    # start inclusive
    assert list(idx.range_ids(TimeAxis.EVENT, datetime(2023, 5, 8))) == [0, 1, 2]
    # end exclusive: b is exactly at the end bound and must be excluded
    assert list(idx.range_ids(TimeAxis.EVENT, None, datetime(2023, 6, 1))) == [0]
    # a fully enclosed window
    assert list(idx.range_ids(TimeAxis.EVENT, datetime(2023, 5, 9),
                              datetime(2023, 8, 14))) == [1]
    # empty window
    assert idx.range_ids(TimeAxis.EVENT, datetime(2023, 9, 1)).size == 0


def test_time_known_ids_and_unregistered_axis():
    idx = TimeIndex.build(event_times=TIMES, uid_to_int_id=UID_TO_INT)
    assert list(idx.known_ids(TimeAxis.EVENT)) == [0, 1, 2]
    # both axes are registered by default, so the record axis is "present but
    # empty" rather than "absent" -- that is what keeps MissingPolicy.KEEP from
    # turning a TimeRange into "match everything"
    assert idx.known_ids(TimeAxis.RECORD) is not None
    assert idx.known_ids(TimeAxis.RECORD).size == 0
    assert idx.range_ids(TimeAxis.RECORD).size == 0


def test_time_explicitly_unregistered_axis_returns_none():
    idx = TimeIndex.build(
        event_times=TIMES, uid_to_int_id=UID_TO_INT, axes=[TimeAxis.EVENT]
    )
    assert idx.range_ids(TimeAxis.RECORD) is None
    assert idx.known_ids(TimeAxis.RECORD) is None


def test_time_resolution_reports_bucketing():
    """F28: stamps are shared, so a range predicate selects a bucket."""
    # three units, one shared date -> 2 distinct stamps
    shared = {
        "a": datetime(2023, 5, 8),
        "b": datetime(2023, 5, 8),
        "c": datetime(2023, 6, 1),
    }
    idx = TimeIndex.build(event_times=shared, uid_to_int_id=UID_TO_INT)
    res = idx.resolution(TimeAxis.EVENT)
    assert isinstance(res, AxisResolution)
    assert res.units == 3
    assert res.distinct == 2
    assert abs(res.compression - 1.5) < 1e-9
    assert res.is_degenerate is False
    assert res.as_dict()["distinct"] == 2


def test_time_single_stamp_is_degenerate():
    one = {"a": datetime(2023, 5, 8), "b": datetime(2023, 5, 8)}
    idx = TimeIndex.build(event_times=one, uid_to_int_id=UID_TO_INT)
    assert idx.resolution(TimeAxis.EVENT).is_degenerate is True


def test_time_known_ids_are_derived_once_at_build_time():
    """The whole-axis answer cannot change, so it must not be recomputed.

    ``known_ids`` is called by every capability probe and ``resolution`` by every
    plan explain; both used to run ``np.unique`` over the full axis per call.
    Identity (not equality) is the assertion: a fresh array means it recomputed.
    """
    idx = TimeIndex.build(event_times=TIMES, uid_to_int_id=UID_TO_INT)
    first = idx.known_ids(TimeAxis.EVENT)
    assert idx.known_ids(TimeAxis.EVENT) is first
    # and the cache agrees with a from-scratch derivation
    assert list(first) == sorted({UID_TO_INT[u] for u in TIMES})


def test_time_index_without_cache_still_answers():
    """A hand-built index (no ``build``) keeps working, uncached."""
    import numpy as np

    idx = TimeIndex(
        ids={TimeAxis.EVENT: np.array([2, 0, 2], dtype=np.int64)},
        stamps={TimeAxis.EVENT: np.array([10, 20, 30], dtype=np.int64)},
        registered=frozenset({TimeAxis.EVENT}),
    )
    assert list(idx.known_ids(TimeAxis.EVENT)) == [0, 2]
    assert idx.resolution(TimeAxis.EVENT).distinct == 3


# ---------------------------------------------------------------------------
# SemanticMemoryContext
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


def test_context_reads_the_v8_slots():
    """event_time comes from the MemoryUnit slot, not from re-parsing payloads."""
    ctx = SemanticMemoryContext.from_units(make_units())
    assert ctx.total_units == 4
    hit = ctx.time_range_ids(TimeAxis.EVENT, datetime(2023, 7, 1), None)
    assert sorted(ctx.uids_for_int_ids(hit)) == ["l0_b"]
    # the hub has no event_time at all
    assert "hub" not in ctx.uids_for_int_ids(ctx.time_known_ids(TimeAxis.EVENT))


def test_context_attribute_lookup():
    ctx = SemanticMemoryContext.from_units(make_units())
    assert sorted(ctx.uids_for_int_ids(ctx.attr_match_ids("memory_level", "L0"))) == [
        "l0_a", "l0_b"
    ]
    assert ctx.uids_for_int_ids(ctx.attr_known_ids("memory_level")) == ["l0_a", "l0_b", "epi"]
    assert ctx.attr_match_ids("not_indexed", "x") is None


def test_context_universe_is_dense_even_when_source_ids_are_sparse():
    """``CandidateSet.full()`` is ``arange(n)``, so a hole would break complement."""
    units = make_units()
    ctx = SemanticMemoryContext.from_units(units)
    full = CandidateSet.full(ctx.total_units)
    assert full.size == 4
    # every dense id maps back to a real unit
    assert ctx.uids_for_int_ids(full.int_ids) == ["l0_a", "l0_b", "epi", "hub"]
    # and a complement round-trips too
    not_l0 = ctx.attr_known_ids("memory_level")
    complement = CandidateSet(not_l0, ctx.total_units).complement()
    assert ctx.uids_for_int_ids(complement.int_ids) == ["hub"]


def test_context_graph_capability_is_absent_not_empty():
    ctx = SemanticMemoryContext.from_units(make_units())
    assert ctx.graph_neighbor_uids("hub", None, 1, "predecessors", 10) is None


def test_context_with_neighbor_fn_answers_graph_hops():
    edges = {"a": [("m1",), ("m2",)]}
    seen = {}

    def neighbor_fn(seed, rel_types, hops, direction, max_per_hop):
        seen["cap"] = max_per_hop
        return [e[0] for e in edges.get(seed, [])]

    units = make_units()
    ctx = SemanticMemoryContext.from_units(units, neighbor_fn=neighbor_fn)
    got = ctx.graph_neighbor_uids("a", None, 1, "predecessors", 10)
    assert got == ["m1", "m2"]
    # the declared cap must reach the walker: a NeighborFn that never receives it
    # cannot honour it, which made GraphHop.max_neighbors_per_hop decorative.
    assert seen["cap"] == 10


def test_context_rebuilds_when_data_version_moves():
    """A version bump must re-read the live units, not rebuild over a snapshot."""
    class Source:
        _data_version = 1

        def __init__(self, units):
            self.memory_units = {u.uid: u for u in units}

    units = make_units()
    source = Source(units)
    ctx = SemanticMemoryContext.from_units(units, version_source=source)
    assert ctx.total_units == 4

    source.memory_units["late"] = MemoryUnit(
        uid="late", raw_data={"fact_type": "EVENT"}, event_time="2023-09-01"
    )
    # not visible until the version stamp moves
    assert ctx.total_units == 4

    source._data_version = 2
    assert ctx.total_units == 5
    hit = ctx.time_range_ids(TimeAxis.EVENT, datetime(2023, 9, 1), None)
    assert ctx.uids_for_int_ids(hit) == ["late"]


def test_context_without_version_source_is_a_snapshot():
    """Documented behaviour: no version source means the unit list is frozen."""
    units = make_units()
    ctx = SemanticMemoryContext.from_units(units)
    units.append(MemoryUnit(uid="late", raw_data={}))
    assert ctx.total_units == 4
    ctx.refresh()                     # refresh still re-reads the frozen list
    assert ctx.total_units == 4


def test_context_explain_reports_resolution_and_capabilities():
    ctx = SemanticMemoryContext.from_units(make_units())
    info = ctx.explain()
    assert info["universe"] == 4
    assert info["graph"] is False
    assert info["attributes"]["memory_level"]["cardinality"] == 2
    assert info["time_axes"]["event"]["units"] == 3
    assert info["time_axes"]["record"]["units"] == 0


# ---------------------------------------------------------------------------
# end-to-end: a real constraint tree over a context
# ---------------------------------------------------------------------------

def test_end_to_end_constraint_tree_over_live_context():
    ctx = SemanticMemoryContext.from_units(make_units())
    condition = all_of(
        AttrCond("memory_level", "L0"),
        TimeRange(TimeAxis.EVENT, start=datetime(2023, 7, 1)),
    )
    survivors = condition.evaluate(ctx)
    assert ctx.uids_for_int_ids(survivors.int_ids) == ["l0_b"]


def test_end_to_end_not_uses_the_closed_world_region():
    ctx = SemanticMemoryContext.from_units(make_units())
    # memory_level is known for 3 units; only 'epi' is L1
    condition = Not(AttrCond("memory_level", "L0"))
    assert ctx.uids_for_int_ids(condition.evaluate(ctx).int_ids) == ["epi"]


# ---------------------------------------------------------------------------
# structural_neighbor_fn over a duck-typed graph (no rustworkx needed)
# ---------------------------------------------------------------------------

class FakeRxGraph:
    """Minimal stand-in for ``rustworkx.PyDiGraph``: edges carry a payload dict."""

    def __init__(self, edges):
        # edges: [(src_idx, tgt_idx, {"type": rel})]
        self._edges = list(edges)

    def out_edges(self, idx):
        return [(s, t, d) for s, t, d in self._edges if s == idx]

    def in_edges(self, idx):
        return [(s, t, d) for s, t, d in self._edges if t == idx]


class FakeGraph:
    def __init__(self, edges, uid_to_index):
        self.rx_graph = FakeRxGraph(edges)
        self._uid_to_index = dict(uid_to_index)
        self._index_to_uid = {v: k for k, v in uid_to_index.items()}


def make_graph():
    idx = {"hub": 0, "m1": 1, "m2": 2, "other": 3}
    edges = [
        (1, 0, {"type": "MENTION_OF"}),
        (2, 0, {"type": "MENTION_OF"}),
        (0, 3, {"type": "associated_with"}),
    ]
    return FakeGraph(edges, idx)


def test_structural_neighbor_fn_filters_by_relation_type():
    fn = structural_neighbor_fn(make_graph())
    # predecessors of the hub, MENTION_OF only
    got = sorted(fn("hub", frozenset({"MENTION_OF"}), 1, "predecessors"))
    assert got == ["m1", "m2"]
    # successors of the hub
    assert fn("hub", frozenset({"associated_with"}), 1, "successors") == ["other"]
    # a relation that matches nothing
    assert fn("hub", frozenset({"during"}), 1, "predecessors") == []


def test_structural_neighbor_fn_without_rel_filter_returns_all():
    fn = structural_neighbor_fn(make_graph())
    assert sorted(fn("hub", None, 1, "predecessors")) == ["m1", "m2"]


def test_structural_neighbor_fn_multi_hop_and_unknown_seed():
    fn = structural_neighbor_fn(make_graph())
    # m1 -> hub -> other
    assert sorted(fn("m1", frozenset({"MENTION_OF", "associated_with"}), 2,
                      "successors")) == ["hub", "other"]
    assert fn("missing", None, 1, "successors") == []


def test_structural_neighbor_fn_caps_each_hop_deterministically():
    """The cap must bite, and it must bite the same way on every run."""
    idx = {"hub": 0}
    edges = []
    for i in range(1, 6):
        idx[f"n{i}"] = i
        edges.append((i, 0, {"type": "MENTION_OF"}))
    graph = FakeGraph(edges, idx)
    fn = structural_neighbor_fn(graph)

    assert len(fn("hub", frozenset({"MENTION_OF"}), 1, "predecessors")) == 5
    # truncation is by node index, so the survivors are the lowest indices --
    # not whatever the set happened to iterate first.
    assert sorted(fn("hub", frozenset({"MENTION_OF"}), 1, "predecessors", 2)) == ["n1", "n2"]
    assert fn("hub", frozenset({"MENTION_OF"}), 1, "predecessors", 2) == \
        fn("hub", frozenset({"MENTION_OF"}), 1, "predecessors", 2)


def test_structural_neighbor_fn_raises_when_graph_capability_is_absent():
    """No rx_graph is a *missing capability*, not an empty neighbourhood."""
    class NoGraph:
        _uid_to_index = {"hub": 0}
        _index_to_uid = {0: "hub"}

    fn = structural_neighbor_fn(NoGraph())
    try:
        fn("hub", None, 1, "predecessors")
    except ConstraintEvaluationError as exc:
        assert "missing capability" in str(exc)
    else:                                            # pragma: no cover
        raise AssertionError("expected ConstraintEvaluationError, got an empty result")


# ---------------------------------------------------------------------------
# P5: `speaker` in the default attribute vocabulary
# ---------------------------------------------------------------------------

def make_dialogue_units():
    """Two L0 turns (speaker in raw_data) + one unit with speaker only in metadata.

    The shipped snapshot carries ``speaker`` in **both** containers, and the
    getter reads ``raw_data`` first with ``metadata`` as fallback -- so both
    shapes must be indexed, or a condition would silently drop half the units.
    """
    return [
        MemoryUnit(uid="l0_c", raw_data={"speaker": "Caroline"},
                   metadata={"memory_level": "L0"}, event_time="2023-05-08"),
        MemoryUnit(uid="l0_m", raw_data={"speaker": "Melanie"},
                   metadata={"memory_level": "L0"}, event_time="2023-08-14"),
        MemoryUnit(uid="l0_meta_only", raw_data={},
                   metadata={"memory_level": "L0", "speaker": "Caroline"},
                   event_time="2023-08-20"),
        MemoryUnit(uid="l1_sum", raw_data={}, metadata={"memory_level": "L1"},
                   event_time="2023-08-21"),
    ]


def test_default_attribute_getter_indexes_speaker_from_both_containers():
    ctx = SemanticMemoryContext.from_units(make_dialogue_units())
    assert sorted(ctx.uids_for_int_ids(ctx.attr_known_ids("speaker"))) == [
        "l0_c", "l0_m", "l0_meta_only",
    ]
    # raw_data wins, metadata is the fallback: both land in the same index
    assert sorted(ctx.uids_for_int_ids(ctx.attr_match_ids("speaker", "Caroline"))) == [
        "l0_c", "l0_meta_only",
    ]
    assert ctx.uids_for_int_ids(ctx.attr_match_ids("speaker", "Melanie")) == ["l0_m"]
    # the L1 summary has no speaker and is therefore NOT in the "known" set
    assert "l1_sum" not in ctx.uids_for_int_ids(ctx.attr_known_ids("speaker"))


def test_attrcond_on_speaker_returns_the_speakers_units():
    """The condition class that was dead before P5 now evaluates."""
    ctx = SemanticMemoryContext.from_units(make_dialogue_units())
    cand = AttrCond("speaker", "Caroline").evaluate(ctx)
    assert sorted(cand.to_uids(ctx)) == ["l0_c", "l0_meta_only"]
    # and it composes with the rest of the vocabulary
    both = all_of(AttrCond("speaker", "Caroline"), AttrCond("memory_level", "L0"))
    assert sorted(both.evaluate(ctx).to_uids(ctx)) == ["l0_c", "l0_meta_only"]


def test_attrcond_on_an_unindexed_attribute_is_silently_empty():
    """Pinned hazard: an unindexed attribute is indistinguishable from "no match".

    This is why the ``speaker`` omission stayed invisible: ``MissingPolicy``
    defaults to ``EXCLUDE``, so ``AttrCond`` on an attribute the index does not
    carry returns the empty candidate set instead of raising.  The behaviour is
    pinned here on purpose -- if it is ever turned into a loud error, this test
    is the place that has to change, and the change must be deliberate.
    """
    ctx = SemanticMemoryContext.from_units(make_dialogue_units())
    assert ctx.attr_match_ids("no_such_attribute", "x") is None
    assert AttrCond("no_such_attribute", "x").evaluate(ctx).size == 0
    # the other side of the guard: KEEP keeps the whole universe
    assert AttrCond("no_such_attribute", "x", missing=MissingPolicy.KEEP)\
        .evaluate(ctx).size == ctx.total_units
    # and a *known* attribute with a value nobody has is also empty -- but for a
    # different reason, which the two cases must not be confused with.
    assert AttrCond("speaker", "Nobody").evaluate(ctx).size == 0


def test_speaker_condition_does_not_move_an_unrelated_query():
    """Adding an attribute must not change any query that does not name it."""
    units = make_dialogue_units()
    ctx = SemanticMemoryContext.from_units(units)
    l0 = AttrCond("memory_level", "L0").evaluate(ctx)
    assert sorted(l0.to_uids(ctx)) == ["l0_c", "l0_m", "l0_meta_only"]
    # complement of L0 is the summary unit alone, whatever else is indexed
    assert sorted(l0.complement().to_uids(ctx)) == ["l1_sum"]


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
