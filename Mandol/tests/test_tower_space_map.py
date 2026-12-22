#!/usr/bin/env python3
"""Unit tests for :mod:`mandol.compat.tower_space`.

Runs with pytest *or* standalone (``python tests/test_tower_space_map.py``) so it
can be exercised before the full Mandol runtime environment exists — the module
under test imports nothing beyond the standard library.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.compat.tower_space import (  # noqa: E402
    MemoryLayer,
    SpaceRole,
    TowerKind,
    TowerSpaceMap,
    classify_space,
)


# ---------------------------------------------------------------------------
# fixtures: the two real vocabularies
# ---------------------------------------------------------------------------

# `main` branch (TowerSpace enum) — a fresh, canonically-named graph
CANONICAL_SPACES = {
    "hierarchical_memory": 0,
    "hierarchical_memory:L0_Observation": 419,
    "hierarchical_memory:L1_Summary": 19,
    "hierarchical_memory:L2_Insight": 46,
    "entity_relation": 0,
    "entity_relation:entities": 270,
    "entity_relation:mentions": 410,
    "entity_relation:relations": 0,
    "episodic_memory": 226,
}

# `paper-repro` artifact (conv-26) — the snapshot shipped with the paper data
ARTIFACT_SPACES = {
    "L0_Observation": 419,
    "L1_SessionFacts": 19,
    "L2_ActivityLedger": 0,
    "L2_EntityProfile": 0,
    "L2_NegativeConstraint": 0,
    "L2_SocialGraph": 0,
    "L2_Timeline": 46,
    "conversation_conv-26": 680,
    "conv-26_session_1": 20,
    "conv-26_session_9": 20,
    "conv-26_type_person": 89,
    "conv-26_type_date_time": 102,
    "conv-26_qa_when_optimized": 219,
    "conv-26_qa_what_optimized": 260,
    "conv-26_timeline_all": 337,
    "conv-26_timeline_session_5": 18,
    "conv-26_relations_high_confidence": 198,
    "episodic_conv-26": 226,
}


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

def test_classify_canonical_names():
    assert classify_space("hierarchical_memory:L1_Summary").layer is MemoryLayer.L1
    assert classify_space("hierarchical_memory:L1_Summary").tower is TowerKind.HIERARCHICAL
    assert classify_space("entity_relation:entities").tower is TowerKind.ENTITY_RELATION
    assert classify_space("episodic_memory").tower is TowerKind.EPISODIC


def test_classify_artifact_names():
    assert classify_space("L0_Observation").layer is MemoryLayer.L0
    assert classify_space("L2_Timeline").layer is MemoryLayer.L2
    assert classify_space("episodic_conv-26").tower is TowerKind.EPISODIC
    assert classify_space("conversation_conv-26").role is SpaceRole.LEAF
    assert classify_space("conv-26_type_person").role is SpaceRole.SLICE


def test_classify_unknown_returns_none():
    assert classify_space("some_unknown_space") is None
    assert classify_space("") is None
    assert classify_space(None) is None  # type: ignore[arg-type]


def test_slice_metadata_is_parsed():
    d = classify_space("conv-26_type_date_time", unit_count=102)
    assert (d.slice_kind, d.slice_value, d.unit_count) == ("entity_type", "date_time", 102)

    d = classify_space("conv-26_qa_when_optimized")
    assert (d.slice_kind, d.slice_value) == ("qa_word", "when")

    d = classify_space("conv-26_timeline_session_5")
    assert (d.slice_kind, d.slice_value) == ("timeline", "session_5")

    d = classify_space("conv-26_session_9")
    assert (d.slice_kind, d.slice_value) == ("session", "9")


# ---------------------------------------------------------------------------
# roles must not be conflated
# ---------------------------------------------------------------------------

def test_artifact_views_are_slices_not_leaves():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    leaves = m.leaf_spaces(TowerKind.ENTITY_RELATION)
    assert leaves == ["conversation_conv-26"], "只有全量空间才是 leaf"
    # 图塔的 fixture 共 10 个空间：1 个 leaf + 9 个切片
    entity_spaces = m.by_tower(TowerKind.ENTITY_RELATION)
    assert len(entity_spaces) == 10
    assert len([d for d in entity_spaces if d.role is SpaceRole.SLICE]) == 9
    assert len([d for d in entity_spaces if d.role is SpaceRole.LEAF]) == 1


def test_leaf_units_cover_each_tower_exactly_once():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    assert m.covered_units(TowerKind.HIERARCHICAL) == 419 + 19 + 46
    assert m.covered_units(TowerKind.ENTITY_RELATION) == 680
    assert m.covered_units(TowerKind.EPISODIC) == 226


def test_no_double_counting_when_summing_leaves():
    """切片之和会超过 leaf；leaf 之和必须精确等于塔的单元数。"""
    m = TowerSpaceMap(ARTIFACT_SPACES)
    slice_sum = sum(d.unit_count for d in m.by_role(TowerKind.ENTITY_RELATION, SpaceRole.SLICE))
    assert slice_sum > 680  # 切片互相重叠
    assert m.covered_units(TowerKind.ENTITY_RELATION) == 680


# ---------------------------------------------------------------------------
# canonical resolution
# ---------------------------------------------------------------------------

def test_resolve_on_canonical_graph_is_identity():
    m = TowerSpaceMap(CANONICAL_SPACES)
    assert m.resolve("hierarchical_memory:L1_Summary") == ["hierarchical_memory:L1_Summary"]
    assert m.resolve("episodic_memory") == ["episodic_memory"]


def test_resolve_on_artifact_graph_crosses_vocabularies():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    assert m.resolve("hierarchical_memory:L0_Observation") == ["L0_Observation"]
    assert m.resolve("hierarchical_memory:L1_Summary") == ["L1_SessionFacts"]
    assert m.resolve("episodic_memory") == ["episodic_conv-26"]
    # L2 在产物里被拆成 5 个桶，全部返回
    l2 = m.resolve("hierarchical_memory:L2_Insight")
    assert len(l2) == 5 and "L2_Timeline" in l2


def test_entities_and_mentions_are_distinguished_by_attribute():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    ent = m.resolve_detail("entity_relation:entities")
    men = m.resolve_detail("entity_relation:mentions")
    assert ent.spaces == men.spaces == ("conversation_conv-26",)
    assert ent.attributes == {"node_type": "entity_hub"}
    assert men.attributes == {"node_type": "evidence_mention"}


def test_relations_resolve_to_nothing():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    rel = m.resolve_detail("entity_relation:relations")
    assert rel.spaces == () and not rel.resolved
    assert "edge" in rel.reason


def test_unknown_canonical_name_is_reported_not_raised():
    m = TowerSpaceMap(ARTIFACT_SPACES)
    res = m.resolve_detail("nope:does_not_exist")
    assert not res.resolved
    assert res.reason == "unknown canonical name"


def test_resolve_returns_empty_when_layer_missing():
    m = TowerSpaceMap({"episodic_conv-26": 226})  # 没有分层塔
    assert m.resolve("hierarchical_memory:L1_Summary") == []


# ---------------------------------------------------------------------------
# hygiene
# ---------------------------------------------------------------------------

def test_unclassified_is_empty_for_both_vocabularies():
    assert TowerSpaceMap(CANONICAL_SPACES).unclassified() == []
    assert TowerSpaceMap(ARTIFACT_SPACES).unclassified() == []


def test_unclassified_is_reported():
    m = TowerSpaceMap({"L0_Observation": 1, "mystery_bucket": 3})
    assert m.unclassified() == ["mystery_bucket"]


def test_from_semantic_map_meta_reads_unit_counts():
    meta = {
        "memory_spaces": {
            "L0_Observation": {"unit_uids": ["a", "b"], "child_space_names": []},
            "L1_SessionFacts": {"unit_uids": ["c"]},
        }
    }
    m = TowerSpaceMap.from_semantic_map_meta(meta)
    assert m.describe("L0_Observation").unit_count == 2
    assert m.covered_units(TowerKind.HIERARCHICAL) == 3


def test_summary_shape():
    s = TowerSpaceMap(ARTIFACT_SPACES).summary()
    assert set(s) == {"towers", "unclassified"}
    assert s["towers"]["entity_relation"]["leaf_units"] == 680
    assert s["towers"]["entity_relation"]["leaves"] == ["conversation_conv-26"]


# ---------------------------------------------------------------------------
# standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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
