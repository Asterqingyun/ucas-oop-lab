"""Tests for the V8 time axes: declaration, resolution, slots, pickling.

Standalone runner (no pytest in this environment)::

    python tests/test_time_fields.py
"""

from __future__ import annotations

import pickle
import sys
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.core.time_fields import (  # noqa: E402
    EVENT_TIME_SOURCES,
    RECORD_TIME_SOURCES,
    parse_time,
    resolve_time_fields,
    try_sources,
    unit_tower_layer_map,
)


# ---------------------------------------------------------------------------
# parse_time
# ---------------------------------------------------------------------------

def test_parse_time_handles_the_artifact_string_shapes():
    # the L0 shape that a plain ISO parser cannot read
    got = parse_time("2:24 pm on 14 August, 2023")
    assert got == datetime(2023, 8, 14, 14, 24), got

    # 12 am / 12 pm are the classic off-by-twelve bugs
    assert parse_time("12:05 am on 14 August, 2023") == datetime(2023, 8, 14, 0, 5)
    assert parse_time("12:05 pm on 14 August, 2023") == datetime(2023, 8, 14, 12, 5)

    for text, want in [
        ("2023-08-14", datetime(2023, 8, 14)),
        ("2023/08/14", datetime(2023, 8, 14)),
        ("2023-08-14T09:30:00", datetime(2023, 8, 14, 9, 30)),
        ("2023-08-14 09:30:00", datetime(2023, 8, 14, 9, 30)),
        ("2023-08-14T09:30:00Z", datetime(2023, 8, 14, 9, 30)),
    ]:
        assert parse_time(text) == want, (text, parse_time(text))


def test_parse_time_accepts_native_types():
    stamp = datetime(2023, 8, 14, 9, 30)
    assert parse_time(stamp) is stamp
    assert parse_time(date(2023, 8, 14)) == datetime(2023, 8, 14)
    assert parse_time(0) == datetime.fromtimestamp(0.0)


def test_parse_time_drops_tzinfo_so_ranges_never_raise():
    aware = datetime(2023, 8, 14, 9, 30, tzinfo=__import__("datetime").timezone.utc)
    got = parse_time(aware)
    assert got.tzinfo is None
    assert got == datetime(2023, 8, 14, 9, 30)
    # mixed aware/naive comparisons raise TypeError; resolving that is the point
    assert got < datetime(2023, 8, 15)


def test_parse_time_returns_none_instead_of_guessing():
    assert parse_time(None) is None
    assert parse_time("") is None
    assert parse_time("   ") is None
    assert parse_time("Ongoing") is None
    assert parse_time("Recent") is None
    assert parse_time("Summer 2023") is None
    # episodic raw_data['time'] is TimeInfo.to_dict() -- a dict is never a time
    assert parse_time({"start": "2023-08-14", "end": None}) is None
    assert parse_time(["2023-08-14"]) is None


# ---------------------------------------------------------------------------
# declaration invariants
# ---------------------------------------------------------------------------

def test_no_field_is_both_an_event_and_a_record_source():
    """The invariant that prevents the historical silent substitution.

    ``triple_tower_retriever`` fell through to ``metadata['created']`` -- the
    *record* time -- and reported it as the event time.  If no field can serve
    both axes, that substitution is unrepresentable.
    """
    event_labels = {
        f"{spec.container}.{spec.field}"
        for specs in EVENT_TIME_SOURCES.values()
        for spec in specs
    }
    record_labels = {
        f"{spec.container}.{spec.field}"
        for specs in RECORD_TIME_SOURCES.values()
        for spec in specs
    }
    assert not (event_labels & record_labels), event_labels & record_labels


def test_generic_event_fallback_excludes_record_fields():
    """With no tower attribution the fallback must still keep the axes apart."""
    unit_only_created = {
        "raw_data": {"uid": "x"},
        "metadata": {"created": "2026-07-31 10:00:00"},
    }
    resolved = resolve_time_fields(unit_only_created["raw_data"],
                                   unit_only_created["metadata"])
    assert resolved.event_time is None, "record time leaked into the event axis"
    assert resolved.record_time == datetime(2026, 7, 31, 10, 0)


# ---------------------------------------------------------------------------
# per-tower resolution
# ---------------------------------------------------------------------------

def test_hierarchical_l0_reads_raw_data_date():
    r = resolve_time_fields(
        {"date": "2023-08-14", "session_datetime": "2:24 pm on 14 August, 2023"},
        {},
        tower="hierarchical",
        layer="L0",
    )
    assert r.event_time == datetime(2023, 8, 14)
    assert r.event_source == "raw_data.date"       # priority order respected


def test_hierarchical_l0_falls_through_to_session_datetime():
    r = resolve_time_fields(
        {"session_datetime": "2:24 pm on 14 August, 2023"},
        {},
        tower="hierarchical",
        layer="L0",
    )
    assert r.event_time == datetime(2023, 8, 14, 14, 24)
    assert r.event_source == "raw_data.session_datetime"


def test_hierarchical_l2_reads_metadata_event_date():
    r = resolve_time_fields(
        {"date": "2023-06-02"},
        {"event_date": "2023-06-05"},
        tower="hierarchical",
        layer="L2",
    )
    assert r.event_time == datetime(2023, 6, 5)
    assert r.event_source == "metadata.event_date"


def test_episodic_prefers_time_start_and_never_uses_created():
    """The exact unit shape that produced the original silent substitution."""
    r = resolve_time_fields(
        {"time": {"start": "2023-05-08", "end": None}},
        {"time_start": "2023-05-08", "created": "2026-07-31 10:00:00"},
        tower="episodic",
        layer=None,
    )
    assert r.event_time == datetime(2023, 5, 8)
    assert r.event_source == "metadata.time_start"
    assert r.event_time != datetime(2026, 7, 31, 10, 0)


def test_episodic_never_falls_back_to_a_record_time_valued_field():
    """The field-name invariant cannot catch this: contamination by *content*.

    On the shipped artifact, 15 episodic units have an empty ``metadata.time_start``
    and a ``raw_data.timestamp`` holding the **build** moment
    (``2026-07-31T20:32:50.56xxxx``, all within 0.6 ms), while the real event date
    sits in ``metadata.time_end``.  A field-name-only check ("no field appears in
    both tables") passes, yet the event axis would silently receive record time --
    exactly the substitution this module exists to prevent.
    """
    r = resolve_time_fields(
        {"timestamp": "2026-07-31T20:32:50.561014"},          # build moment
        {"time_start": "", "time_end": "2023-07-12"},          # real event date
        tower="episodic",
        layer=None,
    )
    assert r.event_time == datetime(2023, 7, 12)
    assert r.event_source == "metadata.time_end"
    assert r.event_time.year == 2023


def test_episodic_without_any_date_stays_unknown():
    """Free text in ``time_original`` is not a timestamp and must not be guessed."""
    r = resolve_time_fields(
        {"timestamp": "2026-07-31T20:32:50.561014"},
        {"time_start": "", "time_end": "", "time_original": "usually"},
        tower="episodic",
        layer=None,
    )
    assert r.event_time is None


def test_entity_tower_has_no_per_unit_record_time_source_of_its_own_shape():
    r = resolve_time_fields(
        {"temporal_info": "Ongoing"},
        {"created": "2026-07-31 10:00:00"},
        tower="entity_relation",
        layer=None,
    )
    assert r.event_time is None            # 'Ongoing' is not a timestamp
    assert r.record_time == datetime(2026, 7, 31, 10, 0)
    assert r.record_source == "metadata.created"


def test_hierarchical_record_time_is_honestly_absent():
    """Artifact-shaped metadata carries no record stamp, and none is invented."""
    r = resolve_time_fields(
        {"date": "2023-08-14"},
        {"session_date": "2023-08-14"},       # the real artifact shape
        tower="hierarchical",
        layer="L0",
    )
    assert r.event_time == datetime(2023, 8, 14)
    assert r.record_time is None


def test_metadata_created_default_masquerades_as_a_record_time():
    """A known hazard, pinned down so it stays a decision rather than a surprise.

    ``MemoryUnit.__init__`` seeds ``metadata['created']`` with the wall clock, so
    a unit built *in this process* resolves a record time of "now".  That is
    correct for a genuinely new memory, but it means ``record_time`` must not be
    read as "the artifact's record time" for units that were never persisted.
    """
    fresh = MemoryUnit(uid="u1", raw_data={"date": "2023-08-14"})
    fresh.resolve_time_fields(tower="hierarchical", layer="L0")
    assert fresh.event_time == datetime(2023, 8, 14)
    assert fresh.record_time is not None          # the __init__ default
    artifact_like = MemoryUnit(
        uid="u2", raw_data={"date": "2023-08-14"},
        metadata={"session_date": "2023-08-14"},
    )
    artifact_like.resolve_time_fields(tower="hierarchical", layer="L0")
    assert artifact_like.record_time is None


def test_explicit_raw_data_keys_win_for_idempotent_write_back():
    r = resolve_time_fields(
        {"event_time": "2023-01-01", "date": "2023-08-14"},
        {"created": "2026-07-31 10:00:00"},
        tower="hierarchical",
        layer="L0",
    )
    assert r.event_time == datetime(2023, 1, 1)
    assert r.event_source == "raw_data.event_time"


def test_try_sources_reports_unparseable_separately_from_absent():
    specs = EVENT_TIME_SOURCES[("entity_relation", None)]
    # absent
    _, src, bad = try_sources({"raw_data": {}, "metadata": {}}, specs)
    assert (src, bad) == (None, False)
    # present but garbage
    _, src, bad = try_sources({"raw_data": {"temporal_info": "Ongoing"}, "metadata": {}}, specs)
    assert (src, bad) == (None, True)


# ---------------------------------------------------------------------------
# MemoryUnit slots
# ---------------------------------------------------------------------------

def test_memory_unit_defaults_to_unknown_axes():
    unit = MemoryUnit(uid="u1", raw_data={"text_content": "hello"})
    assert unit.event_time is None
    assert unit.record_time is None


def test_memory_unit_normalises_on_assignment():
    unit = MemoryUnit(uid="u1", raw_data={})
    unit.event_time = "2:24 pm on 14 August, 2023"
    assert unit.event_time == datetime(2023, 8, 14, 14, 24)
    unit.event_time = None
    assert unit.event_time is None
    unit.event_time = ""          # blank means unknown, not an error
    assert unit.event_time is None


def test_memory_unit_rejects_garbage_loudly():
    unit = MemoryUnit(uid="u1", raw_data={})
    for bad in ("Ongoing", {"start": "2023-08-14"}, ["2023-08-14"]):
        try:
            unit.event_time = bad
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_memory_unit_resolve_only_fills_missing_axes():
    unit = MemoryUnit(uid="u1", raw_data={"date": "2023-08-14"},
                      metadata={"session_date": "2023-08-14"})
    unit.event_time = datetime(2020, 1, 1)     # already known, must be preserved
    unit.record_time = datetime(2019, 1, 1)
    unit.resolve_time_fields(tower="hierarchical", layer="L0")
    assert unit.event_time == datetime(2020, 1, 1)
    assert unit.record_time == datetime(2019, 1, 1)


def test_axes_are_independent_and_never_aliased():
    unit = MemoryUnit(uid="u1", raw_data={"date": "2023-08-14"},
                      metadata={"created": "2026-07-31 10:00:00"})
    unit.resolve_time_fields(tower="entity_relation")
    assert unit.event_time is None
    assert unit.record_time == datetime(2026, 7, 31, 10, 0)
    assert unit.event_time != unit.record_time


# ---------------------------------------------------------------------------
# pickling: old snapshots must still load
# ---------------------------------------------------------------------------

def test_pickle_round_trip_preserves_both_axes():
    unit = MemoryUnit(uid="u1", raw_data={"date": "2023-08-14"},
                      event_time="2023-08-14")
    unit.record_time = "2026-07-31 10:00:00"
    clone = pickle.loads(pickle.dumps(unit))
    assert clone.event_time == datetime(2023, 8, 14)
    assert clone.record_time == datetime(2026, 7, 31, 10, 0)
    assert clone.uid == unit.uid


def test_legacy_pickle_without_the_new_slots_still_loads():
    """A pre-V8 state dict has no ``_event_time``/``_record_time`` key at all."""
    unit = MemoryUnit(uid="u1", raw_data={"text_content": "hello"})
    legacy_state = {
        "uid": "u1",
        "_raw_data": {"text_content": "hello"},
        "metadata": {"created": "2026-07-31 10:00:00"},
        "embedding": None,
        "sparse_embedding": None,
        "text_cached": "hello",
        "created_time": None,
    }
    blank = MemoryUnit.__new__(MemoryUnit)
    blank.__setstate__(legacy_state)
    assert blank.uid == "u1"
    assert blank.event_time is None
    assert blank.record_time is None
    assert blank.text_cached == "hello"


def test_setstate_accepts_the_default_reduce_shaped_tuple():
    unit = MemoryUnit(uid="u1", raw_data={}, event_time="2023-08-14")
    state = unit.__getstate__()
    blank = MemoryUnit.__new__(MemoryUnit)
    blank.__setstate__((None, state))
    assert blank.event_time == datetime(2023, 8, 14)


# ---------------------------------------------------------------------------
# uid -> (tower, layer)
# ---------------------------------------------------------------------------

def test_unit_tower_layer_map_tolerates_malformed_meta():
    assert unit_tower_layer_map({}) == {}
    assert unit_tower_layer_map({"memory_spaces": {}}) == {}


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
