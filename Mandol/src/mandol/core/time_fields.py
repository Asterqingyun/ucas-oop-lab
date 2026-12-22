"""Two time axes (event time / record time): declaration, parsing, resolution.

Why this module exists
======================
Mandol's shipped artifacts store "when did it happen" and "when was it stored"
in *different, tower-specific* fields.  The maintained runtime resolves a
timestamp with a single global probe loop::

    # triple_tower_retriever.py
    for field in ("timestamp", "event_time", "time", "date", "created", "created_at"):

That loop is wrong in a way that produces no error.  Episodic units keep their
time in ``raw_data['time']`` as a nested dict (``TimeInfo.to_dict()``); the dict
fails to parse, the loop falls through to ``metadata['created']`` -- which is the
*record* time -- and the event time is silently replaced by the wrong axis.

So the mapping is declared here explicitly, per (tower, layer), and two
invariants hold:

1. **An event-time source is never also a record-time source.**  The
   substitution above cannot happen by construction, and
   :func:`resolve_time_fields` asserts it for the tower-agnostic path too.
2. **Every fill is attributable.**  The resolved value carries the
   ``container.field`` it came from, so a miss can be traced to a specific
   source instead of being an anonymous ``None``.

V8 storage decision
===================
``event_time`` / ``record_time`` are **dedicated ``MemoryUnit`` slots**, not
``metadata`` keys.  The deciding argument is precedent plus cost: ``created_time``
is already a slot *and* a top-level field in ``semantic_map_meta.json``, so the
serializer is already shaped for this; and the query layer needs
``time_known_ids(axis)`` to be a cheap column build, not a scan of every unit's
metadata dict.

Explicit values always win.  A unit that carries ``raw_data['event_time']`` (a
future write-back) or a serialized top-level ``event_time`` short-circuits the
fallback, which makes write-back idempotent and lets us backfill a snapshot
incrementally without touching units that are already resolved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "EVENT_TIME_SOURCES",
    "RECORD_TIME_SOURCES",
    "ResolvedTimes",
    "SourceSpec",
    "TOWER_ENTITY_RELATION",
    "TOWER_EPISODIC",
    "TOWER_HIERARCHICAL",
    "event_specs_for",
    "parse_time",
    "record_specs_for",
    "resolve_time_fields",
    "try_sources",
    "unit_tower_layer_map",
]

TOWER_HIERARCHICAL = "hierarchical"
TOWER_ENTITY_RELATION = "entity_relation"
TOWER_EPISODIC = "episodic"


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

_ISO_FORMATS = (
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d",
)

# "2:24 pm on 14 August, 2023"  /  "10:37 am on 27 June, 2023"
_CLOCK_ON_DATE = re.compile(
    r"^\s*(?P<h>\d{1,2}):(?P<m>\d{2})\s*(?P<ampm>am|pm)?\s*on\s+"
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+),?\s+(?P<year>\d{4})\s*$",
    re.IGNORECASE,
)


def parse_time(value: Any) -> Optional[datetime]:
    """Best-effort parse of one timestamp value; ``None`` when unparseable.

    Accepts ``datetime``, ``date``, epoch numbers, and the string shapes the
    artifact actually contains.  A naive ``datetime`` is returned for tz-aware
    input (the artifact has no timezone information at all, so mixing aware and
    naive values would make range comparisons raise ``TypeError``).
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo is not None else value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value))
        except (OSError, OverflowError, ValueError):
            return None
    # dicts / lists are never time values in this artifact -- notably
    # raw_data['time'] on episodic units, which is TimeInfo.to_dict()
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    match = _CLOCK_ON_DATE.match(text)
    if match:
        try:
            hour = int(match.group("h")) % 12
            if (match.group("ampm") or "").lower() == "pm":
                hour += 12
            month = datetime.strptime(match.group("month")[:3].title(), "%b").month
            return datetime(
                int(match.group("year")),
                month,
                int(match.group("day")),
                hour,
                int(match.group("m")),
            )
        except (ValueError, KeyError):
            return None

    for fmt in _ISO_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# per-tower source declaration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceSpec:
    """One candidate source field, with the container it lives in."""

    container: str  # "raw_data" | "metadata"
    field: str
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.container}.{self.field}"

    def get(self, unit: Mapping[str, Any]) -> Any:
        bucket = unit.get(self.container) or {}
        if not isinstance(bucket, Mapping):
            return None
        return bucket.get(self.field)


# event time: "when did it happen". Keyed by (tower, layer); a ``(tower, None)``
# entry is the tower-wide fallback used when the layer is unknown or absent.
EVENT_TIME_SOURCES: Mapping[Tuple[str, Optional[str]], Tuple[SourceSpec, ...]] = {
    (TOWER_HIERARCHICAL, "L0"): (
        SourceSpec("raw_data", "date", "ISO calendar date of the session"),
        SourceSpec("raw_data", "session_datetime", "'2:24 pm on 14 August, 2023'"),
    ),
    (TOWER_HIERARCHICAL, "L1"): (
        SourceSpec("raw_data", "session_date", "session calendar date"),
        SourceSpec("metadata", "session_date", "duplicated into metadata"),
    ),
    (TOWER_HIERARCHICAL, "L2"): (
        SourceSpec("metadata", "event_date", "timeline bucket carries event_date"),
        SourceSpec("raw_data", "date", "timeline unit also stores date"),
    ),
    (TOWER_ENTITY_RELATION, None): (
        SourceSpec("raw_data", "temporal_info", "mostly relative text; low yield by design"),
    ),
    (TOWER_EPISODIC, None): (
        SourceSpec("metadata", "time_start", "TimeInfo-derived interval start"),
        SourceSpec("metadata", "time_end", "interval end; the only date left when start is blank"),
        # ``raw_data.timestamp`` is deliberately NOT used, even though it looks like
        # the natural fallback.  Measured on conv-26: 15 episodic units have an empty
        # ``metadata.time_start``, and on exactly those units ``raw_data.timestamp``
        # holds the *build* moment (``2026-07-31T20:32:50.56xxxx``, microsecond-distinct
        # within 0.6 ms) while the real event date sits in ``metadata.time_end``.
        # Using it would import record time into the event axis -- the exact silent
        # substitution this module exists to prevent.  Cost of dropping it: coverage
        # 223 -> 214 of 226, with zero contaminated values.  The 12 units left without
        # any date have only free text in ``metadata.time_original`` ("usually",
        # "camping trip", "the day"), which is not a timestamp and must not be guessed.
    ),
}

# record time: "when was it stored".
RECORD_TIME_SOURCES: Mapping[str, Tuple[SourceSpec, ...]] = {
    TOWER_HIERARCHICAL: (
        SourceSpec("metadata", "created_at", "absent in the shipped artifact"),
        SourceSpec("metadata", "created", "absent in the shipped artifact"),
    ),
    TOWER_ENTITY_RELATION: (
        SourceSpec("metadata", "created", "MemoryUnit default; 100% present"),
        SourceSpec("raw_data", "created_at", "isoformat duplicate"),
    ),
    TOWER_EPISODIC: (
        SourceSpec("metadata", "created", "absent in the shipped artifact"),
        SourceSpec("raw_data", "created_at", "absent in the shipped artifact"),
    ),
}

# Every (container, field) that any record-time mapping can read.  Used to keep
# the tower-agnostic event fallback from ever reading a record-time field.
_RECORD_FIELD_LABELS = frozenset(
    spec.label for specs in RECORD_TIME_SOURCES.values() for spec in specs
)

# Tower-agnostic event fallback, most-confident first.  Record-time fields are
# filtered out of this list programmatically (see ``_generic_event_specs``), so
# the historical silent-substitution bug cannot be reintroduced by editing the
# table above.
_GENERIC_EVENT_ORDER: Tuple[Tuple[str, Optional[str]], ...] = (
    (TOWER_HIERARCHICAL, "L0"),
    (TOWER_HIERARCHICAL, "L1"),
    (TOWER_HIERARCHICAL, "L2"),
    (TOWER_EPISODIC, None),
    (TOWER_ENTITY_RELATION, None),
)


def event_specs_for(tower: Optional[str], layer: Optional[str]) -> Tuple[SourceSpec, ...]:
    """Return the event-time source list for a tower/layer, exact match first."""
    if tower is None:
        return _generic_event_specs()
    exact = EVENT_TIME_SOURCES.get((tower, layer))
    if exact is not None:
        return exact
    return EVENT_TIME_SOURCES.get((tower, None), ())


def record_specs_for(tower: Optional[str]) -> Tuple[SourceSpec, ...]:
    """Return the record-time source list for a tower."""
    if tower is None:
        return _generic_record_specs()
    return RECORD_TIME_SOURCES.get(tower, ())


def _generic_event_specs() -> Tuple[SourceSpec, ...]:
    seen: set = set()
    out: List[SourceSpec] = []
    for key in _GENERIC_EVENT_ORDER:
        for spec in EVENT_TIME_SOURCES.get(key, ()):
            if spec.label in _RECORD_FIELD_LABELS or spec.label in seen:
                continue
            seen.add(spec.label)
            out.append(spec)
    return tuple(out)


def _generic_record_specs() -> Tuple[SourceSpec, ...]:
    seen: set = set()
    out: List[SourceSpec] = []
    for tower in (TOWER_ENTITY_RELATION, TOWER_HIERARCHICAL, TOWER_EPISODIC):
        for spec in RECORD_TIME_SOURCES.get(tower, ()):
            if spec.label in seen:
                continue
            seen.add(spec.label)
            out.append(spec)
    return tuple(out)


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResolvedTimes:
    """Both axes, each with the source field it was read from."""

    event_time: Optional[datetime] = None
    event_source: Optional[str] = None
    record_time: Optional[datetime] = None
    record_source: Optional[str] = None

    @property
    def has_event_time(self) -> bool:
        return self.event_time is not None

    @property
    def has_record_time(self) -> bool:
        return self.record_time is not None


def try_sources(
    unit: Mapping[str, Any],
    specs: Sequence[SourceSpec],
) -> Tuple[Optional[datetime], Optional[str], bool]:
    """Return ``(value, matched_source, saw_unparseable)``.

    ``saw_unparseable`` separates "the field was present but garbage" from "the
    field was absent" -- a distinction the global probe loop cannot make, and the
    one that tells you whether a coverage gap is a data problem or a mapping bug.
    """
    saw_bad = False
    for spec in specs:
        raw = spec.get(unit)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        parsed = parse_time(raw)
        if parsed is None:
            saw_bad = True
            continue
        return parsed, spec.label, saw_bad
    return None, None, saw_bad


def resolve_time_fields(
    raw_data: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    *,
    tower: Optional[str] = None,
    layer: Optional[str] = None,
) -> ResolvedTimes:
    """Resolve both time axes for one unit.

    Explicit ``event_time`` / ``record_time`` keys inside ``raw_data`` win, which
    is what makes a write-back idempotent.  Otherwise the per-``tower``/``layer``
    mapping is used; with no tower the tower-agnostic fallback applies, and that
    fallback never reads a record-time field for the event axis.
    """
    unit: Dict[str, Any] = {
        "raw_data": dict(raw_data) if isinstance(raw_data, Mapping) else {},
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }

    explicit_event = unit["raw_data"].get("event_time")
    explicit_record = unit["raw_data"].get("record_time")

    if explicit_event is not None:
        event_time = parse_time(explicit_event)
        event_source = "raw_data.event_time" if event_time is not None else None
    elif tower is None and layer is None:
        event_time, event_source, _ = try_sources(unit, _generic_event_specs())
    else:
        event_time, event_source, _ = try_sources(unit, event_specs_for(tower, layer))

    if explicit_record is not None:
        record_time = parse_time(explicit_record)
        record_source = "raw_data.record_time" if record_time is not None else None
    else:
        record_time, record_source, _ = try_sources(unit, record_specs_for(tower))

    return ResolvedTimes(
        event_time=event_time,
        event_source=event_source,
        record_time=record_time,
        record_source=record_source,
    )


# ---------------------------------------------------------------------------
# uid -> (tower, layer)
# ---------------------------------------------------------------------------

def unit_tower_layer_map(
    meta: Mapping[str, Any],
) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """Derive ``uid -> (tower, layer)`` from a ``semantic_map_meta.json`` dict.

    The per-tower time mapping is only as good as the tower attribution, and the
    artifact does not label units directly -- it labels *spaces*.  So the space
    descriptors are used: leaf spaces decide first, then slices/views fill in any
    unit the leaves did not cover (a unit can appear in both).

    Imported lazily: this keeps :mod:`mandol.core` free of an import-time
    dependency on the compatibility layer, which exists only to translate
    artifact vocabulary.
    """
    from ..compat.tower_space import SpaceRole, TowerSpaceMap

    spaces = meta.get("memory_spaces") or {}
    try:
        space_map = TowerSpaceMap.from_semantic_map_meta(meta)
        descriptors = space_map.descriptors()
    except Exception:  # pragma: no cover - malformed meta; fall back to no attribution
        return {}

    out: Dict[str, Tuple[Optional[str], Optional[str]]] = {}

    def _fill(desc) -> None:
        layer = desc.layer.value if desc.layer is not None else None
        tower = desc.tower.value
        for uid in (spaces.get(desc.name) or {}).get("unit_uids") or []:
            out.setdefault(str(uid), (tower, layer))

    for desc in descriptors:
        if desc.role is SpaceRole.LEAF:
            _fill(desc)
    for desc in descriptors:
        if desc.role is not SpaceRole.LEAF:
            _fill(desc)
    return out
