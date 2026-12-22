"""Production :class:`~mandol.query.context.ConstraintContext` over live memory.

From ``MemoryUnit`` objects to constraint answers
------------------------------------------------
The predicate layer needs three lookups (attribute / time / graph).  This module
implements them over the objects a loaded ``SemanticMap`` already holds, reading
the V8 slots ``event_time`` / ``record_time`` directly rather than re-parsing
payloads per query.

The universe must be dense -- and the map's int_ids are not
----------------------------------------------------------
``CandidateSet.full(n)`` is ``arange(n)`` and ``complement()`` is
``arange(universe) \\ self``.  That makes the universe a *dense* id space by
construction.  But ``SemanticMap`` allocates int_ids monotonically and never
reuses them, so after any deletion the live id space has holes.  Using
``max(int_id) + 1`` as the universe would therefore make every complement
contain ids that no unit owns, and ``to_uids()`` would fail on them.

So this context builds its own **dense remapping** (``dense_id = position in the
unit sequence``) and translates on the way in and out.  Constraint evaluation
never sees a sparse id, and ``CandidateSet`` arithmetic stays correct.

Freshness
---------
``CandidateSet`` answers must not outlive the data they were computed from.  If a
``version_source`` is supplied, its ``_data_version`` attribute is polled on each
lookup and the two indexes are rebuilt when it changes.  Without one the context
is static, which is what tests and one-shot scripts want.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
)

import numpy as np

from .attr_index import AttributeIndex
from .context import ConstraintEvaluationError, NeighborFn
from .policies import TimeAxis
from .time_index import TimeIndex

__all__ = [
    "DEFAULT_ATTRIBUTES",
    "SemanticMemoryContext",
    "default_attribute_getter",
    "structural_neighbor_fn",
]

#: Attributes discovered to be genuinely space-subdividing in the shipped
#: artifact (round-8 coverage probe).  Order is documentation only.
#:
#: ``speaker`` (P5) is the one addition since that probe.  It is carried by every
#: L0 dialogue unit in **both** ``raw_data`` and ``metadata`` of the shipped
#: snapshot (211 + 208 units in conv-26), yet it was not in this tuple -- so a
#: ``AttrCond("speaker", ...)`` evaluated to the **empty** candidate set with no
#: error, because :class:`~mandol.query.context.MissingPolicy` defaults to
#: ``EXCLUDE`` and an unindexed attribute is indistinguishable from "no unit has
#: this value".  That silence is what made the omission invisible: the attribute
#: is the only filter a LoCoMo question yields from its own text, so the whole
#: question-derived condition class was dead while looking merely unsupported.
#:
#: It is **not** mirrored into ``tools/build_constraint_queries.ATTRIBUTE_SOURCES``
#: on purpose: that table is *enumerated* by the offline query generator, and
#: adding it there grew the E1a/E1b/E2 query set from 70 to 72 rows.  Runtime
#: vocabulary and offline generator vocabulary are allowed to differ; see the
#: note next to that table.
DEFAULT_ATTRIBUTES = (
    "memory_level",
    "content_type",
    "summary_type",
    "is_structured",
    "entity_type",
    "node_type",
    "fact_type",
    "memory_type",
    "speaker",
)

#: Scalar-only guard: a container value is not a discrete filter dimension.
_SCALARS = (str, int, float, bool)


def default_attribute_getter(unit: Any) -> Dict[str, Any]:
    """Read the known filter attributes off a unit, ``raw_data`` first.

    ``raw_data`` is preferred over ``metadata`` because that is where the
    builders put them; ``metadata`` is the fallback for units produced by other
    paths.  Non-scalar values are skipped: a list/dict cannot be a postings key.
    """
    raw = getattr(unit, "raw_data", None) or {}
    meta = getattr(unit, "metadata", None) or {}
    out: Dict[str, Any] = {}
    for attr in DEFAULT_ATTRIBUTES:
        value = raw.get(attr)
        if value is None:
            value = meta.get(attr)
        if isinstance(value, _SCALARS):
            out[attr] = value
    return out


def _uid_of(unit: Any) -> str:
    uid = getattr(unit, "uid", None)
    if uid is None and isinstance(unit, (tuple, list)) and len(unit) >= 1:
        uid = unit[0]
    if uid is None:
        raise ValueError(f"cannot determine uid of {unit!r}")
    return str(uid)


@dataclass
class SemanticMemoryContext:
    """``ConstraintContext`` backed by ``MemoryUnit`` objects.

    Args:
        units: Every unit in the memory, in a stable order.  The **position** is
            the dense int_id used throughout the predicate layer.
        attribute_getter: ``unit -> {attr: scalar}``; defaults to
            :func:`default_attribute_getter`.
        attributes: Optional explicit ``attr -> {uid: value}`` overriding the
            getter for specific attributes.
        neighbor_fn: Optional graph accessor.  Without it ``GraphHop`` raises
            :class:`~mandol.query.context.ConstraintEvaluationError` -- the
            capability is *absent*, which must not look like "no neighbours".
        version_source: Optional object exposing ``_data_version``; indexes are
            rebuilt when it changes.
    """

    units: List[Any] = field(default_factory=list)
    attribute_getter: Callable[[Any], Mapping[str, Any]] = default_attribute_getter
    attributes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    neighbor_fn: Optional[NeighborFn] = None
    version_source: Any = None

    _dense_to_uid: List[str] = field(init=False, repr=False, default_factory=list)
    _uid_to_dense: Dict[str, int] = field(init=False, repr=False, default_factory=dict)
    _attr_index: AttributeIndex = field(init=False, repr=False, default_factory=AttributeIndex)
    _time_index: TimeIndex = field(init=False, repr=False, default_factory=TimeIndex)
    _built_version: Optional[int] = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self.units = list(self.units)
        self._rebuild()
        self._built_version = self._current_version()

    # -- construction helpers ---------------------------------------------

    @classmethod
    def from_units(
        cls,
        units: Iterable[Any],
        *,
        attribute_getter: Optional[Callable[[Any], Mapping[str, Any]]] = None,
        attributes: Optional[Mapping[str, Mapping[str, Any]]] = None,
        neighbor_fn: Optional[NeighborFn] = None,
        version_source: Any = None,
    ) -> "SemanticMemoryContext":
        return cls(
            units=list(units),
            attribute_getter=attribute_getter or default_attribute_getter,
            attributes=attributes or {},
            neighbor_fn=neighbor_fn,
            version_source=version_source,
        )

    @classmethod
    def from_semantic_map(
        cls,
        semantic_map: Any,
        *,
        neighbor_fn: Optional[NeighborFn] = None,
        attribute_getter: Optional[Callable[[Any], Mapping[str, Any]]] = None,
        attributes: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "SemanticMemoryContext":
        """Build over a live ``SemanticMap``.

        ``neighbor_fn`` is injected rather than derived: a structural adapter
        needs the graph object, and guessing the graph API here would couple the
        predicate layer to ``rustworkx``.  See :func:`structural_neighbor_fn`.
        """
        units = list((getattr(semantic_map, "memory_units", {}) or {}).values())
        return cls(
            units=units,
            attribute_getter=attribute_getter or default_attribute_getter,
            attributes=attributes or {},
            neighbor_fn=neighbor_fn,
            version_source=semantic_map,
        )

    # -- versioning --------------------------------------------------------

    def _current_version(self) -> Optional[int]:
        if self.version_source is None:
            return None
        return getattr(self.version_source, "_data_version", None)

    def _ensure_fresh(self) -> None:
        current = self._current_version()
        if current != self._built_version:
            self._rebuild()
            self._built_version = current

    def refresh(self) -> None:
        """Force a rebuild regardless of the version stamp."""
        self._rebuild()
        self._built_version = self._current_version()

    def _rebuild(self) -> None:
        # Re-read from the live source when one was supplied.  Without this the
        # unit list would stay a snapshot and a version bump would rebuild the
        # indexes over stale data -- the version check would "work" while the
        # answers stayed wrong.
        live_units = getattr(self.version_source, "memory_units", None)
        if live_units is not None:
            self.units = list(live_units.values())

        self._dense_to_uid = [_uid_of(u) for u in self.units]
        self._uid_to_dense = {uid: i for i, uid in enumerate(self._dense_to_uid)}
        uid_to_int = self._uid_to_dense

        rows: List[tuple] = []
        for unit in self.units:
            uid = _uid_of(unit)
            extracted = dict(self.attribute_getter(unit) or {})
            for attr, per_uid in self.attributes.items():
                if uid in per_uid:
                    extracted[attr] = per_uid[uid]
            if extracted:
                rows.append((uid, extracted))
        self._attr_index = AttributeIndex.build(rows, uid_to_int)

        event_times: Dict[str, datetime] = {}
        record_times: Dict[str, datetime] = {}
        for uid, unit in zip(self._dense_to_uid, self.units):
            stamp = getattr(unit, "event_time", None)
            if isinstance(stamp, datetime):
                event_times[uid] = stamp
            stamp = getattr(unit, "record_time", None)
            if isinstance(stamp, datetime):
                record_times[uid] = stamp
        self._time_index = TimeIndex.build(
            event_times=event_times,
            record_times=record_times,
            uid_to_int_id=uid_to_int,
        )

    # -- protocol ----------------------------------------------------------

    @property
    def total_units(self) -> int:
        self._ensure_fresh()
        return len(self._dense_to_uid)

    def int_ids_for_uids(self, uids: Iterable[str]) -> np.ndarray:
        self._ensure_fresh()
        ids = [self._uid_to_dense[str(u)] for u in uids if str(u) in self._uid_to_dense]
        return np.unique(np.asarray(ids, dtype=np.int64)) if ids else np.empty(0, np.int64)

    def uids_for_int_ids(self, int_ids: Iterable[int]) -> List[str]:
        self._ensure_fresh()
        out: List[str] = []
        for raw in int_ids:
            idx = int(raw)
            if 0 <= idx < len(self._dense_to_uid):
                out.append(self._dense_to_uid[idx])
        return out

    def attr_known_ids(self, attr: str) -> Optional[np.ndarray]:
        self._ensure_fresh()
        return self._attr_index.known_ids(attr)

    def attr_match_ids(self, attr: str, value: Any) -> Optional[np.ndarray]:
        self._ensure_fresh()
        return self._attr_index.match_ids(attr, value)

    def time_known_ids(self, axis: TimeAxis) -> Optional[np.ndarray]:
        self._ensure_fresh()
        return self._time_index.known_ids(axis)

    def time_range_ids(
        self, axis: TimeAxis, start: Optional[datetime], end: Optional[datetime]
    ) -> Optional[np.ndarray]:
        self._ensure_fresh()
        return self._time_index.range_ids(axis, start, end)

    def graph_neighbor_uids(
        self,
        seed_uid: str,
        rel_types: Optional[FrozenSet[str]],
        hops: int,
        direction: str,
        max_neighbors_per_hop: Optional[int] = None,
    ) -> Optional[List[str]]:
        if self.neighbor_fn is None:
            return None
        return list(
            self.neighbor_fn(seed_uid, rel_types, hops, direction, max_neighbors_per_hop)
        )

    # -- diagnostics -------------------------------------------------------

    @property
    def attribute_index(self) -> AttributeIndex:
        self._ensure_fresh()
        return self._attr_index

    @property
    def time_index(self) -> TimeIndex:
        self._ensure_fresh()
        return self._time_index

    def explain(self) -> Dict[str, Any]:
        """What this context can and cannot filter on -- for plans and reports."""
        self._ensure_fresh()
        attributes: Dict[str, Dict[str, Any]] = {}
        for attr in self._attr_index.attributes():
            known = self._attr_index.known_ids(attr)
            attributes[attr] = {
                "cardinality": self._attr_index.cardinality(attr),
                "known": 0 if known is None else int(known.size),
                "inherited_from": self._attr_index.inherited_from.get(attr),
            }
        return {
            "universe": len(self._dense_to_uid),
            "attributes": attributes,
            "time_axes": {
                axis.value: self._time_index.resolution(axis).as_dict()
                for axis in TimeAxis
            },
            "graph": self.neighbor_fn is not None,
            "index_bytes": self._attr_index.nbytes() + self._time_index.nbytes(),
        }

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        return (
            f"SemanticMemoryContext(units={len(self._dense_to_uid)}, "
            f"attrs={len(self._attr_index.attributes())}, "
            f"graph={self.neighbor_fn is not None})"
        )


# ---------------------------------------------------------------------------
# structural graph adapter
# ---------------------------------------------------------------------------

def structural_neighbor_fn(graph: Any) -> NeighborFn:
    """Build a ``neighbor_fn`` from a ``SemanticGraph``'s structural edges.

    ``SemanticGraph.get_successors`` / ``get_predecessors`` discard the edge
    payload, so they cannot honour ``rel_types``.  This adapter walks the same
    ``rx_graph`` itself and filters on the payload's ``type``, which is what
    ``GraphHop(rel_types=...)`` requires.

    Two failure modes are deliberately **not** collapsed into an empty result:

    * no ``rx_graph`` at all -- the graph capability is absent, so this raises
      :class:`~mandol.query.context.ConstraintEvaluationError`.  Returning ``[]``
      would make "the graph isn't loaded" answer exactly like "this seed has no
      neighbours", silently turning a ``GraphHop`` into an empty filter;
    * an unknown seed -- that is a real empty neighbourhood, so ``[]`` is right.

    Note: exercising this needs ``rustworkx``.  The adapter itself is covered by
    ``tests/test_index_layer.py`` against a duck-typed stand-in graph, but a real
    ``SemanticGraph`` is only verified on a machine with the full dependency set;
    treat first use as a smoke test.
    """

    def neighbor_fn(
        seed_uid: str,
        rel_types: Optional[FrozenSet[str]],
        hops: int,
        direction: str,
        max_neighbors_per_hop: Optional[int] = None,
    ) -> List[str]:
        # Read the graph attributes on every call rather than capturing them here:
        # a graph object may be assigned its rx_graph / index maps after this
        # adapter is constructed, and an eagerly captured ``None`` would silently
        # mean "no neighbours, forever".
        rx_graph = getattr(graph, "rx_graph", None)
        if rx_graph is None:
            raise ConstraintEvaluationError(
                "structural_neighbor_fn: the graph object exposes no rx_graph. "
                "This is a missing capability, not an empty neighbourhood."
            )
        uid_to_index = getattr(graph, "_uid_to_index", None) or {}
        index_to_uid = getattr(graph, "_index_to_uid", None) or {}

        start = uid_to_index.get(str(seed_uid))
        if start is None:
            return []

        reverse = direction in ("predecessors", "in", "incoming")
        cap = 0 if max_neighbors_per_hop is None else max(0, int(max_neighbors_per_hop))
        visited = {start}
        frontier = {start}
        ordered: List[str] = []

        for _ in range(max(0, int(hops))):
            discovered: set = set()
            for idx in frontier:
                edges = rx_graph.in_edges(idx) if reverse else rx_graph.out_edges(idx)
                for edge in edges:
                    nxt_idx = edge[0] if reverse else edge[1]
                    if nxt_idx in visited:
                        continue
                    if rel_types is not None:
                        payload = edge[2] if len(edge) > 2 else {}
                        rel = (payload or {}).get("type") if isinstance(payload, Mapping) else None
                        if str(rel) not in rel_types:
                            continue
                    discovered.add(nxt_idx)
            if not discovered:
                break
            # Truncate by *node index* order, before the nodes enter ``visited``:
            # set iteration order is hash-dependent, so truncating in iteration
            # order would make "which neighbours survive the cap" vary between
            # runs and disagree with the offline oracle walker.
            if cap and len(discovered) > cap:
                discovered = set(sorted(discovered)[:cap])
            for idx in sorted(discovered):
                visited.add(idx)
                uid = index_to_uid.get(idx)
                if uid:
                    ordered.append(str(uid))
            frontier = discovered

        return ordered

    return neighbor_fn
