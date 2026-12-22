"""The evaluation context a constraint sees, plus a pure-Python implementation.

Why a protocol rather than a direct ``SemanticMap`` dependency
--------------------------------------------------------------
Constraints must be unit-testable without ``faiss`` / ``rustworkx`` / models
loaded.  Everything a predicate needs is three *lookup* capabilities:

* **attribute** — which units have this attribute, and which of them match a value;
* **time** — which units carry this axis, and which fall in a range;
* **graph** — which uids are neighbours of a seed.

Returning ``None`` from a lookup means *"this capability is not available here"*,
which is deliberately different from *"available and matched nothing"* (empty
array).  The distinction drives :class:`~mandol.query.policies.MissingPolicy`:

===============  ==========================  ===============================
lookup result    meaning                     effect on ``AttrCond``/``TimeRange``
===============  ==========================  ===============================
``None``         capability absent           policy decides (see below)
empty array      capability present, 0 hits  no units match
non-empty array  capability present, n hits  those units match
===============  ==========================  ===============================

When the capability is absent, ``MissingPolicy.EXCLUDE`` yields "nothing matches"
and ``MissingPolicy.KEEP`` yields "everything matches" — the query says which.

``InMemoryConstraintContext`` is a small reference implementation used by the
tests and by any caller that already holds plain Python data (small graphs,
cold start, fixtures).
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
    Protocol,
    Sequence,
    runtime_checkable,
)

import numpy as np

from .attr_index import AttributeIndex
from .policies import TimeAxis
from .time_index import TimeIndex

__all__ = [
    "ConstraintContext",
    "ConstraintEvaluationError",
    "InMemoryConstraintContext",
]


class ConstraintEvaluationError(RuntimeError):
    """Raised when a constraint cannot be evaluated at all.

    Used for *missing capability* rather than *no match*: e.g. a ``GraphHop``
    against a context that has no graph.  Silently returning an empty set would
    make "the graph is unavailable" indistinguishable from "the seed has no
    neighbours", which is exactly the kind of silent degradation the predicate
    layer exists to prevent.
    """


@runtime_checkable
class ConstraintContext(Protocol):
    """What a :class:`~mandol.query.constraints.Constraint` may rely on."""

    #: Size of the whole memory (the universe a ``CandidateSet`` ranges over).
    @property
    def total_units(self) -> int:  # pragma: no cover - protocol
        ...

    def int_ids_for_uids(self, uids: Iterable[str]) -> np.ndarray:  # pragma: no cover
        """Map public uids to internal int_ids (unknown uids are dropped)."""
        ...

    def uids_for_int_ids(self, int_ids: Iterable[int]) -> List[str]:  # pragma: no cover
        """Map internal int_ids back to public uids."""
        ...

    def attr_known_ids(self, attr: str) -> Optional[np.ndarray]:  # pragma: no cover
        """int_ids of units that carry ``attr``; ``None`` when not indexed."""
        ...

    def attr_match_ids(self, attr: str, value: Any) -> Optional[np.ndarray]:  # pragma: no cover
        """int_ids whose ``attr`` equals ``value``; ``None`` when not indexed."""
        ...

    def time_known_ids(self, axis: TimeAxis) -> Optional[np.ndarray]:  # pragma: no cover
        """int_ids of units carrying a value on ``axis``; ``None`` when unindexed."""
        ...

    def time_range_ids(
        self, axis: TimeAxis, start: Optional[datetime], end: Optional[datetime]
    ) -> Optional[np.ndarray]:  # pragma: no cover
        """int_ids in ``[start, end)``; ``None`` when the axis is unindexed."""
        ...

    def graph_neighbor_uids(
        self,
        seed_uid: str,
        rel_types: Optional[FrozenSet[str]],
        hops: int,
        direction: str,
        max_neighbors_per_hop: Optional[int],
    ) -> Optional[List[str]]:  # pragma: no cover
        """Neighbour uids of ``seed_uid``; ``None`` when no graph is available."""
        ...


# ---------------------------------------------------------------------------
# reference implementation
# ---------------------------------------------------------------------------

NeighborFn = Callable[[str, Optional[FrozenSet[str]], int, str, Optional[int]], List[str]]
"""``(seed_uid, rel_types, hops, direction, max_neighbors_per_hop) -> uids``.

The cap is part of the **contract**, not a suggestion: :class:`GraphHop` declares
``max_neighbors_per_hop`` precisely so an unbounded fan-out cannot flood the
candidate set.  Passing it in and then ignoring it (which is what a 4-argument
``NeighborFn`` forced) makes the field a decoration -- measured on conv-26, a
3-hop walk from one hub returned 483 units against a declared cap of 50.

``None`` means "no cap".  A walker that receives ``None`` must expand without
truncating; a walker that receives an int must apply it per hop, deterministically.
"""


@dataclass
class InMemoryConstraintContext:
    """Plain-dict reference context.

    Args:
        uids: Every uid in the memory, in a stable order.  ``int_id`` is the
            position in this sequence.
        attributes: ``attr -> {uid: value}``.  A key that is *absent* means the
            attribute is not indexed at all (lookups return ``None``); a present
            key with no entry for a uid means that uid does not carry it.
        event_times: ``uid -> datetime`` on the event axis.
        record_times: ``uid -> datetime`` on the record axis.
        neighbor_fn: Optional graph accessor; without it every ``GraphHop``
            raises :class:`ConstraintEvaluationError`.
    """

    uids: Sequence[str]
    attributes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    event_times: Mapping[str, datetime] = field(default_factory=dict)
    record_times: Mapping[str, datetime] = field(default_factory=dict)
    neighbor_fn: Optional[NeighborFn] = None

    _uid_to_id: Dict[str, int] = field(init=False, repr=False, default_factory=dict)
    _attr_index: AttributeIndex = field(init=False, repr=False, default_factory=AttributeIndex)
    _time_index: TimeIndex = field(init=False, repr=False, default_factory=TimeIndex)

    def __post_init__(self) -> None:
        self._uid_to_id = {str(u): i for i, u in enumerate(self.uids)}

        rows = (
            (uid, {attr: value})
            for attr, per_uid in self.attributes.items()
            for uid, value in per_uid.items()
        )
        self._attr_index = AttributeIndex.build(rows, self._uid_to_id)
        self._time_index = TimeIndex.build(
            event_times=self.event_times,
            record_times=self.record_times,
            uid_to_int_id=self._uid_to_id,
        )

    # -- protocol -----------------------------------------------------------

    @property
    def total_units(self) -> int:
        return len(self.uids)

    def int_ids_for_uids(self, uids: Iterable[str]) -> np.ndarray:
        ids = [self._uid_to_id[str(u)] for u in uids if str(u) in self._uid_to_id]
        return np.unique(np.asarray(ids, dtype=np.int64)) if ids else np.empty(0, np.int64)

    def uids_for_int_ids(self, int_ids: Iterable[int]) -> List[str]:
        return [self.uids[int(i)] for i in int_ids]

    def attr_known_ids(self, attr: str) -> Optional[np.ndarray]:
        return self._attr_index.known_ids(attr)

    def attr_match_ids(self, attr: str, value: Any) -> Optional[np.ndarray]:
        return self._attr_index.match_ids(attr, value)

    def time_known_ids(self, axis: TimeAxis) -> Optional[np.ndarray]:
        return self._time_index.known_ids(axis)

    def time_range_ids(
        self, axis: TimeAxis, start: Optional[datetime], end: Optional[datetime]
    ) -> Optional[np.ndarray]:
        return self._time_index.range_ids(axis, start, end)

    def graph_neighbor_uids(
        self,
        seed_uid: str,
        rel_types: Optional[FrozenSet[str]],
        hops: int,
        direction: str,
        max_neighbors_per_hop: Optional[int],
    ) -> Optional[List[str]]:
        if self.neighbor_fn is None:
            return None
        return list(
            self.neighbor_fn(seed_uid, rel_types, hops, direction, max_neighbors_per_hop)
        )
