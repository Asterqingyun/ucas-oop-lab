"""Sorted-axis index for time-range predicates.

Why a sorted pair instead of a dict
-----------------------------------
A range predicate is a *contiguous slice* of an ordering, not a set membership
test.  Keeping ``(stamps, ids)`` sorted by stamp turns ``[start, end)`` into two
``searchsorted`` calls, and the result is already in posting order for a
:class:`~mandol.query.candidate_set.CandidateSet`.

Resolution is part of the contract, not an implementation detail
---------------------------------------------------------------
Measured on conv-26: 484 hierarchical units share only **55** distinct event
stamps, 223 episodic units share **72**, and 9 entity units share 8.  So a time
predicate cannot isolate a single memory -- it selects a *bucket*, and the finest
bucket available is one conversation session.

:meth:`TimeIndex.resolution` reports ``units`` vs ``distinct`` per axis so a plan
can say "this predicate is nearly useless on this axis" instead of silently
returning 419 rows.  Returning a big set is not a bug; pretending it is selective
would be.

Half-open on both ends
----------------------
``[start, end)`` with ``searchsorted(..., side="left")`` on both bounds.  This
matches :class:`~mandol.query.constraints.TimeRange`; a closed right end would
silently double-count the boundary and make adjacent windows overlap.

Timestamp representation
------------------------
Stamps are converted with ``int(dt.timestamp())`` -- the same conversion
``InMemoryConstraintContext`` has always used.  Naive datetimes are therefore
interpreted in the process's local zone, but since the indexed stamps *and* the
query bounds go through the identical function, ordering stays consistent.  A
naive/aware mix would raise ``TypeError`` on comparison, which
:func:`~mandol.core.time_fields.parse_time` prevents by stripping ``tzinfo``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .policies import TimeAxis

__all__ = ["AxisResolution", "TimeIndex"]


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


@dataclass(frozen=True)
class AxisResolution:
    """How much a single axis can discriminate.

    ``distinct == units`` means every unit has its own stamp (a real timeline).
    ``distinct << units`` means the axis is bucketed and a range predicate can
    only choose between buckets.
    """

    units: int
    distinct: int

    @property
    def is_degenerate(self) -> bool:
        """True when fewer than two distinct stamps exist (no ordering to use)."""
        return self.distinct < 2

    @property
    def compression(self) -> float:
        """``units / distinct`` -- how many units share the average stamp."""
        return self.units / self.distinct if self.distinct else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "units": self.units,
            "distinct": self.distinct,
            "compression": round(self.compression, 3),
            "degenerate": self.is_degenerate,
        }


@dataclass(frozen=True)
class TimeIndex:
    """Per-axis sorted ``(stamps, ids)`` arrays.

    Attributes:
        ids: ``axis -> int64 ids``, ordered by ``stamps``.
        stamps: ``axis -> int64 epoch seconds``, ascending.
        registered: axes that were declared, even if empty.  An axis absent here
            is *not available* and lookups return ``None``; an axis present but
            empty means "available, no unit has a stamp on it".  Keeping these
            apart is what lets ``MissingPolicy`` behave differently from "no
            match".

    ``known`` / ``distinct_stamps`` are *derived* caches filled by :meth:`build`.
    Both answer a question about the *whole* axis, so they cannot change until
    the index is rebuilt -- recomputing them per lookup (as ``np.unique(ids)``
    used to) made every ``AttrCond``-style "capability present?" probe and every
    ``resolution()`` call O(n log n) on an index that was already final.
    """

    ids: Mapping[TimeAxis, np.ndarray] = field(default_factory=dict)
    stamps: Mapping[TimeAxis, np.ndarray] = field(default_factory=dict)
    registered: frozenset = field(default_factory=frozenset)
    known: Mapping[TimeAxis, np.ndarray] = field(default_factory=dict)
    distinct_stamps: Mapping[TimeAxis, int] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        event_times: Optional[Mapping[str, datetime]] = None,
        record_times: Optional[Mapping[str, datetime]] = None,
        uid_to_int_id: Optional[Mapping[str, int]] = None,
        axes: Optional[Iterable[TimeAxis]] = None,
    ) -> "TimeIndex":
        """Build both axes.

        ``axes`` defaults to every :class:`TimeAxis` member, so both are always
        registered.  That is deliberate: an unregistered axis makes ``TimeRange``
        take the "capability absent" branch, which is a different query answer
        from "the axis exists but nothing is on it".
        """
        uid_to_int = uid_to_int_id or {}
        mappings: Dict[TimeAxis, Mapping[str, datetime]] = {
            TimeAxis.EVENT: event_times or {},
            TimeAxis.RECORD: record_times or {},
        }
        wanted = tuple(axes) if axes is not None else tuple(TimeAxis)

        ids_out: Dict[TimeAxis, np.ndarray] = {}
        stamps_out: Dict[TimeAxis, np.ndarray] = {}
        known_out: Dict[TimeAxis, np.ndarray] = {}
        distinct_out: Dict[TimeAxis, int] = {}
        for axis in wanted:
            pairs: List[Tuple[int, int]] = []
            for uid, stamp in mappings[axis].items():
                int_id = uid_to_int.get(str(uid))
                if int_id is None or stamp is None:
                    continue
                pairs.append((_epoch(stamp), int(int_id)))
            if pairs:
                pairs.sort()
                stamps_arr = np.asarray([s for s, _ in pairs], dtype=np.int64)
                ids_arr = np.asarray([i for _, i in pairs], dtype=np.int64)
            else:
                stamps_arr = np.empty(0, dtype=np.int64)
                ids_arr = np.empty(0, dtype=np.int64)
            stamps_out[axis] = stamps_arr
            ids_out[axis] = ids_arr
            # Derived once, here, where the arrays are already in hand.
            known_out[axis] = (
                np.unique(ids_arr) if ids_arr.size else np.empty(0, dtype=np.int64)
            )
            distinct_out[axis] = int(np.unique(stamps_arr).size)

        return cls(
            ids=ids_out,
            stamps=stamps_out,
            registered=frozenset(wanted),
            known=known_out,
            distinct_stamps=distinct_out,
        )

    # -- lookups -----------------------------------------------------------

    def is_registered(self, axis: TimeAxis) -> bool:
        return axis in self.registered

    def known_ids(self, axis: TimeAxis) -> Optional[np.ndarray]:
        """ids carrying a stamp on ``axis``; ``None`` when the axis is absent."""
        if axis not in self.registered:
            return None
        cached = self.known.get(axis)
        if cached is not None:
            return cached
        # Hand-constructed index (no ``build``): derive, but do not pretend the
        # cache exists -- mutating a frozen dataclass here would be a lie about
        # immutability, and these instances are test fixtures, not hot paths.
        ids = self.ids.get(axis)
        if ids is None or ids.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.unique(ids)

    def range_ids(
        self,
        axis: TimeAxis,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Optional[np.ndarray]:
        """ids with ``start <= stamp < end``; ``None`` when the axis is absent."""
        if axis not in self.registered:
            return None
        stamps = self.stamps.get(axis)
        ids = self.ids.get(axis)
        if stamps is None or stamps.size == 0 or ids is None:
            return np.empty(0, dtype=np.int64)

        lo = 0 if start is None else int(np.searchsorted(stamps, _epoch(start), side="left"))
        hi = stamps.size if end is None else int(np.searchsorted(stamps, _epoch(end), side="left"))
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        return np.unique(ids[lo:hi])

    def bounds(self, axis: TimeAxis) -> Tuple[Optional[int], Optional[int]]:
        """``(min, max)`` epoch seconds on the axis, or ``(None, None)``."""
        stamps = self.stamps.get(axis)
        if stamps is None or stamps.size == 0:
            return (None, None)
        return (int(stamps[0]), int(stamps[-1]))

    def resolution(self, axis: TimeAxis) -> AxisResolution:
        """Units vs distinct stamps -- how much a range predicate can discriminate."""
        stamps = self.stamps.get(axis)
        if stamps is None:
            return AxisResolution(units=0, distinct=0)
        if stamps.size == 0:
            return AxisResolution(units=0, distinct=0)
        distinct = self.distinct_stamps.get(axis)
        if distinct is None:
            distinct = int(np.unique(stamps).size)
        return AxisResolution(units=int(stamps.size), distinct=int(distinct))

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.ids.values()) + sum(
            a.nbytes for a in self.stamps.values()
        )

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        parts = []
        for axis in sorted(self.registered, key=lambda a: a.value):
            res = self.resolution(axis)
            parts.append(f"{axis.value}:{res.units}/{res.distinct}")
        return f"TimeIndex({', '.join(parts)})"
