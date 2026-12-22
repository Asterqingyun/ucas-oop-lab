"""Postings index over discrete attributes.

What this buys over scanning
----------------------------
``AttrCond("entity_type", "PERSON")`` must answer "which int_ids have this
value" without touching 1 390 payloads.  A postings list per ``(attr, value)``
turns that into one dict lookup plus a pre-sorted ``int64`` array, which is also
exactly the shape a :class:`~mandol.query.candidate_set.CandidateSet` wants.

Two lookups, deliberately distinct
----------------------------------
:meth:`AttributeIndex.known_ids` and :meth:`AttributeIndex.match_ids` answer
different questions and both are needed:

* ``known_ids(attr)`` -- "who carries this attribute at all".  A unit absent from
  it is *unknown*, not "different", which is what
  :class:`~mandol.query.policies.MissingPolicy` decides about.
* ``match_ids(attr, value)`` -- "who carries exactly this value".

Both return ``None`` when the attribute is not indexed at all, which callers must
read as "capability absent", never as "no matches".

Hub-inherited attributes (the entity-tower case)
----------------------------------------------
In the entity tower ``entity_type`` is a *hub-level* attribute that every
``evidence_mention`` inherits through ``MENTION_OF``: measured on conv-26, all
270 hubs have exactly one ``entity_type`` across their mentions, so indexing the
attribute on every mention would store the same value 680 times and, worse, make
``GraphHop(hub) ∧ AttrCond(entity_type)`` look like it filters when it does not.

:meth:`AttributeIndex.inherit` therefore lets the postings be built on the hub and
expanded through the graph once, at build time.  The query result is identical;
the storage is not.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

__all__ = ["AttributeIndex"]

#: ``attribute -> {value: int64 posting list}``
Postings = Dict[str, Dict[Any, np.ndarray]]


def _sorted_ids(ids: Iterable[int]) -> np.ndarray:
    """Deduplicated, ascending ``int64`` array -- the postings invariant."""
    if not ids:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.asarray(list(ids), dtype=np.int64))


@dataclass(frozen=True)
class AttributeIndex:
    """Immutable postings over discrete attributes.

    Attributes:
        postings: ``attr -> {value: sorted int64 ids}``.
        known: ``attr -> sorted int64 ids`` carrying a non-``None`` value.
        inherited_from: ``attr -> source attribute`` for attributes built by
            :meth:`inherit`; purely diagnostic, so a plan can explain where a
            posting came from.
    """

    postings: Mapping[str, Mapping[Any, np.ndarray]] = field(default_factory=dict)
    known: Mapping[str, np.ndarray] = field(default_factory=dict)
    inherited_from: Mapping[str, str] = field(default_factory=dict)

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        rows: Iterable[Tuple[str, Mapping[str, Any]]],
        uid_to_int_id: Mapping[str, int],
    ) -> "AttributeIndex":
        """Build from ``(uid, {attr: value})`` rows.

        ``None`` values are treated as "carries no value", and uids missing from
        ``uid_to_int_id`` are dropped -- both are "unknown", not "no match".
        """
        buckets: Dict[str, Dict[Any, List[int]]] = {}
        known: Dict[str, List[int]] = {}
        for uid, attrs in rows:
            int_id = uid_to_int_id.get(str(uid))
            if int_id is None or not attrs:
                continue
            for attr, value in attrs.items():
                if value is None:
                    continue
                per_value = buckets.setdefault(str(attr), {})
                try:
                    per_value.setdefault(value, []).append(int(int_id))
                except TypeError as exc:  # unhashable value
                    raise TypeError(
                        f"attribute {attr!r} has an unhashable value {value!r}; "
                        "only scalar attribute values can be indexed"
                    ) from exc
                known.setdefault(str(attr), []).append(int(int_id))

        postings = {
            attr: {value: _sorted_ids(ids) for value, ids in per_value.items()}
            for attr, per_value in buckets.items()
        }
        known_arr = {attr: _sorted_ids(ids) for attr, ids in known.items()}
        return cls(postings=postings, known=known_arr)

    def inherit(
        self,
        derived_attr: str,
        source_attr: str,
        expander: Callable[[Any], Iterable[str]],
        uid_to_int_id: Mapping[str, int],
    ) -> "AttributeIndex":
        """Add ``derived_attr`` whose values are inherited from ``source_attr``.

        ``expander(value)`` yields the uids that inherit that value -- for the
        entity tower it is "the mentions of every hub carrying this
        ``entity_type``".  The postings are materialised once here so that query
        evaluation stays a pure lookup.

        The source attribute must already be indexed; this is a build-time
        operation, not a query-time one.
        """
        if source_attr not in self.postings:
            raise KeyError(f"cannot inherit from unindexed attribute {source_attr!r}")

        derived: Dict[Any, List[int]] = {}
        known: List[int] = []
        for value, source_ids in self.postings[source_attr].items():
            collected: List[int] = []
            for uid in expander(value):
                int_id = uid_to_int_id.get(str(uid))
                if int_id is not None:
                    collected.append(int(int_id))
            if not collected:
                continue
            derived[value] = collected
            known.extend(collected)

        postings = dict(self.postings)
        postings[derived_attr] = {v: _sorted_ids(ids) for v, ids in derived.items()}
        known_map = dict(self.known)
        known_map[derived_attr] = _sorted_ids(known)
        inherited = dict(self.inherited_from)
        inherited[derived_attr] = source_attr
        return AttributeIndex(
            postings=postings, known=known_map, inherited_from=inherited
        )

    # -- lookups -----------------------------------------------------------

    def is_indexed(self, attr: str) -> bool:
        return attr in self.postings

    def match_ids(self, attr: str, value: Any) -> Optional[np.ndarray]:
        """ids whose ``attr == value``; ``None`` when ``attr`` is not indexed."""
        per_value = self.postings.get(attr)
        if per_value is None:
            return None
        try:
            hit = per_value.get(value)
        except TypeError:  # unhashable probe value can never match a scalar index
            return np.empty(0, dtype=np.int64)
        return hit if hit is not None else np.empty(0, dtype=np.int64)

    def known_ids(self, attr: str) -> Optional[np.ndarray]:
        """ids carrying ``attr``; ``None`` when ``attr`` is not indexed."""
        return self.known.get(attr)

    def values(self, attr: str) -> List[Any]:
        """Distinct values of ``attr``, most frequent first."""
        per_value = self.postings.get(attr) or {}
        return [v for v, _c in self.histogram(attr).most_common()]

    def histogram(self, attr: str) -> Counter:
        """``value -> posting size``; empty when the attribute is not indexed."""
        per_value = self.postings.get(attr) or {}
        return Counter({value: int(ids.size) for value, ids in per_value.items()})

    def cardinality(self, attr: str) -> int:
        """Number of distinct values, or ``0`` when the attribute is not indexed."""
        return len(self.postings.get(attr) or {})

    def attributes(self) -> List[str]:
        return sorted(self.postings)

    def nbytes(self) -> int:
        """Approximate resident size, for planning reports."""
        total = 0
        for per_value in self.postings.values():
            for ids in per_value.values():
                total += ids.nbytes
        for ids in self.known.values():
            total += ids.nbytes
        return total

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        specs = ", ".join(f"{a}({self.cardinality(a)})" for a in self.attributes())
        return f"AttributeIndex({specs})"
