"""``CandidateSet`` — the value object every constraint evaluates to.

Two design points worth stating explicitly, because they are what makes the
predicate layer composable:

**One representation, three consumers.**
The set is held as a *sorted, unique ``int64`` array of memory int_ids*, which is
exactly the shape the three index families already consume:

===================  ==================================================
consumer             usage
===================  ==================================================
FAISS                ``faiss.IDSelectorBatch(cs.int_ids)`` -> ``SearchParameters.sel``
BM25 / SPLADE        inverted-posting trimming
exact scan           direct array iteration
===================  ==================================================

**Null objects, not ``Optional``.**
``CandidateSet.full(n)`` and ``CandidateSet.empty()`` exist so a recursive
evaluation never has to special-case "no constraint yet": ``AND`` starts from
``full`` and intersects, ``OR`` starts from ``empty`` and unions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .context import ConstraintContext

__all__ = ["CandidateSet"]

_EMPTY = np.empty(0, dtype=np.int64)


def _canonical(int_ids: Any) -> np.ndarray:
    """Coerce to a sorted, unique ``int64`` array (the class invariant)."""
    if isinstance(int_ids, np.ndarray) and int_ids.dtype == np.int64 and int_ids.ndim == 1:
        arr = int_ids
    else:
        arr = np.asarray(list(int_ids) if not isinstance(int_ids, np.ndarray) else int_ids)
        arr = arr.reshape(-1)
        if arr.size == 0:
            return _EMPTY
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"CandidateSet expects integer ids, got dtype {arr.dtype}")
        arr = arr.astype(np.int64, copy=False)
    if arr.size == 0:
        return _EMPTY
    # np.unique sorts and de-duplicates in one pass
    return np.unique(arr)


@dataclass(frozen=True, eq=False)
class CandidateSet:
    """An immutable set of memory int_ids drawn from a fixed universe.

    Attributes:
        int_ids: Sorted, unique ``int64`` ids. Guaranteed by ``__post_init__``.
        universe_size: Size of the whole memory, used to compute selectivity and
            to build complements.

    Invariants enforced on construction:
        * ``int_ids`` is 1-D ``int64``, sorted ascending, duplicate free;
        * every id is in ``[0, universe_size)``;
        * ``universe_size >= 0``.
    """

    int_ids: np.ndarray
    universe_size: int

    def __post_init__(self) -> None:
        universe = int(self.universe_size)
        if universe < 0:
            raise ValueError(f"universe_size must be >= 0, got {universe}")
        ids = _canonical(self.int_ids)
        if ids.size:
            if int(ids[0]) < 0:
                raise ValueError("CandidateSet ids must be non-negative")
            if int(ids[-1]) >= universe:
                raise ValueError(
                    f"CandidateSet id {int(ids[-1])} is outside universe of size {universe}"
                )
        object.__setattr__(self, "int_ids", ids)
        object.__setattr__(self, "universe_size", universe)

    # -- construction -------------------------------------------------------

    @classmethod
    def full(cls, universe_size: int) -> "CandidateSet":
        """Null object for "no narrowing yet" — used as the ``AND`` seed."""
        universe = int(universe_size)
        return cls(np.arange(universe, dtype=np.int64), universe)

    @classmethod
    def empty(cls, universe_size: int = 0) -> "CandidateSet":
        """Null object for "nothing matches" — used as the ``OR`` seed."""
        return cls(_EMPTY, int(universe_size))

    @classmethod
    def from_int_ids(cls, int_ids: Iterable[int], universe_size: int) -> "CandidateSet":
        return cls(np.asarray(list(int_ids), dtype=np.int64) if not isinstance(int_ids, np.ndarray) else int_ids,
                   universe_size)

    @classmethod
    def from_uids(cls, ctx: "ConstraintContext", uids: Iterable[str]) -> "CandidateSet":
        """Convenience: resolve public uids through the context and wrap them."""
        return cls(ctx.int_ids_for_uids(uids), ctx.total_units)

    # -- inspection ---------------------------------------------------------

    @property
    def size(self) -> int:
        return int(self.int_ids.size)

    def is_empty(self) -> bool:
        return self.int_ids.size == 0

    def is_full(self) -> bool:
        return self.size == self.universe_size

    @property
    def selectivity(self) -> float:
        """``|S| / |U|`` — the filter ratio ``rho`` used for execution routing."""
        if self.universe_size <= 0:
            return 0.0
        return self.size / float(self.universe_size)

    def contains(self, int_id: int) -> bool:
        key = int(int_id)
        if self.is_empty():
            return False
        pos = int(np.searchsorted(self.int_ids, key))
        return pos < self.size and int(self.int_ids[pos]) == key

    def to_uids(self, ctx: "ConstraintContext") -> list[str]:
        return ctx.uids_for_int_ids(self.int_ids)

    # -- set algebra --------------------------------------------------------

    def _check_universe(self, other: "CandidateSet") -> None:
        if other.universe_size != self.universe_size:
            raise ValueError(
                f"cannot combine CandidateSets over different universes "
                f"({self.universe_size} vs {other.universe_size})"
            )

    def intersect(self, other: "CandidateSet") -> "CandidateSet":
        """Intersection. ``S ∩ full == S``; ``S ∩ empty == empty``."""
        self._check_universe(other)
        if self.is_empty() or other.is_empty():
            return CandidateSet.empty(self.universe_size)
        if other.is_full():
            return self
        if self.is_full():
            return other
        return CandidateSet(
            np.intersect1d(self.int_ids, other.int_ids, assume_unique=True),
            self.universe_size,
        )

    def union(self, other: "CandidateSet") -> "CandidateSet":
        """Union. ``S ∪ empty == S``; ``S ∪ full == full``."""
        self._check_universe(other)
        if other.is_empty():
            return self
        if self.is_empty():
            return other
        if self.is_full() or other.is_full():
            return CandidateSet.full(self.universe_size)
        return CandidateSet(
            np.union1d(self.int_ids, other.int_ids),
            self.universe_size,
        )

    def complement(self) -> "CandidateSet":
        """``U \\ S``."""
        if self.is_empty():
            return CandidateSet.full(self.universe_size)
        if self.is_full():
            return CandidateSet.empty(self.universe_size)
        return CandidateSet(
            np.setdiff1d(
                np.arange(self.universe_size, dtype=np.int64),
                self.int_ids,
                assume_unique=True,
            ),
            self.universe_size,
        )

    def difference(self, other: "CandidateSet") -> "CandidateSet":
        """``S \\ T``."""
        self._check_universe(other)
        if self.is_empty() or other.is_empty():
            return self
        if other.is_full():
            return CandidateSet.empty(self.universe_size)
        return CandidateSet(
            np.setdiff1d(self.int_ids, other.int_ids, assume_unique=True),
            self.universe_size,
        )

    # -- dunder -------------------------------------------------------------

    def __len__(self) -> int:
        return self.size

    def __iter__(self):
        return iter(self.int_ids)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CandidateSet):
            return NotImplemented
        return (
            self.universe_size == other.universe_size
            and np.array_equal(self.int_ids, other.int_ids)
        )

    def __hash__(self) -> int:
        # id array is small and immutable in practice; hash on the tuple form
        return hash((self.universe_size, self.int_ids.tobytes()))

    def __repr__(self) -> str:
        return (f"CandidateSet(size={self.size}, universe={self.universe_size}, "
                f"selectivity={self.selectivity:.4f})")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "universe_size": self.universe_size,
            "selectivity": round(self.selectivity, 6),
        }


def universe_of(*sets: CandidateSet) -> int:
    """Return the shared universe size, raising when the sets disagree."""
    if not sets:
        raise ValueError("universe_of() needs at least one CandidateSet")
    universe = sets[0].universe_size
    for s in sets[1:]:
        if s.universe_size != universe:
            raise ValueError("candidate sets belong to different universes")
    return universe
