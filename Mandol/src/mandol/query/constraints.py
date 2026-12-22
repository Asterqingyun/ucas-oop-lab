"""Constraint tree: the declarative half of a memory query.

The tree is the *condition*, not the result
-------------------------------------------
A ``Constraint`` says **what to filter**; evaluating it yields a
:class:`~mandol.query.candidate_set.CandidateSet`, which is **what survived**.
The two live on different layers:

============================  =========================================
``Constraint`` / tree         ``CandidateSet``
============================  =========================================
part of the query (input)     output of evaluation
declarative, reusable         materialised, one per evaluation
combines with ``AND/OR/NOT``  combines with ``intersect/union/complement``
============================  =========================================

The nesting works because ``ConstraintSet`` **is itself a ``Constraint``**: a
combination of conditions is still a condition, so it can be evaluated into a set
and intersected by its parent.

    AND(a, b)  ==  a.evaluate(ctx) ∩ b.evaluate(ctx)
    OR (a, b)  ==  a.evaluate(ctx) ∪ b.evaluate(ctx)
    NOT(a)     ==  complement(a.evaluate(ctx))

Scope of P3
-----------
Only the predicates the shipped artifact can actually answer are implemented:

* ``AttrCond`` — equality / set membership on low-cardinality attributes;
* ``TimeRange`` — half-open range on a *named* time axis;
* ``GraphHop`` — neighbour expansion, emitted as a candidate set (never as a
  scoring channel);
* ``ConstraintSet`` / ``Not`` — arbitrary boolean structure.

Ordering comparisons and free-text matching on attributes are deliberately out of
scope: they would need a scan or a different index, and the requirement only asks
for the four low-cardinality attributes (``summary_type`` / ``is_structured`` /
``fact_type`` / ``entity_type``, plus ``node_type`` as discovered later).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable as IterableABC
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, FrozenSet, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .candidate_set import CandidateSet
from .context import ConstraintContext, ConstraintEvaluationError
from .policies import LogicalOp, MissingPolicy, TimeAxis

__all__ = [
    "AttrCond",
    "Constraint",
    "ConstraintSet",
    "GraphHop",
    "Not",
    "TimeRange",
    "all_of",
    "any_of",
]

_SENTINEL = object()


# ---------------------------------------------------------------------------
# abstract
# ---------------------------------------------------------------------------

class Constraint(ABC):
    """A single, evaluable query condition."""

    @abstractmethod
    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        """Return the set of units satisfying this condition."""

    @abstractmethod
    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        """Return an *estimated* ``|matches| / |universe|`` in ``[0, 1]``.

        This is a planning hint, never a correctness input: the value may be
        approximate (see :class:`ConstraintSet`, which assumes independence).
        """

    @abstractmethod
    def describe(self) -> str:
        """Short, stable label used in plans and in per-result hit evidence."""

    # -- composite protocol -------------------------------------------------
    #
    # Two questions every node can answer, so that traversal and classification
    # never have to enumerate the concrete node types:
    #
    #   is_composite  does this node combine other constraints?
    #   children      if so, which ones, in declaration order?
    #
    # Both defaults describe a *leaf*, so ``AttrCond`` / ``TimeRange`` /
    # ``GraphHop`` inherit working behaviour and declare nothing.  A new
    # composite node therefore needs no change here -- and no change to
    # ``walk`` / ``leaves`` below.

    @property
    def is_composite(self) -> bool:
        """Whether this node combines other constraints."""
        return False

    @property
    def children(self) -> Tuple["Constraint", ...]:
        """Direct children in declaration order; empty for leaves."""
        return ()

    # -- traversal / diagnostics -------------------------------------------

    def walk(self) -> Iterator["Constraint"]:
        """Yield every node of this subtree, self first (pre-order).

        The single traversal implementation in the layer: it recurses through
        ``children``, which is why it never mentions a concrete node type.
        """
        yield self
        for child in self.children:
            yield from child.walk()

    def leaves(self) -> List["Constraint"]:
        """Yield the non-composite predicates, i.e. the ones with real cost."""
        return [c for c in self.walk() if not c.is_composite]

    # -- missing-value handling --------------------------------------------

    def unknown_region(self, ctx: ConstraintContext) -> Optional["CandidateSet"]:
        """Units for which this predicate's truth value is *unknown*.

        "Unknown" means the underlying data is simply absent: the unit has no
        value for the attribute (``AttrCond``) or no timestamp on the axis
        (``TimeRange``).  Returns ``None`` when the predicate has no notion of
        missingness -- graph membership, for instance, is always defined.

        This hook is what makes negation explicit rather than accidental: a set
        complement turns every unknown into a match, which silently inflates the
        result and destroys selectivity.
        """
        return None

    def false_region(self, ctx: ConstraintContext) -> "CandidateSet":
        """Units for which this predicate is *definitely false*.

        Under three-valued logic "definitely false" is strictly smaller than
        ``U \\ matches`` whenever part of the universe is unknown.  This is the
        region ``Not`` actually wants.
        """
        result = self.evaluate(ctx).complement()
        unknown = self.unknown_region(ctx)
        if unknown is not None:
            result = result.difference(unknown)
        return result

    # -- composition sugar -------------------------------------------------

    def __and__(self, other: "Constraint") -> "ConstraintSet":
        return all_of(self, other)

    def __or__(self, other: "Constraint") -> "ConstraintSet":
        return any_of(self, other)

    def __invert__(self) -> "Not":
        return Not(self)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.describe()})"


# ---------------------------------------------------------------------------
# leaf predicates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AttrCond(Constraint):
    """Equality / membership test on one attribute.

    ``op`` is ``"eq"`` (``value`` is a scalar) or ``"in"`` (``value`` is a
    sequence).  Both are answered by index lookups, which is why only
    low-cardinality *enumerable* attributes are supported — the artifact indexes
    ``summary_type``, ``is_structured``, ``fact_type``, ``entity_type`` and
    ``node_type``, roughly 35 distinct values in total.

    ``missing`` decides what happens when the attribute is not indexed at all or a
    unit simply has no value for it (see :class:`MissingPolicy`).
    """

    attr: str
    value: Any
    op: str = "eq"
    missing: MissingPolicy = MissingPolicy.EXCLUDE
    #: optional narrowing to one tower, purely informational for the planner
    tower: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.attr, str) or not self.attr.strip():
            raise ValueError("AttrCond.attr must be a non-empty string")
        if self.op not in {"eq", "in"}:
            raise ValueError(f"AttrCond.op must be 'eq' or 'in', got {self.op!r}")
        if self.op == "in":
            if isinstance(self.value, (str, bytes)) or not isinstance(self.value, IterableABC):
                raise TypeError(
                    "AttrCond(op='in') expects a sequence of values, got "
                    f"{type(self.value).__name__}; use op='eq' for a single value"
                )
            object.__setattr__(self, "value", tuple(self.value))
            if not self.value:
                raise ValueError("AttrCond(op='in') requires at least one value")

    # -- evaluation --------------------------------------------------------

    def _values(self) -> Sequence[Any]:
        return (self.value,) if self.op == "eq" else self.value  # type: ignore[return-value]

    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        universe = ctx.total_units
        matched = np.empty(0, dtype=np.int64)
        indexed = False

        for value in self._values():
            hit = ctx.attr_match_ids(self.attr, value)
            if hit is None:
                indexed = False
                break
            indexed = True
            matched = np.union1d(matched, np.asarray(hit, dtype=np.int64))

        if not indexed:
            # capability absent entirely -> the policy decides
            return (CandidateSet.full(universe)
                    if self.missing is MissingPolicy.KEEP
                    else CandidateSet.empty(universe))

        matched_set = CandidateSet(matched, universe)
        if self.missing is MissingPolicy.EXCLUDE:
            return matched_set

        # KEEP: units that simply have no value for this attr still satisfy it
        known = ctx.attr_known_ids(self.attr)
        if known is None:
            return matched_set
        unknown = CandidateSet.full(universe).difference(CandidateSet(known, universe))
        return matched_set.union(unknown)

    def unknown_region(self, ctx: ConstraintContext) -> Optional[CandidateSet]:
        universe = ctx.total_units
        known = ctx.attr_known_ids(self.attr)
        if known is None:
            # the attribute is unknown for *every* unit
            return CandidateSet.full(universe)
        return CandidateSet.full(universe).difference(
            CandidateSet(np.asarray(known, dtype=np.int64), universe))

    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        universe = ctx.total_units
        if universe <= 0:
            return 0.0
        total = 0
        indexed = False
        for value in self._values():
            hit = ctx.attr_match_ids(self.attr, value)
            if hit is None:
                indexed = False
                break
            indexed = True
            total += int(np.asarray(hit).size)
        if not indexed:
            return 1.0 if self.missing is MissingPolicy.KEEP else 0.0
        ratio = min(1.0, total / universe)
        if self.missing is MissingPolicy.KEEP:
            known = ctx.attr_known_ids(self.attr)
            if known is not None:
                unknown_ratio = max(0.0, 1.0 - np.asarray(known).size / universe)
                ratio = min(1.0, ratio + unknown_ratio)
        return float(ratio)

    def describe(self) -> str:
        if self.op == "in":
            body = f"{self.attr} in {list(self.value)}"
        else:
            body = f"{self.attr}={self.value}"
        if self.missing is MissingPolicy.KEEP:
            body += " (keep-missing)"
        prefix = f"{self.tower}:" if self.tower else ""
        return f"{prefix}{body}"


@dataclass(frozen=True)
class TimeRange(Constraint):
    """Half-open range ``[start, end)`` on a *named* temporal axis.

    The axis must be given: the artifact's coverage is complementary (event time
    in the hierarchical/episodic towers, per-unit record time only in the
    entity-relation tower), so "whichever time field parses" is not a meaningful
    default.
    """

    axis: TimeAxis
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    missing: MissingPolicy = MissingPolicy.EXCLUDE
    tower: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.axis, TimeAxis):
            raise TypeError(f"TimeRange.axis must be a TimeAxis, got {type(self.axis).__name__}")
        if self.start is None and self.end is None:
            raise ValueError("TimeRange needs at least one of start/end")
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError(f"TimeRange start ({self.start}) must be before end ({self.end})")

    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        universe = ctx.total_units
        hit = ctx.time_range_ids(self.axis, self.start, self.end)
        if hit is None:
            return (CandidateSet.full(universe)
                    if self.missing is MissingPolicy.KEEP
                    else CandidateSet.empty(universe))

        matched = CandidateSet(np.asarray(hit, dtype=np.int64), universe)
        if self.missing is MissingPolicy.EXCLUDE:
            return matched

        known = ctx.time_known_ids(self.axis)
        if known is None:
            return matched
        unknown = CandidateSet.full(universe).difference(CandidateSet(known, universe))
        return matched.union(unknown)

    def unknown_region(self, ctx: ConstraintContext) -> Optional[CandidateSet]:
        universe = ctx.total_units
        known = ctx.time_known_ids(self.axis)
        if known is None:
            return CandidateSet.full(universe)
        return CandidateSet.full(universe).difference(
            CandidateSet(np.asarray(known, dtype=np.int64), universe))

    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        universe = ctx.total_units
        if universe <= 0:
            return 0.0
        hit = ctx.time_range_ids(self.axis, self.start, self.end)
        if hit is None:
            return 1.0 if self.missing is MissingPolicy.KEEP else 0.0
        return float(min(1.0, np.asarray(hit).size / universe))

    def describe(self) -> str:
        left = self.start.isoformat() if self.start else "-inf"
        right = self.end.isoformat() if self.end else "+inf"
        body = f"time[{self.axis.value} in [{left}, {right})]"
        if self.missing is MissingPolicy.KEEP:
            body += " (keep-missing)"
        return f"{self.tower}:{body}" if self.tower else body


@dataclass(frozen=True)
class GraphHop(Constraint):
    """Neighbourhood expansion around a seed entity.

    The result is a **candidate set**, never a scoring channel.  This is the
    deliberate choice recorded in the extension-positioning section: relations are
    stored as graph edges, and promoting them into a fused recall channel would
    drag traversal scores into RRF alongside cosine/BM25 scores, breaking the
    existing baseline.

    ``max_neighbors_per_hop`` is a real cap, not documentation: it travels through
    ``ConstraintContext.graph_neighbor_uids`` into the neighbour walker, which
    truncates each hop deterministically (by node index) before expanding.
    ``None`` -- the default -- means *no cap*.

    The default is uncapped on purpose: the shipped ground truth was generated
    without one, so a finite default would silently change what the evaluation
    measures.  That is not hypothetical -- capping at 200 per hop collapses
    ``conjunction-03`` from 361 ground-truth units to 142 and empties
    ``conjunction-12..14`` outright.  A cap is therefore an explicit query-level
    decision, and setting one is a documented change of semantics.
    """

    seed_uid: str
    rel_types: Optional[FrozenSet[str]] = None
    hops: int = 1
    direction: str = "all"
    max_neighbors_per_hop: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.seed_uid, str) or not self.seed_uid.strip():
            raise ValueError("GraphHop.seed_uid must be a non-empty string")
        if int(self.hops) < 1:
            raise ValueError(f"GraphHop.hops must be >= 1, got {self.hops}")
        if self.direction not in {"all", "successors", "predecessors"}:
            raise ValueError(
                f"GraphHop.direction must be all/successors/predecessors, got {self.direction!r}"
            )
        if self.max_neighbors_per_hop is not None and int(self.max_neighbors_per_hop) < 1:
            raise ValueError("GraphHop.max_neighbors_per_hop must be >= 1 when set, or None")

    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        uids = ctx.graph_neighbor_uids(
            self.seed_uid,
            self.rel_types,
            int(self.hops),
            self.direction,
            None if self.max_neighbors_per_hop is None else int(self.max_neighbors_per_hop),
        )
        if uids is None:
            raise ConstraintEvaluationError(
                "GraphHop cannot be evaluated: the context exposes no graph. "
                "This is a missing capability, not an empty neighbourhood."
            )
        return CandidateSet.from_uids(ctx, uids)

    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        """Conservative: no cheap cardinality estimate without traversing.

        Returning ``1.0`` is not laziness — it makes the planner schedule the
        graph expansion *last*, which is the right default because traversal is
        the most expensive leaf and its cardinality is unbounded until
        ``max_neighbors_per_hop`` (if set at all) caps it.
        """
        return 1.0

    def describe(self) -> str:
        rels = "*" if not self.rel_types else "|".join(sorted(self.rel_types))
        return f"graph[hop({self.seed_uid}, rels={rels}, h={self.hops}, dir={self.direction})]"


# ---------------------------------------------------------------------------
# composites
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Not(Constraint):
    """Complement of a sub-constraint.

    The naive definition is ``U \\ child``, and that is what you get with
    ``missing=KEEP``.  It is *not* the default, because a plain set complement
    turns every unknown into a match: with ``node_type`` defined on only the
    entity tower, ``NOT(node_type = entity_hub)`` would "match" every
    hierarchical and episodic unit that has no ``node_type`` at all.  Measured on
    conv-26 that inflates the result from 410 to 1120 units (rho 0.29 -> 0.81).

    So the default ``missing=EXCLUDE`` subtracts the child's unknown region as
    well, i.e. ``U \\ (child ∪ unknown(child))`` -- under closed-world
    assumptions the negation only matches units whose value is *known* and
    different.
    """

    child: Constraint
    missing: MissingPolicy = MissingPolicy.EXCLUDE

    @property
    def is_composite(self) -> bool:
        return True

    @property
    def children(self) -> Tuple[Constraint, ...]:
        """``Not`` has exactly one child; exposing it as a tuple keeps the
        traversal protocol uniform with :class:`ConstraintSet`."""
        return (self.child,)

    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        if self.missing is MissingPolicy.EXCLUDE:
            # closed-world negation: only units whose child value is known
            return self.child.false_region(ctx)
        return self.child.evaluate(ctx).complement()

    def unknown_region(self, ctx: ConstraintContext) -> Optional[CandidateSet]:
        return None

    def false_region(self, ctx: ConstraintContext) -> CandidateSet:
        # Not(child) is definitely false exactly where child is definitely true
        # or unknown
        return self.evaluate(ctx).complement()

    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        """A conservative estimate that never evaluates the child.

        The old version computed ``self.evaluate(ctx).size / total``, which meant
        *planning* ran the query -- a layer violation that also made an
        unusable/expensive child fatal at plan time.  Estimation is advisory, so it
        must be answerable from the child's own estimate alone.

        ``KEEP`` can be derived: open-world negation is the plain complement, so
        ``1 - child_estimate`` (still an estimate -- the child's number may itself
        be approximate, e.g. a ``ConstraintSet``'s independence product).

        ``EXCLUDE`` cannot.  Closed-world negation matches "value known and
        different", i.e. ``U \\ (matches ∪ unknown)``.  The unknown region is a
        property of the *child's* structure, and a composite child's
        ``false_region`` distributes differently per operator -- none of it is
        recoverable from one selectivity number.  So this returns ``1.0``, the
        value that says "assume nothing is filtered": the graph-expansion precedent
        for "unknowable" is a conservative 1.0 that also schedules the predicate
        last.  Returning a plausible-looking number here would be worse than
        returning the honest one.
        """
        if ctx.total_units <= 0:
            return 0.0
        if self.missing is MissingPolicy.KEEP:
            child = float(self.child.estimate_selectivity(ctx))
            return float(min(1.0, max(0.0, 1.0 - min(1.0, max(0.0, child)))))
        return 1.0

    def describe(self) -> str:
        body = f"not({self.child.describe()})"
        if self.missing is MissingPolicy.KEEP:
            body += " (keep-missing)"
        return body


@dataclass(frozen=True)
class ConstraintSet(Constraint):
    """``AND`` / ``OR`` of two or more constraints, nestable to any depth.

    Being a ``Constraint`` itself is what enables nesting, and it also means the
    combination semantics are implemented *by* the set algebra of
    ``CandidateSet`` rather than by bespoke merging code:

    * ``AND`` — seed with ``CandidateSet.full()``, intersect each child, and stop
      at the first empty result (short circuit);
    * ``OR`` — seed with ``CandidateSet.empty()``, union each child, and stop at
      the first full result.

    ``estimate_selectivity`` assumes the children are independent, so ``AND`` is
    the product and ``OR`` is ``1 - prod(1 - s)``.  That assumption is frequently
    wrong in practice (a time window and an entity neighbourhood are correlated),
    which is exactly why the estimate is advisory and the plan records it as
    ``estimated`` rather than measured.
    """

    op: LogicalOp
    children: Tuple[Constraint, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.op, LogicalOp):
            raise TypeError(f"ConstraintSet.op must be a LogicalOp, got {type(self.op).__name__}")
        kids = tuple(self.children)
        # flatten same-operator children: AND(a, AND(b, c)) -> AND(a, b, c)
        flat: List[Constraint] = []
        for kid in kids:
            if isinstance(kid, ConstraintSet) and kid.op is self.op:
                flat.extend(kid.children)
            else:
                flat.append(kid)
        if len(flat) < 2:
            raise ValueError(
                f"ConstraintSet({self.op.value}) needs at least 2 children after flattening, "
                f"got {len(flat)}; use the child directly instead"
            )
        object.__setattr__(self, "children", tuple(flat))

    @property
    def is_composite(self) -> bool:
        return True

    def evaluate(self, ctx: ConstraintContext) -> CandidateSet:
        if self.op is LogicalOp.AND:
            acc = CandidateSet.full(ctx.total_units)
            for child in self.children:
                acc = acc.intersect(child.evaluate(ctx))
                if acc.is_empty():
                    return acc  # short circuit
            return acc

        acc = CandidateSet.empty(ctx.total_units)
        for child in self.children:
            acc = acc.union(child.evaluate(ctx))
            if acc.is_full():
                return acc  # short circuit
        return acc

    def unknown_region(self, ctx: ConstraintContext) -> Optional[CandidateSet]:
        regions = [c.unknown_region(ctx) for c in self.children]
        regions = [r for r in regions if r is not None]
        if not regions:
            return None
        acc = regions[0]
        for r in regions[1:]:
            acc = acc.union(r)
        return acc

    def false_region(self, ctx: ConstraintContext) -> CandidateSet:
        # AND is definitely false as soon as ONE child is definitely false;
        # OR is definitely false only when EVERY child is.
        kids = [c.false_region(ctx) for c in self.children]
        if self.op is LogicalOp.AND:
            acc = kids[0]
            for k in kids[1:]:
                acc = acc.union(k)
            return acc
        acc = kids[0]
        for k in kids[1:]:
            acc = acc.intersect(k)
            if acc.is_empty():
                return acc
        return acc

    def estimate_selectivity(self, ctx: ConstraintContext) -> float:
        if self.op is LogicalOp.AND:
            result = 1.0
            for child in self.children:
                result *= child.estimate_selectivity(ctx)
            return float(max(0.0, min(1.0, result)))
        result = 1.0
        for child in self.children:
            result *= (1.0 - child.estimate_selectivity(ctx))
        return float(max(0.0, min(1.0, 1.0 - result)))

    def describe(self) -> str:
        joiner = " AND " if self.op is LogicalOp.AND else " OR "
        return "(" + joiner.join(c.describe() for c in self.children) + ")"


# ---------------------------------------------------------------------------
# constructors
# ---------------------------------------------------------------------------

def all_of(*constraints: Constraint) -> Constraint:
    """``AND`` of the given constraints, collapsing the single-child case."""
    flat: List[Constraint] = []
    for c in constraints:
        flat.extend(c.children if isinstance(c, ConstraintSet) and c.op is LogicalOp.AND else [c])
    if not flat:
        raise ValueError("all_of() needs at least one constraint")
    if len(flat) == 1:
        return flat[0]
    return ConstraintSet(LogicalOp.AND, tuple(flat))


def any_of(*constraints: Constraint) -> Constraint:
    """``OR`` of the given constraints, collapsing the single-child case."""
    flat: List[Constraint] = []
    for c in constraints:
        flat.extend(c.children if isinstance(c, ConstraintSet) and c.op is LogicalOp.OR else [c])
    if not flat:
        raise ValueError("any_of() needs at least one constraint")
    if len(flat) == 1:
        return flat[0]
    return ConstraintSet(LogicalOp.OR, tuple(flat))
