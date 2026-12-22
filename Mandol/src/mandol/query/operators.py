"""Physical operators: the executable steps a plan is made of.

Two phases, and why they are not the same kind of thing
------------------------------------------------------
The extension this project adds to Mandol has two halves, and confusing them is
the main hazard:

* **集合段 (set phase)** -- attribute / time / graph predicates.  These are
  *set-valued*: they answer "which memories are eligible", and their answers
  compose with set algebra.  Cost is a posting scan or a traversal.
* **打分段 (score phase)** -- dense / BM25 / SPLADE recall.  These are
  *score-valued*: they answer "how relevant is each eligible memory to the
  query text".  Cost is an index search, and they do **not** compose with set
  algebra at all (you cannot AND two cosine scores).

So the operators come in two kinds (:class:`OperatorKind`), and a plan keeps them
in separate phases.  The set phase runs first because its result is exactly the
``candidate_uids`` scope the scoring phase already knows how to consume.

Cost is a sort key, not a duration
----------------------------------
:meth:`Operator.cost` returns a comparable magnitude, not milliseconds.  Its only
job is to let the planner order the set phase cheap-first, so a 3-row attribute
filter eliminates work before an expensive graph traversal runs.  Nothing in this
module measures wall time; that is the profiler's business.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Protocol, Sequence

import numpy as np

from .candidate_set import CandidateSet
from .constraints import AttrCond, Constraint, GraphHop, TimeRange
from .context import ConstraintContext, ConstraintEvaluationError
from .policies import TimeAxis

__all__ = [
    "AttributeFilter",
    "GraphExpand",
    "Operator",
    "OperatorKind",
    "RetrieverLike",
    "ScoredHit",
    "TimeFilter",
    "VectorSearch",
    "operators_for",
]


class OperatorKind(str, Enum):
    """Which phase an operator belongs to.

    ``SET`` produces a :class:`~mandol.query.candidate_set.CandidateSet`;
    ``SCORING`` produces ordered, scored hits inside a candidate scope.
    """

    SET = "set"
    SCORING = "scoring"


class Operator(Protocol):
    """An executable step.  Deliberately structural, not an ABC hierarchy."""

    @property
    def kind(self) -> OperatorKind:  # pragma: no cover - protocol
        ...

    def describe(self) -> str:  # pragma: no cover - protocol
        ...

    def cost(self, ctx: ConstraintContext) -> float:  # pragma: no cover - protocol
        ...


# ---------------------------------------------------------------------------
# set phase
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AttributeFilter:
    """Discrete attribute predicate -- executed against ``AttributeIndex``.

    It is a *filter*: it never widens the universe, so it can run first and only
    ever shrink the working set.
    """

    cond: AttrCond
    kind: OperatorKind = field(default=OperatorKind.SET, init=False)

    def execute(self, ctx: ConstraintContext) -> CandidateSet:
        return self.cond.evaluate(ctx)

    def cost(self, ctx: ConstraintContext) -> float:
        """Ids touched by the postings this predicate reads.

        When the attribute is not indexed at all, the capability-fallback path
        answers without touching a posting, so it is cheap (``1.0``) -- the cost
        is a lookup miss, not a scan.
        """
        hit = ctx.attr_match_ids(self.cond.attr, _probe_value(self.cond))
        if hit is None:
            return 1.0
        return float(max(1, len(hit)))

    def selectivity(self, ctx: ConstraintContext) -> float:
        return self.cond.estimate_selectivity(ctx)

    def describe(self) -> str:
        return f"attr({self.cond.describe()})"


@dataclass(frozen=True)
class TimeFilter:
    """Range predicate on one time axis -- executed against ``TimeIndex``."""

    cond: TimeRange
    kind: OperatorKind = field(default=OperatorKind.SET, init=False)

    def execute(self, ctx: ConstraintContext) -> CandidateSet:
        return self.cond.evaluate(ctx)

    def cost(self, ctx: ConstraintContext) -> float:
        """Stamps on the axis: two binary searches plus a slice."""
        known = ctx.time_known_ids(self.cond.axis)
        if known is None:
            return 1.0
        # log(n) for the two searches, plus the slice itself
        return float(max(1, int(math.log2(max(2, known.size)))) + known.size // 8)

    def selectivity(self, ctx: ConstraintContext) -> float:
        return self.cond.estimate_selectivity(ctx)

    def resolution_note(self, ctx: ConstraintContext) -> Optional[str]:
        """Warn when the axis is too coarse for this predicate to discriminate.

        A range predicate on a bucketed axis is not *wrong* -- it returns the
        right set -- but it may be nearly as large as the whole axis.  Surfacing
        that here keeps it out of the "selective predicate" mental category.
        """
        index = getattr(ctx, "time_index", None)
        if index is None:
            return None
        res = index.resolution(self.cond.axis)
        if res.units == 0:
            return None
        if res.distinct < 2:
            return (
                f"axis {self.cond.axis.value} has {res.units} units but only "
                f"{res.distinct} distinct stamp(s): this predicate cannot "
                f"discriminate within the axis"
            )
        if res.compression >= 5.0:
            return (
                f"axis {self.cond.axis.value} averages {res.compression:.1f} units "
                f"per distinct stamp; expect a coarse (bucket-level) selection"
            )
        return None

    def describe(self) -> str:
        return f"time({self.cond.describe()})"


@dataclass(frozen=True)
class GraphExpand:
    """Neighbourhood expansion -- a *generator*, not a filter.

    Deliberately the most expensive operator in the set phase: traversal cost is
    unknown until it runs (a hub can have one neighbour or two hundred), so the
    estimate is a large constant that makes the planner schedule it last.  That
    is the same reasoning as ``GraphHop.estimate_selectivity()`` returning 1.0:
    one conservative number expresses both "unknowable" and "do it last".
    """

    hop: GraphHop
    kind: OperatorKind = field(default=OperatorKind.SET, init=False)
    #: Cost proxy per hop.  A sort key, not a measurement.
    BASE_COST: float = field(default=2000.0, init=False, repr=False)

    def execute(self, ctx: ConstraintContext) -> CandidateSet:
        return self.hop.evaluate(ctx)

    def cost(self, ctx: ConstraintContext) -> float:
        return self.BASE_COST * max(1, int(getattr(self.hop, "hops", 1)))

    def selectivity(self, ctx: ConstraintContext) -> float:
        return self.hop.estimate_selectivity(ctx)

    def describe(self) -> str:
        return f"graph({self.hop.describe()})"


def _probe_value(cond: AttrCond) -> Any:
    """One representative value of an ``AttrCond``, used only for cost probing."""
    values = cond._values() if hasattr(cond, "_values") else (getattr(cond, "value", None),)
    for value in values:
        return value
    return None


# ---------------------------------------------------------------------------
# score phase
# ---------------------------------------------------------------------------

class RetrieverLike(Protocol):
    """The part of ``BaseRetriever`` a :class:`VectorSearch` needs.

    Kept structurally minimal so a test double is a three-line class, and so this
    module never imports faiss / torch / a model.
    """

    def search(self, query: str, top_k: int = 10, **kwargs: Any) -> List[Any]:  # pragma: no cover
        ...


@dataclass(frozen=True)
class ScoredHit:
    """One scored memory unit, backend-agnostic.

    A flattened view of ``RetrievalResult`` so the query layer does not depend on
    the retrieval package's objects.

    ``text`` is best-effort payload, carried for the prune stage only.  Pruning is
    a *diversity + token-budget* decision, so a pruner that can only see
    ``(uid, score)`` cannot do its job -- it would degrade to "keep the top n".
    Carrying the text here is what makes the down-stream
    :class:`~mandol.query.retriever_adapter.PruneAdapter` hook useful rather than
    merely present.  It is ``None`` whenever the backend result carries no
    readable payload, and nothing in the ranking path reads it.
    """

    uid: str
    score: float
    method: Optional[str] = None
    text: Optional[str] = None

    @classmethod
    def from_retrieval_result(cls, result: Any) -> "ScoredHit":
        """Normalise the shapes the real retrievers produce.

        ``smart_search`` returns ``(MemoryUnit, score)`` tuples while the
        single-backend path returns ``RetrievalResult`` objects.  Both have to end
        up here, because the score phase must not care which backend answered.
        """
        if isinstance(result, (tuple, list)) and len(result) == 2:
            unit, score = result
            uid = getattr(unit, "uid", None)
            if uid is None:
                uid = str(unit)
            return cls(
                uid=str(uid),
                score=float(score),
                method=None,
                text=_text_of(unit),
            )

        unit = getattr(result, "unit", None)
        uid = getattr(unit, "uid", None) if unit is not None else None
        if uid is None:
            uid = getattr(result, "uid", None)
        if uid is None:
            raise ValueError(
                f"cannot read a uid from retrieval result of type {type(result).__name__}"
            )
        method = getattr(result, "method", None)
        return cls(
            uid=str(uid),
            score=float(getattr(result, "score", 0.0)),
            method=getattr(method, "value", method),
            text=_text_of(unit) or _text_of(result),
        )


#: Payload keys that have held human-readable content in this codebase, in order
#: of preference.  A missing ``text`` is not an error -- see ``ScoredHit.text``.
_TEXT_KEYS = ("content", "text", "summary", "content_text", "description")


def _text_of(obj: Any) -> Optional[str]:
    """Best-effort readable text of a unit or result, or ``None``."""
    if obj is None:
        return None
    for holder in (obj, getattr(obj, "raw_data", None), getattr(obj, "metadata", None)):
        if not isinstance(holder, dict):
            continue
        for key in _TEXT_KEYS:
            value = holder.get(key)
            if isinstance(value, str) and value:
                return value
    return None


@dataclass(frozen=True)
class VectorSearch:
    """Score-valued recall inside an optional candidate scope.

    The scope is passed through as ``candidate_uids`` -- the plumbing that already
    exists in every retriever -- rather than re-filtered here.  Filtering after
    the fact would pay for retrieval work on units that were never eligible.
    """

    semantic_text: str
    top_k: int = 10
    method: Optional[str] = None
    kind: OperatorKind = field(default=OperatorKind.SCORING, init=False)

    def execute(
        self,
        retriever: RetrieverLike,
        ctx: ConstraintContext,
        scope: Optional[CandidateSet] = None,
    ) -> List[ScoredHit]:
        kwargs: dict = {}
        if scope is not None:
            if scope.is_empty():
                return []
            kwargs["candidate_uids"] = ctx.uids_for_int_ids(scope.int_ids)
        raw = retriever.search(self.semantic_text, top_k=self.top_k, **kwargs)
        return [ScoredHit.from_retrieval_result(r) for r in raw]

    def cost(self, ctx: ConstraintContext) -> float:
        """Scored candidate count -- the scope size, or the whole universe."""
        return float(200.0 if self.top_k else 0.0)

    def describe(self) -> str:
        method = f" via {self.method}" if self.method else ""
        return f"vector('{self.semantic_text[:40]}' top_k={self.top_k}{method})"


# ---------------------------------------------------------------------------
# decomposition
# ---------------------------------------------------------------------------

#: Leaf types the set phase knows how to execute as a single operator.
_LEAF_OPERATORS = (
    (AttrCond, AttributeFilter),
    (TimeRange, TimeFilter),
    (GraphHop, GraphExpand),
)


def operator_for_leaf(node: Constraint) -> Optional["Operator"]:
    """The physical set-phase operator for one **leaf** node, or ``None``.

    The single place the leaf-type → operator mapping lives, so the planner's
    recursive plan tree and the flat :func:`operators_for` list cannot drift
    apart on which leaf types are executable.

    Returns ``None`` rather than raising, because "this leaf has no physical
    operator" is an ordinary situation (a caller-defined predicate) that different
    callers answer differently: :func:`operators_for` treats it as a request it
    cannot satisfy and raises; the planner records it as a cost-unknown node.
    """
    for leaf_type, operator_type in _LEAF_OPERATORS:
        if isinstance(node, leaf_type):
            return operator_type(node)
    return None


def operators_for(constraint: Constraint) -> List[Operator]:
    """Flatten a condition tree into its physical set-phase operators.

    What the result is
    ------------------
    Every **non-composite** node of the tree, in pre-order, mapped to the physical
    operator the executor would use for it.  Useful for costing and for
    compatibility diagnostics.

    What the result is **not**
    --------------------------
    ``AND`` / ``OR`` / ``NOT`` structure is **not** reproduced.  ``AND(a, OR(b, c))``
    and ``AND(a, b, c)`` both come back as three independent operators, so this
    list cannot stand in for the condition tree -- the recursive structure lives in
    :attr:`~mandol.query.planner.Plan.set_phase_root`.

    ``Not`` contributes **no** complement knowledge.  The wrapper is skipped and its
    child is emitted exactly as a bare leaf would be, so an operator taken from
    this list filters *as if the negation were absent*.  Negation semantics live in
    ``Constraint.false_region`` and are applied by whoever evaluates the tree,
    never by these operators.

    Consequently the length of the list is a **cost/audit figure**, not the number
    of steps a nested query executes.

    Raises:
        ConstraintEvaluationError: some leaf type has no physical operator.  The
            caller decides what that means: the executor falls back to whole-tree
            evaluation, while the planner records a degraded flat view in
            ``Plan.notes`` and keeps the recursive tree.
    """
    out: List[Operator] = []
    for node in constraint.walk():
        # structure is skipped by protocol, not by naming the composite types
        if node.is_composite:
            continue
        operator = operator_for_leaf(node)
        if operator is None:
            raise ConstraintEvaluationError(
                f"no operator defined for {type(node).__name__}"
            )
        out.append(operator)
    return out
