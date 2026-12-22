"""Planning: decide *where* the filter goes before paying for recall.

The one decision that matters
-----------------------------
A composite query has a cheap half (set phase: postings, binary search,
traversal) and an expensive half (score phase: embedding search, BM25, SPLADE).
The only interesting plan-level question is whether to

* **pre/in-filter** -- restrict recall to the eligible set, or
* **post-filter** -- recall globally, then discard ineligible hits.

The crossover is selectivity, and the thresholds live in
:mod:`mandol.query.policies` so the planner cannot drift from the retrieval layer.

Estimated now, measured later
-----------------------------
:meth:`Planner.plan` records an **estimate** (``Plan.routing``).  The executor
re-decides from the **measured** selectivity once the set phase has actually run,
and records it (``ExecutionResult.routing``) together with whether the estimate
held.  This mirrors the existing convention that a plan's numbers are
``estimated`` and only the trace is authoritative -- and it is honest about a
real approximation: a ``ConstraintSet`` multiplies leaf selectivities assuming
independence, which is often wrong for correlated predicates (a time window and a
graph neighbourhood overlap).

Why the set phase can run first, always
---------------------------------------
Set-phase cost is bounded by posting sizes and small traversals; the score phase
is where embeddings and cross-encoders live.  So "run the cheap half to learn the
true selectivity, then route the expensive half" is not a heuristic -- it is the
correct order of magnitude for every query in this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .constraints import Constraint, ConstraintSet, Not
from .context import ConstraintContext, ConstraintEvaluationError
from .memory_query import MemoryQuery
from .operators import (
    Operator,
    TimeFilter,
    VectorSearch,
    operator_for_leaf,
    operators_for,
)
from .policies import ROUTING_THRESHOLD, LogicalOp

__all__ = [
    "FilterRouting",
    "Plan",
    "Planner",
    "SET_PHASE_KINDS",
    "SetPhaseNode",
    "order_set_phase_children",
    "set_phase_cost",
]

#: Cap on how much a post-filter plan may over-fetch, as a multiple of ``top_k``.
MAX_OVERFETCH = 20

# ---------------------------------------------------------------------------
# the recursive set-phase plan tree
# ---------------------------------------------------------------------------

SET_PHASE_LEAF = "leaf"
"""A single predicate with (ideally) one physical operator."""
SET_PHASE_AND = "and"
SET_PHASE_OR = "or"
SET_PHASE_NOT = "not"
SET_PHASE_COMPOSITE = "composite"
"""A composite node whose combination semantics the planner does not recognise."""

SET_PHASE_KINDS = frozenset(
    {SET_PHASE_LEAF, SET_PHASE_AND, SET_PHASE_OR, SET_PHASE_NOT, SET_PHASE_COMPOSITE}
)


@dataclass(frozen=True)
class SetPhaseNode:
    """One node of the **recursive** set-phase plan tree.

    Why a tree instead of a flat list
    ---------------------------------
    A flat tuple of operators (``Plan.set_operators``) is a *costing* view: it can
    say "these three predicates run cheap-first", but it cannot say that
    ``AND(A, OR(B, C))`` is an AND with an OR child.  Serialising that tree as
    three parallel steps is a claim about execution the plan has no right to make
    -- it is exactly the misreading this node type exists to remove.

    What a node is **not**
    ----------------------
    * It does **not** hold a :class:`~mandol.query.candidate_set.CandidateSet`, and
      constructing one never evaluates a constraint.  Costs come from the physical
      operators the executor would use, not from running them.
    * It is **not** a record of executed steps, and it is **not** a semantic
      authority.  A nested condition tree *is* now executed level by level, but
      from the :class:`~mandol.query.constraints.Constraint` tree, not from these
      nodes: :attr:`~mandol.query.executor.ExecutionResult`'s trace is the record
      of what ran, and ``Constraint`` remains the only thing that decides *what the
      answer is*.

    Attributes:
        label: Stable human-readable description (a leaf uses
            ``Constraint.describe()``, so it matches the query set's own wording).
        kind: One of :data:`SET_PHASE_KINDS`.
        cost: Cost from the physical operator, or ``None`` when unknown.  ``None``
            is never coerced to ``0.0``: "unknown" and "free" are different
            claims, and a sum over them would silently become wrong.
        children: Direct children in plan order (see :func:`_build_set_phase_node`
            for why AND/OR children may be reordered by cost).
        note: Why a cost is unknown, or why the node is classified ``composite``.
    """

    label: str
    kind: str
    cost: Optional[float] = None
    children: Tuple["SetPhaseNode", ...] = ()
    note: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in SET_PHASE_KINDS:
            raise ValueError(
                f"SetPhaseNode.kind must be one of {sorted(SET_PHASE_KINDS)}, "
                f"got {self.kind!r}"
            )
        if self.is_leaf and self.children:
            raise ValueError(
                f"SetPhaseNode leaf cannot have children, got {len(self.children)}"
            )
        if not self.is_leaf and not self.children:
            raise ValueError(
                f"SetPhaseNode({self.kind}) needs at least one child; a node with no "
                f"children would have to be a leaf"
            )

    @property
    def is_leaf(self) -> bool:
        return self.kind == SET_PHASE_LEAF

    @property
    def cost_known(self) -> bool:
        return self.cost is not None

    def flat_leaves(self) -> Tuple["SetPhaseNode", ...]:
        """Every leaf under this node, pre-order.

        This is a **flat view for costing and auditing only -- it is not the
        logical execution order**, and it deliberately discards the very
        structure this type exists to preserve.  Use it to compare against
        :func:`~mandol.query.operators.operators_for`, never to describe how a
        nested query runs.
        """
        if self.is_leaf:
            return (self,)
        collected: List[SetPhaseNode] = []
        for child in self.children:
            collected.extend(child.flat_leaves())
        return tuple(collected)

    def as_dict(self) -> Dict[str, Any]:
        """Recursive, JSON-serialisable representation (no custom objects left)."""
        return {
            "label": self.label,
            "kind": self.kind,
            "cost": None if self.cost is None else round(float(self.cost), 3),
            "note": self.note,
            "children": [child.as_dict() for child in self.children],
        }


def _cost_sort_key(node: SetPhaseNode) -> Tuple[bool, float]:
    """Known costs ascending, unknown costs last, ties in declaration order.

    ``sorted`` is stable, so the last component (declaration order) needs no key.
    Putting unknown costs *last* rather than first is deliberate: an unknown cost
    must not be allowed to look like the cheapest predicate and win the front of
    the plan view.
    """
    return (node.cost is None, 0.0 if node.cost is None else float(node.cost))


def _and_or_cost(children: Tuple[SetPhaseNode, ...]) -> Tuple[Optional[float], Optional[str]]:
    """Sum the children's costs, or report the aggregate as unknown.

    Summing is the only aggregation this layer can justify: the set phase reads
    one posting list / time slice / neighbourhood per child, so the work adds up.
    It does **not** try to model intersections shrinking later children -- that
    would be a second cost model invented here, and the rule for it belongs with
    the executor that actually runs the chain.
    """
    costs = [child.cost for child in children]
    if any(cost is None for cost in costs):
        unknown = sum(1 for cost in costs if cost is None)
        return None, (
            f"aggregate cost unknown: {unknown} of {len(costs)} subtree(s) have no "
            f"known cost"
        )
    return float(sum(costs)), None


def _build_set_phase_node(
    constraint: Constraint,
    ctx: ConstraintContext,
    *,
    cache: Optional[Dict[int, Tuple[Constraint, SetPhaseNode]]] = None,
) -> SetPhaseNode:
    """Build the recursive plan tree for one condition tree.

    Never raises on an unfamiliar node: an unrecognised leaf keeps its place with
    an unknown cost, and an unrecognised composite keeps its children.  A plan
    that cannot describe a condition is still a useful plan; one that drops part
    of the condition is not.

    ``cache`` is a per-execution memo (``id(constraint) -> (constraint, node)``)
    used by :func:`order_set_phase_children`; entries keep the constraint alive so
    an ``id`` cannot be recycled under them.  Leaving it ``None`` -- what
    :meth:`Planner.plan` does -- builds everything fresh, so the plan output is
    bit-for-bit what P2 produced.
    """
    if not constraint.is_composite:
        operator = operator_for_leaf(constraint)
        if operator is None:
            return SetPhaseNode(
                label=constraint.describe(),
                kind=SET_PHASE_LEAF,
                cost=None,
                note=(
                    f"no physical set-phase operator for {type(constraint).__name__}: "
                    f"cost unknown, and this leaf cannot be executed as a single operator"
                ),
            )
        return SetPhaseNode(
            label=constraint.describe(),
            kind=SET_PHASE_LEAF,
            cost=float(operator.cost(ctx)),
        )

    if isinstance(constraint, Not):
        # Keep the wrapper. Showing Not(A) as a bare A would misreport both the
        # selectivity (inversion flips it) and the answer.
        return SetPhaseNode(
            label="NOT",
            kind=SET_PHASE_NOT,
            cost=None,
            children=(_build_set_phase_node(constraint.child, ctx, cache=cache),),
            note=(
                "negation cost unknown: a Not wrapper is not a filter operator, so no "
                "physical cost can stand in for inverting selectivity"
            ),
        )

    if isinstance(constraint, ConstraintSet):
        kind = SET_PHASE_AND if constraint.op is LogicalOp.AND else SET_PHASE_OR
        built = tuple(
            _build_set_phase_node(child, ctx, cache=cache)
            for child in constraint.children
        )
        ordered = tuple(sorted(built, key=_cost_sort_key))
        cost, note = _and_or_cost(ordered)
        return SetPhaseNode(
            label="AND" if kind == SET_PHASE_AND else "OR",
            kind=kind,
            cost=cost,
            children=ordered,
            note=note,
        )

    # A composite this planner has no semantics for.  Keep every child: dropping
    # them would make the plan describe less than the query asks for.
    return SetPhaseNode(
        label=constraint.describe(),
        kind=SET_PHASE_COMPOSITE,
        cost=None,
        children=tuple(
            _build_set_phase_node(child, ctx, cache=cache)
            for child in constraint.children
        ),
        note=(
            f"unrecognised composite {type(constraint).__name__}: children are "
            f"preserved, but its combination semantics and cost are unknown to the "
            f"planner"
        ),
    )


def _cached_set_phase_node(
    constraint: Constraint,
    ctx: ConstraintContext,
    cache: Optional[Dict[int, Tuple[Constraint, SetPhaseNode]]],
) -> SetPhaseNode:
    """``_build_set_phase_node`` with an optional memo."""
    if cache is None:
        return _build_set_phase_node(constraint, ctx)
    entry = cache.get(id(constraint))
    if entry is not None and entry[0] is constraint:
        return entry[1]
    node = _build_set_phase_node(constraint, ctx, cache=cache)
    cache[id(constraint)] = (constraint, node)
    return node


def set_phase_cost(
    constraint: Constraint,
    ctx: ConstraintContext,
    *,
    cache: Optional[Dict[int, Tuple[Constraint, SetPhaseNode]]] = None,
) -> Optional[float]:
    """The plan-view cost of one subtree, or ``None`` when unknown.

    Exposed so the executor can reuse P2's cost model instead of growing a second
    one.  This is the *same* number the plan shows, computed by the same builder.
    """
    return _cached_set_phase_node(constraint, ctx, cache).cost


def order_set_phase_children(
    children: Sequence[Constraint],
    ctx: ConstraintContext,
    *,
    cache: Optional[Dict[int, Tuple[Constraint, SetPhaseNode]]] = None,
) -> Tuple[Constraint, ...]:
    """Order a ``ConstraintSet``'s children cheapest-first, using P2's cost view.

    The sorting rule is exactly the plan tree's (``_cost_sort_key``): known costs
    ascending, unknown costs last, ties left in declaration order.  It returns the
    **Constraint** children rather than plan nodes, so the executor keeps semantic
    authority and only borrows the ordering.

    Reusing this is the whole point: an executor that sorted by its own rule would
    eventually order work differently from the plan it reports.
    """
    kids = tuple(children)
    nodes = [_cached_set_phase_node(child, ctx, cache) for child in kids]
    order = sorted(range(len(kids)), key=lambda index: _cost_sort_key(nodes[index]))
    return tuple(kids[index] for index in order)


def _is_flat_plan(root: Optional[SetPhaseNode]) -> bool:
    """Whether the plan tree is a single level of leaves.

    This describes the **plan tree's shape**, nothing more.  It decides whether a
    flat operator list is a faithful summary, and so whether the honesty note in
    :meth:`Planner.plan` is needed.  The executor keeps its own gate
    (``Executor._is_flat``); the two answer related but separate questions, and
    neither may be derived from the other.
    """
    if root is None or root.is_leaf:
        return True
    if root.kind in (SET_PHASE_NOT, SET_PHASE_COMPOSITE):
        return False
    return all(child.is_leaf for child in root.children)


class FilterRouting(str, Enum):
    """Where the structural filter is applied relative to recall.

    Two regimes, not three (P6): ``pre_filter`` (score inside the candidate set,
    the scope pushed down as ``candidate_uids``) and ``post_filter`` (score
    globally, then discard non-candidates -- which must over-fetch).  The former
    ``in_filter`` regime was removed because it was the **same call** as
    ``pre_filter`` in this codebase; see :mod:`mandol.query.policies`.
    """

    NONE = "none"
    """No structural part: the legacy soft-only path, unchanged."""

    SKIP = "skip"
    """The eligible set is empty, so recall is pointless."""

    PRE_FILTER = "pre_filter"
    """Score inside the candidate set (scope pushed down to the retriever)."""

    POST_FILTER = "post_filter"
    """Score globally and discard ineligible hits; must over-fetch."""


@dataclass(frozen=True)
class Plan:
    """An inspectable plan for one :class:`~mandol.query.memory_query.MemoryQuery`.

    Two views of the set phase, with different jobs:

    ``set_phase_root``
        The **recursive** logical structure plus per-node cost.  This is the
        authoritative description of *what the condition is*.
    ``set_operators`` / ``set_phase_order``
        A **legacy flat costing view**: the leaves, cheapest first.  Kept because
        costing and compatibility diagnostics use it, not because it describes the
        tree.
    """

    routing: FilterRouting
    constraint: Optional[Constraint]
    set_operators: Tuple[Operator, ...] = ()
    scoring: Optional[VectorSearch] = None
    top_k: int = 20
    estimated_selectivity: float = 1.0
    over_fetch: int = 0
    external_uids: Optional[frozenset] = None
    notes: Tuple[str, ...] = field(default=())
    #: Routing threshold this plan was built with.  Carried on the plan so the
    #: executor's *measured* re-decision uses the same policy -- otherwise a
    #: planner configured with a custom threshold would be silently overridden.
    routing_threshold: float = ROUTING_THRESHOLD
    #: Root of the recursive set-phase plan tree; ``None`` when the query carries
    #: no structural constraint at all.
    set_phase_root: Optional[SetPhaseNode] = None

    @property
    def set_phase_order(self) -> Tuple[str, ...]:
        """**Legacy flat costing view** -- leaves cheapest-first.

        This is *not* the order a nested condition tree executes in, and it is not
        a description of its structure: ``AND(A, OR(B, C))`` and ``AND(A, B, C)``
        flatten identically here.  Read :attr:`set_phase_root` for structure;
        read this for cost ordering and for compatibility with pre-P2 callers.
        """
        return tuple(op.describe() for op in self.set_operators)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "routing": self.routing.value,
            "top_k": self.top_k,
            "estimated_selectivity": round(self.estimated_selectivity, 6),
            "over_fetch": self.over_fetch,
            # Recursive structure: the honest description of the condition.
            "set_phase": (
                None if self.set_phase_root is None else self.set_phase_root.as_dict()
            ),
            # The pre-P2 flat list, under a name that says what it is.  It is
            # deliberately NOT kept under "set_phase": a flat list there reads as
            # "three parallel steps", which is the misreading this replaces.
            "set_phase_legacy_flat": list(self.set_phase_order),
            "scoring": self.scoring.describe() if self.scoring else None,
            "external_uids": len(self.external_uids) if self.external_uids else None,
            "notes": list(self.notes),
        }


class Planner:
    """Builds a :class:`Plan` for a :class:`~mandol.query.memory_query.MemoryQuery`.

    Args:
        ctx: The evaluation context (needed for selectivity estimates and for the
            per-operator cost ordering).
        routing_threshold: Override for the routing threshold; defaults to
            :data:`~mandol.query.policies.ROUTING_THRESHOLD`.  ``0.0`` means
            "always post-filter", ``1.0`` means "always pre-filter", which is how
            the E2 ablation pins the two fixed strategies.
    """

    def __init__(
        self,
        ctx: ConstraintContext,
        *,
        routing_threshold: float = ROUTING_THRESHOLD,
    ):
        self.ctx = ctx
        self.routing_threshold = float(routing_threshold)

    # -- helpers -----------------------------------------------------------

    def _external_ratio(self, query: MemoryQuery) -> float:
        """Fraction of the universe an externally supplied scope keeps."""
        if not query.candidate_uids:
            return 1.0
        total = self.ctx.total_units
        if total <= 0:
            return 1.0
        return min(1.0, len(query.candidate_uids) / total)

    def _degenerate_notes(self, operators: Tuple[Operator, ...]) -> Tuple[str, ...]:
        """Flag predicates whose selectivity estimate must not drive routing.

        A degenerate axis (one distinct stamp) answers the query correctly and
        still tells the planner nothing: every unit matches or none does.  Warning
        about it keeps it out of the "cheap, selective, run first" category that
        the estimate would otherwise put it in.
        """
        notes = []
        for op in operators:
            if isinstance(op, TimeFilter):
                note = op.resolution_note(self.ctx)
                if note:
                    notes.append(note)
        return tuple(notes)

    def _routing_for(self, selectivity: float) -> FilterRouting:
        if selectivity <= self.routing_threshold:
            return FilterRouting.PRE_FILTER
        return FilterRouting.POST_FILTER

    def _over_fetch(self, top_k: int, selectivity: float) -> int:
        """How many hits to pull so that ``top_k`` survive a post-filter."""
        if selectivity <= 0.0:
            return top_k
        needed = int(math.ceil(top_k / selectivity))
        return max(top_k, min(needed, top_k * MAX_OVERFETCH))

    # -- planning ----------------------------------------------------------

    def plan(self, query: MemoryQuery) -> Plan:
        notes: list = []

        if query.constraints is None:
            external = query.candidate_uids
            return Plan(
                routing=FilterRouting.NONE,
                constraint=None,
                set_operators=(),
                scoring=VectorSearch(semantic_text=query.semantic_text, top_k=query.top_k),
                top_k=query.top_k,
                estimated_selectivity=1.0,
                over_fetch=0,
                external_uids=frozenset(external) if external else None,
                notes=("no structural constraints: legacy soft-only path",),
            )

        # The flat operator list is a costing view, and it is *allowed* to be
        # unavailable: a custom leaf type has no physical operator, and that is a
        # fact about the plan, not a reason to fail it.  Catch exactly that one
        # error -- anything else is a programming error and must surface.
        try:
            operators = tuple(
                sorted(operators_for(query.constraints), key=lambda op: op.cost(self.ctx))
            )
        except ConstraintEvaluationError as exc:
            operators = ()
            notes.append(
                f"flat set-phase operator list unavailable ({exc}); "
                f"set_operators is empty and set_phase_legacy_flat is therefore not a "
                f"complete cost view. set_phase_root still carries the full condition "
                f"tree with the unsupported leaf marked as cost-unknown"
            )

        # The recursive tree.  Built from the condition tree and the physical
        # operators' costs; it never evaluates a constraint.
        set_phase_root = _build_set_phase_node(query.constraints, self.ctx)

        estimate = float(query.constraints.estimate_selectivity(self.ctx))
        external_ratio = self._external_ratio(query)
        if external_ratio < 1.0:
            estimate *= external_ratio
            notes.append(
                f"estimate includes the external candidate scope "
                f"({external_ratio:.4f} of the universe)"
            )
        estimate = max(0.0, min(1.0, estimate))

        if isinstance(query.constraints, ConstraintSet):
            notes.append(
                "selectivity multiplied across set members, assuming independence; "
                "correlated predicates make this an estimate only"
            )

        notes.extend(self._degenerate_notes(operators))

        if not _is_flat_plan(set_phase_root):
            notes.append(
                "set_phase_root describes the condition's logical structure and cost "
                "view, not executed steps: this tree has nested combinations or "
                "negation, so a flat leaf list cannot express it. ExecutionResult's "
                "trace remains the authoritative record of what actually ran"
            )

        routing = self._routing_for(estimate)
        over_fetch = 0
        if routing is FilterRouting.POST_FILTER:
            over_fetch = self._over_fetch(query.top_k, estimate)
            notes.append(
                f"post-filter over-fetches {over_fetch} hits to expect "
                f"{query.top_k} survivors at selectivity {estimate:.3f}; results may "
                f"still be short when survivors rank below the global cut"
            )

        return Plan(
            routing=routing,
            constraint=query.constraints,
            set_operators=operators,
            scoring=VectorSearch(
                semantic_text=query.semantic_text,
                top_k=query.top_k,
                method=",".join(query.methods),
            ),
            top_k=query.top_k,
            estimated_selectivity=estimate,
            over_fetch=over_fetch,
            external_uids=frozenset(query.candidate_uids) if query.candidate_uids else None,
            notes=tuple(notes),
            routing_threshold=self.routing_threshold,
            set_phase_root=set_phase_root,
        )

    def explain(self, query: MemoryQuery) -> Dict[str, Any]:
        """A dict suitable for logs and for the evaluation report."""
        plan = self.plan(query)
        info = plan.as_dict()
        info["ctx"] = self.ctx.explain() if hasattr(self.ctx, "explain") else None
        return info
