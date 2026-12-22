"""Two-phase execution: set phase then score phase.

The shape of one execution
--------------------------
::

    constraints ──► [set phase: cost-ordered]  ──► CandidateSet ──┐
                                                                  ├─► hits
    semantic_text ──► [score phase]  ◄──── candidate scope ───────┘

Why the phases cannot be merged
-------------------------------
Set answers are *set algebra*; score answers are *numbers*.  ``AND`` means
intersection for the first and has no meaning at all for the second -- averaging
or multiplying two recall scores is a fusion choice, not a logical one.  Keeping
them as separate phases is what makes it possible to say precisely which part of
the enhancement changed a result.

When the tree is not flat, structure is executed, not collapsed
---------------------------------------------------------------
Cost-ordered execution is only valid when the constraint tree really is a flat
``AND`` (or flat ``OR``) of leaves: flattening ``AND(a, OR(b, c))`` into three
independent filters would silently change the semantics.  So the fast path is
taken only for flat trees.

Everything else runs through :meth:`Executor._run_tree`, a recursive interpreter
that walks the **Constraint tree** -- the sole semantic authority -- level by
level: a known leaf runs its physical operator once, ``AND``/``OR`` recurse
cheapest-first and short-circuit, and anything whose semantics this layer does not
re-implement (``Not``, a leaf without an operator, an unknown composite) is
evaluated *once* by ``Constraint.evaluate`` and recorded as an explicitly named
``opaque(...)`` step.

Three things that used to be one black box are now distinguishable:

* **flat fast path** -- one step per physical operator, ``used_tree_evaluation``
  stays ``False``;
* **recursive tree path** -- leaf steps plus ``and(...)``/``or(...)`` steps,
  ``used_tree_evaluation=True``;
* **opaque node** -- one ``opaque(...)`` step, counted in ``opaque_evaluations``.

Three phases when a pruner is configured
----------------------------------------
::

    set ──► candidates ──► score (scope) ──► prune (guarded) ──► top_k

Pruning is opt-in (``Executor(pruner=...)``).  When present it runs through
:class:`~mandol.query.retriever_adapter.PruneAdapter`, which filters the pool to
the eligible set *before* the pruner chooses -- a diversity/token-budget prune
that chooses among ineligible candidates and is then corrected afterwards has
already made the wrong choice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .candidate_set import CandidateSet
from .constraints import Constraint, ConstraintSet, Not
from .context import ConstraintContext, ConstraintEvaluationError
from .operators import (
    Operator,
    OperatorKind,
    RetrieverLike,
    ScoredHit,
    VectorSearch,
    operator_for_leaf,
    operators_for,
)
from .policies import LogicalOp
from .retriever_adapter import PruneAdapter, PruneOutcome

__all__ = ["ExecutionResult", "ExecutionStep", "Executor", "SetPhaseOutcome",
           "POST_FETCH_FLOOR_MULTIPLIER", "post_fetch_depth"]


#: Multiplier of ``top_k`` that a post-filter must fetch at least.
#:
#: Why a floor at all
#: ------------------
#: ``plan.over_fetch`` is derived from the *estimated* selectivity.  When the
#: estimate says ``pre_filter`` (so ``over_fetch == 0``) but the measured
#: selectivity routes the query to ``POST_FILTER``, the post branch used to fetch
#: exactly ``top_k``.  A post-filter that fetches only ``top_k`` cannot return
#: more eligible units than the unconstrained baseline did at that K -- measured on
#: conv-26, 9 queries tied with the baseline *exactly* and 13 of 70 came up short.
#:
#: What ``4`` is, and is not
#: -------------------------
#: ``4`` is a **conservative default supported by the conv-26 quality-cost
#: experiment**, not a cross-dataset optimum.  A floor of ``4 * top_k`` (200 at
#: top_k=50) raised RER@50 on the 70-query set from 0.9429 to 0.9989 and cut
#: shortfall from 13 to 1, with no measurable latency increase (+2.0 ms, 95% CI
#: [-5.5, +8.9], n=70, 3 rounds).  A larger floor (500) reaches 1.0000, but both
#: numbers were tuned on **one conversation** -- re-measure before changing them,
#: and do not read 4 as a constant that generalises.
POST_FETCH_FLOOR_MULTIPLIER = 4


def post_fetch_depth(top_k: int, over_fetch: int, universe: int) -> int:
    """How deep a post-filter should fetch.

    Four clauses, each answering a measured failure:

    * ``top_k`` -- never fetch less than the caller asked for;
    * ``over_fetch`` -- a larger estimate-driven over-fetch must **not** be
      squeezed back down by the floor;
    * ``POST_FETCH_FLOOR_MULTIPLIER * top_k`` -- the floor itself, which rescues
      the "estimated ``pre_filter``, measured ``post_filter``, ``over_fetch == 0``"
      case that used to degrade to a ``top_k``-deep global fetch;
    * ``min(universe, ...)`` -- never ask for more units than exist.

    The floor scales with ``top_k`` rather than being a literal 200, so a caller
    asking for a different depth gets a proportionally different floor.
    """
    return min(
        int(universe),
        max(int(top_k), int(over_fetch), POST_FETCH_FLOOR_MULTIPLIER * int(top_k)),
    )


def _routing_for(selectivity: float, threshold: Optional[float] = None):
    """Map a measured selectivity to a routing decision.

    One threshold, two regimes (P6): ``rho <= T`` pre-filters (score inside the
    candidate set), ``rho > T`` post-filters (score globally, then discard).

    The threshold defaults to :mod:`mandol.query.policies`, the single place it is
    declared; a plan may carry its own value (a planner configured with a custom
    threshold must not be silently overridden).
    """
    from .planner import FilterRouting
    from .policies import ROUTING_THRESHOLD

    cut = ROUTING_THRESHOLD if threshold is None else float(threshold)
    if selectivity <= cut:
        return FilterRouting.PRE_FILTER
    return FilterRouting.POST_FILTER


@dataclass(frozen=True)
class ExecutionStep:
    """One executed step, recorded so a plan can be explained after the fact."""

    phase: str
    operator: str
    cost: float
    input_size: int
    output_size: int
    elapsed_ms: float = 0.0
    note: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "operator": self.operator,
            "cost": round(self.cost, 3),
            "input": self.input_size,
            "output": self.output_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "note": self.note,
        }


@dataclass(frozen=True)
class SetPhaseOutcome:
    """What :meth:`Executor.run_set_phase` returns.

    A named record rather than a wider tuple, because the set phase now reports
    *three* independent facts and both entry points (``run`` / ``execute``) have to
    pass all of them through: the candidates, the trace, which path produced them,
    and how many nodes were handed to ``Constraint.evaluate`` as opaque.
    """

    candidates: CandidateSet
    trace: List[ExecutionStep] = field(default_factory=list)
    used_tree_evaluation: bool = False
    opaque_evaluations: int = 0


@dataclass
class _TreeRun:
    """Mutable bookkeeping for one recursive set-phase evaluation."""

    opaque_evaluations: int = 0
    #: ``id(constraint) -> (constraint, SetPhaseNode)``; keeps the constraint alive
    #: so an id cannot be recycled under its own entry.
    cost_cache: Dict[int, Tuple[Constraint, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionResult:
    """What one execution produced, plus the evidence of how.

    ``routing`` is the **measured** decision -- taken after the set phase, from the
    real candidate count.  ``estimated_routing`` is what the plan predicted.  When
    they differ, ``notes`` says so: that difference is the concrete measure of how
    wrong the independence assumption was, and it is exactly the number worth
    reporting rather than hiding.

    ``used_tree_evaluation`` and ``opaque_evaluations`` separate two things that
    used to be one flag:

    * ``used_tree_evaluation`` -- the flat physical-operator fast path was *not*
      taken (either the tree is nested, or it contains a node this layer cannot
      express as an operator);
    * ``opaque_evaluations`` -- how many nodes were actually handed to
      ``Constraint.evaluate`` as a whole.  A nested ``AND(A, OR(B, C))`` of three
      known leaves is ``used_tree_evaluation=True`` with
      ``opaque_evaluations == 0``: fully expanded, nothing opaque.  A single root
      ``Not`` is ``1``.  That distinction is the whole point -- "we recursed" and
      "we gave up on a node" are not the same claim.
    """

    candidates: CandidateSet
    hits: List[ScoredHit] = field(default_factory=list)
    trace: List[ExecutionStep] = field(default_factory=list)
    used_tree_evaluation: bool = False
    routing: Optional[Any] = None
    estimated_routing: Optional[Any] = None
    notes: Tuple[str, ...] = field(default=())
    prune: Optional[PruneOutcome] = None
    opaque_evaluations: int = 0

    @property
    def candidate_uids_size(self) -> int:
        return self.candidates.size

    @property
    def set_phase_cost(self) -> float:
        return sum(s.cost for s in self.trace if s.phase == "set")

    @property
    def routing_changed(self) -> bool:
        return (
            self.routing is not None
            and self.estimated_routing is not None
            and self.routing is not self.estimated_routing
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "candidates": self.candidates.size,
            "universe": self.candidates.universe_size,
            "selectivity": round(self.candidates.selectivity, 6),
            "routing": getattr(self.routing, "value", self.routing),
            "estimated_routing": getattr(self.estimated_routing, "value", self.estimated_routing),
            "routing_changed": self.routing_changed,
            "hits": [
                {"uid": h.uid, "score": round(h.score, 6), "method": h.method}
                for h in self.hits
            ],
            "used_tree_evaluation": self.used_tree_evaluation,
            "opaque_evaluations": self.opaque_evaluations,
            "set_phase_cost": round(self.set_phase_cost, 3),
            "prune": self.prune.as_dict() if self.prune is not None else None,
            "notes": list(self.notes),
            "trace": [s.as_dict() for s in self.trace],
        }


class Executor:
    """Runs a constraint tree (set phase) and an optional recall (score phase).

    Args:
        ctx: The evaluation context.
        retriever: Anything with ``search(query, top_k, **kwargs)`` -- a real
            retriever or a test double.  Without it the score phase is skipped,
            which is what a pure filter query wants.
        pruner: Optional ``List[item] -> Sequence[item]`` stage applied after
            recall (MMR / token budget / any diversity policy).  It always runs
            through :class:`PruneAdapter`, so it can only ever reorder and drop
            *eligible* hits.  ``None`` means "no pruning", which is the default:
            the evaluation reports the un-pruned path, and pruning is a separate,
            measurable decision rather than a silent one.
    """

    def __init__(
        self,
        ctx: ConstraintContext,
        retriever: Optional[RetrieverLike] = None,
        pruner: Optional[Callable[[List[Any]], Sequence[Any]]] = None,
    ):
        self.ctx = ctx
        self.retriever = retriever
        self.pruner = pruner

    # -- set phase ---------------------------------------------------------

    def _is_flat(self, constraint: Constraint) -> Optional[LogicalOp]:
        """Return the operator when the tree is safely flattenable.

        A single leaf counts: it is trivially a flat ``AND`` of one, and routing it
        through the tree path would needlessly drop its operator trace.  ``Not``
        never counts -- inverting flips selectivity, so it must keep its wrapper.

        Everything is decided through the composite protocol, not by naming types.
        The previous version asked ``isinstance(constraint, ConstraintSet)`` and
        treated *any* other node as a leaf -- which silently flattened a custom
        composite into its children's operators, i.e. answered ``AND(a, b)`` where
        the query said something else entirely.  A node that reports
        ``is_composite`` without being a shape this executor understands is not
        flattenable; it is opaque.
        """
        if isinstance(constraint, Not):
            return None
        if not constraint.is_composite:
            return LogicalOp.AND            # a single leaf is an AND of one
        if not isinstance(constraint, ConstraintSet):
            return None                     # unknown composite: not flattenable
        for child in constraint.children:
            if child.is_composite:
                return None                 # nested or negated: keep the structure
        return constraint.op

    def run_set_phase(self, constraint: Optional[Constraint]) -> SetPhaseOutcome:
        """Evaluate the set phase.

        Two paths, chosen by structure only:

        * **flat fast path** -- the tree is a flat ``AND``/``OR`` of leaves *and*
          every leaf has a physical operator.  Unchanged from before: operators,
          cost ordering, short circuit, same trace shape.
        * **recursive tree path** -- everything else, including a flat tree that
          contains a leaf type this layer has no operator for.  Previously such a
          tree was collapsed into one ``tree(...)`` step; now the known parts are
          still executed level by level and only the genuinely unknown nodes are
          opaque.
        """
        universe = self.ctx.total_units
        if constraint is None:
            return SetPhaseOutcome(CandidateSet.full(universe), [], False, 0)

        flat_op = self._is_flat(constraint)
        if flat_op is not None:
            try:
                operators = operators_for(constraint)
            except ConstraintEvaluationError:
                # a custom leaf type this layer has no operator for: fall through
                # to the recursive path so the *known* part of the tree keeps its
                # structure and only that leaf becomes opaque
                operators = []
            if operators:
                return self._run_flat(flat_op, operators, universe)

        trace: List[ExecutionStep] = []
        run = _TreeRun()
        candidates = self._run_tree(constraint, trace, run)
        return SetPhaseOutcome(candidates, trace, True, run.opaque_evaluations)

    def _run_flat(
        self,
        flat_op: LogicalOp,
        operators: List[Operator],
        universe: int,
    ) -> SetPhaseOutcome:
        """The original flat fast path, unchanged in behaviour and trace shape."""
        ordered = sorted(operators, key=lambda op: op.cost(self.ctx))
        trace: List[ExecutionStep] = []

        if flat_op is LogicalOp.AND:
            acc = CandidateSet.full(universe)
            for op in ordered:
                started = time.perf_counter()
                produced = op.execute(self.ctx)
                elapsed = (time.perf_counter() - started) * 1000.0
                before = acc.size
                acc = acc.intersect(produced)
                trace.append(ExecutionStep(
                    phase="set",
                    operator=op.describe(),
                    cost=op.cost(self.ctx),
                    input_size=before,
                    output_size=acc.size,
                    elapsed_ms=elapsed,
                ))
                if acc.is_empty():
                    break            # short circuit: the rest cannot add anything
            return SetPhaseOutcome(acc, trace, False, 0)

        acc = CandidateSet.empty(universe)
        for op in ordered:
            started = time.perf_counter()
            produced = op.execute(self.ctx)
            elapsed = (time.perf_counter() - started) * 1000.0
            before = acc.size
            acc = acc.union(produced)
            trace.append(ExecutionStep(
                phase="set",
                operator=op.describe(),
                cost=op.cost(self.ctx),
                input_size=before,
                output_size=acc.size,
                elapsed_ms=elapsed,
            ))
            if acc.is_full():
                break            # short circuit: everything is already included
        return SetPhaseOutcome(acc, trace, False, 0)

    # -- recursive tree path -----------------------------------------------

    def _run_tree(
        self,
        constraint: Constraint,
        trace: List[ExecutionStep],
        run: _TreeRun,
    ) -> CandidateSet:
        """Evaluate one subtree, recursing through ``AND``/``OR``.

        The **Constraint** is the semantic authority throughout: this walks the
        condition tree, never the plan tree, and every composite's semantics comes
        from its own ``op``.  The plan tree is consulted only for work ordering
        (via :func:`~mandol.query.planner.order_set_phase_children`), so the
        executor cannot answer a different question from the one planned.

        Each node is evaluated exactly once.  Trace steps are recorded from results
        already in hand -- nothing is re-evaluated to describe it.
        """
        universe = self.ctx.total_units

        if isinstance(constraint, Not):
            # Authoritative wrapper. Closed-world (EXCLUDE) negation is the child's
            # false_region, open-world (KEEP) is the complement; both live in
            # Constraint.evaluate and are deliberately NOT re-implemented here.
            return self._run_opaque(
                constraint, trace, run,
                reason=(
                    "authoritative Not wrapper: three-valued negation is decided by "
                    "Constraint.evaluate (child.false_region / complement), not "
                    "re-expanded as a filter"
                ),
            )

        if isinstance(constraint, ConstraintSet):
            return self._run_composite(constraint, trace, run)

        operator = operator_for_leaf(constraint)
        if operator is not None:
            started = time.perf_counter()
            produced = operator.execute(self.ctx)
            elapsed = (time.perf_counter() - started) * 1000.0
            trace.append(ExecutionStep(
                phase="set",
                operator=operator.describe(),
                cost=operator.cost(self.ctx),
                # the leaf searched the whole universe; its output is its own set,
                # not the parent's running total (which the parent reports)
                input_size=universe,
                output_size=produced.size,
                elapsed_ms=elapsed,
            ))
            return produced

        if constraint.is_composite:
            return self._run_opaque(
                constraint, trace, run,
                reason=(
                    f"combination semantics of {type(constraint).__name__} are unknown "
                    f"to the executor: evaluated by Constraint.evaluate"
                ),
            )
        return self._run_opaque(
            constraint, trace, run,
            reason=(
                f"no physical operator for this leaf type "
                f"({type(constraint).__name__}): evaluated by Constraint.evaluate"
            ),
        )

    def _run_composite(
        self,
        constraint: ConstraintSet,
        trace: List[ExecutionStep],
        run: _TreeRun,
    ) -> CandidateSet:
        """Run an ``AND`` or ``OR`` node level by level, cheapest first."""
        from .planner import order_set_phase_children

        universe = self.ctx.total_units
        ordered = order_set_phase_children(
            constraint.children, self.ctx, cache=run.cost_cache
        )
        started = time.perf_counter()

        if constraint.op is LogicalOp.AND:
            acc = CandidateSet.full(universe)
            evaluated = 0
            stop = "no short circuit"
            for child in ordered:
                acc = acc.intersect(self._run_tree(child, trace, run))
                evaluated += 1
                if acc.is_empty():
                    stop = "short-circuited: empty intersection"
                    break
            elapsed = (time.perf_counter() - started) * 1000.0
            trace.append(ExecutionStep(
                phase="set",
                operator=f"and({len(ordered)} children)",
                cost=float(len(ordered)),
                input_size=universe,
                output_size=acc.size,
                elapsed_ms=elapsed,
                note=f"{evaluated}/{len(ordered)} children evaluated; {stop}",
            ))
            return acc

        acc = CandidateSet.empty(universe)
        evaluated = 0
        stop = "no short circuit"
        for child in ordered:
            acc = acc.union(self._run_tree(child, trace, run))
            evaluated += 1
            if acc.is_full():
                stop = "short-circuited: full union"
                break
        elapsed = (time.perf_counter() - started) * 1000.0
        trace.append(ExecutionStep(
            phase="set",
            operator=f"or({len(ordered)} children)",
            cost=float(len(ordered)),
            input_size=universe,
            output_size=acc.size,
            elapsed_ms=elapsed,
            note=f"{evaluated}/{len(ordered)} children evaluated; {stop}",
        ))
        return acc

    def _run_opaque(
        self,
        constraint: Constraint,
        trace: List[ExecutionStep],
        run: _TreeRun,
        *,
        reason: str,
    ) -> CandidateSet:
        """Hand one node to ``Constraint.evaluate`` -- once -- and record it."""
        started = time.perf_counter()
        produced = constraint.evaluate(self.ctx)
        elapsed = (time.perf_counter() - started) * 1000.0
        run.opaque_evaluations += 1
        trace.append(ExecutionStep(
            phase="set",
            operator=f"opaque({constraint.describe()})",
            cost=float(produced.size),
            input_size=self.ctx.total_units,
            output_size=produced.size,
            elapsed_ms=elapsed,
            note=reason,
        ))
        return produced

    # -- score phase -------------------------------------------------------

    def run_score_phase(
        self,
        semantic_text: Optional[str],
        scope: Optional[CandidateSet],
        top_k: int = 10,
        *,
        filter_to: Optional[CandidateSet] = None,
        note: Optional[str] = None,
    ) -> Tuple[List[ScoredHit], List[ExecutionStep]]:
        """Score inside ``scope``, or globally when ``scope`` is ``None``.

        ``filter_to`` implements the post-filter routing: recall without a scope,
        then keep only hits whose uid survives.  That is intentionally *not* the
        same as scoring inside the scope -- a global index search ranks better and
        costs the same, and the caller has already decided the eligible set is too
        large for a selector to be worth building.

        ``scope=None`` must be passed as ``None``, not as a full-universe
        ``CandidateSet``: the two produce the same answer, but the latter makes
        every backend materialise a ``candidate_uids`` list that cannot exclude
        anything and intersect against it anyway.
        """
        if not semantic_text or self.retriever is None:
            return [], []
        op = VectorSearch(semantic_text=semantic_text, top_k=top_k)
        started = time.perf_counter()
        hits = op.execute(self.retriever, self.ctx, scope=scope)
        elapsed = (time.perf_counter() - started) * 1000.0
        input_size = scope.size if scope is not None else self.ctx.total_units

        if filter_to is not None:
            allowed = set(self.ctx.uids_for_int_ids(filter_to.int_ids))
            hits = [h for h in hits if h.uid in allowed]
            note = "post-filtered"

        return hits, [
            ExecutionStep(
                phase="score",
                operator=op.describe(),
                cost=op.cost(self.ctx),
                input_size=input_size,
                output_size=len(hits),
                elapsed_ms=elapsed,
                note=note,
            )
        ]

    # -- prune phase -------------------------------------------------------

    def _run_prune(
        self,
        hits: List[ScoredHit],
        candidates: CandidateSet,
    ) -> Tuple[List[ScoredHit], Optional[PruneOutcome], List[ExecutionStep]]:
        """Apply the configured pruner behind the eligibility guard.

        ``eligible`` is the *candidate set*, not the score scope: under
        ``POST_FILTER`` the scope is deliberately the whole universe, and using it
        would tell the pruner that everything is eligible -- exactly the bug the
        adapter exists to prevent.
        """
        if self.pruner is None or not hits:
            return hits, None, []

        eligible: Optional[frozenset] = None
        if not candidates.is_full():
            eligible = frozenset(self.ctx.uids_for_int_ids(candidates.int_ids))

        adapter = PruneAdapter(prune_fn=self.pruner, eligible_uids=eligible)
        started = time.perf_counter()
        outcome = adapter.prune(hits)
        elapsed = (time.perf_counter() - started) * 1000.0

        note = None
        if outcome.leaked:
            note = (
                f"pruner returned {outcome.leaked} item(s) outside the eligible set; "
                f"{'dropped' if adapter.enforce else 'kept'} and counted"
            )
        step = ExecutionStep(
            phase="prune",
            operator=(
                "prune(guarded, "
                f"eligible={'universe' if eligible is None else len(eligible)})"
            ),
            cost=float(outcome.pool_after_eligibility),
            input_size=outcome.pool_before,
            output_size=len(outcome.selected),
            elapsed_ms=elapsed,
            note=note,
        )
        return list(outcome.selected), outcome, [step]

    # -- plan driven -------------------------------------------------------

    def run(self, plan: Any) -> ExecutionResult:
        """Execute a :class:`~mandol.query.planner.Plan`.

        The plan's routing is an estimate.  Once the set phase has run, the
        **measured** candidate count decides (again), because the estimate
        multiplies leaf selectivities and assumes independence.
        """
        from .planner import FilterRouting

        notes: List[str] = list(getattr(plan, "notes", ()) or ())
        set_phase = self.run_set_phase(getattr(plan, "constraint", None))
        candidates = set_phase.candidates
        set_trace = set_phase.trace
        tree_eval = set_phase.used_tree_evaluation
        opaque_evaluations = set_phase.opaque_evaluations

        external = getattr(plan, "external_uids", None)
        if external:
            keep = self.ctx.int_ids_for_uids(external)
            before = candidates.size
            candidates = candidates.intersect(CandidateSet(keep, self.ctx.total_units))
            set_trace.append(ExecutionStep(
                phase="set",
                operator=f"external_scope({len(external)} uids)",
                cost=float(len(external)),
                input_size=before,
                output_size=candidates.size,
            ))

        measured_routing = getattr(plan, "routing", None)
        if getattr(plan, "constraint", None) is not None:
            if candidates.is_empty():
                measured_routing = FilterRouting.SKIP
            else:
                measured_routing = _routing_for(
                    candidates.selectivity,
                    getattr(plan, "routing_threshold", None),
                )
            estimated = getattr(plan, "routing", None)
            if estimated is not None and estimated is not measured_routing:
                notes.append(
                    f"routing revised from {getattr(estimated, 'value', estimated)} to "
                    f"{getattr(measured_routing, 'value', measured_routing)}: measured "
                    f"selectivity {candidates.selectivity:.4f} vs estimated "
                    f"{getattr(plan, 'estimated_selectivity', float('nan')):.4f}"
                )

        hits: List[ScoredHit] = []
        score_trace: List[ExecutionStep] = []
        semantic_text = getattr(getattr(plan, "scoring", None), "semantic_text", None)
        top_k = int(getattr(plan, "top_k", 10) or 10)

        if measured_routing is FilterRouting.SKIP:
            notes.append("eligible set is empty: recall skipped")
        elif measured_routing is FilterRouting.POST_FILTER:
            # A post-filter cannot return eligible units that never entered its
            # pool, and ``over_fetch`` is computed from the *estimated* selectivity
            # -- so an unfloored post fetch can degrade to ``top_k`` exactly when
            # the estimate said pre_filter and the measurement said post_filter.
            # The floor is a conservative default (see the constant above).
            fetch = post_fetch_depth(
                top_k,
                int(getattr(plan, "over_fetch", 0) or 0),
                self.ctx.total_units,
            )
            hits, score_trace = self.run_score_phase(
                semantic_text, None, top_k=fetch, filter_to=candidates
            )
        elif measured_routing is FilterRouting.NONE:
            # No structural half at all, so the eligible set *is* the universe.
            # Passing that CandidateSet as the scope asks every backend to build
            # and intersect a candidate_uids filter that cannot exclude anything:
            # identical answer, measurable waste (a 1390-uid list per query on the
            # shipped artifact).  ``scope=None`` is the request it actually means.
            hits, score_trace = self.run_score_phase(
                semantic_text,
                None,
                top_k=top_k,
                note="no structural constraint: recall ran unscoped",
            )
        else:
            hits, score_trace = self.run_score_phase(semantic_text, candidates, top_k=top_k)

        hits, prune_outcome, prune_trace = self._run_prune(hits, candidates)
        score_trace = score_trace + prune_trace
        if prune_outcome is not None and len(prune_outcome.selected) < prune_outcome.pool_before:
            notes.append(
                f"prune kept {len(prune_outcome.selected)} of "
                f"{prune_outcome.pool_before} recalled hits"
            )

        if measured_routing is FilterRouting.POST_FILTER:
            if len(hits) < top_k:
                notes.append(
                    f"post-filter returned {len(hits)} of {top_k} requested: survivors "
                    f"ranked below the global cut of {fetch}"
                )
            hits = hits[:top_k]

        return ExecutionResult(
            candidates=candidates,
            hits=hits,
            trace=set_trace + score_trace,
            used_tree_evaluation=tree_eval,
            routing=measured_routing,
            estimated_routing=getattr(plan, "routing", None),
            notes=tuple(notes),
            prune=prune_outcome,
            opaque_evaluations=opaque_evaluations,
        )

    # -- both --------------------------------------------------------------

    def execute(
        self,
        constraint: Optional[Constraint] = None,
        semantic_text: Optional[str] = None,
        top_k: int = 10,
    ) -> ExecutionResult:
        set_phase = self.run_set_phase(constraint)
        candidates = set_phase.candidates
        # ``constraint is None`` means "no filter", and the honest way to say that
        # to the retriever is ``scope=None`` -- see ``run``.
        scope = None if constraint is None else candidates
        hits, score_trace = self.run_score_phase(
            semantic_text,
            scope,
            top_k=top_k,
            note=None if scope is not None else "no structural constraint: recall ran unscoped",
        )
        hits, prune_outcome, prune_trace = self._run_prune(hits, candidates)
        return ExecutionResult(
            candidates=candidates,
            hits=hits,
            trace=set_phase.trace + score_trace + prune_trace,
            used_tree_evaluation=set_phase.used_tree_evaluation,
            prune=prune_outcome,
            opaque_evaluations=set_phase.opaque_evaluations,
        )
