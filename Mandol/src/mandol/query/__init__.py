"""Predicate layer of the fused-index enhancement.

This package holds the **declarative** half of a composite memory query — the
condition tree — plus the value object it evaluates to.  Nothing here touches
faiss, rustworkx, a model, or the network, which is deliberate:

* the layer is unit-testable with plain Python data (see
  :class:`~mandol.query.context.InMemoryConstraintContext`);
* the runtime specifics live behind
  :class:`~mandol.query.context.ConstraintContext`, so the same conditions work
  over an artifact snapshot, a live ``SemanticGraph``, or a fixture.

Layering::

    MemoryQuery
      └── Constraint tree        (constraints.py)
            ├── AttrCond
            ├── TimeRange
            ├── GraphHop
            ├── Not
            └── ConstraintSet       <- a combination of conditions IS a condition
      └── evaluate(ctx) ──►  CandidateSet   (candidate_set.py)

The planner consumes the tree; the executor consumes the sets:
``Constraint`` says *what to filter*, ``CandidateSet`` is *what survived*.
"""

from .attr_index import AttributeIndex
from .candidate_set import CandidateSet, universe_of
from .constraints import (
    AttrCond,
    Constraint,
    ConstraintSet,
    GraphHop,
    Not,
    TimeRange,
    all_of,
    any_of,
)
from .context import (
    ConstraintContext,
    ConstraintEvaluationError,
    InMemoryConstraintContext,
)
from .executor import (
    POST_FETCH_FLOOR_MULTIPLIER,
    ExecutionResult,
    ExecutionStep,
    Executor,
    post_fetch_depth,
)
from .memory_context import (
    DEFAULT_ATTRIBUTES,
    SemanticMemoryContext,
    default_attribute_getter,
    structural_neighbor_fn,
)
from .memory_query import DEFAULT_METHODS, MemoryQuery
from .metrics import (
    DEFAULT_K_VALUES,
    Aggregate,
    QueryScore,
    aggregate,
    headroom_capture,
    ideal_recall_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    random_recall_at_k,
    recall_at_k,
    recall_ceiling_without_filtering,
    recall_efficiency,
)
from .operators import (
    AttributeFilter,
    GraphExpand,
    Operator,
    OperatorKind,
    RetrieverLike,
    ScoredHit,
    TimeFilter,
    VectorSearch,
    operator_for_leaf,
    operators_for,
)
from .policies import LogicalOp, MissingPolicy, TimeAxis
from .planner import (
    SET_PHASE_KINDS,
    FilterRouting,
    Plan,
    Planner,
    SetPhaseNode,
)
from .retriever_adapter import (
    PruneAdapter,
    PruneOutcome,
    SmartSearchRetrieverAdapter,
    default_uid_of,
)
from .time_index import AxisResolution, TimeIndex

__all__ = [
    # value object
    "CandidateSet",
    "universe_of",
    # condition tree
    "Constraint",
    "AttrCond",
    "TimeRange",
    "GraphHop",
    "Not",
    "ConstraintSet",
    "all_of",
    "any_of",
    # context
    "ConstraintContext",
    "ConstraintEvaluationError",
    "InMemoryConstraintContext",
    "SemanticMemoryContext",
    "DEFAULT_ATTRIBUTES",
    "default_attribute_getter",
    "structural_neighbor_fn",
    # indexes
    "AttributeIndex",
    "TimeIndex",
    "AxisResolution",
    # operators / execution
    "Operator",
    "OperatorKind",
    "AttributeFilter",
    "TimeFilter",
    "GraphExpand",
    "VectorSearch",
    "ScoredHit",
    "RetrieverLike",
    "operator_for_leaf",
    "operators_for",
    "Executor",
    "ExecutionResult",
    "ExecutionStep",
    "post_fetch_depth",
    "POST_FETCH_FLOOR_MULTIPLIER",
    # planning
    "Planner",
    "Plan",
    "FilterRouting",
    # recursive set-phase plan tree
    "SetPhaseNode",
    "SET_PHASE_KINDS",
    # wiring
    "SmartSearchRetrieverAdapter",
    "PruneAdapter",
    "PruneOutcome",
    "default_uid_of",
    # query
    "MemoryQuery",
    "DEFAULT_METHODS",
    # metrics
    "DEFAULT_K_VALUES",
    "QueryScore",
    "Aggregate",
    "aggregate",
    "recall_at_k",
    "precision_at_k",
    "ndcg_at_k",
    "mrr",
    "ideal_recall_at_k",
    "random_recall_at_k",
    "recall_efficiency",
    "headroom_capture",
    "recall_ceiling_without_filtering",
    # policies
    "LogicalOp",
    "MissingPolicy",
    "TimeAxis",
]
