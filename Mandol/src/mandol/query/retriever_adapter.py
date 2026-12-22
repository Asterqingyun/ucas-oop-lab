"""Adapters that connect the query layer to the maintained retrieval stack.

Two seams
---------
The query layer must not import ``faiss``, ``torch``, or ``MultiRetriever`` -- it
is deliberately testable with plain data.  So the connection happens through two
small adapters:

``SmartSearchRetrieverAdapter``
    Presents ``MultiRetriever.smart_search(...)`` as the ``search(query, top_k,
    **kwargs)`` shape :class:`~mandol.query.operators.VectorSearch` expects, and
    forwards ``candidate_uids`` -- the plumbing that already exists in every
    backend.

``PruneAdapter``
    Makes the pruning stage *respect* the eligible set.  Pruning is a diversity +
    token-budget decision that reorders and drops items; without a guard it can
    happily drop every structurally eligible memory in favour of a diverse
    ineligible one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence

__all__ = [
    "PruneAdapter",
    "PruneOutcome",
    "SmartSearchRetrieverAdapter",
    "default_uid_of",
]


# ---------------------------------------------------------------------------
# scoring seam
# ---------------------------------------------------------------------------

@dataclass
class SmartSearchRetrieverAdapter:
    """Adapt a ``MultiRetriever`` to the :class:`RetrieverLike` protocol.

    The query's fusion/rerank/method settings live here rather than on
    ``VectorSearch``, because ``VectorSearch`` is intentionally backend-agnostic:
    it must not know whether "rrf" or "borda" is in play.
    """

    multi_retriever: Any
    methods: Optional[Sequence[str]] = None
    fusion: str = "rrf"
    rerank: Optional[str] = None
    weights: Optional[Mapping[str, float]] = None
    extra_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def search(self, query: str, top_k: int = 10, **kwargs: Any) -> List[Any]:
        candidate_uids = kwargs.get("candidate_uids")
        call_kwargs: Dict[str, Any] = dict(self.extra_kwargs)
        if candidate_uids is not None:
            # An empty scope is a *real* answer ("nothing is eligible"), and
            # backends treat a falsy list as "no filter" -- so short-circuit here.
            if not candidate_uids:
                return []
            call_kwargs["candidate_uids"] = list(candidate_uids)

        return self.multi_retriever.smart_search(
            query,
            methods=list(self.methods) if self.methods else None,
            top_k=top_k,
            fusion_method=self.fusion,
            rerank_method=self.rerank,
            weights=dict(self.weights) if self.weights else None,
            **call_kwargs,
        )

    @classmethod
    def for_query(cls, multi_retriever: Any, query: Any, **kwargs: Any) -> "SmartSearchRetrieverAdapter":
        """Build from a :class:`~mandol.query.memory_query.MemoryQuery`."""
        return cls(
            multi_retriever=multi_retriever,
            methods=getattr(query, "methods", None),
            fusion=getattr(query, "fusion", "rrf"),
            rerank=getattr(query, "rerank", None),
            **kwargs,
        )


# ---------------------------------------------------------------------------
# pruning seam
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PruneOutcome:
    """What the guarded prune did, including what it had to refuse."""

    selected: List[Any]
    pool_before: int
    pool_after_eligibility: int
    dropped_ineligible: int
    leaked: int

    @property
    def eligibility_respected(self) -> bool:
        return self.leaked == 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "selected": len(self.selected),
            "pool_before": self.pool_before,
            "pool_after_eligibility": self.pool_after_eligibility,
            "dropped_ineligible": self.dropped_ineligible,
            "leaked": self.leaked,
        }


def default_uid_of(item: Any) -> Optional[str]:
    """Best-effort uid lookup for a prune candidate.

    Prune candidates in this codebase are richer than a ``MemoryUnit`` (they wrap
    one plus stage metadata), so the lookup is attribute-tolerant: a bare unit, an
    object with ``.unit``, or an object carrying ``chunk_id``/``uid`` directly.
    Returns ``None`` rather than guessing -- an unresolvable candidate must not be
    silently treated as eligible.
    """
    for attr in ("uid", "chunk_id"):
        value = getattr(item, attr, None)
        if isinstance(value, str):
            return value
    unit = getattr(item, "unit", None)
    if unit is not None:
        value = getattr(unit, "uid", None)
        if isinstance(value, str):
            return value
    chunk = getattr(item, "chunk", None)
    if chunk is not None:
        value = getattr(chunk, "uid", None) or getattr(chunk, "chunk_id", None)
        if isinstance(value, str):
            return value
    return None


@dataclass(frozen=True)
class PruneAdapter:
    """Run a prune function, but never outside the eligible set.

    Filtering the *input* is the real fix: a token-budget/MMR prune then makes its
    diversity choices among eligible candidates only, instead of choosing a diverse
    ineligible one that we would then have to drop.

    ``enforce`` decides what to do if the prune function still returns something
    outside the set (a buggy or non-cooperating pruner):
    ``True`` drops it and counts the leak, ``False`` keeps it and counts the leak.
    Counting either way is the point -- silently keeping or silently dropping are
    both worse than a number in the diagnostics.

    Eligibility is expressed in **uids**, not int_ids: the pruning stage works on
    retrieval objects that carry no int_id, and translating would just add a
    failure mode. ``eligible_uids=None`` means "no structural constraint".
    """

    prune_fn: Callable[[List[Any]], Sequence[Any]]
    eligible_uids: Optional[FrozenSet[str]] = None
    uid_of: Callable[[Any], Optional[str]] = default_uid_of
    enforce: bool = True

    def prune(self, candidates: Sequence[Any]) -> PruneOutcome:
        pool = list(candidates)
        allowed = self.eligible_uids

        def _eligible(item: Any) -> bool:
            if allowed is None:
                return True
            uid = self.uid_of(item)
            return uid is not None and uid in allowed

        dropped = 0
        if allowed is not None:
            kept = [c for c in pool if _eligible(c)]
            dropped = len(pool) - len(kept)
            pool = kept

        selected = list(self.prune_fn(pool))
        leaked = 0
        if allowed is not None:
            inside = [c for c in selected if _eligible(c)]
            leaked = len(selected) - len(inside)
            if self.enforce:
                selected = inside

        return PruneOutcome(
            selected=selected,
            pool_before=len(candidates),
            pool_after_eligibility=len(pool),
            dropped_ineligible=dropped,
            leaked=leaked,
        )
