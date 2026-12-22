"""``MemoryQuery`` — the aggregate root of one composite memory query.

A ``MemoryQuery`` is the *whole* request, and it is the only object a caller has
to understand:

    semantic_text : the semantic ("soft") part that stays in the existing channels
    constraints   : the structural ("hard") part, a nestable Constraint tree
    retrieval spec: methods / fusion / top_k / rerank for the scoring stage

Keeping the two halves in one object is what lets the planner decide *where* each
half acts: constraints narrow the candidate set first, then the existing
multi-channel retrieval scores only what survived. The soft path is untouched, so
the original behaviour remains available by leaving ``constraints`` empty.

Note the split of responsibility with :class:`~mandol.query.query_bundle`-style
objects: the feature cache stays a cache. Constraints are not stuffed into it,
because caching query *features* and describing query *conditions* are different
change reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple

from .constraints import Constraint
from .policies import LogicalOp

__all__ = ["MemoryQuery"]

DEFAULT_METHODS: Tuple[str, ...] = ("cosine_similarity", "bm25", "splade")


@dataclass(frozen=True)
class MemoryQuery:
    """One composite memory query.

    Args:
        semantic_text: Natural-language part, handled by the existing channels.
            Must be non-empty — a pure structural filter is a set operation, not a
            memory query, and pretending otherwise would let the scoring stage
            run with nothing to score.
        constraints: Constraint tree (or a single leaf). ``None`` means
            "no structural part", i.e. the legacy soft-only path. A bare leaf
            is kept as-is rather than wrapped, because a one-child
            ``ConstraintSet`` is not a legal node.
        methods: Retrieval channels for the scoring stage.
        fusion: Fusion strategy passed through to the existing retriever.
        top_k: Final number of memories requested.
        rerank: Optional reranker identifier, or ``None`` to skip reranking.
        candidate_uids: Optional externally supplied candidate scope, ANDed with
            ``constraints``. This is how a caller reuses the existing
            ``candidate_uids`` plumbing instead of inventing a second one.

    Invariants:
        * ``semantic_text`` is a non-empty (after strip) string;
        * ``top_k >= 1``;
        * ``methods`` is non-empty after normalisation;
        * every constraint in the tree is a ``Constraint`` instance.
    """

    semantic_text: str
    constraints: Optional[Constraint] = None
    methods: Sequence[str] = field(default=DEFAULT_METHODS)
    fusion: str = "rrf"
    top_k: int = 20
    rerank: Optional[str] = "baai"
    candidate_uids: Optional[FrozenSet[str]] = None

    def __post_init__(self) -> None:
        text = self.semantic_text
        if not isinstance(text, str) or not text.strip():
            raise ValueError("MemoryQuery.semantic_text must be a non-empty string")
        object.__setattr__(self, "semantic_text", text.strip())

        if int(self.top_k) < 1:
            raise ValueError(f"MemoryQuery.top_k must be >= 1, got {self.top_k}")
        object.__setattr__(self, "top_k", int(self.top_k))

        methods = tuple(str(m) for m in (self.methods or ()))
        if not methods:
            methods = DEFAULT_METHODS
        object.__setattr__(self, "methods", methods)

        if not isinstance(self.fusion, str) or not self.fusion.strip():
            raise ValueError("MemoryQuery.fusion must be a non-empty string")
        object.__setattr__(self, "fusion", self.fusion.strip().lower())

        if self.rerank is not None and not str(self.rerank).strip():
            object.__setattr__(self, "rerank", None)

        if self.constraints is not None:
            if not isinstance(self.constraints, Constraint):
                raise TypeError(
                    "MemoryQuery.constraints must be a mandol.query Constraint, got "
                    f"{type(self.constraints).__name__}"
                )

        if self.candidate_uids is not None:
            object.__setattr__(self, "candidate_uids", frozenset(str(u) for u in self.candidate_uids))

    # -- inspection ---------------------------------------------------------

    @property
    def has_constraints(self) -> bool:
        return self.constraints is not None

    def iter_constraints(self) -> Iterator[Constraint]:
        """Pre-order traversal of the constraint tree (empty when there is none)."""
        if self.constraints is None:
            return
        yield from self.constraints.walk()

    def leaf_constraints(self) -> List[Constraint]:
        """Leaf predicates only — the planner's costing inputs."""
        if self.constraints is None:
            return []
        return self.constraints.leaves()

    def describe(self) -> str:
        """One-line summary, handy for logs and for the evaluation report."""
        parts = [f"top_k={self.top_k}", f"methods={'+'.join(self.methods)}", f"fusion={self.fusion}"]
        if self.rerank:
            parts.append(f"rerank={self.rerank}")
        if self.candidate_uids is not None:
            parts.append(f"candidate_uids={len(self.candidate_uids)}")
        cond = self.constraints.describe() if self.constraints else "(no structural constraint)"
        return f"MemoryQuery[{', '.join(parts)}] {cond}"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "semantic_text": self.semantic_text,
            "constraints": self.constraints.describe() if self.constraints else None,
            "leaf_constraint_count": len(self.leaf_constraints()),
            "methods": list(self.methods),
            "fusion": self.fusion,
            "top_k": self.top_k,
            "rerank": self.rerank,
            "candidate_uids": len(self.candidate_uids) if self.candidate_uids is not None else None,
        }
