"""Enumerations shared by the predicate layer.

These encode decisions that were *made explicit* during the gap analysis rather
than left implicit in field-name conventions:

``MissingPolicy``
    When a memory unit has no value for a constrained attribute, is that "does
    not match" (closed world) or "not applicable, keep it" (open world)?  The
    shipped artifact makes this unavoidable: episodic facts carry no ``session_id``
    at all, so ``session_id == 'session_9'`` cannot be answered by inspecting the
    unit — the *query* has to say what absence means.

``TimeAxis``
    Two independent temporal axes.  Coverage in the artifact is complementary
    (hierarchical/episodic have event time, only entity-relation has a per-unit
    record time), so the axis must be named by the caller rather than inferred
    from whichever field happens to parse.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["LogicalOp", "MissingPolicy", "TimeAxis"]


class MissingPolicy(str, Enum):
    """How a predicate treats units that lack the constrained value."""

    EXCLUDE = "exclude"
    """Closed world: absent value counts as "does not match"."""

    KEEP = "keep"
    """Open world: absent value counts as "not applicable", so keep the unit."""

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


class TimeAxis(str, Enum):
    """Which temporal axis a ``TimeRange`` constrains."""

    EVENT = "event"
    """When the described situation happened ("she said it last Tuesday")."""

    RECORD = "record"
    """When the memory was written into the store."""

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


class LogicalOp(str, Enum):
    """Combination operator of a :class:`~mandol.query.constraints.ConstraintSet`."""

    AND = "and"
    OR = "or"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


# ---------------------------------------------------------------------------
# filter routing threshold
# ---------------------------------------------------------------------------
#
# A candidate set can be applied to the vector index in two ways, and which one is
# cheaper depends only on its *selectivity* (rho = |candidates| / |universe|):
#
#   rho <= ROUTING_THRESHOLD  **pre-filter**: restrict the search to the candidate
#                             set.  The scope is pushed down as ``candidate_uids``
#                             and the index intersects it with a
#                             ``SearchParameters.sel`` selector; nothing outside the
#                             candidate set is scored.
#   rho >  ROUTING_THRESHOLD  **post-filter**: search the whole index, then discard
#                             hits that are not candidates.  This needs an
#                             over-fetch, because a survivor can rank anywhere in
#                             the global list.
#
# Why 0.3
# -------
# The crossover was measured against the conv-26 universe (1 390 units) in the
# evaluation plan, not invented as a theoretical constant.  It is named here, in
# the module that already collects "decisions made explicit", so the planner and
# the retrieval layer cannot drift apart.
#
# Why one threshold, not two (P6)
# -------------------------------
# P1-P5 had a three-regime model: PRE (rho <= 0.001) / IN (0.001 < rho < 0.3) /
# POST (rho >= 0.3).  Measured on the 70 frozen structural queries and in the
# executor's own branches, the "pre" and "in" regimes were the **same call**: one
# scoped search with ``candidate_uids`` pushed down.  The extra constant therefore
# labelled a distinction the code could not act on (its comment described a
# brute-force regime that this retrieval path never takes).  E2's ablation now
# scans this single threshold; see ``docs/routing-thresholds-ablation.md``.

ROUTING_THRESHOLD = 0.3

__all__ += ["ROUTING_THRESHOLD"]
