"""Retrieval metrics for set-valued ground truth.

The ground truth in this project is a **set**, not a ranking
-----------------------------------------------------------
Each conditional query's ground truth is "every memory that satisfies the
condition" -- e.g. all 114 units whose ``entity_type`` is ``OBJECT``.  There is no
"most relevant one" inside that set.  That changes which metric carries the
argument:

* ``Recall@K`` is **primary**: it asks how much of the eligible set was returned,
  and reaching 1.0 requires ``K >= |Rel|``. A system that cannot express the
  condition tops out at ``min(K, |Rel|) / |Rel|`` -- which is the whole point of
  the enhancement.
* ``nDCG@K`` is **secondary**: with binary relevance and a set-valued answer, the
  ideal ordering is "all relevant items first", so nDCG only measures *whether
  the relevant items were front-loaded*. It is the only order-sensitive metric
  here, which is why it is reported separately rather than folded in.
* ``P@K`` is reported because it exposes the opposite failure: a system that
  returns K junk items scores 0 on recall but looks harmless if you only read
  precision at small K.

Definitions (binary relevance)
------------------------------
``Recall@K = |top-K ∩ Rel| / |Rel|``
``P@K      = |top-K ∩ Rel| / K``
``DCG@K    = sum_{i=1..K} rel_i / log2(i + 1)``
``IDCG@K   = sum_{i=1..min(K,|Rel|)} 1 / log2(i + 1)``
``nDCG@K   = DCG@K / IDCG@K``
``MRR      = 1 / rank(first relevant)``, or 0 when nothing relevant is returned.

Degenerate ground truth
-----------------------
An empty ``Rel`` means "the condition matches nothing".  Such queries are excluded
upstream (the query set marks them ``degenerate``), and the metric functions here
return ``1.0`` for them -- vacuously nothing was missed.  Returning 0.0 instead
would silently punish a system for a query that has no right answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Aggregate",
    "QueryScore",
    "aggregate",
    "dcg_at_k",
    "headroom_capture",
    "ideal_recall_at_k",
    "idcg_at_k",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "random_recall_at_k",
    "recall_at_k",
    "recall_ceiling_without_filtering",
    "recall_efficiency",
]

DEFAULT_K_VALUES: Tuple[int, ...] = (1, 5, 10, 50)


def _as_list(items: Optional[Iterable[Any]]) -> List[Any]:
    return [] if items is None else list(items)


def _overlap(ranked: Sequence[str], relevant: set, k: int) -> int:
    """Count *distinct* relevant uids within the top ``k``.

    Duplicates are collapsed deliberately: a uid returned twice is one memory, so
    repeating results must not inflate recall or precision.  The same reasoning
    makes ``CandidateSet`` a set rather than a list.
    """
    if k <= 0:
        return 0
    seen = set()
    for uid in ranked[:k]:
        if uid in relevant:
            seen.add(uid)
    return len(seen)


# ---------------------------------------------------------------------------
# single metrics
# ---------------------------------------------------------------------------

def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the eligible set that appears in the top ``k``."""
    rel = set(relevant)
    if not rel:
        return 1.0
    return _overlap(ranked, rel, k) / len(rel)


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the top ``k`` that is eligible.

    The denominator is ``k`` even when fewer results were returned: a system that
    returns 3 items for ``k=10`` has not filled 10 slots, and padding the
    denominator would reward returning less.
    """
    if k <= 0:
        return 0.0
    rel = set(relevant)
    if not rel:
        return 1.0
    return _overlap(ranked, rel, k) / k


def dcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if k <= 0:
        return 0.0
    total = 0.0
    counted: set = set()
    for position, uid in enumerate(ranked[:k], start=1):
        if uid in rel and uid not in counted:
            counted.add(uid)
            total += 1.0 / math.log2(position + 1)
    return total


def idcg_at_k(relevant_size: int, k: int) -> float:
    """Best possible DCG: the ``min(k, |Rel|)`` relevant items packed at the top."""
    if k <= 0:
        return 0.0
    ideal = min(k, max(0, int(relevant_size)))
    return sum(1.0 / math.log2(position + 1) for position in range(1, ideal + 1))


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Order-sensitive: were the eligible items front-loaded?"""
    rel = set(relevant)
    if not rel:
        return 1.0
    ideal = idcg_at_k(len(rel), k)
    if ideal <= 0.0:
        return 1.0
    return dcg_at_k(ranked, rel, k) / ideal


def mrr(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first eligible hit; 0 when nothing matched."""
    rel = set(relevant)
    if not rel:
        return 1.0
    for position, uid in enumerate(ranked, start=1):
        if uid in rel:
            return 1.0 / position
    return 0.0


# ---------------------------------------------------------------------------
# the ceiling that motivates the whole enhancement
# ---------------------------------------------------------------------------

def recall_ceiling_without_filtering(gt_size: int, universe_size: int, k: int) -> float:
    """Best possible ``Recall@K`` for a system that cannot express the condition.

    A purely semantic retriever ranks *all* units by similarity to the query text
    and returns the top ``k``.  It has no way to know that "every unit whose
    ``entity_type`` is OBJECT" is the target, so the most it can ever get right is
    ``min(k, |Rel|)`` of the ``|Rel|`` eligible units::

        best Recall@K = min(k, |Rel|) / |Rel|

    This is an upper bound, not an estimate of what such a system will actually
    achieve (a random ranking gets ``k / N``).  Reporting the bound is what makes
    the gap structural rather than a matter of tuning: for ``|Rel| = 114`` and
    ``k = 10`` no amount of embedding quality can exceed 8.8 %.
    """
    if gt_size <= 0:
        return 1.0
    return min(max(0, int(k)), int(gt_size)) / float(gt_size)


# ---------------------------------------------------------------------------
# ideal / floor / the ratios between them
# ---------------------------------------------------------------------------

def ideal_recall_at_k(gt_size: int, k: int) -> float:
    """The **best possible** ``Recall@K``: ``min(k, |Rel|) / |Rel|``.

    This is not an estimate of what a good system achieves -- it is the hard
    ceiling imposed by ``K`` alone.  Reporting it next to the measured recall turns
    "0.3835" from a bare number into a fraction of what was available to win.
    """
    return recall_ceiling_without_filtering(gt_size, 0, k)


def random_recall_at_k(universe_size: int, k: int) -> float:
    """Expected ``Recall@K`` for a uniform random ranking over ``N`` units.

    ``E[|top-k ∩ Rel|] = k * |Rel| / N``, so ``E[Recall@K] = k / N`` -- notably
    independent of ``|Rel|``.  This is the floor any real retriever must clear.
    """
    if universe_size <= 0:
        return 0.0
    return min(1.0, max(0, int(k)) / float(universe_size))


def recall_efficiency(recall: float, ideal: float) -> float:
    """``recall / ideal`` in ``[0, 1]`` -- 召回实现率.

    ``1.0`` means the K-slot ceiling was fully realised; ``0.23`` means the system
    captured 23 % of what was reachable.  Normalises away both ``|GT|`` and ``K``,
    so queries of very different sizes become comparable.
    """
    if ideal <= 0.0:
        return 1.0
    return max(0.0, min(1.0, float(recall) / float(ideal)))


def headroom_capture(recall: float, ideal: float, floor: float) -> float:
    """``(recall - floor) / (ideal - floor)`` -- how much of the *winnable* gap.

    ``recall_efficiency`` divides by the ideal, which silently credits a system for
    the ``k/N`` it would have got by chance.  This variant measures only the part
    that was actually up for grabs between chance and the ceiling.
    """
    span = float(ideal) - float(floor)
    if span <= 0.0:
        return 1.0 if recall >= ideal else 0.0
    return max(0.0, min(1.0, (float(recall) - float(floor)) / span))


# ---------------------------------------------------------------------------
# per-query record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueryScore:
    """Metrics for one query at one ``k`` (or across all reported ``k``)."""

    qid: str
    category: str
    selectivity: float
    gt_size: int
    returned: int
    ks: Tuple[int, ...] = DEFAULT_K_VALUES
    recall: Dict[int, float] = field(default_factory=dict)
    precision: Dict[int, float] = field(default_factory=dict)
    ndcg: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ceiling: Dict[int, float] = field(default_factory=dict)
    #: ``recall / ceiling`` per k -- fraction of the reachable maximum that was won.
    efficiency: Dict[int, float] = field(default_factory=dict)
    #: ``(recall - floor) / (ceiling - floor)`` per k -- the same, ignoring luck.
    headroom: Dict[int, float] = field(default_factory=dict)
    #: ``k / N`` per k -- what a uniform random ranking would expect.
    floor: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        qid: str,
        category: str,
        ranked_uids: Sequence[str],
        gt_uids: Iterable[str],
        *,
        selectivity: float = 0.0,
        universe_size: int = 0,
        ks: Sequence[int] = DEFAULT_K_VALUES,
    ) -> "QueryScore":
        rel = set(gt_uids)
        ranked = [str(u) for u in ranked_uids]
        recall = {k: recall_at_k(ranked, rel, k) for k in ks}
        ceiling = {
            k: recall_ceiling_without_filtering(len(rel), universe_size, k)
            for k in ks
        }
        floor = {k: random_recall_at_k(universe_size, k) for k in ks}
        return cls(
            qid=qid,
            category=category,
            selectivity=float(selectivity),
            gt_size=len(rel),
            returned=len(ranked),
            ks=tuple(ks),
            recall=recall,
            precision={k: precision_at_k(ranked, rel, k) for k in ks},
            ndcg={k: ndcg_at_k(ranked, rel, k) for k in ks},
            mrr=mrr(ranked, rel),
            ceiling=ceiling,
            efficiency={k: recall_efficiency(recall[k], ceiling[k]) for k in ks},
            headroom={
                k: headroom_capture(recall[k], ceiling[k], floor[k]) for k in ks
            },
            floor=floor,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "category": self.category,
            "selectivity": round(self.selectivity, 6),
            "gt_size": self.gt_size,
            "returned": self.returned,
            "recall": {str(k): round(v, 6) for k, v in self.recall.items()},
            "precision": {str(k): round(v, 6) for k, v in self.precision.items()},
            "ndcg": {str(k): round(v, 6) for k, v in self.ndcg.items()},
            "mrr": round(self.mrr, 6),
            "ceiling": {str(k): round(v, 6) for k, v in self.ceiling.items()},
            "efficiency": {str(k): round(v, 6) for k, v in self.efficiency.items()},
            "headroom": {str(k): round(v, 6) for k, v in self.headroom.items()},
            "floor": {str(k): round(v, 6) for k, v in self.floor.items()},
        }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Aggregate:
    """Mean metrics over a group of queries."""

    name: str
    count: int
    recall: Dict[int, float] = field(default_factory=dict)
    precision: Dict[int, float] = field(default_factory=dict)
    ndcg: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ceiling: Dict[int, float] = field(default_factory=dict)
    efficiency: Dict[int, float] = field(default_factory=dict)
    headroom: Dict[int, float] = field(default_factory=dict)
    floor: Dict[int, float] = field(default_factory=dict)
    mean_selectivity: float = 0.0

    def as_row(self, ks: Sequence[int]) -> Dict[str, Any]:
        row: Dict[str, Any] = {"group": self.name, "n": self.count}
        for k in ks:
            row[f"R@{k}"] = round(self.recall.get(k, 0.0), 4)
        for k in ks:
            row[f"nDCG@{k}"] = round(self.ndcg.get(k, 0.0), 4)
        row["MRR"] = round(self.mrr, 4)
        row["rho"] = round(self.mean_selectivity, 4)
        return row

    def efficiency_row(self, ks: Sequence[int]) -> Dict[str, Any]:
        """``ideal / measured / efficiency / headroom`` per k -- the ratio view.

        Kept separate from :meth:`as_row` because mixing ten recall columns with
        four ratio columns makes both unreadable.
        """
        row: Dict[str, Any] = {"group": self.name, "n": self.count}
        for k in ks:
            row[f"ideal@{k}"] = round(self.ceiling.get(k, 0.0), 4)
            row[f"R@{k}"] = round(self.recall.get(k, 0.0), 4)
            row[f"RER@{k}"] = round(self.efficiency.get(k, 0.0), 4)
            row[f"HC@{k}"] = round(self.headroom.get(k, 0.0), 4)
        return row


def aggregate(name: str, scores: Sequence[QueryScore]) -> Aggregate:
    """Mean every metric over ``scores``."""
    if not scores:
        return Aggregate(name=name, count=0)
    ks = scores[0].ks

    def _mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return Aggregate(
        name=name,
        count=len(scores),
        recall={k: _mean([s.recall.get(k, 0.0) for s in scores]) for k in ks},
        precision={k: _mean([s.precision.get(k, 0.0) for s in scores]) for k in ks},
        ndcg={k: _mean([s.ndcg.get(k, 0.0) for s in scores]) for k in ks},
        mrr=_mean([s.mrr for s in scores]),
        ceiling={k: _mean([s.ceiling.get(k, 0.0) for s in scores]) for k in ks},
        efficiency={k: _mean([s.efficiency.get(k, 0.0) for s in scores]) for k in ks},
        headroom={k: _mean([s.headroom.get(k, 0.0) for s in scores]) for k in ks},
        floor={k: _mean([s.floor.get(k, 0.0) for s in scores]) for k in ks},
        mean_selectivity=_mean([s.selectivity for s in scores]),
    )
