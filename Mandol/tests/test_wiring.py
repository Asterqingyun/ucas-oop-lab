"""Tests for the P6 wiring adapters.

These are the two seams between the query layer and the maintained retrieval
stack, and both are testable with fakes -- which is the reason they exist as
separate objects instead of being inlined into ``SemanticGraph``.

Standalone runner::

    python tests/test_wiring.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.query import (  # noqa: E402
    PruneAdapter,
    SmartSearchRetrieverAdapter,
    default_uid_of,
)
from mandol.query.operators import ScoredHit  # noqa: E402


# ---------------------------------------------------------------------------
# scoring seam
# ---------------------------------------------------------------------------

class FakeMultiRetriever:
    """Mimics ``MultiRetriever.smart_search``: returns ``(unit, score)`` tuples."""

    def __init__(self):
        self.calls = []

    def smart_search(self, query, methods=None, top_k=10, fusion_method="rrf",
                     rerank_method=None, weights=None, **kwargs):
        self.calls.append({
            "query": query,
            "methods": methods,
            "top_k": top_k,
            "fusion": fusion_method,
            "rerank": rerank_method,
            "weights": weights,
            "candidate_uids": kwargs.get("candidate_uids"),
        })
        pool = kwargs.get("candidate_uids") or ["a", "b", "c"]

        class U:
            def __init__(self, uid):
                self.uid = uid

        return [(U(u), 1.0 / (1 + i)) for i, u in enumerate(pool[:top_k])]


class FakeQuery:
    methods = ("cosine", "bm25")
    fusion = "weighted"
    rerank = "baai"


def test_adapter_forwards_query_scoring_settings():
    multi = FakeMultiRetriever()
    adapter = SmartSearchRetrieverAdapter.for_query(multi, FakeQuery())
    adapter.search("hello", top_k=3)
    call = multi.calls[0]
    assert call["query"] == "hello"
    assert call["top_k"] == 3
    assert call["methods"] == ["cosine", "bm25"]
    assert call["fusion"] == "weighted"
    assert call["rerank"] == "baai"


def test_adapter_forwards_candidate_uids():
    multi = FakeMultiRetriever()
    adapter = SmartSearchRetrieverAdapter(multi)
    adapter.search("q", top_k=5, candidate_uids=["b"])
    assert multi.calls[0]["candidate_uids"] == ["b"]


def test_adapter_omits_candidate_uids_when_there_is_no_scope():
    multi = FakeMultiRetriever()
    SmartSearchRetrieverAdapter(multi).search("q")
    assert multi.calls[0]["candidate_uids"] is None


def test_empty_scope_short_circuits_instead_of_being_dropped():
    """A falsy list means "no filter" to the backends, so it must not be forwarded.

    An empty eligible set is a real answer ("nothing is eligible").  Passing ``[]``
    through would be read as "no restriction" and silently return everything --
    exactly the kind of inversion that makes a filter look like it works.
    """
    multi = FakeMultiRetriever()
    adapter = SmartSearchRetrieverAdapter(multi)
    assert adapter.search("q", candidate_uids=[]) == []
    assert multi.calls == []          # backend never consulted


def test_smart_search_tuples_normalise_into_scored_hits():
    """``smart_search`` returns tuples; ``RetrievalResult`` objects are the other shape."""
    multi = FakeMultiRetriever()
    raw = SmartSearchRetrieverAdapter(multi).search("q", top_k=2)
    hits = [ScoredHit.from_retrieval_result(r) for r in raw]
    assert [h.uid for h in hits] == ["a", "b"]
    assert hits[0].score > hits[1].score
    assert hits[0].method is None

    class Result:
        class unit:
            uid = "z"
        score = 0.5
        method = "cosine"

    obj = ScoredHit.from_retrieval_result(Result())
    assert (obj.uid, obj.score, obj.method) == ("z", 0.5, "cosine")


# ---------------------------------------------------------------------------
# pruning seam
# ---------------------------------------------------------------------------

class Chunk:
    """Prune candidate stand-in that wraps a unit, like the real one does."""

    def __init__(self, uid, tokens=10):
        self.unit = type("U", (), {"uid": uid})()
        self.tokens = tokens


def test_prune_adapter_filters_the_input_pool():
    """Filtering the input is what keeps MMR/diversity choices inside the set."""
    seen_pool = []

    def prune_fn(pool):
        seen_pool.append(len(pool))
        return pool                 # keep everything offered

    adapter = PruneAdapter(
        prune_fn=prune_fn,
        eligible_uids=frozenset({"a", "c"}),
    )
    outcome = adapter.prune([Chunk("a"), Chunk("b"), Chunk("c")])
    assert seen_pool == [2]                 # the pruner never saw 'b'
    assert [c.unit.uid for c in outcome.selected] == ["a", "c"]
    assert outcome.dropped_ineligible == 1
    assert outcome.leaked == 0
    assert outcome.eligibility_respected is True


def test_prune_adapter_counts_a_leak_and_can_enforce():
    def leaky_prune(pool):
        return [Chunk("b")]                 # returns something never offered

    outcome = PruneAdapter(
        prune_fn=leaky_prune, eligible_uids=frozenset({"a"}), enforce=True
    ).prune([Chunk("a"), Chunk("b")])
    assert outcome.leaked == 1
    assert outcome.selected == []
    assert outcome.eligibility_respected is False

    lenient = PruneAdapter(
        prune_fn=leaky_prune, eligible_uids=frozenset({"a"}), enforce=False
    ).prune([Chunk("a"), Chunk("b")])
    assert lenient.leaked == 1
    assert [c.unit.uid for c in lenient.selected] == ["b"]
    assert lenient.eligibility_respected is False


def test_prune_adapter_without_eligibility_is_a_pass_through():
    def prune_fn(pool):
        return pool[:2]

    outcome = PruneAdapter(prune_fn=prune_fn).prune([Chunk("a"), Chunk("b"), Chunk("c")])
    assert len(outcome.selected) == 2
    assert outcome.dropped_ineligible == 0
    assert outcome.leaked == 0


def test_prune_outcome_is_reportable():
    outcome = PruneAdapter(
        prune_fn=lambda pool: pool, eligible_uids=frozenset({"a"})
    ).prune([Chunk("a"), Chunk("z")])
    info = outcome.as_dict()
    assert info == {
        "selected": 1,
        "pool_before": 2,
        "pool_after_eligibility": 1,
        "dropped_ineligible": 1,
        "leaked": 0,
    }


def test_unresolvable_candidate_is_not_treated_as_eligible():
    """Guessing an identity would let an unknown object slip through the filter."""

    class Anonymous:
        pass

    assert default_uid_of(Anonymous()) is None
    outcome = PruneAdapter(
        prune_fn=lambda pool: pool, eligible_uids=frozenset({"a"})
    ).prune([Chunk("a"), Anonymous()])
    assert len(outcome.selected) == 1
    assert outcome.dropped_ineligible == 1


def test_default_uid_of_reads_wrapped_shapes():
    assert default_uid_of(Chunk("x")) == "x"

    class Direct:
        uid = "direct"

    class WithChunk:
        chunk = type("C", (), {"chunk_id": "via-chunk"})()

    assert default_uid_of(Direct()) == "direct"
    assert default_uid_of(WithChunk()) == "via-chunk"


# ---------------------------------------------------------------------------
# standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
