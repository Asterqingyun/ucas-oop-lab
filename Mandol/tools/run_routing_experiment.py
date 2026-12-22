"""E1a: retrieval quality and routing-mechanism experiment.

What this answers
-----------------
Not "is the enhanced arm's recall higher" -- that is established.  The three
questions here are:

1. how large is the quality gain of constraint-aware retrieval over the original
   system (A0 vs A1);
2. what do the two *mechanisms* -- score inside the candidate scope, versus score
   globally then filter -- each lose (A2 vs A3 vs A4);
3. does the current automatic routing pick the right mechanism, and what does the
   estimated over-fetch cost (A1 vs the forced arms; routing confusion matrix).

Design constraints honoured here
--------------------------------
* **No production routing change.**  Every forced arm composes the existing
  pieces (``Executor.run_set_phase`` + ``run_score_phase`` + the existing
  adapter).  ``Executor`` is used as-is for A1.
* **Empty candidate set still SKIPs** -- no arm calls the retriever for a query
  with no eligible unit.
* **Every declared fetch depth is executed separately.**  Prefix stability across
  depths is *measured and reported*, never assumed to save a call.  If the top-50
  is not a strict prefix of the top-100, deriving one arm from another would have
  silently changed the experiment.
* **Scoped retrieval is a real scoped call**, never "filter a global top-50" --
  that would be post-filter wearing a scoped label.
* **Every arm uses the identical query / tower / channels / rerank config**, and a
  query that fails in any arm is reported plus excluded from the paired tables via
  a common-success subset, never silently dropped from one arm only.

Run::

    python tools/run_routing_experiment.py --out DIR [--hf-offline] [--quiet] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mandol.query.metrics import (  # noqa: E402
    headroom_capture,
    ideal_recall_at_k,
    mrr as mrr_metric,
    ndcg_at_k,
    precision_at_k,
    random_recall_at_k,
    recall_at_k,
    recall_efficiency,
)
from mandol.query.operators import ScoredHit  # noqa: E402

from build_constraint_queries import (  # noqa: E402
    build_oracle,
    find_snapshot_root,
    generate,
    load_all_towers,
)
from run_evaluation import build_units, force_hf_offline, quiet_logs, tower_of_query  # noqa: E402

#: K values the report uses.  The deepest request is at least 50.
K_VALUES: Tuple[int, ...] = (1, 5, 10, 50)
TOP_K: int = 50

#: Declared post-filter fetch depths.  ``F = N`` (tower universe) is A4.
DECLARED_FETCH_DEPTHS: Tuple[int, ...] = (50, 100, 200, 500, 1000)

#: Frozen retrieval configuration for the whole round.
CHANNELS: Tuple[str, ...] = ("cosine_similarity", "bm25")
FUSION: str = "rrf"
RERANK: Optional[str] = None
PRUNE = False

BASELINE_LABEL = "P3 5592c32"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _dedup(pairs: Sequence[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """First occurrence wins.  A uid returned twice is one memory."""
    seen = set()
    out: List[Tuple[str, float]] = []
    for uid, score in pairs:
        if uid in seen:
            continue
        seen.add(uid)
        out.append((uid, float(score)))
    return out


def _to_pairs(raw: Sequence[Any]) -> List[Tuple[str, float]]:
    pairs = []
    for item in raw:
        hit = ScoredHit.from_retrieval_result(item)
        pairs.append((hit.uid, hit.score))
    return _dedup(pairs)


def _arm_row(
    qid: str,
    tower: str,
    category: str,
    arm: str,
    ranked_pairs: Sequence[Tuple[str, float]],
    gt: set,
    universe: int,
    *,
    candidate_size: int,
    requested_fetch: int,
    raw_pool_size: Optional[int],
    eligible_survivors: int,
    executed_route: str,
    routing: Dict[str, Any],
    declared_fetch: int = 0,
    fetch_clamped: bool = False,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """All metrics for one (query, arm), plus the raw facts behind them."""
    ranked = [uid for uid, _ in ranked_pairs]
    scores = [float(score) for _, score in ranked_pairs]
    returned = len(ranked)
    gt_size = len(gt)
    ideal = {k: ideal_recall_at_k(gt_size, k) for k in K_VALUES}
    floor = {k: random_recall_at_k(universe, k) for k in K_VALUES}
    recall = {k: recall_at_k(ranked, gt, k) for k in K_VALUES}
    hits_in_gt = sum(1 for uid in ranked if uid in gt)

    return {
        "qid": qid,
        "tower": tower,
        "category": category,
        "arm": arm,
        "error": error,
        "candidate_size": candidate_size,
        "requested_fetch": requested_fetch,
        # declared_fetch is the F from the design; requested_fetch is what was
        # actually asked of the retriever (min(F, N)).  Keeping both means a
        # clamped arm is visible as clamped rather than silently equal.
        "declared_fetch": declared_fetch,
        "fetch_clamped": fetch_clamped,
        "raw_pool_size": raw_pool_size,
        "eligible_survivors": eligible_survivors,
        "returned": returned,
        "gt_size": gt_size,
        "universe": universe,
        "actual_rho": (candidate_size / universe) if universe else 0.0,
        "executed_route": executed_route,
        **routing,
        "recall": {str(k): recall[k] for k in K_VALUES},
        "precision": {str(k): precision_at_k(ranked, gt, k) for k in K_VALUES},
        "ndcg": {str(k): ndcg_at_k(ranked, gt, k) for k in K_VALUES},
        "mrr": mrr_metric(ranked, gt),
        "ideal": {str(k): ideal[k] for k in K_VALUES},
        "floor": {str(k): floor[k] for k in K_VALUES},
        "efficiency": {
            str(k): recall_efficiency(recall[k], ideal[k]) for k in K_VALUES
        },
        "headroom": {
            str(k): headroom_capture(recall[k], ideal[k], floor[k]) for k in K_VALUES
        },
        # P@K uses a fixed denominator; purity uses the actual return count.
        "purity": (hits_in_gt / returned) if returned else 1.0,
        "shortfall": returned < min(TOP_K, gt_size),
        "hit_uids": ranked,
        "hit_scores": scores,
        "hits_in_gt": hits_in_gt,
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _macro(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-query macro average: every query weighs the same regardless of |GT|."""
    out: Dict[str, Any] = {"n": len(records)}
    for k in K_VALUES:
        key = str(k)
        out[f"R@{k}"] = _mean([r["recall"][key] for r in records])
        out[f"RER@{k}"] = _mean([r["efficiency"][key] for r in records])
        out[f"HC@{k}"] = _mean([r["headroom"][key] for r in records])
        out[f"nDCG@{k}"] = _mean([r["ndcg"][key] for r in records])
        out[f"P@{k}"] = _mean([r["precision"][key] for r in records])
        out[f"ideal@{k}"] = _mean([r["ideal"][key] for r in records])
    out["MRR"] = _mean([r["mrr"] for r in records])
    out["purity"] = _mean([r["purity"] for r in records])
    out["returned@50"] = _mean([r["returned"] for r in records])
    out["shortfall"] = sum(1 for r in records if r["shortfall"])
    out["raw_pool"] = _mean(
        [r["raw_pool_size"] for r in records if r["raw_pool_size"] is not None]
    )
    out["survivors"] = _mean([r["eligible_survivors"] for r in records])
    out["fetch"] = _mean([r["requested_fetch"] for r in records])
    return out


def _paired_delta(
    left: Sequence[Dict[str, Any]],
    right: Sequence[Dict[str, Any]],
    metric_path: Tuple[str, str],
    *,
    seed: int = 20260714,
    boots: int = 4000,
) -> Dict[str, Any]:
    """Paired per-query delta (left - right) with a bootstrap 95% CI.

    The interval is obtained by resampling *queries*, not by repeating timed runs:
    the question is "how much does this arm differ on this query set", not "how
    stable is the clock".
    """
    by_qid_right = {r["qid"]: r for r in right}
    deltas: List[float] = []
    improved = tied = worsened = 0
    for rec in left:
        other = by_qid_right.get(rec["qid"])
        if other is None:
            continue
        a = rec[metric_path[0]][metric_path[1]]
        b = other[metric_path[0]][metric_path[1]]
        d = a - b
        deltas.append(d)
        if d > 1e-12:
            improved += 1
        elif d < -1e-12:
            worsened += 1
        else:
            tied += 1
    if not deltas:
        return {"n": 0}
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(boots):
        means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * boots)]
    hi = means[int(0.975 * boots) - 1]
    return {
        "n": n,
        "mean_delta": _mean(deltas),
        "median_delta": statistics.median(deltas),
        "improved": improved,
        "tied": tied,
        "worsened": worsened,
        "ci95": [lo, hi],
        "excludes_zero": (lo > 0.0) or (hi < 0.0),
    }


# ---------------------------------------------------------------------------
# manifest / preflight
# ---------------------------------------------------------------------------

@dataclass
class Manifest:
    generated_at: str = ""
    baseline: str = BASELINE_LABEL
    commit: str = ""
    query_sha256: str = ""
    queries_total: int = 0
    queries_answerable: int = 0
    cross_tower: List[Dict[str, str]] = field(default_factory=list)
    per_tower: Dict[str, int] = field(default_factory=dict)
    tower_universe: Dict[str, int] = field(default_factory=dict)
    channels: List[str] = field(default_factory=list)
    fusion: str = ""
    rerank: Optional[str] = None
    prune: bool = False
    k_values: List[int] = field(default_factory=list)
    top_k: int = TOP_K
    declared_fetch_depths: List[int] = field(default_factory=list)
    resolved_fetch_depths: Dict[str, List[int]] = field(default_factory=dict)
    checks: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


# ---------------------------------------------------------------------------
# per-tower experiment
# ---------------------------------------------------------------------------

def run_tower(
    tower: str,
    directory: Path,
    rows: Sequence[Any],
    oracle: Any,
    manifest: Manifest,
    *,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run every arm for every query of one tower.

    Returns ``(arm_records, routing_records)``.
    """
    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import Executor, MemoryQuery, Planner, FilterRouting
    from mandol.query.retriever_adapter import SmartSearchRetrieverAdapter

    graph = SemanticGraph.load_graph(str(directory))
    ctx = graph.constraint_context()
    multi = graph.get_multi_retriever()
    if multi is None:
        raise RuntimeError(f"{tower}: get_multi_retriever() returned None")

    universe = ctx.total_units
    manifest.tower_universe[tower] = universe

    depths = sorted({min(universe, f) for f in DECLARED_FETCH_DEPTHS} | {universe})
    manifest.resolved_fetch_depths[tower] = depths

    arm_records: List[Dict[str, Any]] = []
    routing_records: List[Dict[str, Any]] = []
    planner = Planner(ctx)

    for row in rows:
        gt = set(row.gt_uids)
        query = MemoryQuery(
            semantic_text=row.semantic_text,
            constraints=row.constraint,
            top_k=TOP_K,
            methods=CHANNELS,
            fusion=FUSION,
            rerank=RERANK,
        )
        adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
        # The Executor MUST carry the retriever: with ``retriever=None`` the score
        # phase silently returns [] -- which would make a scoped arm look like it
        # "found nothing eligible" instead of "never ran".  A bare Executor is only
        # valid for the set phase.
        executor = Executor(ctx, adapter)

        # --- gate 1: the set phase must reproduce the frozen ground truth ------
        set_phase = executor.run_set_phase(row.constraint)
        candidates = set_phase.candidates
        cand_uids = set(ctx.uids_for_int_ids(candidates.int_ids))
        if cand_uids != gt:
            raise RuntimeError(
                f"{row.qid}: candidate set != frozen GT "
                f"({len(cand_uids)} vs {len(gt)})"
            )

        actual_rho = (len(cand_uids) / universe) if universe else 0.0
        plan = planner.plan(query)
        estimated_rho = float(getattr(plan, "estimated_selectivity", 0.0))
        estimated_route = getattr(plan.routing, "value", str(plan.routing))

        # --- A1: the production path, untouched ------------------------------
        auto = executor.run(plan)
        auto_pairs = [(hit.uid, hit.score) for hit in auto.hits]
        auto_uids = [uid for uid, _ in auto_pairs]
        measured_route = getattr(auto.routing, "value", str(auto.routing))
        routing = {
            "estimated_rho": estimated_rho,
            "estimated_route": estimated_route,
            "measured_route": measured_route,
            "routing_changed": bool(auto.routing_changed),
            "plan_over_fetch": int(getattr(plan, "over_fetch", 0) or 0),
            "set_phase_tree": bool(auto.used_tree_evaluation),
            "opaque_evaluations": int(auto.opaque_evaluations),
            "notes": list(auto.notes),
        }
        routing_records.append(
            {
                "qid": row.qid,
                "tower": tower,
                "category": row.category,
                "actual_rho": actual_rho,
                "candidate_size": len(cand_uids),
                "gt_size": len(gt),
                "universe": universe,
                **routing,
            }
        )

        # --- A0: the original system, no constraints, direct call ------------
        legacy_raw = multi.smart_search(
            row.semantic_text,
            methods=list(CHANNELS),
            top_k=TOP_K,
            fusion_method=FUSION,
            rerank_method=RERANK,
        )
        legacy_pairs = _to_pairs(legacy_raw)
        adapter_pairs_50 = _to_pairs(adapter.search(row.semantic_text, top_k=TOP_K))

        # --- prefix checks: do the deeper fetches extend the shallower ones? --
        global_at: Dict[int, List[Tuple[str, float]]] = {}
        for depth in depths:
            if depth == TOP_K:
                global_at[depth] = adapter_pairs_50
            else:
                global_at[depth] = _to_pairs(adapter.search(row.semantic_text, top_k=depth))

        if limit is None:
            _record_checks(manifest, legacy_pairs, adapter_pairs_50, global_at, tower)

        # --- A2: forced scoped retrieval ------------------------------------
        scoped_hits, _ = executor.run_score_phase(
            row.semantic_text, candidates, top_k=TOP_K
        )
        scoped_pairs = [(hit.uid, hit.score) for hit in scoped_hits]
        scoped_uids = [uid for uid, _ in scoped_pairs]
        leaked = [uid for uid in scoped_uids if uid not in cand_uids]
        if leaked:
            raise RuntimeError(
                f"{row.qid}: scoped retrieval returned {len(leaked)} uid(s) outside "
                f"the candidate scope, e.g. {leaked[:3]}"
            )

        arm_records.append(_arm_row(
            row.qid, tower, row.category, "A0_legacy", legacy_pairs,
            gt, universe,
            candidate_size=len(cand_uids), requested_fetch=TOP_K,
            raw_pool_size=len(legacy_pairs), eligible_survivors=len(legacy_pairs),
            executed_route="none(legacy)", routing=routing,
        ))
        arm_records.append(_arm_row(
            row.qid, tower, row.category, "A1_auto", auto_pairs,
            gt, universe,
            candidate_size=len(cand_uids),
            requested_fetch=int(getattr(plan, "over_fetch", 0) or TOP_K),
            # The production path returns the *surviving* hits, not the raw pool,
            # so the raw pool is not observable for A1.  Recording the survivor
            # count under raw_pool_size would claim "we fetched 6" when 50 were
            # fetched -- leave it None rather than invent it.
            raw_pool_size=None,
            eligible_survivors=len(auto.hits),
            executed_route=measured_route, routing=routing,
        ))
        arm_records.append(_arm_row(
            row.qid, tower, row.category, "A2_scoped", scoped_pairs,
            gt, universe,
            candidate_size=len(cand_uids), requested_fetch=TOP_K,
            raw_pool_size=len(scoped_hits), eligible_survivors=len(scoped_hits),
            executed_route="scoped(forced)", routing=routing,
        ))

        for declared in DECLARED_FETCH_DEPTHS:
            depth = min(universe, declared)
            pool = global_at[depth]
            survivors = [(u, s) for u, s in pool if u in cand_uids]
            top = survivors[:TOP_K]
            arm_records.append(_arm_row(
                row.qid, tower, row.category, f"A3_post_F{declared}", top,
                gt, universe,
                candidate_size=len(cand_uids), requested_fetch=depth,
                declared_fetch=declared, fetch_clamped=(depth != declared),
                raw_pool_size=len(pool), eligible_survivors=len(survivors),
                executed_route=f"post(forced,F={declared}->{depth})", routing=routing,
            ))

        pool = global_at[universe]
        survivors = [(u, s) for u, s in pool if u in cand_uids]
        arm_records.append(_arm_row(
            row.qid, tower, row.category, "A4_post_all", survivors[:TOP_K],
            gt, universe,
            candidate_size=len(cand_uids), requested_fetch=universe,
            declared_fetch=universe,
            raw_pool_size=len(pool), eligible_survivors=len(survivors),
            executed_route=f"post(forced,F={universe}=N)", routing=routing,
        ))

    return arm_records, routing_records


def _record_checks(
    manifest: Manifest,
    legacy_pairs: List[Tuple[str, float]],
    adapter_pairs: List[Tuple[str, float]],
    global_at: Dict[int, List[Tuple[str, float]]],
    tower: str,
) -> None:
    """Accumulate the pre-flight checks across queries."""
    checks = manifest.checks
    checks.setdefault("legacy_vs_adapter_same_uid_order", 0)
    checks.setdefault("legacy_vs_adapter_mismatch", [])
    checks.setdefault("prefix_violations", [])
    checks.setdefault("prefix_pairs_checked", 0)

    if [u for u, _ in legacy_pairs] == [u for u, _ in adapter_pairs]:
        checks["legacy_vs_adapter_same_uid_order"] += 1
    else:
        checks["legacy_vs_adapter_mismatch"].append(tower)

    depths = sorted(global_at)
    for i in range(len(depths) - 1):
        shallow, deep = depths[i], depths[i + 1]
        shallow_uids = [u for u, _ in global_at[shallow]]
        deep_prefix = [u for u, _ in global_at[deep][: len(shallow_uids)]]
        checks["prefix_pairs_checked"] += 1
        if shallow_uids != deep_prefix:
            first_bad = next(
                (j for j, (a, b) in enumerate(zip(shallow_uids, deep_prefix)) if a != b),
                None,
            )
            checks["prefix_violations"].append(
                {
                    "tower": tower,
                    "shallow": shallow,
                    "deep": deep,
                    "first_divergence_at": first_bad,
                }
            )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _fmt(value: Any, width: int = 8, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:>{width}.{digits}f}"
    return f"{str(value):>{width}}"


def print_table1(records: Sequence[Dict[str, Any]], arms: Sequence[str]) -> None:
    print()
    print("=" * 118)
    print("TABLE 1  overall quality (per-query macro average)")
    print("=" * 118)
    head = ("arm", "n", "R@10", "RER@10", "HC@10", "nDCG@10", "MRR", "P@10",
            "R@50", "RER@50", "HC@50", "nDCG@50", "purity", "ret@50", "short")
    print("  %-16s%4s" % (head[0], head[1])
          + "".join(f"{h:>9}" for h in head[2:]))
    for arm in arms:
        group = [r for r in records if r["arm"] == arm]
        if not group:
            continue
        m = _macro(group)
        print("  %-16s%4d" % (arm, m["n"])
              + f"{m['R@10']:>9.4f}{m['RER@10']:>9.4f}{m['HC@10']:>9.4f}"
                f"{m['nDCG@10']:>9.4f}{m['MRR']:>9.4f}{m['P@10']:>9.4f}"
                f"{m['R@50']:>9.4f}{m['RER@50']:>9.4f}{m['HC@50']:>9.4f}"
                f"{m['nDCG@50']:>9.4f}{m['purity']:>9.4f}{m['returned@50']:>9.2f}"
                f"{m['shortfall']:>6d}")


def print_table2(records: Sequence[Dict[str, Any]], universe_by_tower: Dict[str, int]) -> None:
    print()
    print("=" * 118)
    print("TABLE 2  post-filter fetch scan (forced post, one declared depth per row)")
    print("=" * 118)
    print("  %-16s%9s%9s%9s%9s%9s%9s%9s%9s%6s" % (
        "arm", "declared", "req_act", "raw_pool", "survivors", "ret@50",
        "R@50", "RER@50", "nDCG@50", "short"))
    for arm in _post_arm_order():
        group = [r for r in records if r["arm"] == arm]
        if not group:
            continue
        m = _macro(group)
        clamped = sum(1 for r in group if r.get("fetch_clamped"))
        declared = group[0]["declared_fetch"]
        print("  %-16s%9d%9.1f%9.1f%9.1f%9.2f%9.4f%9.4f%9.4f%6d%s" % (
            arm, declared, m["fetch"], m["raw_pool"], m["survivors"],
            m["returned@50"], m["R@50"], m["RER@50"], m["nDCG@50"], m["shortfall"],
            f"   ({clamped} query/queries clamped to N)" if clamped else ""))


def _post_arm_order() -> List[str]:
    return [f"A3_post_F{f}" for f in DECLARED_FETCH_DEPTHS] + ["A4_post_all"]


def print_table3(routing: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]]) -> None:
    print()
    print("=" * 118)
    print("TABLE 3  routing diagnostics: estimated vs measured")
    print("=" * 118)
    pairs = Counter((r["estimated_route"], r["measured_route"]) for r in routing)
    est_routes = sorted({r["estimated_route"] for r in routing})
    mea_routes = sorted({r["measured_route"] for r in routing})
    print("  confusion (rows = estimated, cols = measured)")
    print("  %-14s" % "estimated \\ measured" + "".join(f"{m:>14}" for m in mea_routes) + f"{'row':>7}")
    for e in est_routes:
        row = [pairs.get((e, m), 0) for m in mea_routes]
        print("  %-14s" % e + "".join(f"{v:>14d}" for v in row) + f"{sum(row):>7d}")
    print("  %-14s" % "col" + "".join(
        f"{sum(pairs.get((e, m), 0) for e in est_routes):>14d}" for m in mea_routes))
    changed = sum(1 for r in routing if r["routing_changed"])
    print()
    print(f"  routing_changed: {changed}/{len(routing)}  "
          f"(estimate/measured disagreement, NOT an execution error: P3 made the")
    print(f"  Not estimate deliberately conservative, so a nested query can be")
    print(f"  estimated post and measured in)")
    print()
    print("  quality by measured route (A1 only)")
    print("  %-14s%4s%9s%9s%9s%9s" % ("measured", "n", "R@10", "R@50", "RER@50", "ret@50"))
    a1 = [r for r in records if r["arm"] == "A1_auto"]
    for route in mea_routes:
        group = [r for r in a1 if r["measured_route"] == route]
        if not group:
            continue
        m = _macro(group)
        print("  %-14s%4d%9.4f%9.4f%9.4f%9.2f" % (
            route, m["n"], m["R@10"], m["R@50"], m["RER@50"], m["returned@50"]))


def print_table5(records: Sequence[Dict[str, Any]], arms: Sequence[str]) -> None:
    print()
    print("=" * 118)
    print("TABLE 5  stratified paired deltas (per-query macro, A1-A0 and A2-A3)")
    print("=" * 118)
    a0 = [r for r in records if r["arm"] == "A0_legacy"]
    a1 = [r for r in records if r["arm"] == "A1_auto"]
    a2 = [r for r in records if r["arm"] == "A2_scoped"]
    present = {r["arm"] for r in records}
    a3 = [r for r in records if r["arm"] == f"A3_post_F{DECLARED_FETCH_DEPTHS[0]}"]

    for strat in ("category", "tower", "gt_bin"):
        print()
        print(f"  by {strat}")
        print("  %-18s%4s%12s%12s%12s   %s" % (
            strat, "n", "A1-A0 R@50", "A2-A3 R@50", "A2-A3 RER@50", "A1-A0 CI95"))
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in a1:
            key = rec[strat] if strat != "gt_bin" else _gt_bin(rec["gt_size"])
            buckets[key].append(rec)
        for key in sorted(buckets):
            d10 = _paired_delta(buckets[key], a0, ("recall", "50"))
            sub2 = [r for r in a2 if (r[strat] if strat != "gt_bin" else _gt_bin(r["gt_size"])) == key]
            sub3 = [r for r in a3 if (r[strat] if strat != "gt_bin" else _gt_bin(r["gt_size"])) == key]
            d23 = _paired_delta(sub2, sub3, ("recall", "50"))
            d23e = _paired_delta(sub2, sub3, ("efficiency", "50"))
            ci = d10.get("ci95", [0, 0])
            print("  %-18s%4d%12.4f%12.4f%12.4f   [%+.4f, %+.4f]" % (
                str(key)[:18], len(buckets[key]),
                d10.get("mean_delta", 0.0), d23.get("mean_delta", 0.0),
                d23e.get("mean_delta", 0.0), ci[0], ci[1]))

    print()
    print("  paired deltas overall (bootstrap 95% CI over queries)")
    print("  %-22s%6s%11s%11s%9s%9s%9s" % (
        "pair / metric", "n", "mean", "median", "improved", "tied", "worsened"))
    for label, left, right, path in (
        ("A1-A0 R@50", a1, a0, ("recall", "50")),
        ("A1-A0 RER@50", a1, a0, ("efficiency", "50")),
        ("A2-A3 R@50", a2, a3, ("recall", "50")),
        ("A2-A3 RER@50", a2, a3, ("efficiency", "50")),
    ):
        d = _paired_delta(left, right, path)
        if not d.get("n"):
            continue
        ci = d["ci95"]
        print("  %-22s%6d%11.4f%11.4f%9d%9d%9d   [%+.4f, %+.4f]%s" % (
            label, d["n"], d["mean_delta"], d["median_delta"],
            d["improved"], d["tied"], d["worsened"], ci[0], ci[1],
            "  CI excludes 0" if d["excludes_zero"] else ""))


def _gt_bin(size: int) -> str:
    if size <= 10:
        return "|GT|<=10"
    if size <= 50:
        return "10<|GT|<=50"
    return "|GT|>50"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--out", required=True)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N queries per tower (smoke test)")
    args = parser.parse_args()

    if args.hf_offline:
        force_hf_offline()
    if args.quiet:
        quiet_logs()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = find_snapshot_root(args.data_root)
    towers = load_all_towers(root, sample_id=args.sample)
    oracle = build_oracle(towers)
    rows = [r for r in generate(oracle, towers) if r.gt_uids]

    manifest = Manifest(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        query_sha256=_sha256(REPO_ROOT / "data" / "constraint_queries_conv26.jsonl"),
        queries_total=len(rows),
        channels=list(CHANNELS),
        fusion=FUSION,
        rerank=RERANK,
        prune=PRUNE,
        k_values=list(K_VALUES),
        top_k=TOP_K,
        declared_fetch_depths=list(DECLARED_FETCH_DEPTHS),
    )
    import subprocess

    try:
        manifest.commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        manifest.commit = "unknown"

    # --- preflight: tower assignment, cross-tower listing ------------------
    by_tower: Dict[str, List[Any]] = defaultdict(list)
    for row in rows:
        tower = tower_of_query(oracle, row)
        if tower is None:
            manifest.cross_tower.append(
                {"qid": row.qid, "reason": "ground truth spans multiple towers"}
            )
        else:
            by_tower[tower].append(row)
    manifest.per_tower = {t: len(v) for t, v in sorted(by_tower.items())}
    manifest.queries_answerable = sum(len(v) for v in by_tower.values())

    print("=" * 118)
    print("E1a  retrieval quality and routing-mechanism experiment")
    print("=" * 118)
    print(f"  baseline commit     : {manifest.commit}  ({BASELINE_LABEL})")
    print(f"  query set sha256    : {manifest.query_sha256}")
    print(f"  queries             : {manifest.queries_total} total, "
          f"{manifest.queries_answerable} answerable in a single tower")
    for tower, count in manifest.per_tower.items():
        print(f"    {tower:22s} {count:2d} queries")
    print(f"  cross-tower (excluded) : {len(manifest.cross_tower)}")
    for entry in manifest.cross_tower:
        print(f"    {entry['qid']:16s} {entry['reason']}")
    print(f"  channels            : {list(CHANNELS)}   fusion={FUSION}  "
          f"rerank={RERANK}  prune={PRUNE}")

    all_records: List[Dict[str, Any]] = []
    all_routing: List[Dict[str, Any]] = []
    failures: List[str] = []

    for tower, group in sorted(by_tower.items()):
        directory = root / tower / args.sample
        selected = group[: args.limit] if args.limit else group
        print(f"\n--- {tower}  ({len(selected)} queries)")
        try:
            recs, routing = run_tower(
                tower, directory, selected, oracle, manifest, limit=args.limit
            )
        except Exception as exc:  # noqa: BLE001 - one tower must not abort the run
            print(f"  FAIL {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failures.append(f"{tower}: {type(exc).__name__}: {exc}")
            continue
        all_records.extend(recs)
        all_routing.extend(routing)
        print(f"  universe={manifest.tower_universe[tower]}  "
              f"depths={manifest.resolved_fetch_depths[tower]}  "
              f"records={len(recs)}")

    if not all_records:
        print("\n  no records produced; aborting")
        manifest.errors = failures
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    # --- common-success subset -------------------------------------------
    per_qid_arms: Dict[str, set] = defaultdict(set)
    for rec in all_records:
        if rec.get("error") is None:
            per_qid_arms[rec["qid"]].add(rec["arm"])
    all_arms = {rec["arm"] for rec in all_records}
    complete_qids = {q for q, arms in per_qid_arms.items() if arms == all_arms}
    manifest.checks["arms"] = sorted(all_arms)
    manifest.checks["queries_complete"] = len(complete_qids)
    manifest.checks["queries_incomplete"] = sorted(
        q for q in per_qid_arms if q not in complete_qids
    )
    manifest.errors = failures

    records = [r for r in all_records if r["qid"] in complete_qids]
    print(f"\n  common-success subset: {len(complete_qids)}/{len(per_qid_arms)} queries "
          f"have all {len(all_arms)} arms")
    if manifest.checks["queries_incomplete"]:
        print(f"  incomplete: {manifest.checks['queries_incomplete']}")

    # --- diagnostic: an enhanced arm returning nothing despite eligibility ----
    # Not a failure (a scoped search can legitimately find no eligible unit in its
    # fetched depth), but a count worth printing: a *systemic* zero means a wiring
    # problem, not a retrieval result.
    zero_by_arm = Counter()
    for rec in records:
        if rec["arm"].startswith("A0_"):
            continue
        if rec["candidate_size"] > 0 and rec["returned"] == 0:
            zero_by_arm[rec["arm"]] += 1
    manifest.checks["zero_return_counts"] = dict(zero_by_arm)
    if zero_by_arm:
        print(f"  NOTE enhanced arms returning 0 hits despite eligible units: "
              f"{dict(zero_by_arm)}")

    # --- correctness gate: no enhanced arm may return an ineligible unit ---
    leaks = [
        r for r in records
        if not r["arm"].startswith("A0_") and r["purity"] < 1.0
    ]
    manifest.checks["enhanced_arms_purity_violations"] = len(leaks)
    if leaks:
        print(f"  FAIL {len(leaks)} enhanced arm record(s) returned an ineligible unit")
        for rec in leaks[:5]:
            print(f"    {rec['qid']} {rec['arm']} purity={rec['purity']:.4f}")

    # --- tables -----------------------------------------------------------
    arms_order = ["A0_legacy", "A1_auto", "A2_scoped"] + _post_arm_order()
    arms_order = [a for a in arms_order if a in {r["arm"] for r in records}]
    print_table1(records, arms_order)
    print_table2(records, manifest.tower_universe)
    print_table3(all_routing, records)
    print_table5(records, arms_order)

    # --- persistence ------------------------------------------------------
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for rec in all_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "routing.jsonl").open("w", encoding="utf-8") as handle:
        for rec in all_routing:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "manifest": manifest.as_dict(),
        "table1": {
            arm: _macro([r for r in records if r["arm"] == arm]) for arm in arms_order
        },
        "table2": {
            arm: _macro([r for r in records if r["arm"] == arm])
            for arm in arms_order if arm.startswith(("A3_post", "A4_post"))
        },
        "paired": {
            "A1_minus_A0_R@50": _paired_delta(
                [r for r in records if r["arm"] == "A1_auto"],
                [r for r in records if r["arm"] == "A0_legacy"],
                ("recall", "50"),
            ),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  wrote {out_dir}/records.jsonl, routing.jsonl, summary.json, manifest.json")

    if failures or leaks or not complete_qids:
        print("\n  VERDICT INCOMPLETE")
        return 1
    print("\n  VERDICT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
