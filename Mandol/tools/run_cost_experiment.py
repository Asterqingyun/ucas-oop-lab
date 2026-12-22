"""E2: quality-cost frontier for routing and post-filter fetch strategies.

The question is not "which arm is fastest" but:

    **At comparable quality, which routing + fetch strategy is cheapest?**

What is measured
----------------
**Latency**, per (query, arm, round):

* ``set_phase_ms``   -- collection-phase evaluation
* ``scope_build_ms`` -- building the ``candidate_uids`` list for a scoped search
  (accounting only: in production this happens *inside* the score phase)
* ``score_phase_ms`` -- wall time of the retrieval call (adapter before -> after)
* ``post_filter_ms`` -- filtering the global pool down to the eligible set
* ``e2e_ms``         -- whole arm, model load excluded

**Observable work**, per (query, arm, round): candidate size, requested fetch, the
``candidate_uids`` count handed to the scoped search, per-channel returned counts,
the fused pool size, post-filter before/after, final returned.

Honest limits, stated up front
------------------------------
* The dense/cosine channel is **not** routed through ``MultiRetriever.retrievers``,
  so it cannot be observed from outside without touching production code.  Only
  BM25 (and SPLADE, which this configuration does not use) is probed.  Everything
  else is folded into the adapter wall time -- **no estimates are invented to fill
  the gap**.
* Channels may run in parallel (``ParallelRetrievalConfig.enable_parallel`` is
  ``True`` by default, though dynamic-inverted-index backends are downgraded to
  sequential), so per-channel inside-times can overlap.  Their sum is reported as
  an upper bound, never as the phase duration.
* ``requested_fetch`` is a *request*.  The retriever internally searches
  ``search_top_k = max(top_k * 3, 50)`` per channel, which is recorded as
  ``per_channel_search_depth`` (exact, derived from the code) so "requested depth"
  and "actually scored" are never conflated.

Timing method
-------------
Model/index load excluded (reported separately); warmup rounds discarded; every arm
executes for real (nothing derived from a cache); arms interleaved with a per-round
rotation; per-query median over rounds, then macro over queries; p50/p95 reported;
raw per-round records kept.

Run::

    python tools/run_cost_experiment.py --out DIR [--rounds 3] [--quiet] [--hf-offline]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import (  # noqa: E402
    build_oracle,
    find_snapshot_root,
    generate,
    load_all_towers,
)
from run_evaluation import build_units, force_hf_offline, quiet_logs, tower_of_query  # noqa: E402
from run_routing_experiment import (  # noqa: E402
    CHANNELS,
    FUSION,
    K_VALUES,
    RERANK,
    TOP_K,
    _arm_row,
    _macro,
    _paired_delta,
    _to_pairs,
)

from mandol.query.policies import ROUTING_THRESHOLD  # noqa: E402

#: ``_execute_base_retrieval`` searches this deep per channel, not ``top_k``.
def per_channel_depth(requested: int) -> int:
    return max(requested * 3, 50)


FLOOR_CANDIDATES: Tuple[int, ...] = (200, 500)
POST_SCAN_DEPTHS: Tuple[int, ...] = (50, 100, 200, 500, 1000)


# ---------------------------------------------------------------------------
# per-channel probe (observation only -- results are passed through untouched)
# ---------------------------------------------------------------------------

class _ProxiedRetriever:
    def __init__(self, inner: Any, label: str, sink: Dict[str, Any]) -> None:
        self._inner = inner
        self._label = label
        self._sink = sink

    def search(self, query: Any, top_k: int = 10, **kwargs: Any) -> Any:
        started = time.perf_counter()
        out = self._inner.search(query, top_k=top_k, **kwargs)
        elapsed = (time.perf_counter() - started) * 1000.0
        slot = self._sink.setdefault(self._label, {"ms": 0.0, "returned": 0, "calls": 0})
        slot["ms"] += elapsed
        try:
            slot["returned"] += len(out)
        except TypeError:  # pragma: no cover - defensive
            pass
        slot["calls"] += 1
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ChannelProbe:
    """Temporarily wrap ``multi.retrievers`` to observe per-channel counts/time."""

    def __init__(self, multi: Any) -> None:
        self.multi = multi
        self.stats: Dict[str, Any] = {}
        self._orig: Dict[Any, Any] = {}

    def __enter__(self) -> "ChannelProbe":
        try:
            for method, retriever in list(self.multi.retrievers.items()):
                self._orig[method] = retriever
                self.multi.retrievers[method] = _ProxiedRetriever(
                    retriever, method.value, self.stats
                )
        except Exception:  # pragma: no cover - defensive
            self.restore()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        self.restore()

    def restore(self) -> None:
        for method, retriever in self._orig.items():
            self.multi.retrievers[method] = retriever
        self._orig.clear()

    @property
    def channels(self) -> Dict[str, Any]:
        return dict(self.stats)


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    name: str
    kind: str          # legacy | auto | scoped | auto_post | auto_narrow | post
    detail: Any = None


def build_arms() -> List[Arm]:
    arms = [
        Arm("A0_legacy", "legacy"),
        Arm("A1_auto", "auto"),
        Arm("A2_scoped", "scoped"),
        Arm("A1b_measured_fetch", "auto_post", "measured"),
        Arm("A1d_narrow_gapfix", "auto_narrow"),
    ]
    for floor in FLOOR_CANDIDATES:
        arms.append(Arm(f"A1c_floor{floor}", "auto_post", ("floor", floor)))
    for depth in POST_SCAN_DEPTHS:
        arms.append(Arm(f"A3_post_F{depth}", "post", depth))
    return arms


# ---------------------------------------------------------------------------
# one arm execution
# ---------------------------------------------------------------------------

@dataclass
class ArmRun:
    pairs: List[Tuple[str, float]] = field(default_factory=list)
    final_uids: List[Tuple[str, float]] = field(default_factory=list)
    cost: Dict[str, Any] = field(default_factory=dict)
    facts: Dict[str, Any] = field(default_factory=dict)


def _run_arm(
    arm: Arm,
    row: Any,
    ctx: Any,
    multi: Any,
    planner: Any,
    executor_factory: Any,
    adapter: Any,
    plan: Any,
) -> ArmRun:
    universe = ctx.total_units
    out = ArmRun()

    if arm.kind == "legacy":
        started = time.perf_counter()
        with ChannelProbe(multi) as probe:
            raw = multi.smart_search(
                row.semantic_text, methods=list(CHANNELS), top_k=TOP_K,
                fusion_method=FUSION, rerank_method=RERANK,
            )
        elapsed = (time.perf_counter() - started) * 1000.0
        out.pairs = _to_pairs(raw)
        out.cost = {
            "set_phase_ms": 0.0, "scope_build_ms": 0.0,
            "score_phase_ms": elapsed, "post_filter_ms": 0.0,
            "e2e_ms": elapsed, "channels": probe.channels,
        }
        out.facts = {
            "candidate_size": None, "requested_fetch": TOP_K,
            "per_channel_search_depth": per_channel_depth(TOP_K),
            "raw_pool_size": len(out.pairs), "eligible_survivors": len(out.pairs),
            "scoped_candidate_uids": 0, "returned": len(out.pairs),
        }
        return out

    if arm.kind == "auto":
        started = time.perf_counter()
        with ChannelProbe(multi) as probe:
            result = executor_factory().run(plan)
        elapsed = (time.perf_counter() - started) * 1000.0
        set_ms = sum(s.elapsed_ms for s in result.trace if s.phase == "set")
        score_ms = sum(s.elapsed_ms for s in result.trace if s.phase == "score")
        out.pairs = [(h.uid, h.score) for h in result.hits]
        cand_uids = ctx.uids_for_int_ids(result.candidates.int_ids)
        out.cost = {
            "set_phase_ms": set_ms, "scope_build_ms": 0.0,
            "score_phase_ms": score_ms, "post_filter_ms": 0.0,
            "e2e_ms": elapsed, "channels": probe.channels,
        }
        out.facts = {
            "candidate_size": result.candidates.size,
            "requested_fetch": int(getattr(plan, "over_fetch", 0) or TOP_K),
            "per_channel_search_depth": per_channel_depth(
                int(getattr(plan, "over_fetch", 0) or TOP_K)
            ),
            "raw_pool_size": None,
            "eligible_survivors": len(out.pairs),
            "scoped_candidate_uids": len(cand_uids),
            "returned": len(out.pairs),
            # routing facts ride along so the quality record needs no extra run
            "measured_route": getattr(result.routing, "value", str(result.routing)),
            "routing_changed": bool(result.routing_changed),
        }
        return out

    # every forced arm below rebuilds the set phase itself
    t0 = time.perf_counter()
    set_phase = executor_factory().run_set_phase(row.constraint)
    set_ms = (time.perf_counter() - t0) * 1000.0
    candidates = set_phase.candidates
    cand_uids = ctx.uids_for_int_ids(candidates.int_ids)

    t1 = time.perf_counter()
    _ = tuple(cand_uids)  # accounting for the candidate_uids list construction
    scope_ms = (time.perf_counter() - t1) * 1000.0

    post_ms = 0.0
    pool: List[Tuple[str, float]] = []
    requested = TOP_K
    scoped_count = 0
    t2 = time.perf_counter()

    if arm.kind == "scoped":
        with ChannelProbe(multi) as probe:
            hits, _trace = executor_factory().run_score_phase(
                row.semantic_text, candidates, top_k=TOP_K
            )
        pool = [(h.uid, h.score) for h in hits]
        out.pairs = pool
        scoped_count = len(cand_uids)
        channels = probe.channels

    elif arm.kind in ("auto_post", "auto_narrow"):
        # These arms keep the *automatic routing decision* and only change how the
        # post branch fetches.  So the measured route is recomputed exactly as the
        # executor would, and an in-filter/pre-filter query stays scoped -- getting
        # this wrong would silently turn them into "post for everything", which is
        # what the A3 scan already measures.
        from mandol.query.executor import _routing_for
        from mandol.query.planner import FilterRouting

        measured_route = _routing_for(
            (len(cand_uids) / universe) if universe else 0.0,
            getattr(plan, "routing_threshold", None),
        )
        out.facts["applied_route"] = measured_route.value
        base_fetch = int(getattr(plan, "over_fetch", 0) or TOP_K)
        est_route = getattr(plan.routing, "value", str(plan.routing))
        rho_actual = (len(cand_uids) / universe) if universe else 0.0

        if measured_route is not FilterRouting.POST_FILTER:
            # identical to the production scoped path
            with ChannelProbe(multi) as probe:
                hits, _trace = executor_factory().run_score_phase(
                    row.semantic_text, candidates, top_k=TOP_K
                )
            channels = probe.channels
            pool = [(h.uid, h.score) for h in hits]
            out.pairs = pool
            requested = TOP_K
            scoped_count = len(cand_uids)
            out.facts["post_branch"] = False
        else:
            out.facts["post_branch"] = True
            if arm.kind == "auto_post" and arm.detail == "measured":
                requested = planner._over_fetch(TOP_K, rho_actual)
            elif arm.kind == "auto_post" and isinstance(arm.detail, tuple):
                requested = max(base_fetch, min(universe, arm.detail[1]))
            else:
                # auto_narrow: only the "estimated pre -> measured post and
                # over_fetch == 0" gap identified in E1a/E1b.  A different
                # question from a global floor, so it is a separate arm.
                # (P6: the label was ``in_filter`` before the three-regime
                # routing collapsed to one threshold.)
                gap = (est_route == "pre_filter" and base_fetch <= TOP_K)
                requested = planner._over_fetch(TOP_K, rho_actual) if gap else base_fetch
                out.facts["narrow_gap_applied"] = bool(gap)

            with ChannelProbe(multi) as probe:
                raw = adapter.search(row.semantic_text, top_k=requested)
            channels = probe.channels
            pool = _to_pairs(raw)
            t3 = time.perf_counter()
            survivors = [(u, s) for u, s in pool if u in set(cand_uids)]
            post_ms = (time.perf_counter() - t3) * 1000.0
            out.pairs = survivors[:TOP_K]
            out.facts["eligible_survivors"] = len(survivors)

    else:  # fixed-F post
        requested = min(universe, int(arm.detail))
        with ChannelProbe(multi) as probe:
            raw = adapter.search(row.semantic_text, top_k=requested)
        channels = probe.channels
        pool = _to_pairs(raw)
        t3 = time.perf_counter()
        survivors = [(u, s) for u, s in pool if u in set(cand_uids)]
        post_ms = (time.perf_counter() - t3) * 1000.0
        out.pairs = survivors[:TOP_K]
        out.facts["eligible_survivors"] = len(survivors)

    score_ms = (time.perf_counter() - t2) * 1000.0
    out.cost = {
        "set_phase_ms": set_ms,
        "scope_build_ms": scope_ms,
        "score_phase_ms": score_ms,
        "post_filter_ms": post_ms,
        "e2e_ms": set_ms + scope_ms + score_ms,
        "channels": channels,
    }
    facts = {
        "candidate_size": candidates.size,
        "requested_fetch": requested,
        "per_channel_search_depth": per_channel_depth(requested),
        "raw_pool_size": len(pool),
        "scoped_candidate_uids": scoped_count or len(cand_uids),
        "returned": len(out.pairs),
    }
    facts.update(out.facts)
    out.facts = facts
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def print_table(macro: Dict[str, Any], arms: Sequence[str], lat: Dict[str, Any]) -> None:
    print()
    print("=" * 150)
    print("E2  TABLE 1  quality x cost frontier (per-query macro average; latency = per-query median over rounds)")
    print("=" * 150)
    print("  %-18s%6s%8s%9s%9s%9s%8s%9s%10s%10s%10s%10s" % (
        "arm", "n", "R@50", "RER@50", "nDCG@50", "short", "purity",
        "fetch", "chdepth", "set_ms", "score_ms", "e2e_ms"))
    for arm in arms:
        m = macro.get(arm)
        if not m:
            continue
        l = lat.get(arm, {})
        print("  %-18s%6d%8.4f%9.4f%9.4f%9d%8.4f%9.0f%10.0f%10.1f%10.1f%10.1f" % (
            arm, m["n"], m["R@50"], m["RER@50"], m["nDCG@50"], m["shortfall"],
            m["purity"], m["fetch"], l.get("chdepth", 0),
            l.get("set_p50", 0.0), l.get("score_p50", 0.0), l.get("e2e_p50", 0.0)))
    print()
    print("  %-18s%12s%12s%12s%12s%10s%12s" % (
        "arm", "e2e p50", "e2e p95", "score p50", "score p95", "bm25 p50", "other p50"))
    for arm in arms:
        l = lat.get(arm)
        if not l:
            continue
        print("  %-18s%12.1f%12.1f%12.1f%12.1f%10.1f%12.1f" % (
            arm, l.get("e2e_p50", 0.0), l.get("e2e_p95", 0.0),
            l.get("score_p50", 0.0), l.get("score_p95", 0.0),
            l.get("bm25_p50", 0.0), l.get("other_p50", 0.0)))
    print("  'other' = score-phase wall minus the only observable channel (bm25);")
    print("  it carries the dense channel + snapshot + fusion, which are NOT separately")
    print("  observable from outside without touching production code.")


def print_channels(macro: Dict[str, Any], arms: Sequence[str], chan: Dict[str, Any]) -> None:
    print()
    print("=" * 150)
    print("E2  TABLE 2  observable per-channel work (dense channel is NOT exposed -- see limitations)")
    print("=" * 150)
    print("  %-18s%26s%26s" % ("arm", "bm25 returned (mean)", "bm25 inside-ms (mean)"))
    for arm in arms:
        c = chan.get(arm)
        if not c:
            continue
        bm = c.get("bm25") or {}
        print("  %-18s%26.1f%26.2f" % (
            arm, bm.get("returned", 0.0), bm.get("ms", 0.0)))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--hf-offline", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.hf_offline:
        force_hf_offline()
    if args.quiet:
        quiet_logs()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import Executor, MemoryQuery, Planner
    from mandol.query.retriever_adapter import SmartSearchRetrieverAdapter

    arms = build_arms()
    root = find_snapshot_root(args.data_root)
    towers = load_all_towers(root, sample_id=args.sample)
    oracle = build_oracle(towers)
    rows = [r for r in generate(oracle, towers) if r.gt_uids]
    by_tower: Dict[str, List[Any]] = defaultdict(list)
    for row in rows:
        tower = tower_of_query(oracle, row)
        if tower is not None:
            by_tower[tower].append(row)

    print("=" * 150)
    print("E2  quality-cost frontier")
    print("=" * 150)
    print(f"  queries: {sum(len(v) for v in by_tower.values())}   arms: {len(arms)}   "
          f"rounds: {args.rounds}   warmup: {args.warmup}")
    print(f"  channels: {list(CHANNELS)}  fusion={FUSION}  rerank={RERANK}")

    quality_records: List[Dict[str, Any]] = []
    cost_records: List[Dict[str, Any]] = []
    build_costs: Dict[str, Any] = {}

    for tower, group in sorted(by_tower.items()):
        selected = group[: args.limit] if args.limit else group
        load_started = time.perf_counter()
        graph = SemanticGraph.load_graph(str(root / tower / args.sample))
        ctx = graph.constraint_context()
        multi = graph.get_multi_retriever()
        if multi is None:
            raise SystemExit(f"{tower}: no multi-retriever")
        build_costs[tower] = {
            "load_and_build_seconds": round(time.perf_counter() - load_started, 3),
            "universe": ctx.total_units,
            "params": {k.value: getattr(multi.retrievers[k], "__class__", type(None)).__name__
                       for k in multi.retrievers},
        }
        planner = Planner(ctx)
        print(f"\n--- {tower}  N={ctx.total_units}  {len(selected)} queries  "
              f"(load+build {build_costs[tower]['load_and_build_seconds']}s)")

        # warmup: discarded
        first = selected[0]
        warm_query = MemoryQuery(semantic_text=first.semantic_text, constraints=first.constraint,
                                 top_k=TOP_K, methods=CHANNELS, fusion=FUSION, rerank=RERANK)
        warm_adapter = SmartSearchRetrieverAdapter.for_query(multi, warm_query)
        for _ in range(args.warmup):
            warm_adapter.search(first.semantic_text, top_k=TOP_K)
        print(f"    warmup: {args.warmup} retrieval(s) discarded")

        for row in selected:
            gt = set(row.gt_uids)
            query = MemoryQuery(semantic_text=row.semantic_text, constraints=row.constraint,
                                top_k=TOP_K, methods=CHANNELS, fusion=FUSION, rerank=RERANK)
            adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
            plan = planner.plan(query)
            factory = lambda: Executor(ctx, adapter)  # noqa: E731

            routing_facts = {
                "estimated_rho": float(getattr(plan, "estimated_selectivity", 0.0)),
                "estimated_route": getattr(plan.routing, "value", str(plan.routing)),
                "measured_route": None,   # filled after A1
                "routing_changed": None,
                "plan_over_fetch": int(getattr(plan, "over_fetch", 0) or 0),
            }
            per_arm_runs: Dict[str, List[ArmRun]] = defaultdict(list)
            for round_index in range(args.rounds):
                order = arms[round_index % len(arms):] + arms[:round_index % len(arms)]
                for arm in order:
                    run = _run_arm(arm, row, ctx, multi, planner, factory, adapter, plan)
                    per_arm_runs[arm.name].append(run)
                    cost_records.append({
                        "qid": row.qid, "tower": tower, "arm": arm.name,
                        "round": round_index,
                        **{k: v for k, v in run.cost.items() if k != "channels"},
                        "channels": run.cost.get("channels", {}),
                        **{k: v for k, v in run.facts.items()},
                    })

            # measure A1's routing facts from its own first round (no extra run)
            a1_facts = (per_arm_runs.get("A1_auto") or [ArmRun()])[0].facts
            routing_facts["measured_route"] = a1_facts.get("measured_route")
            routing_facts["routing_changed"] = a1_facts.get("routing_changed")

            for arm in arms:
                runs = per_arm_runs.get(arm.name) or []
                if not runs:
                    continue
                # quality from the first round (deterministic); latency from all rounds
                quality_records.append(_arm_row(
                    row.qid, tower, row.category, arm.name, runs[0].pairs, gt,
                    ctx.total_units,
                    candidate_size=(runs[0].facts.get("candidate_size") or 0),
                    requested_fetch=int(runs[0].facts.get("requested_fetch") or 0),
                    raw_pool_size=runs[0].facts.get("raw_pool_size"),
                    eligible_survivors=int(runs[0].facts.get("eligible_survivors") or 0),
                    executed_route=arm.kind, routing=routing_facts,
                ))
        print(f"    done: {len(selected)} queries x {len(arms)} arms x {args.rounds} rounds")

    # ---- per-query medians, then macro -----------------------------------
    by_arm_round: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for rec in cost_records:
        by_arm_round[(rec["arm"], rec["qid"])][rec["round"]] = rec

    latency: Dict[str, Any] = {}
    channel_means: Dict[str, Any] = {}
    for arm in arms:
        e2e: List[float] = []
        score: List[float] = []
        setp: List[float] = []
        chd: List[float] = []
        chret: List[float] = []
        bm25_ret: List[float] = []
        bm25_ms: List[float] = []
        other_ms: List[float] = []
        for (arm_name, qid), rounds in by_arm_round.items():
            if arm_name != arm.name:
                continue
            e2e.append(statistics.median(r["e2e_ms"] for r in rounds.values()))
            score.append(statistics.median(r["score_phase_ms"] for r in rounds.values()))
            setp.append(statistics.median(r["set_phase_ms"] for r in rounds.values()))
            chd.append(statistics.median(r["per_channel_search_depth"] for r in rounds.values()))
            rets = [sum(ch.get("returned", 0) for ch in (r.get("channels") or {}).values())
                    for r in rounds.values()]
            chret.append(statistics.median(rets))
            bm = [((r.get("channels") or {}).get("bm25") or {}) for r in rounds.values()]
            bm25_ret.append(statistics.median([b.get("returned", 0) for b in bm]))
            bm25_ms.append(statistics.median([b.get("ms", 0.0) for b in bm]))
            # everything the probe cannot see: dense channel + snapshot + fusion
            other_ms.append(statistics.median(
                r["score_phase_ms"] - ((r.get("channels") or {}).get("bm25") or {}).get("ms", 0.0)
                for r in rounds.values()
            ))
        if not e2e:
            continue
        latency[arm.name] = {
            "e2e_p50": _pct(e2e, 0.50), "e2e_p95": _pct(e2e, 0.95),
            "score_p50": _pct(score, 0.50), "score_p95": _pct(score, 0.95),
            "set_p50": statistics.median(setp), "chdepth": statistics.median(chd),
            "ch_returns": statistics.median(chret),
            # bm25 is the only channel the probe can see; `other` is dense +
            # snapshot + fusion, which is NOT separately observable.
            "bm25_p50": _pct(bm25_ms, 0.50),
            "other_p50": statistics.median(other_ms),
            "e2e_values": e2e,
        }
        channel_means[arm.name] = {
            "bm25": {"returned": statistics.median(bm25_ret),
                     "ms": statistics.median(bm25_ms)},
        }

    arm_names = [a.name for a in arms]
    macro = {
        name: _macro([r for r in quality_records if r["arm"] == name])
        for name in arm_names
        if any(r["arm"] == name for r in quality_records)
    }
    print_table(macro, arm_names, latency)
    print_channels(macro, arm_names, channel_means)

    print()
    print("=" * 150)
    print("E2  TABLE 3  paired latency deltas (per-query median e2e, bootstrap 95% CI over queries)")
    print("=" * 150)
    print("  %-30s%5s%12s%12s%10s" % ("pair", "n", "mean ms", "median ms", "CI95"))
    base = {"A1_auto": latency.get("A1_auto", {}).get("e2e_values", [])}
    qid_order = sorted({r["qid"] for r in quality_records})
    base_qid = {}
    for (arm_name, qid), rounds in by_arm_round.items():
        if arm_name == "A1_auto":
            base_qid[qid] = statistics.median(r["e2e_ms"] for r in rounds.values())
    for name in arm_names:
        if name == "A1_auto" or name not in latency:
            continue
        deltas = []
        for (arm_name, qid), rounds in by_arm_round.items():
            if arm_name != name or qid not in base_qid:
                continue
            deltas.append(statistics.median(r["e2e_ms"] for r in rounds.values()) - base_qid[qid])
        if not deltas:
            continue
        import random
        rng = random.Random(20260714)
        n = len(deltas)
        means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(3000))
        lo, hi = means[int(0.025 * 3000)], means[int(0.975 * 3000) - 1]
        print("  %-30s%5d%12.1f%12.1f   [%+.1f, %+.1f]%s" % (
            f"{name} - A1_auto", n, sum(deltas) / n, statistics.median(deltas),
            lo, hi, "" if (lo <= 0 <= hi) else "  CI excludes 0"))

    print()
    print("  build costs (excluded from per-query latency):")
    for tower, info in build_costs.items():
        print(f"    {tower:22s} {info['load_and_build_seconds']:6.2f}s  N={info['universe']}")

    with (out_dir / "quality.jsonl").open("w", encoding="utf-8") as handle:
        for rec in quality_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "cost.jsonl").open("w", encoding="utf-8") as handle:
        for rec in cost_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    payload = {
        "config": {
            "channels": list(CHANNELS), "fusion": FUSION, "rerank": RERANK,
            "k_values": list(K_VALUES), "top_k": TOP_K,
            "rounds": args.rounds, "warmup": args.warmup,
            "floor_candidates": list(FLOOR_CANDIDATES),
            "post_scan_depths": list(POST_SCAN_DEPTHS),
        },
        "build_costs": build_costs,
        "macro_quality": macro,
        "latency": {k: {kk: vv for kk, vv in v.items() if kk != "e2e_values"}
                    for k, v in latency.items()},
        "latency_values": {k: v["e2e_values"] for k, v in latency.items()},
        "channels": channel_means,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  wrote {out_dir}/quality.jsonl, cost.jsonl, summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
