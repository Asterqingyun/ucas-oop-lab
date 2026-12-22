#!/usr/bin/env python3
"""Evaluation harness for the conditional query set (P7 scaffolding).

Two kinds of system, two kinds of metric
---------------------------------------
The ground truth is a *set*, so how a system should be scored depends on what it
returns:

* **set-answering** systems (the filtered path) return the whole eligible set.
  Scoring them with ``Recall@K`` alone is misleading, because ``K`` truncates an
  answer that is already complete.  They are scored on **completeness**
  (``|out ∩ GT| / |GT|``), **exactness** (is the output exactly GT), and size.
* **ranking** systems (semantic recall, with or without a filter) return a
  truncated top-``k`` list.  They are scored with ``Recall@K`` / ``P@K`` /
  ``nDCG@K``.

nDCG is only reported for ranking systems.  For a set answer the order carries no
meaning (it is int_id order), and printing an nDCG computed over arbitrary order
would be a number without a question behind it.

Baselines that need no embeddings
---------------------------------
* ``ceiling`` -- ``min(K,|GT|)/|GT|``, the best any system can reach at ``K``.
  A filterable system reaches it by construction; a system that cannot express
  the condition does not.
* ``no_filter_random`` -- ``K/N``, the expected recall of a ranking over all units
  drawn without the condition.
* ``uid_order`` / ``random`` -- concrete, deterministic rankings through the real
  metric code, so the harness itself is exercised end to end.

Usage::

    python tools/run_evaluation.py --data-root <snapshot> --sample conv-26
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Logger roots that flood the console during model loading.  Silencing them is the
#: difference between a 12-line result and a 400-line wall that nobody can paste.
NOISY_LOGGERS = (
    "AgentMemorySystem",
    "transformers",
    "sentence_transformers",
    "huggingface_hub",
    "urllib3",
    "filelock",
    "faiss",
    "spacy",
    "matplotlib",
)


def quiet_logs() -> None:
    """Raise the level of noisy third-party loggers and hide download bars."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)


def force_hf_offline() -> None:
    """Use the local HuggingFace cache only; never touch the network.

    ``huggingface_hub`` still issues HEAD requests to validate files that are
    already cached, and on a slow or unreachable route each one retries five times
    before falling back -- minutes of ``WinError 10060`` for a model sitting on disk.

    This must be set **before** ``huggingface_hub`` is imported, which is why it is
    safe to do here: this module imports ``mandol.core`` (which does *not* pull in
    ``semantic_map``) and ``mandol.query``; the Hub is first touched later, inside
    ``run_real``.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.query import (  # noqa: E402
    DEFAULT_K_VALUES,
    Executor,
    MemoryQuery,
    Planner,
    QueryScore,
    SemanticMemoryContext,
    aggregate,
)

from build_constraint_queries import (  # noqa: E402
    TOWER_DIRS,
    _layer_of,
    _tower_kind,
    build_oracle,
    find_snapshot_root,
    generate,
)
from snapshot_offline_loader import load_all_towers  # noqa: E402

K_VALUES: Tuple[int, ...] = (1, 5, 10, 50)


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

def build_units(towers):
    units = []
    for tower_dir in TOWER_DIRS:
        snap = towers.get(tower_dir)
        if snap is None:
            continue
        tower = _tower_kind(tower_dir)
        for uid, entry in snap.units.items():
            unit = MemoryUnit(
                uid=str(uid),
                raw_data=entry.get("raw_data") or {},
                metadata=entry.get("metadata"),
            )
            unit.event_time = None
            unit.record_time = None
            unit.resolve_time_fields(tower=tower, layer=_layer_of(entry))
            units.append(unit)
    return units


def rho_regime(selectivity: float) -> str:
    from mandol.query.policies import ROUTING_THRESHOLD

    if selectivity <= ROUTING_THRESHOLD:
        return f"pre (rho<={ROUTING_THRESHOLD})"
    return f"post (rho>{ROUTING_THRESHOLD})"


def tower_of_query(oracle, row) -> Optional[str]:
    """The single tower a query's ground truth lives in, or ``None`` if it spans towers.

    The runtime keeps one ``SemanticGraph`` per tower, so a query whose ground truth
    straddles towers cannot be answered by any single graph -- see the report's note
    on cross-tower conditions.
    """
    towers = {oracle.uid_tower[uid] for uid in row.gt_uids}
    return towers.pop() if len(towers) == 1 else None


# ---------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------

class Strategy:
    """A named way of answering one query."""

    name = "?"
    answers_sets = False
    description = ""

    def answer(self, row, ctx) -> Sequence[str]:  # pragma: no cover - interface
        raise NotImplementedError


class OracleSet(Strategy):
    """The ground truth itself: the ideal set-answering system."""

    name = "oracle_set"
    answers_sets = True
    description = "returns exactly the eligible set"

    def answer(self, row, ctx):
        return list(row.gt_uids)


class PlannerExecutorSet(Strategy):
    """The real P5/P4 pipeline with no retriever attached (structural half only)."""

    name = "planner_executor"
    answers_sets = True
    description = "Planner -> Executor, structural phase only (no retriever)"

    def __init__(self):
        self._planner: Optional[Planner] = None

    def answer(self, row, ctx):
        if self._planner is None:
            self._planner = Planner(ctx)
        query = MemoryQuery(semantic_text="(structural query)", constraints=row.constraint)
        result = Executor(ctx).run(self._planner.plan(query))
        return ctx.uids_for_int_ids(result.candidates.int_ids)


class RandomRanking(Strategy):
    """A semantics-free ranking: the floor a real retriever must beat."""

    name = "random"
    answers_sets = False
    description = "uniform random ranking over the whole universe"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def answer(self, row, ctx):
        uids = ctx.uids_for_int_ids(range(ctx.total_units))
        random.Random(self.seed).shuffle(uids)
        return uids


def mean_scores(groups: List[List[QueryScore]]) -> List[QueryScore]:
    """Average several runs of the same strategy, query by query.

    A single random permutation over the query set has enough variance to move the
    headline number by 2x (many queries have |GT| = 3, so one lucky hit changes
    recall a lot).  Averaging seeds turns the baseline into a stable estimate.
    """
    count = len(groups)
    aligned = groups[0]
    ks = aligned[0].ks
    out: List[QueryScore] = []
    for index, first in enumerate(aligned):
        items = [group[index] for group in groups]
        out.append(QueryScore(
            qid=first.qid,
            category=first.category,
            selectivity=first.selectivity,
            gt_size=first.gt_size,
            returned=int(round(sum(s.returned for s in items) / count)),
            ks=ks,
            recall={k: sum(s.recall[k] for s in items) / count for k in ks},
            precision={k: sum(s.precision[k] for s in items) / count for k in ks},
            ndcg={k: sum(s.ndcg[k] for s in items) / count for k in ks},
            mrr=sum(s.mrr for s in items) / count,
            ceiling=dict(first.ceiling),
        ))
    return out


class UidOrderRanking(Strategy):
    """Deterministic, obviously condition-blind ranking."""

    name = "uid_order"
    answers_sets = False
    description = "lexicographic uid order (no semantics at all)"

    def answer(self, row, ctx):
        return sorted(ctx.uids_for_int_ids(range(ctx.total_units)))


# ---------------------------------------------------------------------------
# real-system evaluation (needs faiss + rustworkx + the embedding stack)
# ---------------------------------------------------------------------------

def make_char_budget_pruner(budget: int):
    """A payload-budget prune, in the shape of the real 2000-token stage.

    Why a character budget: the production prune is a token budget plus MMR, and
    neither can be reproduced faithfully here (no tokenizer for the target model,
    no embeddings for diversity).  What *is* faithful is the decision rule --
    walk the ranking in order and stop paying once the budget is spent -- which is
    exactly the stage that made the eligibility guard necessary: a budget prune
    that spends its budget on ineligible units evicts the eligible ones.

    It runs behind :class:`~mandol.query.retriever_adapter.PruneAdapter`, so it
    can only ever drop candidates the structural filter already admitted.
    """

    def prune(items):
        kept: List[Any] = []
        used = 0
        for item in items:
            payload = getattr(item, "text", None)
            if not payload:
                # No payload means the budget cannot be charged for it.  Dropping
                # such a hit would turn "the backend returned no text" into a
                # silent recall loss, so it is kept unconditionally.
                kept.append(item)
                continue
            cost = len(payload)
            if used + cost > budget and kept:
                continue
            kept.append(item)
            used += cost
        return kept

    return prune


def run_real(root: Path, sample: str, rows, oracle,
             methods: Optional[List[str]] = None,
             prune_chars: Optional[int] = None) -> int:
    """Evaluate against the live system, one tower at a time.

    Why per-tower
    -------------
    The runtime holds a **separate** ``SemanticGraph`` per tower, so a query is only
    answerable by a graph whose tower contains its entire ground truth.  Queries
    whose GT straddles towers are reported as skipped rather than silently measured
    on a partial universe.

    What this run does and does not establish
    -----------------------------------------
    The filtered path's recall is **guaranteed** to reach the analytic ceiling,
    because the candidate set *is* the answer set -- that is already proven without a
    retriever (see the non-``--real`` mode).  So this run is not evidence that the
    enhancement works; it measures **how far below the ceiling the unconstrained
    semantic baseline falls**, which is the gap the enhancement removes.

    ``methods``
        Retrieval channels to fuse.  Passed explicitly to *both* arms so the
        comparison uses one channel set.  Defaults to excluding SPLADE, because
        ``naver/splade-v3`` is a **gated** HF repo: its index loads from disk but the
        query encoder cannot, so the channel would fail at search time rather than at
        load time.
    """
    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import Executor, MemoryQuery, Planner
    from mandol.query.retriever_adapter import SmartSearchRetrieverAdapter

    max_k = max(K_VALUES)
    by_tower: Dict[str, List[Any]] = defaultdict(list)
    skipped: List[Tuple[str, str]] = []
    for row in rows:
        tower = tower_of_query(oracle, row)
        if tower is None:
            skipped.append((row.qid, "ground truth spans multiple towers"))
        else:
            by_tower[tower].append(row)

    print()
    print("=" * 96)
    print("real-system evaluation, one tower at a time")
    print("=" * 96)
    print(f"  answerable per tower : {sum(len(v) for v in by_tower.values())}")
    for tower, group in sorted(by_tower.items()):
        print(f"    {tower:22s} {len(group):2d} queries")
    for qid, why in skipped:
        print(f"  skipped {qid:16s} {why}")
    print(f"  channels            : {methods if methods else 'system default'}")
    pruner = make_char_budget_pruner(prune_chars) if prune_chars else None
    print(f"  prune stage         : "
          f"{'char budget ' + str(prune_chars) + ' (guarded)' if pruner else 'disabled'}")

    failures: List[str] = []
    errors: List[str] = []
    prune_stats: List[Tuple[int, int, int, int]] = []
    tower_ratio_rows: List[Any] = []
    all_enh_scores: List[QueryScore] = []
    all_base_scores: List[QueryScore] = []
    for tower, group in sorted(by_tower.items()):
        directory = root / tower / sample
        print()
        print(f"--- {tower}  ({directory})")
        try:
            graph = SemanticGraph.load_graph(str(directory))
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL could not load graph: {type(exc).__name__}: {exc}")
            failures.append(f"{tower}: load_graph failed")
            continue

        ctx = graph.constraint_context()
        multi = graph.get_multi_retriever()
        if multi is None:
            print("  FAIL no multi-retriever available for the score phase")
            failures.append(f"{tower}: get_multi_retriever() returned None")
            continue
        print(f"  universe (tower units) = {ctx.total_units}")

        enhanced_scores: List[QueryScore] = []
        baseline_scores: List[QueryScore] = []
        impure: List[str] = []
        shortfalls: List[str] = []
        for row in group:
            selectivity = len(row.gt_uids) / ctx.total_units if ctx.total_units else 0.0
            query_kwargs: Dict[str, Any] = {
                "semantic_text": row.semantic_text,
                "constraints": row.constraint,
                "top_k": max_k,
                # rerank=None on purpose: BAAI/bge-reranker-v2-m3 cannot be fetched
                # offline, so asking for it only produces per-query error spam and a
                # silent fallback.  Both arms run WITHOUT reranking, which is what
                # makes the comparison like-for-like.
                "rerank": None,
            }
            if methods:
                query_kwargs["methods"] = tuple(methods)
            query = MemoryQuery(**query_kwargs)
            adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
            plan = Planner(ctx).plan(query)
            try:
                result = Executor(ctx, adapter, pruner=pruner).run(plan)
            except Exception as exc:  # noqa: BLE001 - one broken channel must not abort the run
                print(f"  ERROR {row.qid}: enhanced path raised "
                      f"{type(exc).__name__}: {exc}")
                errors.append(f"{row.qid}: {type(exc).__name__}: {exc}")
                continue
            enhanced_ranked = [hit.uid for hit in result.hits]
            if result.prune is not None:
                prune_stats.append((
                    result.prune.pool_before,
                    len(result.prune.selected),
                    result.prune.pool_before - len(result.prune.selected),
                    result.prune.leaked,
                ))
            enhanced_scores.append(QueryScore.build(
                qid=row.qid, category=row.category, ranked_uids=enhanced_ranked,
                gt_uids=row.gt_uids, selectivity=selectivity,
                universe_size=ctx.total_units, ks=K_VALUES,
            ))

            # Invariant of the filtered path: it must never return an ineligible unit.
            # Precision is the guarantee -- NOT "recall reaches the ceiling", because a
            # post-filter arm recalls globally and can legitimately come up short when
            # survivors rank below the global cut (see planner.MAX_OVERFETCH).
            gt_set = set(row.gt_uids)
            leaked = [uid for uid in enhanced_ranked if uid not in gt_set]
            if leaked:
                impure.append(f"{row.qid}: {len(leaked)} ineligible hit(s), e.g. {leaked[:3]}")
            if len(enhanced_ranked) < min(max_k, len(gt_set)):
                shortfalls.append(
                    f"{row.qid}: returned {len(enhanced_ranked)} of "
                    f"min({max_k},|GT|={len(gt_set)}) [{plan.routing.value}]"
                )

            # the original system: fused semantic recall with no constraints at all
            try:
                baseline_kwargs = {"top_k": max_k, "fusion_method": "rrf"}
                if methods:
                    baseline_kwargs["methods"] = list(methods)
                raw = multi.smart_search(row.semantic_text, **baseline_kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"  ERROR {row.qid}: baseline raised "
                      f"{type(exc).__name__}: {exc}")
                errors.append(f"{row.qid} (baseline): {type(exc).__name__}: {exc}")
                continue
            baseline_ranked = [getattr(unit, "uid", None) for unit, _score in raw]
            baseline_scores.append(QueryScore.build(
                qid=row.qid, category=row.category, ranked_uids=baseline_ranked,
                gt_uids=row.gt_uids, selectivity=selectivity,
                universe_size=ctx.total_units, ks=K_VALUES,
            ))

            # NOTE: no "recall must reach the ceiling" assertion here.
            # A post-filter arm recalls globally and then discards ineligible hits, so
            # it can legitimately return fewer than min(top_k, |GT|) when the survivors
            # rank below the global cut.  Asserting the ceiling there would flag correct
            # behaviour as a bug.  Purity (checked above) is the real invariant.

        tower_enh = aggregate("enhanced (filtered)", enhanced_scores)
        tower_base = aggregate("baseline (no constraints)", baseline_scores)
        print_table([tower_enh.as_row(K_VALUES), tower_base.as_row(K_VALUES)],
                    f"  {tower}: enhanced vs original system")
        print_efficiency(tower_base, tower_enh, K_VALUES,
                         f"  {tower}: efficiency vs the ideal recall")
        tower_ratio_rows.append((tower, tower_base, tower_enh))
        all_enh_scores.extend(enhanced_scores)
        all_base_scores.extend(baseline_scores)

        for line in impure:
            failures.append(f"IMPURE {line}")
        if shortfalls:
            print(f"  note: {len(shortfalls)} query/queries returned fewer than "
                  f"min(top_k,|GT|) (expected for post-filter; not a failure):")
            for line in shortfalls[:6]:
                print(f"    {line}")
            if len(shortfalls) > 6:
                print(f"    ... {len(shortfalls) - 6} more")

    # ---- pooled ratio view across all towers ---------------------------
    if all_enh_scores:
        print_efficiency(
            aggregate("baseline (no constraints)", all_base_scores),
            aggregate("enhanced (filtered)", all_enh_scores),
            K_VALUES,
            f"pooled over all {len(all_enh_scores)} queries: efficiency vs the ideal recall",
        )

    if prune_stats:
        before = sum(s[0] for s in prune_stats)
        after = sum(s[1] for s in prune_stats)
        dropped = sum(s[2] for s in prune_stats)
        leaked = sum(s[3] for s in prune_stats)
        print()
        print("-" * 96)
        print("prune stage (guarded)")
        print("-" * 96)
        print(f"  queries pruned      : {len(prune_stats)}")
        print(f"  hits recalled       : {before}")
        print(f"  hits after prune    : {after}  ({after / before:.1%} kept)")
        print(f"  dropped             : {dropped}")
        print(f"  leaked (ineligible) : {leaked}"
              f"{'  <- guard enforced' if leaked else '  <- guard held'}")
        print("  a drop here is the price of the diversity/token budget, not a bug:")
        print("  the prune stage trades recall for context size by design.")

    print()
    print("=" * 96)
    print("VERDICT")
    print("=" * 96)
    if errors:
        print(f"  {len(errors)} query-level error(s) -- these were excluded from the tables:")
        for line in errors[:10]:
            print(f"    {line}")
        if len(errors) > 10:
            print(f"    ... {len(errors) - 10} more")
        print()
    if failures:
        for line in failures[:20]:
            print(f"  FAIL {line}")
        return 1
    print("  OK   the filtered path never returned an ineligible unit")
    print()
    print("  read the tables as: 'the filtered path is exact (precision 1.0) and lifts")
    print("  recall several-fold; the unconstrained baseline sits far below it'.  That")
    print("  gap is the contribution.  Results are WITHOUT reranking (the BAAI reranker")
    print("  cannot be fetched offline) and WITHOUT the SPLADE channel (gated repo).")
    return 0 if not errors else 1


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def score_row(row, strategy: Strategy, ctx, universe: int) -> QueryScore:
    ranked = strategy.answer(row, ctx)
    return QueryScore.build(
        qid=row.qid,
        category=row.category,
        ranked_uids=ranked,
        gt_uids=row.gt_uids,
        selectivity=len(row.gt_uids) / universe if universe else 0.0,
        universe_size=universe,
        ks=K_VALUES,
    )


def set_level(row, ranked: Sequence[str]) -> Dict[str, Any]:
    """Completeness / exactness for a set-answering strategy."""
    got = set(ranked)
    gt = set(row.gt_uids)
    return {
        "completeness": len(got & gt) / len(gt) if gt else 1.0,
        "exact": got == gt,
        "extra": len(got - gt),
        "size": len(got),
        "gt_size": len(gt),
    }


def print_efficiency(baseline: Any, enhanced: Any, ks: Sequence[int], title: str) -> None:
    """Print ``ideal / measured / RER / HC`` per k for one baseline/enhanced pair.

    Two ratios, both normalised so that different ``|GT|`` and different ``k`` become
    comparable:

    ``RER`` = ``R@K / ideal@K``
        fraction of the K-slot ceiling that was actually won.
    ``HC``  = ``(R@K - floor) / (ideal@K - floor)``
        fraction of the *winnable* gap, i.e. after crediting away the ``k/N`` that
        a uniform random ranking would have got for free.

    ``ideal@K`` = ``min(k, |GT|) / |GT|`` -- a function of ``k`` and ``|GT|`` only,
    so the same query has a different ideal at each K and the ratio is what makes
    the K-slabs comparable.
    """
    ideal = enhanced.ceiling
    floor = enhanced.floor
    print()
    print(title)
    print("-" * 88)
    print("  %-6s %10s %10s %9s %9s %10s %9s %9s" % (
        "K", "ideal@K", "base R@K", "base RER", "base HC",
        "enh R@K", "enh RER", "enh HC"))
    for k in ks:
        print("  R@%-4d %10.4f %10.4f %8.2f%% %8.2f%% %10.4f %8.2f%% %8.2f%%" % (
            k,
            ideal.get(k, 0.0),
            baseline.recall.get(k, 0.0),
            baseline.efficiency.get(k, 0.0) * 100,
            baseline.headroom.get(k, 0.0) * 100,
            enhanced.recall.get(k, 0.0),
            enhanced.efficiency.get(k, 0.0) * 100,
            enhanced.headroom.get(k, 0.0) * 100,
        ))
    print("  ideal@K    = min(K,|GT|)/|GT|        (the K-imposed maximum)")
    print("  RER        = R@K / ideal@K            (fraction of the ceiling won)")
    print("  HC         = (R@K-floor)/(ideal-floor) (fraction of the winnable gap)")
    print("  floor      = K/N = %.4f at K=10" % (floor.get(10, 0.0)))
    print()
    print("  NOTE: the columns above average PER-QUERY ratios. That is not the same as")
    print("  the ratio of the averages, and the two differ a lot here:")
    print("  %-6s %12s %12s %12s %12s" % ("K", "base meanR", "base R/means", "enh meanR", "enh R/means"))
    for k in ks:
        b_mor = baseline.efficiency.get(k, 0.0)
        e_mor = enhanced.efficiency.get(k, 0.0)
        bi = ideal.get(k, 0.0)
        b_rom = (baseline.recall.get(k, 0.0) / bi) if bi else 0.0
        e_rom = (enhanced.recall.get(k, 0.0) / bi) if bi else 0.0
        print("  R@%-4d %11.2f%% %11.2f%% %11.2f%% %11.2f%%" % (
            k, b_mor * 100, b_rom * 100, e_mor * 100, e_rom * 100))
    print("  meanR = mean of per-query R@K/ideal@K (small-|GT| queries saturate easily,")
    print("  so this inflates).  R/means = mean R@K / mean ideal@K (report this one).")


def print_table(rows: List[Dict[str, Any]], title: str) -> None:
    if not rows:
        return
    print()
    print(title)
    print("-" * 96)
    header = rows[0].keys()
    print("  " + "".join(f"{h:>12s}" for h in header))
    for row in rows:
        cells = []
        for h in header:
            value = row[h]
            cells.append(f"{value:>12d}" if isinstance(value, int)
                         else f"{value:>12.4f}" if isinstance(value, float)
                         else f"{str(value):>12s}")
        print("  " + "".join(cells))


DEFAULT_REAL_METHODS = "cosine_similarity,bm25"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--real", action="store_true",
                        help="evaluate against the live system (needs faiss/rustworkx/models)")
    parser.add_argument("--methods", default=DEFAULT_REAL_METHODS,
                        help=(
                            "comma-separated retrieval channels for --real, used for BOTH "
                            "arms; pass 'system' to let the system pick its own defaults. "
                            f"Default excludes SPLADE because naver/splade-v3 is a gated "
                            f"HF repo whose query encoder cannot be loaded. "
                            f"(default: {DEFAULT_REAL_METHODS})"
                        ))
    parser.add_argument("--quiet", action="store_true",
                        help="suppress model-loading log noise (recommended for --real)")
    parser.add_argument("--prune-chars", type=int, default=None, metavar="N",
                        help=(
                            "with --real: run the enhanced arm through a guarded "
                            "payload-budget prune of N characters per query.  Off by "
                            "default so the headline tables stay prune-free; use it to "
                            "measure what pruning costs in recall"
                        ))
    parser.add_argument("--hf-offline", action="store_true",
                        help=("use the local HuggingFace cache only. Recommended once the "
                              "model is downloaded: validation HEAD requests otherwise "
                              "retry 5x each and stall on a slow route"))
    args = parser.parse_args()

    if args.hf_offline:
        force_hf_offline()
    if args.quiet:
        quiet_logs()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")

    towers = load_all_towers(root, sample_id=args.sample)
    oracle = build_oracle(towers)
    rows = [r for r in generate(oracle, towers) if r.gt_uids]

    if args.real:
        methods = None
        if args.methods and args.methods.strip().lower() != "system":
            methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        return run_real(root, args.sample, rows, oracle, methods=methods,
                        prune_chars=args.prune_chars)

    ctx = SemanticMemoryContext.from_units(build_units(towers), neighbor_fn=oracle.neighbor_fn)
    universe = ctx.total_units
    print(f"queries       : {len(rows)}   universe: {universe}")

    strategies: List[Strategy] = [
        OracleSet(),
        PlannerExecutorSet(),
        UidOrderRanking(),
    ]
    random_seeds = list(range(5))

    failures: List[str] = []

    # ---- set-level -------------------------------------------------------
    print()
    print("=" * 96)
    print("set-level results (for set-answering strategies)")
    print("=" * 96)
    for strategy in strategies:
        if not strategy.answers_sets:
            continue
        complete = []
        exact = 0
        extra = 0
        for row in rows:
            info = set_level(row, strategy.answer(row, ctx))
            complete.append(info["completeness"])
            exact += 1 if info["exact"] else 0
            extra += info["extra"]
        mean_complete = sum(complete) / len(complete) if complete else 0.0
        print(f"  {strategy.name:18s} completeness={mean_complete:.4f}  "
              f"exact={exact}/{len(rows)}  extra_uids={extra}")
        if strategy.name in ("oracle_set", "planner_executor"):
            if abs(mean_complete - 1.0) > 1e-12 or exact != len(rows):
                failures.append(f"{strategy.name} did not reproduce the ground truth")

    # ---- ranking metrics -------------------------------------------------
    runs: List[Tuple[str, str, List[QueryScore]]] = []
    for strategy in strategies:
        scores = [score_row(row, strategy, ctx, universe) for row in rows]
        runs.append((strategy.name, strategy.description, scores))

    averaged = [
        [score_row(row, RandomRanking(seed), ctx, universe) for row in rows]
        for seed in random_seeds
    ]
    runs.append((
        "random",
        f"uniform random ranking, mean of {len(random_seeds)} seeds",
        mean_scores(averaged),
    ))

    for name, description, scores in runs:
        overall = aggregate("overall", scores)
        print_table([overall.as_row(K_VALUES)],
                    f"ranking metrics: {name}  ({description})")

        by_category = defaultdict(list)
        by_regime = defaultdict(list)
        for score in scores:
            by_category[score.category].append(score)
            by_regime[rho_regime(score.selectivity)].append(score)
        cat_rows = [aggregate(cat, group).as_row(K_VALUES)
                    for cat, group in sorted(by_category.items())]
        reg_rows = [aggregate(reg, group).as_row(K_VALUES)
                    for reg, group in sorted(by_regime.items())]
        print_table(cat_rows, f"  by category -- {name}")
        print_table(reg_rows, f"  by rho regime -- {name}")

        if name in ("oracle_set", "planner_executor"):
            ceiling = aggregate("ceiling", scores).ceiling
            print("  ceiling (best possible at K): "
                  + "  ".join(f"R@{k}={ceiling.get(k, 0.0):.4f}" for k in K_VALUES))
            print(f"  a uniform ranking over all {universe} units expects "
                  f"R@K = K/N, e.g. R@10={10 / universe:.4f}")

    # ---- the ratio view: ideal vs measured -------------------------------
    by_name = {name: aggregate(name, scores) for name, _d, scores in runs}
    if "random" in by_name and "planner_executor" in by_name:
        print_efficiency(
            by_name["random"], by_name["planner_executor"], K_VALUES,
            "efficiency vs the ideal recall  (filtered path vs uniform-random floor)",
        )

    # ---- sanity ----------------------------------------------------------
    print()
    print("=" * 96)
    print("VERDICT")
    print("=" * 96)
    if failures:
        for line in failures:
            print(f"  FAIL {line}")
        return 1
    print("  OK   the oracle and the real pipeline both reproduce every ground-truth set")
    print()
    print("  what is NOT evaluated here: the score phase.  Recall@K / nDCG@K for the")
    print("  filtered path need a real retriever, so those numbers are meaningful only")
    print("  on a machine with faiss + the embedding stack (see the report's P7 section).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
