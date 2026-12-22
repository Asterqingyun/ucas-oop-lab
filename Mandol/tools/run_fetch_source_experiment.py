"""E1b: where should a post-filter's fetch depth come from?

Scope (deliberately narrow, per review)
---------------------------------------
Mandatory: compare three fetch sources **on the post-routed queries only**:

===========  ==================================================================
arm          post fetch source
===========  ==================================================================
A1           the current estimate: ``ceil(top_k / estimated_rho)``, capped
**A1b**      the *measured* candidate selectivity: ``ceil(top_k / rho_actual)``
**A1c(F)**   a fixed F, with the same automatic routing
===========  ==================================================================

A1 and A1c are **replayed** from the frozen E1a artifacts
(``experiments/e1a/records.jsonl.gz``): ``A1c(F)`` on a post-routed query is
exactly what ``A3_post_F{F}`` recorded for it -- same query, tower, channels,
fusion, rerank and post mechanism.  Only **A1b needs new retrieval**.

Threshold replay (``τ`` sweep) is included as a **descriptive appendix only**.
This experiment cannot pick an optimal routing threshold: scoped is the quality
upper bound here, so any pure-quality sweep ends at "all scoped", which ignores
the retrieval cost that motivates routing in the first place.  That belongs to
the efficiency experiment.

A1b is a heuristic and is **not** expected to eliminate shortfall: ``top_k/rho``
knows the candidate-set size but nothing about where the eligible items actually
rank in the semantic ordering.

Run::

    python tools/run_fetch_source_experiment.py --out DIR [--quiet] [--hf-offline]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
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

E1A_DIR = REPO_ROOT / "experiments" / "e1a"

#: Fixed-F arms used for A1c (all already recorded in E1a).
A1C_DEPTHS: Tuple[int, ...] = (100, 200, 500)

#: τ values for the descriptive threshold appendix.
TAU_VALUES: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70)


# ---------------------------------------------------------------------------
# frozen E1a artifacts
# ---------------------------------------------------------------------------

def load_e1a_records() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with gzip.open(E1A_DIR / "records.jsonl.gz", "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    with gzip.open(E1A_DIR / "routing.jsonl.gz", "rt", encoding="utf-8") as handle:
        routing = [json.loads(line) for line in handle]
    return records, routing


def _index(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    return {(r["qid"], r["arm"]): r for r in records}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def print_main(a2: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> None:
    print()
    print("=" * 112)
    print("E1b  TABLE  post-routed queries only: fetch source comparison")
    print("=" * 112)
    print("  %-16s%4s%10s%10s%10s%10s%10s" % (
        "arm", "n", "fetch", "R@50", "RER@50", "nDCG@50", "short"))
    for row in rows:
        group = [r for r in a2 if r["arm"] == row]
        if not group:
            continue
        m = _macro(group)
        print("  %-16s%4d%10.1f%10.4f%10.4f%10.4f%10d" % (
            row, m["n"], m["fetch"], m["R@50"], m["RER@50"], m["nDCG@50"],
            m["shortfall"]))


def print_per_query(a2: List[Dict[str, Any]]) -> None:
    by = defaultdict(dict)
    for rec in a2:
        by[rec["qid"]][rec["arm"]] = rec
    arms = ["A1_auto", "A1b_measured_fetch", "A1c_fixed_F200", "A2_scoped"]
    print()
    print("  per query (R@50 / returned / shortfall)")
    print("  %-16s%8s | %-16s %-16s %-16s %-16s" % (
        "qid", "rho", arms[0], arms[1], arms[2], arms[3]))

    def cell(rec: Any) -> str:
        if rec is None:
            return "-"
        return "%.3f/%2d/%s" % (
            rec["recall"]["50"], rec["returned"], "S" if rec["shortfall"] else ".")

    for rec in sorted(by.values(), key=lambda d: -(d["A1b_measured_fetch"]["actual_rho"])):
        print("  %-16s%8.3f | %-16s %-16s %-16s %-16s" % (
            rec["A1b_measured_fetch"]["qid"], rec["A1b_measured_fetch"]["actual_rho"],
            cell(rec.get(arms[0])), cell(rec.get(arms[1])),
            cell(rec.get(arms[2])), cell(rec.get(arms[3]))))


def print_threshold_appendix(
    routing: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
) -> None:
    """Descriptive only -- see the module docstring for why it decides nothing."""
    idx = _index(records)
    print()
    print("=" * 112)
    print("E1b  APPENDIX  threshold replay (DESCRIPTIVE ONLY -- not an optimal-routing claim)")
    print("=" * 112)
    print("  rule: rho < tau -> scoped (A2);  rho >= tau -> post with the given fixed F")
    print("  %-8s%10s%10s%10s%16s" % ("tau", "scoped", "post", "R@50", "RER@50"))
    for tau in TAU_VALUES:
        r50 = 0.0
        rer = 0.0
        n_scoped = n_post = 0
        for rec in routing:
            qid = rec["qid"]
            rho = rec["actual_rho"]
            scoped = rho < tau
            arm = "A2_scoped" if scoped else "A3_post_F500"
            other = idx.get((qid, arm))
            if other is None:
                continue
            r50 += other["recall"]["50"]
            rer += other["efficiency"]["50"]
            if scoped:
                n_scoped += 1
            else:
                n_post += 1
        total = n_scoped + n_post
        if not total:
            continue
        print("  %-8.2f%10d%10d%10.4f%16.4f" % (
            tau, n_scoped, n_post, r50 / total, rer / total))
    print()
    print("  scoped 在本轮所有质量指标上都是上界，因此这张表必然指向 '全部 scoped'。")
    print("  真正的最优阈值需要把 scoped 检索成本、全局检索成本、作用域过滤成本")
    print("  与延迟/返回不足的权衡一起计入 —— 那是效率实验，不属于本轮。")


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
    args = parser.parse_args()

    if args.hf_offline:
        force_hf_offline()
    if args.quiet:
        quiet_logs()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    e1a_records, e1a_routing = load_e1a_records()
    e1a_idx = _index(e1a_records)
    post_qids = [r["qid"] for r in e1a_routing if r["measured_route"] == "post_filter"]
    print("=" * 112)
    print("E1b  fetch source for post-filter")
    print("=" * 112)
    print(f"  frozen E1a baseline : {len(e1a_records)} records / {len(e1a_routing)} queries")
    print(f"  post-routed queries : {len(post_qids)}")

    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import Executor, MemoryQuery, Planner
    from mandol.query.retriever_adapter import SmartSearchRetrieverAdapter

    root = find_snapshot_root(args.data_root)
    towers = load_all_towers(root, sample_id=args.sample)
    oracle = build_oracle(towers)
    rows = {r.qid: r for r in generate(oracle, towers) if r.gt_uids}

    by_tower: Dict[str, List[str]] = defaultdict(list)
    for qid in post_qids:
        tower = tower_of_query(oracle, rows[qid])
        if tower is None:
            raise SystemExit(f"{qid}: cross-tower, E1a should have excluded it")
        by_tower[tower].append(qid)

    new_records: List[Dict[str, Any]] = []
    consistency: List[str] = []

    for tower, qids in sorted(by_tower.items()):
        graph = SemanticGraph.load_graph(str(root / tower / args.sample))
        ctx = graph.constraint_context()
        multi = graph.get_multi_retriever()
        if multi is None:
            raise SystemExit(f"{tower}: no multi-retriever")
        universe = ctx.total_units
        planner = Planner(ctx)
        print(f"\n--- {tower}  N={universe}  {len(qids)} post-routed queries")

        for qid in qids:
            row = rows[qid]
            gt = set(row.gt_uids)
            query = MemoryQuery(semantic_text=row.semantic_text, constraints=row.constraint,
                                top_k=TOP_K, methods=CHANNELS, fusion=FUSION, rerank=RERANK)
            adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
            executor = Executor(ctx, adapter)

            # gate: the set phase must still reproduce the frozen GT
            set_phase = executor.run_set_phase(row.constraint)
            cand = set(ctx.uids_for_int_ids(set_phase.candidates.int_ids))
            if cand != gt:
                raise SystemExit(f"{qid}: candidate set != frozen GT")

            # consistency with the frozen E1a run
            plan = planner.plan(query)
            auto = executor.run(plan)
            measured = getattr(auto.routing, "value", str(auto.routing))
            frozen = next(r for r in e1a_routing if r["qid"] == qid)
            if measured != frozen["measured_route"]:
                consistency.append(
                    f"{qid}: measured {measured} != frozen {frozen['measured_route']}"
                )

            rho_actual = len(cand) / universe if universe else 0.0
            estimated_rho = float(getattr(plan, "estimated_selectivity", 0.0))
            fetch_current = int(getattr(plan, "over_fetch", 0) or TOP_K)
            # Same formula the production planner uses -- deliberately, so the only
            # thing that changes is the *input* rho, not the rule.
            fetch_measured = planner._over_fetch(TOP_K, rho_actual)

            routing_ctx = {
                "estimated_rho": estimated_rho,
                "estimated_route": getattr(plan.routing, "value", str(plan.routing)),
                "measured_route": measured,
                "routing_changed": bool(auto.routing_changed),
                "plan_over_fetch": fetch_current,
                "fetch_b_measured": fetch_measured,
                "actual_rho": rho_actual,
            }

            pool_b = _to_pairs(adapter.search(row.semantic_text, top_k=fetch_measured))
            survivors_b = [(u, s) for u, s in pool_b if u in cand]
            top_b = survivors_b[:TOP_K]
            new_records.append(_arm_row(
                qid, tower, row.category, "A1b_measured_fetch", top_b, gt, universe,
                candidate_size=len(cand), requested_fetch=fetch_measured,
                declared_fetch=fetch_measured,
                raw_pool_size=len(pool_b), eligible_survivors=len(survivors_b),
                executed_route=f"post(measured rho -> F={fetch_measured})",
                routing=routing_ctx,
            ))
            print(f"  {qid:16s} rho_act={rho_actual:.3f} est={estimated_rho:.3f}  "
                  f"fetch A1={fetch_current:4d} -> A1b={fetch_measured:4d}")

    # ---- assemble the comparison on the post subset ----------------------
    post_set = set(post_qids)
    comparison: List[Dict[str, Any]] = []
    for rec in new_records:
        comparison.append(rec)
    for arm in ("A1_auto", "A2_scoped", *(f"A3_post_F{f}" for f in A1C_DEPTHS)):
        for qid in post_qids:
            got = e1a_idx.get((qid, arm))
            if got is None:
                continue
            relabel = arm
            if arm.startswith("A3_post_F"):
                relabel = f"A1c_fixed_{arm.split('_')[-1]}"
            copy = dict(got)
            copy["arm"] = relabel
            copy["replayed_from"] = arm
            comparison.append(copy)

    arms = ["A1_auto", "A1b_measured_fetch"] + [f"A1c_fixed_F{f}" for f in A1C_DEPTHS] + ["A2_scoped"]
    have = {r["arm"] for r in comparison}
    arms = [a for a in arms if a in have]
    print_main(comparison, arms)
    print_per_query(comparison)

    print()
    print("  paired deltas (bootstrap 95% CI over the post-routed queries)")
    print("  %-26s%4s%11s%11s%9s%9s%9s" % (
        "pair / metric", "n", "mean", "median", "improved", "tied", "worsened"))
    for label, left, right in (
        ("A1b - A1  R@50", "A1b_measured_fetch", "A1_auto"),
        ("A1b - A1  RER@50", "A1b_measured_fetch", "A1_auto"),
        ("A1c(F200) - A1  R@50", "A1c_fixed_F200", "A1_auto"),
        ("A1b - A2  R@50", "A1b_measured_fetch", "A2_scoped"),
    ):
        metric = ("efficiency", "50") if "RER" in label else ("recall", "50")
        d = _paired_delta(
            [r for r in comparison if r["arm"] == left],
            [r for r in comparison if r["arm"] == right],
            metric,
        )
        if not d.get("n"):
            continue
        print("  %-26s%4d%11.4f%11.4f%9d%9d%9d   [%+.4f, %+.4f]%s" % (
            label, d["n"], d["mean_delta"], d["median_delta"],
            d["improved"], d["tied"], d["worsened"],
            d["ci95"][0], d["ci95"][1],
            "  CI excludes 0" if d["excludes_zero"] else ""))

    # ---- projected effect on the full 70 if A1b replaced A1's post path --
    a1_all = [r for r in e1a_records if r["arm"] == "A1_auto"]
    a2_all = {(r["qid"]): r for r in e1a_records if r["arm"] == "A2_scoped"}
    b_by_qid = {r["qid"]: r for r in comparison if r["arm"] == "A1b_measured_fetch"}
    base = sum(r["recall"]["50"] for r in a1_all) / len(a1_all)
    mixed = sum(
        (b_by_qid[r["qid"]] if r["qid"] in b_by_qid else r)["recall"]["50"]
        for r in a1_all
    ) / len(a1_all)
    print()
    print(f"  全 70 条投影：A1 现状 R@50 = {base:.4f}；"
          f"若 post 路径改用实测 rho 的 fetch = {mixed:.4f}  ({mixed - base:+.4f})")
    print(f"  （A2 全 scoped 上界 = "
          f"{sum(r['recall']['50'] for r in a2_all.values()) / len(a2_all):.4f}）")

    print_threshold_appendix(e1a_routing, e1a_records)

    if consistency:
        print("\n  WARN 与 E1a 冻结结果不一致：")
        for line in consistency[:10]:
            print("    " + line)

    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for rec in comparison:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({
        "post_queries": len(post_qids),
        "arms": arms,
        "macro": {arm: _macro([r for r in comparison if r["arm"] == arm]) for arm in arms},
        "projection_full70": {"A1": base, "A1_with_A1b_post": mixed},
        "consistency_warnings": consistency,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  wrote {out_dir}/records.jsonl, summary.json")
    return 0 if not consistency else 1


if __name__ == "__main__":
    raise SystemExit(main())
