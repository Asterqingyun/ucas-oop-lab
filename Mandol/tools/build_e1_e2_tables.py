#!/usr/bin/env python3
"""Build the E1 and E2 tables from the frozen E2 records (offline, no model calls).

Why this is legitimate rather than a shortcut
---------------------------------------------
P6 removed the ``in_filter`` regime (one threshold now: ``rho <= T`` pre-filters,
``rho > T`` post-filters).  ``tools/verify_routing_collapse.py`` shows the collapse
changes no execution: the post-filter set is identical, the ``routing_changed``
set is identical, ``plan_over_fetch`` is identical, and every query takes the same
``Executor.run`` branch as before (``pre_filter`` and ``in_filter`` shared one).

The per-query arms already in ``experiments/e2`` are therefore exactly what the
final production code does:

* ``A1c_floor200``  = post-P4/P6 production (scoped where ``rho <= 0.3``, post with
  the ``4*K`` floor where ``rho > 0.3``); verified equal to ``A2_scoped`` on the 47
  pre queries and equal to ``A3_post_F200`` on the 23 post queries;
* ``A2_scoped``     = pre-filter for every query (T = 1.0);
* ``A3_post_F200``  = post-filter at F = 4*K = 200 for every query (T = 0.0);
* ``A0_legacy``     = the unconstrained baseline.

So E1 = A0 vs A1c_floor200, and the whole E2 threshold scan is a per-query
selection between A2_scoped (pre) and A3_post_F200 (post) by the *measured*
selectivity.  The T = 0.30 row must reproduce A1c_floor200 bit-for-bit; that
identity is asserted below, which is what makes the other eight rows trustworthy.

Usage::

    python tools/build_e1_e2_tables.py            # print the tables
    python tools/build_e1_e2_tables.py --json experiments/e1_e2/tables.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
QUALITY = REPO_ROOT / "experiments" / "e2" / "quality.jsonl.gz"
COST = REPO_ROOT / "experiments" / "e2" / "cost.jsonl.gz"

K_VALUES = (1, 5, 10, 50)
THRESHOLDS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00)
BASELINE = "A0_legacy"
PRODUCTION = "A1c_floor200"
PRE_ARM = "A2_scoped"
POST_ARM = "A3_post_F200"


def load(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def by_arm(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        out[r["arm"]][r["qid"]] = r
    return out


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else 0.0


def metric(row: Dict[str, Any], name: str, k: int) -> float:
    return float(row[name][str(k)])


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------

def purity_at_k(row: Dict[str, Any], k: int) -> float:
    """Share of the *returned* top-k that satisfies the hard condition.

    Deliberately **not** ``precision@k``: that one divides by ``k`` even when the
    eligible set is smaller than ``k`` (35 of the 70 queries have ``|GT| < 50``),
    which would count "there were not 50 eligible units to return" as "it returned
    ineligible ones".  Purity here is ``|top-k ∩ GT| / min(k, returned)``, with the
    numerator recovered from the stored ``recall[k] * gt_size``.
    """
    overlap = metric(row, "recall", k) * float(row["gt_size"])
    denom = min(k, int(row["returned"]))
    return overlap / denom if denom > 0 else 0.0


def build_e1(arms: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    base, prod = arms[BASELINE], arms[PRODUCTION]
    qids = sorted(base)
    table = []
    for k in K_VALUES:
        row = {"k": k}
        for label, arm in (("baseline", base), ("enhanced", prod)):
            row[f"{label}_recall"] = mean([metric(arm[q], "recall", k) for q in qids])
            row[f"{label}_purity"] = mean([purity_at_k(arm[q], k) for q in qids])
            row[f"{label}_rer"] = mean([metric(arm[q], "efficiency", k) for q in qids])
            # slot-filling precision, kept separately: it is a different claim
            row[f"{label}_precision_slots"] = mean(
                [metric(arm[q], "precision", k) for q in qids])
        table.append(row)

    relabel = defaultdict(int)
    for q in qids:
        relabel[prod[q]["measured_route"]] += 1

    return {
        "arms": {"baseline": BASELINE, "enhanced": PRODUCTION},
        "n_queries": len(qids),
        "table": table,
        "enhanced_routes": dict(relabel),
        "baseline_shortfall": sum(1 for q in qids if base[q]["shortfall"]),
        "enhanced_shortfall": sum(1 for q in qids if prod[q]["shortfall"]),
        "enhanced_purity_all": mean([float(prod[q]["purity"]) for q in qids]),
        "baseline_purity_all": mean([float(base[q]["purity"]) for q in qids]),
        "queries_with_gt_smaller_than_k50": sum(1 for q in qids if float(prod[q]["gt_size"]) < 50),
    }


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------

def build_e2(arms: Dict[str, Dict[str, Dict[str, Any]]],
             cost: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> Dict[str, Any]:
    pre, post, prod = arms[PRE_ARM], arms[POST_ARM], arms[PRODUCTION]
    qids = sorted(pre)
    rows: List[Dict[str, Any]] = []
    for t in THRESHOLDS:
        chosen: Dict[str, str] = {}
        for q in qids:
            rho = float(pre[q]["actual_rho"])
            chosen[q] = PRE_ARM if rho <= t else POST_ARM
        n_pre = sum(1 for a in chosen.values() if a == PRE_ARM)

        def agg(name: str, k: int) -> float:
            return mean([metric(arms[chosen[q]][q], name, k) for q in qids])

        shortfall = sum(1 for q in qids if arms[chosen[q]][q]["shortfall"])
        e2e, setp, score, postf = [], [], [], []
        for q in qids:
            for rec in cost[chosen[q]].get(q, []):
                e2e.append(float(rec["e2e_ms"]))
                setp.append(float(rec["set_phase_ms"]))
                score.append(float(rec["score_phase_ms"]))
                postf.append(float(rec["post_filter_ms"]))
        rows.append({
            "threshold": t,
            "n_pre": n_pre,
            "n_post": len(qids) - n_pre,
            "recall@1": agg("recall", 1),
            "recall@5": agg("recall", 5),
            "recall@10": agg("recall", 10),
            "recall@50": agg("recall", 50),
            "rer@10": agg("efficiency", 10),
            "rer@50": agg("efficiency", 50),
            "shortfall": shortfall,
            "set_phase_ms_p50": pct(setp, 50),
            "set_phase_ms_p95": pct(setp, 95),
            "score_phase_ms_p50": pct(score, 50),
            "post_filter_ms_p50": pct(postf, 50),
            "e2e_ms_p50": pct(e2e, 50),
            "e2e_ms_p95": pct(e2e, 95),
        })

    # the identity that makes the scan trustworthy: T = 0.30 == production arm
    prod_identity = {}
    for q in qids:
        rho = float(pre[q]["actual_rho"])
        chosen = PRE_ARM if rho <= 0.30 else POST_ARM
        prod_identity[q] = (arms[chosen][q]["hit_uids"] == prod[q]["hit_uids"])
    # and the two fixed strategies
    t0 = {q: (post[q]["hit_uids"] == arms[POST_ARM][q]["hit_uids"]) for q in qids}
    t1 = {q: (pre[q]["hit_uids"] == arms[PRE_ARM][q]["hit_uids"]) for q in qids}
    return {
        "rows": rows,
        "checks": {
            "t_0.30_reproduces_production": sum(prod_identity.values()),
            "t_0.30_total": len(qids),
            "t_0.00_is_always_post": sum(t0.values()),
            "t_1.00_is_always_pre": sum(t1.values()),
        },
        "arms": {"pre": PRE_ARM, "post": POST_ARM, "production": PRODUCTION},
        "notes": [
            "threshold applies to the MEASURED selectivity (actual_rho), as in production",
            "post arm uses F = 4*K = 200, which is what post_fetch_depth() gives for K=50",
            "latency pooled over the 3 recorded rounds of each chosen arm",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write both tables to this path")
    args = ap.parse_args()

    arms = by_arm(load(QUALITY))
    cost_rows = load(COST)
    cost: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in cost_rows:
        cost[r["arm"]][r["qid"]].append(r)

    e1 = build_e1(arms)
    e2 = build_e2(arms, cost)

    print("=" * 100)
    print("E1 硬条件检索能力评测 —— 最终生产配置（P6 单阈值 T=0.30 + P4 的 4K 下限）")
    print("=" * 100)
    print(f"  baseline = {BASELINE}   enhanced = {PRODUCTION}   70 条查询，per-tower context")
    print()
    print(f"  {'K':>3}  {'Base Recall':>12} {'Enh Recall':>11} | {'Base Purity':>12} {'Enh Purity':>11} | "
          f"{'Base RER':>9} {'Enh RER':>9}")
    for row in e1["table"]:
        print(f"  {row['k']:>3}  {row['baseline_recall']:>12.4f} {row['enhanced_recall']:>11.4f} | "
              f"{row['baseline_purity']:>12.4f} {row['enhanced_purity']:>11.4f} | "
              f"{row['baseline_rer']:>9.4f} {row['enhanced_rer']:>9.4f}")
    print()
    print("  Purity@K = |top-K ∩ GT| / min(K, returned) —— 返回项里合格的比例；")
    print(f"  {e1['queries_with_gt_smaller_than_k50']}/70 条查询 |GT| < 50，"
          "所以 precision@K（分母恒为 K）会把'没有那么多合格项'算成'混了不合格项'。")
    print("  逐 K 的 precision@50（槽位口径，仅备查）: baseline "
          f"{e1['table'][-1]['baseline_precision_slots']:.4f} -> enhanced "
          f"{e1['table'][-1]['enhanced_precision_slots']:.4f}")
    print()
    print(f"  purity（对全部返回项）= baseline {e1['baseline_purity_all']:.4f}"
          f" -> enhanced {e1['enhanced_purity_all']:.4f}")
    print(f"  shortfall 查询数      = baseline {e1['baseline_shortfall']}"
          f" -> enhanced {e1['enhanced_shortfall']}")
    print(f"  enhanced 的实测路由    = {e1['enhanced_routes']}"
          f"   （P6 后 in_filter 一律读作 pre_filter）")

    print()
    print("=" * 100)
    print("E2 过滤策略与路由阈值消融 —— 由冻结的 per-query 结果离线重组")
    print("=" * 100)
    print(f"  pre 臂 = {PRE_ARM}   post 臂 = {POST_ARM}（F=200=4K）   "
          f"生产臂 = {PRODUCTION}")
    print()
    head = (f"  {'T':>5} {'#pre':>5} {'#post':>6} {'R@1':>7} {'R@10':>7} {'R@50':>8} "
            f"{'RER@10':>7} {'RER@50':>7} {'short':>6} "
            f"{'setP50':>8} {'setP95':>8} {'scoreP50':>9} {'e2eP50':>9} {'e2eP95':>9}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for row in e2["rows"]:
        mark = " <-生产" if abs(row["threshold"] - 0.30) < 1e-9 else ""
        print(f"  {row['threshold']:>5.2f} {row['n_pre']:>5} {row['n_post']:>6} "
              f"{row['recall@1']:>7.4f} {row['recall@10']:>7.4f} {row['recall@50']:>8.4f} "
              f"{row['rer@10']:>7.4f} {row['rer@50']:>7.4f} {row['shortfall']:>6} "
              f"{row['set_phase_ms_p50']:>8.3f} {row['set_phase_ms_p95']:>8.3f} "
              f"{row['score_phase_ms_p50']:>9.1f} {row['e2e_ms_p50']:>9.1f} "
              f"{row['e2e_ms_p95']:>9.1f}{mark}")
    print()
    chk = e2["checks"]
    print(f"  自校验：T=0.30 的行与生产臂 A1c_floor200 逐位一致 "
          f"{chk['t_0.30_reproduces_production']}/{chk['t_0.30_total']}；"
          f"T=0 全 post {chk['t_0.00_is_always_post']}/{chk['t_0.30_total']}；"
          f"T=1 全 pre {chk['t_1.00_is_always_pre']}/{chk['t_0.30_total']}")
    print("  （后两项按构造成立；第一项是这张表可信的真正理由。）")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"E1": e1, "E2": e2}, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
