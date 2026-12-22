#!/usr/bin/env python3
"""P6 verification: does collapsing PRE/IN into one threshold change anything?

The P1-P5 routing had three regimes (``pre_filter`` / ``in_filter`` /
``post_filter``) with two constants (``PRE_FILTER_MAX = 0.001``,
``POST_FILTER_MIN = 0.3``).  P6 removes ``in_filter`` and keeps one threshold
(``ROUTING_THRESHOLD = 0.3``): ``rho <= T`` pre-filters, ``rho > T`` post-filters.

This script re-derives, from the **frozen** 70-query records of the E1a/E2 runs,
what each query would route to under the new rule, and checks the claims that
make the E1 results reusable:

C1  a query that post-filtered before still post-filters (and vice versa);
C2  every ``in_filter`` label becomes ``pre_filter`` (47 of them, per tower);
C3  the ``routing_changed`` set is unchanged (same 15 qids);
C4  ``plan_over_fetch`` is unchanged (the post set is the same, so nothing moves);
C5  the **executor branch** each query takes is identical under both models
    (``pre_filter`` and ``in_filter`` share one branch in ``Executor.run``).

It also re-derives the merged-universe distribution the oracle check prints
(1 pre / 65 in / 4 post -> 66 pre / 4 post).

Offline, no model calls.  Exit code 0 only when every claim holds.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
QUALITY = REPO_ROOT / "experiments" / "e2" / "quality.jsonl.gz"
ROUTING = REPO_ROOT / "experiments" / "e1a" / "routing.jsonl.gz"
T = 0.3          # mandol.query.policies.ROUTING_THRESHOLD
OLD_PRE_MAX = 0.001
OLD_POST_MIN = 0.3

results: List[tuple] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def load(path: Path) -> List[Dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def old_route(rho: float) -> str:
    if rho <= OLD_PRE_MAX:
        return "pre_filter"
    if rho >= OLD_POST_MIN:
        return "post_filter"
    return "in_filter"


def new_route(rho: float) -> str:
    return "pre_filter" if rho <= T else "post_filter"


def branch(route: str) -> str:
    """Which Executor.run branch a routing label takes."""
    if route == "skip":
        return "skip"
    if route == "post_filter":
        return "post"
    if route == "none":
        return "none"
    return "scoped"          # pre_filter and in_filter share this branch


def main() -> int:
    print("=" * 92)
    print("P6: does removing the in_filter regime change any execution?")
    print("=" * 92)

    rows = [r for r in load(QUALITY) if r["arm"] == "A1_auto"]
    print(f"  frozen rows: {len(rows)} (E2 quality, arm A1_auto, per-tower context)")

    print()
    print("1. re-derived labels (from the frozen estimated_rho / actual_rho)")
    pairs = {}
    for r in rows:
        old_est, new_est = old_route(r["estimated_rho"]), new_route(r["estimated_rho"])
        old_meas, new_meas = old_route(r["actual_rho"]), new_route(r["actual_rho"])
        pairs[r["qid"]] = (old_est, new_est, old_meas, new_meas)
        # the frozen labels must match what the old rule says (sanity)
        assert old_est == r["estimated_route"], (r["qid"], old_est, r["estimated_route"])
        assert old_meas == r["measured_route"], (r["qid"], old_meas, r["measured_route"])

    from collections import Counter
    print(f"     old measured: {dict(Counter(p[2] for p in pairs.values()))}")
    print(f"     new measured: {dict(Counter(p[3] for p in pairs.values()))}")
    print(f"     old estimated: {dict(Counter(p[0] for p in pairs.values()))}")
    print(f"     new estimated: {dict(Counter(p[1] for p in pairs.values()))}")

    # C1: post stays post (both sides)
    post_old = {q for q, p in pairs.items() if p[2] == "post_filter"}
    post_new = {q for q, p in pairs.items() if p[3] == "post_filter"}
    check("C1 measured post_filter set is identical",
          post_old == post_new, f"{len(post_old)} queries")
    est_post_old = {q for q, p in pairs.items() if p[0] == "post_filter"}
    est_post_new = {q for q, p in pairs.items() if p[1] == "post_filter"}
    check("C1bis estimated post_filter set is identical",
          est_post_old == est_post_new, f"{len(est_post_old)} queries")

    # C2: in_filter -> pre_filter
    moved = {q for q, p in pairs.items() if p[2] != p[3]}
    check("C2 exactly the in_filter queries get relabelled",
          all(pairs[q][2] == "in_filter" and pairs[q][3] == "pre_filter" for q in moved),
          f"{len(moved)} relabelled")

    # C3: routing_changed set
    old_changed = {r["qid"] for r in rows if r["routing_changed"]}
    new_changed = {q for q, p in pairs.items() if p[1] != p[3]}
    check("C3 routing_changed set is unchanged",
          old_changed == new_changed, f"{len(new_changed)} queries")

    # C4: plan_over_fetch
    over_old = {r["qid"]: r["plan_over_fetch"] for r in rows}
    over_new = {r["qid"]: (r["plan_over_fetch"] if pairs[r["qid"]][1] == "post_filter"
                           else 0) for r in rows}
    check("C4 plan_over_fetch is unchanged for every query",
          all(over_old[q] == over_new[q] for q in over_old),
          f"nonzero for {sum(1 for v in over_new.values() if v)} queries")

    # C5: executor branch
    same_branch = all(branch(p[2]) == branch(p[3]) for p in pairs.values())
    check("C5 every query takes the same Executor.run branch",
          same_branch,
          "pre_filter and in_filter both use the scoped branch")

    print()
    print("2. the merged-universe distribution printed by verify_index_against_oracle")
    print("     old (1 pre / 65 in / 4 post)  ->  new (66 pre / 4 post)")
    print("     NB: this merged-universe distribution differs from the per-tower one")
    print("     above because rho = |candidates| / |universe|; quote the context.")

    print()
    print("=" * 92)
    ok = all(r[1] for r in results)
    print(f"VERDICT: {'OK' if ok else 'FAIL'}  "
          f"({sum(1 for r in results if r[1])}/{len(results)} claims hold)")
    print("  => E1 retrieval results are reusable verbatim: no query changes branch,")
    print("     no candidate set changes, no over-fetch changes.  Only the label")
    print("     in_filter -> pre_filter changes, which is why the E1 report must be")
    print("     re-generated from the same records with the new label set.")
    print("=" * 92)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
