#!/usr/bin/env python3
"""Macro average across the confirmation sessions (read from the frozen records).

The work order asked for per-session conclusions first and only then a three-session
macro -- and explicitly *not* one pooled score that swallows the sessions.
conv-26 is kept separate: it is the development set.

The macro here is an unweighted mean over **sessions** (each session weighs the
same regardless of its QA count), reported next to the per-session numbers so the
difference between "session mean" and "pooled" is visible.

Usage::

    python tools/aggregate_confirmation.py --records-dir experiments/q1_confirm
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
K_VALUES = (1, 5, 10, 50)
ARMS = ("A0_legacy", "A1_parser", "A_weak_L0", "A_oracle_scope")
ANSWERABLE = ("AGGREGATION", "TEMPORAL", "OPEN_DOMAIN", "SIMPLE_FACT")


def load(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def session_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)
    out: Dict[str, Any] = {"n": len(by_arm["A0_legacy"]), "arms": {}, "buckets": {}}
    for arm in ARMS:
        rows = by_arm[arm]
        out["arms"][arm] = {
            f"R@{k}": statistics.fmean(r["recall"][str(k)] for r in rows)
            for k in K_VALUES
        }
        out["arms"][arm]["MRR"] = statistics.fmean(r["mrr"] for r in rows)
    a0 = {r["qid"]: r for r in by_arm["A0_legacy"]}
    a1 = {r["qid"]: r for r in by_arm["A1_parser"]}
    for k in K_VALUES:
        deltas = [a1[q]["recall"][str(k)] - a0[q]["recall"][str(k)] for q in a0]
        out[f"delta_R@{k}"] = statistics.fmean(deltas)
        out[f"improved_R@{k}"] = sum(1 for d in deltas if d > 1e-12)
        out[f"worsened_R@{k}"] = sum(1 for d in deltas if d < -1e-12)
    for bucket in ("triggered_kept", "triggered_evicted", "abstain"):
        qids = [q for q in a0 if a0[q]["bucket"] == bucket]
        if not qids:
            continue
        out["buckets"][bucket] = {
            "n": len(qids),
            "A0_R@10": statistics.fmean(a0[q]["recall"]["10"] for q in qids),
            "A1_R@10": statistics.fmean(a1[q]["recall"]["10"] for q in qids),
            "A0_R@50": statistics.fmean(a0[q]["recall"]["50"] for q in qids),
            "A1_R@50": statistics.fmean(a1[q]["recall"]["50"] for q in qids),
        }
    # eviction by category
    cats = Counter()
    evicted_cats = Counter()
    for q, r in a1.items():
        cats[a0[q]["category"]] += 1
        if r["evicted"]:
            evicted_cats[a0[q]["category"]] += 1
    out["eviction_by_category"] = {
        c: {"n": cats[c], "evicted": evicted_cats.get(c, 0)} for c in sorted(cats)
    }
    # retention
    units_total = sum(r["gt_size"] for r in by_arm["A1_parser"])
    units_kept = sum(r["gt_size"] - r["gt_outside_candidates"] for r in by_arm["A1_parser"])
    triggered = [r for r in by_arm["A1_parser"] if not r["abstain"]]
    out["retention"] = {
        "questions_all_evidence_kept": sum(
            1 for r in triggered if not r["evicted"]),
        "questions_triggered": len(triggered),
        "units_kept": units_kept,
        "units_total": units_total,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records-dir", default=str(REPO_ROOT / "experiments" / "q1_confirm"))
    args = parser.parse_args()

    directory = Path(args.records_dir)
    sessions = sorted(p.name for p in directory.iterdir()
                      if p.is_dir() and (p / "records.jsonl.gz").is_file())
    summaries = {}
    for name in sessions:
        summaries[name] = session_summary(load(directory / name / "records.jsonl.gz"))

    print("=" * 96)
    print("confirmation sessions -- per session, then the session macro")
    print("=" * 96)
    print(f"  {'session':10s} {'n':>5s} " +
          "".join(f"{'A0 R@'+str(k):>10s}" for k in K_VALUES) +
          "".join(f"{'A1 R@'+str(k):>10s}" for k in K_VALUES))
    for name, s in summaries.items():
        print(f"  {name:10s} {s['n']:5d} " +
              "".join(f"{s['arms']['A0_legacy'][f'R@{k}']:10.4f}" for k in K_VALUES) +
              "".join(f"{s['arms']['A1_parser'][f'R@{k}']:10.4f}" for k in K_VALUES))

    print()
    print(f"  {'session':10s} " + "".join(f"{'dR@'+str(k):>10s}" for k in K_VALUES) +
          f"{'impr@50':>9s}{'wors@50':>9s}")
    for name, s in summaries.items():
        print(f"  {name:10s} " +
              "".join(f"{s[f'delta_R@{k}']:+10.4f}" for k in K_VALUES) +
              f"{s['improved_R@50']:9d}{s['worsened_R@50']:9d}")

    print()
    print("  session macro (each session weighs the same, NOT a pooled score):")
    for k in K_VALUES:
        macro_a0 = statistics.fmean(s["arms"]["A0_legacy"][f"R@{k}"] for s in summaries.values())
        macro_a1 = statistics.fmean(s["arms"]["A1_parser"][f"R@{k}"] for s in summaries.values())
        macro_d = statistics.fmean(s[f"delta_R@{k}"] for s in summaries.values())
        signs = ",".join("+" if s[f"delta_R@{k}"] > 0 else "-" for s in summaries.values())
        print(f"    R@{k:<3d}  A0 {macro_a0:.4f}   A1 {macro_a1:.4f}   "
              f"delta {macro_d:+.4f}   per-session signs: {signs}")

    print()
    print("  attribution buckets, per session (R@10 / R@50):")
    for name, s in summaries.items():
        parts = []
        for bucket in ("triggered_kept", "triggered_evicted", "abstain"):
            b = s["buckets"].get(bucket)
            if not b:
                continue
            parts.append(f"{bucket}={b['n']} "
                         f"({b['A1_R@10'] - b['A0_R@10']:+.4f} / "
                         f"{b['A1_R@50'] - b['A0_R@50']:+.4f})")
        print(f"    {name:10s} " + "  ".join(parts))

    print()
    print("  eviction by category (evicted / n):")
    for name, s in summaries.items():
        cats = s["eviction_by_category"]
        parts = [f"{c}={v['evicted']}/{v['n']}" for c, v in cats.items()]
        print(f"    {name:10s} " + "  ".join(parts))

    print()
    print("  evidence retention:")
    for name, s in summaries.items():
        r = s["retention"]
        print(f"    {name:10s} questions all-kept {r['questions_all_evidence_kept']}/"
              f"{r['questions_triggered']} = "
              f"{r['questions_all_evidence_kept'] / r['questions_triggered']:.4f}   "
              f"units {r['units_kept']}/{r['units_total']} = "
              f"{r['units_kept'] / r['units_total']:.4f}")

    out = Path(directory) / "session_macro.json"
    out.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
