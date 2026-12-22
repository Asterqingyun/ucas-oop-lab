#!/usr/bin/env python3
"""Q2 aggregation: per session, then the session macro (conv-26 kept separate).

Reads the frozen ``experiments/q2/<session>/records.jsonl.gz`` files and prints
the tables the work order asked for:

* accuracy per arm per K, with category 1-4 and category 5 split out;
* paired improved / tied / worsened for A1_parser vs A0_legacy, per session and K;
* attribution: wrong answers split into "evidence never reached the context"
  and "the context had it and the reader still missed it";
* a session macro across the confirmation sessions (each session weighs the same),
  with conv-26 shown separately as the development set.

Usage::

    python tools/aggregate_q2.py --records-dir experiments/q2
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV = "conv-26"
K_ORDER = (1, 10, 50)


def load(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def acc(rows: Sequence[Dict[str, Any]]) -> float:
    return (sum(1 for r in rows if r["judge_correct"]) / len(rows)) if rows else 0.0


def session_block(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in sorted({r["k"] for r in records}):
        rows_k = [r for r in records if r["k"] == k]
        a0 = {r["qid"]: r for r in rows_k if r["arm"] == "A0_legacy"}
        a1 = {r["qid"]: r for r in rows_k if r["arm"] == "A1_parser"}
        common = sorted(set(a0) & set(a1), key=lambda q: int(q))
        improved = sum(1 for q in common if a1[q]["judge_correct"] and not a0[q]["judge_correct"])
        worsened = sum(1 for q in common if a0[q]["judge_correct"] and not a1[q]["judge_correct"])
        out[k] = {
            "n": len(common),
            "A0": acc(list(a0.values())), "A1": acc(list(a1.values())),
            "A0_cat1_4": acc([r for r in a0.values() if r["category"] != 5]),
            "A1_cat1_4": acc([r for r in a1.values() if r["category"] != 5]),
            "A0_cat5": acc([r for r in a0.values() if r["category"] == 5]),
            "A1_cat5": acc([r for r in a1.values() if r["category"] == 5]),
            "improved": improved, "worsened": worsened,
            "tied": len(common) - improved - worsened,
            "A1_ev_missing": sum(1 for r in a1.values() if r["attribution"] == "evidence_missing"),
            "A1_ev_missing_correct": sum(1 for r in a1.values()
                                         if r["attribution"] == "evidence_missing"
                                         and r["judge_correct"]),
            "A1_ev_present": sum(1 for r in a1.values()
                                 if r["attribution"] == "evidence_in_context"),
            "A1_ev_present_wrong": sum(1 for r in a1.values()
                                       if r["attribution"] == "evidence_in_context"
                                       and not r["judge_correct"]),
            "oracle": acc([r for r in rows_k if r["arm"] == "A_oracle_scope"]),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records-dir", default=str(REPO_ROOT / "experiments" / "q2"))
    args = parser.parse_args()

    directory = Path(args.records_dir)
    sessions = sorted(p.name for p in directory.iterdir()
                      if p.is_dir() and (p / "records.jsonl.gz").is_file())
    blocks = {s: session_block(load(directory / s / "records.jsonl.gz")) for s in sessions}
    confirm = [s for s in sessions if s != DEV]
    dev = [s for s in sessions if s == DEV]

    print("=" * 100)
    print("Q2 answer accuracy by session / arm / K   (config frozen on conv-26 only)")
    print("=" * 100)
    for group, label in ((dev, "development"), (confirm, "confirmation")):
        if not group:
            continue
        print(f"\n  [{label}]")
        print(f"  {'session':10s} {'K':>4s} {'n':>5s} {'A0':>8s} {'A1':>8s} "
              f"{'A0 cat1-4':>10s} {'A1 cat1-4':>10s} {'A0 cat5':>8s} {'A1 cat5':>8s} "
              f"{'oracle':>8s}")
        for s in group:
            for k in K_ORDER:
                b = blocks[s].get(k)
                if not b:
                    continue
                print(f"  {s:10s} {k:4d} {b['n']:5d} {b['A0']:8.4f} {b['A1']:8.4f} "
                      f"{b['A0_cat1_4']:10.4f} {b['A1_cat1_4']:10.4f} "
                      f"{b['A0_cat5']:8.4f} {b['A1_cat5']:8.4f} {b['oracle']:8.4f}")

    print()
    print("  paired A1_parser vs A0_legacy:")
    print(f"  {'session':10s} {'K':>4s} {'improved':>9s} {'tied':>6s} {'worsened':>9s} "
          f"{'delta':>8s}")
    for s in sessions:
        for k in K_ORDER:
            b = blocks[s].get(k)
            if not b:
                continue
            print(f"  {s:10s} {k:4d} {b['improved']:9d} {b['tied']:6d} {b['worsened']:9d} "
                  f"{b['A1'] - b['A0']:+8.4f}")

    print()
    print("  where the wrong answers come from (A1_parser):")
    print(f"  {'session':10s} {'K':>4s} {'ev-missing':>11s} {'(correct)':>10s} "
          f"{'ev-present':>11s} {'(wrong)':>9s}")
    for s in sessions:
        for k in K_ORDER:
            b = blocks[s].get(k)
            if not b:
                continue
            print(f"  {s:10s} {k:4d} {b['A1_ev_missing']:11d} "
                  f"{b['A1_ev_missing_correct']:10d} {b['A1_ev_present']:11d} "
                  f"{b['A1_ev_present_wrong']:9d}")

    if confirm:
        print()
        print("  session macro over the confirmation sessions "
              "(each session weighs the same; conv-26 excluded):")
        for k in K_ORDER:
            rows = [blocks[s][k] for s in confirm if k in blocks[s]]
            if not rows:
                continue
            d_a0 = statistics.fmean(r["A0"] for r in rows)
            d_a1 = statistics.fmean(r["A1"] for r in rows)
            delta = statistics.fmean(r["A1"] - r["A0"] for r in rows)
            signs = ",".join("+" if r["A1"] - r["A0"] > 0 else
                             ("-" if r["A1"] - r["A0"] < 0 else "0") for r in rows)
            print(f"    K={k:<3d} A0 {d_a0:.4f}  A1 {d_a1:.4f}  delta {delta:+.4f}  "
                  f"signs {signs}")

    out = directory / "q2_macro.json"
    out.write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
