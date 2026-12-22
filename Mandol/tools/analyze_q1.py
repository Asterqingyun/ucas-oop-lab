#!/usr/bin/env python3
"""Q1 analysis, read straight from the frozen records.

Two questions the headline table cannot answer on its own:

1. **How much of the loss is the adversarial-name-swap failure?**
   LoCoMo's category 5 is built by swapping the person's name in an otherwise
   ordinary question, so any question-only ``speaker`` condition must get it
   wrong.  Restricting to the four answerable categories shows the effect of the
   composite layer where the condition can actually be right.

2. **What if the system abstained on category 5?**
   ``category`` is a label the benchmark ships with the question, so this
   counterfactual is *allowed* but not deployable -- a real system is not told
   which questions are adversarial.  It is reported as a diagnostic upper bound
   on "how much the parser would gain if it never met a name-swap question".

Nothing is recomputed and no retrieval is run: the input is
``experiments/q1/records.jsonl.gz`` plus its manifest.

Usage::

    python tools/analyze_q1.py --records experiments/q1/records.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent

K_VALUES = (1, 5, 10, 50)
ANSWERABLE = ("AGGREGATION", "TEMPORAL", "OPEN_DOMAIN", "SIMPLE_FACT")
ADVERSARIAL = "ADVERSARIAL"


def load_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def index(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """``qid -> arm -> record``."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        out[rec["qid"]][rec["arm"]] = rec
    return out


def paired(by_qid, qids, arm_a: str, arm_b: str, k: int) -> Dict[str, Any]:
    a = [by_qid[q][arm_a]["recall"][str(k)] for q in qids]
    b = [by_qid[q][arm_b]["recall"][str(k)] for q in qids]
    deltas = [y - x for x, y in zip(a, b)]
    improved = sum(1 for d in deltas if d > 1e-12)
    worsened = sum(1 for d in deltas if d < -1e-12)
    return {
        "n": len(qids),
        "A0": statistics.fmean(a) if a else 0.0,
        "A1": statistics.fmean(b) if b else 0.0,
        "delta": statistics.fmean(deltas) if deltas else 0.0,
        "improved": improved,
        "tied": len(qids) - improved - worsened,
        "worsened": worsened,
    }


def print_row(label: str, stats: Dict[str, Any]) -> None:
    print(f"  {label:26s} {stats['n']:4d}  {stats['A0']:8.4f}  {stats['A1']:8.4f}  "
          f"{stats['delta']:+8.4f}  {stats['improved']:4d}  {stats['tied']:4d}  "
          f"{stats['worsened']:4d}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", default=str(REPO_ROOT / "experiments" / "q1"
                                                 / "records.jsonl.gz"))
    args = parser.parse_args()

    records = load_records(Path(args.records))
    by_qid = index(records)
    categories = {q: arms["A0_legacy"]["category"] for q, arms in by_qid.items()}
    all_qids = sorted(by_qid, key=lambda q: int(q))
    answerable = [q for q in all_qids if categories[q] in ANSWERABLE]
    adversarial = [q for q in all_qids if categories[q] == ADVERSARIAL]

    print("=" * 92)
    print("Q1 analysis -- A1_parser vs A0_legacy, split by whether the condition can be right")
    print("=" * 92)
    print(f"  records: {len(records)}  queries: {len(all_qids)}  "
          f"answerable: {len(answerable)}  adversarial: {len(adversarial)}")
    print()
    print("  " + f"{'subset / K':26s} {'n':>4s}  {'A0':>8s}  {'A1':>8s}  {'delta':>8s}  "
          f"{'impr':>4s}  {'tied':>4s}  {'wors':>4s}")
    print("  " + "-" * 84)
    for label, qids in (("all", all_qids),
                        ("answerable (cat 1-4)", answerable),
                        ("adversarial (cat 5)", adversarial)):
        for k in K_VALUES:
            stats = paired(by_qid, qids, "A0_legacy", "A1_parser", k)
            print_row(f"{label}  R@{k}", stats)
        print()

    # ---- counterfactual: abstain on adversarial ---------------------------
    print("-" * 92)
    print("counterfactual: abstain on category 5 (uses a label the benchmark ships)")
    print("-" * 92)
    print("  A1_counterfactual = A0_legacy on cat 5, A1_parser everywhere else.")
    print("  Not deployable: a real system is not told which questions are adversarial.")
    print()
    print("  " + f"{'K':26s} {'n':>4s}  {'A0':>8s}  {'A1cf':>8s}  {'delta':>8s}  "
          f"{'impr':>4s}  {'tied':>4s}  {'wors':>4s}")
    print("  " + "-" * 84)
    for k in K_VALUES:
        a0 = [by_qid[q]["A0_legacy"]["recall"][str(k)] for q in all_qids]
        cf = [by_qid[q]["A0_legacy"]["recall"][str(k)] if categories[q] == ADVERSARIAL
              else by_qid[q]["A1_parser"]["recall"][str(k)] for q in all_qids]
        deltas = [y - x for x, y in zip(a0, cf)]
        improved = sum(1 for d in deltas if d > 1e-12)
        worsened = sum(1 for d in deltas if d < -1e-12)
        print_row(f"R@{k}", {"n": len(all_qids), "A0": statistics.fmean(a0),
                             "A1": statistics.fmean(cf),
                             "delta": statistics.fmean(deltas),
                             "improved": improved,
                             "tied": len(all_qids) - improved - worsened,
                             "worsened": worsened})

    # ---- the weak-condition arm, for comparison ---------------------------
    print()
    print("-" * 92)
    print("weak condition (memory_level = L0) as the non-destructive reference")
    print("-" * 92)
    print("  " + f"{'subset / K':26s} {'n':>4s}  {'A0':>8s}  {'weak':>8s}  {'delta':>8s}  "
          f"{'impr':>4s}  {'tied':>4s}  {'wors':>4s}")
    print("  " + "-" * 84)
    for label, qids in (("all", all_qids), ("answerable (cat 1-4)", answerable)):
        for k in K_VALUES:
            print_row(f"{label}  R@{k}",
                      paired(by_qid, qids, "A0_legacy", "A_weak_L0", k))
        print()

    # ---- coverage view ---------------------------------------------------
    print("-" * 92)
    print("all-evidence coverage (the whole annotated evidence set retrieved)")
    print("-" * 92)
    arms = ("A0_legacy", "A1_parser", "A_weak_L0", "A_oracle_scope")
    print("  " + f"{'arm':18s} {'subset':22s} {'n':>4s}  {'cov@10':>8s}  {'cov@50':>8s}")
    print("  " + "-" * 62)
    for arm in arms:
        for label, qids in (("all", all_qids), ("answerable", answerable),
                            ("adversarial", adversarial)):
            if not qids:
                continue
            c10 = statistics.fmean([by_qid[q][arm]["all_gt_in_topk"]["10"] for q in qids])
            c50 = statistics.fmean([by_qid[q][arm]["all_gt_in_topk"]["50"] for q in qids])
            print(f"  {arm:18s} {label:22s} {len(qids):4d}  {c10:8.4f}  {c50:8.4f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
