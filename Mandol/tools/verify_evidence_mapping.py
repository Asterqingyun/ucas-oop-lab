#!/usr/bin/env python3
"""V1 — verify that LoCoMo ``qa[].evidence`` can be resolved to memory units.

Motivation
----------
Earlier in the project we concluded that a retrieval metric (Recall@K / nDCG)
could not be computed on the original LoCoMo split, because the answers are free
text and there is no "which memories should have been returned" annotation.  We
therefore planned to report QA accuracy only on the original dataset.

Inspecting the shipped artifact changed that: every ``L0_Observation`` unit
carries ``raw_data.dialogue_id`` (e.g. ``"D11:1"``), which is the *same* token
space as LoCoMo's ``qa[].evidence`` entries.  If the mapping is near-total, then
the original split *can* support Recall@K, because ground truth becomes
"the L0 units whose dialogue_id is in evidence".

This script measures exactly that, so the decision is based on a number rather
than on a guess.

Output
------
* token-level hit rate  -- evidence tokens that resolve to a real unit
* question-level completeness -- questions whose *entire* evidence set resolves
* per-category breakdown (adversarial questions have no positive answer)
* optional ground-truth dump for downstream Recall@K

Usage
-----
    python tools/verify_evidence_mapping.py --data-root <snapshot> --sample conv-26
    python tools/verify_evidence_mapping.py --sample conv-26 --dump-gt gt.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# LoCoMo category ids -> readable names (mirrors LoCoMoCategory IntEnum)
CATEGORY_NAMES = {
    1: "AGGREGATION",
    2: "TEMPORAL",
    3: "OPEN_DOMAIN",
    4: "SIMPLE_FACT",
    5: "ADVERSARIAL",
}

# A question is considered resolvable when at least this share of its evidence
# tokens can be mapped.  1.0 == all-or-nothing.
DEFAULT_MIN_COVERAGE = 0.9


def find_snapshot_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit)
        if not root.is_dir():
            raise SystemExit(f"--data-root is not a directory: {root}")
        return root
    for base in [REPO_ROOT.parent, REPO_ROOT, REPO_ROOT.parent.parent]:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            if ".git" in dirpath or "node_modules" in dirpath:
                continue
            if len(Path(dirpath).relative_to(base).parts) > 3:
                dirnames[:] = []
                continue
            if "locomo10.json" in filenames and "hierarchical_content" in dirnames:
                return Path(dirpath)
    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def load_json(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_l0_dialogue_ids(root: Path, sample_id: str) -> Tuple[Dict[str, str], List[str]]:
    """Return ``{dialogue_id: unit_uid}`` for the L0 layer, plus duplicates."""
    meta_path = root / "hierarchical_content" / sample_id / "semantic_map_data" / "semantic_map_meta.json"
    meta = load_json(meta_path)

    spaces = meta.get("memory_spaces") or {}
    units = meta.get("memory_units_meta") or {}

    # Pick every L0_* space (the artifact has exactly one: L0_Observation).
    l0_uids: List[str] = []
    for name, payload in spaces.items():
        if isinstance(payload, dict) and str(name).startswith("L0_"):
            l0_uids.extend(payload.get("unit_uids") or [])

    mapping: Dict[str, str] = {}
    duplicates: List[str] = []
    for uid in l0_uids:
        raw = (units.get(uid) or {}).get("raw_data") or {}
        did = raw.get("dialogue_id") or raw.get("original_dialogue_id")
        if not did:
            continue
        did = str(did).strip()
        if did in mapping and mapping[did] != uid:
            duplicates.append(did)
        mapping[did] = uid
    return mapping, duplicates


def split_evidence(value: object) -> List[str]:
    """Normalise one ``evidence`` entry into individual ``D<session>:<turn>`` tokens.

    LoCoMo is *mostly* a flat list of clean tokens, but a few entries pack two
    references into one string (``"D8:6;D9:17"``).  Splitting on ``;``/``,`` keeps
    those from being counted as misses, which would understate the hit rate.
    """
    if value is None:
        return []
    raw = str(value).strip()
    if not raw:
        return []
    tokens: List[str] = []
    for chunk in re.split(r"[;,]", raw):
        token = chunk.strip().replace(" ", "")
        if token:
            tokens.append(token)
    return tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sample", default="conv-26")
    ap.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE,
                    help="question counts as resolvable when this share of its evidence maps")
    ap.add_argument("--dump-gt", default=None, metavar="PATH",
                    help="write {question, category, evidence, gt_uids} JSONL here")
    args = ap.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")

    locomo = load_json(root / "locomo10.json")
    sample = next((s for s in locomo if s.get("sample_id") == args.sample), None)
    if sample is None:
        raise SystemExit(f"sample {args.sample!r} not found in locomo10.json")

    did_to_uid, dup_ids = load_l0_dialogue_ids(root, args.sample)
    print(f"L0 units with dialogue_id : {len(did_to_uid)}"
          f"{f'  (!! {len(dup_ids)} duplicated)' if dup_ids else '  (all unique)'}")

    qa = sample.get("qa") or []
    print(f"QA items                   : {len(qa)}")

    token_total = token_hit = 0
    per_cat_total: Counter = Counter()
    per_cat_full: Counter = Counter()
    per_cat_tokens: Counter = Counter()
    per_cat_token_hits: Counter = Counter()
    unresolved_tokens: Counter = Counter()
    missing_evidence: List[int] = []
    gt_rows: List[Dict[str, object]] = []

    for idx, item in enumerate(qa):
        ev = item.get("evidence")
        if isinstance(ev, str):
            ev_list = split_evidence(ev)
        elif isinstance(ev, Sequence) and not isinstance(ev, (bytes, bytearray)):
            ev_list = []
            for t in ev:
                ev_list.extend(split_evidence(t))
        else:
            ev_list = []

        cat = item.get("category")
        cat = int(cat) if isinstance(cat, (int, float, str)) and str(cat).isdigit() else -1
        cat_name = CATEGORY_NAMES.get(cat, f"UNKNOWN({cat})")

        if not ev_list:
            missing_evidence.append(idx)
            continue

        hits = [t for t in ev_list if t in did_to_uid]
        token_total += len(ev_list)
        token_hit += len(hits)
        per_cat_total[cat_name] += 1
        per_cat_tokens[cat_name] += len(ev_list)
        per_cat_token_hits[cat_name] += len(hits)
        if len(hits) == len(ev_list):
            per_cat_full[cat_name] += 1
        else:
            for t in ev_list:
                if t not in did_to_uid:
                    unresolved_tokens[t] += 1

        gt_uids = [did_to_uid[t] for t in hits]
        gt_rows.append({
            "qid": idx,
            "question": item.get("question"),
            "category": cat,
            "category_name": cat_name,
            "evidence": ev_list,
            "gt_uids": gt_uids,
            "coverage": len(hits) / len(ev_list),
        })

    answered = len(qa) - len(missing_evidence)

    print()
    print("=" * 76)
    print("evidence -> L0 unit mapping")
    print("=" * 76)
    rate = (token_hit / token_total) if token_total else 0.0
    print(f"  evidence tokens           : {token_total}")
    print(f"  resolved tokens           : {token_hit}   ({rate * 100:.1f}%)")
    print(f"  unresolved                : {token_total - token_hit}")
    if unresolved_tokens:
        print(f"    most common unresolved  : {dict(unresolved_tokens.most_common(5))}")
    print(f"  QA with empty evidence    : {len(missing_evidence)}"
          f"{'  (adversarial: no positive answer)' if missing_evidence else ''}")
    print(f"  QA considered             : {answered}")

    print()
    print("  per-category (share of questions whose evidence fully resolves)")
    print(f"    {'category':14s} {'questions':>10s} {'full':>6s} {'tokens':>8s} {'hit':>6s} {'rate':>7s}")
    for name in sorted(per_cat_total, key=lambda n: -per_cat_total[n]):
        tot = per_cat_total[name]
        full = per_cat_full[name]
        tk = per_cat_tokens[name]
        hit = per_cat_token_hits[name]
        print(f"    {name:14s} {tot:10d} {full:6d} {tk:8d} {hit:6d} {(hit / tk * 100 if tk else 0):6.1f}%")

    # --- decision -----------------------------------------------------------
    print()
    print("=" * 76)
    print("VERDICT")
    print("=" * 76)
    verdict_fail = False
    if dup_ids:
        print(f"  !! {len(dup_ids)} dialogue_id value(s) map to more than one unit; "
              "evidence is no longer unambiguous")
        verdict_fail = True
    else:
        print("  OK   dialogue_id is 1:1 with L0 units (no ambiguity)")

    if rate >= args.min_coverage:
        print(f"  OK   token hit rate {rate * 100:.1f}% >= {args.min_coverage * 100:.0f}%")
        print("  => the original split CAN carry Recall@K: ground truth is")
        print("     {L0 units whose dialogue_id appears in qa.evidence}.")
        print("     Recommendation: restore Recall@K on the original dataset (supersedes the")
        print("     earlier decision to report QA accuracy only).")
    else:
        print(f"  !! token hit rate {rate * 100:.1f}% < {args.min_coverage * 100:.0f}%")
        print("  => evidence is NOT reliably resolvable; keep QA accuracy as the only")
        print("     metric on the original split.")
        verdict_fail = True

    if args.dump_gt:
        out = Path(args.dump_gt)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in gt_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n  ground truth written: {out}  ({len(gt_rows)} rows)")

    return 1 if verdict_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
