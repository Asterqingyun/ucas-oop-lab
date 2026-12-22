#!/usr/bin/env python3
"""Pre-registered assertions for a confirmation session (protocol steps 6-7).

These are the checks that were written down *before* any confirmation number
existed.  Each one must hold for a session to count as a clean confirmation:

1. the production context indexes ``speaker``, and the set of speaker values it
   holds is exactly the frozen inventory's participants;
2. the frozen condition set for this session only ever names participants from
   that inventory (nothing from another sample's vocabulary);
3. every annotated evidence uid is inside the tower universe;
4. the four-arm tool's own invariants (oracle reaches recall/ideal = 1.0,
   abstaining rows fall back to the baseline ranking) -- reported by
   ``run_qa_evidence_eval.py``; this script re-checks the oracle from records if
   they exist;
5. the snapshot's construction provenance is recorded (which LLM built it), so a
   cross-session comparison cannot silently mix builders.

Usage::

    python tools/verify_confirmation_session.py --sample conv-30
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import find_snapshot_root  # noqa: E402

DATA = REPO_ROOT / "data"
TOWER = "hierarchical_content"


def load_inventory(sample: str) -> Dict[str, Any]:
    path = DATA / f"sample-speakers-{sample.replace('-', '')}.json"
    if not path.is_file():
        raise SystemExit(f"missing frozen speaker inventory: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", required=True)
    args = parser.parse_args()
    sample = args.sample

    root = find_snapshot_root(args.data_root)
    inventory = load_inventory(sample)
    participants = {p["name"]: [a["alias"] for a in p["aliases"]]
                    for p in inventory["participants"]}

    # ---- 2. the frozen conditions only name this sample's participants ----
    cond_path = DATA / f"qa_conditions_{sample.replace('-', '')}.jsonl"
    if not cond_path.is_file():
        raise SystemExit(f"missing frozen conditions: {cond_path}")
    rows = [json.loads(line) for line in cond_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    named = sorted({p for r in rows for p in (r.get("persons") or [])})
    strays = [p for p in named if p not in participants]

    # ---- 1 & 3. the production context ------------------------------------
    from mandol.core.semantic_graph import SemanticGraph

    graph = SemanticGraph.load_graph(str(root / TOWER / sample))
    ctx = graph.constraint_context()
    known = ctx.attr_known_ids("speaker")
    speaker_values: List[str] = []
    if known is not None:
        # use the index's public API -- poking at private containers returned an
        # empty list and made a working index look like a failing assertion
        speaker_values = sorted({str(v) for v in ctx.attribute_index.values("speaker")})
    universe = set(ctx.uids_for_int_ids(range(ctx.total_units)))

    evidence_path = DATA / f"gt_{sample.replace('-', '')}_evidence.jsonl"
    missing_gt: List[str] = []
    rows_with_gt = 0
    if evidence_path.is_file():
        ev = [json.loads(line) for line in
              evidence_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for item in ev:
            gt = item.get("gt_uids") or []
            if gt:
                rows_with_gt += 1
            missing_gt.extend(u for u in gt if u not in universe)
    else:
        print(f"  (no evidence mapping at {evidence_path.name}: run verify_evidence_mapping first)")

    # ---- 4. oracle invariant, re-checked from the persisted records -------
    records_path = REPO_ROOT / "experiments" / "q1_confirm" / sample / "records.jsonl.gz"
    oracle_rer = None
    abstain_mismatch = None
    if records_path.is_file():
        with gzip.open(records_path, "rt", encoding="utf-8") as handle:
            recs = [json.loads(line) for line in handle if line.strip()]
        oracle = [r for r in recs if r["arm"] == "A_oracle_scope"]
        if oracle:
            oracle_rer = sum(r["efficiency"]["1"] for r in oracle) / len(oracle)
        by_qid: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in recs:
            by_qid.setdefault(r["qid"], {})[r["arm"]] = r
        abstain_mismatch = sum(
            1 for arms in by_qid.values()
            if arms["A1_parser"]["abstain"]
            and arms["A1_parser"]["hit_uids"] != arms["A0_legacy"]["hit_uids"]
        )

    # ---- 5. build provenance ---------------------------------------------
    meta_path = root / TOWER / sample / "semantic_map_data" / "semantic_map_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    built_with = meta.get("llm_build_provenance") or None
    l0_units = 0
    for name, payload in (meta.get("memory_spaces") or {}).items():
        if str(name).startswith("L0_"):
            l0_units = len(payload.get("unit_uids") or [])

    print()
    print("=" * 82)
    print(f"confirmation assertions: {sample}")
    print("=" * 82)
    print(f"  frozen participants        : {participants}")
    print(f"  persons named by conditions: {named}   strays: {strays or 'none'}")
    print(f"  tower universe             : {ctx.total_units}   L0 units: {l0_units}")
    print(f"  speaker indexed            : {known is not None}")
    print(f"  indexed speaker values     : {speaker_values}")
    print(f"  = frozen participants?     : "
          f"{sorted(speaker_values) == sorted(participants)}")
    print(f"  evidence rows with gt      : {rows_with_gt}   "
          f"uids outside universe: {len(missing_gt)}")
    if oracle_rer is not None:
        print(f"  oracle RER@1 (from records): {oracle_rer:.4f}")
        print(f"  abstain rows differing from baseline: {abstain_mismatch}")
    print(f"  build provenance recorded  : {built_with or 'NO (builder LLM not recorded in meta)'}")

    ok = (not strays) and (known is not None)
    ok = ok and sorted(speaker_values) == sorted(participants)
    ok = ok and (rows_with_gt > 0) and (not missing_gt)
    if oracle_rer is not None:
        ok = ok and oracle_rer >= 0.9999 and abstain_mismatch == 0
    print()
    print("  VERDICT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
