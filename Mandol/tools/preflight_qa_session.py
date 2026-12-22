#!/usr/bin/env python3
"""Q1 confirmation, pre-flight -- what can be frozen before a snapshot exists.

The confirmation protocol for `conv-30 / conv-41 / conv-42` has eight steps.  Four
of them need only ``locomo10.json``; the rest need the session's towers and
indexes.  This tool performs the first group and then **stops at the first
missing prerequisite, naming it**, instead of half-running an evaluation:

    1  pin the raw input hash and the sample id            -> locomo10.json hash
    2  freeze the speaker inventory                        -> sample-speakers-<id>.json
    3  freeze the QA conditions (questions only)           -> qa_conditions_<id>.jsonl
    4  build the session's towers and indexes             -> BLOCKED (see below)
    5  map the annotated evidence to units                 -> token-level pre-check here
    6  check the production speaker index against the inventory   (assertion, later)
    7  run the four-arm Q1                                 (later)
    8  never touch `qa-parser-v1`

Why step 4 is blocked is reported, not worked around: every tower builder in
``benchmark_locomo/dataset_maker`` calls :class:`mandol.llm.llm_client.LLMClient`
(the entity tower needs two hosted models at once), and this machine has no
generative model, no API credential and only intermittent outbound HTTPS (see
Q0's R4).  A pre-flight that pretended otherwise would be the kind of silent
half-run this project keeps trying to avoid.

Steps 2 and 3 are frozen **here, before any retrieval number exists**, so there is
no room to add a name after seeing that a question did not fire.

Usage::

    python tools/preflight_qa_session.py --sample conv-30 --sample conv-41 --sample conv-42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import find_snapshot_root  # noqa: E402
from build_qa_conditions import RULES_VERSION  # noqa: E402
from build_sample_speakers import INVENTORY_VERSION  # noqa: E402

TOWERS = ("hierarchical_content", "entity_relation", "episodic_memory")
DATA = REPO_ROOT / "data"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sample_sha(sample: Dict[str, Any]) -> str:
    payload = json.dumps(sample, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_evidence(value: object) -> List[str]:
    """Mirror of ``verify_evidence_mapping.split_evidence`` (kept small on purpose)."""
    import re

    if value is None:
        return []
    chunks = re.split(r"[;,]", str(value).strip()) if not isinstance(value, (list, tuple)) \
        else [chunk for item in value for chunk in re.split(r"[;,]", str(item))]
    return [c.strip().replace(" ", "") for c in chunks if c.strip()]


def preflight(root: Path, sample: str) -> Dict[str, Any]:
    locomo = root / "locomo10.json"
    data = json.loads(locomo.read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None)
    if item is None:
        raise SystemExit(f"sample {sample!r} not found in locomo10.json")

    print()
    print("=" * 86)
    print(f"pre-flight: {sample}")
    print("=" * 86)

    # ---- step 1: inputs --------------------------------------------------
    qa = item.get("qa") or []
    conversation = item.get("conversation") or {}
    print("  [1] input")
    print(f"      locomo10.json sha256 : {sha256_file(locomo)}")
    print(f"      sample canonical sha : {canonical_sample_sha(item)}")
    print(f"      qa items             : {len(qa)}")

    # ---- step 2: speaker inventory --------------------------------------
    speakers_path = DATA / f"sample-speakers-{sample.replace('-', '')}.json"
    print("  [2] speaker inventory (frozen before any question is parsed)")
    if not speakers_path.is_file():
        print(f"      MISSING {speakers_path.name} -- run "
              f"tools/build_sample_speakers.py --sample {sample} first")
        return {"sample": sample, "ok": False, "blocked_at": "step2"}
    inventory = json.loads(speakers_path.read_text(encoding="utf-8"))
    inventory_sha = sha256_file(speakers_path)
    sidecar = speakers_path.with_suffix(".sha256")
    sidecar_ok = (sidecar.is_file()
                  and sidecar.read_text(encoding="utf-8").strip() == inventory_sha)
    print(f"      {speakers_path.name}  sha256={inventory_sha}  sidecar={'OK' if sidecar_ok else 'MISSING/MISMATCH'}")
    print(f"      rule version         : {inventory.get('rule_version')} "
          f"(expected {INVENTORY_VERSION})")
    participants = {p["name"]: [a["alias"] for a in p["aliases"]]
                    for p in inventory.get("participants") or []}
    print(f"      participants         : {participants}")
    print(f"      transcript turns     : {inventory['transcript_facts']['turns']}"
          f"   observed: {inventory['transcript_facts']['observed_speakers']}")

    # ---- step 3: frozen conditions ---------------------------------------
    conditions_path = DATA / f"qa_conditions_{sample.replace('-', '')}.jsonl"
    print("  [3] frozen QA conditions (questions only)")
    if not conditions_path.is_file():
        print(f"      MISSING {conditions_path.name} -- run "
              f"tools/build_qa_conditions.py --sample {sample} first")
        return {"sample": sample, "ok": False, "blocked_at": "step3"}
    conditions_sha = sha256_file(conditions_path)
    cond_rows = [json.loads(line) for line in
                 conditions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cond_sidecar = conditions_path.with_suffix(".sha256")
    cond_sidecar_ok = (cond_sidecar.is_file()
                       and cond_sidecar.read_text(encoding="utf-8").strip() == conditions_sha)
    versions = {r.get("rule_version") for r in cond_rows}
    print(f"      {conditions_path.name}  sha256={conditions_sha}  "
          f"sidecar={'OK' if cond_sidecar_ok else 'MISSING/MISMATCH'}")
    print(f"      rows                 : {len(cond_rows)}   rule versions: {sorted(versions)}")
    combos = Counter(
        "+".join(r["rules"]) if r["rules"] else f"abstain:{r['abstain_reason']}"
        for r in cond_rows
    )
    trigger = sum(1 for r in cond_rows if not r["abstain"])
    print(f"      condition fired      : {trigger}/{len(cond_rows)} "
          f"({trigger / len(cond_rows):.1%})   abstain: "
          f"{len(cond_rows) - trigger} ({1 - trigger / len(cond_rows):.1%})")
    for combo, count in sorted(combos.items(), key=lambda kv: -kv[1]):
        print(f"          {combo:28s} {count:4d}")

    # contract: every person named by the frozen conditions must be a frozen
    # participant of THIS sample -- a mismatch would mean the inventory and the
    # conditions came from different runs.
    strays = sorted({p for r in cond_rows for p in (r.get("persons") or [])
                     if p not in participants})
    print(f"      persons outside the inventory: {strays or 'none'}")

    # ---- step 5 (pre-check): evidence tokens ----------------------------
    dia_ids = set()
    speakers_seen = Counter()
    for key, value in conversation.items():
        if not (key.startswith("session_") and isinstance(value, list)):
            continue
        for turn in value:
            if isinstance(turn, dict):
                if turn.get("dia_id"):
                    dia_ids.add(str(turn["dia_id"]))
                if turn.get("speaker"):
                    speakers_seen[str(turn["speaker"])] += 1
    print("  [5] evidence tokens, pre-checked against the raw dialogue ids")
    token_total = token_hit = 0
    empty_rows: List[int] = []
    bad_tokens: Counter = Counter()
    gt_sizes: List[int] = []
    for index, qa_item in enumerate(qa):
        tokens = split_evidence(qa_item.get("evidence"))
        if not tokens:
            empty_rows.append(index)
            continue
        hits = [t for t in tokens if t in dia_ids]
        token_total += len(tokens)
        token_hit += len(hits)
        for token in tokens:
            if token not in dia_ids:
                bad_tokens[token] += 1
        gt_sizes.append(len(hits))
    rate = (token_hit / token_total) if token_total else 0.0
    print(f"      evidence tokens      : {token_total}   resolvable: {token_hit} "
          f"({rate:.4f})")
    print(f"      rows with empty evidence: {len(empty_rows)} {empty_rows[:8]}")
    if bad_tokens:
        print(f"      unresolvable tokens  : {dict(bad_tokens.most_common(5))}")
    print(f"      |GT| over resolvable rows: {dict(sorted(Counter(gt_sizes).items()))}")

    # ---- step 4: the blocker --------------------------------------------
    print("  [4] towers and indexes")
    present, missing = [], []
    for tower in TOWERS:
        meta = root / tower / sample / "semantic_map_data" / "semantic_map_meta.json"
        (present if meta.is_file() else missing).append(tower)
    print(f"      present: {present or 'none'}")
    print(f"      missing: {missing or 'none'}")
    # Q1 only reads the hierarchical tower: its evidence is L0 dialogue turns and
    # the four arms run over that tower's own universe.  So a session whose
    # hierarchical tower exists is *ready for Q1* even without the other two --
    # saying "BLOCKED at step 4" there would be a false negative (it was one:
    # this line used to fire after Q1 had already run).
    blocked = "hierarchical_content" not in present
    if not blocked and missing:
        print(f"      Q1 tower present -> steps 6-7 are available; {missing} are the")
        print("      3-tower parity path, which Q1 does not read.")
    if blocked:
        print()
        print("      BLOCKED: this session has no hierarchical tower, so steps 4-7")
        print("      cannot run.  Building one requires a generative model:")
        print("        - locomo_hierarchical_content_maker/step1_generate_l0_graph.py")
        print("            LLMClient(...).generate_answer(...)   (L0 text_content)")
        print("        - locomo_graph_maker/step1_locomo_entity_extractor.py")
        print("            LLMClient('qwen-3.5-plus-thinking') + "
              "LLMClient('deepseek-v3.2-dashscope')")
        print("        - locomo_episodic_memory/step1_extract_episodic_facts.py")
        print("            LLMClient(config.llm_model).generate_answer(...)")
        print("      That needs an answerer-capable model; the two remaining towers")
        print("      (entity_relation / episodic_memory) are NOT needed for Q1.")
        print()
        print("      When a snapshot lands, steps 6-7 are already specified:")
        print("        - assert ctx.attr_known_ids('speaker') covers exactly the frozen")
        print("          inventory's participants (index vs vocabulary);")
        print("        - assert every annotated evidence uid is inside the tower universe;")
        print("        - assert the oracle-scope arm reaches recall/ideal = 1.0;")
        print("        - then run tools/run_qa_evidence_eval.py --sample <id>.")

    return {
        "sample": sample,
        "ok": not blocked and sidecar_ok and cond_sidecar_ok and not strays,
        "blocked_at": "step4" if blocked else None,
        "locomo_sha256": sha256_file(locomo),
        "sample_canonical_sha256": canonical_sample_sha(item),
        "qa_items": len(qa),
        "speakers_sha256": inventory_sha,
        "conditions_sha256": conditions_sha,
        "conditions_rows": len(cond_rows),
        "condition_fired": trigger,
        "abstain": len(cond_rows) - trigger,
        "persons_outside_inventory": strays,
        "evidence_tokens": token_total,
        "evidence_resolvable": token_hit,
        "rows_without_evidence": len(empty_rows),
        "towers_present": present,
        "towers_missing": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", action="append", default=None)
    parser.add_argument("--out", default=None, help="write a JSON report here")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    samples: Sequence[str] = args.sample or ["conv-30", "conv-41", "conv-42"]
    print(f"snapshot root : {root}")
    print(f"rules         : {RULES_VERSION}   inventory: {INVENTORY_VERSION}")

    reports = [preflight(root, sample) for sample in samples]

    print()
    print("=" * 86)
    print("summary")
    print("=" * 86)
    print(f"  {'sample':10s} {'qa':>5s} {'fired':>6s} {'abstain':>8s} {'evid tok':>9s} "
          f"{'resolv':>8s} {'towers':>8s}  status")
    for rep in reports:
        if rep.get("blocked_at") == "step2" or rep.get("blocked_at") == "step3":
            print(f"  {rep['sample']:10s} {'-':>5s} {'-':>6s} {'-':>8s} {'-':>9s} "
                  f"{'-':>8s} {'-':>8s}  MISSING frozen input at {rep['blocked_at']}")
            continue
        print(f"  {rep['sample']:10s} {rep['qa_items']:5d} {rep['condition_fired']:6d} "
              f"{rep['abstain']:8d} {rep['evidence_tokens']:9d} "
              f"{rep['evidence_resolvable']:8d} "
              f"{len(rep['towers_present'])}/3      "
              f"{'ready for steps 6-7' if rep['ok'] else 'BLOCKED at ' + str(rep['blocked_at'])}")

    if args.out:
        Path(args.out).write_text(json.dumps(reports, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\n  report written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
