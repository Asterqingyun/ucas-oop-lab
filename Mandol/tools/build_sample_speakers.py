#!/usr/bin/env python3
"""Q1 confirmation, step 2 -- freeze a per-sample speaker inventory.

Why this exists
---------------
``qa-parser-v1`` matched questions against a hardcoded alias table
(``Caroline / Melanie / Mel``).  That table is *conv-26's* vocabulary.  Freezing it
verbatim onto conv-30 (participants ``Jon`` and ``Gina``) would make the speaker
rule never fire there, so a confirmation run could only test the date rule and
would say nothing about Q1's main mechanism.

At the same time, adding a name *after* seeing that some question did not fire
would be tuning on the confirmation set.  So the vocabulary is treated as a
**sample-bound deployment resource**, derived deterministically and frozen
**before** any question is parsed:

    raw sample -> participant inventory -> sample-speakers-v1.json -> sha256
              -> frozen QA conditions (tools/build_qa_conditions.py)

What it reads, and what it must never read
------------------------------------------
Only the raw conversation metadata of one sample:

* ``conversation.speaker_a`` / ``conversation.speaker_b`` -- the declared participants;
* ``conversation.session_*[].dialogue[].speaker`` -- who actually speaks (cross-check);
* ``conversation.session_*[].dialogue[].text`` -- the transcript, used *only* for
  the diminutive rule below.

It never reads ``qa`` (questions, answers, evidence), the snapshot, or any
retrieval output.  Alias evidence is recorded per alias so a reviewer can check
the provenance by hand.

Diminutive rule
---------------
A participant's full name is always an alias.  A whole word in the transcript is
*also* an alias when:

1. it is a strict prefix of the participant's name, 3 <= len < len(name);
2. it is neither equal to nor a prefix of another participant's name;
3. it occurs at least :data:`MIN_ALIAS_OCCURRENCES` times in the transcript;
4. **at least :data:`MIN_CAPITALIZED_SHARE` of those occurrences are capitalized.**

Rule 4 is what keeps a grammatical word out.  In conv-44, participant ``Andrew``
has the prefix ``And``, which occurs 431 times -- but capitalized in only 9 of
them (2.1%), because it is the conjunction.  A diminutive is a proper noun, so it
is essentially always capitalized: ``Mel`` 58/58, ``Deb`` 41/41, ``Cal`` 25/25,
``Caro`` 2/2.  Without rule 4 the alias table would put a common word into a
person filter.

Usage::

    python tools/build_sample_speakers.py --sample conv-26
    python tools/build_sample_speakers.py --sample conv-30 --sample conv-41 --sample conv-42
    python tools/build_sample_speakers.py --sample conv-26 --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_constraint_queries import find_snapshot_root  # noqa: E402

INVENTORY_VERSION = "sample-speakers-v1"

#: shortest prefix considered as a diminutive
MIN_ALIAS_LENGTH = 3
#: a diminutive must be attested at least this often in the transcript
MIN_ALIAS_OCCURRENCES = 2
#: and must behave like a proper noun
MIN_CAPITALIZED_SHARE = 0.95


def load_sample(root: Path, sample: str) -> Dict[str, Any]:
    data = json.loads((root / "locomo10.json").read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None)
    if item is None:
        raise SystemExit(f"sample {sample!r} not found in locomo10.json")
    return item


def _dialogues(conversation: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every dialogue turn of the sample, in file order."""
    turns: List[Dict[str, Any]] = []
    for key, value in conversation.items():
        if not (key.startswith("session_") and isinstance(value, list)):
            continue
        for turn in value:
            if isinstance(turn, dict):
                turns.append(turn)
    return turns


def participant_inventory(sample: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """Declared participants plus what the transcript says about them."""
    conversation = sample.get("conversation") or {}
    declared = [str(conversation[k]) for k in ("speaker_a", "speaker_b")
                if conversation.get(k)]
    turns = _dialogues(conversation)
    observed = Counter(str(t["speaker"]) for t in turns if t.get("speaker"))
    return declared, {"turns": len(turns), "observed_speakers": dict(observed)}


def build_inventory(sample_id: str, sample: Dict[str, Any]) -> Dict[str, Any]:
    declared, facts = participant_inventory(sample)
    if not declared:
        raise SystemExit(f"{sample_id}: no declared participants in conversation")

    turns = _dialogues(sample.get("conversation") or {})
    transcript = " ".join(str(t.get("text") or "") for t in turns)
    words = re.findall(r"\b[A-Za-z][A-Za-z']{%d,}\b" % (MIN_ALIAS_LENGTH - 1), transcript)
    counts = Counter(w.lower() for w in words)
    caps = Counter(w.lower() for w in words if w[0].isupper())

    people: List[Dict[str, Any]] = []
    for name in declared:
        aliases: List[Dict[str, Any]] = [{"alias": name, "source": "declared_participant"}]
        for length in range(MIN_ALIAS_LENGTH, len(name)):
            prefix = name[:length]
            others = [m for m in declared if m != name]
            if any(prefix.lower() == m.lower() or m.lower().startswith(prefix.lower())
                   or prefix.lower().startswith(m.lower()) for m in others):
                continue
            total = counts.get(prefix.lower(), 0)
            if total < MIN_ALIAS_OCCURRENCES:
                continue
            share = caps.get(prefix.lower(), 0) / total
            if share < MIN_CAPITALIZED_SHARE:
                continue
            aliases.append({
                "alias": prefix,
                "source": "diminutive_in_transcript",
                "occurrences": total,
                "capitalized_share": round(share, 4),
            })
        people.append({"name": name, "aliases": aliases})

    return {
        "rule_version": INVENTORY_VERSION,
        "sample_id": sample_id,
        "source": {
            "file": "locomo10.json",
            "fields": [
                "conversation.speaker_a", "conversation.speaker_b",
                "conversation.session_*.dialogue[].speaker",
                "conversation.session_*.dialogue[].text",
            ],
            "never_read": ["qa[].question", "qa[].answer", "qa[].evidence",
                           "qa[].adversarial_answer", "the snapshot", "retrieval output"],
        },
        "thresholds": {
            "min_alias_length": MIN_ALIAS_LENGTH,
            "min_alias_occurrences": MIN_ALIAS_OCCURRENCES,
            "min_capitalized_share": MIN_CAPITALIZED_SHARE,
        },
        "transcript_facts": facts,
        "participants": people,
    }


def alias_map(inventory: Dict[str, Any]) -> Dict[str, List[str]]:
    """``{person: [aliases]}`` -- the shape the parser consumes."""
    return {p["name"]: [a["alias"] for a in p["aliases"]] for p in inventory["participants"]}


def serialise(inventory: Dict[str, Any]) -> str:
    return json.dumps(inventory, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def print_inventory(inventory: Dict[str, Any]) -> None:
    print()
    print("=" * 78)
    print(f"speaker inventory  (rule version {INVENTORY_VERSION})")
    print("=" * 78)
    print(f"  sample        : {inventory['sample_id']}")
    facts = inventory["transcript_facts"]
    print(f"  turns         : {facts['turns']}")
    print(f"  observed      : {facts['observed_speakers']}")
    for person in inventory["participants"]:
        print(f"  {person['name']}:")
        for alias in person["aliases"]:
            extra = ""
            if alias["source"] != "declared_participant":
                extra = (f"   (occurrences={alias['occurrences']}, "
                         f"capitalized={alias['capitalized_share']})")
            print(f"      {alias['alias']:12s} <- {alias['source']}{extra}")
    print()
    print("  the inventory reads the transcript only: never the questions, the")
    print("  answers, the evidence, the snapshot, or any retrieval output.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", action="append", default=None,
                        help="repeatable; default conv-26")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data"))
    parser.add_argument("--check", action="store_true",
                        help="re-derive and compare against the frozen file; write nothing")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    samples: Sequence[str] = args.sample or ["conv-26"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = False

    print(f"snapshot root : {root}")
    for sample in samples:
        item = load_sample(root, sample)
        inventory = build_inventory(sample, item)
        payload = serialise(inventory)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        out = out_dir / f"sample-speakers-{sample.replace('-', '')}.json"
        sidecar = out.with_suffix(".sha256")

        if args.check:
            if not out.is_file():
                print(f"  FAIL  missing frozen inventory: {out}")
                failed = True
                continue
            on_disk = out.read_bytes()
            disk_digest = hashlib.sha256(on_disk).hexdigest()
            ok = on_disk == payload.encode("utf-8")
            sidecar_ok = (not sidecar.is_file()
                          or sidecar.read_text(encoding="utf-8").strip() == digest)
            print(f"  {sample}: on disk {disk_digest[:16]}  re-derived {digest[:16]}  "
                  f"{'OK' if ok and sidecar_ok else 'FAIL'}")
            if not (ok and sidecar_ok):
                failed = True
            print_inventory(inventory)
            continue

        out.write_bytes(payload.encode("utf-8"))
        sidecar.write_text(digest + "\n", encoding="utf-8")
        print(f"  {sample}: written {out.name}  sha256={digest}")
        print_inventory(inventory)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
