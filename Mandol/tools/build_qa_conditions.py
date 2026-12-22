#!/usr/bin/env python3
"""Q1 part 1 -- freeze a *question-only* condition parser for LoCoMo QA.

What "question-only" means here, precisely
------------------------------------------
This tool reads **two fields of the benchmark**: ``qid`` and ``qa[].question``.
It does not open the evidence file, the gold answers, the adaptive labels or the
snapshot's memory units.  That is not a promise in prose -- the parser function
:func:`parse_question` takes a single ``str`` and there is no code path in this
module that can reach ground truth.

Why legality is about *construction*, not accuracy
--------------------------------------------------
Q0 treated "the condition evicts a gold unit" as "the condition is illegal".
That was wrong: legality is decided by **whether the condition was built without
looking at the answer**, exactly like a model that reads the question and answers
badly is still a model, not a leak.  A condition that evicts evidence is a
*measured failure*, and measuring it is the point of Q1.

The corollary matters just as much: if the eviction list were used to tune the
rules, the ground truth would be feeding the design.  conv-26 has already been
used that way (Q0's four candidate tables), so **conv-26 is the development set**
and the frozen rules must be confirmed on other sessions, not re-tuned here.

Rules (version ``qa-parser-v1``)
--------------------------------
``S`` speaker
    Exactly one person from the frozen sample inventory is named -> ``speaker = name``.
    Two named (or more) -> **abstain** (``speaker_ambiguous``): the question does
    not say whose turn carries the answer.
``T`` time range
    A date expression the parser can anchor -> ``TimeRange(EVENT, start, end)``.
    A day/month without a year cannot be anchored without a reference date ->
    **abstain** (``date_without_year``).  Two different anchors -> **abstain**
    (``multiple_dates``).
Composition
    both rules -> ``all_of(speaker, time_range)``; one rule -> that leaf;
    neither -> **abstain** (``no_condition``), and the caller must fall back to
    the unconstrained path rather than inventing a condition.

The time axis is always ``EVENT``: the shipped L0 units carry ``event_time``
(419/419, sourced from ``raw_data.date``) and **no** ``record_time``, so a
``RECORD`` range would be an empty candidate set by construction.

Frozen output
-------------
``data/qa_conditions_conv26.jsonl`` plus a ``.sha256`` sidecar.  The file holds
one row per QA item with the rule version, the rules that fired, the matched
question spans, the serialised condition and the abstain reason.  It deliberately
holds **no** candidate-set size and no reference to any memory unit -- the index
is not read here, so the freeze cannot depend on it.  Those numbers belong to the
evaluation, not to the parser.

Usage::

    python tools/build_qa_conditions.py --sample conv-26
    python tools/build_qa_conditions.py --sample conv-26 --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import find_snapshot_root  # noqa: E402

#: Bump when a rule changes.  The frozen file carries it so a later run cannot
#: silently reinterpret an old condition set.
RULES_VERSION = "qa-parser-v1"

#: Speaker aliases are **not** hardcoded here.  They are a sample-bound
#: deployment resource: :mod:`build_sample_speakers` derives them from the raw
#: conversation metadata and freezes them to
#: ``data/sample-speakers-<sample>.json`` *before* any question is parsed.
#: Hardcoding one sample's names would make the speaker rule silently inert on
#: every other sample (conv-30's participants are Jon and Gina), and adding a
#: name after seeing that a question did not fire would be tuning on the
#: confirmation set.  ``parse_question`` therefore takes the alias map as an
#: argument and has no built-in default.
AliasMap = Mapping[str, Sequence[str]]

MONTHS = {name: index + 1 for index, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"))}

_MONTH_WORDS = "|".join(m.capitalize() for m in MONTHS)

#: (pattern, kind) in priority order.  ``kind`` names the range granularity.
DATE_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    # 13 October 2023 / 13 October
    (re.compile(rf"\b(?P<day>\d{{1,2}})\s+(?P<month>{_MONTH_WORDS})\b"
                rf"(?:\s*,?\s*(?P<year>(?:19|20)\d{{2}}))?", re.I), "day"),
    # October 13, 2023 / October 13
    (re.compile(rf"\b(?P<month>{_MONTH_WORDS})\s+(?P<day>\d{{1,2}})\b"
                rf"(?:\s*,?\s*(?P<year>(?:19|20)\d{{2}}))?", re.I), "day"),
    # July 2023
    (re.compile(rf"\b(?P<month>{_MONTH_WORDS})\s+(?P<year>(?:19|20)\d{{2}})\b", re.I),
     "month"),
    # in 2023
    (re.compile(r"\bin\s+(?P<year>(?:19|20)\d{2})\b", re.I), "year"),
)

#: The old "no evidence" style abstain reasons live here so the report can
#: group them without string matching.
ABSTAIN_REASONS = (
    "no_condition", "speaker_ambiguous", "date_without_year", "multiple_dates",
)


# ---------------------------------------------------------------------------
# the parser -- one string in, one spec out.  No other input exists.
# ---------------------------------------------------------------------------

def _person_spans(question: str, aliases: AliasMap) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Every alias occurrence, by person.  Word boundaries keep Mel out of Melanie."""
    names: List[str] = []
    spans: List[Dict[str, Any]] = []
    for person, names_for_person in aliases.items():
        for alias in names_for_person:
            for match in re.finditer(rf"\b{re.escape(alias)}\b", question):
                if person not in names:
                    names.append(person)
                spans.append({"person": person, "alias": match.group(0),
                              "start": match.start(), "end": match.end()})
    spans.sort(key=lambda s: s["start"])
    return names, spans


def _date_spans(question: str) -> List[Dict[str, Any]]:
    """All anchorable date expressions, with the range each one implies."""
    found: List[Dict[str, Any]] = []
    taken: List[Tuple[int, int]] = []
    for pattern, kind in DATE_PATTERNS:
        for match in pattern.finditer(question):
            start, end = match.start(), match.end()
            # a later, coarser pattern must not re-read a span already consumed
            if any(not (end <= lo or start >= hi) for lo, hi in taken):
                continue
            taken.append((start, end))
            found.append({
                "kind": kind,
                "text": match.group(0),
                "start": start,
                "end": end,
                "day": match.groupdict().get("day"),
                "month": match.groupdict().get("month"),
                "year": match.groupdict().get("year"),
            })
    found.sort(key=lambda d: d["start"])
    return found


def _range_for(span: Dict[str, Any]) -> Optional[Tuple[datetime, datetime]]:
    """Half-open ``[start, end)`` for one span, or ``None`` when unanchorable."""
    year = span.get("year")
    if not year:
        return None
    year_i = int(year)
    month = span.get("month")
    if not month:
        return datetime(year_i, 1, 1), datetime(year_i + 1, 1, 1)
    month_i = MONTHS[str(month).lower()]
    day = span.get("day")
    if not day:
        start = datetime(year_i, month_i, 1)
        end = (datetime(year_i + 1, 1, 1) if month_i == 12
               else datetime(year_i, month_i + 1, 1))
        return start, end
    start = datetime(year_i, month_i, int(day))
    return start, start + timedelta(days=1)


def parse_question(question: str, aliases: AliasMap) -> Dict[str, Any]:
    """Parse one question into a condition spec.  The only input is the text."""
    names, spans = _person_spans(question, aliases)
    dates = _date_spans(question)

    rules: List[str] = []
    children: List[Dict[str, Any]] = []
    abstain_reason: Optional[str] = None

    if len(names) == 1:
        rules.append("speaker")
        children.append({"kind": "attr", "attr": "speaker", "op": "eq",
                         "value": names[0]})
    elif len(names) > 1:
        abstain_reason = "speaker_ambiguous"

    anchored: List[Tuple[datetime, datetime]] = []
    unanchored = False
    for span in dates:
        rng = _range_for(span)
        if rng is None:
            unanchored = True
            continue
        anchored.append(rng)

    if len(set(anchored)) > 1:
        abstain_reason = abstain_reason or "multiple_dates"
        anchored = []
    elif anchored:
        start, end = anchored[0]
        rules.append("time")
        children.append({"kind": "time_range", "axis": "event",
                         "start": start.isoformat(), "end": end.isoformat()})
    elif dates and unanchored and abstain_reason is None:
        abstain_reason = "date_without_year"

    if abstain_reason is None and not children:
        abstain_reason = "no_condition"
    if abstain_reason is not None:
        children = []
        rules = []

    if not children:
        constraint: Optional[Dict[str, Any]] = None
    elif len(children) == 1:
        constraint = children[0]
    else:
        constraint = {"kind": "all_of", "children": children}

    return {
        "rule_version": RULES_VERSION,
        "rules": rules,
        "constraint": constraint,
        "abstain": constraint is None,
        "abstain_reason": abstain_reason,
        "spans": {
            "speaker": [s for s in spans],
            "time": [{k: d[k] for k in ("kind", "text", "start", "end")}
                     for d in dates],
        },
        "persons": names,
    }


# ---------------------------------------------------------------------------
# spec -> Constraint (shared with the Q1 evaluation tool)
# ---------------------------------------------------------------------------

def condition_from_spec(spec: Optional[Dict[str, Any]]):
    """Rebuild a live ``Constraint`` from a frozen spec.  ``None`` -> ``None``."""
    if not spec:
        return None
    from mandol.query import AttrCond, TimeAxis, TimeRange, all_of

    kind = spec["kind"]
    if kind == "attr":
        return AttrCond(spec["attr"], spec["value"], op=spec.get("op", "eq"))
    if kind == "time_range":
        return TimeRange(
            axis=TimeAxis(spec["axis"]),
            start=datetime.fromisoformat(spec["start"]),
            end=datetime.fromisoformat(spec["end"]),
        )
    if kind == "all_of":
        built = [condition_from_spec(child) for child in spec["children"]]
        return all_of(*built)
    raise ValueError(f"unknown condition spec kind: {kind!r}")


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------

def build_rows(locomo_path: Path, sample: str, aliases: AliasMap) -> List[Dict[str, Any]]:
    """Parse every question of one sample.  Reads ``qid`` and ``question`` only."""
    data = json.loads(locomo_path.read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None)
    if item is None:
        raise SystemExit(f"sample {sample!r} not found in {locomo_path}")
    rows: List[Dict[str, Any]] = []
    for qid, qa in enumerate(item.get("qa") or []):
        question = qa.get("question")
        if not isinstance(question, str):
            continue
        parsed = parse_question(question, aliases)
        rows.append({
            "qid": qid,
            "question": question,
            "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
            **parsed,
        })
    return rows


def serialise(rows: Sequence[Dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in rows)


def summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    combos = Counter(
        "+".join(r["rules"]) if r["rules"] else f"abstain:{r['abstain_reason']}"
        for r in rows
    )
    return {
        "questions": len(rows),
        "trigger": sum(1 for r in rows if not r["abstain"]),
        "abstain": sum(1 for r in rows if r["abstain"]),
        "combos": dict(sorted(combos.items())),
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print()
    print("=" * 78)
    print(f"frozen question-only conditions  (rule version {RULES_VERSION})")
    print("=" * 78)
    total = summary["questions"]
    trigger = summary["trigger"]
    print(f"  questions        : {total}")
    print(f"  condition fired  : {trigger}  ({trigger / total:.1%})")
    print(f"  abstain          : {summary['abstain']}  "
          f"({summary['abstain'] / total:.1%})")
    print("  breakdown:")
    for combo, count in sorted(summary["combos"].items(), key=lambda kv: -kv[1]):
        print(f"    {combo:28s} {count:4d}")
    print()
    print("  abstain is a first-class outcome: the caller must fall back to the")
    print("  unconstrained retrieval path, never to a guessed condition.")


def load_alias_map(path: Path) -> AliasMap:
    """Read the frozen sample speaker inventory and return ``{person: [aliases]}``."""
    if not path.is_file():
        raise SystemExit(
            f"missing speaker inventory: {path}\n"
            "run tools/build_sample_speakers.py --sample <sample> first -- the\n"
            "vocabulary must be frozen BEFORE any question is parsed"
        )
    sidecar = path.with_suffix(".sha256")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if sidecar.is_file():
        recorded = sidecar.read_text(encoding="utf-8").strip()
        if recorded != digest:
            raise SystemExit(
                f"speaker inventory does not match its .sha256 sidecar\n"
                f"  sidecar: {recorded}\n  file   : {digest}"
            )
    inventory = json.loads(payload.decode("utf-8"))
    aliases: Dict[str, List[str]] = {}
    for person in inventory.get("participants") or []:
        aliases[str(person["name"])] = [str(a["alias"]) for a in person.get("aliases") or []]
    if not aliases:
        raise SystemExit(f"speaker inventory has no participants: {path}")
    return aliases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--speakers", default=None,
                        help="frozen speaker inventory; default: "
                             "data/sample-speakers-<sample>.json")
    parser.add_argument("--out", default=None,
                        help="default: data/qa_conditions_<sample>.jsonl")
    parser.add_argument("--check", action="store_true",
                        help="re-parse and compare against the frozen file; write nothing")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    locomo = root / "locomo10.json"
    out = Path(args.out) if args.out else (
        REPO_ROOT / "data" / f"qa_conditions_{args.sample.replace('-', '')}.jsonl")
    sidecar = out.with_suffix(".sha256")
    speakers = Path(args.speakers) if args.speakers else (
        REPO_ROOT / "data" / f"sample-speakers-{args.sample.replace('-', '')}.json")
    aliases = load_alias_map(speakers)

    rows = build_rows(locomo, args.sample, aliases)
    payload = serialise(rows)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    summary = summarise(rows)

    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")
    print(f"speakers      : {speakers.name}  "
          f"({', '.join(f'{k}:{len(v)}' for k, v in aliases.items())})")
    print(f"questions     : {len(rows)}")
    print(f"rules         : {RULES_VERSION}")

    if args.check:
        if not out.is_file():
            raise SystemExit(f"--check needs an existing frozen file: {out}")
        on_disk_bytes = out.read_bytes()
        disk_digest = hashlib.sha256(on_disk_bytes).hexdigest()
        print(f"  frozen : {out}")
        print(f"  sha256 on disk     : {disk_digest}")
        print(f"  sha256 re-parsed   : {digest}")
        if on_disk_bytes != payload.encode("utf-8"):
            print("  FAIL  the frozen file does not match a fresh parse byte for byte")
            return 1
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip() != digest:
            print("  FAIL  the .sha256 sidecar disagrees with the file")
            return 1
        print("  OK    the frozen condition set reproduces exactly")
        print_summary(summary)
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    # write BYTES, not text: on Windows ``write_text`` would translate "\n" to
    # "\r\n", and the digest recorded here (over the encoded payload) would then
    # disagree with a digest computed over the file.  The two tools must hash the
    # same thing -- this cost one failed run to notice.
    out.write_bytes(payload.encode("utf-8"))
    sidecar.write_text(digest + "\n", encoding="utf-8")
    print(f"  written : {out}")
    print(f"  sha256  : {digest}")
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
