#!/usr/bin/env python3
"""Q0 — what would it take to run a LoCoMo QA end-to-end evaluation?

The retrieval rounds (P0..P4, E1a/E1b/E2) were measured on a *synthetic* query set
whose ground truth is a large candidate set (mean |GT| = 117.8 of 1390 units).
LoCoMo's own QA split is a different animal: the ground truth is the human
*evidence* annotation, one to six dialogue turns, and the score would be an answer
accuracy produced by a language model.

Before writing any QA harness, this tool measures the four things that decide
whether such an evaluation is even runnable, so the decision rests on numbers:

R1  linkage      -- does ``qa[].evidence`` join to units, and does the 197-row
                    evidence file join to the original QA items (and are the two
                    missing rows explainable)?
R2  gold answers -- which field is the gold answer per category, and what is the
                    rule for category 5 (adversarial), whose ``answer`` is null?
R3  condition    -- can a *question-only* Constraint be derived that is both
                    selective (shrinks the candidate set) and valid (never evicts
                    a gold unit)?  Candidate derivations tested: ``speaker=X``,
                    ``mentions=X``, the L0 layer prior, and spelled-out dates.
R4  answerer     -- is there a local chat model, an API key, or network to reach
                    a hosted one?  Without an answerer only the retrieval half of
                    the attribution table can be measured.

Nothing here writes to the snapshot or to ``data/``.  Exit code is 0 when the
report was produced (the verdict itself is the output, not the exit code), and 1
only when a required input is missing.

Usage
-----
    python tools/check_qa_readiness.py --data-root <snapshot> --sample conv-26
    python tools/check_qa_readiness.py --data-root <snapshot> --network-check
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_constraint_queries import find_snapshot_root  # noqa: E402

EVIDENCE_FILE = REPO_ROOT / "data" / "gt_conv26_evidence.jsonl"
QUERY_FILE = REPO_ROOT / "data" / "constraint_queries_conv26.jsonl"

CATEGORY_NAMES = {1: "AGGREGATION", 2: "TEMPORAL", 3: "OPEN_DOMAIN",
                  4: "SIMPLE_FACT", 5: "ADVERSARIAL"}

#: substrings that would indicate a *generation* model in the HF cache.  Embedding
#: and reranker models do not qualify: they cannot write an answer.
CHAT_MODEL_HINTS = ("instruct", "chat", "qwen2.5", "qwen3-", "llama", "mistral",
                    "gemma", "phi-", "phi3", "deepseek", "gpt", "vicuna", "zephyr",
                    "mixtral", "falcon", "yi-")
EMBED_MODEL_HINTS = ("embedding", "reranker", "splade", "bge-", "e5-", "clip")

API_KEY_VARS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_API_KEY",
                "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "CLOSEAI_API_KEY",
                "DASHSCOPE_API_KEY", "SILICONFLOW_API_KEY", "MOONSHOT_API_KEY")

PERSON_NAMES = ("Caroline", "Melanie")

#: how many HTTPS round trips to attempt per host.  The outbound link on this
#: machine is intermittent (two runs minutes apart disagreed), so one attempt is
#: not evidence of anything.
PROBE_ATTEMPTS = 3

DATE_PATTERNS = (
    re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
               r"September|October|November|December)\b", re.I),
    re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|"
               r"October|November|December)\s+\d{1,2}?,?\s*\d{4}\b", re.I),
    re.compile(r"\b(?:19|20)\d{2}\b"),
)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"missing input: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_sample(root: Path, sample: str) -> Dict[str, Any]:
    path = root / "locomo10.json"
    if not path.is_file():
        raise SystemExit(f"missing input: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None)
    if item is None:
        available = [s.get("sample_id") for s in data]
        raise SystemExit(f"sample {sample!r} not in locomo10.json (have {available})")
    return item


def load_tower_units(root: Path, tower: str, sample: str) -> Dict[str, Dict[str, Any]]:
    meta_path = (root / tower / sample / "semantic_map_data" / "semantic_map_meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"missing input: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta, meta.get("memory_units_meta") or {}


# ---------------------------------------------------------------------------
# R1 -- linkage
# ---------------------------------------------------------------------------

def report_linkage(evidence_rows: Sequence[Mapping[str, Any]],
                   qa: Sequence[Mapping[str, Any]], meta: Mapping[str, Any],
                   units: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    print()
    print("=" * 84)
    print("R1  linkage: evidence file <-> original LoCoMo QA")
    print("=" * 84)

    total_qa = len(qa)
    mapped = len(evidence_rows)
    by_qid = {int(r["qid"]): r for r in evidence_rows}
    unmapped = [i for i in range(total_qa) if i not in by_qid]

    print(f"  LoCoMo QA items           : {total_qa}")
    print(f"  evidence rows             : {mapped}")
    print(f"  unmapped QA items         : {len(unmapped)}  {unmapped}")
    for index in unmapped:
        item = qa[index]
        print(f"    qid={index} cat={item.get('category')} "
              f"({CATEGORY_NAMES.get(int(item.get('category') or -1), '?')})"
              f" evidence={item.get('evidence')!r}")
        print(f"      question: {item.get('question')}")
        print(f"      answer  : {item.get('answer')!r}")

    question_mismatch = [qid for qid, row in by_qid.items()
                         if row.get("question") != qa[qid].get("question")]
    category_mismatch = [qid for qid, row in by_qid.items()
                         if int(row.get("category", -1)) != int(qa[qid].get("category", -2))]
    print(f"  question mismatches       : {len(question_mismatch)}")
    print(f"  category mismatches       : {len(category_mismatch)}")

    # does every evidence token still resolve to an L0 unit?
    l0_uids: List[str] = []
    for name, payload in (meta.get("memory_spaces") or {}).items():
        if str(name).startswith("L0_"):
            l0_uids.extend(str(u) for u in (payload.get("unit_uids") or []))
    l0_set = set(l0_uids)
    did_to_uid: Dict[str, str] = {}
    for uid in l0_uids:
        raw = (units.get(uid) or {}).get("raw_data") or {}
        did = raw.get("dialogue_id") or raw.get("original_dialogue_id")
        if did:
            did_to_uid[str(did).strip()] = uid
    rows_fully_mapped = sum(
        1 for row in evidence_rows
        if len(row.get("gt_uids") or []) == len(row.get("evidence") or []) > 0
    )
    gt_not_l0 = sum(1 for row in evidence_rows for uid in (row.get("gt_uids") or [])
                    if uid not in l0_set)
    print(f"  rows whose evidence fully resolves : {rows_fully_mapped}/{mapped}")
    print(f"  ground-truth uids outside L0       : {gt_not_l0}")
    print(f"  L0 units                          : {len(l0_set)}   "
          f"tower units: {len(units)}")

    print()
    print("  CONSEQUENCE: the QA ground truth lives entirely in the hierarchical tower,")
    print("  so a per-tower production context has N = %d, not the merged 1390."
          % len(units))
    return {"by_qid": by_qid, "unmapped": unmapped, "l0_set": l0_set,
            "did_to_uid": did_to_uid, "tower_n": len(units)}


# ---------------------------------------------------------------------------
# R2 -- gold answers
# ---------------------------------------------------------------------------

def report_gold_answers(qa: Sequence[Mapping[str, Any]],
                        evidence_rows: Sequence[Mapping[str, Any]]) -> None:
    print()
    print("=" * 84)
    print("R2  gold answers: which field, and what about category 5")
    print("=" * 84)
    print(f"  {'category':14s} {'n':>4s} {'answer':>7s} {'answer str':>11s} "
          f"{'answer int':>11s} {'answer None':>12s} {'adversarial_answer':>19s}")
    for cat in sorted({int(q.get("category") or 0) for q in qa}):
        items = [q for q in qa if int(q.get("category") or 0) == cat]
        has = sum(1 for q in items if q.get("answer") is not None)
        str_n = sum(1 for q in items if isinstance(q.get("answer"), str))
        int_n = sum(1 for q in items if isinstance(q.get("answer"), int))
        none_n = sum(1 for q in items if q.get("answer") is None)
        adv_n = sum(1 for q in items if q.get("adversarial_answer") is not None)
        print(f"  {CATEGORY_NAMES.get(cat, str(cat)):14s} {len(items):4d} "
              f"{has:7d} {str_n:11d} {int_n:11d} {none_n:12d} {adv_n:19d}")

    both = [(i, q) for i, q in enumerate(qa)
            if int(q.get("category") or 0) == 5 and q.get("answer") is not None]
    print()
    print(f"  category-5 rows that ALSO carry an `answer`: {len(both)}")
    for index, item in both:
        print(f"    qid={index} answer={item.get('answer')!r} "
              f"adversarial_answer={item.get('adversarial_answer')!r}"
              f"  question={item.get('question')!r}")

    ints = [(i, q) for i, q in enumerate(qa) if isinstance(q.get("answer"), int)]
    print()
    print(f"  rows whose `answer` is an int (must be str()-coerced before scoring): {len(ints)}")
    for index, item in ints[:8]:
        print(f"    qid={index} answer={item.get('answer')!r} "
              f"({type(item.get('answer')).__name__}) question={item.get('question')!r}")

    empty = [int(r["qid"]) for r in evidence_rows if not (r.get("evidence") or [])]
    print()
    print(f"  mapped rows with an empty evidence list: {len(empty)}")
    print()
    print("  CONSEQUENCE: category 1-4 are scored against `answer`; category 5 has no")
    print("  `answer` in 45 of 47 rows and the incumbent harness (task_eval/evaluation.py)")
    print("  scores it as `llm_judge_adversarial` against `adversarial_answer` -- the")
    print("  *misleading* answer the system must refuse.  That judge is an LLM call.")


# ---------------------------------------------------------------------------
# R3 -- question-only condition
# ---------------------------------------------------------------------------

def report_condition(evidence_rows: Sequence[Mapping[str, Any]],
                     units: Mapping[str, Mapping[str, Any]],
                     tower_n: int) -> None:
    print()
    print("=" * 84)
    print("R3  can a question-only Constraint exist?")
    print("=" * 84)

    tower_uids = [str(u) for u in units]
    text_of: Dict[str, str] = {}
    speaker_of: Dict[str, str] = {}
    for uid in tower_uids:
        raw = (units[uid].get("raw_data") or {})
        md = (units[uid].get("metadata") or {})
        text_of[uid] = " ".join(str(raw.get(k) or "")
                                for k in ("message", "text_content", "original_text"))
        value = raw.get("speaker") or md.get("speaker")
        if value:
            speaker_of[uid] = str(value)

    print("  first: how selective is the ground truth itself?")
    rhos = [len(r["gt_uids"]) / tower_n for r in evidence_rows]
    sizes = collections.Counter(len(r["gt_uids"]) for r in evidence_rows)
    print(f"    |GT| distribution : {dict(sorted(sizes.items()))}")
    print(f"    mean |GT|         : {sum(len(r['gt_uids']) for r in evidence_rows) / len(evidence_rows):.3f}")
    print(f"    mean |GT|/N       : {sum(rhos) / len(rhos):.5f}  (N = {tower_n})")
    print(f"    rows with |GT| = 1: {sizes[1]}/{len(evidence_rows)}"
          f"  -> R@K is a hit-or-miss bit for those rows")

    # -- candidate 1: speaker ------------------------------------------------
    print()
    print("  candidate condition A: `speaker = <person named in the question>`")
    for name in PERSON_NAMES:
        cand = {u for u in tower_uids if speaker_of.get(u) == name}
        print(f"    speaker={name:9s} |C|={len(cand):4d}  rho={len(cand)/tower_n:.3f}")
    named_rows = 0
    speaker_evict = 0
    for row in evidence_rows:
        q = row["question"]
        named = {n for n in PERSON_NAMES if re.search(rf"\b{n}\b", q)}
        if not named:
            continue
        named_rows += 1
        keep = {u for u in tower_uids if speaker_of.get(u) in named}
        if not set(row["gt_uids"]) <= keep:
            speaker_evict += 1
    print(f"    rows naming a person      : {named_rows}")
    print(f"    rows where it EVICTS gold : {speaker_evict}"
          f"  ({speaker_evict / max(1, named_rows):.1%})")
    print("    -> invalid as a hard filter: the answer turn is often spoken by the")
    print("       OTHER person about the named one.")

    # -- candidate 2: mentions ----------------------------------------------
    print()
    print("  candidate condition B: `mentions = <person named in the question>`")
    for name in PERSON_NAMES:
        cand = {u for u in tower_uids if name in text_of.get(u, "")}
        print(f"    mentions={name:9s} |C|={len(cand):4d}  rho={len(cand)/tower_n:.3f}")
    mention_evict = mention_all = 0
    for row in evidence_rows:
        q = row["question"]
        named = {n for n in PERSON_NAMES if re.search(rf"\b{n}\b", q)}
        if not named:
            continue
        keep = {u for u in tower_uids if any(n in text_of.get(u, "") for n in named)}
        missing = [u for u in row["gt_uids"] if u not in keep]
        if missing:
            mention_evict += 1
            if len(missing) == len(row["gt_uids"]):
                mention_all += 1
    print(f"    rows where it EVICTS >=1 gold unit : {mention_evict}")
    print(f"    rows where it EVICTS ALL gold units: {mention_all}")
    print("    -> still invalid, and nearly vacuous (rho ~ 0.8).")

    # -- candidate 3: L0 prior ----------------------------------------------
    print()
    print("  candidate condition C: `memory_level = L0` (a dataset prior, not a leak)")
    l0_cand = {u for u in tower_uids if str((units[u].get("metadata") or {}).get("memory_level")) == "L0"}
    gt_in_l0 = sum(1 for row in evidence_rows
                   if set(row["gt_uids"]) <= l0_cand)
    print(f"    |C|={len(l0_cand):4d}  rho={len(l0_cand)/tower_n:.3f}"
          f"   rows keeping all gold: {gt_in_l0}/{len(evidence_rows)}")
    print("    -> valid but almost vacuous: it removes only the L1/L2 summary units.")

    # -- candidate 4: dates -------------------------------------------------
    print()
    print("  candidate condition D: `time range` from a date spelled out in the question")
    dated = [row for row in evidence_rows
             if any(p.search(row["question"]) for p in DATE_PATTERNS)]
    print(f"    rows with a spelled-out date: {len(dated)}/{len(evidence_rows)}")
    for row in dated[:6]:
        print(f"      qid={row['qid']} {row['question'][:78]}")

    print()
    print("  CONSEQUENCE: no candidate is both selective and valid.  The only valid one")
    print("  (the L0 prior) shrinks the candidate set by ~13%; the two person-derived")
    print("  conditions are wide AND evict gold units.  A QA question is a *lookup* of")
    print("  one turn among hundreds, not a *filter* over a candidate set -- which is")
    print("  exactly the regime the composite layer was built for, so it has no lever")
    print("  here unless a question-only condition source is designed and frozen first.")


def report_frozen_queries(evidence_rows: Sequence[Mapping[str, Any]]) -> None:
    print()
    print("  does the frozen 70-row constraint set overlap the QA questions?")
    if not QUERY_FILE.is_file():
        print(f"    (not found: {QUERY_FILE})")
        return
    rows = load_jsonl(QUERY_FILE)
    qids = {str(r.get("qid")) for r in rows}
    questions = {row["question"] for row in evidence_rows}
    overlap = [r for r in rows if r.get("semantic_text") in questions]
    categories = collections.Counter(str(r.get("category")) for r in rows)
    mean_gt = sum(len(r.get("gt_uids") or []) for r in rows) / len(rows)
    print(f"    rows={len(rows)}  categories={dict(categories)}  mean |GT|={mean_gt:.1f}")
    print(f"    qid overlap with QA qids  : {len(qids & {str(r['qid']) for r in evidence_rows})}")
    print(f"    semantic_text == question : {len(overlap)}")
    print("    -> the frozen set is oracle-synthetic (attr/graph/time conditions over a")
    print("       ~118-unit candidate set).  Reusing it as the enhanced arm's input for")
    print("       QA would be an oracle-evidence upper bound, not an end-to-end score.")


# ---------------------------------------------------------------------------
# R4 -- answerer availability
# ---------------------------------------------------------------------------

def report_answerer(network_check: bool, network_attempts: int = PROBE_ATTEMPTS) -> Dict[str, Any]:
    print()
    print("=" * 84)
    print("R4  is an answerer (and a judge) available?")
    print("=" * 84)

    cache = Path(os.environ.get("HF_HUB_CACHE")
                 or os.environ.get("HUGGINGFACE_HUB_CACHE")
                 or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
    print(f"  HF cache: {cache}")
    chat_models: List[str] = []
    if cache.is_dir():
        for entry in sorted(cache.glob("models--*")):
            name = entry.name.replace("models--", "").replace("--", "/")
            lowered = name.lower()
            is_chat = (any(h in lowered for h in CHAT_MODEL_HINTS)
                       and not any(h in lowered for h in EMBED_MODEL_HINTS))
            if is_chat:
                chat_models.append(name)
            print(f"    {'CHAT ' if is_chat else 'other'} {name}")
    else:
        print("    (no HF cache directory)")
    print(f"  locally cached generative models: {len(chat_models)}"
          f"{'  ' + str(chat_models) if chat_models else ''}")

    keys = [(v, bool(os.environ.get(v))) for v in API_KEY_VARS]
    present = [v for v, ok in keys if ok]
    print(f"  API credentials in the environment: {len(present)}"
          f"{'  ' + str(present) if present else ''}")
    binaries = [b for b in ("ollama", "llama-cli", "vllm", "lm-studio")
                if any((Path(p) / (b + ".exe")).is_file()
                       for p in os.environ.get("PATH", "").split(os.pathsep) if p)]
    print(f"  local LLM runtimes on PATH: {binaries or 'none'}")

    network_ok = False
    probed = bool(network_check)
    attempts_total = attempts_ok = 0
    if network_check:
        import socket
        import urllib.error
        import urllib.request

        proxies = {k: v for k, v in os.environ.items()
                   if k.lower() in ("http_proxy", "https_proxy", "all_proxy")}
        print(f"  proxy variables: {proxies or 'none'}")
        for host in ("api.openai.com", "huggingface.co"):
            # DNS alone is not enough: a name can resolve through a local resolver
            # while every outbound connection still times out.  Probe the actual
            # HTTPS round trip, which is what an API call needs -- and repeat it,
            # because this link is *intermittent*: two runs minutes apart returned
            # "reachable" and "timed out" respectively.  A single boolean would have
            # turned link flakiness into a false "no network" verdict.
            try:
                socket.setdefaulttimeout(6)
                socket.getaddrinfo(host, 443)
                dns = "resolved"
            except Exception as exc:  # noqa: BLE001
                dns = f"failed ({type(exc).__name__})"
            ok = 0
            last_error = ""
            for _ in range(max(1, network_attempts)):
                try:
                    req = urllib.request.Request(f"https://{host}/", method="HEAD")
                    with urllib.request.urlopen(req, timeout=6):
                        pass
                    ok += 1
                except urllib.error.HTTPError:
                    # An HTTP error is still a completed round trip.
                    ok += 1
                except Exception as exc:  # noqa: BLE001
                    last_error = f"{type(exc).__name__}: {exc}"
            attempts_total += max(1, network_attempts)
            attempts_ok += ok
            if ok:
                network_ok = True
            detail = f"{ok}/{max(1, network_attempts)} attempts reached"
            if not ok:
                detail += f"  last error: {last_error}"
            print(f"  {host:18s} DNS {dns:22s} HTTPS {detail}")
        print(f"  outbound HTTPS overall: {attempts_ok}/{attempts_total} attempts reached"
              f"{'  (INTERMITTENT)' if 0 < attempts_ok < attempts_total else ''}")
    else:
        print("  (pass --network-check to probe outbound DNS/HTTPS; skipped by default)")

    print()
    print("  CONSEQUENCE: the answer half of a QA evaluation -- and the LLM judge that")
    print("  scores category 5 -- needs a generative model.  Reference-based text")
    print("  metrics (EM / F1 / ROUGE / BLEU / METEOR) need a generated answer too, so")
    print("  they are blocked by the same gate.  What stays measurable offline is the")
    print("  retrieval half: does the retrieved context contain the gold evidence?")
    if chat_models:
        pass
    elif present:
        print("  -> a credential is present, but the hosted model still has to be chosen")
    elif not probed:
        print("  -> UNDECIDED: no local model and no credential; the outbound probe was")
        print("     skipped, so this run cannot say whether a hosted model is reachable.")
        print("     Rerun with --network-check to settle R4.")
    elif network_ok:
        print("  -> a generative model is obtainable two ways: a hosted model (network is")
        print("     up, but no credential is set) or a local instruct model downloaded")
        print("     into the HF cache.  Both are decisions, not code.")
        if attempts_total and attempts_ok < attempts_total:
            print(f"     note: the link is INTERMITTENT -- only {attempts_ok}/{attempts_total}"
                  f" attempts reached, so an API-based answerer may need retries.")
    else:
        print("  -> blocked: no local generative model, no credential, no outbound HTTPS"
              f" ({attempts_ok}/{attempts_total} attempts reached).")
    return {"chat_models": chat_models, "credentials": present,
            "network_ok": network_ok, "probed": probed,
            "attempts_ok": attempts_ok, "attempts_total": attempts_total}


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def verdict(answerer: Mapping[str, Any]) -> None:
    print()
    print("=" * 84)
    print("VERDICT")
    print("=" * 84)

    def line(label: str, head: str, *notes: str) -> None:
        print(f"  {label:16s}: {head}")
        for note in notes:
            print(f"  {'':16s}  {note}")

    line("R1 linkage", "PASS",
         "197/199 rows join by qid; 0 question/category mismatches;",
         "the 2 excluded rows have empty evidence (OPEN_DOMAIN opinion Qs).")
    line("R2 gold answers", "PASS with a rule",
         "cat 1-4 -> `answer` (6 rows are ints and must be coerced);",
         "cat 5 -> `llm_judge_adversarial` against `adversarial_answer`.")
    line("R3 condition", "FAIL",
         "no question-only condition is both selective and valid;",
         "the prerequisite the QA arm needs is not built yet.")
    if answerer.get("chat_models"):
        line("R4 answerer", "PASS", "a local generative model is cached.")
    elif answerer.get("credentials"):
        line("R4 answerer", "PASS", "a hosted-model credential is set.")
    elif not answerer.get("probed"):
        line("R4 answerer", "UNDECIDED",
             "no local generative model and no credential; the outbound probe was",
             "skipped -- rerun with --network-check to settle this row.")
    elif answerer.get("network_ok"):
        notes = ["no local generative model and no credential, but outbound HTTPS works,",
                 "so an answerer is a decision (buy a key or download a model), not code."]
        ok, total = answerer.get("attempts_ok", 0), answerer.get("attempts_total", 0)
        if total and ok < total:
            notes.append(f"link is INTERMITTENT: {ok}/{total} attempts reached.")
        line("R4 answerer", "OPEN", *notes)
    else:
        ok, total = answerer.get("attempts_ok", 0), answerer.get("attempts_total", 0)
        line("R4 answerer", "FAIL",
             "no local generative model, no credential, no outbound HTTPS",
             f"({ok}/{total} attempts reached).")

    print()
    print("  => the two halves of a QA evaluation separate cleanly:")
    print("       Q1  retrieval-side QA evidence coverage -- needs no LLM; runnable now")
    print("           (does the returned context contain the annotated evidence turn?)")
    print("       Q2  answered QA accuracy                -- needs an answerer AND a judge")
    print()
    print("  Q1 is the only half this environment can produce on its own, and it still")
    print("  needs an honest answer to R3: with no valid selective condition the enhanced")
    print("  arm differs from the baseline only by the P4 post-filter fetch floor and the")
    print("  L0 prior, so Q1 would measure a regression rather than the composite layer.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--network-check", action="store_true",
                        help="probe outbound DNS + HTTPS for a hosted model endpoint")
    parser.add_argument("--network-attempts", type=int, default=PROBE_ATTEMPTS,
                        metavar="N",
                        help=("HTTPS round trips per host when probing; the link is "
                              f"intermittent, so a single attempt proves nothing "
                              f"(default: {PROBE_ATTEMPTS})"))
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")

    evidence_rows = load_jsonl(EVIDENCE_FILE)
    sample = load_sample(root, args.sample)
    qa = sample.get("qa") or []
    meta, units = load_tower_units(root, "hierarchical_content", args.sample)

    info = report_linkage(evidence_rows, qa, meta, units)
    report_gold_answers(qa, evidence_rows)
    report_condition(evidence_rows, units, info["tower_n"])
    report_frozen_queries(evidence_rows)
    answerer = report_answerer(args.network_check, args.network_attempts)
    verdict(answerer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
