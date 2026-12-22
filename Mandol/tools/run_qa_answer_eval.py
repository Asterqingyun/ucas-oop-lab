#!/usr/bin/env python3
"""Q2 -- does the retrieval effect survive into *answer* quality?

Q1 measured evidence retrieval: shallow K improved, deep K got worse, and the
loss came from queries whose evidence the condition excluded.  Q2 asks the next
question and only that question:

    When the retrieved context is handed to a reader, does the parser arm's
    shallow-vs-deep split change the *answer*?

Design (frozen in ``tools/q2_config.json``, developed on conv-26 only)
--------------------------------------------------------------------
* **Arms.** ``A0_legacy`` (original retrieval ranking), ``A1_parser`` (frozen
  question-only condition + P4), ``A_oracle_scope`` (context = the annotated
  evidence only -- a diagnostic ceiling, not a system result).  The rankings come
  from the frozen Q1 records, so Q2's K is a **cut of the same ranking** Q1
  measured; no retrieval is re-run and nothing can drift between the two rounds.
* **Same reader for every arm**: one prompt, one context renderer, one character
  budget, one model, temperature 0.
* **Judging.** Category 1-4 use the repo's ``llm_grader`` prompt; category 5 uses
  the repo's ``llm_judge_adversarial`` prompt (the gold there is the *misleading*
  answer the system must refuse).  Both texts are copied verbatim into the config
  from ``benchmark_locomo/task_eval/evaluation.py``.
* **Attribution.** Answer correctness is cross-tabbed with whether the context
  actually contained the annotated evidence, so "the retriever missed it" and
  "the reader had it and still got it wrong" are counted separately.  Q1's
  eviction flag rides along.

Nothing here changes the parser, the vocabulary, P4, routing or the channels.

Usage::

    python tools/run_qa_answer_eval.py --session conv-26 --dry-run
    python tools/run_qa_answer_eval.py --session conv-26 --k 10 --out experiments/q2/conv-26
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import find_snapshot_root  # noqa: E402

CONFIG_FILE = TOOLS_DIR / "q2_config.json"
ARMS = ("A0_legacy", "A1_parser", "A_oracle_scope")
DATA = REPO_ROOT / "data"


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def load_config() -> Tuple[Dict[str, Any], str]:
    if not CONFIG_FILE.is_file():
        raise SystemExit(f"missing frozen config: {CONFIG_FILE}")
    raw = CONFIG_FILE.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def load_q1_records(session: str, records_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """`qid -> arm -> record`, taken from the frozen Q1 run of that session.

    Two layouts exist: the dev run lives at ``experiments/q1/records.jsonl.gz``
    and the confirmation runs at ``experiments/q1_confirm/<session>/records.jsonl.gz``.
    """
    candidates = [records_dir / session / "records.jsonl.gz",
                  records_dir / "records.jsonl.gz"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise SystemExit(f"missing Q1 records for {session}; tried: "
                         + ", ".join(str(p) for p in candidates))
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            out.setdefault(rec["qid"], {})[rec["arm"]] = rec
    return out


def load_unit_text(root: Path, session: str,
                   field_order: Sequence[str]) -> Dict[str, str]:
    """`uid -> rendered context line`, straight from the snapshot's raw payloads.

    The field order matters more than it looks: conv-26 has **116 L0 units whose
    answer content lives in the image caption / keywords**, not in the dialogue
    text ("take a look at this" + a painting of a sunrise).  Rendering
    ``original_text`` first silently dropped those captions and handicapped the
    reader: the oracle arm answered "No information available" on a question
    whose evidence unit it had been handed.  ``text_content`` is what the
    retrieval channels index, so that is what the reader should see.
    """
    meta_path = (root / "hierarchical_content" / session / "semantic_map_data"
                 / "semantic_map_meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"missing snapshot: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for uid, entry in (meta.get("memory_units_meta") or {}).items():
        raw = (entry or {}).get("raw_data") or {}
        text = ""
        for field in field_order:
            value = raw.get(field)
            if isinstance(value, str) and value.strip():
                text = value
                break
        out[str(uid)] = " ".join(text.split())[:1200]
    return out


def load_qa(root: Path, session: str) -> Dict[int, Dict[str, Any]]:
    data = json.loads((root / "locomo10.json").read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == session), None)
    if item is None:
        raise SystemExit(f"sample {session!r} not found in locomo10.json")
    return {i: q for i, q in enumerate(item.get("qa") or [])}


# ---------------------------------------------------------------------------
# context + prompts
# ---------------------------------------------------------------------------

def build_context(uids: Sequence[str], unit_text: Dict[str, str],
                  config: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Render the context, truncating at **whole-unit** boundaries.

    A plain ``joined[:budget]`` slice was wrong in a way only the diagnostics
    showed: at K=50 every context was cut at exactly 6000 characters, which kept
    ~24 units -- silently turning the "K=50 sensitivity" run into a K~24 run and
    cutting the last unit mid-sentence.  Units are now added while they fit, and
    the caller records how many actually made it in.
    """
    budget = int(config["context"]["char_budget"])
    sep = config["context"]["join"]
    lines: List[str] = []
    included: List[str] = []
    used = 0
    for uid in uids:
        line = unit_text.get(uid, f"[unknown unit] {uid}")
        extra = len(line) + (len(sep) if lines else 0)
        if used + extra > budget:
            break
        lines.append(line)
        included.append(uid)
        used += extra
    return sep.join(lines), included


def gold_for(qa_item: Dict[str, Any]) -> Tuple[str, int, Optional[str]]:
    """(gold string, category, extra) -- cat 5 gold is the *misleading* answer."""
    category = int(qa_item.get("category") or 0)
    if category == 5:
        return (str(qa_item.get("adversarial_answer") or ""), category,
                (str(qa_item["answer"]) if qa_item.get("answer") is not None else None))
    answer = qa_item.get("answer")
    return ("" if answer is None else str(answer), category, None)


def render(template: str, **values: str) -> str:
    """Single-pass ``{token}`` substitution.

    ``str.format`` cannot be used: the prompts contain literal JSON braces
    (``{"answer": ...}``), which ``format`` reads as fields -- that is exactly the
    KeyError the first live run died on.  ``re.sub`` also avoids re-substituting
    text that happens to come in through a value.
    """
    import re as _re

    def sub(match: "re.Match[str]") -> str:
        key = match.group(1)
        return values.get(key, match.group(0))

    return _re.sub(r"\{([a-z_]+)\}", sub, template)


def parse_label(text: str) -> Tuple[bool, str]:
    """Mirror of the repo's robust parse: JSON `label` first, then substring."""
    if "{" in text and "}" in text:
        body = text[text.find("{"):text.rfind("}") + 1]
        try:
            payload = json.loads(body)
            label = str(payload.get("label", "")).strip().upper()
            if label in ("CORRECT", "WRONG"):
                return label == "CORRECT", label
        except json.JSONDecodeError:
            pass
    upper = text.upper()
    if "CORRECT" in upper and "WRONG" not in upper:
        return True, "CORRECT"
    return False, "WRONG"


def parse_answer(text: str) -> Tuple[str, str]:
    if "{" in text and "}" in text:
        body = text[text.find("{"):text.rfind("}") + 1]
        try:
            payload = json.loads(body)
            return (str(payload.get("answer", "")).strip(),
                    str(payload.get("reasoning", "")).strip())
        except json.JSONDecodeError:
            pass
    return " ".join(text.split()), ""


#: ``LLMClient`` returns a string instead of raising when a call fails, so a
#: failure has to be recognised by its text.  Left unchecked, "Generation failed:
#: Error code: 402 - Insufficient Balance" becomes an "answer" and then a "WRONG".
#: Markers are deliberately long/structural.  A first version also listed bare
#: "502"/"503"/"Timeout", which can occur *inside a legitimate answer* (a date, a
#: count) and would then trigger two useless retries -- and the conv-42 re-run did
#: come out ~2.4x more expensive per cell than the earlier runs.
ERROR_MARKERS = ("Generation failed", "Error code", "Insufficient Balance",
                 "insufficient_quota", "rate limit", "Rate limit",
                 "Service Unavailable")


def looks_like_error(text: str) -> bool:
    return any(marker in text for marker in ERROR_MARKERS)


def generate_checked(client: Any, *, prompt: str, temperature: float,
                     max_tokens: int, json_format: bool,
                     attempts: int = 3) -> Tuple[str, Optional[str]]:
    """One model call with retries; returns ``(text, error)``.

    Backoff on a failed call, and a hard ``error`` string if all attempts fail --
    the caller must then record an *errored* cell rather than a wrong answer.
    """
    last = ""
    for attempt in range(attempts):
        try:
            out = client.generate_answer(prompt=prompt, temperature=temperature,
                                         max_tokens=max_tokens,
                                         json_format=json_format)
        except Exception as exc:  # noqa: BLE001 - transport errors also count as failures
            last = f"{type(exc).__name__}: {exc}"
        else:
            text = "" if out is None else str(out)
            if text.strip() and not looks_like_error(text):
                return text, None
            last = text.strip() or "<empty response>"
        if attempt < attempts - 1:
            time.sleep(2.0 ** attempt)
    return last, f"generation_failed: {last[:240]}"


# ---------------------------------------------------------------------------
# one (question, arm, K) cell
# ---------------------------------------------------------------------------

def evaluate_cell(client_answer: Any, client_judge: Any, config: Dict[str, Any],
                  *, session: str, qid: str, arm: str, k: int,
                  question: str, qa_item: Dict[str, Any],
                  ranked_uids: Sequence[str], unit_text: Dict[str, str],
                  q1_record: Dict[str, Any],
                  reuse: Optional[Dict[Tuple[int, str, str], Dict[str, Any]]] = None
                  ) -> Dict[str, Any]:
    requested_uids = list(ranked_uids[:k])
    context, context_uids = build_context(requested_uids, unit_text, config)
    gold, category, extra_gold = gold_for(qa_item)
    gt_uids = set(q1_record.get("gt_uids") or [])
    in_context = gt_uids & set(context_uids)
    if not gt_uids:
        coverage = "no_evidence"
    elif gt_uids <= set(context_uids):
        coverage = "all"
    elif in_context:
        coverage = "partial"
    else:
        coverage = "none"

    # --- reuse: an identical prompt cannot get a different answer -----------
    # The answer/answer_raw/judge fields depend on (question, gold, rendered
    # context, config).  Copying is exact only when ALL THREE of question, k and
    # context match: at K=1 the context is ONE memory unit, so two DIFFERENT
    # questions routinely retrieve the same top-1 unit and would collide on a
    # (k, context) key -- which is exactly the bug that was found and fixed here
    # (330 of D2's cells and 301 of D3's had copied another question's answer).
    if reuse is not None:
        prior = reuse.get((int(k), question, context))
        if prior is not None and prior.get("judge_correct") is not None:
            return {
                "session": session, "qid": qid, "arm": arm, "k": k,
                "category": category, "category_name": q1_record.get("category"),
                "question": question, "gold": gold, "extra_gold_answer": extra_gold,
                "context_uids": context_uids, "context_units": len(context_uids),
                "context_units_requested": len(requested_uids),
                "context_chars": len(context), "context": context,
                "coverage": coverage, "gt_size": len(gt_uids),
                "gt_in_context": len(in_context),
                "judge_correct": prior["judge_correct"],
                "judge_label": prior.get("judge_label"),
                "judge_raw": prior.get("judge_raw", ""),
                "answer": prior.get("answer", ""),
                "reasoning": prior.get("reasoning", ""),
                "answer_raw": prior.get("answer_raw", ""),
                "error": None,
                "evicted": bool(q1_record.get("evicted")),
                "q1_bucket": q1_record.get("bucket"),
                "attribution": prior.get("attribution", "reused"),
                "correct_given_evidence": prior.get("correct_given_evidence"),
                "e2e_ms": 0.0,
                "reused_from": {"qid": prior.get("qid"), "arm": prior.get("arm"),
                                "k": prior.get("k")},
            }

    started = time.perf_counter()
    answer_raw, answer_error = generate_checked(
        client_answer,
        prompt=render(config["answer_prompt"], context=context, question=question),
        temperature=config["answerer"]["temperature"],
        max_tokens=config["answerer"]["max_tokens"],
        json_format=config["answerer"]["json_format"],
    )
    if answer_error is not None:
        # Do NOT judge a failed generation: judging the error string both wastes a
        # call and turns an infrastructure fault into a "wrong answer".  The conv-42
        # run did exactly that when the account hit 402 Insufficient Balance --
        # 1,638 cells were recorded as WRONG with an error string as the answer.
        return {
            "session": session, "qid": qid, "arm": arm, "k": k,
            "category": category, "category_name": q1_record.get("category"),
            "question": question, "gold": gold, "extra_gold_answer": extra_gold,
            "context_uids": context_uids, "context_units": len(context_uids),
            "context_units_requested": len(requested_uids),
            "context_chars": len(context), "context": context,
            "coverage": coverage, "gt_size": len(gt_uids),
            "gt_in_context": len(in_context),
            "judge_correct": None, "judge_label": "ERROR", "judge_raw": "",
            "answer": "", "reasoning": "", "answer_raw": answer_raw,
            "error": answer_error,
            "evicted": bool(q1_record.get("evicted")),
            "q1_bucket": q1_record.get("bucket"),
            "attribution": "errored", "correct_given_evidence": None,
            "e2e_ms": (time.perf_counter() - started) * 1000.0,
        }
    answer, reasoning = parse_answer(answer_raw)

    if category == 5:
        judge_prompt = render(
            config["judge_prompt_adversarial"],
            question=question, response=answer or answer_raw,
            reasoning=(reasoning or "No reasoning provided")[:500],
            adversarial_answer=gold, context=context[:1000],
        )
    else:
        judge_prompt = render(
            config["judge_prompt_normal"],
            question=question, gold=gold, response=answer or answer_raw,
        )
    judge_raw, judge_error = generate_checked(
        client_judge,
        prompt=judge_prompt,
        temperature=config["judge"]["temperature"],
        max_tokens=config["judge"]["max_tokens"],
        json_format=config["judge"]["json_format"],
    )
    if judge_error is not None:
        correct: Optional[bool] = None
        label = "ERROR"
    else:
        correct, label = parse_label(judge_raw)
    elapsed = (time.perf_counter() - started) * 1000.0

    if coverage in ("all", "partial"):
        bucket = "evidence_in_context"
    else:
        bucket = "evidence_missing"
    return {
        "session": session, "qid": qid, "arm": arm, "k": k,
        "category": category,
        "category_name": q1_record.get("category"),
        "question": question,
        "gold": gold, "extra_gold_answer": extra_gold,
        "context_uids": context_uids,
        "context_units": len(context_uids),
        "context_units_requested": len(requested_uids),
        "context_chars": len(context),
        "context": context,
        "coverage": coverage,
        "gt_size": len(gt_uids),
        "gt_in_context": len(in_context),
        "judge_correct": correct, "judge_label": label,
        "judge_raw": judge_raw,
        "answer": answer, "reasoning": reasoning,
        "answer_raw": answer_raw,
        "error": judge_error,
        "evicted": bool(q1_record.get("evicted")),
        "q1_bucket": q1_record.get("bucket"),
        "attribution": bucket if correct is not None else "errored",
        "correct_given_evidence": (bool(correct)
                                   if correct is not None
                                   and coverage in ("all", "partial") else None),
        "e2e_ms": elapsed,
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarise(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def acc(rows: Sequence[Dict[str, Any]]) -> float:
        scored = [r for r in rows if r["judge_correct"] is not None]
        return (sum(1 for r in scored if r["judge_correct"]) / len(scored)) if scored else 0.0

    out: Dict[str, Any] = {}
    out["errored_cells"] = sum(1 for r in records if r["judge_correct"] is None)
    out["reused_cells"] = sum(1 for r in records if r.get("reused_from"))
    by_key: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in records:
        by_key.setdefault((r["arm"], r["k"]), []).append(r)
    out["arms"] = {f"{arm}@K{k}": {"n": len(rows), "accuracy": acc(rows),
                                   "errored": sum(1 for r in rows
                                                  if r["judge_correct"] is None)}
                   for (arm, k), rows in sorted(by_key.items())}
    # category split, cat 1-4 vs cat 5
    for arm in sorted({r["arm"] for r in records}):
        for k in sorted({r["k"] for r in records}):
            rows = [r for r in records if r["arm"] == arm and r["k"] == k]
            if not rows:
                continue
            out[f"{arm}@K{k}_cat1_4"] = acc([r for r in rows if r["category"] != 5])
            out[f"{arm}@K{k}_cat5"] = acc([r for r in rows if r["category"] == 5])
            out[f"{arm}@K{k}_evidence_in_context_accuracy"] = acc(
                [r for r in rows if r["attribution"] == "evidence_in_context"])
            out[f"{arm}@K{k}_evidence_missing_accuracy"] = acc(
                [r for r in rows if r["attribution"] == "evidence_missing"])
    return out


def paired(records: Sequence[Dict[str, Any]], k: int) -> Dict[str, Any]:
    a0 = {r["qid"]: r for r in records if r["arm"] == "A0_legacy" and r["k"] == k}
    a1 = {r["qid"]: r for r in records if r["arm"] == "A1_parser" and r["k"] == k}
    # a question whose either arm errored cannot be compared: drop it, don't count
    # an infrastructure failure as a "wrong answer"
    common = sorted((q for q in set(a0) & set(a1)
                     if a0[q]["judge_correct"] is not None
                     and a1[q]["judge_correct"] is not None), key=lambda q: int(q))
    improved = sum(1 for q in common
                   if a1[q]["judge_correct"] and not a0[q]["judge_correct"])
    worsened = sum(1 for q in common
                   if a0[q]["judge_correct"] and not a1[q]["judge_correct"])
    return {"n": len(common), "improved": improved, "worsened": worsened,
            "tied": len(common) - improved - worsened,
            "accuracy_A0": sum(1 for q in common if a0[q]["judge_correct"]) / max(1, len(common)),
            "accuracy_A1": sum(1 for q in common if a1[q]["judge_correct"]) / max(1, len(common))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--session", required=True)
    parser.add_argument("--q1-records-dir",
                        default=str(REPO_ROOT / "experiments" / "q1_confirm"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--k", type=int, action="append", default=None,
                        help="repeatable; default: the config's primary + sensitivity")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true",
                        help="build contexts and prompts, call no model")
    parser.add_argument("--no-reuse", action="store_true",
                        help="do not reuse an existing cell whose rendered context is "
                             "byte-identical (reuse is exact and saves two calls)")
    parser.add_argument("--resume", action="store_true",
                        help="skip cells already recorded in --out (answered+judged); "
                             "an interrupted run then continues instead of re-paying")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config, config_sha = load_config()
    root = find_snapshot_root(args.data_root)
    session = args.session
    k_values = args.k or [config["k_values"]["primary"], config["k_values"]["sensitivity"]]
    arms = tuple(a for a in args.arms.split(",") if a)
    out_dir = Path(args.out) if args.out else (REPO_ROOT / "experiments" / "q2" / session)
    out_dir.mkdir(parents=True, exist_ok=True)

    # conv-26 lives under experiments/q1; the confirmation sessions under q1_confirm
    records_dir = Path(args.q1_records_dir)
    if not (records_dir / session / "records.jsonl.gz").is_file():
        records_dir = REPO_ROOT / "experiments" / "q1"
    q1 = load_q1_records(session, records_dir)
    qa = load_qa(root, session)
    unit_text = load_unit_text(root, session, config["context"]["field_order"])

    cells: List[Tuple[str, str, int]] = []
    for qid in sorted(q1, key=lambda q: int(q)):
        if args.limit and len(cells) >= args.limit * len(arms) * len(k_values):
            break
        for arm in arms:
            if arm not in q1[qid]:
                continue
            for k in k_values:
                cells.append((qid, arm, k))

    if not cells:
        # A silent fallback used to hide this: when <dir>/<session>/records.jsonl.gz
        # is absent, `records_dir` is redirected to experiments/q1, and an arm that
        # only exists in the caller's own directory then yields ZERO cells without
        # an error.  Say which arms the records in use actually carry.
        available = sorted({arm for recs in q1.values() for arm in recs})
        raise SystemExit(
            f"no cells for arms {list(arms)}: the Q1 records in use carry arms "
            f"{available}.  --q1-records-dir expects <dir>/<session>/records.jsonl.gz"
        )

    # ---- resume: a cell already answered+judged is never paid for twice ----
    skipped_done = 0
    if args.resume:
        existing = out_dir / "records.jsonl.gz"
        done: set = set()
        if existing.is_file():
            with gzip.open(existing, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    old = json.loads(line)
                    if old.get("judge_correct") is not None:
                        done.add((old["qid"], old["arm"], int(old["k"])))
        before = len(cells)
        cells = [c for c in cells if c not in done]
        skipped_done = before - len(cells)
        print(f"resume         : {skipped_done} cell(s) already recorded, "
              f"{len(cells)} to run")
        if not cells:
            print("  nothing to do: every requested cell is already recorded")
            return 0

    print(f"session        : {session}")
    print(f"config         : {config['config_version']}  sha256={config_sha[:16]}...")
    print(f"arms           : {arms}")
    print(f"K values       : {k_values}")
    print(f"cells          : {len(cells)}  (questions {len(q1)})")
    print(f"answerer/judge : {config['answerer']['model']} / {config['judge']['model']}")
    print(f"context budget : {config['context']['char_budget']} chars")

    if args.dry_run:
        qid, arm, k = cells[0]
        rec = q1[qid][arm]
        context, _included = build_context(list(rec["hit_uids"])[:k], unit_text, config)
        print()
        print(f"--- dry run: qid={qid} arm={arm} K={k} ---")
        print(f"category      : {qa[int(qid)].get('category')}")
        print(f"question      : {qa[int(qid)]['question']}")
        print(f"gold          : {gold_for(qa[int(qid)])[0]!r}")
        print(f"context uids  : {list(rec['hit_uids'])[:k]}")
        print(f"context chars : {len(context)}")
        print("context head  :", context[:400].replace("\n", " | "))
        return 0

    from mandol.llm.llm_client import LLMClient

    # ---- reuse cache: (k, question, rendered context) -> existing answer+judge --
    # The question MUST be part of the key.  Keying on (k, context) alone collides
    # at K=1, where the context is a single memory unit that many questions share;
    # the audit found 330 (D2) and 301 (D3) cells carrying ANOTHER question's
    # answer/judgment.  Cells that do not match on all three fields are paid for.
    reuse: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    if not args.no_reuse:
        for src in (out_dir / "records.jsonl.gz",
                    REPO_ROOT / "experiments" / "q2" / session / "records.jsonl.gz"):
            if not src.is_file():
                continue
            with gzip.open(src, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    old = json.loads(line)
                    if old.get("judge_correct") is None:
                        continue
                    reuse.setdefault(
                        (int(old["k"]), str(old.get("question") or ""), old["context"]), old)
        print(f"reuse cache    : {len(reuse)} (k, question, context) key(s) from "
              f"{[str(p.name) for p in (out_dir / 'records.jsonl.gz', REPO_ROOT / 'experiments' / 'q2' / session / 'records.jsonl.gz') if p.is_file()]}")

    answerer = LLMClient(model_name=config["answerer"]["model"])
    judge = LLMClient(model_name=config["judge"]["model"])

    records: List[Dict[str, Any]] = []
    started = time.perf_counter()

    def work(cell: Tuple[str, str, int]) -> Dict[str, Any]:
        qid, arm, k = cell
        qa_item = qa[int(qid)]
        return evaluate_cell(
            answerer, judge, config,
            session=session, qid=qid, arm=arm, k=k,
            question=str(qa_item.get("question") or ""), qa_item=qa_item,
            ranked_uids=list(q1[qid][arm]["hit_uids"]), unit_text=unit_text,
            q1_record=q1[qid][arm],
            reuse=None if args.no_reuse else reuse,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, rec in enumerate(pool.map(work, cells), start=1):
            records.append(rec)
            if index % 25 == 0 or index == len(cells):
                print(f"  ... {index}/{len(cells)} cells "
                      f"({time.perf_counter() - started:.0f}s)")
    elapsed = time.perf_counter() - started

    # ---- persist: merge by (qid, arm, k) --------------------------------
    # A second K run must not overwrite the first: one file per session, merged.
    path = out_dir / "records.jsonl.gz"
    merged: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    old = json.loads(line)
                    merged[(old["qid"], old["arm"], old["k"])] = old
    for rec in records:
        merged[(rec["qid"], rec["arm"], rec["k"])] = rec
    records = sorted(merged.values(), key=lambda r: (int(r["qid"]), r["arm"], r["k"]))
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    k_values = sorted({r["k"] for r in records})

    # ---- report ----------------------------------------------------------
    print()
    print("=" * 92)
    print(f"Q2 answer accuracy: {session}   (config {config['config_version']})")
    print("=" * 92)
    print("  accuracy = share of questions the judge labels CORRECT")
    print()
    print(f"  {'arm@K':22s} {'n':>5s} {'accuracy':>10s} {'cat1-4':>9s} {'cat5':>8s} "
          f"{'ev-in-ctx':>10s} {'ev-miss':>9s}")
    summary = summarise(records)
    for key, value in summary["arms"].items():
        arm, kpart = key.split("@K")
        print(f"  {key:22s} {value['n']:5d} {value['accuracy']:10.4f} "
              f"{summary.get(f'{arm}@K{kpart}_cat1_4', 0):9.4f} "
              f"{summary.get(f'{arm}@K{kpart}_cat5', 0):8.4f} "
              f"{summary.get(f'{arm}@K{kpart}_evidence_in_context_accuracy', 0):10.4f} "
              f"{summary.get(f'{arm}@K{kpart}_evidence_missing_accuracy', 0):9.4f}")
    errored_total = summary["errored_cells"]
    if errored_total:
        print()
        print(f"  !! {errored_total} cell(s) errored (generation failed after retries).")
        print("     They are excluded from every accuracy figure; rerun this session")
        print("     before using it.")

    print()
    print("  paired A1_parser vs A0_legacy (per question):")
    paired_out = {}
    for k in k_values:
        stats = paired(records, k)
        paired_out[k] = stats
        print(f"    K={k:<3d} n={stats['n']:4d}  A0 {stats['accuracy_A0']:.4f}  "
              f"A1 {stats['accuracy_A1']:.4f}  "
              f"improved {stats['improved']}  tied {stats['tied']}  "
              f"worsened {stats['worsened']}")

    print()
    print("  attribution (A1_parser): where the wrong answers come from")
    for k in k_values:
        rows = [r for r in records if r["arm"] == "A1_parser" and r["k"] == k]
        missing = [r for r in rows if r["attribution"] == "evidence_missing"]
        present = [r for r in rows if r["attribution"] == "evidence_in_context"]
        print(f"    K={k:<3d} evidence missing {len(missing):4d} "
              f"(correct {sum(1 for r in missing if r['judge_correct'])})   "
              f"evidence in context {len(present):4d} "
              f"(correct {sum(1 for r in present if r['judge_correct'])}, "
              f"wrong {sum(1 for r in present if not r['judge_correct'])})")

    # ---- persist ---------------------------------------------------------
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "session": session,
        "config_version": config["config_version"],
        "config_sha256": config_sha,
        "arms": list(arms), "k_values": k_values,
        "answerer_model": config["answerer"]["model"],
        "judge_model": config["judge"]["model"],
        "context_char_budget": config["context"]["char_budget"],
        "cells": len(cells), "records": len(records),
        "elapsed_s": elapsed,
        "coverage_counts": {k: sum(1 for r in records if r["coverage"] == k)
                            for k in ("all", "partial", "none", "no_evidence")},
        "errored_cells": summary["errored_cells"],
        "paired": paired_out,
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "paired": paired_out},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"written: {path}")
    print(f"written: {out_dir / 'summary.json'}")
    print(f"written: {out_dir / 'manifest.json'}")
    # A run with errored cells is not a usable result: say so through the exit code.
    return 1 if summary["errored_cells"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
