#!/usr/bin/env python3
"""E3 的 C2 臂：LLM 结构化条件解析器（付费步骤 + 一个离线的装配步骤）。

两段，可分开跑
--------------
``--parse``（默认，**付费**）
    对每条问题调用一次 LLM，产出 ``data/e3_llm_conditions_conv<s>.jsonl``，
    schema 与 ``data/qa_conditions_conv<s>.jsonl`` 相同（``rule_version="e3-llm-v1"``）。
    只把**问题本身 + 说话人词表 + 支持的字段/输出格式**给模型；
    **绝不**传标准答案、标注证据、或任何记忆内容。

``--assemble``（离线，**不付费**）
    把解析结果 + 塔上下文 + 冻结的 GT 解释成 E3 的记录（``arm="C2_llm"``）：
    ``experiments/e3/llm/conv-<s>/records.jsonl.gz``，字段与 Q1 记录同义。
    ``tools/build_e3_tables.py`` 直接吃这个文件（自动发现）。

公平性（与 C1 规则解析器一致）
------------------------------
条件类型只支持 **Speaker / Event Time / AND / Abstain**；说话人值必须落在该样本的
词表内（规则解析器同样用这份词表做归一化）。任何非法/无法解析的输出一律降级为
**abstain** 并记 ``abstain_reason_llm`` —— 宁可放弃过滤，也不要生成一个错的过滤器。

用法::

    # 离线自检（不调用模型）：打印一条 prompt + 用假输出验证转换/校验
    python tools/run_e3_llm_parse.py --session conv-26 --dry-run
    # 付费解析（先确认预算）
    python tools/run_e3_llm_parse.py --session conv-30 --model deepseek-v4-flash
    # 离线装配记录
    python tools/run_e3_llm_parse.py --session conv-30 --assemble
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "src"))   # mandol.llm.llm_client

RULE_VERSION = "e3-llm-v1"
DEFAULT_MODEL = "deepseek-v4-flash"
K_VALUES = (1, 10, 50)

#: The two prompt variants and the arm / directory each one writes.
#:
#: ``default``    = C2_llm —— 忠实抽取（模型只被要求"有明确依据时给出条件"）。
#: ``evict-safe`` = C3_llm —— **弃证感知**：每条候选条件先过一道"有没有不满足它、
#:                  却仍能正确回答问题的记忆？"的检查，命中即不许当硬条件；拿不准就返回空条件。
#:                  这不需要动融合索引架构，只在解析器一侧。
VARIANTS: Dict[str, Dict[str, str]] = {
    "default": {"arm": "C2_llm", "dir": "llm", "file_tag": "e3_llm_conditions",
                "version": "e3-llm-v1"},
    "evict-safe": {"arm": "C3_llm", "dir": "llm3", "file_tag": "e3_llm3_conditions",
                   "version": "e3-llm-v2-evict-safe"},
}


# ---------------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You extract a STRUCTURAL filter condition from a question about a
personal conversation memory store. You are given:
  * the question text only;
  * the closed list of speakers taking part in this conversation.
Do NOT use any other knowledge about the answer. If the question does not contain an
explicit, reliable structural constraint, you must ABSTAIN.

Supported condition types (ONLY these):
  * speaker: the question explicitly names one of the listed speakers
  * event_time: the question explicitly names a time window, given as ISO dates
  * AND: combine several of the above
  * abstain: no reliable structural constraint

Respond with ONE JSON object, nothing else:
  {"abstain": false, "conditions": {"op": "AND", "children": [
     {"type": "attribute", "field": "speaker", "value": "<one of the listed names>"}]}}
or
  {"abstain": true, "conditions": null, "reason": "<short reason>"}

Rules:
  * "speaker" values MUST be spelled exactly as in the listed names.
  * "event_time" children look like {"type": "time", "start": "YYYY-MM-DD",
    "end": "YYYY-MM-DD"} with a half-open window [start, end).
  * Use only the fields "speaker" and "event_time". No other field is available.
  * When in doubt, abstain.
"""


#: C3 的 system prompt：**弃证感知**（用户提出的那条要求）。
#:
#: 一个硬条件的效果是把不满足它的记忆从候选集里**删掉**。所以只有当"不满足它的记忆里
#: 不可能有能正确回答问题的"时，它才是安全的。这条检查现在被写成显式的判断步骤，
#: 并要求"拿不准就返回空条件"。
SYSTEM_PROMPT_EVICT_SAFE = """You extract a STRUCTURAL filter condition from a question about a
personal conversation memory store. You are given:
  * the question text only;
  * the closed list of speakers taking part in this conversation.
Do NOT use any other knowledge about the answer.

A hard condition DELETES memories: every memory that does not satisfy it is removed from
the candidate set before retrieval. So, before you emit ANY condition, apply this test to
EACH candidate condition you are considering:

    "Is there a memory that does NOT satisfy this condition, yet would still let the
     question be answered correctly?"

  * If YES  -> do NOT use that condition as a hard condition. Drop it.
  * If you cannot tell -> treat it as YES: do not use it, and prefer abstaining.
  * Only when you are confident that every memory needed to answer the question satisfies
    the condition may you keep it.

Supported condition types (ONLY these):
  * speaker: the question explicitly names one of the listed speakers
  * event_time: the question explicitly names a time window, given as ISO dates
  * AND: combine several conditions that EACH survived the test above
  * abstain: nothing survived the test above -> return empty conditions

Respond with ONE JSON object, nothing else:
  {"abstain": false, "conditions": {"op": "AND", "children": [
     {"type": "attribute", "field": "speaker", "value": "<one of the listed names>"}]}}
or, whenever the test above fails for every candidate, or you are unsure:
  {"abstain": true, "conditions": null, "reason": "<short reason>"}

Rules:
  * "speaker" values MUST be spelled exactly as in the listed names.
  * "event_time" children look like {"type": "time", "start": "YYYY-MM-DD",
    "end": "YYYY-MM-DD"} with a half-open window [start, end).
  * Use only the fields "speaker" and "event_time". No other field is available.
  * Abstaining is a SUCCESS when the test fails. Never emit a condition "just in case".
"""


def system_prompt_for(variant: str) -> str:
    return SYSTEM_PROMPT_EVICT_SAFE if variant == "evict-safe" else SYSTEM_PROMPT


def build_user_prompt(question: str, speakers: Sequence[str], *,
                      variant: str = "default") -> str:
    tail = "\n\nReturn the JSON object."
    if variant == "evict-safe":
        tail = ("\n\nFor each candidate condition, first answer: could a memory that does NOT "
                "satisfy it still answer this question correctly? Drop any condition where the "
                "answer is yes or unknown; if nothing survives, return abstain=true with "
                "conditions=null. Then return the JSON object.")
    return (
        "Speakers in this conversation:\n  "
        + ", ".join(speakers)
        + "\n\nQuestion:\n  " + question.strip()
        + tail
    )


# ---------------------------------------------------------------------------
# output validation: LLM JSON -> frozen condition spec
# ---------------------------------------------------------------------------

class ParseError(ValueError):
    pass


def _norm_speaker(value: str, aliases: Dict[str, str]) -> Optional[str]:
    key = str(value).strip()
    for candidate in (key, key.lower(), key.title()):
        if candidate in aliases:
            return aliases[candidate]
    return None


def _time_spec(node: Dict[str, Any]) -> Dict[str, Any]:
    start, end = node.get("start"), node.get("end")
    if not start or not end:
        raise ParseError("time child needs both start and end")
    try:
        lo = datetime.fromisoformat(str(start)[:10])
        hi = datetime.fromisoformat(str(end)[:10])
    except ValueError as exc:
        raise ParseError(f"time child not ISO dates: {exc}") from exc
    if hi <= lo:
        raise ParseError("time child has end <= start")
    # A window must be representable as an epoch on this platform.  conv-42 qid
    # 136 came back as "0001-01-01 .. 2022-07-10" -- semantically "from the
    # beginning", but `datetime.timestamp()` raises OSError [Errno 22] on
    # Windows, and the same value would break the index on any platform with a
    # different epoch.  Reject it as a condition (-> abstain), do not clamp:
    # clamping would silently invent a bound the model never gave.
    try:
        lo.timestamp()
        hi.timestamp()
    except (OSError, OverflowError, ValueError) as exc:
        raise ParseError(f"time window outside the representable epoch range: {exc}") from exc
    return {"kind": "time_range", "axis": "event",
            "start": lo.isoformat(), "end": hi.isoformat()}


def spec_from_llm(payload: Dict[str, Any],
                  aliases: Dict[str, str]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """LLM JSON -> ``condition_from_spec``-compatible spec (or ``None`` + abstain)."""
    if not isinstance(payload, dict):
        raise ParseError("response is not a JSON object")
    if payload.get("abstain"):
        return None, []
    node = payload.get("conditions")
    if not node:
        raise ParseError("abstain=false but conditions is empty")

    used: List[str] = []

    def convert(n: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(n, dict):
            raise ParseError("child is not an object")
        op = str(n.get("op") or "").upper()
        if op in ("AND", "OR"):
            if op == "OR":
                raise ParseError("OR is not supported by this parser (公平性: 与 C1 相同)")
            kids = n.get("children") or []
            if not kids:
                raise ParseError("AND with no children")
            return {"kind": "all_of", "children": [convert(k) for k in kids]}
        kind = str(n.get("type") or "").lower()
        if kind in ("attribute", "attr", "speaker"):
            field = str(n.get("field") or n.get("attr") or kind)
            if field != "speaker":
                raise ParseError(f"unsupported field {field!r} (only speaker)")
            name = _norm_speaker(n.get("value"), aliases)
            if name is None:
                raise ParseError(f"speaker {n.get('value')!r} not in the sample vocabulary")
            used.append("speaker")
            return {"kind": "attr", "attr": "speaker", "value": name, "op": "eq"}
        if kind in ("time", "time_range", "event_time"):
            used.append("time")
            return _time_spec(n)
        raise ParseError(f"unsupported child type {kind!r}")

    spec = convert(node)
    return spec, used


def load_aliases(path: Path) -> Tuple[List[str], Dict[str, str]]:
    """(canonical names, alias -> canonical) from the frozen speaker inventory."""
    inv = json.loads(path.read_text(encoding="utf-8"))
    names, aliases = [], {}
    for part in inv.get("participants", []):
        name = part["name"]
        names.append(name)
        aliases[name] = name
        for a in part.get("aliases", []):
            aliases[str(a["alias"])] = name
    return names, aliases


def load_questions(path: Path) -> List[Dict[str, Any]]:
    with io.open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# phase 1: the paid parse
# ---------------------------------------------------------------------------

def parse_session(session: str, *, model: str, limit: int = 0,
                  out_path: Path, dry_run: bool, resume: bool = True,
                  max_calls: int = 0, variant: str = "default") -> int:
    meta = VARIANTS[variant]
    cond_path = REPO_ROOT / "data" / f"qa_conditions_{session.replace('-', '')}.jsonl"
    spk_path = REPO_ROOT / "data" / f"sample-speakers-{session.replace('-', '')}.json"
    rows = load_questions(cond_path)
    if limit:
        rows = rows[:limit]
    names, aliases = load_aliases(spk_path)
    print(f"session {session}: {len(rows)} questions, speakers={names}")

    if dry_run:
        demo = rows[0]
        print("\n--- system prompt -------------------------------------------------")
        print(system_prompt_for(variant))
        print("--- user prompt (first question) ----------------------------------")
        print(build_user_prompt(demo["question"], names, variant=variant))
        print("--- validator self-test -------------------------------------------")
        canned = [
            ({"abstain": False, "conditions": {"op": "AND", "children": [
                {"type": "attribute", "field": "speaker", "value": names[0]}]}}, "ok"),
            ({"abstain": True, "conditions": None, "reason": "no explicit constraint"}, "abstain"),
            ({"abstain": False, "conditions": {"op": "AND", "children": [
                {"type": "attribute", "field": "speaker", "value": "Nobody"}]}}, "reject: unknown speaker"),
            ({"abstain": False, "conditions": {"op": "OR", "children": [
                {"type": "attribute", "field": "speaker", "value": names[0]}]}}, "reject: OR"),
            ({"abstain": False, "conditions": {"op": "AND", "children": [
                {"type": "time", "start": "2023-05-08", "end": "2023-05-09"}]}}, "ok: time"),
        ]
        for payload, label in canned:
            try:
                spec, used = spec_from_llm(payload, aliases)
                print(f"  {label:24s} -> spec={json.dumps(spec, ensure_ascii=False)[:80]} used={used}")
            except ParseError as exc:
                print(f"  {label:24s} -> abstain ({exc})")
        return 0

    from mandol.llm.llm_client import LLMClient

    # ---- resume: never pay twice for the same question -------------------
    # A 755-call run that dies at call 400 must not re-buy the first 400.  An
    # existing output row counts as done when it has a non-empty `raw` (i.e. the
    # model actually answered) -- an empty `raw` is a failed call and will be
    # retried.
    done: Dict[int, Dict[str, Any]] = {}
    if resume and out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            if str(old.get("raw") or "").strip():
                done[int(old["qid"])] = old
    out_rows: List[Dict[str, Any]] = [done[int(r["qid"])] for r in rows
                                      if int(r["qid"]) in done]
    todo = [r for r in rows if int(r["qid"]) not in done]
    print(f"resume          : {len(done)} already parsed, {len(todo)} to call"
          f" (of {len(rows)})")
    if max_calls and len(todo) > max_calls:
        todo = todo[:max_calls]
        print(f"  --max-calls {max_calls}: stopping after {len(todo)} call(s)")

    client = LLMClient(model_name=model)
    calls = 0
    t0 = time.time()
    for i, row in enumerate(todo, 1):
        prompt = system_prompt_for(variant) + "\n" + build_user_prompt(
            row["question"], names, variant=variant)
        text, error = "", None
        for attempt in range(3):
            try:
                calls += 1
                out = client.generate_answer(prompt=prompt, temperature=0.0,
                                             max_tokens=300, json_format=True)
                text = "" if out is None else str(out)
                if text.strip():
                    break
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(2.0 ** attempt)
        spec, used, abstain, reason = None, [], True, None
        if not text.strip():
            reason = f"no_response: {error or 'empty'}"
        else:
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
                reason = "not_json"
            if payload is not None:
                try:
                    spec, used = spec_from_llm(payload, aliases)
                    abstain = spec is None
                    reason = None if not abstain else str(payload.get("reason") or "model_abstained")
                except ParseError as exc:
                    abstain, reason = True, f"rejected: {exc}"
        out_rows.append({
            "qid": row["qid"],
            "question": row["question"],
            "question_sha256": row.get("question_sha256"),
            "rule_version": meta["version"],
            "variant": variant,
            "arm": meta["arm"],
            "constraint": spec,
            "rules": used,
            "abstain": abstain,
            "abstain_reason": reason,
            "model": model,
            "raw": text[:2000],
        })
        if i % 25 == 0 or i == len(todo):
            print(f"  parsed {i}/{len(rows)}  ({time.time() - t0:.0f}s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_abstain = sum(1 for r in out_rows if r["abstain"])
    print(f"wrote {out_path}  ({len(out_rows)} rows, abstain {n_abstain})")
    return 0


# ---------------------------------------------------------------------------
# phase 2: the free assembly
# ---------------------------------------------------------------------------

def assemble_session(session: str, *, conditions: Path, variant: str = "default") -> int:
    meta = VARIANTS[variant]
    from build_constraint_queries import find_snapshot_root
    from build_qa_conditions import condition_from_spec
    from run_qa_evidence_eval import TOWER_DIR
    from mandol.core.semantic_graph import SemanticGraph

    root = find_snapshot_root(None)
    graph = SemanticGraph.load_graph(str(Path(root) / TOWER_DIR / session))
    ctx = graph.constraint_context()
    universe = int(ctx.total_units)

    # the gold evidence set is a property of the QUESTION, not of an arm:
    # take it from the frozen Q1 records.
    q1 = (REPO_ROOT / "experiments" / "q1" / "records.jsonl.gz") if session == "conv-26" \
        else (REPO_ROOT / "experiments" / "q1_confirm" / session / "records.jsonl.gz")
    gt: Dict[str, List[str]] = {}
    with gzip.open(q1, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["arm"] == "A1_parser":
                gt[str(r["qid"])] = list(r["gt_uids"])

    rows = load_questions(conditions)
    out_dir = REPO_ROOT / "experiments" / "e3" / meta["dir"] / session
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for row in rows:
        qid = str(row["qid"])
        if qid not in gt:
            continue
        cond = condition_from_spec(row.get("constraint"))
        cand = cond.evaluate(ctx) if cond is not None else None
        cand_uids = set(ctx.uids_for_int_ids(cand.int_ids)) if cand is not None \
            else set(ctx.uids_for_int_ids(range(universe)))
        gold = set(gt[qid])
        records.append({
            "qid": qid,
            "session": session,
            "arm": meta["arm"],
            "variant": variant,
            "question": row["question"],
            "rules": row.get("rules") or [],
            "abstain": bool(row.get("abstain")),
            "abstain_reason": row.get("abstain_reason"),
            "universe": universe,
            "candidate_size": len(cand_uids),
            "gt_size": len(gold),
            "gt_outside_candidates": len(gold - cand_uids),
            "evicted": not gold <= cand_uids,
            "gt_uids": sorted(gold),
        })
    path = out_dir / "records.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path}  ({len(records)} rows, arm={meta['arm']}, universe={universe})")
    return 0


def revalidate_session(session: str, *, out_path: Path) -> int:
    """Re-run the validator on the SAVED raw responses (no model call).

    The raw text of every response is stored, so a validator fix (e.g. rejecting
    an out-of-range time window) can be applied to an existing file without
    re-parsing anything.  A row whose raw text no longer validates becomes an
    abstain with the rejection reason -- never silently dropped.
    """
    spk_path = REPO_ROOT / "data" / f"sample-speakers-{session.replace('-', '')}.json"
    _names, aliases = load_aliases(spk_path)
    rows = load_questions(out_path)
    changed = 0
    for row in rows:
        raw = str(row.get("raw") or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        try:
            spec, used = spec_from_llm(payload, aliases)
            abstain = spec is None
            reason = None if not abstain else str(payload.get("reason") or "model_abstained")
        except ParseError as exc:
            spec, used, abstain, reason = None, [], True, f"rejected: {exc}"
        new = dict(row)
        new.update({"constraint": spec, "rules": used, "abstain": abstain,
                    "abstain_reason": reason})
        if (new["constraint"] != row.get("constraint")
                or bool(new["abstain"]) != bool(row.get("abstain"))):
            changed += 1
            print(f"  qid {row['qid']}: -> abstain={abstain} reason={reason}")
        row.update({k: new[k] for k in ("constraint", "rules", "abstain", "abstain_reason")})
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
    print(f"revalidated {out_path.name}: {changed} row(s) changed, "
          f"{sum(1 for r in rows if r['abstain'])} abstain")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="default",
                    help="prompt variant: default (C2_llm) or evict-safe (C3_llm)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="no model call: print one prompt + validate canned outputs")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-parse every question even if the output file has it")
    ap.add_argument("--max-calls", type=int, default=0,
                    help="cap the number of model calls in this invocation (0 = no cap)")
    ap.add_argument("--assemble", action="store_true",
                    help="offline: build experiments/e3/llm/<s>/records.jsonl.gz from conditions")
    ap.add_argument("--revalidate", action="store_true",
                    help="offline: re-run the validator over the saved raw responses")
    ap.add_argument("--conditions", default=None,
                    help="conditions file for --assemble (default data/e3_llm_conditions_<s>.jsonl)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = VARIANTS[args.variant]
    out_path = Path(args.out) if args.out else (
        REPO_ROOT / "data"
        / f"{meta['file_tag']}_{args.session.replace('-', '')}.jsonl")

    if args.revalidate:
        return revalidate_session(args.session, out_path=out_path)

    if args.assemble:
        cond = Path(args.conditions) if args.conditions else out_path
        if not cond.exists():
            print(f"  !! {cond} 不存在——先跑付费解析（去掉 --assemble）")
            return 1
        return assemble_session(args.session, conditions=cond, variant=args.variant)

    return parse_session(args.session, model=args.model, limit=args.limit,
                         out_path=out_path, dry_run=args.dry_run,
                         resume=not args.no_resume, max_calls=args.max_calls,
                         variant=args.variant)


if __name__ == "__main__":
    raise SystemExit(main())
