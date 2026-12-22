#!/usr/bin/env python3
"""Q1 part 2 -- evidence retrieval on LoCoMo QA (conv-26), parser vs baseline.

What this measures
------------------
LoCoMo's own QA split annotates, for each question, the **dialogue turns that
support the answer** (``qa[].evidence``, resolved to L0 units).  That makes the
retrieval half of a QA evaluation measurable with no language model:

    Evidence Recall@K  = |top-K returned uids  ∩  annotated evidence| / |evidence|

Arms
----
``A0_legacy``
    The original system: fused semantic recall over the whole tower universe,
    no structural condition.  Channel set, fusion and rerank are frozen to the
    E1a/E1b/E2 values so the baseline is comparable to those rounds.
``A1_parser``
    The P4 pipeline (``Planner`` -> ``Executor``) fed with the **frozen
    question-only condition** from ``tools/build_qa_conditions.py``.  When the
    parser abstains, the constraint is ``None`` and the arm must fall back to
    the original retrieval -- which this tool *asserts* rather than assumes.
``A_weak_L0``
    ``memory_level = L0`` only.  Not a question-derived condition: it is the
    weak-condition regression check the work order asked for.
``A_oracle_scope``
    Candidate scope = the annotated evidence itself, scored inside that scope.
    This is an **oracle upper bound**, used only to validate the harness (if it
    does not reach recall 1.0, the harness is wrong).  It is never reported as
    a system result.

Attribution, not just an average
--------------------------------
Every query is labelled with what the condition *did*:

``triggered_kept``     condition fired and every gold uid is inside the candidate set
``triggered_evicted``  condition fired and at least one gold uid is outside it
``abstain``            the parser declined to emit a condition (fallback path)

The three buckets are reported separately: a mean that mixes them hides the only
thing that matters -- whether a loss comes from the filter or from the retriever.

conv-26 is the **development set**.  Q0 already used its eviction tables to make
design decisions, so nothing here is a generalisation claim.

Usage::

    python tools/run_qa_evidence_eval.py --out experiments/q1 [--quiet] [--hf-offline]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_constraint_queries import find_snapshot_root  # noqa: E402
from build_qa_conditions import (  # noqa: E402
    RULES_VERSION,
    condition_from_spec,
)
from run_evaluation import force_hf_offline, quiet_logs  # noqa: E402
from run_routing_experiment import (  # noqa: E402
    CHANNELS,
    FUSION,
    K_VALUES,
    RERANK,
    TOP_K,
    _arm_row,
    _macro,
    _paired_delta,
    _to_pairs,
)

EVIDENCE_FILE = REPO_ROOT / "data" / "gt_conv26_evidence.jsonl"
CONDITION_FILE = REPO_ROOT / "data" / "qa_conditions_conv26.jsonl"

TOWER_DIR = "hierarchical_content"

CATEGORY_NAMES = {1: "AGGREGATION", 2: "TEMPORAL", 3: "OPEN_DOMAIN",
                  4: "SIMPLE_FACT", 5: "ADVERSARIAL"}

ARMS = ("A0_legacy", "A1_parser", "A_weak_L0", "A_oracle_scope")
#: E3/E4 的 C2 / C3 臂：**同一套检索**，只是硬条件由 LLM 解析器给出。
#: C2 = 忠实抽取；C3 = **弃证感知**（prompt 里加"不满足它却仍能答对的记忆存在则不许当硬条件"）。
#: 需要 ``--llm-conditions`` 提供第二份条件文件（与规则那份同 schema）。
#: 默认不在 ARMS 里，所以既有四条臂的记录与既有报告**逐位不变**。
ARM_C2 = "C2_llm"
ARM_C3 = "C3_llm"
LLM_ARMS = (ARM_C2, ARM_C3)
ARMS_ALL = ARMS + LLM_ARMS


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Question:
    qid: int
    question: str
    category: int
    category_name: str
    spec: Dict[str, Any]
    gt_uids: List[str]


def load_questions(root: Path, sample: str, condition_file: Optional[Path] = None,
                   evidence_file: Optional[Path] = None,
                   llm_condition_file: Optional[Path] = None
                   ) -> Tuple[List[Question], Dict[str, Any]]:
    """Join the frozen conditions, the QA items and the evidence mapping.

    ``llm_condition_file``（可选）是第二份条件文件（LLM 解析器那份，同 schema）。
    它只往 ``Question.spec`` 里加三个键：``constraint_llm`` / ``abstain_llm`` /
    ``rules_llm``（以及 ``abstain_reason_llm``），**不改**规则那份的任何字段——
    于是 ``A1_parser`` 臂与既有记录逐位不变，``C2_llm`` 臂用自己那份条件。
    两边的 ``question`` 必须逐字相同，否则报错（和规则文件的 join 一样严格）。

    The join key is ``qid`` and every join is verified, not assumed: the frozen
    file already carries the question, so a question that differs from
    ``locomo10.json`` is a hard error rather than a silent misalignment.

    ``condition_file`` / ``evidence_file`` default to the conv-26 paths.  A
    confirmation session passes its own: the conditions come from
    ``data/qa_conditions_<sample>.jsonl`` and the evidence mapping from the
    session's own ``verify_evidence_mapping.py --dump-gt`` output, which cannot
    exist until that session's snapshot does.
    """
    condition_file = condition_file or CONDITION_FILE
    evidence_file = evidence_file or EVIDENCE_FILE
    if not condition_file.is_file():
        raise SystemExit(
            f"missing frozen conditions: {condition_file}\n"
            "run tools/build_qa_conditions.py first"
        )
    sidecar = condition_file.with_suffix(".sha256")
    frozen_digest = sha256_of(condition_file)
    if sidecar.is_file():
        recorded = sidecar.read_text(encoding="utf-8").strip()
        if recorded != frozen_digest:
            raise SystemExit(
                f"frozen condition set does not match its .sha256 sidecar\n"
                f"  sidecar: {recorded}\n  file   : {frozen_digest}"
            )
    if not evidence_file.is_file():
        raise SystemExit(
            f"missing evidence mapping: {evidence_file}\n"
            "run tools/verify_evidence_mapping.py --sample <id> --dump-gt <path>"
        )

    frozen = [json.loads(line) for line in
              condition_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_qid = {int(row["qid"]): row for row in frozen}

    data = json.loads((root / "locomo10.json").read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None)
    if item is None:
        raise SystemExit(f"sample {sample!r} not found in locomo10.json")
    qa = item.get("qa") or []

    evidence = [json.loads(line) for line in
                evidence_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt_by_qid = {int(row["qid"]): list(row.get("gt_uids") or []) for row in evidence}

    llm_by_qid: Dict[int, Dict[str, Any]] = {}
    if llm_condition_file is not None:
        if not llm_condition_file.is_file():
            raise SystemExit(f"missing LLM condition file: {llm_condition_file}")
        llm_rows = [json.loads(line) for line in
                    llm_condition_file.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        llm_by_qid = {int(r["qid"]): r for r in llm_rows}

    questions: List[Question] = []
    skipped: List[Dict[str, Any]] = []
    for qid in sorted(by_qid):
        row = by_qid[qid]
        if not (0 <= qid < len(qa)):
            raise SystemExit(f"frozen qid {qid} is outside the QA list")
        if qa[qid].get("question") != row["question"]:
            raise SystemExit(
                f"question mismatch at qid {qid}: the frozen file is stale"
            )
        if llm_condition_file is not None:
            llm_row = llm_by_qid.get(qid)
            if llm_row is None:
                raise SystemExit(f"LLM condition file has no qid {qid}")
            if llm_row["question"] != row["question"]:
                raise SystemExit(
                    f"question mismatch between the two condition files at qid {qid}")
            row = dict(row)
            row["constraint_llm"] = llm_row.get("constraint")
            row["abstain_llm"] = bool(llm_row.get("abstain"))
            row["abstain_reason_llm"] = llm_row.get("abstain_reason")
            row["rules_llm"] = llm_row.get("rules") or []
        gt = gt_by_qid.get(qid) or []
        category = int(qa[qid].get("category") or 0)
        if not gt:
            skipped.append({"qid": qid, "category": CATEGORY_NAMES.get(category, "?"),
                            "reason": "no annotated evidence"})
            continue
        questions.append(Question(
            qid=qid,
            question=row["question"],
            category=category,
            category_name=CATEGORY_NAMES.get(category, f"UNKNOWN({category})"),
            spec=row,
            gt_uids=gt,
        ))

    meta = {
        "rules_version": RULES_VERSION,
        "frozen_file": str(condition_file.name),
        "frozen_sha256": frozen_digest,
        "frozen_rows": len(frozen),
        "evidence_file": str(evidence_file.name),
        "evidence_sha256": sha256_of(evidence_file),
        "scored": len(questions),
        "skipped": skipped,
    }
    return questions, meta


# ---------------------------------------------------------------------------
# one query, all four arms
# ---------------------------------------------------------------------------

def run_query(question: Question, ctx: Any, multi: Any,
              arms: Sequence[str] = ARMS) -> List[Dict[str, Any]]:
    """Run the requested arms for one question.  Imports are local: the query
    layer must stay importable without ``faiss``/``rustworkx``.

    ``arms`` defaults to the original four, so an existing invocation produces
    exactly the same records.  ``C2_llm`` is only run when it is asked for *and*
    ``--llm-conditions`` was supplied (otherwise there is no condition to run).
    """
    from mandol.query import AttrCond, CandidateSet, Executor, MemoryQuery, Planner
    from mandol.query.retriever_adapter import SmartSearchRetrieverAdapter

    universe = ctx.total_units
    gt = set(question.gt_uids)
    records: List[Dict[str, Any]] = []

    # --- the frozen condition, evaluated once -----------------------------
    cond = condition_from_spec(question.spec.get("constraint"))
    candidate: Optional[Any] = cond.evaluate(ctx) if cond is not None else None
    candidate_size = int(candidate.size) if candidate is not None else universe
    cand_uids = set(ctx.uids_for_int_ids(candidate.int_ids)) if candidate is not None else None
    evicted = bool(cand_uids is not None and not gt <= cand_uids)
    if cond is None:
        bucket = "abstain"
    elif evicted:
        bucket = "triggered_evicted"
    else:
        bucket = "triggered_kept"

    def record(arm: str, pairs: Sequence[Tuple[str, float]], *, requested: int,
               route: str, raw_pool: Optional[int], error: Optional[str] = None,
               override: Optional[Dict[str, Any]] = None) -> None:
        row = _arm_row(
            qid=str(question.qid),
            tower=TOWER_DIR,
            category=question.category_name,
            arm=arm,
            ranked_pairs=pairs,
            gt=gt,
            universe=universe,
            candidate_size=candidate_size if arm != "A0_legacy" else universe,
            requested_fetch=requested,
            raw_pool_size=raw_pool,
            eligible_survivors=len(pairs),
            executed_route=route,
            routing={},
            declared_fetch=requested,
            fetch_clamped=False,
            error=error,
        )
        ranked = row["hit_uids"]
        row.update({
            "question": question.question,
            "bucket": bucket,
            "abstain": cond is None,
            "abstain_reason": question.spec.get("abstain_reason"),
            "rules": question.spec.get("rules") or [],
            "evicted": evicted,
            "gt_uids": sorted(gt),
            "all_gt_in_topk": {
                str(k): float(all(uid in ranked[:k] for uid in gt)) for k in K_VALUES
            },
            "all_gt_returned": float(all(uid in ranked for uid in gt)),
            # Two different failures, two different fields.  Conflating them made
            # a "missed by the retriever" question print as "evicted by the
            # condition": 63 triggered queries miss at least one gold unit, but
            # only 48 of them lose it to the condition.
            "gt_outside_candidates": (
                len(gt - cand_uids) if cand_uids is not None else 0
            ),
            "evidence_deficit": len(gt) - sum(1 for uid in ranked if uid in gt),
        })
        if override:
            # an arm whose condition differs from the frozen parser's (C2_llm)
            # must report ITS OWN candidate/eviction fields, never the rule's.
            row.update(override)
        records.append(row)

    # --- A0: the original system, no condition ----------------------------
    if "A0_legacy" in arms:
        started = time.perf_counter()
        raw = multi.smart_search(
            question.question, methods=list(CHANNELS), top_k=TOP_K,
            fusion_method=FUSION, rerank_method=RERANK,
        )
        a0_ms = (time.perf_counter() - started) * 1000.0
        a0_pairs = _to_pairs(raw)
        record("A0_legacy", a0_pairs, requested=TOP_K, route="unconstrained",
               raw_pool=len(a0_pairs))
        records[-1]["e2e_ms"] = a0_ms

    # --- A1: frozen parser + the P4 pipeline ------------------------------
    if "A1_parser" in arms:
        query = MemoryQuery(
            semantic_text=question.question,
            constraints=cond,
            methods=tuple(CHANNELS),
            fusion=FUSION,
            top_k=TOP_K,
            rerank=RERANK,
        )
        adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
        plan = Planner(ctx).plan(query)
        started = time.perf_counter()
        result = Executor(ctx, adapter).run(plan)
        a1_ms = (time.perf_counter() - started) * 1000.0
        a1_pairs = [(hit.uid, hit.score) for hit in result.hits]
        record("A1_parser", a1_pairs,
               requested=int(getattr(plan, "over_fetch", 0) or TOP_K),
               route=getattr(result.routing, "value", str(result.routing)),
               raw_pool=None)
        records[-1]["e2e_ms"] = a1_ms
        records[-1]["routing_changed"] = bool(result.routing_changed)

    # --- the weak-condition regression check ------------------------------
    if "A_weak_L0" in arms:
        weak_query = MemoryQuery(
            semantic_text=question.question,
            constraints=AttrCond("memory_level", "L0"),
            methods=tuple(CHANNELS),
            fusion=FUSION,
            top_k=TOP_K,
            rerank=RERANK,
        )
        weak_adapter = SmartSearchRetrieverAdapter.for_query(multi, weak_query)
        weak_plan = Planner(ctx).plan(weak_query)
        started = time.perf_counter()
        weak_result = Executor(ctx, weak_adapter).run(weak_plan)
        weak_ms = (time.perf_counter() - started) * 1000.0
        record("A_weak_L0", [(hit.uid, hit.score) for hit in weak_result.hits],
               requested=int(getattr(weak_plan, "over_fetch", 0) or TOP_K),
               route=getattr(weak_result.routing, "value", str(weak_result.routing)),
               raw_pool=None)
        records[-1]["e2e_ms"] = weak_ms

    # --- oracle scope: harness validation only ----------------------------
    if "A_oracle_scope" in arms and "A1_parser" in arms:
        oracle_ids = ctx.int_ids_for_uids(sorted(gt))
        oracle_cands = CandidateSet(oracle_ids, universe)
        # the adapter MUST be attached: Executor(ctx, None).run_score_phase would
        # return [] silently, which is how an earlier round mistook "no retriever"
        # for "no hits".  The scope is the evidence itself, so any non-zero answer
        # here would be a harness bug.
        oracle_adapter = SmartSearchRetrieverAdapter.for_query(multi, query)
        started = time.perf_counter()
        hits, _trace = Executor(ctx, oracle_adapter).run_score_phase(
            question.question, oracle_cands, top_k=TOP_K
        )
        oracle_ms = (time.perf_counter() - started) * 1000.0
        record("A_oracle_scope", [(hit.uid, hit.score) for hit in hits],
               requested=TOP_K, route="oracle-scoped", raw_pool=None)
        records[-1]["candidate_size"] = len(gt)
        records[-1]["e2e_ms"] = oracle_ms

    # --- C2 / C3: the LLM parser's condition, same retrieval pipeline -------
    # One block per requested LLM arm (they differ only in the *condition file*
    # that was merged into question.spec).  A record carries ITS OWN candidate /
    # eviction fields (never the rule parser's), because `bucket` / `evicted` /
    # `gt_outside_candidates` are parser-level properties (see the note in
    # tools/build_e3_tables.py).
    for llm_arm in LLM_ARMS:
        if llm_arm not in arms or "constraint_llm" not in question.spec:
            continue
        llm_cond = condition_from_spec(question.spec.get("constraint_llm"))
        llm_cand = llm_cond.evaluate(ctx) if llm_cond is not None else None
        llm_cand_uids = (set(ctx.uids_for_int_ids(llm_cand.int_ids))
                         if llm_cand is not None else None)
        llm_evicted = bool(llm_cand_uids is not None and not gt <= llm_cand_uids)
        llm_override = {
            "bucket": ("abstain" if llm_cond is None else
                       ("triggered_evicted" if llm_evicted else "triggered_kept")),
            "abstain": llm_cond is None,
            "abstain_reason": question.spec.get("abstain_reason_llm"),
            "rules": question.spec.get("rules_llm") or [],
            "evicted": llm_evicted,
            "gt_outside_candidates": (len(gt - llm_cand_uids)
                                      if llm_cand_uids is not None else 0),
            "candidate_size": (int(llm_cand.size) if llm_cand is not None else universe),
        }
        llm_query = MemoryQuery(
            semantic_text=question.question,
            constraints=llm_cond,
            methods=tuple(CHANNELS),
            fusion=FUSION,
            top_k=TOP_K,
            rerank=RERANK,
        )
        llm_adapter = SmartSearchRetrieverAdapter.for_query(multi, llm_query)
        llm_plan = Planner(ctx).plan(llm_query)
        started = time.perf_counter()
        llm_result = Executor(ctx, llm_adapter).run(llm_plan)
        llm_ms = (time.perf_counter() - started) * 1000.0
        record(llm_arm, [(hit.uid, hit.score) for hit in llm_result.hits],
               requested=int(getattr(llm_plan, "over_fetch", 0) or TOP_K),
               route=getattr(llm_result.routing, "value", str(llm_result.routing)),
               raw_pool=None, override=llm_override)
        records[-1]["e2e_ms"] = llm_ms
        records[-1]["routing_changed"] = bool(llm_result.routing_changed)
    return records


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _fmt(value: Any, width: int = 9, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:{width}.{digits}f}"
    return f"{str(value):>{width}s}"


def print_arms_macro(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    macro = {arm: _macro([r for r in records if r["arm"] == arm]) for arm in ARMS}
    cover = {}
    for arm in ARMS:
        subset = [r for r in records if r["arm"] == arm]
        cover[arm] = {k: sum(r["all_gt_in_topk"][str(k)] for r in subset) / len(subset)
                      for k in K_VALUES}
        cover[arm]["all_returned"] = sum(r["all_gt_returned"] for r in subset) / len(subset)

    print()
    print("=" * 104)
    print("Q1  evidence retrieval on LoCoMo QA (conv-26, development set)")
    print("=" * 104)
    print("  Evidence Recall@K = |top-K ∩ annotated evidence| / |evidence|")
    print()
    header = ("arm", "n", "R@1", "R@5", "R@10", "R@50", "MRR", "nDCG@10",
              "cov@10", "cov@50", "cov_all", "returned")
    print("  " + "".join(_fmt(h, 11) for h in header))
    print("  " + "-" * 100)
    for arm in ARMS:
        m = macro[arm]
        c = cover[arm]
        cells = [arm, str(m["n"]),
                 f"{m['R@1']:.4f}", f"{m['R@5']:.4f}", f"{m['R@10']:.4f}",
                 f"{m['R@50']:.4f}", f"{m['MRR']:.4f}", f"{m['nDCG@10']:.4f}",
                 f"{c[10]:.4f}", f"{c[50]:.4f}", f"{c['all_returned']:.4f}",
                 f"{m['returned@50']:.1f}"]
        print("  " + "".join(_fmt(cell, 11) for cell in cells))
    print()
    print("  cov@K    = share of questions whose ENTIRE evidence set is inside top-K")
    print("  cov_all  = share of questions whose entire evidence set was returned at all")
    print("  A_oracle_scope is an oracle upper bound (scope = the evidence itself);")
    print("  it validates the harness and is not a system result.")
    return {"macro": macro, "coverage": cover}


def print_buckets(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print()
    print("-" * 104)
    print("attribution: what the condition did, and what it cost")
    print("-" * 104)
    buckets = ("triggered_kept", "triggered_evicted", "abstain")
    out: Dict[str, Any] = {}
    print("  " + "".join(_fmt(h, 12) for h in
                         ("bucket", "n", "A0 R@10", "A1 R@10", "Δ R@10",
                          "A0 R@50", "A1 R@50", "Δ R@50")))
    print("  " + "-" * 100)
    by_qid = defaultdict(dict)
    for r in records:
        by_qid[(r["qid"], r["arm"])] = r
    for bucket in buckets:
        qids = sorted({r["qid"] for r in records
                       if r["arm"] == "A0_legacy" and r["bucket"] == bucket},
                      key=lambda q: int(q))
        if not qids:
            continue
        def mean_delta(arm_a: str, arm_b: str, k: int) -> Tuple[float, float, float]:
            """(A0 mean, A1 mean, A1 - A0).  The sign convention matches the header."""
            a = [by_qid[(q, arm_a)]["recall"][str(k)] for q in qids]
            b = [by_qid[(q, arm_b)]["recall"][str(k)] for q in qids]
            return statistics.fmean(a), statistics.fmean(b), statistics.fmean(
                [y - x for x, y in zip(a, b)])
        a0_10, a1_10, d10 = mean_delta("A0_legacy", "A1_parser", 10)
        a0_50, a1_50, d50 = mean_delta("A0_legacy", "A1_parser", 50)
        print("  " + "".join(_fmt(cell, 12) for cell in
                             (bucket, str(len(qids)), f"{a0_10:.4f}", f"{a1_10:.4f}",
                              f"{d10:+.4f}", f"{a0_50:.4f}", f"{a1_50:.4f}",
                              f"{d50:+.4f}")))
        out[bucket] = {"n": len(qids), "A0_R@10": a0_10, "A1_R@10": a1_10,
                       "delta_R@10": d10, "A0_R@50": a0_50, "A1_R@50": a1_50,
                       "delta_R@50": d50}
    print()
    print("  triggered_evicted is a *failure mode of the parser*, not a leak: the")
    print("  condition was built from the question only, and it turned out to exclude")
    print("  the annotated evidence.  Those queries cannot recover under a hard filter.")
    return out


def print_by_category(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print()
    print("-" * 104)
    print("by category (A1_parser vs A0_legacy)")
    print("-" * 104)
    by_qid = {(r["qid"], r["arm"]): r for r in records}
    out: Dict[str, Any] = {}
    print("  " + "".join(_fmt(h, 12) for h in
                         ("category", "n", "A0 R@10", "A1 R@10", "improved",
                          "tied", "worsened", "A0 R@50", "A1 R@50")))
    print("  " + "-" * 100)
    categories = sorted({r["category"] for r in records if r["arm"] == "A0_legacy"})
    for category in categories:
        qids = sorted({r["qid"] for r in records
                       if r["arm"] == "A0_legacy" and r["category"] == category},
                      key=lambda q: int(q))
        a0 = [by_qid[(q, "A0_legacy")]["recall"]["10"] for q in qids]
        a1 = [by_qid[(q, "A1_parser")]["recall"]["10"] for q in qids]
        improved = sum(1 for x, y in zip(a1, a0) if x > y + 1e-12)
        worsened = sum(1 for x, y in zip(a1, a0) if x < y - 1e-12)
        tied = len(qids) - improved - worsened
        a0_50 = statistics.fmean([by_qid[(q, "A0_legacy")]["recall"]["50"] for q in qids])
        a1_50 = statistics.fmean([by_qid[(q, "A1_parser")]["recall"]["50"] for q in qids])
        print("  " + "".join(_fmt(cell, 12) for cell in
                             (category, str(len(qids)), f"{statistics.fmean(a0):.4f}",
                              f"{statistics.fmean(a1):.4f}", str(improved), str(tied),
                              str(worsened), f"{a0_50:.4f}", f"{a1_50:.4f}")))
        out[category] = {"n": len(qids), "A0_R@10": statistics.fmean(a0),
                         "A1_R@10": statistics.fmean(a1), "improved": improved,
                         "tied": tied, "worsened": worsened,
                         "A0_R@50": a0_50, "A1_R@50": a1_50}
    return out


def print_paired(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print()
    print("-" * 104)
    print("paired per-query deltas (A1_parser - A0_legacy), bootstrap 95% CI over queries")
    print("-" * 104)
    a0 = [r for r in records if r["arm"] == "A0_legacy"]
    a1 = [r for r in records if r["arm"] == "A1_parser"]
    out: Dict[str, Any] = {}
    print("  " + "".join(_fmt(h, 14) for h in
                         ("metric", "mean Δ", "median Δ", "improved", "tied",
                          "worsened", "CI low", "CI high", "excludes 0")))
    print("  " + "-" * 100)
    for label, path in (("R@1", ("recall", "1")), ("R@5", ("recall", "5")),
                        ("R@10", ("recall", "10")), ("R@50", ("recall", "50")),
                        ("nDCG@10", ("ndcg", "10")), ("nDCG@50", ("ndcg", "50"))):
        d = _paired_delta(a1, a0, path)
        print("  " + "".join(_fmt(cell, 14) for cell in
                             (label, f"{d['mean_delta']:+.4f}",
                              f"{d['median_delta']:+.4f}", str(d["improved"]),
                              str(d["tied"]), str(d["worsened"]),
                              f"{d['ci95'][0]:+.4f}", f"{d['ci95'][1]:+.4f}",
                              "yes" if d["excludes_zero"] else "no")))
        out[label] = d
    # MRR is a scalar, not a per-K dict
    mrr_a0 = [r["mrr"] for r in a0]
    mrr_a1 = [r["mrr"] for r in a1]
    d = {"mean_delta": statistics.fmean([x - y for x, y in zip(mrr_a1, mrr_a0)])}
    print(f"  MRR mean delta: {d['mean_delta']:+.4f}")
    out["MRR"] = d
    return out


def print_failure_list(records: Sequence[Dict[str, Any]], limit: int = 12) -> None:
    lost = [r for r in records if r["arm"] == "A1_parser" and r["evicted"]]
    print()
    print("-" * 104)
    print(f"queries whose evidence the condition excluded ({len(lost)})")
    print("-" * 104)
    print("  `outside` = gold units the condition removed from the candidate set;")
    print("  `missing` = gold units absent from the final ranking (may also be a")
    print("  plain retrieval miss -- the two numbers are kept apart on purpose).")
    for r in sorted(lost, key=lambda r: int(r["qid"]))[:limit]:
        print(f"  qid={r['qid']:>4s} [{r['category']}] rules={','.join(r['rules'])} "
              f"outside={r['gt_outside_candidates']}/{r['gt_size']} "
              f"missing={r['evidence_deficit']}/{r['gt_size']}")
        print(f"      {r['question'][:96]}")
    if len(lost) > limit:
        print(f"  ... {len(lost) - limit} more (full list in records.jsonl.gz)")

    # The two failure kinds must stay distinguishable in aggregate too.
    a1 = [r for r in records if r["arm"] == "A1_parser"]
    triggered = [r for r in a1 if not r["abstain"]]
    missed_any = [r for r in triggered if r["evidence_deficit"] > 0]
    units_total = sum(r["gt_size"] for r in a1)
    units_kept = sum(r["gt_size"] - r["gt_outside_candidates"] for r in a1)
    print()
    print("  evidence retention (the number the work order asked for):")
    print(f"    questions whose ENTIRE evidence survives the condition : "
          f"{len(triggered) - len(lost)}/{len(triggered)} = "
          f"{(len(triggered) - len(lost)) / len(triggered):.4f}")
    print(f"    evidence units kept in the candidate set               : "
          f"{units_kept}/{units_total} = {units_kept / units_total:.4f}")
    print(f"    triggered queries missing >=1 gold unit from the ranking: "
          f"{len(missed_any)} "
          f"(of which {len(lost)} lost it to the condition)")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--out", default=str(REPO_ROOT / "experiments" / "q1"))
    parser.add_argument("--conditions", default=None,
                        help="frozen condition set; default: "
                             "data/qa_conditions_<sample>.jsonl")
    parser.add_argument("--evidence", default=None,
                        help="evidence mapping; default: data/gt_conv26_evidence.jsonl "
                             "(a confirmation session passes its own)")
    parser.add_argument("--limit", type=int, default=0,
                        help="run only the first N scored questions (smoke test)")
    parser.add_argument("--arms", default=",".join(ARMS),
                        help="comma-separated arms to run (default: the original four; "
                             "add C2_llm with --llm-conditions)")
    parser.add_argument("--llm-conditions", default=None,
                        help="the LLM parser's condition file (same schema as the "
                             "rule conditions); enables the C2_llm arm")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--hf-offline", action="store_true")
    args = parser.parse_args()
    arms = tuple(a for a in args.arms.split(",") if a)
    unknown = [a for a in arms if a not in ARMS_ALL]
    if unknown:
        raise SystemExit(f"unknown arm(s): {unknown} (known: {list(ARMS_ALL)})")
    if any(a in LLM_ARMS for a in arms) and not args.llm_conditions:
        raise SystemExit("an LLM arm (C2_llm / C3_llm) needs --llm-conditions <file>")
    single_llm_arm = (len(arms) == 1 and arms[0] in LLM_ARMS)

    if args.hf_offline:
        force_hf_offline()
    if args.quiet:
        quiet_logs()

    root = find_snapshot_root(args.data_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    condition_file = (Path(args.conditions) if args.conditions else
                      REPO_ROOT / "data" /
                      f"qa_conditions_{args.sample.replace('-', '')}.jsonl")
    evidence_file = Path(args.evidence) if args.evidence else EVIDENCE_FILE
    llm_condition_file = Path(args.llm_conditions) if args.llm_conditions else None
    questions, meta = load_questions(root, args.sample, condition_file, evidence_file,
                                     llm_condition_file)
    if llm_condition_file is not None:
        meta["llm_condition_file"] = str(llm_condition_file.name)
        meta["llm_condition_sha256"] = sha256_of(llm_condition_file)
    if args.limit:
        questions = questions[:args.limit]

    print(f"snapshot root   : {root}")
    print(f"sample          : {args.sample}")
    print(f"frozen rules    : {meta['rules_version']}  "
          f"sha256={meta['frozen_sha256'][:16]}...")
    print(f"scored questions: {len(questions)}  "
          f"(skipped without evidence: {len(meta['skipped'])})")

    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import (
        AttrCond,
        CandidateSet,
        Executor,
        MemoryQuery,
        Planner,
    )

    graph = SemanticGraph.load_graph(str(root / TOWER_DIR / args.sample))
    ctx = graph.constraint_context()
    multi = graph.get_multi_retriever()
    if multi is None:
        raise SystemExit("get_multi_retriever() returned None -- cannot score")

    # ---- wiring checks: fail loudly, never silently ----------------------
    universe = ctx.total_units
    known_uids = set(ctx.uids_for_int_ids(range(universe)))
    missing_gt = sorted({uid for q in questions for uid in q.gt_uids
                         if uid not in known_uids})
    if missing_gt:
        raise SystemExit(f"{len(missing_gt)} evidence uid(s) are not in the tower "
                         f"universe, e.g. {missing_gt[:5]}")
    speaker_indexed = ctx.attr_known_ids("speaker") is not None
    if not speaker_indexed:
        raise SystemExit(
            "the production context does not index `speaker` (P5 missing?) -- "
            "an AttrCond on it would evaluate to the EMPTY set, not to an error"
        )
    triggered = [q for q in questions if q.spec.get("constraint")]
    print(f"tower universe  : {universe}   speaker indexed: {speaker_indexed}")
    print(f"conditions fired: {len(triggered)}/{len(questions)}")

    started = time.perf_counter()
    records: List[Dict[str, Any]] = []
    for index, question in enumerate(questions, start=1):
        records.extend(run_query(question, ctx, multi, arms))
        if index % 25 == 0 or index == len(questions):
            print(f"  ... {index}/{len(questions)} queries "
                  f"({time.perf_counter() - started:.0f}s)")
    elapsed = time.perf_counter() - started

    # ---- a single-arm run (C2_llm / C3_llm) skips the four-arm reporting ---
    # The reporting/checks below are written against the original four arms
    # (A0/A1/weak/oracle).  A single-LLM-arm run writes the same record schema
    # and a minimal manifest, so the downstream answer eval can consume it, but
    # it must not pretend to have the other arms.
    if single_llm_arm:
        records_path = out_dir / "records.jsonl.gz"
        with gzip.open(records_path, "wt", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest = {
            "sample": args.sample,
            "arm": arms[0],
            "frozen_condition_file": meta["frozen_file"],
            "frozen_condition_sha256": meta["frozen_sha256"],
            "llm_condition_file": meta.get("llm_condition_file"),
            "llm_condition_sha256": meta.get("llm_condition_sha256"),
            "evidence_file": meta["evidence_file"],
            "evidence_sha256": meta["evidence_sha256"],
            "tower": TOWER_DIR,
            "n_questions": len(questions),
            "n_records": len(records),
            "channels": list(CHANNELS), "fusion": FUSION, "rerank": RERANK,
            "top_k": TOP_K, "k_values": list(K_VALUES),
            "counts": dict(Counter(r["bucket"] for r in records)),
            "elapsed_s": elapsed,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print()
        print(f"written: {records_path}  ({len(records)} records, arm={arms[0]})")
        print(f"  buckets: {manifest['counts']}")
        print(f"  candidate sizes: mean={statistics.fmean([r['candidate_size'] for r in records]):.1f}")
        print("  (single-arm run: the four-arm reporting is skipped by design)")
        return 0

    # ---- invariant: an abstaining query must fall back to the old path ----
    fallback_mismatch: List[str] = []
    by_pair = defaultdict(dict)
    for r in records:
        by_pair[r["qid"]][r["arm"]] = r
    for qid, arms in by_pair.items():
        if arms["A1_parser"]["abstain"]:
            if arms["A1_parser"]["hit_uids"] != arms["A0_legacy"]["hit_uids"]:
                fallback_mismatch.append(qid)
    print()
    print(f"abstain fallback check: "
          f"{sum(1 for a in by_pair.values() if a['A1_parser']['abstain'])} abstaining "
          f"queries, {len(fallback_mismatch)} differ from the baseline ranking")
    if fallback_mismatch:
        print(f"  !! mismatched qids: {fallback_mismatch[:10]}")

    # ---- oracle harness check -------------------------------------------
    # The right bar is the analytic ceiling, not 1.0: a question with |GT| = 2 can
    # score at most R@1 = 0.5 (ideal@1 = min(1,|GT|)/|GT|), so "oracle R@1 == 1.0"
    # would be a wrong invariant.  What must hold is recall/ideal == 1.0 and
    # "every evidence unit came back".
    oracle = [r for r in records if r["arm"] == "A_oracle_scope"]
    oracle_rer = statistics.fmean([r["efficiency"]["1"] for r in oracle])
    oracle_cov = statistics.fmean([r["all_gt_returned"] for r in oracle])
    print(f"oracle scope check    : RER@1={oracle_rer:.4f} (recall/ideal)  "
          f"all-evidence-returned={oracle_cov:.4f}")

    summary: Dict[str, Any] = {
        "sample": args.sample,
        "developed_on": "conv-26 (development set -- Q0 used its eviction tables)",
        "rules_version": meta["rules_version"],
        "frozen_sha256": meta["frozen_sha256"],
        "universe": universe,
        "channels": list(CHANNELS),
        "fusion": FUSION,
        "rerank": RERANK,
        "top_k": TOP_K,
        "k_values": list(K_VALUES),
        "elapsed_s": elapsed,
        "checks": {
            "speaker_indexed": speaker_indexed,
            "evidence_uids_all_in_universe": not missing_gt,
            "abstain_fallback_mismatches": fallback_mismatch,
            "oracle_RER@1": oracle_rer,
            "oracle_all_evidence_returned": oracle_cov,
        },
        "skipped": meta["skipped"],
        "buckets": {},
        "by_category": {},
        "paired": {},
    }
    summary.update(print_arms_macro(records))
    summary["buckets"] = print_buckets(records)
    summary["by_category"] = print_by_category(records)
    summary["paired"] = print_paired(records)
    print_failure_list(records)

    # ---- persist ---------------------------------------------------------
    records_path = out_dir / "records.jsonl.gz"
    with gzip.open(records_path, "wt", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "generated_at": datetime.now().isoformat(),
        "sample": args.sample,
        "rules_version": meta["rules_version"],
        "frozen_condition_file": meta["frozen_file"],
        "frozen_condition_sha256": meta["frozen_sha256"],
        "evidence_file": meta["evidence_file"],
        "evidence_sha256": meta["evidence_sha256"],
        "tower": TOWER_DIR,
        "arms": list(arms),
        "n_questions": len(questions),
        "n_records": len(records),
        "channels": list(CHANNELS),
        "fusion": FUSION,
        "rerank": RERANK,
        "top_k": TOP_K,
        "k_values": list(K_VALUES),
        "checks": summary["checks"],
        "counts": dict(Counter(r["bucket"] for r in records if r["arm"] == "A0_legacy")),
        "elapsed_s": elapsed,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"written: {records_path}")
    print(f"written: {out_dir / 'summary.json'}")
    print(f"written: {out_dir / 'manifest.json'}")
    print()
    print("VERDICT")
    print("-" * 60)
    print("  conv-26 is the DEVELOPMENT set: these numbers justify a frozen rule")
    print("  set for confirmation on other sessions, not a generalisation claim.")
    if fallback_mismatch or not speaker_indexed:
        print("  FAIL  a wiring invariant did not hold")
        return 1
    print("  OK    wiring invariants hold (speaker indexed, abstain falls back)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
