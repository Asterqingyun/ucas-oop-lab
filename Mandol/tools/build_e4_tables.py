#!/usr/bin/env python3
"""E4 原始 QA 端到端评测 —— 从冻结的 Q2 记录离线出表（无付费调用）。

D0 = ``A0_legacy``（原始语义检索，无硬条件）
D1 = ``A1_parser``（规则解析 + 融合索引）
D2 = ``C2_llm``   （LLM 解析 + 融合索引）—— 需要新增 ``experiments/e4/<session>/records.jsonl.gz``，
     与 Q2 记录同 schema；本轮尚未产生，脚本会打印"待补"。

两张表（与工作单一致）
----------------------
表一 证据检索效果   Recall@K = mean(gt_in_context / gt_size)，K ∈ {1, 10, 50}
表二 最终问答效果   Accuracy@K = mean(judge_correct)

外加：普通题（category 1–4）与对抗题（category 5）分开统计；开发集 conv-26 与
确认集 conv-30/41/42 分开；确认集给会话宏平均；配对差值给 4000 次 bootstrap 的 95% CI
（种子 20260714，沿用 Q1/Q2 的约定）。

用法::

    python tools/build_e4_tables.py
    python tools/build_e4_tables.py --json experiments/e4/tables.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ("conv-26", "conv-30", "conv-41", "conv-42")
DEV = ("conv-26",)
CONFIRM = ("conv-30", "conv-41", "conv-42")
K_VALUES = (1, 10, 50)
ARM_D0 = "A0_legacy"
ARM_D1 = "A1_parser"
ARM_D2 = "C2_llm"
ARM_D3 = "C3_llm"
BOOTSTRAP = 4000
SEED = 20260714
ADVERSARIAL = 5


def load(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def q2_path(session: str) -> Path:
    return REPO_ROOT / "experiments" / "q2" / session / "records.jsonl.gz"


def e4_path(session: str, arm: str = ARM_D2) -> Path:
    """Answer-layer records of an LLM arm (D2 -> e4/<s>/, D3 -> e4/d3/<s>/)."""
    sub = "d3" if arm == ARM_D3 else ""
    return (REPO_ROOT / "experiments" / "e4" / sub / session / "records.jsonl.gz"
            if sub else REPO_ROOT / "experiments" / "e4" / session / "records.jsonl.gz")


def evidence_path(session: str, arm: str = ARM_D2) -> Path:
    sub = "evidence3" if arm == ARM_D3 else "evidence"
    return (REPO_ROOT / "experiments" / "e4" / sub / session / "records.jsonl.gz")


def evidence_recall(row: Dict[str, Any]) -> float:
    gt = int(row["gt_size"])
    return (int(row["gt_in_context"]) / gt) if gt else 0.0


def mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def bootstrap_ci(diffs: Sequence[float], *, reps: int = BOOTSTRAP,
                 seed: int = SEED) -> Tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(reps):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * reps)]
    hi = means[min(reps - 1, int(0.975 * reps))]
    return (lo, hi)


def collect(arm: str) -> Dict[str, List[Dict[str, Any]]]:
    """session -> rows (for the arms this tool knows about)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for s in SESSIONS:
        rows: List[Dict[str, Any]] = []
        if arm in (ARM_D0, ARM_D1) and q2_path(s).exists():
            rows = [r for r in load(q2_path(s)) if r["arm"] == arm]
        elif arm in (ARM_D2, ARM_D3) and e4_path(s, arm).exists():
            rows = [r for r in load(e4_path(s, arm)) if r["arm"] == arm]
        if rows:
            out[s] = rows
    return out


def evidence_recall_from_retrieval(session: str, arm: str) -> Dict[int, float]:
    """Per-K evidence recall from the *retrieval* records of an arm.

    D2's answer cells were only bought at K=1 and K=10 (the work order's own
    suggestion: keep the answer layer at the two Ks that matter, do K=50 at the
    retrieval layer only).  The retrieval records
    (``experiments/e4/evidence/<session>/records.jsonl.gz``) carry the same
    ``recall`` dict for K in {1,5,10,50}, so the K=50 column is available for
    free -- and its source must be labelled, not silently mixed with the answer
    records.
    """
    path = evidence_path(session, arm)
    if not path.is_file():
        return {}
    rows = [r for r in load(path) if r["arm"] == arm]
    if not rows:
        return {}
    out: Dict[int, float] = {}
    for k in K_VALUES:
        vals = [float(r["recall"][str(k)]) for r in rows if "recall" in r]
        if vals:
            out[k] = mean(vals)
    return out


def table(rows_by_session: Dict[str, List[Dict[str, Any]]],
          *, arm: str = "") -> Dict[str, Any]:
    """Per-session + macro evidence recall and accuracy for one arm.

    A K with no answer cells is reported as ``None`` (printed as ``—``) instead of
    ``0.0`` -- "we did not buy that cell" and "accuracy was zero" must never look
    the same.  For such a K, the evidence recall is taken from the arm's
    *retrieval* records (and labelled ``recall@K_source = "retrieval"``).
    """
    per: Dict[str, Any] = {}
    for s, rows in rows_by_session.items():
        entry: Dict[str, Any] = {"n_questions": len({r["qid"] for r in rows})}
        retrieval = evidence_recall_from_retrieval(s, arm) if arm in (ARM_D2, ARM_D3) else {}
        for k in K_VALUES:
            sub = [r for r in rows if int(r["k"]) == k]
            if sub:
                entry[f"recall@{k}"] = mean([evidence_recall(r) for r in sub])
                entry[f"acc@{k}"] = mean([1.0 if r["judge_correct"] else 0.0 for r in sub])
                plain = [r for r in sub if int(r["category"]) != ADVERSARIAL]
                adv = [r for r in sub if int(r["category"]) == ADVERSARIAL]
                entry[f"acc@{k}_plain"] = mean([1.0 if r["judge_correct"] else 0.0
                                               for r in plain])
                entry[f"acc@{k}_adv"] = mean([1.0 if r["judge_correct"] else 0.0
                                             for r in adv])
            elif k in retrieval:
                entry[f"recall@{k}"] = retrieval[k]
                entry[f"recall@{k}_source"] = "retrieval"
                entry[f"acc@{k}"] = None
                entry[f"acc@{k}_plain"] = None
                entry[f"acc@{k}_adv"] = None
            else:
                entry[f"recall@{k}"] = None
                entry[f"acc@{k}"] = None
                entry[f"acc@{k}_plain"] = None
                entry[f"acc@{k}_adv"] = None
        per[s] = entry
    macro = {}
    if per:
        for key in next(iter(per.values())):
            if key == "n_questions" or key.endswith("_source"):
                continue
            vals = [per[s][key] for s in CONFIRM if s in per and per[s][key] is not None]
            if not vals:
                vals = [per[s][key] for s in per if per[s][key] is not None]
            macro[key] = mean(vals) if vals else None
    return {"per_session": per, "macro_confirm": macro}


def paired(arm_a: str, arm_b: str) -> Dict[str, Any]:
    """Paired per-question difference (arm_a - arm_b) on the same questions."""
    a = collect(arm_a)
    b = collect(arm_b)
    out: Dict[str, Any] = {}
    for k in K_VALUES:
        for label, getter in (("acc", lambda r: 1.0 if r["judge_correct"] else 0.0),
                              ("recall", evidence_recall)):
            diffs, per_s = [], {}
            for s in SESSIONS:
                if s not in a or s not in b:
                    continue
                am = {r["qid"]: getter(r) for r in a[s] if int(r["k"]) == k}
                bm = {r["qid"]: getter(r) for r in b[s] if int(r["k"]) == k}
                qids = sorted(set(am) & set(bm))
                d = [am[q] - bm[q] for q in qids]
                per_s[s] = {"n": len(d), "delta": mean(d)}
                diffs.extend(d)
            lo, hi = bootstrap_ci(diffs)
            out[f"{label}@{k}"] = {"n": len(diffs), "delta": mean(diffs),
                                   "ci95": [round(lo, 4), round(hi, 4)],
                                   "per_session": per_s}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    print("=" * 96)
    print("E4 原始 QA 端到端评测（离线；D2/D3 需要 LLM 解析 + 增强组记录）")
    print("=" * 96)

    out: Dict[str, Any] = {"arms": {}, "paired": {}}
    labels = (("D0 原始语义检索", ARM_D0), ("D1 规则 + 融合索引", ARM_D1),
              ("D2 LLM + 融合索引", ARM_D2), ("D3 LLM弃证感知 + 融合索引", ARM_D3))
    have = {}
    for label, arm in labels:
        rows = collect(arm)
        if rows:
            out["arms"][label] = table(rows, arm=arm)
            have[label] = arm
        else:
            out["arms"][label] = None

    for metric in ("recall", "acc"):
        print()
        print(f"  {'方法':<22s}" + "".join(f"{f'{metric}@{k}':>12}" for k in K_VALUES))
        print("  " + "-" * 62)
        for label, _ in labels:
            t = out["arms"][label]
            if t is None:
                print(f"  {label:<22s}" + "".join(f"{'待补':>12}" for _ in K_VALUES))
                continue
            cells = []
            for k in K_VALUES:
                v = t["macro_confirm"][f"{metric}@{k}"]
                cells.append(f"{'—':>12}" if v is None else f"{v:>12.4f}")
            print(f"  {label:<22s}" + "".join(cells))
    print()
    print("  （上表为**确认集会话宏平均**；「—」= 该 K 没有答案 cell；")
    print("    D2 的 K=50 只做证据检索层，其 recall@50 取自 retrieval 记录）")

    def cell(value: Any, width: int = 7, digits: int = 4) -> str:
        return f"{'—':>{width}}" if value is None else f"{value:>{width}.{digits}f}"

    print()
    for label, _ in labels:
        t = out["arms"][label]
        if t is None:
            continue
        print(f"  {label} 逐会话：")
        print(f"    {'会话':<9s} {'n':>4} {'R@1':>7} {'R@10':>7} {'R@50':>7} "
              f"{'Acc@1':>7} {'Acc@10':>8} {'Acc@50':>8} {'Acc@10 普通':>12} {'Acc@10 对抗':>12}")
        for s, e in t["per_session"].items():
            print(f"    {s:<9s} {e['n_questions']:>4} "
                  + " ".join(cell(e[f'recall@{k}']) for k in (1, 10, 50)) + " "
                  + cell(e['acc@1']) + " " + cell(e['acc@10'], 8)
                  + " " + cell(e['acc@50'], 8)
                  + " " + cell(e['acc@10_plain'], 12)
                  + " " + cell(e['acc@10_adv'], 12))
        print()

    for a, b in ((ARM_D1, ARM_D0), (ARM_D2, ARM_D1), (ARM_D2, ARM_D0),
                 (ARM_D3, ARM_D1), (ARM_D3, ARM_D2), (ARM_D3, ARM_D0)):
        left = a.split("_")[0][-1]
        right = b.split("_")[0][-1]
        name = f"D{left}-D{right}"
        p = paired(a, b)
        if not any(v["n"] for v in p.values()):
            continue
        out["paired"][name] = p
        print(f"  配对差值 {a} − {b}（同一问题，4000 次 bootstrap，种子 20260714）：")
        for key, v in p.items():
            if not v["n"]:
                print(f"    {key:10s} n=   0  （该 K 无配对 cell）")
                continue
            print(f"    {key:10s} n={v['n']:>4}  Δ={v['delta']:+.4f}  "
                  f"CI95=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  "
                  f"逐会话={ {s: round(d['delta'], 4) for s, d in v['per_session'].items()} }")
        print()

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
