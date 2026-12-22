#!/usr/bin/env python3
"""E3 条件解析质量评测 —— 四个指标，从冻结的 Q1 记录离线算出（无付费调用）。

指标（与工作单一致）
--------------------
N              问题总数（4 个会话，755 条有标注证据）
TR  条件触发率   #{解析器给出了硬条件} / N
ERR 证据保留率   Σ|G_i ∩ C_i| / Σ|G_i|          （越高越好）
EER 完全丢失率   #{|G_i ∩ C_i| == 0} / N        （越低越好）
CRR 候选缩减率   mean(1 - |C_i| / |U_i|)        （越高越好；放弃过滤时 C_i = U_i → 该题记 0）

数据来源
--------
* C0（不提取硬条件） = Q1 记录的 ``A0_legacy`` 臂：候选集即宇宙，四个指标按构造成平凡值。
* C1（规则解析器）   = Q1 记录的 ``A1_parser`` 臂。
* C2（LLM 解析器）   = 需要新增 ``experiments/e3/llm_conditions_*/records.jsonl.gz``，
  与 Q1 记录同 schema、``arm == "C2_llm"``；本轮尚未产生，脚本会明确打印"待补"。

字段语义（核对过 ``tools/run_qa_evidence_eval.py``）
--------------------------------------------------
``gt_size``                   |G_i|
``gt_outside_candidates``     |G_i \\ C_i|      → |G_i ∩ C_i| = gt_size - gt_outside_candidates
``candidate_size``            |C_i|
``universe``                  |U_i|
``abstain``                   解析器放弃 → C_i = U_i（``candidate_size == universe``，已验证）
``evicted``                   **不是** EER：它表示"至少一个 gold 落在候选集外"
                              （``not (gt <= cand_uids)``），比 EER 宽。EER 用 |G∩C| == 0。

用法::

    python tools/build_e3_tables.py
    python tools/build_e3_tables.py --llm experiments/e3/llm/records.jsonl.gz \
        --json experiments/e3/tables.json
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ("conv-26", "conv-30", "conv-41", "conv-42")
ARM_C0 = "A0_legacy"
ARM_C1 = "A1_parser"
ARM_C2 = "C2_llm"
ARM_C3 = "C3_llm"

#: (label, arm, records subdirectory under experiments/e3/)
EXTRA_ARMS: Tuple[Tuple[str, str, str], ...] = (
    ("C2 LLM 解析器", ARM_C2, "llm"),
    ("C3 LLM 弃证感知", ARM_C3, "llm3"),
)


def records_path(session: str) -> Path:
    if session == "conv-26":
        return REPO_ROOT / "experiments" / "q1" / "records.jsonl.gz"
    return REPO_ROOT / "experiments" / "q1_confirm" / session / "records.jsonl.gz"


def load(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def kept(row: Dict[str, Any]) -> int:
    """|G_i ∩ C_i|."""
    return int(row["gt_size"]) - int(row["gt_outside_candidates"])


def metrics(rows: Sequence[Dict[str, Any]], *, no_condition: bool = False) -> Dict[str, Any]:
    """TR / ERR / EER / CRR over one arm's rows for one session.

    ``no_condition=True`` is the C0 arm.  It **must** be handled separately:
    ``gt_outside_candidates``, ``evicted`` and ``abstain`` are *parser-level*
    fields — the Q1 runner computed them once from the parser's condition and
    copied them onto every arm's row.  Reading them on an ``A0_legacy`` row would
    report the parser's eviction against a candidate set that arm never used.
    For C0 the candidate set is the universe, so |G ∩ C| = |G| (GT ⊆ U is
    verified: on the ``A_oracle_scope`` arm, whose scope is built from the gold
    uids, ``candidate_size == gt_size`` holds for every question in all four
    sessions).
    """
    n = len(rows)
    gt_total = sum(int(r["gt_size"]) for r in rows)
    if no_condition:
        triggered = []
        gt_kept = gt_total
        fully = 0
        any_ev = 0
    else:
        triggered = [r for r in rows if not r["abstain"]]
        gt_kept = sum(kept(r) for r in rows)
        fully = sum(1 for r in rows if kept(r) == 0)
        any_ev = sum(1 for r in rows if r["evicted"])
    crr_terms = []
    for r in rows:
        c, u = int(r["candidate_size"]), int(r["universe"])
        # an abstained question keeps the whole universe -> contributes exactly 0
        crr_terms.append(0.0 if u <= 0 else 1.0 - c / u)
    return {
        "n": n,
        "triggered": len(triggered),
        "TR": len(triggered) / n if n else 0.0,
        "ERR": (gt_kept / gt_total) if gt_total else 0.0,
        "EER": fully / n if n else 0.0,
        "CRR": sum(crr_terms) / n if n else 0.0,
        "gt_total": gt_total,
        "gt_kept": gt_kept,
        "fully_evicted": fully,
        # the wider notion, kept for the reconciliation note
        "any_evicted": any_ev,
        "mean_candidate": sum(int(r["candidate_size"]) for r in rows) / n if n else 0.0,
        "mean_universe": sum(int(r["universe"]) for r in rows) / n if n else 0.0,
        "abstain_reasons": dict(Counter(
            r.get("abstain_reason") or "?" for r in rows if r["abstain"])),
        "rule_kinds": dict(Counter(
            ",".join(r.get("rules") or []) or "-" for r in rows)),
    }


def pooled(per_session: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pool the four sessions: ratios are re-derived from the pooled counts."""
    n = sum(m["n"] for m in per_session.values())
    trig = sum(m["triggered"] for m in per_session.values())
    gt_total = sum(m["gt_total"] for m in per_session.values())
    gt_kept = sum(m["gt_kept"] for m in per_session.values())
    lost = sum(m["fully_evicted"] for m in per_session.values())
    crr = sum(m["CRR"] * m["n"] for m in per_session.values()) / n if n else 0.0
    return {
        "n": n, "triggered": trig,
        "TR": trig / n if n else 0.0,
        "ERR": gt_kept / gt_total if gt_total else 0.0,
        "EER": lost / n if n else 0.0,
        "CRR": crr,
        "gt_total": gt_total, "gt_kept": gt_kept, "fully_evicted": lost,
        "any_evicted": sum(m["any_evicted"] for m in per_session.values()),
    }


def fmt_row(label: str, m: Dict[str, Any]) -> str:
    return (f"  {label:22s} {m['TR']*100:7.1f}% {m['ERR']*100:10.1f}% "
            f"{m['EER']*100:12.1f}% {m['CRR']*100:10.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=None,
                    help="records.jsonl.gz of the LLM parser arm (arm == C2_llm)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rows_by_session: Dict[str, List[Dict[str, Any]]] = {}
    for s in SESSIONS:
        p = records_path(s)
        if not p.exists():
            print(f"  !! missing {p}")
            continue
        rows_by_session[s] = load(p)

    # ---- the LLM arms (C2 = faithful, C3 = eviction-aware) ----------------
    # Each extra arm lives in its own directory; the record file's `arm` field is
    # checked (no guessing from the directory name).
    extra_arms: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = {}
    for label, arm, subdir in EXTRA_ARMS:
        per: Dict[str, List[Dict[str, Any]]] = {}
        for s in SESSIONS:
            cand = REPO_ROOT / "experiments" / "e3" / subdir / s / "records.jsonl.gz"
            if not cand.exists():
                continue
            rows = [r for r in load(cand) if r.get("arm") == arm]
            if rows:
                per[s] = rows
        extra_arms[(label, arm)] = per
    if args.llm:   # an explicit single file overrides the C2 auto-discovery
        for r in load(Path(args.llm)):
            if r.get("arm") == ARM_C2:
                extra_arms[(EXTRA_ARMS[0][0], ARM_C2)].setdefault(
                    str(r.get("session") or "conv-26"), []).append(r)

    print("=" * 88)
    print("E3 条件解析质量评测（离线；C2/C3 需要 LLM 解析记录）")
    print("=" * 88)

    out: Dict[str, Any] = {"arms": {}, "per_session": {}}
    for label, arm, no_cond in (("C0 无条件", ARM_C0, True),
                                ("C1 规则解析器", ARM_C1, False)):
        per = {}
        for s, rows in rows_by_session.items():
            sub = [r for r in rows if r["arm"] == arm]
            if sub:
                per[s] = metrics(sub, no_condition=no_cond)
        out["per_session"][label] = per
        out["arms"][label] = pooled(per)
    for (label, _arm), per in extra_arms.items():
        if not per:
            continue
        m = {s: metrics(v) for s, v in per.items()}
        out["per_session"][label] = m
        out["arms"][label] = pooled(m)

    print(f"  问题数：{sum(len(v) for v in rows_by_session.values()) // 4} × 4 arms"
          f"（4 会话共 {out['arms']['C1 规则解析器']['n']} 条）")
    print()
    print(f"  {'解析方法':<20s} {'触发率 TR':>10} {'保留率 ERR↑':>12} {'全丢失 EER↓':>12} {'缩减率 CRR↑':>12}")
    print("  " + "-" * 70)
    for label in out["arms"]:
        print(fmt_row(label, out["arms"][label]))
    for label, _arm, _dir in EXTRA_ARMS:
        if label not in out["arms"]:
            print(f"  {label:22s} {'待补':>9}   （需 LLM 解析记录）")

    print()
    print("  LLM 臂按会话：")
    for label, _arm, _dir in EXTRA_ARMS:
        if label not in out["per_session"]:
            continue
        print(f"    {label}")
        for s, m in out["per_session"][label].items():
            print(f"      {s:<9s} n={m['n']:>4} TR={m['TR']*100:>5.1f}% "
                  f"ERR={m['ERR']*100:>5.1f}% EER={m['EER']*100:>5.1f}% "
                  f"CRR={m['CRR']*100:>5.1f}% 平均候选={m['mean_candidate']:>6.1f}")

    print()
    print("  C1 按会话：")
    print(f"    {'会话':<10s} {'n':>5} {'TR':>8} {'ERR↑':>8} {'EER↓':>8} {'CRR↑':>8} "
          f"{'平均候选':>9} {'宇宙':>7}")
    for s, m in out["per_session"]["C1 规则解析器"].items():
        print(f"    {s:<10s} {m['n']:>5} {m['TR']*100:>7.1f}% {m['ERR']*100:>7.1f}% "
              f"{m['EER']*100:>7.1f}% {m['CRR']*100:>7.1f}% "
              f"{m['mean_candidate']:>9.1f} {m['mean_universe']:>7.0f}")

    print()
    m0 = out["arms"]["C0 无条件"]
    m1 = out["arms"]["C1 规则解析器"]
    print("  自校验：")
    print(f"    C0 按构造应当 TR=0 / ERR=1 / EER=0 / CRR=0 -> "
          f"TR={m0['TR']:.1f} ERR={m0['ERR']:.4f} EER={m0['EER']:.4f} CRR={m0['CRR']:.4f}")
    print("    （C0 不能用记录里的 `gt_outside_candidates`/`evicted`/`abstain` 算："
          "那三个是**解析器级**字段，")
    print("      Q1 运行时算一次后抄到了每个臂的行上——直接读会把解析器的驱逐"
          "记在'无过滤'头上。）")
    wider = m1["any_evicted"] - m1["fully_evicted"]
    print(f"    C1 的 `evicted`（至少一个 gold 被排除）{m1['any_evicted']} 条 > "
          f"EER 的 {m1['fully_evicted']} 条：{wider} 条只是丢了一部分证据——"
          f"两者不是同一个指标。")
    print(f"    C1 保留的证据单元 {m1['gt_kept']}/{m1['gt_total']}；"
          f"完全丢失 {m1['fully_evicted']}/{m1['n']} 条问题。")

    print()
    print("  联合看 ERR 与 CRR：C1 在保留 {:.1f}% 证据的同时把候选集缩了 {:.1f}%"
          .format(m1["ERR"] * 100, m1["CRR"] * 100))
    print("  （C0 是平凡基线：保留 100% 但一条也没排除。）")
    print("  注意：这里评价的是**解析结果对检索任务的有效性**，不是条件语义的\"正确性\"——")
    print("  没有人工标注的标准条件树；定性抽查（30–50 条）属 E3 的可选补充。")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
