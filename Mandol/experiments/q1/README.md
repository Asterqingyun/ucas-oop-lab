# experiments/q1 — Q1 evidence retrieval on LoCoMo QA (conv-26)

Frozen artifacts for **Q1**: does a *question-only* condition parser improve
evidence retrieval end to end, compared with the original unconstrained system?

Report: `docs/q1-evidence-retrieval.md` (review copy `p001/q1.md`).

## Files

| file | what |
|---|---|
| `records.jsonl.gz` | one record per (question, arm): 197 × 4 = 788 rows, incl. ranking, per-K metrics, bucket, eviction flags, gt uids, candidate size |
| `summary.json` | macro tables, attribution buckets, per-category, paired deltas with CI, checks |
| `manifest.json` | run inputs and settings (frozen SHA, evidence SHA, channels, top_k, counts) |

The frozen **condition set** is *not* here: it lives at
`data/qa_conditions_conv26.jsonl` with a `.sha256` sidecar, produced by
`tools/build_qa_conditions.py` (byte-exact, `--check` verifies).

## Arms

| arm | what it is |
|---|---|
| `A0_legacy` | original system: unconstrained fused semantic recall |
| `A1_parser` | frozen question-only condition + the P4 pipeline (abstain → fallback) |
| `A_weak_L0` | `memory_level=L0` only (weak-condition regression check) |
| `A_oracle_scope` | scope = the annotated evidence (upper bound, harness validation only) |

## Headline (see the report for the full tables)

```
arm              n     R@1     R@10     R@50     MRR
A0_legacy      197  0.2487   0.7191   0.8921  0.4249
A1_parser      197  0.3600   0.6003   0.7018  0.4813
A_weak_L0      197  0.2487   0.7191   0.9150  0.4266
A_oracle_scope 197  0.8913   1.0000   1.0000  1.0000
```

Attribution: `triggered_kept` (135) ΔR@10 **+0.0932**; `triggered_evicted` (48)
ΔR@10 **−0.7500**; `abstain` (14) identical to the baseline by assertion.

**conv-26 is the development set.** These numbers justify freezing a rule set for
confirmation on other sessions; they are not a generalisation claim.

## Reproduce

```powershell
set PYTHONUTF8=1 ; set HF_HUB_OFFLINE=1 ; set TRANSFORMERS_OFFLINE=1
.venv\Scripts\python.exe tools\build_qa_conditions.py --sample conv-26 --check
.venv\Scripts\python.exe tools\run_qa_evidence_eval.py --out experiments\q1 --quiet
.venv\Scripts\python.exe tools\analyze_q1.py
```
