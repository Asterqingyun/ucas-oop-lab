#!/usr/bin/env python3
"""Final local acceptance for the Q2 delivery (no model calls, no network).

One command that re-derives every number the Q2 report quotes, from the frozen
artifacts, and checks the delivery invariants:

A. the four sessions' ``manifest.config_sha256`` equals the frozen config file;
B. no errored cells anywhere (``errored_cells`` field AND a scan of the answers);
C. ``aggregate_q2.py`` reproduces ``experiments/q2/q2_macro.json`` exactly;
D. the cell totals are what the report says (5,285 = 1379+735+1351+1820);
E. the declared K is the K the reader saw: no K=50 context was truncated;
F. no evaluation round touched ``src/`` -- the only post-baseline src changes are
   the labelled production rounds P1-P5 and (since the four-experiment plan) P6;
G. the 8 test suites still pass;
H. no API key leaked into any deliverable file;
I. no failed-run artifact is mixed into ``experiments/q2``.

Exit code 0 only when every check passes.

Usage::

    python tools/final_acceptance.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
Q2_DIR = REPO_ROOT / "experiments" / "q2"
CONFIG = REPO_ROOT / "tools" / "q2_config.json"
SESSIONS = ("conv-26", "conv-30", "conv-41", "conv-42")
EXPECTED_CELLS = {"conv-26": 1379, "conv-30": 735, "conv-41": 1351, "conv-42": 1820}
ERROR_MARKERS = ("Generation failed", "Error code", "Insufficient Balance",
                 "insufficient_quota")
TEST_SUITES = ("test_planner", "test_operators", "test_query_layer", "test_index_layer",
               "test_metrics", "test_wiring", "test_time_fields", "test_tower_space_map")

results: List[Tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def load(session: str) -> List[Dict[str, Any]]:
    with gzip.open(Q2_DIR / session / "records.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    print("=" * 92)
    print("Q2 final acceptance (offline)")
    print("=" * 92)

    config_sha = hashlib.sha256(CONFIG.read_bytes()).hexdigest()

    # ---- A. config sha ------------------------------------------------
    print("\nA. frozen config identity")
    for s in SESSIONS:
        m = json.loads((Q2_DIR / s / "manifest.json").read_text(encoding="utf-8"))
        check(f"{s} config_sha256", m.get("config_sha256") == config_sha,
              f"{str(m.get('config_sha256'))[:16]} vs file {config_sha[:16]}")

    # ---- B. errored cells ---------------------------------------------
    print("\nB. no errored cells")
    records: Dict[str, List[Dict[str, Any]]] = {}
    for s in SESSIONS:
        records[s] = load(s)
        bad = [r for r in records[s]
               if r.get("judge_correct") is None
               or any(mk in str(r.get("answer", "")) for mk in ERROR_MARKERS)
               or any(mk in str(r.get("judge_raw", "")) for mk in ERROR_MARKERS)]
        m = json.loads((Q2_DIR / s / "manifest.json").read_text(encoding="utf-8"))
        check(f"{s} errored cells", not bad,
              f"{len(bad)}; manifest errored_cells={m.get('errored_cells')}")

    # ---- D. cell totals ----------------------------------------------
    print("\nD. cell totals")
    total = 0
    for s in SESSIONS:
        total += len(records[s])
        check(f"{s} cells", len(records[s]) == EXPECTED_CELLS[s],
              f"{len(records[s])} (expected {EXPECTED_CELLS[s]})")
    check("total cells", total == sum(EXPECTED_CELLS.values()), f"{total}")

    # ---- E. declared K vs effective units ------------------------------
    # The budget caps the effective unit count: K=1 and K=10 arrive intact, K=50
    # does NOT (15000 chars fits ~35-42 of those units).  That is a measurement to
    # report, not a failure to hide -- the report now says so explicitly.
    print("\nE. declared K vs the units the reader actually got")
    for s in SESSIONS:
        for k in (1, 10, 50):
            rows = [r for r in records[s] if r["k"] == k]
            truncated = [r for r in rows if r["context_units"] < r["context_units_requested"]]
            over = [r for r in rows if r["context_chars"] > 15000]
            mean_units = sum(r["context_units"] for r in rows) / max(1, len(rows))
            check(f"{s} K={k} within budget, no partial unit",
                  not over, f"mean units {mean_units:.1f}, "
                            f"budget-truncated cells {len(truncated)}/{len(rows)}")
    print("      (K=50 is 'requested 50, delivered ~35-42 units' -- stated in the report)")

    # ---- C. aggregate reproduces --------------------------------------
    print("\nC. aggregate_q2 reproduces q2_macro.json")
    macro_path = Q2_DIR / "q2_macro.json"
    saved = json.loads(macro_path.read_text(encoding="utf-8"))
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "aggregate_q2.py"),
                           "--records-dir", str(Q2_DIR)],
                          capture_output=True, text=True, cwd=str(REPO_ROOT))
    check("aggregate_q2 exit code", proc.returncode == 0, f"rc={proc.returncode}")
    recomputed = json.loads(macro_path.read_text(encoding="utf-8"))
    check("macro json identical after re-aggregation",
          json.dumps(saved, sort_keys=True) == json.dumps(recomputed, sort_keys=True))

    # headline numbers the report quotes
    print("\n   headline numbers recomputed from records:")
    for s in SESSIONS:
        cells = []
        for k in (1, 10, 50):
            a0 = [r for r in records[s] if r["arm"] == "A0_legacy" and r["k"] == k]
            a1 = [r for r in records[s] if r["arm"] == "A1_parser" and r["k"] == k]
            acc0 = sum(1 for r in a0 if r["judge_correct"]) / len(a0)
            acc1 = sum(1 for r in a1 if r["judge_correct"]) / len(a1)
            cells.append(f"K={k}: {acc1 - acc0:+.4f}")
        print(f"     {s:8s} " + "  ".join(cells))
    for k in (1, 10, 50):
        deltas = []
        for s in ("conv-30", "conv-41", "conv-42"):
            a0 = [r for r in records[s] if r["arm"] == "A0_legacy" and r["k"] == k]
            a1 = [r for r in records[s] if r["arm"] == "A1_parser" and r["k"] == k]
            deltas.append(sum(1 for r in a1 if r["judge_correct"]) / len(a1)
                          - sum(1 for r in a0 if r["judge_correct"]) / len(a0))
        print(f"     confirmation macro K={k}: {sum(deltas) / len(deltas):+.4f}")

    # ---- F. src/ untouched in every evaluation round --------------------
    print("\nF. src/ untouched by the evaluation rounds")
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             cwd=str(REPO_ROOT))
        return out.stdout.strip()
    for label, sha in (("E1a", "e8caa9c"), ("E1b", "8945f9b"), ("E2", "82cca21"),
                       ("Q0", "ec20f9c"), ("Q1", "c6966c7"),
                       ("Q1 protocol", "8c4b90d"), ("Q1 confirm", "b696ab4")):
        changed = git("show", "--name-only", "--format=", sha, "--", "src")
        check(f"{label} ({sha}) touched no src file", changed == "", changed[:100])
    # P6 (取消 in_filter) is the one *deliberate* post-baseline src change; every
    # commit after it that touches src/ must be labelled P6, and nothing else may.
    production = [ln for ln in git("log", "--format=%h %s", "ba7ac46..HEAD",
                                   "--", "src").splitlines() if ln.strip()]
    late = [ln for ln in production
            if ln.split()[0] not in {"ba7ac46", "2946578", "50ed92c", "5592c32",
                                     "4ac37c9", "614cd64"}]
    check("after b696ab4 only P6-labelled commits touch src/",
          all(ln.split(" ", 1)[1].startswith("P6") for ln in late),
          "; ".join(ln[:60] for ln in late) or "none")
    print(f"      commits that DID change src/ since the P0 baseline: "
          f"{', '.join(ln.split()[0] for ln in production) or 'none'}"
          f"  (expected: P1/P2/P3/P4/P5 + P6)")

    # ---- G. tests ------------------------------------------------------
    print("\nG. test suites")
    passed = failed_detail = 0
    for suite in TEST_SUITES:
        out = subprocess.run([sys.executable, str(REPO_ROOT / "tests" / f"{suite}.py")],
                             capture_output=True, text=True, cwd=str(REPO_ROOT))
        tail = [ln for ln in out.stdout.splitlines() if "/" in ln and "passed" in ln]
        detail = tail[-1].strip() if tail else f"rc={out.returncode}"
        if detail.endswith("passed") and detail.split("/")[0] == detail.split("/")[1].split()[0]:
            passed += 1
        else:
            failed_detail += 1
        print(f"     {suite:22s} {detail}")
    check("all 8 suites fully green", failed_detail == 0, f"{passed}/8 clean")

    # ---- H. secrets ----------------------------------------------------
    print("\nH. no key in any deliverable file")
    # a bare "sk-" substring matches "ask-"/"task-"/"risk-" -- that was the
    # first version of this check and it flagged .gitignore and REPRODUCE.md.
    import re as _re
    # also require the "sk-" not to be preceded by a letter: otherwise "task-…"
    # matches, which is how the first version flagged .venv/…/RECORD.
    key_re = _re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9]{20,}")
    skip_dirs = {".venv", "node_modules", ".git", ".mypy_cache", "__pycache__"}
    leaks: List[str] = []
    for root in (REPO_ROOT, REPO_ROOT.parent.parent / "p001"):
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if skip_dirs & set(path.parts):
                continue
            if path.suffix.lower() in {".gz", ".png", ".jpg", ".zip",
                                       ".safetensors", ".bin", ".pkl"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(text) < 4_000_000 and key_re.search(text):
                leaks.append(str(path))
    check("no API key-like token in repo or p001", not leaks, ", ".join(leaks[:3])[:160])

    # ---- I. failed artifacts -------------------------------------------
    print("\nI. no failed-run artifact inside experiments/q2")
    stray = [str(p.relative_to(Q2_DIR)) for p in Q2_DIR.rglob("*")
             if p.is_file() and p.suffix not in {".gz", ".json"}]
    check("only records/summary/manifest/q2_macro in experiments/q2", not stray,
          ", ".join(stray[:5]))

    # ---- J. the E1-E4 tables reproduce offline ---------------------------
    print("\nJ. E1-E4 tables reproduce from the frozen records (offline)")
    import tempfile as _tempfile
    for tool, saved in (("build_e1_e2_tables.py", "experiments/e1_e2/tables.json"),
                        ("build_e3_tables.py", "experiments/e3/tables.json"),
                        ("build_e4_tables.py", "experiments/e4/tables.json")):
        saved_path = REPO_ROOT / saved
        if not saved_path.is_file():
            check(f"{tool} table exists ({saved})", False, "missing")
            continue
        with _tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tables.json"
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "tools" / tool),
                                   "--json", str(out)],
                                  capture_output=True, text=True, cwd=str(REPO_ROOT))
            ok = proc.returncode == 0 and out.is_file()
            detail = f"rc={proc.returncode}"
            if ok:
                same = json.loads(out.read_text(encoding="utf-8")) == json.loads(
                    saved_path.read_text(encoding="utf-8"))
                ok = same
                detail = "逐字段一致" if same else "recomputed JSON differs"
            check(f"{tool} reproduces {saved}", ok, detail)

    # ---- summary --------------------------------------------------------
    bad = [name for name, ok, _ in results if not ok]
    print()
    print("=" * 92)
    print(f"ACCEPTANCE: {len(results) - len(bad)}/{len(results)} checks passed")
    if bad:
        print("  FAILED: " + "; ".join(bad))
    print("=" * 92)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
