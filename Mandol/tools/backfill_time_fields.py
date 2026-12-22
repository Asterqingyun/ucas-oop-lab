#!/usr/bin/env python3
"""B — backfill ``event_time`` / ``record_time`` from per-tower source fields.

Why a per-tower mapping instead of one global probe loop
--------------------------------------------------------
The maintained runtime resolves timestamps by looping over a *global* candidate
list and returning the first parseable value::

    # triple_tower_retriever.py:1208
    for field in ("timestamp", "event_time", "time", "date", "created", "created_at"):

That loop silently picks the wrong answer for episodic units: their
``raw_data['time']`` is a nested dict (``TimeInfo.to_dict()``), which fails to
parse, so the loop falls through to ``metadata['created']`` — the *record* time —
and the event time is lost without any error.

Each tower in the shipped artifact keeps its time in a different, *already
normalised* field.  So this tool declares the mapping explicitly::

    tower/layer        event_time source (priority order)
    hierarchical/L0    raw_data.date  -> raw_data.session_datetime
    hierarchical/L1    raw_data.session_date -> raw_data.mentioned_dates[0]
    hierarchical/L2    metadata.event_date -> raw_data.date
    entity_relation    raw_data.temporal_info   (free text, low yield)
    episodic           metadata.time_start -> raw_data.timestamp

Being explicit makes every fill explainable ("this unit's event_time came from
raw_data.date") and makes misses attributable to a specific source, which the
global probe loop cannot do.

Usage
-----
    python tools/backfill_time_fields.py --data-root <snapshot> --sample conv-26 --dry-run
    python tools/backfill_time_fields.py --sample conv-26 --emit-sidecar out.jsonl

Design note
-----------
The source mapping, ``parse_time`` and ``try_sources`` now live in the package
itself (``mandol/core/time_fields.py``) because ``SemanticMap.load_map`` needs the
same fallback at read time.  Keeping one copy means the tool and the runtime can
never disagree about where a timestamp comes from.  This file is now just the
reporting CLI plus an optional sidecar emitter.

``--write-back`` is deliberately **not** implemented, and V8 turned out not to
need it.  ``load_map`` resolves both axes at read time and stores them on the
``MemoryUnit`` slots, so the next ``save_map`` persists the values -- the snapshot
migrates itself on the first load/save cycle.  A migrator that rewrote
``semantic_map_meta.json`` in place would only add a way to corrupt the artifact
for zero coverage gain.  ``--emit-sidecar`` remains useful as an audit artifact
and for feeding the evaluation set.

"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.compat.tower_space import TowerSpaceMap  # noqa: E402
from mandol.core.time_fields import (  # noqa: E402
    event_specs_for,
    parse_time,
    record_specs_for,
    try_sources,
)

TOWER_DIRS = ("hierarchical_content", "entity_relation", "episodic_memory")

def find_snapshot_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit)
        if not root.is_dir():
            raise SystemExit(f"--data-root is not a directory: {root}")
        return root
    for base in [REPO_ROOT.parent, REPO_ROOT, REPO_ROOT.parent.parent]:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            if ".git" in dirpath or "node_modules" in dirpath:
                continue
            if len(Path(dirpath).relative_to(base).parts) > 3:
                dirnames[:] = []
                continue
            if "locomo10.json" in filenames and "hierarchical_content" in dirnames:
                return Path(dirpath)
    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def load_meta(root: Path, tower_dir: str, sample_id: str) -> Dict[str, Any]:
    path = root / tower_dir / sample_id / "semantic_map_data" / "semantic_map_meta.json"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class FillStats:
    """Per (tower, layer) accounting of how the two time axes were filled."""

    total: int = 0
    event_filled: int = 0
    record_filled: int = 0
    event_by_source: Counter = None  # type: ignore[assignment]
    record_by_source: Counter = None  # type: ignore[assignment]
    event_unparseable: int = 0
    samples_missing: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.event_by_source = Counter()
        self.record_by_source = Counter()
        self.samples_missing = []

    @property
    def event_rate(self) -> float:
        return self.event_filled / self.total if self.total else 0.0

    @property
    def record_rate(self) -> float:
        return self.record_filled / self.total if self.total else 0.0



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sample", default="conv-26")
    ap.add_argument("--dry-run", action="store_true", help="report only; never writes")
    ap.add_argument("--emit-sidecar", default=None, metavar="PATH",
                    help="write resolved values as JSONL (one row per unit)")
    ap.add_argument("--min-event-coverage", type=float, default=0.60,
                    help="warn when a tower/layer falls below this event-time coverage")
    args = ap.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")
    print(f"mode          : {'DRY-RUN (no writes)' if args.dry_run or not args.emit_sidecar else 'EMIT SIDECAR'}")

    stats: Dict[str, FillStats] = {}
    sidecar_rows: List[Dict[str, Any]] = []
    graph_record_time: Dict[str, Optional[str]] = {}

    for tower_dir in TOWER_DIRS:
        meta = load_meta(root, tower_dir, args.sample)
        space_map = TowerSpaceMap.from_semantic_map_meta(meta)
        units = meta.get("memory_units_meta") or {}

        # graph-level record time, the only fallback for towers with no per-unit value
        sample_meta_path = root / tower_dir / args.sample / "sample_metadata.json"
        build_ts = None
        if sample_meta_path.is_file():
            try:
                build_ts = json.loads(sample_meta_path.read_text(encoding="utf-8")).get("build_timestamp")
            except Exception:
                build_ts = None
        graph_record_time[tower_dir] = build_ts

        towers_in_meta = {d.tower for d in space_map.descriptors()}
        for tower in towers_in_meta:
            layers = {d.layer for d in space_map.by_tower(tower)} or {None}

            for layer in layers:
                leaf_spaces = space_map.leaf_spaces(tower, layer)
                if not leaf_spaces:
                    continue
                key = f"{tower.value}" + (f"/{layer.value}" if layer else "")
                st = FillStats()
                event_specs = event_specs_for(
                    tower.value, layer.value if layer else None
                )
                record_specs = record_specs_for(tower.value)

                for space_name in leaf_spaces:
                    for uid in (meta["memory_spaces"].get(space_name) or {}).get("unit_uids") or []:
                        unit = units.get(uid)
                        if unit is None:
                            continue
                        st.total += 1
                        ev, ev_src, ev_bad = try_sources(unit, event_specs)
                        if ev is not None:
                            st.event_filled += 1
                            st.event_by_source[ev_src] += 1
                        elif ev_bad:
                            st.event_unparseable += 1
                        if len(st.samples_missing) < 3:
                            st.samples_missing.append(uid)

                        rt, rt_src, _ = try_sources(unit, record_specs)
                        if rt is not None:
                            st.record_filled += 1
                            st.record_by_source[rt_src] += 1

                        sidecar_rows.append({
                            "tower": tower.value,
                            "layer": layer.value if layer else None,
                            "space": space_name,
                            "uid": uid,
                            "event_time": ev.isoformat() if ev else None,
                            "event_source": ev_src,
                            "record_time": rt.isoformat() if rt else None,
                            "record_source": rt_src,
                        })

                if st.total:
                    stats[key] = st

    # ---- report ------------------------------------------------------------
    print()
    print("=" * 96)
    print("event_time coverage (when did it happen)")
    print("=" * 96)
    header = f"  {'tower/layer':24s} {'units':>6s} {'filled':>7s} {'rate':>7s}  {'unparseable':>11s}  source breakdown"
    print(header)
    print("  " + "-" * (len(header) - 2))
    low: List[str] = []
    for key in sorted(stats, key=lambda k: (k != "hierarchical/L0", k)):
        st = stats[key]
        src = ", ".join(f"{k}={v}" for k, v in st.event_by_source.most_common(3)) or "(none)"
        flag = ""
        if st.event_rate < args.min_event_coverage:
            flag = "  <-- LOW"
            low.append(key)
        print(f"  {key:24s} {st.total:6d} {st.event_filled:7d} {st.event_rate * 100:6.1f}%  "
              f"{st.event_unparseable:11d}  {src}{flag}")

    print()
    print("=" * 96)
    print("record_time coverage (when was it stored)")
    print("=" * 96)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key in sorted(stats):
        st = stats[key]
        src = ", ".join(f"{k}={v}" for k, v in st.record_by_source.most_common(3)) or "(none)"
        print(f"  {key:24s} {st.total:6d} {st.record_filled:7d} {st.record_rate * 100:6.1f}%  "
              f"{'-':>11s}  {src}")

    # ---- honest accounting of what cannot be recovered ---------------------
    print()
    print("=" * 96)
    print("what this artifact can and cannot supply")
    print("=" * 96)
    for key in sorted(stats):
        st = stats[key]
        if st.record_rate == 0.0:
            print(f"  {key:24s} record_time NOT per-unit; "
                  f"graph-level build_timestamp = {graph_record_time.get(key.split('/')[0], 'n/a')}")
    print("  => record_time is a per-unit field only inside the entity-relation tower.")
    print("     For the other two towers the only available value is the graph build time,")
    print("     which is identical for every unit and therefore useless as a filter axis.")
    print("     Consequence for R2: the record-time axis can be demonstrated on the entity")
    print("     tower, and must otherwise be treated as constant.")

    # ---- verdict ----------------------------------------------------------
    print()
    print("=" * 96)
    print("VERDICT")
    print("=" * 96)
    failures: List[str] = []
    for key, st in stats.items():
        if st.event_rate < args.min_event_coverage:
            failures.append(f"{key}: event_time coverage {st.event_rate * 100:.1f}% "
                            f"< {args.min_event_coverage * 100:.0f}%")
    if failures:
        for f in failures:
            print(f"  WARN {f}")
        print("  => those tower/layers cannot support a time-range predicate;")
        print("     either exclude them from R2 or lower the threshold deliberately.")
    else:
        print(f"  OK   every tower/layer reaches >= {args.min_event_coverage * 100:.0f}% event-time coverage")

    if args.emit_sidecar:
        out = Path(args.emit_sidecar)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in sidecar_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        filled = sum(1 for r in sidecar_rows if r["event_time"])
        print(f"\n  sidecar written: {out}")
        print(f"    rows={len(sidecar_rows)}  with event_time={filled}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
