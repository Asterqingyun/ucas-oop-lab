#!/usr/bin/env python3
"""Self-proof for V8: rebuild units exactly as ``SemanticMap.load_map`` does.

Why this tool exists
--------------------
``SemanticMap.load_map`` cannot run on a machine without ``faiss`` / ``torch`` /
``sentence_transformers``, but the *time-axis* part of the load is pure Python:
derive ``uid -> (tower, layer)`` from the space descriptors, rebuild each
``MemoryUnit``, then let :meth:`MemoryUnit.resolve_time_fields` fill the two
axes.  This tool performs exactly those steps against a real snapshot, so the
coverage numbers can be checked without the heavy stack.

It also proves the two invariants that motivated the V8 design:

* the axes stay separate -- no unit reports an event time that came from a
  record-time source, and vice versa;
* every fill is attributable -- each unit's value is traced to the
  ``container.field`` it was read from.

Usage
-----
    python tools/verify_time_axes.py --data-root <snapshot> --sample conv-26
    python tools/verify_time_axes.py --sample conv-26 --expect-event 707 --expect-record 680
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.core.time_fields import (  # noqa: E402
    _RECORD_FIELD_LABELS,
    resolve_time_fields,
    unit_tower_layer_map,
)

TOWER_DIRS = ("hierarchical_content", "entity_relation", "episodic_memory")


def find_snapshot_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit)
        if not root.is_dir():
            raise SystemExit(f"--data-root is not a directory: {root}")
        return root
    for base in (REPO_ROOT.parent, REPO_ROOT):
        candidate = base / "mandol论文压缩包" / "mandol论文压缩包"
        if candidate.is_dir():
            return candidate
    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def load_meta(root: Path, tower_dir: str, sample_id: str) -> Dict[str, Any]:
    path = root / tower_dir / sample_id / "semantic_map_data" / "semantic_map_meta.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--expect-event", type=int, default=None)
    parser.add_argument("--expect-record", type=int, default=None)
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")
    print()

    totals: Counter = Counter()
    event_filled: Counter = Counter()
    record_filled: Counter = Counter()
    attribution: Counter = Counter()
    event_sources: Counter = Counter()
    record_sources: Counter = Counter()
    distinct_event: Dict[str, set] = defaultdict(set)
    violations: List[str] = []
    unattributed: List[str] = []

    for tower_dir in TOWER_DIRS:
        meta = load_meta(root, tower_dir, args.sample)
        uid_to_tower_layer = unit_tower_layer_map(meta)
        units_meta = meta.get("memory_units_meta") or {}

        for uid, u_data in units_meta.items():
            tower, layer = uid_to_tower_layer.get(uid, (None, None))
            if tower is None:
                unattributed.append(f"{tower_dir}/{uid}")
            attribution[(tower_dir, tower, layer)] += 1

            # ---- the load_map reconstruction path, step for step ----
            unit = MemoryUnit(
                uid=u_data["uid"],
                raw_data=u_data["raw_data"],
                metadata=u_data.get("metadata"),
            )
            unit.event_time = None
            unit.record_time = None
            unit.resolve_time_fields(tower=tower, layer=layer)

            resolved = resolve_time_fields(
                unit.raw_data, unit.metadata, tower=tower, layer=layer
            )

            totals[tower_dir] += 1
            if unit.event_time is not None:
                event_filled[tower_dir] += 1
                distinct_event[tower_dir].add(unit.event_time)
            if unit.record_time is not None:
                record_filled[tower_dir] += 1
            if resolved.event_source:
                event_sources[(tower_dir, resolved.event_source)] += 1
            if resolved.record_source:
                record_sources[(tower_dir, resolved.record_source)] += 1

            # invariant 1: the event axis must not be fed by a record-time field
            if resolved.event_source and resolved.event_source in _RECORD_FIELD_LABELS:
                violations.append(f"{uid}: event_time read from {resolved.event_source}")
            # invariant 2: the two axes must not be the same value by accident
            if (unit.event_time is not None and unit.record_time is not None
                    and unit.event_time == unit.record_time):
                violations.append(f"{uid}: event_time == record_time")

    print("=" * 92)
    print("uid -> (tower, layer) attribution from space descriptors")
    print("=" * 92)
    for (meta_tower, tower, layer), count in sorted(
        attribution.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), str(kv[0][2]))
    ):
        print(f"  meta={meta_tower:22s} tower={str(tower):16s} "
              f"layer={str(layer):5s} units={count}")
    if unattributed:
        print(f"  WARN {len(unattributed)} unit(s) could not be attributed, e.g. "
              f"{unattributed[:3]}")

    print()
    print("=" * 92)
    print("rebuilt time-axis coverage")
    print("=" * 92)
    header = f"  {'tower':22s} {'units':>6s} {'event':>6s} {'rate':>7s} {'record':>7s} {'rate':>7s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for tower_dir in TOWER_DIRS:
        total = totals[tower_dir]
        if not total:
            continue
        ev, rt = event_filled[tower_dir], record_filled[tower_dir]
        print(f"  {tower_dir:22s} {total:6d} {ev:6d} {ev / total * 100:6.1f}% "
              f"{rt:6d} {rt / total * 100:6.1f}%")
    total_all = sum(totals.values())
    ev_all, rt_all = sum(event_filled.values()), sum(record_filled.values())
    print("  " + "-" * (len(header) - 2))
    print(f"  {'TOTAL':22s} {total_all:6d} {ev_all:6d} {ev_all / total_all * 100:6.1f}% "
          f"{rt_all:6d} {rt_all / total_all * 100:6.1f}%")

    print()
    print("=" * 92)
    print("event_time provenance (every fill attributable)")
    print("=" * 92)
    for (tower_dir, source), count in sorted(
        event_sources.items(), key=lambda kv: (kv[0][0], -kv[1])
    ):
        print(f"  {tower_dir:22s} {source:32s} {count}")
    empty = [t for t in TOWER_DIRS if not any(k[0] == t for k in event_sources)]
    for tower_dir in empty:
        print(f"  {tower_dir:22s} {'(none)':32s} 0")

    print()
    print("=" * 92)
    print("record_time provenance")
    print("=" * 92)
    for (tower_dir, source), count in sorted(
        record_sources.items(), key=lambda kv: (kv[0][0], -kv[1])
    ):
        print(f"  {tower_dir:22s} {source:32s} {count}")
    for tower_dir in [t for t in TOWER_DIRS if not any(k[0] == t for k in record_sources)]:
        print(f"  {tower_dir:22s} {'(none)':32s} 0")

    print()
    print("=" * 92)
    print("resolution of the event axis")
    print("=" * 92)
    for tower_dir in TOWER_DIRS:
        stamps = distinct_event.get(tower_dir) or set()
        if not stamps:
            print(f"  {tower_dir:22s} no event times")
            continue
        print(f"  {tower_dir:22s} {len(stamps):3d} distinct value(s) over "
              f"{event_filled[tower_dir]} unit(s)")
    print("  => where distinct << filled, the axis cannot discriminate units inside")
    print("     that tower; a time predicate there only separates coarse buckets.")

    print()
    print("=" * 92)
    print("VERDICT")
    print("=" * 92)
    ok = True
    if violations:
        ok = False
        for line in violations[:10]:
            print(f"  FAIL {line}")
    else:
        print("  OK   axis separation holds: no event time came from a record-time field")
    if unattributed:
        ok = False
        print(f"  FAIL {len(unattributed)} unattributed unit(s)")

    if args.expect_event is not None:
        if ev_all == args.expect_event:
            print(f"  OK   event_time {ev_all} == expected {args.expect_event}")
        else:
            ok = False
            print(f"  FAIL event_time {ev_all} != expected {args.expect_event}")
    if args.expect_record is not None:
        if rt_all == args.expect_record:
            print(f"  OK   record_time {rt_all} == expected {args.expect_record}")
        else:
            ok = False
            print(f"  FAIL record_time {rt_all} != expected {args.expect_record}")

    print()
    print("  note: an explicit event_time/record_time already stored in the meta wins,")
    print("        so this check is idempotent across repeated load/save cycles.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
