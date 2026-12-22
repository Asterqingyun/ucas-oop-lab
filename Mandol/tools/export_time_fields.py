"""Export the per-unit time-axis attribution for one snapshot sample.

Why this exists
---------------
``mandol/core/time_fields.py`` decides, per (tower, layer), which payload field
each temporal axis reads.  That mapping is the only thing standing between "the
event happened then" and "the record was written then", so it has to be
*inspectable*: for every unit, which field won and which axis it fed.

Without an export, the only evidence is a coverage total (707 / 680), and a total
cannot show that a *wrong* field produced a *plausible* number -- which is exactly
the failure this project already hit once (``raw_data.timestamp`` holding a build
timestamp on 15 episodic units while the event-time count still looked healthy).

The output is derived data.  Regenerate it after any change to ``time_fields.py``;
do not hand-edit it, and do not trust a copy that predates such a change.

Usage::

    python tools/export_time_fields.py [--data-root DIR] [--sample conv-26] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for path in (str(REPO_ROOT / "src"), str(TOOLS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from mandol.core.time_fields import (  # noqa: E402
    event_specs_for,
    record_specs_for,
    try_sources,
)

from build_constraint_queries import (  # noqa: E402
    _layer_of,
    _tower_kind,
    find_snapshot_root,
    load_all_towers,
)

DEFAULT_OUT = REPO_ROOT / "data" / "time_fields_conv26.jsonl"


def _iter_units(snapshot):
    units = getattr(snapshot, "units", None) or {}
    return units.items() if isinstance(units, dict) else units


def build_rows(towers) -> list:
    """One row per unit, for every tower in ``towers``.

    The spec lookup deliberately mirrors ``build_oracle`` line for line
    (``_tower_kind`` + ``_layer_of`` + ``try_sources``): an export that resolved
    times by a *different* route could disagree with the ground truth it is meant
    to explain, and the disagreement would look like a data problem.
    """
    rows = []
    for tower, snapshot in sorted(towers.items()):
        kind = _tower_kind(tower)
        for uid, unit in _iter_units(snapshot):
            layer = _layer_of(unit)
            event_time, event_source, _ = try_sources(
                unit, event_specs_for(kind, layer)
            )
            record_time, record_source, _ = try_sources(
                unit, record_specs_for(kind)
            )
            rows.append(
                {
                    "uid": str(uid),
                    "tower": tower,
                    "tower_kind": kind,
                    "layer": layer,
                    "space": unit.get("space") or (unit.get("metadata") or {}).get("space"),
                    "event_time": event_time.isoformat() if event_time else None,
                    "event_source": event_source,
                    "record_time": record_time.isoformat() if record_time else None,
                    "record_source": record_source,
                }
            )
    rows.sort(key=lambda r: (r["tower"], r["uid"]))
    return rows


def report(rows) -> None:
    print(f"units exported : {len(rows)}")
    print(f"event_time     : {sum(1 for r in rows if r['event_time'])}")
    print(f"record_time    : {sum(1 for r in rows if r['record_time'])}")
    for tower in sorted({r["tower"] for r in rows}):
        group = [r for r in rows if r["tower"] == tower]
        ev = sum(1 for r in group if r["event_time"])
        rt = sum(1 for r in group if r["record_time"])
        print(f"  {tower:24s} units={len(group):4d}  event={ev:4d}  record={rt:4d}")

    print()
    print("event sources per tower (this is the point of the file):")
    for tower in sorted({r["tower"] for r in rows}):
        hist = Counter(
            (r["event_source"] or "<none>") for r in rows if r["tower"] == tower
        )
        if not hist:
            continue
        parts = ", ".join(f"{k}={v}" for k, v in sorted(hist.items()))
        print(f"  {tower:24s} {parts}")

    # The invariant that matters: no unit may take its event time from a field
    # that any tower declares as a record-time source.
    record_labels = {
        r["record_source"] for r in rows if r["record_source"]
    }
    overlap = {
        r["event_source"] for r in rows
        if r["event_source"] and r["event_source"] in record_labels
    }
    print()
    if overlap:
        print(f"  FAIL axes overlap on {sorted(overlap)}: one field feeds both axes")
    else:
        print("  OK   no field feeds both axes")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--check", action="store_true",
                        help="compare with the existing file instead of rewriting it")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    towers = load_all_towers(root, sample_id=args.sample)
    rows = build_rows(towers)

    out = Path(args.out)
    if args.check:
        if not out.exists():
            print(f"missing: {out}")
            return 1
        old = [json.loads(line) for line in out.open(encoding="utf-8")]
        drift = [
            (a["uid"], a["event_source"], b["event_source"])
            for a, b in zip(old, rows)
            if a["uid"] != b["uid"] or a["event_source"] != b["event_source"]
        ]
        print(f"existing rows : {len(old)}   regenerated: {len(rows)}")
        print("drift         :", drift[:10] if drift else "NONE")
        return 0 if not drift and len(old) == len(rows) else 1

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}")
    print()
    report(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
