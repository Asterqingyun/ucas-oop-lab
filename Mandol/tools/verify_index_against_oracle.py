#!/usr/bin/env python3
"""Cross-check the P2 index layer against the round-8 oracle ground truth.

Why this is the right check
---------------------------
The query set was produced by an *independent* oracle
(``tools/build_constraint_queries.py``) that evaluates constraints with
``InMemoryConstraintContext`` over plain dicts extracted by its own per-tower
source table.  Re-evaluating the same condition trees through
``SemanticMemoryContext`` -- which reads V8 time slots and populates
``AttributeIndex``/``TimeIndex`` from ``MemoryUnit`` objects -- must reproduce
every ground-truth set exactly.

Two implementations, one answer.  If they disagree, one of them is wrong, and the
disagreement localises which.

Usage::

    python tools/verify_index_against_oracle.py --data-root <snapshot> --sample conv-26
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from mandol.core.memory_unit import MemoryUnit  # noqa: E402
from mandol.query import Executor, MemoryQuery, Planner, SemanticMemoryContext  # noqa: E402

from build_constraint_queries import (  # noqa: E402
    TOWER_DIRS,
    _layer_of,
    _tower_kind,
    build_oracle,
    find_snapshot_root,
    generate,
)
from snapshot_offline_loader import load_all_towers  # noqa: E402


def build_units(towers):
    """Reconstruct ``MemoryUnit`` objects exactly as ``SemanticMap.load_map`` does.

    Two details matter:

    * ``snap.units[uid]`` is the *whole* ``memory_units_meta`` entry, not the raw
      payload -- ``raw_data`` and ``metadata`` are its keys.
    * ``metadata`` is forwarded verbatim.  ``MemoryUnit.__init__`` only invents a
      ``metadata['created']`` when metadata is falsy, and the artifact supplies a
      real metadata dict for every unit, so no synthetic record time appears.

    Order matters too: ``SemanticMemoryContext`` uses position as the dense
    int_id, so walking towers and units in the oracle's own order makes every
    int_id line up and turns the comparison into a plain set comparison.
    """
    units = []
    for tower_dir in TOWER_DIRS:
        snap = towers.get(tower_dir)
        if snap is None:
            continue
        tower = _tower_kind(tower_dir)
        for uid, entry in snap.units.items():
            raw_data = entry.get("raw_data") or {}
            metadata = entry.get("metadata")
            unit = MemoryUnit(uid=str(uid), raw_data=raw_data, metadata=metadata)
            unit.event_time = None
            unit.record_time = None
            unit.resolve_time_fields(tower=tower, layer=_layer_of(entry))
            units.append(unit)
    return units


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")

    towers = load_all_towers(root, sample_id=args.sample)
    oracle = build_oracle(towers)
    all_rows = generate(oracle, towers)
    rows = [r for r in all_rows if r.gt_uids]
    skipped = len(all_rows) - len(rows)
    print(f"generated     : {len(all_rows)} queries "
          f"({skipped} skipped as degenerate / empty ground truth)")

    units = build_units(towers)
    # reuse the oracle's merged-tower walker: same uid space, same hop semantics,
    # so a GraphHop answered here is directly comparable to the oracle's
    ctx = SemanticMemoryContext.from_units(units, neighbor_fn=oracle.neighbor_fn)
    print(f"rebuilt units : {len(units)}   oracle universe: {oracle.ctx.total_units}")
    print()

    if len(units) != oracle.ctx.total_units:
        print(f"  FAIL unit count {len(units)} != oracle {oracle.ctx.total_units}")
        return 1

    info = ctx.explain()
    print("=" * 88)
    print("index capabilities as seen by the constraint layer")
    print("=" * 88)
    for attr, spec in sorted(info["attributes"].items()):
        print(f"  {attr:16s} cardinality={spec['cardinality']:3d}  known={spec['known']:5d}")
    for axis, spec in sorted(info["time_axes"].items()):
        print(f"  axis[{axis:6s}]    units={spec['units']:5d} distinct={spec['distinct']:4d} "
              f"compression={spec['compression']}")
    print(f"  index bytes   : {info['index_bytes']:,}")
    print()

    print("=" * 88)
    print("re-evaluating every usable query through the P2/P4 layers")
    print("=" * 88)
    mismatches = []
    per_category = Counter()
    fast_path = 0
    tree_path = 0
    opaque_total = 0
    for row in rows:
        expected = set(row.gt_uids)
        # direct constraint evaluation (P2 indexes)
        direct = set(ctx.uids_for_int_ids(row.constraint.evaluate(ctx).int_ids))
        # through the two-phase executor (P4 operators + ordering + recursion)
        execution = Executor(ctx).execute(constraint=row.constraint)
        executed = set(ctx.uids_for_int_ids(execution.candidates.int_ids))
        if execution.used_tree_evaluation:
            tree_path += 1
        else:
            fast_path += 1
        opaque_total += execution.opaque_evaluations
        per_category[row.category] += 1
        if direct != expected or executed != expected:
            missing = sorted(expected - executed)
            extra = sorted(executed - expected)
            mismatches.append((row.qid, row.category, row.semantic_text,
                               len(expected), len(executed),
                               missing[:3], extra[:3]))
        elif args.verbose:
            path = "tree" if execution.used_tree_evaluation else "fast"
            print(f"  OK   {row.qid:16s} |GT|={len(expected):4d} "
                  f"steps={len(execution.trace)} [{path} "
                  f"opaque={execution.opaque_evaluations}]")

    print(f"  queries checked: {len(rows)}  by category: {dict(per_category)}")
    print(f"  executor: {fast_path} cost-ordered flat plan(s), "
          f"{tree_path} recursive tree plan(s)")
    # Reported as measured, never preset to 0: an opaque node is a node this layer
    # handed to Constraint.evaluate instead of expanding, and hiding that count
    # would make "we recursed" indistinguishable from "we gave up".
    print(f"  opaque set-phase evaluations: {opaque_total}")

    # --- planned execution -------------------------------------------------
    print()
    print("=" * 88)
    print("planned execution (Planner -> Executor) and routing distribution")
    print("=" * 88)
    planner = Planner(ctx)
    routing_counts = Counter()
    planner_mismatches = []
    for row in rows:
        query = MemoryQuery(semantic_text="(structural query)", constraints=row.constraint)
        plan = planner.plan(query)
        result = Executor(ctx).run(plan)
        routing_counts[getattr(result.routing, "value", str(result.routing))] += 1
        got = set(ctx.uids_for_int_ids(result.candidates.int_ids))
        if got != set(row.gt_uids):
            planner_mismatches.append((row.qid, len(row.gt_uids), len(got)))
        if args.verbose:
            print(f"  {row.qid:16s} est_rho={plan.estimated_selectivity:.4f} "
                  f"routing={getattr(plan.routing, 'value', plan.routing):11s} "
                  f"measured={getattr(result.routing, 'value', result.routing)}")

    for name in ("pre_filter", "in_filter", "post_filter", "skip", "none"):
        if routing_counts[name]:
            print(f"  {name:12s} {routing_counts[name]:2d} "
                  f"({routing_counts[name] / len(rows) * 100:.0f}%)")
    if planner_mismatches:
        print(f"  FAIL {len(planner_mismatches)} planned execution(s) disagree with GT")
        return 1
    if mismatches:
        print()
        print(f"  {len(mismatches)} MISMATCH(ES)")
        for qid, cat, text, n_exp, n_got, missing, extra in mismatches:
            print(f"    {qid:16s} [{cat}] |GT|={n_exp} got={n_got}  {text}")
            if missing:
                print(f"      missing e.g. {missing}")
            if extra:
                print(f"      extra   e.g. {extra}")
        return 1

    print()
    print("=" * 88)
    print("VERDICT")
    print("=" * 88)
    print("  OK   every query reproduces the oracle ground truth exactly")
    print("  => AttributeIndex + TimeIndex + SemanticMemoryContext agree with the")
    print(f"     independent dict-based oracle on all {len(rows)} conditions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
