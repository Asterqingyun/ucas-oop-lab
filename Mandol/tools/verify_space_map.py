#!/usr/bin/env python3
"""Verify :mod:`mandol.compat.tower_space` against a real artifact snapshot.

Checks performed per tower
--------------------------
1. every space name in ``semantic_map_meta.json`` is classified (no leftovers);
2. the sum of *leaf* spaces equals the number of units in the map, i.e. leaves
   are disjoint and cover the tower exactly;
3. entity-relation slices that partition the leaf (``type_*``) add up to it;
4. the canonical (``main``-branch) ``TowerSpace`` names resolve onto the actual
   spaces present in this snapshot.

Usage
-----
    python tools/verify_space_map.py --data-root "/path/to/mandol数据"
    python tools/verify_space_map.py            # 自动在仓库同级目录里找
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mandol.compat.tower_space import (  # noqa: E402
    MemoryLayer,
    SpaceRole,
    TowerKind,
    TowerSpaceMap,
)

SAMPLE_ID = "conv-26"
TOWER_DIRS: Tuple[str, ...] = ("hierarchical_content", "entity_relation", "episodic_memory")

# canonical names we expect to be resolvable on an artifact snapshot
CANONICAL_PROBES = (
    "hierarchical_memory:L0_Observation",
    "hierarchical_memory:L1_Summary",
    "hierarchical_memory:L2_Insight",
    "entity_relation:entities",
    "episodic_memory",
)


def find_data_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit)
        if not root.is_dir():
            raise SystemExit(f"--data-root not a directory: {root}")
        return root

    # walk up from the repo and look for a folder that has TOWER_DIRS at some depth
    for base in [REPO_ROOT.parent, REPO_ROOT, REPO_ROOT.parent.parent]:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            if ".git" in dirpath or "node_modules" in dirpath:
                continue
            depth = Path(dirpath).relative_to(base).parts
            if len(depth) > 3:
                dirnames[:] = []
                continue
            if "locomo10.json" in filenames and all(d in dirnames for d in TOWER_DIRS):
                return Path(dirpath)
    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def load_meta(root: Path, tower_dir: str) -> Dict:
    path = root / tower_dir / SAMPLE_ID / "semantic_map_data" / "semantic_map_meta.json"
    if not path.is_file():
        raise SystemExit(f"missing semantic_map_meta.json: {path}")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    root = find_data_root(args.data_root)
    print(f"data root : {root}")

    failures: List[str] = []
    maps: Dict[str, TowerSpaceMap] = {}

    for tower_dir in TOWER_DIRS:
        meta = load_meta(root, tower_dir)
        space_map = TowerSpaceMap.from_semantic_map_meta(meta)
        maps[tower_dir] = space_map

        total_units = len(meta.get("memory_units_meta") or {})
        hr(f"{tower_dir}   units={total_units}   spaces={len(space_map.descriptors())}")

        # ---- 1. classification table
        by_tower: Dict[TowerKind, List] = {}
        for d in space_map.descriptors():
            by_tower.setdefault(d.tower, []).append(d)

        for tower, ds in by_tower.items():
            leaves = [d for d in ds if d.role is SpaceRole.LEAF]
            views = [d for d in ds if d.role is SpaceRole.VIEW]
            slices = [d for d in ds if d.role is SpaceRole.SLICE]
            print(f"  tower={tower.value:16s} leaves={len(leaves):2d} slices={len(slices):2d} views={len(views):2d}")
            for d in sorted(leaves, key=lambda x: x.name):
                print(f"      LEAF   {d.name:42s} n={d.unit_count:4d}  layer={d.layer.value if d.layer else '-'}")
            if slices:
                kinds: Dict[str, int] = {}
                for d in slices:
                    kinds[str(d.slice_kind)] = kinds.get(str(d.slice_kind), 0) + 1
                print(f"      SLICE  by kind: {dict(sorted(kinds.items()))}")
                biggest = sorted(slices, key=lambda x: -x.unit_count)[:3]
                for d in biggest:
                    print(f"             e.g. {d.name:38s} n={d.unit_count:4d} ({d.slice_kind}={d.slice_value})")

        # ---- 2. unclassified
        unknown = space_map.unclassified()
        if unknown:
            failures.append(f"{tower_dir}: {len(unknown)} unclassified space(s): {unknown[:5]}")
            print(f"  !! UNCLASSIFIED: {unknown}")
        else:
            print("  OK   all spaces classified")

        # ---- 3. leaf coverage
        if tower_dir == "hierarchical_content":
            covered = space_map.covered_units(TowerKind.HIERARCHICAL)
            ok = covered == total_units
            print(f"  {'OK  ' if ok else '!!  '} hierarchical leaf sum = {covered} / units = {total_units}")
            if not ok:
                failures.append(f"{tower_dir}: leaf sum {covered} != units {total_units}")

        if tower_dir == "entity_relation":
            covered = space_map.covered_units(TowerKind.ENTITY_RELATION)
            ok = covered == total_units
            print(f"  {'OK  ' if ok else '!!  '} entity leaf sum = {covered} / units = {total_units}")
            if not ok:
                failures.append(f"{tower_dir}: leaf sum {covered} != units {total_units}")

            # type_* slices should partition the leaf
            type_slices = space_map.slices(TowerKind.ENTITY_RELATION, kind="entity_type")
            part = sum(d.unit_count for d in type_slices.values())
            ok = part == covered
            print(f"  {'OK  ' if ok else 'WARN'} entity_type slices partition: {len(type_slices)} slices, "
                  f"sum={part} / leaf={covered}")
            if not ok:
                failures.append(f"{tower_dir}: entity_type slices sum {part} != leaf {covered}")

        if tower_dir == "episodic_memory":
            covered = space_map.covered_units(TowerKind.EPISODIC)
            ok = covered == total_units
            print(f"  {'OK  ' if ok else '!!  '} episodic leaf sum = {covered} / units = {total_units}")
            if not ok:
                failures.append(f"{tower_dir}: leaf sum {covered} != units {total_units}")

    # ---- 4. canonical resolution against the union of all towers
    hr("canonical TowerSpace name -> concrete spaces + attribute predicates")
    merged: Dict[str, int] = {}
    for tower_dir, space_map in maps.items():
        for d in space_map.descriptors():
            merged[d.name] = d.unit_count
    merged_map = TowerSpaceMap(merged)
    for canon in CANONICAL_PROBES:
        res = merged_map.resolve_detail(canon)
        flag = "OK  " if res.resolved else "!!  "
        attrs = f"  attrs={dict(res.attributes)}" if res.attributes else ""
        print(f"  {flag} {canon:34s} -> {list(res.spaces)}{attrs}")
        if not res.resolved:
            failures.append(f"canonical '{canon}' did not resolve: {res.reason}")
    # the two entity sub-spaces must NOT be conflated silently
    ent = merged_map.resolve_detail("entity_relation:entities")
    men = merged_map.resolve_detail("entity_relation:mentions")
    rel = merged_map.resolve_detail("entity_relation:relations")
    print(f"  --   {'entity_relation:relations':34s} -> {list(rel.spaces)}   ({rel.reason})")
    if ent.attributes == men.attributes:
        failures.append("entities/mentions resolved to the same predicate")
    else:
        print(f"  OK   entities/mentions distinguished by attribute: "
              f"{dict(ent.attributes)} vs {dict(men.attributes)}")
    if rel.spaces:
        failures.append("relations should not map to any space (they are edges)")

    # ---- 5. retrieval-space helper
    hr("retrieval_spaces() — what a backend should actually be handed")
    for tower in TowerKind:
        names = merged_map.leaf_spaces(tower)
        if not names:
            continue
        print(f"  {tower.value:16s} -> {names}")
    print(f"  {'hierarchical/L1':16s} -> {merged_map.leaf_spaces(TowerKind.HIERARCHICAL, MemoryLayer.L1)}")
    print(f"  {'hierarchical/L2':16s} -> {merged_map.leaf_spaces(TowerKind.HIERARCHICAL, MemoryLayer.L2)}")

    # ---- verdict
    hr("VERDICT")
    if failures:
        for f in failures:
            print("  FAIL:", f)
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
