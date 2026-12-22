"""Probe: which attributes does the PRODUCTION constraint context actually index?

Q1's parser wants to emit a `speaker` condition (the only filter a LoCoMo question
can yield from its own text).  This probe asks the shipped runtime -- not the
offline oracle used by the earlier rounds -- whether `speaker` is a queryable
attribute, and what an unindexed attribute evaluates to.

Read-only: loads the snapshot, prints, exits.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SNAPSHOT = Path(r"D:\learning\oop\mandol论文压缩包\mandol论文压缩包")


def main() -> int:
    from mandol.core.semantic_graph import SemanticGraph
    from mandol.query import AttrCond, MissingPolicy

    directory = SNAPSHOT / "hierarchical_content" / "conv-26"
    graph = SemanticGraph.load_graph(str(directory))
    ctx = graph.constraint_context()

    print(f"tower          : hierarchical_content/conv-26")
    print(f"total_units    : {ctx.total_units}")

    indexed = sorted(ctx._attr_index.attributes()) if hasattr(ctx, "_attr_index") else []
    print(f"indexed attrs  : {indexed}")

    for attr in ("speaker", "memory_level", "session_id", "content_type"):
        print(f"  attribute[{attr!r}] in context: {attr in indexed}")

    print()
    print("what does a condition on an UNINDEXED attribute evaluate to?")
    for attr, value in (("speaker", "Caroline"), ("memory_level", "L0"), ("content_type", "x")):
        cond = AttrCond(attr, value)
        cand = cond.evaluate(ctx)
        print(f"  AttrCond({attr!r}, {value!r}) -> {len(cand.int_ids)} candidates"
              f"   missing_policy={getattr(cond, 'missing', None)!r}")

    print()
    print("and with an explicit KEEP policy (the other side of the guard):")
    try:
        cond = AttrCond("speaker", "Caroline", missing=MissingPolicy.KEEP)
        print(f"  AttrCond('speaker','Caroline',KEEP) -> "
              f"{len(cond.evaluate(ctx).int_ids)} candidates")
    except Exception as exc:  # noqa: BLE001
        print(f"  KEEP variant raised {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
