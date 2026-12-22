#!/usr/bin/env python3
"""Static audit of the P6 wiring's assumptions.

Why static
----------
The wiring added in P6 exercises ``SemanticGraph`` and ``SemanticMap``, which need
``faiss`` / ``rustworkx`` / ``torch``.  This development machine has none of them,
so the wiring cannot be *run* here -- but it can still be *checked*: every
attribute and method it touches must exist in the classes it touches.

This tool parses the source with :mod:`ast` (no imports, no heavy stack) and
asserts that each name the wiring relies on is defined on the expected class.  It
catches the most likely failure of untested wiring: a renamed attribute or a
method that lives on a different object, which would otherwise surface as an
``AttributeError`` on a user's machine.

Usage::

    python tools/audit_wiring.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src" / "mandol"

#: class name -> source file
TARGETS: Dict[str, Path] = {
    "SemanticGraph": SRC / "core" / "semantic_graph.py",
    "SemanticMap": SRC / "core" / "semantic_map.py",
    "MemoryUnit": SRC / "core" / "memory_unit.py",
}

#: class -> names the query layer relies on, with the reason it needs each one
REQUIRED: Dict[str, List[Tuple[str, str]]] = {
    "SemanticGraph": [
        ("rx_graph", "structural_neighbor_fn walks it directly"),
        ("_uid_to_index", "structural_neighbor_fn maps seed uid -> node index"),
        ("_index_to_uid", "structural_neighbor_fn maps node index -> uid"),
        ("semantic_map", "constraint_context reads memory_units from it"),
        ("get_multi_retriever", "query() defaults its retriever from it"),
        ("constraint_context", "new P6 entry point"),
        ("query", "new P6 entry point"),
    ],
    "SemanticMap": [
        ("memory_units", "SemanticMemoryContext builds over it"),
        ("_data_version", "SemanticMemoryContext polls it to rebuild indexes"),
        ("_uid_to_int_id", "the sparse int_id space that must be remapped densely"),
        ("_determine_search_strategy", "routing decision (P2/P5 threshold source)"),
    ],
    "MemoryUnit": [
        ("uid", "primary key"),
        ("_raw_data", "attribute extraction"),
        ("metadata", "attribute extraction fallback"),
        ("_event_time", "V8 event axis slot"),
        ("_record_time", "V8 record axis slot"),
    ],
}


def class_members(path: Path, class_name: str) -> Tuple[Set[str], Set[str]]:
    """Return ``(assigned_attrs, defined_methods)`` for one class in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    attrs: Set[str] = set()
    methods: Set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        # __slots__ declares attributes without assigning them
        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name) and target.id == "__slots__":
                        if isinstance(item.value, (ast.Tuple, ast.List)):
                            for element in item.value.elts:
                                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                                    attrs.add(element.value)
            elif isinstance(item, ast.AnnAssign):
                if isinstance(item.target, ast.Name) and item.target.id == "__slots__":
                    pass
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.add(item.name)
        # self.<attr> = ... anywhere in the class body
        for sub in ast.walk(node):
            if not isinstance(sub, (ast.Assign, ast.AnnAssign)):
                continue
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    attrs.add(target.attr)
        break
    return attrs, methods


def main() -> int:
    print("=" * 88)
    print("static audit: P6 wiring assumptions")
    print("=" * 88)

    failures: List[str] = []
    for class_name, required in REQUIRED.items():
        path = TARGETS[class_name]
        if not path.is_file():
            failures.append(f"{class_name}: source not found at {path}")
            continue
        attrs, methods = class_members(path, class_name)
        available = attrs | methods
        print()
        print(f"  {class_name}  ({path.relative_to(REPO_ROOT)})")
        for name, reason in required:
            if name in available:
                print(f"    ok    {name:28s} {reason}")
            else:
                print(f"    MISS  {name:28s} {reason}")
                failures.append(f"{class_name}.{name} is referenced by the wiring but not defined")

    print()
    print("=" * 88)
    print("VERDICT")
    print("=" * 88)
    if failures:
        for line in failures:
            print(f"  FAIL {line}")
        print()
        print("  => the wiring would raise AttributeError on a machine with the full")
        print("     dependency set.  Fix the names above before running P6 end to end.")
        return 1

    print("  OK   every attribute and method the wiring touches exists on its class")
    print()
    print("  scope of this check: it proves the wiring's *names* resolve.  It does NOT")
    print("  prove runtime behaviour -- hop direction, FAISS id semantics, and the")
    print("  multi-retriever's candidate_uids handling still need a real run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
