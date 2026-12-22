#!/usr/bin/env python3
"""Smoke test: can a *live* ``SemanticGraph`` be loaded from the snapshot?

Why this file exists
--------------------
The static audit can prove ``rx_graph.pkl`` is structurally parseable, but it
cannot prove that ``SemanticGraph.load_graph`` actually reconstructs the graph at
runtime.  That distinction matters because ``load_graph`` has an ``except``
fallback that **silently drops every relation edge** -- the failure signature is
``edges == 0`` with no exception.

Run this before any evaluation.  If it reports zero edges, every graph-based
number downstream would be wrong *and* silent.

Usage
-----
::

    python3 tools/smoke_load_graph.py                       # auto-detect snapshot
    python3 tools/smoke_load_graph.py --data-root /mnt/d/learning/oop/mandol论文压缩包/mandol论文压缩包
    python3 tools/smoke_load_graph.py --tower hierarchical_content
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

TOWERS = ("hierarchical_content", "entity_relation", "episodic_memory")

#: expected numbers for conv-26, measured offline from the raw artifacts
EXPECTED = {
    "hierarchical_content": {"units": 484, "edges": 1293,
                             "edge_types": {"aggregated_into", "belongs_to_session"}},
    "entity_relation": {"units": 680, "edges": 686,
                        "edge_types": {"MENTION_OF"}},
    "episodic_memory": {"units": 226, "edges": 0, "edge_types": set()},
}

REQUIRED_PACKAGES = ("faiss", "rustworkx", "torch", "numpy", "sentence_transformers",
                     "accelerate")

#: import name -> pip name, where they differ
PIP_NAMES = {"faiss": "faiss-cpu"}

#: Recognised environment failures: (substring in the error, what to do).
#: Matching here turns "three towers each fail identically" into one actionable line.
ENV_FAILURES = (
    ("requires `accelerate`", "pip install accelerate"),
    ("requires accelerate", "pip install accelerate"),
    ("No module named 'faiss'", "pip install faiss-cpu"),
    ("No module named 'rustworkx'", "pip install rustworkx"),
    ("Failed to initialize text embedding model", "check the HF model download / network"),
)


def find_snapshot_root(explicit: Optional[str]) -> Path:
    """Locate the snapshot root, tolerating both Windows and WSL path styles."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_dir():
            raise SystemExit(f"--data-root is not a directory: {path}")
        return path

    for base in (REPO_ROOT, REPO_ROOT.parent, REPO_ROOT.parent.parent):
        for name in ("mandol论文压缩包", "mandol论文压缩包/mandol论文压缩包"):
            candidate = base / name
            if candidate.is_dir() and any((candidate / t).is_dir() for t in TOWERS):
                return candidate

    for parent in (REPO_ROOT.parent, REPO_ROOT.parent.parent):
        if not parent.is_dir():
            continue
        for candidate in parent.rglob("hierarchical_content"):
            root = candidate.parent
            if any((root / t).is_dir() for t in TOWERS):
                return root

    raise SystemExit("could not locate the snapshot; pass --data-root explicitly")


def check_packages() -> List[str]:
    missing: List[str] = []
    for name in REQUIRED_PACKAGES:
        try:
            __import__(name)
        except Exception:  # noqa: BLE001 - any import failure counts as missing
            missing.append(name)
    return missing


def describe_edges(rx_graph: Any) -> Tuple[int, Dict[str, int], Optional[str]]:
    """Return ``(edge_count, type_histogram, error)`` without assuming the API."""
    try:
        count = rx_graph.num_edges()
    except Exception as exc:  # noqa: BLE001
        return -1, {}, f"num_edges() failed: {type(exc).__name__}: {exc}"

    histogram: Dict[str, int] = {}
    try:
        for edge in rx_graph.weighted_edge_list():
            payload = edge[2] if len(edge) > 2 else {}
            label = str((payload or {}).get("type")) if isinstance(payload, dict) else None
            histogram[label or "<no type>"] = histogram.get(label or "<no type>", 0) + 1
    except Exception as exc:  # noqa: BLE001
        return count, {}, f"weighted_edge_list() failed: {type(exc).__name__}: {exc}"
    return count, histogram, None


def inspect(graph: Any, tower: str) -> Dict[str, Any]:
    semantic_map = getattr(graph, "semantic_map", None)
    units = len(getattr(semantic_map, "memory_units", {}) or {})
    spaces = len(getattr(semantic_map, "memory_spaces", {}) or {})

    faiss_index = getattr(semantic_map, "faiss_index", None)
    faiss_total = getattr(faiss_index, "ntotal", None) if faiss_index is not None else None

    rx_graph = getattr(graph, "rx_graph", None)
    if rx_graph is None:
        edges, histogram, edge_error = -1, {}, "graph.rx_graph is None"
    else:
        edges, histogram, edge_error = describe_edges(rx_graph)
    nodes = None
    if rx_graph is not None:
        try:
            nodes = rx_graph.num_nodes()
        except Exception:  # noqa: BLE001
            nodes = None

    sparse_disabled = 0
    try:
        multi = graph.get_multi_retriever()
        retrievers = getattr(multi, "retrievers", {}) or {}
        sparse_disabled = len(retrievers)
    except Exception:  # noqa: BLE001
        retrievers = {}

    return {
        "units": units,
        "spaces": spaces,
        "faiss": faiss_total,
        "nodes": nodes,
        "edges": edges,
        "edge_histogram": histogram,
        "edge_error": edge_error,
        "retriever_count": sparse_disabled,
    }


def verdict(tower: str, info: Dict[str, Any], strict: bool) -> List[str]:
    problems: List[str] = []
    expected = EXPECTED.get(tower)

    if info["units"] and expected and info["units"] != expected["units"]:
        problems.append(
            f"units {info['units']} != expected {expected['units']}"
        )
    if info["edges"] < 0:
        problems.append(f"could not read edges: {info['edge_error']}")
    elif expected and expected["edges"] and info["edges"] == 0:
        problems.append(
            "edges == 0 -- this is the known failure signature: load_graph's except "
            "fallback silently dropped every relation edge"
        )
    elif strict and expected and info["edges"] != expected["edges"]:
        problems.append(f"edges {info['edges']} != expected {expected['edges']}")

    if expected and expected["edge_types"]:
        seen = set(info["edge_histogram"])
        missing = expected["edge_types"] - seen
        if missing and not problems:
            problems.append(f"edge types missing from the graph: {sorted(missing)}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None,
                        help="snapshot root containing the three tower directories")
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--tower", default=None, choices=TOWERS,
                        help="inspect only this tower (default: all three)")
    parser.add_argument("--strict", action="store_true",
                        help="also require the exact expected edge count")
    args = parser.parse_args()

    root = find_snapshot_root(args.data_root)
    print(f"snapshot root : {root}")
    print(f"sample        : {args.sample}")
    print()

    missing = check_packages()
    if missing:
        print("MISSING PACKAGES: " + ", ".join(missing))
        print("  install with: python3 -m pip install "
              + " ".join(PIP_NAMES.get(m, m) for m in missing))
        print("  (numpy must be <2.0 for this codebase: pip install 'numpy<2.0')")
        if "accelerate" in missing:
            print()
            print("  why: SemanticMap.__init__ loads the embedding model with")
            print("       device_map=..., and that path requires accelerate.  It is not a")
            print("       declared Mandol dependency, so it is easy to miss.")
        return 2

    from mandol.core.semantic_graph import SemanticGraph

    targets = (args.tower,) if args.tower else TOWERS
    failed: List[str] = []
    for tower in targets:
        directory = root / tower / args.sample
        print("=" * 84)
        print(f"{tower}")
        print("=" * 84)
        print(f"  directory : {directory}")
        if not directory.is_dir():
            print("  FAIL directory does not exist")
            failed.append(f"{tower}: directory missing")
            continue
        for name in ("graph_state.json", "rx_graph.pkl", "semantic_map_data"):
            present = (directory / name).exists()
            print(f"  {'ok  ' if present else 'MISS'} {name}")
            if not present:
                failed.append(f"{tower}: {name} missing")

        try:
            graph = SemanticGraph.load_graph(str(directory))
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL load_graph: {message}")
            remedy = None
            for needle, hint in ENV_FAILURES:
                if needle in message:
                    remedy = hint
                    break
            if remedy is not None:
                print(f"  -> environment problem, not a graph problem.  Try: {remedy}")
                print()
                print("  stopping here: the remaining towers would fail identically.")
                failed.append(f"{tower}: load_graph failed ({remedy})")
                return 1
            failed.append(f"{tower}: load_graph raised {type(exc).__name__}")
            print()
            continue

        info = inspect(graph, tower)
        print(f"  units     : {info['units']}")
        print(f"  spaces    : {info['spaces']}")
        print(f"  faiss     : {info['faiss']}")
        print(f"  nodes     : {info['nodes']}")
        print(f"  edges     : {info['edges']}")
        if info["edge_histogram"]:
            for label, count in sorted(info["edge_histogram"].items(), key=lambda kv: -kv[1]):
                print(f"    {label:24s} {count}")
        print(f"  retrievers: {info['retriever_count']}")

        problems = verdict(tower, info, args.strict)
        if problems:
            for line in problems:
                print(f"  FAIL {line}")
                failed.append(f"{tower}: {line}")
        else:
            print("  ok   graph loaded with its relation edges intact")
        print()

    print("=" * 84)
    print("VERDICT")
    print("=" * 84)
    if failed:
        for line in failed:
            print(f"  FAIL {line}")
        print()
        print("  Do not run the evaluation until this is clean: a dropped-edge graph")
        print("  produces wrong numbers without raising anything.")
        return 1

    print("  OK   every tower loaded with the expected units and edge structure")
    print()
    print("  next: python3 tools/run_evaluation.py --real --data-root <same root>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
