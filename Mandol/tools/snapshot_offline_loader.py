#!/usr/bin/env python3
"""Load a paper-artifact snapshot **without** faiss / rustworkx / torch.

Why this exists
---------------
Verifying the predicate layer against real memory only needs three things from a
snapshot:

1. ``semantic_map_meta.json``   -> units, raw_data, metadata, space membership
2. ``rx_graph.pkl``             -> the relationship graph
3. ``*_manifest.json``          -> what the frozen retrieval indexes contain

Items 1 and 3 are plain JSON. Item 2 is a pickle whose top level is a dict holding
a ``rustworkx.PyDiGraph`` — and importing rustworkx is exactly what the target
environment may not have.

How the graph is read without rustworkx
---------------------------------------
``pickle.Unpickler.find_class`` is overridden to return a *stub* for any
``rustworkx.*`` class. The stub records the object's ``__setstate__`` payload
instead of constructing the real graph. For ``PyDiGraph`` that payload is::

    {'nodes': [(index, node_payload_dict), ...],
     'edges': [(source_index, target_index, edge_payload_dict), ...],
     'nodes_removed': False}

which is everything needed to walk the graph. This is inspection, not
reimplementation: no traversal semantics are guessed, only the stored state is
read back.

Verified against the shipped conv-26 artifact::

    hierarchical_content  nodes=484  edges=1293   belongs_to_session / aggregated_into
    entity_relation       nodes=680  edges=686    MENTION_OF(410) + 276 typed relations
    episodic_memory       nodes=226  edges=0
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "GraphSnapshot",
    "TowerSnapshot",
    "StubUnpickler",
    "load_tower",
    "load_graph_pickle",
    "make_neighbor_fn",
]


# ---------------------------------------------------------------------------
# stub unpickler
# ---------------------------------------------------------------------------

class _Stub:
    """Absorbs any rustworkx object, keeping only its constructor args and state."""

    _module = "?"
    _qualname = "?"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs
        self._state: Any = None

    def __setstate__(self, state: Any) -> None:
        self._state = state

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        kind = type(self._state).__name__ if self._state is not None else "no-state"
        return f"<stub {self._module}.{self._qualname} state={kind}>"


class StubUnpickler(pickle.Unpickler):
    """Unpickler that replaces ``rustworkx.*`` classes with :class:`_Stub`."""

    def find_class(self, module: str, name: str) -> Any:  # noqa: D102
        if module.startswith("rustworkx"):
            return type(name, (_Stub,), {"_module": module, "_qualname": name})
        return super().find_class(module, name)


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphSnapshot:
    """A recovered ``PyDiGraph``: index -> payload plus the raw edge list."""

    uid_to_index: Mapping[str, int]
    index_to_uid: Mapping[int, str]
    nodes: Mapping[int, Mapping[str, Any]]
    edges: Tuple[Tuple[int, int, Mapping[str, Any]], ...]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def edge_type_histogram(self) -> Dict[str, int]:
        hist: Dict[str, int] = {}
        for _, _, data in self.edges:
            key = str(data.get("type") or "?")
            hist[key] = hist.get(key, 0) + 1
        return hist

    def uid_of(self, index: int) -> Optional[str]:
        return self.index_to_uid.get(int(index))

    def payload_of(self, uid: str) -> Optional[Mapping[str, Any]]:
        idx = self.uid_to_index.get(uid)
        return None if idx is None else self.nodes.get(int(idx))


def load_graph_pickle(path: Path | str) -> GraphSnapshot:
    """Recover a graph snapshot from ``rx_graph.pkl`` without rustworkx."""
    path = Path(path)
    with path.open("rb") as fh:
        data = StubUnpickler(fh).load()

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a dict payload, got {type(data).__name__}")

    graph = data.get("rx_graph")
    if graph is None:
        raise ValueError(f"{path}: no 'rx_graph' key")
    state = getattr(graph, "_state", None)
    if not isinstance(state, dict) or "nodes" not in state or "edges" not in state:
        raise ValueError(
            f"{path}: unexpected PyDiGraph state ({type(state).__name__}); "
            "cannot recover nodes/edges"
        )

    nodes: Dict[int, Mapping[str, Any]] = {}
    for item in state.get("nodes") or []:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            idx, payload = item[0], item[1]
            nodes[int(idx)] = payload if isinstance(payload, Mapping) else {}

    edges: List[Tuple[int, int, Mapping[str, Any]]] = []
    for item in state.get("edges") or []:
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            src, tgt, payload = item[0], item[1], item[2]
            edges.append((int(src), int(tgt), payload if isinstance(payload, Mapping) else {}))

    uid_to_index = {str(k): int(v) for k, v in (data.get("_uid_to_index") or {}).items()}
    index_to_uid = {int(k): str(v) for k, v in (data.get("_index_to_uid") or {}).items()}
    if not index_to_uid and uid_to_index:
        index_to_uid = {v: k for k, v in uid_to_index.items()}

    return GraphSnapshot(
        uid_to_index=uid_to_index,
        index_to_uid=index_to_uid,
        nodes=nodes,
        edges=tuple(edges),
    )


def make_neighbor_fn(
    graph: GraphSnapshot,
    *,
    default_max_per_hop: int = 200,
) -> Callable[[str, Optional[FrozenSet[str]], int, str, Optional[int]], List[str]]:
    """Build a ``ConstraintContext.graph_neighbor_uids``-compatible walker.

    Semantics (must match whatever the runtime adapter implements):

    * ``direction='successors'`` follows edges *out of* the frontier node;
    * ``direction='predecessors'`` follows edges *into* it;
    * ``direction='all'`` follows both;
    * ``rel_types`` filters on the edge payload's ``type`` field;
    * ``hops`` is a breadth-first depth;
    * the seed itself is **not** part of the result (a hop returns *neighbours*);
    * results are uids, sorted, de-duplicated;
    * each hop is capped by ``max_neighbors_per_hop`` when the caller supplies
      one, else by ``default_max_per_hop``.  Truncation is by node index, before
      the node is marked visited, so it is deterministic and matches
      ``structural_neighbor_fn``.
    """

    out_adj: Dict[int, List[Tuple[int, str]]] = {}
    in_adj: Dict[int, List[Tuple[int, str]]] = {}
    for src, tgt, data in graph.edges:
        label = str(data.get("type") or "")
        out_adj.setdefault(src, []).append((tgt, label))
        in_adj.setdefault(tgt, []).append((src, label))

    def neighbor_fn(
        seed_uid: str,
        rel_types: Optional[FrozenSet[str]],
        hops: int,
        direction: str,
        max_neighbors_per_hop: Optional[int] = None,
    ) -> List[str]:
        start = graph.uid_to_index.get(str(seed_uid))
        if start is None:
            return []

        cap = max(0, int(
            default_max_per_hop if max_neighbors_per_hop is None
            else max_neighbors_per_hop
        ))
        frontier: set[int] = {start}
        visited: set[int] = {start}
        collected: List[int] = []

        for _ in range(max(1, int(hops))):
            nxt: set[int] = set()
            for node in frontier:
                pairs: List[Tuple[int, str]] = []
                if direction in ("successors", "all"):
                    pairs.extend(out_adj.get(node, ()))
                if direction in ("predecessors", "all"):
                    pairs.extend(in_adj.get(node, ()))
                for other, label in pairs:
                    if rel_types is not None and label not in rel_types:
                        continue
                    if other in visited:
                        continue
                    nxt.add(other)
            if not nxt:
                break
            # deterministic, size-capped per hop
            ordered = sorted(nxt)
            if cap and len(ordered) > cap:
                ordered = ordered[:cap]
            visited.update(ordered)
            collected.extend(ordered)
            frontier = set(ordered)

        uids = [graph.uid_of(i) for i in collected]
        return sorted({u for u in uids if u})

    return neighbor_fn


# ---------------------------------------------------------------------------
# towers
# ---------------------------------------------------------------------------

@dataclass
class TowerSnapshot:
    """One tower of one sample, fully loaded and offline-inspectable."""

    tower_dir: str
    sample_id: str
    directory: Path
    units: Mapping[str, Mapping[str, Any]]
    spaces: Mapping[str, Mapping[str, Any]]
    graph: Optional[GraphSnapshot]
    sample_metadata: Mapping[str, Any] = field(default_factory=dict)

    # -- convenience -------------------------------------------------------

    @property
    def num_units(self) -> int:
        return len(self.units)

    def space_uids(self, space_name: str) -> List[str]:
        payload = self.spaces.get(space_name) or {}
        return list(payload.get("unit_uids") or [])

    def leaf_spaces(self) -> List[str]:
        """Spaces whose units are disjoint from every other space's units.

        Determined empirically rather than by name: a space is a leaf when no
        other space in this tower is a superset of it.  That keeps the helper
        honest even if a future artifact renames the buckets.
        """
        owners: Dict[str, set[str]] = {
            name: set(payload.get("unit_uids") or []) for name, payload in self.spaces.items()
        }
        leaves: List[str] = []
        for name, uids in owners.items():
            if not uids:
                leaves.append(name)  # empty buckets are harmless
                continue
            if any(other != name and uids < other_uids for other, other_uids in owners.items()):
                continue  # proper subset of another space -> a slice, not a leaf
            leaves.append(name)
        return sorted(leaves)

    def unit_raw(self, uid: str) -> Mapping[str, Any]:
        return (self.units.get(uid) or {}).get("raw_data") or {}

    def unit_meta(self, uid: str) -> Mapping[str, Any]:
        return (self.units.get(uid) or {}).get("metadata") or {}

    def summary(self) -> Dict[str, Any]:
        return {
            "tower_dir": self.tower_dir,
            "sample_id": self.sample_id,
            "units": self.num_units,
            "spaces": len(self.spaces),
            "leaf_spaces": self.leaf_spaces(),
            "graph_nodes": self.graph.num_nodes if self.graph else 0,
            "graph_edges": self.graph.num_edges if self.graph else 0,
            "edge_types": self.graph.edge_type_histogram() if self.graph else {},
        }


def load_tower(snapshot_root: Path | str, tower_dir: str, sample_id: str) -> TowerSnapshot:
    """Load one tower: units, spaces, graph and sample metadata."""
    root = Path(snapshot_root)
    directory = root / tower_dir / sample_id
    if not directory.is_dir():
        raise FileNotFoundError(f"tower directory not found: {directory}")

    map_dir = directory / "semantic_map_data"
    meta_path = map_dir / "semantic_map_meta.json"
    with meta_path.open(encoding="utf-8") as fh:
        meta = json.load(fh)

    units = meta.get("memory_units_meta") or {}
    spaces = meta.get("memory_spaces") or {}

    graph: Optional[GraphSnapshot] = None
    pkl = directory / "rx_graph.pkl"
    if pkl.is_file():
        graph = load_graph_pickle(pkl)

    sample_meta: Dict[str, Any] = {}
    sm = directory / "sample_metadata.json"
    if sm.is_file():
        with sm.open(encoding="utf-8") as fh:
            sample_meta = json.load(fh)

    return TowerSnapshot(
        tower_dir=tower_dir,
        sample_id=sample_id,
        directory=directory,
        units=units,
        spaces=spaces,
        graph=graph,
        sample_metadata=sample_meta,
    )


TOWER_DIRS: Tuple[str, ...] = ("hierarchical_content", "entity_relation", "episodic_memory")


def load_all_towers(snapshot_root: Path | str, sample_id: str) -> Dict[str, TowerSnapshot]:
    """Load every known tower, skipping the ones absent from the snapshot."""
    out: Dict[str, TowerSnapshot] = {}
    for tower_dir in TOWER_DIRS:
        try:
            out[tower_dir] = load_tower(snapshot_root, tower_dir, sample_id)
        except FileNotFoundError:
            continue
    if not out:
        raise SystemExit(f"no tower directories found under {snapshot_root}")
    return out
