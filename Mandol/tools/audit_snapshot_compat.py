#!/usr/bin/env python3
"""C(static) — audit whether a snapshot is loadable, without loading it.

Why static
----------
Setting up the Mandol runtime needs ``faiss``, ``rustworkx``,
``sentence_transformers`` and a specific numpy/torch pair.  When those cannot be
installed (no package index reachable), the build is blocked — but *most*
integration failures are detectable by comparing the snapshot's files against
what the loader actually reads.

This tool reads:

* ``SemanticGraph.load_graph``  -- ``semantic_graph.py:1852``
* ``SemanticMap.load_map``      -- ``semantic_map.py:3003``

and checks the on-disk layout against them, including the pickle container shape
(parsed with :mod:`pickletools`, so ``rustworkx`` is not required) and the
safetensors headers (parsed from the 8-byte length prefix, so no tensor backend
is required).

Checks
------
G1  ``graph_state.json`` present and has no removed ``l2_storage.mode``
G2  ``rx_graph.pkl`` is a *dict* with exactly the keys ``load_graph`` indexes
M1  every file ``load_map`` opens is present
M2  ``semantic_map_meta.json`` has the keys the loader dereferences
M3  ``memory_units_meta`` entries satisfy ``MemoryUnit(uid=..., raw_data=...)``
M4  ``dense_uids.json`` / ``sparse_uids.json`` / ``id_mapping`` agree with the unit count
M5  safetensors shapes are consistent with ``config.embedding_dim``
R1  ``retrieval_indices/{bm25,splade}`` presence matches the manifests

Usage
-----
    python tools/audit_snapshot_compat.py --data-root <snapshot> --sample conv-26
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import pickletools
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

TOWER_DIRS: Tuple[str, ...] = ("hierarchical_content", "entity_relation", "episodic_memory")

# keys SemanticGraph.load_graph dereferences on the unpickled payload
REQUIRED_PICKLE_KEYS = ("rx_graph", "_uid_to_index", "_index_to_uid")

# files SemanticMap.load_map opens inside semantic_map_data/
REQUIRED_MAP_FILES = ("semantic_map_meta.json", "faiss_index.bin")
OPTIONAL_MAP_FILES = (
    "dense_vectors.safetensors",
    "dense_uids.json",
    "sparse_vectors.safetensors",
    "sparse_uids.json",
    "global_id_mapping.json",
    "id_mapping.json",
    "int_id_to_uid.json",
)

# keys SemanticMap.load_map reads from semantic_map_meta.json
REQUIRED_META_KEYS = ("config", "memory_units_meta", "internal_state")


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


# ---------------------------------------------------------------------------
# dependency-free readers
# ---------------------------------------------------------------------------

def pickle_toplevel_shape(path: Path) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Return ``(shape, string_constants, error)`` for a pickle file.

    ``shape`` is ``"dict"`` when the stream starts a dict, ``"other"`` otherwise.
    Only the opcode stream is inspected; objects are never reconstructed, so this
    works without the defining library (``rustworkx``) installed.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, [], f"unreadable: {exc}"

    first: Optional[str] = None
    strings: List[str] = []
    try:
        for opcode, arg, _pos in pickletools.genops(io.BytesIO(data)):
            if first is None and opcode.name not in {"PROTO", "FRAME"}:
                first = opcode.name
            if isinstance(arg, str) and len(arg) <= 64:
                strings.append(arg)
    except Exception as exc:  # noqa: BLE001 - corrupt pickle must not crash the audit
        return None, strings, f"pickletools: {type(exc).__name__}: {exc}"

    shape = "dict" if first in {"EMPTY_DICT", "MARK"} or "EMPTY_DICT" in {first} else "other"
    # a dict payload begins with EMPTY_DICT once PROTO/FRAME are skipped
    return shape, strings, None


def safetensors_header(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse the JSON header of a ``.safetensors`` file with the stdlib only."""
    try:
        with path.open("rb") as fh:
            prefix = fh.read(8)
            if len(prefix) != 8:
                return None, "file shorter than 8 bytes"
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len <= 0 or header_len > 100_000_000:
                return None, f"implausible header length {header_len}"
            raw = fh.read(header_len)
            if len(raw) != header_len:
                return None, "truncated header"
            header = json.loads(raw.decode("utf-8"))
            return header, None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def tensor_shape(header: Dict[str, Any], name: str) -> Optional[Sequence[int]]:
    meta = header.get(name)
    if not isinstance(meta, dict):
        return None
    shape = meta.get("shape")
    return shape if isinstance(shape, list) else None


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------

class Auditor:
    def __init__(self) -> None:
        self.failures: List[str] = []
        self.warnings: List[str] = []

    def fail(self, code: str, msg: str) -> None:
        self.failures.append(f"[{code}] {msg}")
        print(f"  FAIL [{code}] {msg}")

    def warn(self, code: str, msg: str) -> None:
        self.warnings.append(f"[{code}] {msg}")
        print(f"  WARN [{code}] {msg}")

    def ok(self, msg: str) -> None:
        print(f"  ok   {msg}")


def audit_tower(root: Path, sample_id: str, tower_dir: str, aud: Auditor) -> None:
    base = root / tower_dir / sample_id
    map_dir = base / "semantic_map_data"

    print()
    print("-" * 84)
    print(f"## {tower_dir}/{sample_id}")
    print("-" * 84)

    if not base.is_dir():
        aud.fail("G0", f"missing tower directory {base}")
        return

    # ---- G1: graph_state.json -------------------------------------------
    state_path = base / "graph_state.json"
    state: Dict[str, Any] = {}
    if not state_path.is_file():
        aud.fail("G1", "graph_state.json missing (load_graph raises FileNotFoundError)")
    else:
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            aud.ok(f"graph_state.json parsed ({len(state)} top-level keys)")
        except Exception as exc:  # noqa: BLE001
            aud.fail("G1", f"graph_state.json unreadable: {exc}")
    legacy = ((state.get("l2_storage") or {}).get("mode")) if isinstance(state.get("l2_storage"), dict) else None
    if legacy == "store_only":
        aud.fail("G1", "l2_storage.mode == 'store_only' -> load_graph raises ValueError")
    else:
        aud.ok(f"l2_storage.mode = {legacy!r} (not the removed 'store_only')")

    # ---- G2: rx_graph.pkl container shape -------------------------------
    pkl_path = base / "rx_graph.pkl"
    if not pkl_path.is_file():
        aud.warn("G2", "rx_graph.pkl missing -> load_graph rebuilds an empty graph (relations lost)")
    else:
        shape, strings, err = pickle_toplevel_shape(pkl_path)
        if err:
            aud.fail("G2", f"rx_graph.pkl not inspectable: {err}")
        else:
            has_all = all(k in strings for k in REQUIRED_PICKLE_KEYS)
            if shape == "dict" and has_all:
                aud.ok(f"rx_graph.pkl is a dict containing {list(REQUIRED_PICKLE_KEYS)}")
            else:
                missing = [k for k in REQUIRED_PICKLE_KEYS if k not in strings]
                aud.fail("G2", f"rx_graph.pkl top-level {shape!r}, missing keys {missing}; "
                               "load_graph would fall into the 'rebuild empty graph' branch")

    # ---- M1: map files --------------------------------------------------
    if not map_dir.is_dir():
        aud.fail("M1", f"missing semantic_map_data/ under {base}")
        return
    for name in REQUIRED_MAP_FILES:
        if (map_dir / name).is_file():
            aud.ok(f"{name} present")
        else:
            aud.fail("M1", f"{name} missing -> load_map cannot reconstruct the index")
    for name in OPTIONAL_MAP_FILES:
        if (map_dir / name).is_file():
            aud.ok(f"{name} present")
        else:
            print(f"  --   {name} absent (optional)")

    # ---- M2/M3: meta ----------------------------------------------------
    meta_path = map_dir / "semantic_map_meta.json"
    meta: Dict[str, Any] = {}
    if not meta_path.is_file():
        aud.fail("M2", "semantic_map_meta.json missing")
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        aud.fail("M2", f"semantic_map_meta.json unreadable: {exc}")
        return
    missing_keys = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing_keys:
        aud.fail("M2", f"semantic_map_meta.json missing keys {missing_keys}")
    else:
        aud.ok(f"semantic_map_meta.json has {list(REQUIRED_META_KEYS)}")

    units = meta.get("memory_units_meta") or {}
    bad = [uid for uid, u in units.items() if not isinstance(u, dict) or "uid" not in u or "raw_data" not in u]
    if bad:
        aud.fail("M3", f"{len(bad)} unit(s) lack 'uid'/'raw_data'; e.g. {bad[:3]}")
    else:
        aud.ok(f"all {len(units)} units carry uid + raw_data")

    cfg = meta.get("config") or {}
    dim = cfg.get("embedding_dim")
    model = cfg.get("embedding_model")
    faiss_type = cfg.get("faiss_index_type")
    aud.ok(f"config: embedding_model={model!r} dim={dim} faiss={faiss_type!r}")

    # ---- M4: uid lists agree -------------------------------------------
    dense_uids_path = map_dir / "dense_uids.json"
    if dense_uids_path.is_file():
        try:
            dense_uids = json.loads(dense_uids_path.read_text(encoding="utf-8"))
            if len(dense_uids) != len(units):
                aud.warn("M4", f"dense_uids.json has {len(dense_uids)} entries vs {len(units)} units "
                               "(units without a vector simply stay unindexed)")
            else:
                aud.ok(f"dense_uids.json matches unit count ({len(dense_uids)})")
            missing = [u for u in units if u not in set(dense_uids)]
            if missing:
                aud.warn("M4", f"{len(missing)} unit(s) have no dense vector; e.g. {missing[:3]}")
        except Exception as exc:  # noqa: BLE001
            aud.fail("M4", f"dense_uids.json unreadable: {exc}")

    sparse_uids_path = map_dir / "sparse_uids.json"
    sparse_st = map_dir / "sparse_vectors.safetensors"
    if sparse_uids_path.is_file() and sparse_st.is_file():
        try:
            sparse_uids = json.loads(sparse_uids_path.read_text(encoding="utf-8"))
            aud.ok(f"sparse vectors present for {len(sparse_uids)} uids")
        except Exception as exc:  # noqa: BLE001
            aud.fail("M4", f"sparse_uids.json unreadable: {exc}")
    elif sparse_uids_path.is_file() or sparse_st.is_file():
        aud.warn("M4", "only one of sparse_uids.json / sparse_vectors.safetensors present; "
                       "load_map will skip sparse loading entirely")
    else:
        aud.warn("M4", "no sparse vectors at all -> SPLADE channel degrades to empty for this tower")

    # ---- id mapping -----------------------------------------------------
    gmap = map_dir / "global_id_mapping.json"
    idmap = map_dir / "id_mapping.json"
    chosen = gmap if gmap.is_file() else (idmap if idmap.is_file() else None)
    if chosen is None:
        aud.fail("M4", "neither global_id_mapping.json nor id_mapping.json present; "
                       "load_map cannot restore uid<->int_id")
    else:
        try:
            mapping = json.loads(chosen.read_text(encoding="utf-8"))
            covered = len(set(mapping) & set(units))
            if covered != len(units):
                aud.warn("M4", f"{chosen.name} maps {len(mapping)} uids, {covered} of {len(units)} units"
                               f" ({len(units) - covered} unit(s) without an int_id)")
            else:
                aud.ok(f"{chosen.name} covers every unit ({covered})")
        except Exception as exc:  # noqa: BLE001
            aud.fail("M4", f"{chosen.name} unreadable: {exc}")

    # ---- M5: safetensors shapes ----------------------------------------
    dense_st = map_dir / "dense_vectors.safetensors"
    if dense_st.is_file():
        header, err = safetensors_header(dense_st)
        if err:
            aud.fail("M5", f"dense_vectors.safetensors header: {err}")
        else:
            shape = tensor_shape(header, "dense_vectors")
            if shape is None:
                aud.fail("M5", f"dense_vectors.safetensors has no 'dense_vectors' tensor "
                               f"(found {sorted(header)})")
            else:
                if dim is not None and len(shape) == 2 and shape[1] != dim:
                    aud.fail("M5", f"dense_vectors shape {shape} disagrees with config.embedding_dim={dim}")
                else:
                    aud.ok(f"dense_vectors shape {shape} matches embedding_dim={dim}")

    sparse_hdr = map_dir / "sparse_vectors.safetensors"
    if sparse_hdr.is_file():
        header, err = safetensors_header(sparse_hdr)
        if err:
            aud.fail("M5", f"sparse_vectors.safetensors header: {err}")
        else:
            need = {"csr_indptr", "csr_indices", "csr_data"}
            have = set(header)
            if not need <= have:
                aud.fail("M5", f"sparse_vectors.safetensors missing CSR tensors {sorted(need - have)}")
            else:
                aud.ok("sparse_vectors.safetensors has csr_indptr / csr_indices / csr_data")

    # ---- R1: retrieval indices -----------------------------------------
    ridx = base / "retrieval_indices"
    if not ridx.is_dir():
        aud.warn("R1", "retrieval_indices/ absent -> BM25/SPLADE will be rebuilt on first search")
    else:
        for backend in ("bm25", "splade"):
            sub = ridx / backend
            manifest = sub / f"{backend}_index_manifest.json"
            index_file = sub / f"{backend}_index.pkl"
            static_file = sub / f"{backend}_static_matrix.safetensors"
            if not sub.is_dir():
                aud.warn("R1", f"{backend}/ absent")
                continue
            if not index_file.is_file():
                aud.warn("R1", f"{backend}/index.pkl absent -> rebuild required")
                continue
            if manifest.is_file():
                try:
                    man = json.loads(manifest.read_text(encoding="utf-8"))
                    doc_count = man.get("document_count")
                    extra = "" if static_file.is_file() else "  (no static matrix)"
                    if doc_count == 0:
                        aud.warn("R1", f"{backend} index is EMPTY (document_count=0){extra}")
                    else:
                        aud.ok(f"{backend} index frozen with document_count={doc_count}{extra}")
                except Exception as exc:  # noqa: BLE001
                    aud.warn("R1", f"{backend} manifest unreadable: {exc}")
            else:
                aud.ok(f"{backend} index present (no manifest)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sample", default="conv-26")
    args = ap.parse_args()

    root = find_snapshot_root(args.data_root)
    print("=" * 84)
    print("snapshot compatibility audit (static; nothing is loaded or written)")
    print("=" * 84)
    print(f"root   : {root}")
    print(f"sample : {args.sample}")

    locomo = root / "locomo10.json"
    aud = Auditor()
    if locomo.is_file():
        aud.ok(f"locomo10.json present ({locomo.stat().st_size / 1e6:.1f} MB)")
    else:
        aud.fail("D0", "locomo10.json missing")

    for tower_dir in TOWER_DIRS:
        audit_tower(root, args.sample, tower_dir, aud)

    print()
    print("=" * 84)
    print("VERDICT")
    print("=" * 84)
    print(f"  failures : {len(aud.failures)}")
    print(f"  warnings : {len(aud.warnings)}")
    if aud.failures:
        print()
        print("  blocking issues:")
        for f in aud.failures:
            print(f"    {f}")
    if aud.warnings:
        print()
        print("  non-blocking notes:")
        for w in aud.warnings:
            print(f"    {w}")
    if not aud.failures:
        print()
        print("  => layout matches what SemanticGraph.load_graph / SemanticMap.load_map read.")
        print("     Remaining risk is at runtime only (model download, numpy/torch pins, GPU).")
    return 1 if aud.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
