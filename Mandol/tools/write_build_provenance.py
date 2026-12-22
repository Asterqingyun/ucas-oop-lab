#!/usr/bin/env python3
"""Write a build-provenance manifest next to a freshly built snapshot.

Why: ``semantic_map_meta.json`` records the *embedding* model but not **which
LLM** produced the L0/L1/L2 text.  The conv-26 snapshot shipped with the
benchmark was built with ``qwen-3.5-plus-thinking``; the confirmation sessions
had to be built on this machine with the one provider that was reachable
(``deepseek-v4-flash`` for L0, ``deepseek-v4-pro`` for L1/L2).  A cross-session
comparison that does not state that is comparing through an unrecorded variable,
so the manifest is written into the artifact itself rather than only in a report.

It never touches conv-26 (no manifest is invented for a snapshot we did not build).

Usage::

    python tools/write_build_provenance.py --sample conv-30 --l0-model deepseek-v4-flash \
        --l1-model deepseek-v4-pro --l2-model deepseek-v4-pro
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_constraint_queries import find_snapshot_root  # noqa: E402

DATA = REPO_ROOT / "data"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dropped_turns(root: Path, sample: str, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Turns present in the raw conversation but absent from the L0 layer."""
    data = json.loads((root / "locomo10.json").read_text(encoding="utf-8"))
    item = next((s for s in data if s.get("sample_id") == sample), None) or {}
    l0_uids: List[str] = []
    for name, payload in (meta.get("memory_spaces") or {}).items():
        if str(name).startswith("L0_"):
            l0_uids.extend(payload.get("unit_uids") or [])
    units = meta.get("memory_units_meta") or {}
    present = {str((units.get(u, {}).get("raw_data") or {}).get("dialogue_id"))
               for u in l0_uids}
    out: List[Dict[str, Any]] = []
    for key, value in (item.get("conversation") or {}).items():
        if not (key.startswith("session_") and isinstance(value, list)):
            continue
        for turn in value:
            did = turn.get("dia_id")
            if did and str(did) not in present:
                text = str(turn.get("text") or "")
                out.append({"dia_id": did, "speaker": turn.get("speaker"),
                            "chars": len(text), "text": text[:60]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--l0-model", required=True)
    parser.add_argument("--l1-model", required=True)
    parser.add_argument("--l2-model", required=True)
    parser.add_argument("--splade", action="store_true",
                        help="set when the sparse index was built (needs naver/splade-v3)")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    sample = args.sample

    root = find_snapshot_root(args.data_root)
    snap = root / "hierarchical_content" / sample
    meta_path = snap / "semantic_map_data" / "semantic_map_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"no snapshot at {snap}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    spaces = meta.get("memory_spaces") or {}
    counts = {name: len((payload or {}).get("unit_uids") or [])
              for name, payload in spaces.items() if isinstance(payload, dict)}
    dropped = dropped_turns(root, sample, meta)

    inventory = DATA / f"sample-speakers-{sample.replace('-', '')}.json"
    conditions = DATA / f"qa_conditions_{sample.replace('-', '')}.jsonl"

    manifest: Dict[str, Any] = {
        "manifest_version": "build-provenance-v1",
        "sample_id": sample,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "built_by": "this work (not the shipped benchmark artifact)",
        "llm": {
            "l0_context_generation": args.l0_model,
            "l1_session_extraction": args.l1_model,
            "l2_aggregation": args.l2_model,
            "note": ("conv-26's shipped snapshot was built with qwen-3.5-plus-thinking; "
                     "these sessions used the only provider reachable from this machine"),
        },
        "builder_flags": {
            "enable_relations": False,
            "enable_entities": False,
            "splade_index_built": bool(args.splade),
            "temp_embedding_model": "Qwen/Qwen3-Embedding-0.6B",
            "embedding_model": (meta.get("config") or {}).get("embedding_model"),
        },
        "unit_counts": counts,
        "total_units": sum(counts.values()),
        "turns_in_raw_conversation": sum(
            len(v) for k, v in (
                (next((s for s in json.loads(
                    (root / "locomo10.json").read_text(encoding="utf-8"))
                    if s.get("sample_id") == sample), {}) or {}
                 ).get("conversation") or {}).items()
            if k.startswith("session_") and isinstance(v, list)),
        "turns_without_l0_unit": dropped,
        "frozen_inputs": {
            "speaker_inventory": {"file": inventory.name, "sha256": sha256(inventory)}
            if inventory.is_file() else None,
            "qa_conditions": {"file": conditions.name, "sha256": sha256(conditions)}
            if conditions.is_file() else None,
        },
        "note": args.note,
    }
    out = snap / "build_provenance.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")
    print(f"  units: {manifest['total_units']}  L0: {counts.get('L0_Observation')}")
    print(f"  turns without an L0 unit: {len(dropped)}")
    for d in dropped:
        print(f"    {d['dia_id']} {d['speaker']} ({d['chars']} chars) {d['text']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
