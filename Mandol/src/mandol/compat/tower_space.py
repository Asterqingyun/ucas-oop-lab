"""Map arbitrary memory-space names onto a logical ``(tower, layer)`` position.

Why this module exists
----------------------
``main`` speaks one vocabulary::

    hierarchical_memory:L0_Observation / :L1_Summary / :L2_Insight
    entity_relation, entity_relation:entities / :mentions / :relations
    episodic_memory

The frozen ``paper-repro`` artifact (and therefore the graph snapshots shipped
with the paper data) speaks a different one::

    L0_Observation, L1_SessionFacts,
    L2_Timeline, L2_ActivityLedger, L2_EntityProfile,
    L2_SocialGraph, L2_NegativeConstraint
    conversation_conv-26, conv-26_session_9, conv-26_type_person,
    conv-26_qa_when_optimized, conv-26_timeline_all,
    conv-26_relations_high_confidence
    episodic_conv-26

So ``TowerSpace.HIERARCHICAL_L1.value`` (``"hierarchical_memory:L1_Summary"``)
returns nothing on an artifact graph.  Rather than editing the enum or
rewriting the artifact, callers ask this module:

    m = TowerSpaceMap.from_semantic_map_meta(meta)
    m.retrieval_spaces(TowerKind.HIERARCHICAL, MemoryLayer.L1)
    # -> ["L1_SessionFacts"]

Two concepts matter and are kept separate
-----------------------------------------
``tower``
    The three retrieval towers of the paper: hierarchical / entity-relation /
    episodic.

``role``
    * :attr:`SpaceRole.LEAF` -- a space that *owns* its units.  Retrieval must
      address leaves, otherwise units are counted twice.
    * :attr:`SpaceRole.VIEW` -- a parent/aggregate name for the same units.
    * :attr:`SpaceRole.SLICE` -- a *proper subset* of an existing leaf, keyed by
      session / entity type / question word / timeline / relation confidence.

The artifact's entity-relation graph is a single leaf
(``conversation_conv-26``, 680 units) plus 65 slices over it
(``conv-26_type_person`` = 89 件, ``conv-26_qa_what_optimized`` = 260 件, ...).
Summing slices would double count; addressing the leaf does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


class TowerKind(str, Enum):
    """The three retrieval towers of the Mandol paper."""

    HIERARCHICAL = "hierarchical"
    ENTITY_RELATION = "entity_relation"
    EPISODIC = "episodic"


class MemoryLayer(str, Enum):
    """Hierarchical-tower abstraction level. Only meaningful for the L0/L1/L2 tower."""

    L0 = "L0"
    L1 = "L1"
    L2 = "L2"


class SpaceRole(str, Enum):
    """How a space relates to the units stored in it."""

    LEAF = "leaf"
    VIEW = "view"
    SLICE = "slice"


@dataclass(frozen=True)
class SpaceResolution:
    """Result of translating one canonical name into something addressable.

    ``spaces`` are the concrete space names to hand to a retrieval backend;
    ``attributes`` are predicate pairs that must **additionally** be applied to
    the returned units, because the artifact does not split them into separate
    spaces.  ``reason`` explains the outcome (useful in logs and in the report).
    """

    canonical: str
    spaces: Tuple[str, ...] = ()
    attributes: Mapping[str, str] = field(default_factory=dict)
    reason: str = ""

    @property
    def resolved(self) -> bool:
        return bool(self.spaces)

    def as_dict(self) -> Dict[str, object]:
        return {
            "canonical": self.canonical,
            "spaces": list(self.spaces),
            "attributes": dict(self.attributes),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpaceDescriptor:
    """Logical position of one concrete memory-space name."""

    name: str
    tower: TowerKind
    layer: Optional[MemoryLayer] = None
    role: SpaceRole = SpaceRole.LEAF
    slice_kind: Optional[str] = None
    slice_value: Optional[str] = None
    unit_count: int = 0

    @property
    def qualified(self) -> str:
        """Human-readable ``tower[/layer]`` label used in logs and reports."""
        return self.tower.value if self.layer is None else f"{self.tower.value}/{self.layer.value}"

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "tower": self.tower.value,
            "layer": self.layer.value if self.layer else None,
            "role": self.role.value,
            "slice_kind": self.slice_kind,
            "slice_value": self.slice_value,
            "unit_count": self.unit_count,
        }


# ---------------------------------------------------------------------------
# Canonical (main-branch) names -> logical position
# ---------------------------------------------------------------------------

_CANONICAL: Mapping[str, Tuple[TowerKind, Optional[MemoryLayer], SpaceRole]] = {
    # hierarchical tower
    "hierarchical_memory": (TowerKind.HIERARCHICAL, None, SpaceRole.VIEW),
    "hierarchical_memory:L0_Observation": (TowerKind.HIERARCHICAL, MemoryLayer.L0, SpaceRole.LEAF),
    "hierarchical_memory:L1_Summary": (TowerKind.HIERARCHICAL, MemoryLayer.L1, SpaceRole.LEAF),
    "hierarchical_memory:L2_Insight": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
    # entity-relation tower
    "entity_relation": (TowerKind.ENTITY_RELATION, None, SpaceRole.VIEW),
    "entity_relation:entities": (TowerKind.ENTITY_RELATION, None, SpaceRole.LEAF),
    "entity_relation:mentions": (TowerKind.ENTITY_RELATION, None, SpaceRole.LEAF),
    "entity_relation:relations": (TowerKind.ENTITY_RELATION, None, SpaceRole.LEAF),
    # episodic tower
    "episodic_memory": (TowerKind.EPISODIC, None, SpaceRole.LEAF),
}


# Canonical sub-space names that the artifact does NOT split into their own
# space.  In an artifact graph the whole entity-relation tower is one leaf
# (``conversation_conv-26``) and the distinction is carried by a raw_data field
# (``node_type``: ``entity_hub`` 270 件 / ``evidence_mention`` 410 件).
# Relations are graph *edges* (686 of them), never memory units, so
# ``entity_relation:relations`` legitimately resolves to nothing.
_CANONICAL_SUBUNIT: Mapping[str, Mapping[str, str]] = {
    "entity_relation:entities": {"node_type": "entity_hub"},
    "entity_relation:mentions": {"node_type": "evidence_mention"},
    "entity_relation:relations": {},
}


# ---------------------------------------------------------------------------
# Legacy / artifact names -> logical position
#
# Exact hits win over pattern hits, so unusual names can always be pinned.
# ---------------------------------------------------------------------------

_LEGACY_EXACT: Mapping[str, Tuple[TowerKind, Optional[MemoryLayer], SpaceRole]] = {
    # Names known to exist in the shipped conv-26 artifact. Listing them
    # explicitly documents the observed vocabulary; the patterns below make the
    # module tolerate additional L2 buckets without code changes.
    "L0_Observation": (TowerKind.HIERARCHICAL, MemoryLayer.L0, SpaceRole.LEAF),
    "L1_SessionFacts": (TowerKind.HIERARCHICAL, MemoryLayer.L1, SpaceRole.LEAF),
    "L2_Timeline": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
    "L2_ActivityLedger": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
    "L2_EntityProfile": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
    "L2_SocialGraph": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
    "L2_NegativeConstraint": (TowerKind.HIERARCHICAL, MemoryLayer.L2, SpaceRole.LEAF),
}


@dataclass(frozen=True)
class _PatternRule:
    pattern: re.Pattern[str]
    tower: TowerKind
    role: SpaceRole
    layer: Optional[MemoryLayer] = None
    # group name whose value becomes slice_value
    value_group: Optional[str] = None
    slice_kind: Optional[str] = None


_PATTERN_RULES: Tuple[_PatternRule, ...] = (
    # --- hierarchical: L<digit>_<bucket> ---
    _PatternRule(re.compile(r"^L0_(?P<v>.+)$"), TowerKind.HIERARCHICAL, SpaceRole.LEAF,
                 layer=MemoryLayer.L0, value_group="v", slice_kind="bucket"),
    _PatternRule(re.compile(r"^L1_(?P<v>.+)$"), TowerKind.HIERARCHICAL, SpaceRole.LEAF,
                 layer=MemoryLayer.L1, value_group="v", slice_kind="bucket"),
    _PatternRule(re.compile(r"^L2_(?P<v>.+)$"), TowerKind.HIERARCHICAL, SpaceRole.LEAF,
                 layer=MemoryLayer.L2, value_group="v", slice_kind="bucket"),
    # --- episodic: episodic_<conversation> ---
    _PatternRule(re.compile(r"^episodic_(?P<v>.+)$"), TowerKind.EPISODIC, SpaceRole.LEAF,
                 value_group="v", slice_kind="conversation"),
    # --- entity relation: one leaf covering the whole tower ---
    _PatternRule(re.compile(r"^conversation_(?P<v>.+)$"), TowerKind.ENTITY_RELATION, SpaceRole.LEAF,
                 value_group="v", slice_kind="conversation"),
    # --- entity relation slices (order matters: more specific first) ---
    _PatternRule(re.compile(r"^conv-(?P<c>\d+)_timeline_(?P<v>.+)$"),
                 TowerKind.ENTITY_RELATION, SpaceRole.SLICE, value_group="v", slice_kind="timeline"),
    _PatternRule(re.compile(r"^conv-(?P<c>\d+)_relations_(?P<v>.+)$"),
                 TowerKind.ENTITY_RELATION, SpaceRole.SLICE, value_group="v", slice_kind="relation"),
    _PatternRule(re.compile(r"^conv-(?P<c>\d+)_type_(?P<v>.+)$"),
                 TowerKind.ENTITY_RELATION, SpaceRole.SLICE, value_group="v", slice_kind="entity_type"),
    _PatternRule(re.compile(r"^conv-(?P<c>\d+)_qa_(?P<v>.+?)(?:_optimized)?$"),
                 TowerKind.ENTITY_RELATION, SpaceRole.SLICE, value_group="v", slice_kind="qa_word"),
    _PatternRule(re.compile(r"^conv-(?P<c>\d+)_session_(?P<v>\d+)$"),
                 TowerKind.ENTITY_RELATION, SpaceRole.SLICE, value_group="v", slice_kind="session"),
)


def classify_space(name: str, unit_count: int = 0) -> Optional[SpaceDescriptor]:
    """Return the logical position of ``name``, or ``None`` if unrecognised.

    Canonical (``main``) names are accepted as well as legacy artifact names, so
    a caller can use this on either kind of graph.
    """
    if not isinstance(name, str) or not name:
        return None

    hit = _CANONICAL.get(name)
    if hit is None:
        hit = _LEGACY_EXACT.get(name)
    if hit is not None:
        tower, layer, role = hit
        return SpaceDescriptor(name=name, tower=tower, layer=layer, role=role, unit_count=unit_count)

    for rule in _PATTERN_RULES:
        m = rule.pattern.match(name)
        if m is None:
            continue
        value = m.group(rule.value_group) if rule.value_group else None
        return SpaceDescriptor(
            name=name,
            tower=rule.tower,
            layer=rule.layer,
            role=rule.role,
            slice_kind=rule.slice_kind,
            slice_value=value,
            unit_count=unit_count,
        )
    return None


def tower_kind_of(name: str) -> Optional[TowerKind]:
    """Convenience wrapper: tower of ``name`` (``None`` when unrecognised)."""
    d = classify_space(name)
    return d.tower if d else None


class TowerSpaceMap:
    """A read-only view over the space names present in one loaded graph.

    Typical use::

        meta = json.load(open(".../semantic_map_meta.json"))
        m = TowerSpaceMap.from_semantic_map_meta(meta)

        m.retrieval_spaces(TowerKind.HIERARCHICAL)            # 全部叶子
        m.retrieval_spaces(TowerKind.HIERARCHICAL, MemoryLayer.L1)
        m.resolve("hierarchical_memory:L1_Summary")            # 规范名 -> 实际空间
        m.unclassified()                                       # 未识别（应为空）
    """

    def __init__(self, spaces: Mapping[str, int] | Iterable[str]):
        if isinstance(spaces, Mapping):
            items: List[Tuple[str, int]] = [(str(k), int(v)) for k, v in spaces.items()]
        else:
            items = [(str(name), 0) for name in spaces]

        self._descriptors: Dict[str, SpaceDescriptor] = {}
        self._unknown: List[str] = []
        for name, count in items:
            d = classify_space(name, unit_count=count)
            if d is None:
                self._unknown.append(name)
            else:
                self._descriptors[name] = d

    # -- construction -------------------------------------------------------

    @classmethod
    def from_semantic_map_meta(cls, meta: Mapping[str, object]) -> "TowerSpaceMap":
        """Build from a ``semantic_map_meta.json`` payload.

        Only ``memory_spaces`` is required; ``unit_uids`` gives the unit count.
        """
        raw = meta.get("memory_spaces") or {}
        if not isinstance(raw, Mapping):
            raise TypeError("semantic_map_meta['memory_spaces'] must be a mapping")
        counts: Dict[str, int] = {}
        for name, payload in raw.items():
            if isinstance(payload, Mapping):
                uids = payload.get("unit_uids")
                counts[str(name)] = len(uids) if isinstance(uids, Sequence) else 0
            else:
                counts[str(name)] = 0
        return cls(counts)

    @classmethod
    def from_semantic_map(cls, semantic_map: object) -> "TowerSpaceMap":
        """Build from a live ``SemanticMap`` (needs ``memory_spaces`` dict)."""
        spaces = getattr(semantic_map, "memory_spaces", None)
        if not isinstance(spaces, Mapping):
            raise TypeError("object does not expose a memory_spaces mapping")
        counts: Dict[str, int] = {}
        for name, space in spaces.items():
            try:
                counts[str(name)] = len(space.get_unit_uids())
            except Exception:
                counts[str(name)] = 0
        return cls(counts)

    # -- inspection ---------------------------------------------------------

    def names(self) -> List[str]:
        return list(self._descriptors)

    def descriptors(self) -> List[SpaceDescriptor]:
        return list(self._descriptors.values())

    def unclassified(self) -> List[str]:
        """Space names the mapper could not place. Should be empty."""
        return list(self._unknown)

    def describe(self, name: str) -> Optional[SpaceDescriptor]:
        return self._descriptors.get(name)

    def tower_of(self, name: str) -> Optional[TowerKind]:
        d = self._descriptors.get(name)
        return d.tower if d else None

    def layer_of(self, name: str) -> Optional[MemoryLayer]:
        d = self._descriptors.get(name)
        return d.layer if d else None

    def by_tower(self, tower: TowerKind) -> List[SpaceDescriptor]:
        return [d for d in self._descriptors.values() if d.tower is tower]

    def by_role(self, tower: TowerKind, role: SpaceRole) -> List[SpaceDescriptor]:
        return [d for d in self._descriptors.values() if d.tower is tower and d.role is role]

    def slices(self, tower: TowerKind, kind: Optional[str] = None) -> Dict[str, SpaceDescriptor]:
        """Slices of ``tower`` keyed by ``slice_value`` (optionally filtered by kind)."""
        out: Dict[str, SpaceDescriptor] = {}
        for d in self.by_role(tower, SpaceRole.SLICE):
            if kind is not None and d.slice_kind != kind:
                continue
            if d.slice_value is not None:
                out[str(d.slice_value)] = d
        return out

    # -- retrieval-facing ---------------------------------------------------

    def leaf_spaces(
        self,
        tower: TowerKind,
        layer: Optional[MemoryLayer] = None,
    ) -> List[str]:
        """Leaf space names of ``tower`` (optionally restricted to one layer).

        Leaves own their units, so they are the only spaces safe to hand to a
        retrieval backend: addressing a slice or a view instead would either
        narrow the result or double count.
        """
        names = [
            d.name
            for d in self._descriptors.values()
            if d.tower is tower and d.role is SpaceRole.LEAF and (layer is None or d.layer is layer)
        ]
        return sorted(names)

    def retrieval_spaces(
        self,
        tower: TowerKind,
        layer: Optional[MemoryLayer] = None,
    ) -> List[str]:
        """Alias of :meth:`leaf_spaces` intended for retrieval call sites."""
        return self.leaf_spaces(tower, layer)

    def resolve(self, canonical_name: str) -> List[str]:
        """Translate a ``main``-branch space name into concrete spaces in *this* map.

        Returns an empty list when the canonical name is unknown **or** when this
        map has no corresponding leaf (e.g. asking for ``entity_relation:relations``
        on a graph whose relations are edges, not units).
        """
        return list(self.resolve_detail(canonical_name).spaces)

    def resolve_detail(self, canonical_name: str) -> SpaceResolution:
        """Like :meth:`resolve`, but also surfaces attribute predicates.

        Artifact graphs collapse several canonical sub-spaces onto one leaf, so a
        bare space name is not always enough.  ``entity_relation:entities`` and
        ``entity_relation:mentions`` both live inside the single entity leaf and
        are told apart by ``raw_data['node_type']``; the returned resolution says
        so instead of silently returning all 680 units.
        """
        position = _CANONICAL.get(canonical_name)
        if position is None:
            return SpaceResolution(canonical_name, reason="unknown canonical name")

        tower, layer, _role = position
        spaces = tuple(self.leaf_spaces(tower, layer))
        if not spaces:
            return SpaceResolution(
                canonical_name,
                reason=f"no leaf space found for {tower.value}"
                + (f"/{layer.value}" if layer else ""),
            )

        if canonical_name == "entity_relation:relations":
            return SpaceResolution(
                canonical_name,
                spaces=(),
                reason="relations are stored as graph edges, not memory units",
            )

        attrs = _CANONICAL_SUBUNIT.get(canonical_name)
        if attrs:
            return SpaceResolution(
                canonical_name,
                spaces=spaces,
                attributes=dict(attrs),
                reason=f"sub-selected by {sorted(attrs)} inside the tower leaf",
            )
        return SpaceResolution(canonical_name, spaces=spaces, reason="leaf space owns the units")

    # -- accounting ---------------------------------------------------------

    def covered_units(self, tower: TowerKind) -> int:
        """Sum of unit counts over *leaf* spaces of ``tower``.

        Meaningful only when leaves are disjoint (they are, for both the
        hierarchical tower and the single-leaf factories of the other towers).
        """
        return sum(d.unit_count for d in self.by_role(tower, SpaceRole.LEAF))

    def summary(self) -> Dict[str, object]:
        """Compact snapshot for logs / reports."""
        towers: Dict[str, object] = {}
        for tower in TowerKind:
            ds = self.by_tower(tower)
            if not ds:
                continue
            towers[tower.value] = {
                "spaces": len(ds),
                "leaves": sorted(d.name for d in ds if d.role is SpaceRole.LEAF),
                "leaf_units": self.covered_units(tower),
                "slices": len([d for d in ds if d.role is SpaceRole.SLICE]),
                "views": len([d for d in ds if d.role is SpaceRole.VIEW]),
            }
        return {"towers": towers, "unclassified": self._unknown}
