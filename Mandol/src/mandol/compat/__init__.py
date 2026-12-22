"""Compatibility layer for legacy / paper-artifact memory data.

The maintained ``main`` branch and the frozen ``paper-repro`` artifact use
**different memory-space naming conventions**.  Code that speaks the
``TowerSpace`` vocabulary (``hierarchical_memory:L1_Summary``,
``entity_relation:entities``, ...) cannot address an artifact-produced graph
directly, because that graph contains names such as ``L1_SessionFacts``,
``conversation_conv-26`` and ``episodic_conv-26``.

This package provides a *read-only* translation layer:

* :mod:`mandol.compat.tower_space` maps an arbitrary set of space names onto a
  logical position ``(tower, layer)`` plus a *role* (leaf / view / slice), so
  callers can ask for the spaces that actually hold units instead of guessing.
* :meth:`TowerSpaceMap.resolve_detail` additionally reports the attribute
  predicates needed when several canonical sub-spaces are collapsed into one
  physical space (e.g. ``entities`` vs ``mentions`` inside the entity leaf).
* Nothing here mutates the graph or the existing ``TowerSpace`` enum; the
  mapping is advisory and additive.
"""

from .tower_space import (
    MemoryLayer,
    SpaceDescriptor,
    SpaceResolution,
    SpaceRole,
    TowerKind,
    TowerSpaceMap,
    classify_space,
    tower_kind_of,
)

__all__ = [
    "MemoryLayer",
    "SpaceDescriptor",
    "SpaceResolution",
    "SpaceRole",
    "TowerKind",
    "TowerSpaceMap",
    "classify_space",
    "tower_kind_of",
]
