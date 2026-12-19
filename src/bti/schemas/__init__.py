"""Pydantic v2 data contracts for BTI v3.1."""

from bti.schemas.ontology import (
    CanonicalAction,
    InterceptionZone,
    SHUTTLESET_TO_CANONICAL,
    map_shuttleset_to_canonical,
)
from bti.schemas.segments import (
    SegmentsManifest,
    ShotSegment,
    ViewLabel,
)
from bti.schemas.tactical_ir import (
    AuditRecord,
    ContactHeightRel,
    EventTiming,
    ExecutionAttributes,
    Handedness,
    InferredSemantics,
    ModelVersions,
    ObjectiveAnalytics,
    ObservedFacts,
    PipelineMetadata,
    PlayerInfo,
    RallyContext,
    ShotDirection,
    StrokeEvent,
    TacticalIRDocument,
)

__all__ = [
    "AuditRecord",
    "CanonicalAction",
    "ContactHeightRel",
    "EventTiming",
    "ExecutionAttributes",
    "Handedness",
    "InferredSemantics",
    "InterceptionZone",
    "ModelVersions",
    "ObjectiveAnalytics",
    "ObservedFacts",
    "PipelineMetadata",
    "PlayerInfo",
    "RallyContext",
    "SHUTTLESET_TO_CANONICAL",
    "SegmentsManifest",
    "ShotDirection",
    "ShotSegment",
    "StrokeEvent",
    "TacticalIRDocument",
    "ViewLabel",
    "map_shuttleset_to_canonical",
]
