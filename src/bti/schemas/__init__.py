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
    EventTiming,
    ExecutionAttributes,
    InferredSemantics,
    ModelVersions,
    ObjectiveAnalytics,
    ObservedFacts,
    PipelineMetadata,
    StrokeEvent,
    TacticalIRDocument,
)

__all__ = [
    "AuditRecord",
    "CanonicalAction",
    "EventTiming",
    "ExecutionAttributes",
    "InferredSemantics",
    "InterceptionZone",
    "ModelVersions",
    "ObjectiveAnalytics",
    "ObservedFacts",
    "PipelineMetadata",
    "SHUTTLESET_TO_CANONICAL",
    "SegmentsManifest",
    "ShotSegment",
    "StrokeEvent",
    "TacticalIRDocument",
    "ViewLabel",
    "map_shuttleset_to_canonical",
]
