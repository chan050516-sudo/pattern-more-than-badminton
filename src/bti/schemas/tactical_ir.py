"""Three-layer decoupled Tactical IR schema (`match_tactical_ir.json`, v3.1).

Strictly isolates:
  1. `observed`  - measurable visual perception facts & uncertainty signals
  2. `inferred`  - model predictions with explicit modality routing & ABSTAIN
  3. `analytics` - deterministic objective spatial/temporal derivatives
  4. `audit`     - non-destructive rule conflict flags & human review trigger
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bti.schemas.ontology import CanonicalAction, InterceptionZone

UnknownStr = Literal["UNKNOWN"]
CourtPoint2D = tuple[float, float]


def _validate_singles_court_point(point: CourtPoint2D | UnknownStr, field_name: str) -> None:
    """Allow reasonable out-of-bounds margin around the 5.18m x 13.40m singles court."""
    if point == "UNKNOWN":
        return
    x, y = point
    if not (-3.0 <= x <= 8.5 and -4.0 <= y <= 17.5):
        raise ValueError(
            f"{field_name} ({x}, {y}) is outside plausible singles court meter bounds "
            "([-3.0, 8.5] x [-4.0, 17.5]); ensure pixel coordinates are projected via H."
        )


class ModelVersions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pose: str = Field(..., min_length=1)
    shuttle: str = Field(..., min_length=1)
    stroke_classifier: str = Field(..., min_length=1)


class PipelineMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["3.1"] = "3.1"
    match_id: str = Field(..., min_length=1)
    time_base: str = Field(..., pattern=r"^\d+/\d+$")
    court_dimensions_m: tuple[float, float] = (5.18, 13.40)
    models: ModelVersions
    homography_calibration_version: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_singles_dimensions(self) -> PipelineMetadata:
        w, length = self.court_dimensions_m
        if abs(w - 5.18) > 0.02 or abs(length - 13.40) > 0.02:
            raise ValueError(
                f"v3.1 strictly targets BWF singles court (5.18m x 13.40m), got {self.court_dimensions_m}"
            )
        return self


class EventTiming(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hit_frame: int = Field(..., ge=0)
    pts: int = Field(..., ge=0, description="Exact integer PTS from video container")
    timestamp_sec: float = Field(..., ge=0.0)
    input_frame_range: tuple[int, int]

    @model_validator(mode="after")
    def _validate_range(self) -> EventTiming:
        start_f, end_f = self.input_frame_range
        if start_f < 0 or end_f < start_f:
            raise ValueError(f"Invalid input_frame_range: {self.input_frame_range}")
        if not (start_f <= self.hit_frame <= end_f):
            raise ValueError(
                f"hit_frame ({self.hit_frame}) must fall inside input_frame_range {self.input_frame_range}"
            )
        return self


class ObservedFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hitter_candidate: Literal["player_bottom", "player_top", "UNKNOWN"]
    hitter_court_anchor_m: CourtPoint2D | UnknownStr
    opponent_court_anchor_m: CourtPoint2D | UnknownStr
    anchor_uncertainty_flag: bool
    shuttle_state_at_hit: Literal["OBSERVED", "INTERPOLATED", "UNKNOWN"]
    shuttle_observed_ratio_window: float = Field(..., ge=0.0, le=1.0)
    pose_confidence_mean: float = Field(..., ge=0.0, le=1.0)
    observed_2d_motion_px_per_frame: float | UnknownStr
    estimated_interception_zone: InterceptionZone

    @model_validator(mode="after")
    def _validate_observed(self) -> ObservedFacts:
        _validate_singles_court_point(self.hitter_court_anchor_m, "hitter_court_anchor_m")
        _validate_singles_court_point(self.opponent_court_anchor_m, "opponent_court_anchor_m")
        if (
            isinstance(self.observed_2d_motion_px_per_frame, (int, float))
            and self.observed_2d_motion_px_per_frame < 0.0
        ):
            raise ValueError("observed_2d_motion_px_per_frame must be non-negative")
        return self


class ExecutionAttributes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_backhand: bool | UnknownStr
    is_aroundhead: bool | UnknownStr


class InferredSemantics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_action: CanonicalAction
    raw_18_class_top1: str = Field(..., min_length=1)
    action_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    inference_status: Literal["ACCEPTED", "ABSTAIN"]
    modality_route: Literal["dual_stream", "pose_only", "abstained", "oracle"]
    execution: ExecutionAttributes

    @model_validator(mode="after")
    def _validate_abstention(self) -> InferredSemantics:
        if self.inference_status == "ABSTAIN":
            if self.canonical_action != "UNKNOWN":
                raise ValueError("ABSTAIN events must set canonical_action='UNKNOWN'")
            if self.modality_route != "abstained":
                raise ValueError("ABSTAIN events must set modality_route='abstained'")
        return self


class ObjectiveAnalytics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    opponent_displacement_m: float | UnknownStr
    distance_to_geometric_center_m: float | UnknownStr
    stroke_to_stroke_interval_sec: float | UnknownStr

    @model_validator(mode="after")
    def _validate_non_negative(self) -> ObjectiveAnalytics:
        for name in (
            "opponent_displacement_m",
            "distance_to_geometric_center_m",
            "stroke_to_stroke_interval_sec",
        ):
            val = getattr(self, name)
            if isinstance(val, (int, float)) and val < 0.0:
                raise ValueError(f"{name} must be non-negative, got {val}")
        return self


class AuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_conflict_flags: list[str] = Field(default_factory=list)
    requires_human_review: bool = False

    @model_validator(mode="after")
    def _validate_conflict_review_coupling(self) -> AuditRecord:
        if self.rule_conflict_flags and not self.requires_human_review:
            raise ValueError("Events with non-empty rule_conflict_flags must set requires_human_review=True")
        return self


class StrokeEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rally_id: int = Field(..., ge=1)
    rally_status: Literal["COMPLETE", "INCOMPLETE_RALLY", "UNKNOWN"]
    stroke_index: int = Field(..., ge=1)
    timing: EventTiming
    observed: ObservedFacts
    inferred: InferredSemantics
    analytics: ObjectiveAnalytics
    audit: AuditRecord


class TacticalIRDocument(BaseModel):
    """Top-level v3.1 `match_tactical_ir.json` contract."""

    model_config = ConfigDict(extra="forbid")

    pipeline_metadata: PipelineMetadata
    events: list[StrokeEvent] = Field(default_factory=list)
