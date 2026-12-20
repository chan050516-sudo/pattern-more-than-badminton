"""Three-layer decoupled Tactical IR schema (`match_tactical_ir.json`, v3.1.1).

Backward-compatible with v3.1. Strictly isolates:
  1. `rally_context` - optional game/ending/score context (score/winner nullable, no OCR hard dep)
  2. `observed`      - measurable visual perception facts, persistent player ID & 2D geometry
  3. `inferred`      - model predictions, full probability distribution & explicit ABSTAIN
  4. `analytics`     - deterministic spatial & ~0.3s window-smoothed kinematic derivatives
  5. `audit`         - non-destructive rule conflict flags & human review trigger
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bti.schemas.ontology import CanonicalAction, InterceptionZone

UnknownStr = Literal["UNKNOWN"]
CourtPoint2D = tuple[float, float]
Velocity2D = tuple[float, float]
Handedness = Literal["R", "L", "UNKNOWN"]
ContactHeightRel = Literal["above_shoulder", "mid_body", "below_hip", "UNKNOWN"]
ShotDirection = Literal["straight", "cross_court", "center", "UNKNOWN"]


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


class PlayerInfo(BaseModel):
    """Persistent player metadata decoupled from camera-view court halves."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    handedness: Handedness = "UNKNOWN"


class ModelVersions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pose: str = Field(..., min_length=1)
    shuttle: str = Field(..., min_length=1)
    stroke_classifier: str = Field(..., min_length=1)


class PipelineMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["3.1", "3.1.1"] = "3.1.1"
    match_id: str = Field(..., min_length=1)
    time_base: str = Field(..., pattern=r"^\d+/\d+$")
    court_dimensions_m: tuple[float, float] = (5.18, 13.40)
    players: dict[str, PlayerInfo] = Field(default_factory=dict)
    models: ModelVersions
    homography_calibration_version: str = Field(..., min_length=1)
    stage2_config: dict[str, Any] | None = None
    code_revision: str | None = None
    scoreboard_audit: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_singles_dimensions(self) -> PipelineMetadata:
        w, length = self.court_dimensions_m
        if abs(w - 5.18) > 0.02 or abs(length - 13.40) > 0.02:
            raise ValueError(
                f"v3.1.x strictly targets BWF singles court (5.18m x 13.40m), got {self.court_dimensions_m}"
            )
        return self


class RallyContext(BaseModel):
    """Optional rally-level context; score/winner stay nullable when scoreboard OCR is absent."""

    model_config = ConfigDict(extra="forbid")

    game_number: int | None = Field(default=None, ge=1, le=3)
    is_rally_ending_stroke: bool | None = None
    score_before: dict[str, int] | tuple[int, int] | None = None
    score_after: dict[str, int] | tuple[int, int] | None = None
    rally_winner: Literal["P1", "P2", "UNKNOWN"] | None = None
    score_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    score_sync_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_scores(self) -> RallyContext:
        for name in ("score_before", "score_after"):
            sc = getattr(self, name)
            if sc is None:
                continue
            if isinstance(sc, dict):
                if set(sc.keys()) != {"P1", "P2"}:
                    raise ValueError(f"{name} dict must have exact keys {{'P1', 'P2'}}, got {set(sc.keys())}")
                if any(v < 0 or v > 30 for v in sc.values()):
                    raise ValueError(f"{name} scores must be in [0, 30], got {sc}")
            else:
                if sc[0] < 0 or sc[1] < 0:
                    raise ValueError(f"{name} scores must be non-negative, got {sc}")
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
    hitter_player_id: str = Field(
        default="UNKNOWN",
        min_length=1,
        description="Persistent player ID (e.g. P1/P2) across side switches, or UNKNOWN",
    )
    hitter_court_anchor_m: CourtPoint2D | UnknownStr
    opponent_court_anchor_m: CourtPoint2D | UnknownStr
    anchor_uncertainty_flag: bool
    shuttle_state_at_hit: Literal["OBSERVED", "INTERPOLATED", "UNKNOWN"]
    shuttle_observed_ratio_window: float = Field(..., ge=0.0, le=1.0)
    pose_confidence_mean: float = Field(..., ge=0.0, le=1.0)
    observed_2d_motion_px_per_frame: float | UnknownStr
    contact_height_rel: ContactHeightRel = "UNKNOWN"
    shuttle_2d_launch_angle_deg: float | UnknownStr = "UNKNOWN"
    shuttle_exited_top_frame: bool | UnknownStr = "UNKNOWN"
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
        if isinstance(self.shuttle_2d_launch_angle_deg, (int, float)) and not (
            -90.0 <= self.shuttle_2d_launch_angle_deg <= 90.0
        ):
            raise ValueError(
                f"shuttle_2d_launch_angle_deg must be in [-90, 90], got {self.shuttle_2d_launch_angle_deg}"
            )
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
    action_probs: dict[str, float] | None = None
    prediction_entropy: float | None = Field(default=None, ge=0.0)
    top1_top2_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    inference_status: Literal["ACCEPTED", "ABSTAIN"]
    modality_route: Literal["dual_stream", "pose_only", "abstained", "oracle"]
    execution: ExecutionAttributes

    @model_validator(mode="after")
    def _validate_inferred(self) -> InferredSemantics:
        if self.inference_status == "ABSTAIN":
            if self.canonical_action != "UNKNOWN":
                raise ValueError("ABSTAIN events must set canonical_action='UNKNOWN'")
            if self.modality_route != "abstained":
                raise ValueError("ABSTAIN events must set modality_route='abstained'")
        if self.action_probs is not None:
            if not self.action_probs:
                raise ValueError("action_probs cannot be an empty dict; use None when unavailable")
            for k, v in self.action_probs.items():
                if not (0.0 <= v <= 1.0):
                    raise ValueError(f"action_probs[{k!r}] must be in [0, 1], got {v}")
            total = sum(self.action_probs.values())
            if not (0.98 <= total <= 1.02):
                raise ValueError(f"action_probs must sum to ~1.0, got {total:.4f}")
        return self


class ObjectiveAnalytics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    opponent_displacement_m: float | UnknownStr
    distance_to_geometric_center_m: float | UnknownStr
    stroke_to_stroke_interval_sec: float | UnknownStr
    shot_direction: ShotDirection = "UNKNOWN"
    hitter_speed_at_hit_mps: float | UnknownStr = "UNKNOWN"
    opponent_vel_pre_hit_mps: Velocity2D | UnknownStr = "UNKNOWN"
    opponent_vel_post_hit_mps: Velocity2D | UnknownStr = "UNKNOWN"

    @model_validator(mode="after")
    def _validate_non_negative(self) -> ObjectiveAnalytics:
        for name in (
            "opponent_displacement_m",
            "distance_to_geometric_center_m",
            "stroke_to_stroke_interval_sec",
            "hitter_speed_at_hit_mps",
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
    rally_context: RallyContext | None = None
    timing: EventTiming
    observed: ObservedFacts
    inferred: InferredSemantics
    analytics: ObjectiveAnalytics
    audit: AuditRecord


class TacticalIRDocument(BaseModel):
    """Top-level v3.1.1 `match_tactical_ir.json` contract (backward-compatible with v3.1)."""

    model_config = ConfigDict(extra="forbid")

    pipeline_metadata: PipelineMetadata
    events: list[StrokeEvent] = Field(default_factory=list)
