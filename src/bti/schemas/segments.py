"""Non-destructive broadcast shot segmentation schema (`segments.json`)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ViewLabel = Literal[
    "LIVE_MAIN_CAM",
    "SIDE_CAM",
    "CLOSEUP",
    "CROWD",
    "REPLAY",
    "TRANSITION",
    "UNKNOWN",
]


class ShotSegment(BaseModel):
    """Single non-destructive shot interval indexed by exact frame & PTS."""

    model_config = ConfigDict(extra="forbid")

    shot_id: int = Field(..., ge=0)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    start_pts: float = Field(..., ge=0.0, description="Start timestamp in seconds derived from container PTS")
    end_pts: float = Field(..., ge=0.0, description="End timestamp in seconds derived from container PTS")
    view_label: ViewLabel
    is_replay: bool
    is_in_play: bool
    keep_for_pipeline: bool
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bounds_and_keep_policy(self) -> ShotSegment:
        if self.end_frame < self.start_frame:
            raise ValueError(f"end_frame ({self.end_frame}) < start_frame ({self.start_frame})")
        if self.end_pts < self.start_pts:
            raise ValueError(f"end_pts ({self.end_pts}) < start_pts ({self.start_pts})")
        if self.is_replay and self.keep_for_pipeline:
            raise ValueError("Replay segments must never have keep_for_pipeline=True")
        if self.view_label != "LIVE_MAIN_CAM" and self.keep_for_pipeline:
            raise ValueError(
                f"Only LIVE_MAIN_CAM segments can have keep_for_pipeline=True, got {self.view_label}"
            )
        return self


class SegmentsManifest(BaseModel):
    """Container for all Stage 0 non-destructive shot segments of a match video."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["3.1"] = "3.1"
    match_id: str = Field(..., min_length=1)
    source_video: str = Field(..., min_length=1)
    time_base: str = Field(..., pattern=r"^\d+/\d+$")
    fps: float = Field(..., gt=0.0)
    total_frames: int = Field(..., gt=0)
    segments: list[ShotSegment] = Field(default_factory=list)
