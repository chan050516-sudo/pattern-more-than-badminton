"""Unit tests for Stage 2 hit detector, non-destructive validator, and v3.1.1 geometric helpers."""

import numpy as np

from bti.schemas.tactical_ir import (
    AuditRecord,
    EventTiming,
    ExecutionAttributes,
    InferredSemantics,
    ObjectiveAnalytics,
    ObservedFacts,
    StrokeEvent,
)
from bti.stage2_events.hit_detector import HitDetectorConfig, detect_segment_hits
from bti.stage2_events.validator import validate_rally_events


def _make_dummy_event(
    stroke_index: int,
    hit_frame: int,
    hitter: str,
    shuttle_state: str = "OBSERVED",
    interval_sec: float | str = 0.75,
) -> StrokeEvent:
    return StrokeEvent(
        rally_id=1,
        rally_status="COMPLETE",
        stroke_index=stroke_index,
        timing=EventTiming(
            hit_frame=hit_frame,
            pts=hit_frame * 512,
            timestamp_sec=round(hit_frame / 30.0, 4),
            input_frame_range=(max(0, hit_frame - 15), hit_frame + 15),
        ),
        observed=ObservedFacts(
            hitter_candidate=hitter,  # type: ignore[arg-type]
            hitter_player_id="P1" if hitter == "player_bottom" else "P2",
            hitter_court_anchor_m=(2.5, 10.0),
            opponent_court_anchor_m=(2.5, 3.0),
            anchor_uncertainty_flag=False,
            shuttle_state_at_hit=shuttle_state,  # type: ignore[arg-type]
            shuttle_observed_ratio_window=0.9,
            pose_confidence_mean=0.9,
            observed_2d_motion_px_per_frame=15.0,
            estimated_interception_zone="mid_center",
        ),
        inferred=InferredSemantics(
            canonical_action="UNKNOWN",
            raw_18_class_top1="UNCLASSIFIED_PHASE1",
            inference_status="ABSTAIN",
            modality_route="abstained",
            execution=ExecutionAttributes(is_backhand="UNKNOWN", is_aroundhead="UNKNOWN"),
        ),
        analytics=ObjectiveAnalytics(
            opponent_displacement_m=1.2,
            distance_to_geometric_center_m=0.8,
            stroke_to_stroke_interval_sec=interval_sec,  # type: ignore[arg-type]
        ),
        audit=AuditRecord(),
    )


def test_validator_flags_conflicts_without_overwriting_hitter() -> None:
    events = [
        _make_dummy_event(1, 100, "player_bottom", "OBSERVED", "UNKNOWN"),
        _make_dummy_event(2, 120, "player_bottom", "UNKNOWN", 0.12),
    ]
    out = validate_rally_events(
        events,
        homography_drift_suspected=True,
        reid_ambiguous=True,
        cut_mid_rally=True,
    )
    # Non-destructive: hitter must NOT be overwritten to player_top!
    assert out[1].observed.hitter_candidate == "player_bottom"
    assert out[1].rally_status == "INCOMPLETE_RALLY"
    assert out[1].audit.requires_human_review is True
    flags = set(out[1].audit.rule_conflict_flags)
    assert {
        "CONSECUTIVE_SAME_HITTER",
        "SHUTTLE_UNKNOWN_AT_HIT",
        "SUB_PHYSICAL_STROKE_INTERVAL",
        "HOMOGRAPHY_DRIFT_SUSPECTED",
        "PLAYER_ID_SWAP_AMBIGUOUS",
        "CAMERA_CUT_MID_RALLY",
    }.issubset(flags)


def test_synthetic_rally_hit_detection() -> None:
    """Shuttle bouncing between bottom (y=560) and top (y=340) players at frames 20, 45, 70."""
    n = 90
    frame_ids = np.arange(1000, 1000 + n, dtype=np.int32)
    ts = np.arange(n, dtype=np.float64) / 30.0
    sh_x = np.full(n, 640.0, dtype=np.float32)
    sh_y = np.zeros(n, dtype=np.float32)
    sh_c = np.full(n, 0.9, dtype=np.float32)

    # Piecewise linear bounce: 0..20 going down toward bottom(560), 20..45 going up to top(340),
    # 45..70 going down to bottom(560), 70..89 going up to 380
    for i in range(n):
        if i <= 20:
            sh_y[i] = 380.0 + (560.0 - 380.0) * (i / 20.0)
        elif i <= 45:
            sh_y[i] = 560.0 - (560.0 - 340.0) * ((i - 20) / 25.0)
        elif i <= 70:
            sh_y[i] = 340.0 + (560.0 - 340.0) * ((i - 45) / 25.0)
        else:
            sh_y[i] = 560.0 - (560.0 - 380.0) * ((i - 70) / 19.0)

    top_pres = np.ones(n, dtype=bool)
    bot_pres = np.ones(n, dtype=bool)
    top_bbox = np.tile(np.array([610.0, 290.0, 670.0, 380.0], dtype=np.float32), (n, 1))
    bot_bbox = np.tile(np.array([610.0, 510.0, 670.0, 610.0], dtype=np.float32), (n, 1))
    top_kpts = np.zeros((n, 17, 3), dtype=np.float32)
    bot_kpts = np.zeros((n, 17, 3), dtype=np.float32)
    top_kpts[:, 10] = [640.0, 335.0, 0.95]
    bot_kpts[:, 10] = [640.0, 555.0, 0.95]

    hits = detect_segment_hits(
        frame_ids, ts, sh_x, sh_y, sh_c,
        top_pres, top_bbox, top_kpts,
        bot_pres, bot_bbox, bot_kpts,
        config=HitDetectorConfig(),
    )
    hit_locals = [h.local_idx for h in hits]
    assert len(hits) == 3
    assert all(abs(a - b) <= 1 for a, b in zip(hit_locals, [20, 45, 70]))
    assert [h.hitter_candidate for h in hits] == ["player_bottom", "player_top", "player_bottom"]
