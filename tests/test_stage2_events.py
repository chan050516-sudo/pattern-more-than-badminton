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
from bti.stage2_events.compiler import _infer_rally_game_numbers
from bti.stage2_events.hit_detector import (
    HitDetectorConfig,
    _is_floor_bounce,
    _player_reach_distance,
    detect_segment_hits,
)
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


def test_three_set_game_number_inference() -> None:
    """3-set match: 11-pt & medical breaks without end-switch stay in same set; >95s + flip increments."""
    rallies = [
        (10.0, 20.0, "P1"),     # Set 1 early
        (95.0, 108.0, "P1"),    # Set 1 after 75s 11-pt interval (same side -> still Set 1)
        (250.0, 262.0, "P2"),   # Set 2 after 142s break + side flip -> Set 2
        (430.0, 445.0, "P2"),   # Set 2 after 168s medical/mopping timeout (SAME side -> still Set 2!)
        (580.0, 595.0, "P1"),   # Set 3 after 135s break + side flip -> Set 3
        (625.0, 638.0, "P2"),   # Set 3 11-pt side switch (30s gap -> still Set 3!)
    ]
    assert _infer_rally_game_numbers(rallies) == [1, 1, 2, 2, 3, 3]


def test_collinear_downward_smash_detected_with_chord_velocity() -> None:
    """Top player smashing a falling clear straight downward (small angle, huge +speed impulse)."""
    n = 60
    frame_ids = np.arange(2000, 2000 + n, dtype=np.int32)
    ts = np.arange(n, dtype=np.float64) / 30.0
    sh_x = np.full(n, 640.0, dtype=np.float32)
    sh_y = np.zeros(n, dtype=np.float32)
    sh_c = np.full(n, 0.9, dtype=np.float32)

    # 0..20: falling gently toward top player at +6 px/f (y=120 -> 240)
    # 20..30: top player smashes straight downward at +32 px/f (y=240 -> 560)
    # 30..59: bottom player lifts upward at -10 px/f (y=560 -> 270)
    for i in range(n):
        if i <= 20:
            sh_y[i] = 120.0 + 6.0 * i
        elif i <= 30:
            sh_y[i] = 240.0 + 32.0 * (i - 20)
        else:
            sh_y[i] = 560.0 - 10.0 * (i - 30)

    top_pres = np.ones(n, dtype=bool)
    bot_pres = np.ones(n, dtype=bool)
    top_bbox = np.tile(np.array([610.0, 260.0, 670.0, 360.0], dtype=np.float32), (n, 1))
    bot_bbox = np.tile(np.array([610.0, 510.0, 670.0, 610.0], dtype=np.float32), (n, 1))
    top_kpts = np.zeros((n, 17, 3), dtype=np.float32)
    bot_kpts = np.zeros((n, 17, 3), dtype=np.float32)
    top_kpts[:, 10] = [640.0, 265.0, 0.95]
    bot_kpts[:, 10] = [640.0, 555.0, 0.95]

    hits = detect_segment_hits(
        frame_ids, ts, sh_x, sh_y, sh_c,
        top_pres, top_bbox, top_kpts,
        bot_pres, bot_bbox, bot_kpts,
        config=HitDetectorConfig(),
    )
    locals_found = [h.local_idx for h in hits]
    assert any(abs(li - 20) <= 2 for li in locals_found), f"Missed collinear smash at 20: {locals_found}"
    assert any(abs(li - 30) <= 2 for li in locals_found), f"Missed bottom lift at 30: {locals_found}"


def test_overhead_reach_preserves_jump_smash() -> None:
    """Shuttle 0.45*bh above head/wrist during an overhead smash stays close under Fix 1."""
    bbox = np.array([600.0, 300.0, 660.0, 400.0], dtype=np.float32)  # bh = 100
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[10] = [635.0, 305.0, 0.95]  # raised wrist near head top
    # Contact 42px above head/wrist (racket tip smash)
    d_overhead = _player_reach_distance(635.0, 260.0, True, bbox, kpts, overhead_relaxed=True)
    # Far post-smash flight 130px sideways away
    d_far = _player_reach_distance(780.0, 350.0, True, bbox, kpts, overhead_relaxed=True)
    assert d_overhead < 12.0
    assert d_far > 80.0


def test_floor_bounce_guard_is_bh_normalized() -> None:
    """Floor bounce rejected when shuttle is at feet and wrist > 0.42*bh away, but NOT during low dig."""
    cfg = HitDetectorConfig(use_deadball_filter=True, bounce_wrist_bh_ratio=0.42)
    bbox = np.array([600.0, 400.0, 670.0, 550.0], dtype=np.float32)  # bh = 150, y2 = 550
    v_in = np.array([2.0, 10.0])
    v_out = np.array([1.5, -4.0])

    # Standing upright watching shuttle bounce at feet (wrist at y=460 -> d_wrist=85 > 0.42*150=63)
    kpts_standing = np.zeros((17, 3), dtype=np.float32)
    kpts_standing[10] = [635.0, 460.0, 0.95]
    assert _is_floor_bounce(635.0, 545.0, v_in, v_out, bbox, kpts_standing, cfg) is True

    # Lunging low defensive dig (wrist at y=525 -> d_wrist=20 < 63 -> real stroke, NOT floor bounce!)
    kpts_dig = np.zeros((17, 3), dtype=np.float32)
    kpts_dig[10] = [635.0, 525.0, 0.95]
    assert _is_floor_bounce(635.0, 545.0, v_in, v_out, bbox, kpts_dig, cfg) is False

