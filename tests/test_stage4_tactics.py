"""Unit tests for Stage 4 tactical analytics, conditional transition matrices, and deterministic patterns."""

from pathlib import Path

import numpy as np

from bti.schemas.tactical_ir import (
    AuditRecord,
    EventTiming,
    ExecutionAttributes,
    InferredSemantics,
    ModelVersions,
    ObjectiveAnalytics,
    ObservedFacts,
    PipelineMetadata,
    PlayerInfo,
    RallyContext,
    StrokeEvent,
    TacticalIRDocument,
)
from bti.stage4_tactics import (
    OutcomeClassificationConfig,
    TacticalFilterConfig,
    analyze_tactical_ir,
    classify_rally_outcomes,
    export_tactical_report,
    extract_tactical_patterns,
    is_clutch_point,
    is_game_point,
)
from bti.stage4_tactics.patterns import _is_backhand_zone
from bti.viz import update_bundles_index


def _mk_ev(
    rally_id: int,
    stroke_idx: int,
    pid: str,
    action: str,
    zone: str,
    *,
    status: str = "ACCEPTED",
    review: bool = False,
    flags: list[str] | None = None,
    rally_status: str = "COMPLETE",
    disp: float = 2.5,
    interval: float = 0.70,
    launch_ang: float = -10.0,
    contact_h: str = "above_shoulder",
    h_speed: float = 1.2,
    v_pre: tuple[float, float] = (1.8, 0.0),
    v_post: tuple[float, float] = (-1.8, 0.2),
    aroundhead: bool | str = False,
    route: str = "dual_stream",
    h_anchor: tuple[float, float] | None = None,
    exited_top: bool = False,
) -> StrokeEvent:
    hf = rally_id * 1000 + stroke_idx * 20
    probs = {k: 0.02 for k in ("serve", "clear", "smash", "drop", "drive_push", "lift", "net", "rush")}
    if action in probs:
        probs[action] = 0.86
    default_h_anchor = (2.5, 10.0 if pid == "P1" else 3.0)
    return StrokeEvent(
        rally_id=rally_id,
        rally_status=rally_status,  # type: ignore[arg-type]
        stroke_index=stroke_idx,
        rally_context=RallyContext(game_number=1, is_rally_ending_stroke=False),
        timing=EventTiming(
            hit_frame=hf,
            pts=hf * 512,
            timestamp_sec=round(hf / 30.0, 3),
            input_frame_range=(hf - 15, hf + 15),
        ),
        observed=ObservedFacts(
            hitter_candidate="player_bottom" if pid == "P1" else "player_top",
            hitter_player_id=pid,  # type: ignore[arg-type]
            hitter_court_anchor_m=h_anchor if h_anchor is not None else default_h_anchor,
            opponent_court_anchor_m=(2.5, 3.0 if pid == "P1" else 10.0),
            anchor_uncertainty_flag=False,
            shuttle_state_at_hit="OBSERVED" if status == "ACCEPTED" else "UNKNOWN",
            shuttle_observed_ratio_window=0.85 if status == "ACCEPTED" else 0.10,
            pose_confidence_mean=0.90,
            observed_2d_motion_px_per_frame=18.0,
            contact_height_rel=contact_h,  # type: ignore[arg-type]
            shuttle_2d_launch_angle_deg=launch_ang,
            shuttle_exited_top_frame=exited_top,
            estimated_interception_zone=zone,  # type: ignore[arg-type]
        ),
        inferred=InferredSemantics(
            canonical_action=action if status == "ACCEPTED" else "UNKNOWN",  # type: ignore[arg-type]
            raw_18_class_top1=action if status == "ACCEPTED" else "UNKNOWN",
            action_confidence=0.86 if status == "ACCEPTED" else None,
            action_probs=probs if status == "ACCEPTED" else None,
            prediction_entropy=0.45 if status == "ACCEPTED" else None,
            top1_top2_margin=0.84 if status == "ACCEPTED" else None,
            inference_status=status,  # type: ignore[arg-type]
            modality_route=route if status == "ACCEPTED" else "abstained",  # type: ignore[arg-type]
            execution=ExecutionAttributes(is_backhand=False, is_aroundhead=aroundhead),  # type: ignore[arg-type]
        ),
        analytics=ObjectiveAnalytics(
            opponent_displacement_m=disp,
            distance_to_geometric_center_m=1.4,
            stroke_to_stroke_interval_sec=interval,
            shot_direction="cross_court",
            hitter_speed_at_hit_mps=h_speed,
            opponent_vel_pre_hit_mps=v_pre,
            opponent_vel_post_hit_mps=v_post,
        ),
        audit=AuditRecord(rule_conflict_flags=flags or [], requires_human_review=review),
    )


def _mk_doc(events: list[StrokeEvent], p2_hand: str = "R") -> TacticalIRDocument:
    return TacticalIRDocument(
        pipeline_metadata=PipelineMetadata(
            schema_version="3.1.1",
            match_id="synthetic_stage4_test",
            time_base="1/90000",
            court_dimensions_m=(5.18, 13.40),
            players={
                "P1": PlayerInfo(name="Alpha", handedness="R"),
                "P2": PlayerInfo(name="Beta", handedness=p2_hand),  # type: ignore[arg-type]
            },
            models=ModelVersions(pose="yolov8m", shuttle="tracknetv3", stroke_classifier="dual_bigru"),
            homography_calibration_version="test_v1",
        ),
        events=events,
    )


def test_stage4_filters_conflicts_and_computes_conditional_transitions() -> None:
    events = [
        # Rally 1: clean 4-stroke sequence P1 clear -> P2 drop -> P1 lift -> P2 smash
        _mk_ev(1, 1, "P1", "clear", "back_left"),
        _mk_ev(1, 2, "P2", "drop", "front_right"),
        _mk_ev(1, 3, "P1", "lift", "back_left"),
        _mk_ev(1, 4, "P2", "smash", "mid_center"),
        # Rally 2: stroke 2 is ABSTAIN -> pairs (1,2) and (2,3) MUST NOT be bridged!
        _mk_ev(2, 1, "P1", "net", "front_center"),
        _mk_ev(2, 2, "P2", "UNKNOWN", "back_center", status="ABSTAIN", review=True, flags=["SHUTTLE_UNKNOWN_AT_HIT"]),
        _mk_ev(2, 3, "P1", "smash", "mid_right"),
    ]
    doc = _mk_doc(events)
    res = analyze_tactical_ir(doc, TacticalFilterConfig())

    assert res["filter_audit"]["total_events"] == 7
    assert res["filter_audit"]["clean_events"] == 6
    # Only the 3 adjacent clean pairs in Rally 1 qualify (0 pairs in Rally 2)
    assert res["n_valid_transition_pairs"] == 3

    # Verify conditional cell P(drop, front_right | clear, back_left) = 1.0 with support = 1
    cells = [
        r for r in res["transition_matrix_conditional_9zone"]
        if r["player_scope"] == "ALL"
        and r["incoming_action"] == "clear"
        and r["receiving_zone"] == "back_left"
    ]
    assert len(cells) == 1
    assert cells[0]["return_action"] == "drop"
    assert cells[0]["interception_zone"] == "front_right"
    assert cells[0]["condition_support"] == 1
    assert np.isclose(cells[0]["probability"], 1.0)


def test_pattern_circuit_breaker_and_handedness_aware_backhand_pinning() -> None:
    # Verify court-half mirroring directly:
    # player_bottom (facing away): R backhand = *_left, L backhand = *_right
    assert _is_backhand_zone("back_left", "R", "player_bottom") is True
    assert _is_backhand_zone("back_right", "R", "player_bottom") is False
    assert _is_backhand_zone("back_right", "L", "player_bottom") is True
    # player_top (facing camera, mirrored): R backhand = *_right, L backhand = *_left
    assert _is_backhand_zone("back_right", "R", "player_top") is True
    assert _is_backhand_zone("back_left", "R", "player_top") is False
    assert _is_backhand_zone("back_left", "L", "player_top") is True
    assert _is_backhand_zone("back_right", "L", "player_top") is False

    # Rally 1: clean Smash-and-Follow + Backhand-Side Pinning + 4-stroke Front-Back & Cross-Court stretch
    # against LEFT-handed P2 on player_top (net at y=6.7, baseline at y=0.0):
    # S2 P2 at rear-left (1.0, 1.5 -> d_net=5.2m), S4 P2 at front-right (4.0, 4.5 -> d_net=2.2m): dy=3.0m, dx=3.0m
    clean_rally = [
        _mk_ev(1, 1, "P1", "smash", "back_left", disp=3.4, launch_ang=35.0, aroundhead=True),
        _mk_ev(1, 2, "P2", "lift", "back_center", disp=2.1, launch_ang=52.0, h_anchor=(1.0, 1.5)),
        _mk_ev(1, 3, "P1", "rush", "front_left", disp=3.6, launch_ang=28.0),
        _mk_ev(1, 4, "P2", "net", "front_right", disp=3.2, launch_ang=25.0, h_anchor=(4.0, 4.5)),
    ]
    # Rally 2: identical actions EXCEPT stroke 2 is ABSTAIN -> MUST suppress Smash-and-Follow!
    broken_rally = [
        _mk_ev(2, 1, "P1", "smash", "back_left", disp=3.4),
        _mk_ev(2, 2, "P2", "UNKNOWN", "back_center", status="ABSTAIN", review=True, flags=["SHUTTLE_UNKNOWN_AT_HIT"]),
        _mk_ev(2, 3, "P1", "rush", "front_left", disp=3.6),
    ]
    doc = _mk_doc(clean_rally + broken_rally, p2_hand="L")
    pat_doc = extract_tactical_patterns(doc)

    r1_codes = {p["code"] for p in pat_doc["patterns"] if p["rally_id"] == 1}
    r2_codes = {p["code"] for p in pat_doc["patterns"] if p["rally_id"] == 2}

    assert "SMASH_AND_FOLLOW" in r1_codes
    assert "BACKHAND_SIDE_PINNING" in r1_codes  # *_left is backhand for L-handed P2 on player_top!
    assert "FRONT_BACK_STRETCH" in r1_codes
    assert "CROSS_COURT_PULL" in r1_codes
    assert "OFFENSIVE_PRESSURE" in r1_codes  # P1 on player_bottom with +35 deg launch STILL triggers!
    assert "OPPONENT_MOMENTUM_REVERSAL" in r1_codes
    assert "AROUNDHEAD_ATTACK" in r1_codes

    # Circuit breaker MUST suppress multi-stroke chain in Rally 2 and emit PATTERN_SUPPRESSED
    assert "PATTERN_SUPPRESSED" in r2_codes
    assert "SMASH_AND_FOLLOW" not in r2_codes
    assert "BACKHAND_SIDE_PINNING" not in r2_codes


def test_perspective_symmetric_hybrid_rules_and_no_bottom_false_positives() -> None:
    evs = [
        # Fast 3-stroke non-high exchange with realistic broadcast 2D angles (+78, -68, +75) -> TEMPO_ACCELERATION (HYBRID)
        _mk_ev(1, 1, "P1", "drive_push", "mid_center", interval=0.72, launch_ang=78.0),
        _mk_ev(1, 2, "P2", "drive_push", "mid_center", interval=0.76, launch_ang=-68.0),
        _mk_ev(1, 3, "P1", "net", "front_center", interval=0.80, launch_ang=75.0),
        # Bottom-half drop with +75 deg launch & 1.4s interval -> MUST NOT trigger HIGH_CLEAR_RESET!
        _mk_ev(1, 4, "P1", "drop", "front_center", interval=1.40, launch_ang=75.0, exited_top=False),
        # Clear with 1.25s interval -> MUST trigger HIGH_CLEAR_RESET (HYBRID)
        _mk_ev(1, 5, "P2", "clear", "back_center", interval=1.25, launch_ang=65.0),
        # Bottom-half defensive scramble using hitter's OWN anchor (0.6, 12.6 -> dist_ctr=3.23m > 2.0) & speed=2.8 > 2.4
        _mk_ev(1, 6, "P1", "lift", "back_center", h_speed=2.8, h_anchor=(0.6, 12.6), contact_h="above_shoulder"),
        # Corner smash at high speed -> MUST NOT trigger DEFENSIVE_SCRAMBLE
        _mk_ev(1, 7, "P2", "smash", "back_left", h_speed=2.9, h_anchor=(0.6, 1.0)),
    ]
    doc = _mk_doc(evs)
    pat_doc = extract_tactical_patterns(doc)
    pats = pat_doc["patterns"]

    tempo = [p for p in pats if p["code"] == "TEMPO_ACCELERATION"]
    assert len(tempo) == 1 and tempo[0]["layer"] == "HYBRID"

    hcr = [p for p in pats if p["code"] == "HIGH_CLEAR_RESET"]
    assert len(hcr) == 1 and hcr[0]["stroke_indices"] == [5] and hcr[0]["layer"] == "HYBRID"

    scr = [p for p in pats if p["code"] == "DEFENSIVE_SCRAMBLE"]
    assert len(scr) == 1 and scr[0]["stroke_indices"] == [6] and scr[0]["layer"] == "HYBRID"


def test_rally_load_lower_bound_disclosure_and_alternation_guard() -> None:
    # 8-stroke rally with 1 ABSTAIN stroke -> RALLY_LOAD_SUMMARY must flag is_lower_bound=True
    evs = [
        _mk_ev(1, 1, "P1", "net", "front_center", disp=1.5),
        _mk_ev(1, 2, "P2", "net", "front_center", disp=1.5),
        _mk_ev(1, 3, "P1", "lift", "back_center", disp=2.0),
        _mk_ev(1, 4, "P2", "drop", "front_center", disp=2.0),
        _mk_ev(1, 5, "P1", "UNKNOWN", "mid_center", status="ABSTAIN", review=True, flags=["SHUTTLE_UNKNOWN_AT_HIT"]),
        _mk_ev(1, 6, "P2", "clear", "back_center", disp=2.0),
        _mk_ev(1, 7, "P1", "smash", "mid_center", disp=2.0),
        _mk_ev(1, 8, "P2", "lift", "back_center", disp=2.0),
    ]
    doc = _mk_doc(evs)
    pat_doc = extract_tactical_patterns(doc)
    loads = [p for p in pat_doc["patterns"] if p["code"] == "RALLY_LOAD_SUMMARY"]
    assert len(loads) == 1
    assert loads[0]["evidence"]["is_lower_bound"] is True
    assert loads[0]["evidence"]["n_clean_strokes"] == 7
    assert "lower-bound" in loads[0]["commentary"]
    # B-3 NET_DOMINANCE_FORCED_LIFT triggers cleanly on alternating S1(P1 net)->S2(P2 net)->S3(P1 lift)
    assert any(p["code"] == "NET_DOMINANCE_FORCED_LIFT" for p in pat_doc["patterns"])


def test_export_tactical_report_creates_csv_json_and_pngs(tmp_path: Path) -> None:
    events = [
        _mk_ev(1, 1, "P1", "serve", "front_center", disp=1.2),
        _mk_ev(1, 2, "P2", "lift", "back_left", disp=3.8),
        _mk_ev(1, 3, "P1", "smash", "mid_right", disp=2.9),
        _mk_ev(1, 4, "P2", "net", "front_left", disp=3.2),
    ]
    doc = _mk_doc(events)
    res = export_tactical_report(doc, tmp_path / "tactics_out")
    expected = {
        "action_distribution.csv",
        "transition_matrix_action.csv",
        "transition_matrix_conditional_depth.csv",
        "transition_matrix_conditional_9zone.csv",
        "spatial_metrics_by_player.csv",
        "spatial_metrics_by_action.csv",
        "rally_load_summary.csv",
        "tactical_summary.json",
        "tactical_patterns.json",
        "action_distribution_by_player.png",
        "transition_matrix_heatmap.png",
        "spatial_metrics_by_action.png",
    }
    assert expected.issubset(set(res["files"]))


def test_update_bundles_index_idempotent_multi_match(tmp_path: Path) -> None:
    idx_p = tmp_path / "bundles/index.json"
    m1 = {"match_id": "m28", "video_filename": "m28.mp4", "total_rallies": 67, "total_events": 728, "tracks_total_mb": 8.0, "players": {}}
    m2 = {"match_id": "m25", "video_filename": "m25.mp4", "total_rallies": 73, "total_events": 462, "tracks_total_mb": 5.8, "players": {}}
    update_bundles_index(idx_p, "match28", "MATCH #28", "../m28", m1)
    out = update_bundles_index(idx_p, "match25", "MATCH #25", "../m25", m2)
    assert [m["id"] for m in out["matches"]] == ["match28", "match25"]
    # Re-updating match28 replaces in place without duplicating
    out2 = update_bundles_index(idx_p, "match28", "MATCH #28 UPDATED", "../m28", m1)
    assert len(out2["matches"]) == 2
    assert any(m["label"] == "MATCH #28 UPDATED" for m in out2["matches"])


def test_v3_rally_outcome_classification_gates_directionality_and_tags() -> None:
    # 1. Parameterized game-point & clutch helpers
    assert is_game_point((20, 14)) is True
    assert is_game_point((20, 20)) is False
    assert is_game_point((21, 20)) is True
    assert is_game_point((29, 29)) is True
    assert is_game_point((21, 14)) is False  # already finished
    assert is_game_point((14, 10), game_to=15, deuce_cap=21) is True
    assert is_clutch_point((18, 12)) is True
    assert is_clutch_point((17, 17)) is False

    def _with_score(ev: StrokeEvent, sb: dict[str, int] | None, sa: dict[str, int] | None, w: str, flags: list[str] | None = None) -> StrokeEvent:
        ev.rally_context = RallyContext(
            game_number=1,
            is_rally_ending_stroke=False,
            score_before=sb,
            score_after=sa,
            rally_winner=w,  # type: ignore[arg-type]
            score_confidence=0.95,
            score_sync_flags=flags or [],
        )
        return ev

    # R1: SERVICE_FAULT (n=1, serve, hitter P1 != winner P2)
    r1 = [_with_score(_mk_ev(1, 1, "P1", "serve", "mid_center"), {"P1": 0, "P2": 0}, {"P1": 0, "P2": 1}, "P2")]
    # R2: n=1 server win -> OUTCOME_ABSTAIN (N1_SERVER_WIN_NO_ACE)
    r2 = [_with_score(_mk_ev(2, 1, "P1", "serve", "mid_center"), {"P1": 0, "P2": 1}, {"P1": 1, "P2": 1}, "P1")]
    # R3: TERMINAL_WINNER (n=3, smash by winner P1, clutch & game point 20-18)
    r3 = [
        _with_score(_mk_ev(3, 1, "P1", "serve", "front_center"), {"P1": 20, "P2": 18}, {"P1": 21, "P2": 18}, "P1"),
        _with_score(_mk_ev(3, 2, "P2", "lift", "back_center"), {"P1": 20, "P2": 18}, {"P1": 21, "P2": 18}, "P1"),
        _with_score(_mk_ev(3, 3, "P1", "smash", "mid_right"), {"P1": 20, "P2": 18}, {"P1": 21, "P2": 18}, "P1"),
    ]
    # R4: PRESSURED_LOSS via prev smash + loser DEFENSIVE_SCRAMBLE on e_last (primary = PREV_SMASH_OR_RUSH)
    #     Also tests SCORE_GAP_UNILATERAL_INFERRED compatibility (score_after=None!)
    r4 = [
        _with_score(_mk_ev(4, 1, "P2", "serve", "front_center"), {"P1": 5, "P2": 5}, None, "P1", ["SCORE_GAP_UNILATERAL_INFERRED"]),
        _with_score(_mk_ev(4, 2, "P1", "smash", "back_left"), {"P1": 5, "P2": 5}, None, "P1", ["SCORE_GAP_UNILATERAL_INFERRED"]),
        _with_score(_mk_ev(4, 3, "P2", "lift", "back_center", h_speed=2.9, h_anchor=(0.5, 1.0)), {"P1": 5, "P2": 5}, None, "P1", ["SCORE_GAP_UNILATERAL_INFERRED"]),
    ]
    # R5: PRESSURED_LOSS via NET_DOMINANCE_FORCED_LIFT ending ON e_last (<= boundary fix!)
    r5 = [
        _with_score(_mk_ev(5, 1, "P2", "net", "front_center"), {"P1": 6, "P2": 5}, {"P1": 7, "P2": 5}, "P1"),
        _with_score(_mk_ev(5, 2, "P1", "net", "front_center"), {"P1": 6, "P2": 5}, {"P1": 7, "P2": 5}, "P1"),
        _with_score(_mk_ev(5, 3, "P2", "lift", "back_center"), {"P1": 6, "P2": 5}, {"P1": 7, "P2": 5}, "P1"),
    ]
    # R6: Loser's OWN smash (OFFENSIVE_PRESSURE on e_last by loser P2) MUST NOT be PRESSURED_LOSS -> TERMINAL_LOSS_UNATTRIBUTED!
    r6 = [
        _with_score(_mk_ev(6, 1, "P2", "serve", "front_center"), {"P1": 7, "P2": 5}, {"P1": 8, "P2": 5}, "P1"),
        _with_score(_mk_ev(6, 2, "P1", "clear", "back_center", v_pre=(0.1, 0.0), v_post=(0.1, 0.0)), {"P1": 7, "P2": 5}, {"P1": 8, "P2": 5}, "P1"),
        _with_score(_mk_ev(6, 3, "P2", "smash", "mid_center", h_speed=1.1, v_pre=(0.1, 0.0), v_post=(0.1, 0.0)), {"P1": 7, "P2": 5}, {"P1": 8, "P2": 5}, "P1"),
    ]
    # R7: n=2 loss -> OUTCOME_ABSTAIN (N2_LOSS_CONSERVATIVE_ABSTAIN)
    r7 = [
        _with_score(_mk_ev(7, 1, "P1", "serve", "front_center"), {"P1": 8, "P2": 5}, {"P1": 9, "P2": 5}, "P1"),
        _with_score(_mk_ev(7, 2, "P2", "net", "front_center"), {"P1": 8, "P2": 5}, {"P1": 9, "P2": 5}, "P1"),
    ]
    # R8: Winner hits clear -> OUTCOME_ABSTAIN (NON_TERMINAL_WINNER_ACTION)
    r8 = [
        _with_score(_mk_ev(8, 1, "P1", "serve", "front_center"), {"P1": 9, "P2": 5}, {"P1": 10, "P2": 5}, "P1"),
        _with_score(_mk_ev(8, 2, "P2", "lift", "back_center"), {"P1": 9, "P2": 5}, {"P1": 10, "P2": 5}, "P1"),
        _with_score(_mk_ev(8, 3, "P1", "clear", "back_center"), {"P1": 9, "P2": 5}, {"P1": 10, "P2": 5}, "P1"),
    ]

    doc = _mk_doc(r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8)
    pat_doc = extract_tactical_patterns(doc)
    res = classify_rally_outcomes(doc, pat_doc, config=OutcomeClassificationConfig())
    by_rid = {r["rally_id"]: r for r in res["rallies"]}

    assert by_rid[1]["outcome_type"] == "SERVICE_FAULT"
    assert by_rid[2]["outcome_type"] == "OUTCOME_ABSTAIN" and by_rid[2]["abstain_reason"] == "N1_SERVER_WIN_NO_ACE"
    assert by_rid[3]["outcome_type"] == "TERMINAL_WINNER"
    assert "CTX_CLUTCH_POINT" in by_rid[3]["fact_tags"] and "CTX_GAME_POINT" in by_rid[3]["fact_tags"]
    assert "CTX_SHORT_RALLY" in by_rid[3]["fact_tags"]
    assert by_rid[4]["outcome_type"] == "PRESSURED_LOSS"
    assert by_rid[4]["primary_attribution"] == "PRESSURED_BY_PREV_SMASH_OR_RUSH"
    assert "PRESSURED_BY_SCRAMBLE" in by_rid[4]["attribution_tags"]
    assert by_rid[5]["outcome_type"] == "PRESSURED_LOSS"
    assert by_rid[5]["primary_attribution"] == "PRESSURED_BY_NET_TRAP"
    assert "DETECTED_SHORT_RALLY" in by_rid[5]["fact_tags"]  # first stroke was net, not serve!
    assert by_rid[6]["outcome_type"] == "TERMINAL_LOSS_UNATTRIBUTED"
    assert by_rid[6]["attribution_tags"] == []
    assert by_rid[7]["outcome_type"] == "OUTCOME_ABSTAIN" and by_rid[7]["abstain_reason"] == "N2_LOSS_CONSERVATIVE_ABSTAIN"
    assert by_rid[8]["outcome_type"] == "OUTCOME_ABSTAIN" and by_rid[8]["abstain_reason"] == "NON_TERMINAL_WINNER_ACTION"

    # Mutually exclusive shares sum to 1.0 across classified rallies (5 classified, 3 abstained)
    assert res["classified_rallies"] == 5
    assert res["abstained_rallies"] == 3
    total_share = sum(v["share_of_classified"] for v in res["outcome_distribution"].values())
    assert abs(total_share - 1.0) < 1e-3

