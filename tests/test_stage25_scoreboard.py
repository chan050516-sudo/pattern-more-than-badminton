"""Unit tests for Stage 2.5 Broadcast Scoreboard OCR, Identity Binding, BWF FSM, and Stage 4a Scoring Attribution."""

from __future__ import annotations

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
from bti.stage25_scoreboard import (
    FrameScoreReading,
    RallyWindowInput,
    WindowScoreObservation,
    align_hitter_ids_with_serve_rule,
    build_mid_rally_fallback_timestamps,
    build_rally_sample_plans,
    parse_score_cell_text,
    resolve_row_to_player,
    run_scoring_fsm,
    score_name_match,
    vote_window_readings,
)
from bti.stage4_tactics import analyze_tactical_ir


def _obs(p1: int | None, p2: int | None, *, conf: float = 0.9, cols: int = 1, unstable: bool = False) -> WindowScoreObservation:
    return WindowScoreObservation(
        p1_score=p1,
        p2_score=p2,
        confidence=conf,
        n_valid_frames=4 if not unstable else 1,
        n_total_frames=5,
        game_col_count=cols,
        unstable=unstable,
    )


def test_parse_score_cell_text_handles_homoglyphs_and_bounds() -> None:
    assert parse_score_cell_text("0") == 0
    assert parse_score_cell_text("O") == 0
    assert parse_score_cell_text("l") == 1
    assert parse_score_cell_text("21") == 21
    assert parse_score_cell_text("30") == 30
    assert parse_score_cell_text("31") is None
    assert parse_score_cell_text("AXELSEN") is None


def test_identity_binding_fuzzy_initials_and_graceful_degradation() -> None:
    # Exact surname & initials across Thailand Open and Sudirman Cup styles
    assert score_name_match("AXELSEN", "Viktor Axelsen") >= 0.95
    assert score_name_match("NG K.L.A.", "Ng Ka Long Angus") >= 0.90
    assert score_name_match("CHOU T.C.", "Chou Tien Chen") >= 0.90
    assert score_name_match("MARIN", "Carolina Marin") >= 0.95
    assert score_name_match("KATETHONG", "Supanida Katethong") >= 0.95

    players_m28 = {
        "P1": PlayerInfo(name="Viktor Axelsen", handedness="R"),
        "P2": PlayerInfo(name="Ng Ka Long Angus", handedness="R"),
    }
    # Normal row order
    b1 = resolve_row_to_player(["AXELSEN", "AXELSEN"], ["NG K.L.A.", "NG K.L.A."], players_m28)
    assert b1.bound is True
    assert b1.row_to_player == {0: "P1", 1: "P2"}

    # Reversed row order (never guesses by court half!)
    b2 = resolve_row_to_player(["NG K.L.A.", "NG K.L.A."], ["AXELSEN", "AXELSEN"], players_m28)
    assert b2.bound is True
    assert b2.row_to_player == {0: "P2", 1: "P1"}

    # Unmatched / missing scoreboard -> graceful degradation
    b3 = resolve_row_to_player([], [], players_m28)
    assert b3.bound is False
    assert b3.row_to_player is None
    assert b3.flag == "SCOREBOARD_NOT_DETECTED"

    # Manual CLI override works even when OCR names are absent
    b4 = resolve_row_to_player([], [], players_m28, row0_override="P2")
    assert b4.bound is True
    assert b4.row_to_player == {0: "P2", 1: "P1"}
    assert b4.method == "manual_override"


def test_window_majority_vote_and_mid_window_step_up() -> None:
    r2p = {0: "P1", 1: "P2"}
    # Standard majority vote with 1 noisy frame
    reads = [
        FrameScoreReading(10.0, "A", "B", 5, 1, 0.99, 1),
        FrameScoreReading(11.0, "A", "B", 5, 1, 0.99, 1),
        FrameScoreReading(12.0, "A", "B", 9, 1, 0.70, 1),
        FrameScoreReading(13.0, "A", "B", 5, 1, 0.98, 1),
    ]
    w = vote_window_readings(reads, r2p)
    assert not w.unstable
    assert (w.p1_score, w.p2_score) == (5, 1)
    assert w.confidence == 0.75

    # Mid-window transition: scoreboard updates from (4,1) to (5,1) halfway through post-rally window
    step_reads = [
        FrameScoreReading(10.0, "A", "B", 4, 1, 0.99, 1),
        FrameScoreReading(11.0, "A", "B", 4, 1, 0.99, 1),
        FrameScoreReading(12.0, "A", "B", 4, 1, 0.99, 1),
        FrameScoreReading(13.0, "A", "B", 5, 1, 0.99, 1),
        FrameScoreReading(14.0, "A", "B", 5, 1, 0.99, 1),
    ]
    w2 = vote_window_readings(step_reads, r2p, prefer_late_on_step=True)
    assert not w2.unstable
    assert (w2.p1_score, w2.p2_score) == (5, 1)

    # Mid-window transition with 1 noise frame diluting top-1 ratio below 0.50: still picks late new score!
    noisy_step = [
        FrameScoreReading(10.0, "A", "B", 4, 1, 0.99, 1),
        FrameScoreReading(11.0, "A", "B", 4, 1, 0.99, 1),
        FrameScoreReading(12.0, "A", "B", 9, 9, 0.65, 1),
        FrameScoreReading(13.0, "A", "B", 5, 1, 0.99, 1),
        FrameScoreReading(14.0, "A", "B", 5, 1, 0.99, 1),
    ]
    w2b = vote_window_readings(noisy_step, r2p, prefer_late_on_step=True)
    assert not w2b.unstable
    assert (w2b.p1_score, w2b.p2_score) == (5, 1)

    # Fewer than 2 agreeing frames -> unstable
    bad = [
        FrameScoreReading(10.0, "A", "B", 4, 1, 0.80, 1),
        FrameScoreReading(11.0, "A", "B", 7, 3, 0.80, 1),
        None,
    ]
    w3 = vote_window_readings(bad, r2p)
    assert w3.unstable is True
    assert w3.score is None


def test_fsm_normal_21pt_game_and_set_rollover() -> None:
    # Complete Game 1 to 21-19 -> set rollover -> Game 2 0-0 -> 0-1 -> 1-1
    inputs: list[RallyWindowInput] = []
    p1, p2 = 0, 0
    rid = 1
    # Alternate to 19-19, then P1 wins 20-19 and 21-19
    for step in range(19):
        p1 += 1
        inputs.append(RallyWindowInput(rid, before_obs=_obs(0, 0) if rid == 1 else None, after_obs=_obs(p1, p2, cols=1)))
        rid += 1
        p2 += 1
        inputs.append(RallyWindowInput(rid, after_obs=_obs(p1, p2, cols=1)))
        rid += 1
    # 20-19, 21-19
    inputs.append(RallyWindowInput(rid, after_obs=_obs(20, 19, cols=1)))
    rid += 1
    inputs.append(RallyWindowInput(rid, after_obs=_obs(21, 19, cols=1)))
    rid += 1
    # Game 2 after set break
    inputs.append(RallyWindowInput(rid, before_obs=_obs(0, 0, cols=2), after_obs=_obs(0, 1, cols=2)))
    rid += 1
    inputs.append(RallyWindowInput(rid, after_obs=_obs(1, 1, cols=2)))

    out = run_scoring_fsm(inputs)
    assert len(out) == len(inputs)
    assert all(not r.score_sync_flags for r in out)
    # Last rally of Game 1
    g1_last = out[-3]
    assert g1_last.game_number == 1
    assert g1_last.score_before == {"P1": 20, "P2": 19}
    assert g1_last.score_after == {"P1": 21, "P2": 19}
    assert g1_last.rally_winner == "P1"
    # First rally of Game 2
    g2_first = out[-2]
    assert g2_first.game_number == 2
    assert g2_first.score_before == {"P1": 0, "P2": 0}
    assert g2_first.score_after == {"P1": 0, "P2": 1}
    assert g2_first.rally_winner == "P2"


def test_fsm_deuce_to_30_cap_and_immediate_zero_rollover() -> None:
    # Start at 20-20 -> advance to 29-29 -> P2 wins 30-29 -> next game starts 1-0
    inputs = [
        RallyWindowInput(1, before_obs=_obs(20, 20), after_obs=_obs(21, 20)),
        RallyWindowInput(2, after_obs=_obs(21, 21)),
        RallyWindowInput(3, after_obs=_obs(22, 21)),
        RallyWindowInput(4, after_obs=_obs(22, 22)),
    ]
    # Fast-forward cleanly to 29-29
    rid = 5
    for s in range(23, 30):
        inputs.append(RallyWindowInput(rid, after_obs=_obs(s, s - 1)))
        rid += 1
        inputs.append(RallyWindowInput(rid, after_obs=_obs(s, s)))
        rid += 1
    # 29-29 -> 29-30 (P2 wins cap)
    inputs.append(RallyWindowInput(rid, after_obs=_obs(29, 30)))
    rid += 1
    # Immediately next rally is Game 2 1-0 without explicit before_obs
    inputs.append(RallyWindowInput(rid, after_obs=_obs(1, 0, cols=2)))

    out = run_scoring_fsm(inputs)
    assert all(not r.score_sync_flags for r in out)
    cap_r = out[-2]
    assert cap_r.game_number == 1
    assert cap_r.score_after == {"P1": 29, "P2": 30}
    assert cap_r.rally_winner == "P2"
    g2_r = out[-1]
    assert g2_r.game_number == 2
    assert g2_r.score_before == {"P1": 0, "P2": 0}
    assert g2_r.score_after == {"P1": 1, "P2": 0}
    assert g2_r.rally_winner == "P1"

    # Also verify 20-14 -> immediate (0, 0) rollover uniquely infers P1 won 21-14
    # and a spurious col=3 right at the start of Game 2 (score 1-0 / 2-0) NEVER double-increments to Game 3!
    roll = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(19, 14), after_obs=_obs(20, 14)),
        RallyWindowInput(2, after_obs=_obs(0, 0, cols=2)),
        RallyWindowInput(3, before_obs=_obs(0, 0, cols=2), after_obs=_obs(0, 1, cols=2)),
        RallyWindowInput(4, before_obs=_obs(0, 1, cols=3), after_obs=_obs(1, 1, cols=3)),
    ])
    assert roll[1].game_number == 1
    assert roll[1].score_after == {"P1": 21, "P2": 14}
    assert roll[1].rally_winner == "P1"
    assert roll[2].game_number == 2
    assert roll[2].rally_winner == "P2"
    assert roll[3].game_number == 2  # MUST NOT jump to Game 3!
    assert roll[3].rally_winner == "P1"


def test_fsm_missed_rally_reanchor_and_single_glitch_rejection() -> None:
    # Scenario A1: Confirmed unilateral +2 gap (8-10 -> 10-10 -> 10-11): 100% deterministic P1 winner!
    res_uni2 = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(8, 9), after_obs=_obs(8, 10)),
        RallyWindowInput(2, after_obs=_obs(10, 10)),  # missed rally; only P1 scored (+2, 0)
        RallyWindowInput(3, after_obs=_obs(10, 11)),  # confirms anchor 10-10 -> 10-11 (P2)
    ])
    assert res_uni2[0].rally_winner == "P2"
    assert res_uni2[1].rally_winner == "P1"
    assert res_uni2[1].score_sync_flags == ["SCORE_GAP_UNILATERAL_INFERRED"]
    assert res_uni2[2].score_before == {"P1": 10, "P2": 10}
    assert res_uni2[2].score_after == {"P1": 10, "P2": 11}
    assert res_uni2[2].rally_winner == "P2"
    assert res_uni2[2].score_sync_flags == []

    # Scenario A2: Confirmed unilateral +3 gap (8-10 -> 11-10 -> 12-10): 100% deterministic P1 winner!
    res_uni3 = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(8, 9), after_obs=_obs(8, 10)),
        RallyWindowInput(2, after_obs=_obs(11, 10)),
        RallyWindowInput(3, after_obs=_obs(12, 10)),
    ])
    assert res_uni3[1].rally_winner == "P1"
    assert res_uni3[1].score_sync_flags == ["SCORE_GAP_UNILATERAL_INFERRED"]
    assert res_uni3[2].rally_winner == "P1"
    assert res_uni3[2].score_sync_flags == []

    # Scenario A3: Mixed gap (9-7 -> 10-8 -> 11-8, both scored +1/+1): MUST remain UNKNOWN!
    res_mixed = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(8, 7), after_obs=_obs(9, 7)),
        RallyWindowInput(2, after_obs=_obs(10, 8)),  # ambiguous who won this rally
        RallyWindowInput(3, after_obs=_obs(11, 8)),  # cleanly re-anchored 10-8 -> 11-8
    ])
    assert res_mixed[1].rally_winner == "UNKNOWN"
    assert res_mixed[1].score_sync_flags == ["SCORE_GAP_REANCHORED"]
    assert res_mixed[2].score_before == {"P1": 10, "P2": 8}
    assert res_mixed[2].score_after == {"P1": 11, "P2": 8}
    assert res_mixed[2].rally_winner == "P1"
    assert res_mixed[2].score_sync_flags == []

    # Scenario B: Single-window OCR glitch (10-8 -> 12-8 glitch -> 11-8) MUST NOT backfill or corrupt state!
    res_glitch = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(9, 8), after_obs=_obs(10, 8)),
        RallyWindowInput(2, after_obs=_obs(12, 8)),  # bogus 1-window OCR misread
        RallyWindowInput(3, after_obs=_obs(11, 8)),  # clean +1 from reliable 10-8
    ])
    assert res_glitch[1].rally_winner == "UNKNOWN"
    assert res_glitch[2].score_before == {"P1": 10, "P2": 8}
    assert res_glitch[2].score_after == {"P1": 11, "P2": 8}
    assert res_glitch[2].rally_winner == "P1"
    assert res_glitch[2].score_sync_flags == []

    # Scenario C: Illegal decrease / >30 score triggers SCORE_SYNC_CONFLICT and recovers cleanly
    res_conf = run_scoring_fsm([
        RallyWindowInput(1, before_obs=_obs(10, 8), after_obs=_obs(11, 8)),
        RallyWindowInput(2, after_obs=_obs(35, 8)),  # impossible >30 -> conflict
        RallyWindowInput(3, after_obs=_obs(12, 8)),  # resumes cleanly from 11-8
    ])
    assert "SCORE_SYNC_CONFLICT" in res_conf[1].score_sync_flags
    assert res_conf[1].rally_winner == "UNKNOWN"
    assert res_conf[2].rally_winner == "P1"
    assert res_conf[2].score_after == {"P1": 12, "P2": 8}


def _mk_scored_ev(
    rally_id: int,
    stroke_idx: int,
    pid: str,
    action: str,
    *,
    sb: dict[str, int] | None = None,
    sa: dict[str, int] | None = None,
    winner: str | None = None,
    sync_flags: list[str] | None = None,
) -> StrokeEvent:
    hf = rally_id * 1000 + stroke_idx * 25
    probs = {k: 0.02 for k in ("serve", "clear", "smash", "drop", "drive_push", "lift", "net", "rush")}
    probs[action] = 0.86
    return StrokeEvent(
        rally_id=rally_id,
        rally_status="COMPLETE",
        stroke_index=stroke_idx,
        rally_context=RallyContext(
            game_number=1,
            is_rally_ending_stroke=False,
            score_before=sb,
            score_after=sa,
            rally_winner=winner,  # type: ignore[arg-type]
            score_confidence=0.95 if winner in ("P1", "P2") else None,
            score_sync_flags=sync_flags or [],
        ),
        timing=EventTiming(hit_frame=hf, pts=hf * 512, timestamp_sec=round(hf / 30.0, 3), input_frame_range=(hf - 15, hf + 15)),
        observed=ObservedFacts(
            hitter_candidate="player_bottom" if pid == "P1" else "player_top",
            hitter_player_id=pid,
            hitter_court_anchor_m=(2.5, 10.0 if pid == "P1" else 3.0),
            opponent_court_anchor_m=(2.5, 3.0 if pid == "P1" else 10.0),
            anchor_uncertainty_flag=False,
            shuttle_state_at_hit="OBSERVED",
            shuttle_observed_ratio_window=0.9,
            pose_confidence_mean=0.92,
            observed_2d_motion_px_per_frame=18.0,
            contact_height_rel="above_shoulder",
            shuttle_2d_launch_angle_deg=-25.0,
            shuttle_exited_top_frame=False,
            estimated_interception_zone="mid_center",
        ),
        inferred=InferredSemantics(
            canonical_action=action,  # type: ignore[arg-type]
            raw_18_class_top1=action,
            action_confidence=0.86,
            action_probs=probs,
            prediction_entropy=0.45,
            top1_top2_margin=0.84,
            inference_status="ACCEPTED",
            modality_route="dual_stream",
            execution=ExecutionAttributes(is_backhand=False, is_aroundhead=False),
        ),
        analytics=ObjectiveAnalytics(
            opponent_displacement_m=2.2,
            distance_to_geometric_center_m=1.2,
            stroke_to_stroke_interval_sec=0.75,
            shot_direction="straight",
            hitter_speed_at_hit_mps=1.3,
            opponent_vel_pre_hit_mps=(1.5, 0.0),
            opponent_vel_post_hit_mps=(-1.5, 0.0),
        ),
        audit=AuditRecord(rule_conflict_flags=[], requires_human_review=False),
    )


def test_stage4_scoring_attribution_and_null_when_unscored() -> None:
    meta = PipelineMetadata(
        schema_version="3.1.1",
        match_id="test_score_attr",
        time_base="1/15360",
        court_dimensions_m=(5.18, 13.40),
        players={
            "P1": PlayerInfo(name="Viktor Axelsen", handedness="R"),
            "P2": PlayerInfo(name="Ng Ka Long Angus", handedness="R"),
        },
        models=ModelVersions(pose="yolo", shuttle="tnv3", stroke_classifier="dual_bigru"),
        homography_calibration_version="v1",
    )
    # 1. Unscored IR -> scoring_attribution is None
    unscored_doc = TacticalIRDocument(pipeline_metadata=meta, events=[_mk_scored_ev(1, 1, "P1", "smash")])
    assert analyze_tactical_ir(unscored_doc)["scoring_attribution"] is None

    # 2. Scored IR: Rally 1 (regular 10-8 -> 11-8, P1 wins on smash->net->rush),
    #    Rally 2 (clutch 19-18 -> 19-19, P2 wins), Rally 3 (conflict flagged -> MUST be excluded!)
    events = [
        _mk_scored_ev(1, 1, "P1", "smash", sb={"P1": 10, "P2": 8}, sa={"P1": 11, "P2": 8}, winner="P1"),
        _mk_scored_ev(1, 2, "P2", "net", sb={"P1": 10, "P2": 8}, sa={"P1": 11, "P2": 8}, winner="P1"),
        _mk_scored_ev(1, 3, "P1", "rush", sb={"P1": 10, "P2": 8}, sa={"P1": 11, "P2": 8}, winner="P1"),
        _mk_scored_ev(2, 1, "P1", "lift", sb={"P1": 19, "P2": 18}, sa={"P1": 19, "P2": 19}, winner="P2"),
        _mk_scored_ev(2, 2, "P2", "smash", sb={"P1": 19, "P2": 18}, sa={"P1": 19, "P2": 19}, winner="P2"),
        _mk_scored_ev(
            3, 1, "P1", "clear",
            sb={"P1": 19, "P2": 19}, sa={"P1": 20, "P2": 19}, winner="P1",
            sync_flags=["SCORE_SYNC_CONFLICT"],
        ),
    ]
    doc = TacticalIRDocument(pipeline_metadata=meta, events=events)
    sa = analyze_tactical_ir(doc)["scoring_attribution"]
    assert sa is not None
    assert sa["total_rallies"] == 3
    assert sa["valid_scored_clean_rallies"] == 2  # Rally 3 gated out!
    assert sa["scored_rally_coverage"] == round(2 / 3, 4)
    # P1 won Rally 1 with SMASH_AND_FOLLOW
    assert sa["pattern_win_rate"]["SMASH_AND_FOLLOW"]["P1"]["support_n"] == 1
    assert sa["pattern_win_rate"]["SMASH_AND_FOLLOW"]["P1"]["win_rate"] == 1.0
    # Clutch bucket has Rally 2 (19-18), Regular bucket has Rally 1 (10-8)
    assert sa["clutch_vs_regular"]["clutch_ge18"]["support_rallies_n"] == 1
    assert sa["clutch_vs_regular"]["clutch_ge18"]["p2_wins"] == 1
    assert sa["clutch_vs_regular"]["regular_lt18"]["support_rallies_n"] == 1
    assert sa["clutch_vs_regular"]["regular_lt18"]["p1_wins"] == 1


def test_dual_segment_gap_sampling_and_lazy_mid_rally_fallback() -> None:
    meta = PipelineMetadata(
        schema_version="3.1.1",
        match_id="test_dual_seg",
        time_base="1/15360",
        court_dimensions_m=(5.18, 13.40),
        players={"P1": PlayerInfo(name="A"), "P2": PlayerInfo(name="B")},
        models=ModelVersions(pose="yolo", shuttle="tnv3", stroke_classifier="dual_bigru"),
        homography_calibration_version="v1",
    )
    # Rally 1: 10.0s -> 18.0s, Rally 2: 43.0s -> 51.0s (25s gap > 12s!)
    e1a = _mk_scored_ev(1, 1, "P1", "serve")
    e1a.timing.timestamp_sec = 10.0
    e1b = _mk_scored_ev(1, 2, "P2", "lift")
    e1b.timing.timestamp_sec = 18.0
    e2a = _mk_scored_ev(2, 1, "P1", "serve")
    e2a.timing.timestamp_sec = 43.0
    e2b = _mk_scored_ev(2, 2, "P2", "smash")
    e2b.timing.timestamp_sec = 51.0

    doc = TacticalIRDocument(pipeline_metadata=meta, events=[e1a, e1b, e2a, e2b])
    plans = build_rally_sample_plans(doc)
    assert len(plans) == 2
    # Head timestamps near end_ts=18.0 AND tail timestamps near next_start=43.0 (no 12s cutoff!)
    assert 18.0 in plans[0].after_timestamps_sec
    assert 22.5 in plans[0].after_timestamps_sec
    assert 39.0 in plans[0].after_timestamps_sec
    assert 43.0 in plans[0].after_timestamps_sec

    # Lazy mid-rally fallback returns 2-3 timestamps inside (start+1.8, end-0.3)
    fb = build_mid_rally_fallback_timestamps(plans[0])
    assert 2 <= len(fb) <= 3
    assert all(11.8 <= t <= 17.7 for t in fb)


def test_align_hitter_ids_with_serve_rule_fixes_global_inversion() -> None:
    meta = PipelineMetadata(
        schema_version="3.1.1",
        match_id="test_serve_align",
        time_base="1/15360",
        court_dimensions_m=(5.18, 13.40),
        players={"P1": PlayerInfo(name="Marin"), "P2": PlayerInfo(name="Katethong")},
        models=ModelVersions(pose="yolo", shuttle="tnv3", stroke_classifier="dual_bigru"),
        homography_calibration_version="v1",
    )
    # 6 consecutive rallies where winner is P1, P1, P2, P1, P2, P1,
    # but Stage 1 inverted hitter_player_id so next rally's server is ALWAYS the opposite ID!
    winners = ["P1", "P1", "P2", "P1", "P2", "P1"]
    evs: list[StrokeEvent] = []
    for idx, w in enumerate(winners, start=1):
        # Inverted server for rally `idx`: opposite of previous rally's winner
        prev_w = winners[idx - 2] if idx >= 2 else "P1"
        inv_srv = "P2" if prev_w == "P1" else "P1"
        evs.append(_mk_scored_ev(idx, 1, inv_srv, "serve", sb={"P1": idx, "P2": 0}, sa={"P1": idx + 1, "P2": 0}, winner=w))

    doc = TacticalIRDocument(pipeline_metadata=meta, events=evs)
    res = align_hitter_ids_with_serve_rule(doc)
    assert res["serve_pairs_checked"] == 5
    assert res["agreement_before"] == 0.0
    assert res["agreement_after"] == 1.0
    assert res["hitter_pid_swapped"] is True
    # Running a second time is a no-op (already aligned!)
    res2 = align_hitter_ids_with_serve_rule(doc)
    assert res2["hitter_pid_swapped"] is False
    assert res2["agreement_before"] == 1.0
