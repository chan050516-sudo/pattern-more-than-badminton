"""Unit tests for v3.1 Stage 1 three-state shuttle trajectory and singles court geometry."""

import numpy as np

from bti.stage1_perception.anchors import LEFT_ANKLE, RIGHT_ANKLE, estimate_ground_anchor
from bti.stage1_perception.court import (
    CourtCalibration,
    SINGLES_WIDTH_M,
    COURT_LENGTH_M,
    classify_interception_zone,
)
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory


def test_three_state_interpolates_short_midflight_gap() -> None:
    raw = [
        RawShuttleDetection(0, 100.0, 100.0, 0.9),
        RawShuttleDetection(1, 110.0, 100.0, 0.9),
        RawShuttleDetection(2, None, None, 0.1),
        RawShuttleDetection(3, None, None, 0.1),
        RawShuttleDetection(4, 140.0, 100.0, 0.9),
        RawShuttleDetection(5, 150.0, 100.0, 0.9),
    ]
    traj = build_three_state_trajectory(raw, conf_threshold=0.5, max_interp_gap=4)
    assert [p.state for p in traj] == [
        "OBSERVED",
        "OBSERVED",
        "INTERPOLATED",
        "INTERPOLATED",
        "OBSERVED",
        "OBSERVED",
    ]
    assert np.isclose(traj[2].x, 120.0)
    assert np.isclose(traj[3].x, 130.0)


def test_three_state_bans_interpolation_across_hit_window() -> None:
    raw = [
        RawShuttleDetection(10, 100.0, 100.0, 0.9),
        RawShuttleDetection(11, 110.0, 100.0, 0.9),
        RawShuttleDetection(12, None, None, 0.1),
        RawShuttleDetection(13, None, None, 0.1),
        RawShuttleDetection(14, 140.0, 100.0, 0.9),
        RawShuttleDetection(15, 150.0, 100.0, 0.9),
    ]
    traj = build_three_state_trajectory(
        raw,
        conf_threshold=0.5,
        max_interp_gap=4,
        protected_hit_frames=[13],
        hit_window_radius=2,
    )
    assert traj[2].state == "UNKNOWN"
    assert traj[3].state == "UNKNOWN"


def test_three_state_bans_interpolation_on_velocity_reversal() -> None:
    raw = [
        RawShuttleDetection(0, 100.0, 200.0, 0.9),
        RawShuttleDetection(1, 120.0, 200.0, 0.9),  # moving +x
        RawShuttleDetection(2, None, None, 0.05),
        RawShuttleDetection(3, 125.0, 200.0, 0.9),
        RawShuttleDetection(4, 105.0, 200.0, 0.9),  # reversed -x (impact!)
    ]
    traj = build_three_state_trajectory(raw, conf_threshold=0.5, max_interp_gap=4)
    assert traj[2].state == "UNKNOWN"


def test_three_state_leaves_long_gap_unknown() -> None:
    raw = [RawShuttleDetection(0, 100.0, 100.0, 0.9)]
    raw += [RawShuttleDetection(f, None, None, 0.0) for f in range(1, 6)]  # 5-frame gap > 4
    raw.append(RawShuttleDetection(6, 160.0, 100.0, 0.9))
    traj = build_three_state_trajectory(raw, conf_threshold=0.5, max_interp_gap=4)
    assert all(p.state == "UNKNOWN" for p in traj[1:6])


def test_singles_court_roundtrip_and_zones() -> None:
    cal = CourtCalibration.from_doubles_corners(
        top_left=(400.0, 300.0),
        top_right=(880.0, 300.0),
        bottom_left=(250.0, 680.0),
        bottom_right=(1030.0, 680.0),
    )
    px, py = cal.court_to_img(SINGLES_WIDTH_M / 2.0, COURT_LENGTH_M / 2.0)
    xm, ym = cal.img_to_court(px, py)
    assert np.isclose(xm, SINGLES_WIDTH_M / 2.0, atol=1e-3)
    assert np.isclose(ym, COURT_LENGTH_M / 2.0, atol=1e-3)
    assert classify_interception_zone((4.5, 7.5), "player_bottom") == "front_right"
    assert classify_interception_zone((0.8, 12.0), "player_bottom") == "back_left"
    assert classify_interception_zone((2.5, 5.5), "player_top") == "front_center"


def test_three_state_optional_two_frame_glitch_filter() -> None:
    """Two consecutive TrackNet background teleport frames are rejected only when enabled."""
    raw = [
        RawShuttleDetection(0, 200.0, 200.0, 0.9),
        RawShuttleDetection(1, 210.0, 200.0, 0.9),
        RawShuttleDetection(2, 650.0, 500.0, 0.9),  # 2-frame teleport glitch
        RawShuttleDetection(3, 655.0, 502.0, 0.9),  # 2-frame teleport glitch
        RawShuttleDetection(4, 240.0, 200.0, 0.9),
        RawShuttleDetection(5, 250.0, 200.0, 0.9),
    ]
    traj_off = build_three_state_trajectory(raw, conf_threshold=0.5, max_interp_gap=0, reject_two_frame_glitches=False)
    assert traj_off[2].state == "OBSERVED" and traj_off[3].state == "OBSERVED"

    traj_on = build_three_state_trajectory(raw, conf_threshold=0.5, max_interp_gap=0, reject_two_frame_glitches=True)
    assert traj_on[2].state == "UNKNOWN" and traj_on[3].state == "UNKNOWN"
    assert traj_on[1].state == "OBSERVED" and traj_on[4].state == "OBSERVED"


def test_ground_anchor_allows_normal_lunge_and_flags_true_elevation_or_occlusion() -> None:
    cal = CourtCalibration.from_doubles_corners(
        top_left=(400.0, 300.0),
        top_right=(880.0, 300.0),
        bottom_left=(250.0, 680.0),
        bottom_right=(1030.0, 680.0),
    )
    # Normal standing / grounded near-court lunge (elev=0.12*bh, asym=0.20*bh) -> NOT uncertain
    bbox = (600.0, 420.0, 680.0, 600.0)  # bh = 180
    kpts_lunge = np.zeros((17, 3), dtype=np.float32)
    kpts_lunge[LEFT_ANKLE] = [625.0, 578.0, 0.90]   # y2 - ay_low = 22 -> 0.122*bh <= 0.20
    kpts_lunge[RIGHT_ANKLE] = [655.0, 542.0, 0.90]  # |la - ra| = 36 -> 0.20*bh <= 0.26
    _, anc_m, unc, reasons, _ = estimate_ground_anchor(bbox, kpts_lunge, cal)
    assert anc_m != "UNKNOWN"
    assert unc is False and reasons == []

    # True airborne / elevated ankles (elev=0.25*bh > 0.20) -> flagged uncertain
    kpts_air = np.zeros((17, 3), dtype=np.float32)
    kpts_air[LEFT_ANKLE] = [630.0, 555.0, 0.90]
    kpts_air[RIGHT_ANKLE] = [650.0, 550.0, 0.90]
    _, _, unc_air, reasons_air, _ = estimate_ground_anchor(bbox, kpts_air, cal)
    assert unc_air is True and "ANKLES_ELEVATED_IN_BBOX" in reasons_air

    # Severe lower-body occlusion (both ankles invisible) -> flagged uncertain
    kpts_occ = np.zeros((17, 3), dtype=np.float32)
    _, _, unc_occ, reasons_occ, _ = estimate_ground_anchor(bbox, kpts_occ, cal)
    assert unc_occ is True and "LOWER_BODY_OCCLUDED_BBOX_FALLBACK" in reasons_occ


