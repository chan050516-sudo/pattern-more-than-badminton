"""Stage 2 v3.1.1 Tactical IR Compiler (from cached Stage 1 perception + detected hits).

Computes all Phase 1 v3.1.1 fields:
  - Persistent player identity (`hitter_player_id`) + `players` metadata
  - `rally_context` (`game_number`, `is_rally_ending_stroke`, nullable score/winner)
  - 2D geometric observations (`contact_height_rel`, `shuttle_2d_launch_angle_deg`,
    `shuttle_exited_top_frame`) strictly gated on OBSERVED shuttle & visible keypoints
  - Window-smoothed (~0.27s) kinematics (`hitter_speed_at_hit_mps`,
    `opponent_vel_pre_hit_mps`, `opponent_vel_post_hit_mps`) and `shot_direction`
    placed cleanly in `analytics` (returning UNKNOWN whenever anchors are uncertain)
  - Honest Phase 1 `inferred` abstention (`ABSTAIN`, `UNCLASSIFIED_PHASE1`) when no
    Stage 3 classifier is attached yet
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from bti.schemas.tactical_ir import (
    AuditRecord,
    ContactHeightRel,
    EventTiming,
    ExecutionAttributes,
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
from bti.stage1_perception.anchors import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from bti.stage1_perception.court import (
    SINGLES_WIDTH_M,
    classify_interception_zone,
    distance_to_half_court_center_m,
)
from bti.stage1_perception.shuttle import RawShuttleDetection, ShuttlePoint, build_three_state_trajectory
from bti.stage2_events.hit_detector import DetectedHit, HitDetectorConfig, detect_segment_hits
from bti.stage2_events.validator import validate_rally_events


def _compute_contact_height_rel(
    shuttle_pt: ShuttlePoint | None,
    hitter_kpts: np.ndarray | None,
) -> ContactHeightRel:
    """Compare shuttle y vs hitter's visible shoulder and hip y (image coordinates)."""
    if shuttle_pt is None or shuttle_pt.state != "OBSERVED" or shuttle_pt.y is None or hitter_kpts is None:
        return "UNKNOWN"
    sh_ys = [float(hitter_kpts[i, 1]) for i in (LEFT_SHOULDER, RIGHT_SHOULDER) if hitter_kpts[i, 2] >= 0.35]
    hp_ys = [float(hitter_kpts[i, 1]) for i in (LEFT_HIP, RIGHT_HIP) if hitter_kpts[i, 2] >= 0.35]
    if not sh_ys or not hp_ys:
        return "UNKNOWN"
    sh_y = float(np.mean(sh_ys))
    hp_y = float(np.mean(hp_ys))
    if hp_y <= sh_y:
        return "UNKNOWN"
    if shuttle_pt.y < sh_y:
        return "above_shoulder"
    if shuttle_pt.y <= hp_y:
        return "mid_body"
    return "below_hip"


def _compute_2d_launch_angle_deg(
    shuttle_by_f: dict[int, ShuttlePoint],
    hit_frame: int,
    lookahead_frames: int = 5,
) -> float | Literal["UNKNOWN"]:
    """Compute initial outgoing 2D launch elevation angle in [-90, 90] deg from OBSERVED points.

    Positive angle = upward trajectory (clear/lift); negative = downward (smash/drop).
    """
    pts = [
        shuttle_by_f[f]
        for f in range(hit_frame, hit_frame + lookahead_frames + 1)
        if f in shuttle_by_f and shuttle_by_f[f].state == "OBSERVED" and shuttle_by_f[f].x is not None
    ]
    if len(pts) < 2:
        return "UNKNOWN"
    p0, p1 = pts[0], pts[-1]
    assert p0.x is not None and p0.y is not None and p1.x is not None and p1.y is not None
    dx = abs(p1.x - p0.x)
    dy_up = -(p1.y - p0.y)  # positive upward in image coords
    if np.hypot(dx, dy_up) < 4.0:
        return "UNKNOWN"
    return round(float(np.degrees(np.arctan2(dy_up, max(dx, 1e-3)))), 2)


def _compute_exited_top_frame(
    shuttle_by_f: dict[int, ShuttlePoint],
    hit_frame: int,
    next_hit_frame: int | None,
    frame_height_px: int = 720,
) -> bool | Literal["UNKNOWN"]:
    """Detect whether the shuttle exited the top edge of the broadcast frame during this shot's flight."""
    end_f = min(next_hit_frame, hit_frame + 60) if next_hit_frame is not None else hit_frame + 45
    flight = [shuttle_by_f[f] for f in range(hit_frame, end_f + 1) if f in shuttle_by_f]
    obs_flight = [p for p in flight if p.state == "OBSERVED" and p.y is not None]
    if len(obs_flight) < 2:
        return "UNKNOWN"

    top_band_px = 0.085 * frame_height_px  # ~61px on 720p
    for i in range(1, len(flight) - 1):
        cur = flight[i]
        nxt = flight[i + 1]
        prev = flight[i - 1]
        if (
            cur.state == "OBSERVED"
            and cur.y is not None
            and cur.y <= top_band_px
            and nxt.state == "UNKNOWN"
            and prev.state == "OBSERVED"
            and prev.y is not None
            and (cur.y - prev.y) < -2.5
        ):
            return True
    return False


def _compute_shot_direction(
    hitter_anchor: tuple[float, float] | Literal["UNKNOWN"],
    next_opp_anchor: tuple[float, float] | Literal["UNKNOWN"],
) -> ShotDirection:
    """Classify shot lateral direction cleanly in `analytics` (straight / cross_court / center)."""
    if hitter_anchor == "UNKNOWN" or next_opp_anchor == "UNKNOWN":
        return "UNKNOWN"
    hx = hitter_anchor[0]
    rx = next_opp_anchor[0]
    dx = abs(rx - hx)
    if dx >= 1.85:
        return "cross_court"
    if (SINGLES_WIDTH_M / 3.0) <= rx <= (2.0 * SINGLES_WIDTH_M / 3.0) and dx < 1.25:
        return "center"
    return "straight"


def _window_velocity_mps(
    anchors: np.ndarray,
    uncertain: np.ndarray,
    timestamps: np.ndarray,
    idx_start: int,
    idx_end: int,
) -> tuple[float, float] | Literal["UNKNOWN"]:
    """Compute smoothed 2D velocity vector [vx, vy] (m/s) over [idx_start..idx_end].

    Returns UNKNOWN if endpoints are out of bounds, missing, or flagged uncertain.
    """
    n = len(anchors)
    if idx_start < 0 or idx_end >= n or idx_end <= idx_start:
        return "UNKNOWN"
    if uncertain[idx_start] or uncertain[idx_end]:
        return "UNKNOWN"
    p0 = anchors[idx_start]
    p1 = anchors[idx_end]
    if np.isnan(p0[0]) or np.isnan(p1[0]):
        return "UNKNOWN"
    dt = float(timestamps[idx_end] - timestamps[idx_start])
    if dt < 0.05:
        return "UNKNOWN"
    vx = float((p1[0] - p0[0]) / dt)
    vy = float((p1[1] - p0[1]) / dt)
    # Physical sanity cap (badminton burst speed rarely exceeds 9 m/s)
    if float(np.hypot(vx, vy)) > 9.5:
        return "UNKNOWN"
    return (round(vx, 3), round(vy, 3))


def _get_code_revision() -> str:
    """Return short git revision (with `-dirty` suffix if modified) for auditability."""
    try:
        repo_dir = Path(__file__).resolve().parents[3]
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return f"{rev}-dirty" if dirty else rev
    except Exception:
        return "unknown"


def _infer_rally_game_numbers(
    rally_meta: list[tuple[float, float, str]],
    game_split_frames: Sequence[int] | None = None,
    rally_first_frames: Sequence[int] | None = None,
    set_break_gap_sec: float = 95.0,
    unconditional_break_gap_sec: float = 140.0,
) -> list[int]:
    """Infer 1/2/3-set game numbers from explicit split frames or inter-set broadcast breaks.

    Each entry in `rally_meta` is `(first_ts_sec, last_ts_sec, top_player_id)`.
    In BWF singles, set intervals are ~120s+ accompanied by an end-switch (top_player_id flips),
    whereas 11-point mid-game intervals in Sets 1/2 are ~60s with NO end-switch, and the Set 3
    11-point end-switch has a short gap (~15-30s).
    """
    if not rally_meta:
        return []

    if game_split_frames is not None and rally_first_frames is not None:
        splits = sorted(int(f) for f in game_split_frames)
        out: list[int] = []
        for hf in rally_first_frames:
            g = 1
            for sp in splits:
                if hf >= sp:
                    g += 1
            out.append(min(3, g))
        return out

    games: list[int] = [1]
    cur_game = 1
    prev_end_ts = rally_meta[0][1]
    prev_top_pid = rally_meta[0][2]

    for start_ts, end_ts, top_pid in rally_meta[1:]:
        gap = start_ts - prev_end_ts
        known_sides = (top_pid in ("P1", "P2")) and (prev_top_pid in ("P1", "P2"))
        side_switched = known_sides and (top_pid != prev_top_pid)
        if cur_game < 3 and (
            (gap >= set_break_gap_sec and side_switched)
            or (not known_sides and gap >= unconditional_break_gap_sec)
        ):
            cur_game += 1
        games.append(cur_game)
        prev_end_ts = end_ts
        if top_pid in ("P1", "P2"):
            prev_top_pid = top_pid

    return games


def compile_match_tactical_ir(
    match_id: str,
    stage1_cache_dir: str | Path,
    players: dict[str, PlayerInfo] | None = None,
    hit_config: HitDetectorConfig | None = None,
    game_split_frame: int | None = None,
    game_split_frames: Sequence[int] | None = None,
    frame_height_px: int = 720,
) -> tuple[TacticalIRDocument, dict]:
    """Run Stage 2 hit detection, validation, and v3.1.1 compilation across all cached Stage 1 segments."""
    cdir = Path(stage1_cache_dir)
    stage1_index = json.loads((cdir / "stage1_index.json").read_text(encoding="utf-8"))
    cfg = hit_config or HitDetectorConfig()

    all_events: list[StrokeEvent] = []
    global_rally_id = 0
    detected_hit_records: list[dict] = []

    for seg_meta in stage1_index["segments"]:
        npz = np.load(cdir / seg_meta["npz_file"])
        frame_ids = npz["frame_ids"]
        pts_arr = npz["pts"]
        ts_arr = npz["timestamp_sec"]
        top_pres = npz["top_present"]
        top_bbox = npz["top_bbox"]
        top_kpts = npz["top_kpts"]
        top_pconf = npz["top_pose_conf"]
        top_anc = npz["top_anchor_m"]
        top_unc = npz["top_uncertain"]
        bot_pres = npz["bot_present"]
        bot_bbox = npz["bot_bbox"]
        bot_kpts = npz["bot_kpts"]
        bot_pconf = npz["bot_pose_conf"]
        bot_anc = npz["bot_anchor_m"]
        bot_unc = npz["bot_uncertain"]
        sh_x = npz["shuttle_x"]
        sh_y = npz["shuttle_y"]
        sh_c = npz["shuttle_conf"]

        seg_hits = detect_segment_hits(
            frame_ids=frame_ids,
            timestamp_sec=ts_arr,
            shuttle_x=sh_x,
            shuttle_y=sh_y,
            shuttle_conf=sh_c,
            top_present=top_pres,
            top_bbox=top_bbox,
            top_kpts=top_kpts,
            bot_present=bot_pres,
            bot_bbox=bot_bbox,
            bot_kpts=bot_kpts,
            config=cfg,
        )
        if not seg_hits:
            continue

        # Build final v3.1 three-state shuttle trajectory with cross-hit-window interpolation BAN!
        raw_dets = [
            RawShuttleDetection(
                frame_idx=int(frame_ids[i]),
                x=None if np.isnan(sh_x[i]) else float(sh_x[i]),
                y=None if np.isnan(sh_y[i]) else float(sh_y[i]),
                confidence=float(sh_c[i]),
            )
            for i in range(len(frame_ids))
        ]
        hit_frame_list = [h.frame_idx for h in seg_hits]
        shuttle_traj = build_three_state_trajectory(
            raw_dets,
            conf_threshold=cfg.shuttle_conf_thresh,
            max_px_per_frame=cfg.max_px_per_frame,
            max_interp_gap=cfg.max_interp_gap,
            protected_hit_frames=hit_frame_list,
            hit_window_radius=3,
            reject_two_frame_glitches=cfg.reject_two_frame_glitches,
        )
        shuttle_by_f = {p.frame_idx: p for p in shuttle_traj}

        # Group hits by rally_local_id
        rallies_map: dict[int, list[DetectedHit]] = {}
        for h in seg_hits:
            rallies_map.setdefault(h.rally_local_id, []).append(h)

        top_pid = str(seg_meta["top_player_id"])
        bot_pid = str(seg_meta["bottom_player_id"])
        drift_flag = bool(seg_meta["homography_drift_suspected"])
        reid_ambig = bool(seg_meta["reid_ambiguous"])

        for r_lid in sorted(rallies_map.keys()):
            r_hits = rallies_map[r_lid]
            global_rally_id += 1
            rally_events: list[StrokeEvent] = []

            # Detect mid-rally camera cut: last hit occurs right before segment end while shuttle is still active
            last_li = r_hits[-1].local_idx
            cut_mid_rally = bool((len(frame_ids) - 1 - last_li) <= 10 and len(r_hits) >= 2)

            prev_hit_ts: float | None = None
            prev_anchor_by_side: dict[str, tuple[float, float] | None] = {
                "player_top": None,
                "player_bottom": None,
            }

            for s_idx, h in enumerate(r_hits, start=1):
                li = h.local_idx
                hf = h.frame_idx
                win_start = int(frame_ids[max(0, li - 15)])
                win_end = int(frame_ids[min(len(frame_ids) - 1, li + 15)])

                h_side = h.hitter_candidate
                opp_side: Literal["player_top", "player_bottom"] = (
                    "player_top" if h_side == "player_bottom" else "player_bottom"
                )
                h_pid = (
                    bot_pid if h_side == "player_bottom" else (top_pid if h_side == "player_top" else "UNKNOWN")
                )

                h_anc_arr = bot_anc if h_side == "player_bottom" else top_anc
                o_anc_arr = top_anc if h_side == "player_bottom" else bot_anc
                h_unc_arr = bot_unc if h_side == "player_bottom" else top_unc
                o_unc_arr = top_unc if h_side == "player_bottom" else bot_unc
                h_kpt_arr = bot_kpts if h_side == "player_bottom" else top_kpts
                h_pconf_arr = bot_pconf if h_side == "player_bottom" else top_pconf

                h_anchor: tuple[float, float] | Literal["UNKNOWN"] = (
                    "UNKNOWN"
                    if np.isnan(h_anc_arr[li, 0])
                    else (round(float(h_anc_arr[li, 0]), 4), round(float(h_anc_arr[li, 1]), 4))
                )
                o_anchor: tuple[float, float] | Literal["UNKNOWN"] = (
                    "UNKNOWN"
                    if np.isnan(o_anc_arr[li, 0])
                    else (round(float(o_anc_arr[li, 0]), 4), round(float(o_anc_arr[li, 1]), 4))
                )
                anc_uncertain = bool(h_unc_arr[li] or o_unc_arr[li] or h_anchor == "UNKNOWN" or o_anchor == "UNKNOWN")

                sp_hit = shuttle_by_f.get(hf)
                sh_state = sp_hit.state if sp_hit is not None else "UNKNOWN"
                win_pts = [shuttle_by_f[f] for f in range(win_start, win_end + 1) if f in shuttle_by_f]
                obs_ratio = (
                    sum(1 for p in win_pts if p.state == "OBSERVED") / len(win_pts) if win_pts else 0.0
                )

                # Observed 2D motion px/frame around hit
                obs_near = [
                    shuttle_by_f[f]
                    for f in range(hf - 3, hf + 4)
                    if f in shuttle_by_f and shuttle_by_f[f].state == "OBSERVED" and shuttle_by_f[f].x is not None
                ]
                motion_2d: float | Literal["UNKNOWN"] = "UNKNOWN"
                if len(obs_near) >= 2:
                    spds = [
                        float(np.hypot(p2.x - p1.x, p2.y - p1.y)) / (p2.frame_idx - p1.frame_idx)
                        for p1, p2 in zip(obs_near[:-1], obs_near[1:])
                        if p2.frame_idx > p1.frame_idx and p1.x is not None and p2.x is not None and p1.y is not None and p2.y is not None
                    ]
                    if spds:
                        motion_2d = round(float(np.median(spds)), 3)

                # Body-keypoint pose confidence mean over input window
                pconfs = h_pconf_arr[max(0, li - 15) : min(len(frame_ids), li + 16)]
                valid_pconfs = pconfs[pconfs > 0]
                pose_conf_mean = round(float(np.mean(valid_pconfs)), 4) if len(valid_pconfs) > 0 else 0.0

                # Next-stroke opponent anchor -> interception zone & shot_direction
                next_hit = r_hits[s_idx] if s_idx < len(r_hits) else None
                next_opp_anchor: tuple[float, float] | Literal["UNKNOWN"] = "UNKNOWN"
                if next_hit is not None:
                    nli = next_hit.local_idx
                    if not np.isnan(o_anc_arr[nli, 0]):
                        next_opp_anchor = (round(float(o_anc_arr[nli, 0]), 4), round(float(o_anc_arr[nli, 1]), 4))
                interception_zone = classify_interception_zone(next_opp_anchor, opp_side)
                shot_dir = _compute_shot_direction(h_anchor, next_opp_anchor)

                # v3.1.1 2D geometric observations
                contact_h_rel = _compute_contact_height_rel(sp_hit, h_kpt_arr[li])
                launch_angle = _compute_2d_launch_angle_deg(shuttle_by_f, hf, lookahead_frames=5)
                exited_top = _compute_exited_top_frame(
                    shuttle_by_f, hf, next_hit.frame_idx if next_hit else None, frame_height_px=frame_height_px
                )

                # Objective analytics + window-smoothed (~0.27s) kinematics
                prev_o = prev_anchor_by_side.get(opp_side)
                if prev_o is not None and o_anchor != "UNKNOWN":
                    opp_disp: float | Literal["UNKNOWN"] = round(
                        float(np.hypot(o_anchor[0] - prev_o[0], o_anchor[1] - prev_o[1])), 3
                    )
                else:
                    opp_disp = "UNKNOWN"

                dist_center: float | Literal["UNKNOWN"] = (
                    round(distance_to_half_court_center_m(o_anchor, opp_side), 3)
                    if o_anchor != "UNKNOWN"
                    else "UNKNOWN"
                )
                cur_ts = float(ts_arr[li])
                interval_sec: float | Literal["UNKNOWN"] = (
                    round(cur_ts - prev_hit_ts, 3) if prev_hit_ts is not None else "UNKNOWN"
                )

                h_vel = _window_velocity_mps(h_anc_arr, h_unc_arr, ts_arr, li - 4, li + 4)
                h_speed: float | Literal["UNKNOWN"] = (
                    round(float(np.hypot(h_vel[0], h_vel[1])), 3) if h_vel != "UNKNOWN" else "UNKNOWN"
                )
                o_vel_pre = _window_velocity_mps(o_anc_arr, o_unc_arr, ts_arr, li - 8, li)
                o_vel_post = _window_velocity_mps(o_anc_arr, o_unc_arr, ts_arr, li, li + 8)

                if o_anchor != "UNKNOWN":
                    prev_anchor_by_side[opp_side] = o_anchor
                if h_anchor != "UNKNOWN" and h_side != "UNKNOWN":
                    prev_anchor_by_side[h_side] = h_anchor

                # Game number assigned post-loop using full-match inter-set break inference
                game_num: int | None = None

                ev = StrokeEvent(
                    rally_id=global_rally_id,
                    rally_status="COMPLETE",
                    stroke_index=s_idx,
                    rally_context=RallyContext(
                        game_number=game_num,
                        is_rally_ending_stroke=(s_idx == len(r_hits)),
                        score_before=None,
                        score_after=None,
                        rally_winner=None,
                    ),
                    timing=EventTiming(
                        hit_frame=hf,
                        pts=int(pts_arr[li]),
                        timestamp_sec=round(cur_ts, 4),
                        input_frame_range=(win_start, win_end),
                    ),
                    observed=ObservedFacts(
                        hitter_candidate=h_side,
                        hitter_player_id=h_pid,
                        hitter_court_anchor_m=h_anchor,
                        opponent_court_anchor_m=o_anchor,
                        anchor_uncertainty_flag=anc_uncertain,
                        shuttle_state_at_hit=sh_state,
                        shuttle_observed_ratio_window=round(obs_ratio, 4),
                        pose_confidence_mean=pose_conf_mean,
                        observed_2d_motion_px_per_frame=motion_2d,
                        contact_height_rel=contact_h_rel,
                        shuttle_2d_launch_angle_deg=launch_angle,
                        shuttle_exited_top_frame=exited_top,
                        estimated_interception_zone=interception_zone,
                    ),
                    inferred=InferredSemantics(
                        canonical_action="UNKNOWN",
                        raw_18_class_top1="UNCLASSIFIED_PHASE1",
                        action_confidence=None,
                        action_probs=None,
                        prediction_entropy=None,
                        top1_top2_margin=None,
                        inference_status="ABSTAIN",
                        modality_route="abstained",
                        execution=ExecutionAttributes(is_backhand="UNKNOWN", is_aroundhead="UNKNOWN"),
                    ),
                    analytics=ObjectiveAnalytics(
                        opponent_displacement_m=opp_disp,
                        distance_to_geometric_center_m=dist_center,
                        stroke_to_stroke_interval_sec=interval_sec,
                        shot_direction=shot_dir,
                        hitter_speed_at_hit_mps=h_speed,
                        opponent_vel_pre_hit_mps=o_vel_pre,
                        opponent_vel_post_hit_mps=o_vel_post,
                    ),
                    audit=AuditRecord(rule_conflict_flags=[], requires_human_review=False),
                )
                rally_events.append(ev)
                prev_hit_ts = cur_ts

                detected_hit_records.append(
                    {
                        "shot_id": seg_meta["shot_id"],
                        "rally_id": global_rally_id,
                        "stroke_index": s_idx,
                        "hit_frame": hf,
                        "hit_score": h.hit_score,
                        "hitter_candidate": h_side,
                        "hitter_player_id": h_pid,
                    }
                )

            validated_rally = validate_rally_events(
                rally_events,
                homography_drift_suspected=drift_flag,
                reid_ambiguous=reid_ambig,
                cut_mid_rally=cut_mid_rally,
            )
            all_events.extend(validated_rally)

    # Post-pass: assign 1/2/3-set game_number consistently across the entire match
    if all_events:
        rally_order: list[int] = []
        rally_events_map: dict[int, list[StrokeEvent]] = {}
        rally_top_pid: dict[int, str] = {}
        for ev in all_events:
            rid = ev.rally_id
            if rid not in rally_events_map:
                rally_order.append(rid)
                rally_events_map[rid] = []
            rally_events_map[rid].append(ev)
            if ev.observed.hitter_candidate == "player_top" and ev.observed.hitter_player_id in ("P1", "P2"):
                rally_top_pid[rid] = ev.observed.hitter_player_id
            elif ev.observed.hitter_candidate == "player_bottom" and ev.observed.hitter_player_id in ("P1", "P2"):
                rally_top_pid.setdefault(rid, "P2" if ev.observed.hitter_player_id == "P1" else "P1")

        rally_meta = [
            (
                rally_events_map[rid][0].timing.timestamp_sec,
                rally_events_map[rid][-1].timing.timestamp_sec,
                rally_top_pid.get(rid, "UNKNOWN"),
            )
            for rid in rally_order
        ]
        rally_first_frames = [rally_events_map[rid][0].timing.hit_frame for rid in rally_order]
        splits: Sequence[int] | None = (
            game_split_frames
            if game_split_frames is not None
            else ([game_split_frame] if game_split_frame is not None else None)
        )
        inferred_games = _infer_rally_game_numbers(
            rally_meta,
            game_split_frames=splits,
            rally_first_frames=rally_first_frames,
        )
        rid_to_game = dict(zip(rally_order, inferred_games))
        all_events = [
            ev.model_copy(
                update={
                    "rally_context": ev.rally_context.model_copy(
                        update={"game_number": rid_to_game[ev.rally_id]}
                    )
                    if ev.rally_context is not None
                    else RallyContext(game_number=rid_to_game[ev.rally_id])
                }
            )
            for ev in all_events
        ]

    conf_tag = f"conf{int(round(cfg.shuttle_conf_thresh * 100)):03d}"
    doc = TacticalIRDocument(
        pipeline_metadata=PipelineMetadata(
            schema_version="3.1.1",
            match_id=match_id,
            time_base=stage1_index["time_base"],
            court_dimensions_m=(5.18, 13.40),
            players=players or {},
            models=ModelVersions(
                pose="yolov8m-pose",
                shuttle=f"tracknetv3_fp16_{conf_tag}",
                stroke_classifier="none_phase1_abstain",
            ),
            homography_calibration_version=stage1_index["homography_calibration_version"],
            stage2_config=cfg.to_dict(),
            code_revision=_get_code_revision(),
        ),
        events=all_events,
    )

    flag_counts: dict[str, int] = {}
    for ev in all_events:
        for fl in ev.audit.rule_conflict_flags:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1

    compile_stats = {
        "total_rallies": global_rally_id,
        "total_events": len(all_events),
        "incomplete_rallies": len({e.rally_id for e in all_events if e.rally_status == "INCOMPLETE_RALLY"}),
        "requires_human_review_events": sum(1 for e in all_events if e.audit.requires_human_review),
        "requires_human_review_ratio": round(
            sum(1 for e in all_events if e.audit.requires_human_review) / max(1, len(all_events)), 4
        ),
        "conflict_flag_counts": flag_counts,
        "player_id_counts": {
            pid: sum(1 for e in all_events if e.observed.hitter_player_id == pid)
            for pid in sorted({e.observed.hitter_player_id for e in all_events})
        },
        "shuttle_exited_top_true_count": sum(1 for e in all_events if e.observed.shuttle_exited_top_frame is True),
    }
    return doc, compile_stats
