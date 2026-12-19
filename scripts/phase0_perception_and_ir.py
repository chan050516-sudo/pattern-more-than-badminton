"""Phase 0.4–0.6 Script: Baseline Perception Audit (YOLOv8-Pose & TrackNetV3) + Single-Rally v3.1 IR.

Runs on Match 28 (Axelsen vs Ng Ka Long, YONEX Thailand Open 2021 Finals) across 6 clean
Set 1 rallies (Rallies 1, 3, 4, 7, 9, 13; 68 strokes total):
  1. Benchmarks YOLOv8m-pose and YOLOv8s-pose (FPS, VRAM, 2-player lock rate, 5.18x13.4m anchor
     error vs ShuttleSet player_location_x/y, and stationary frame-to-frame anchor jitter).
  2. Runs TrackNetV3 (TrackNet_best.pt) with raw continuous confidence extraction and sweeps
     confidence thresholds (0.3, 0.5, 0.7) under v3.1 three-state + hit-window no-interp rules.
  3. Compiles Rally 1 (17 strokes) into a strictly validated v3.1 `match_tactical_ir.json`.
  4. Renders `rally1_debug.mp4` (singles lines + skeletons + 3-state shuttle + 2D court radar)
     and high-res verification strips for manual visual inspection.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from bti.io.video_reader import build_frame_pts_index
from bti.schemas import (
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
    map_shuttleset_to_canonical,
)
from bti.stage1_perception.anchors import (
    PlayerObservation,
    select_singles_players,
    smooth_court_anchors,
)
from bti.stage1_perception.court import (
    CourtCalibration,
    classify_interception_zone,
    distance_to_half_court_center_m,
    render_2d_court_radar,
)
from bti.stage1_perception.shuttle import (
    RawShuttleDetection,
    ShuttlePoint,
    build_three_state_trajectory,
)
from bti.stage1_perception.tracknet_runner import TrackNetV3Runner

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = REPO_ROOT / "data/raw/match28_axelsen_ng_thailand_open_2021_finals.mp4"
SET1_CSV = (
    REPO_ROOT
    / "third_party/CoachAI-Projects/ShuttleSet/set/"
    "Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals/set1.csv"
)
TRACKNET_CKPT = REPO_ROOT / "weights/tracknetv3/ckpts/TrackNet_best.pt"
TRACKNET_REPO = REPO_ROOT / "third_party/TrackNetV3"
YOLO_M_PATH = REPO_ROOT / "weights/yolov8m-pose.pt"
YOLO_S_PATH = REPO_ROOT / "weights/yolov8s-pose.pt"
OUT_DIR = REPO_ROOT / "outputs/phase0_audit"

# Match 28 outer doubles corners from ShuttleSet homography.csv (verified visually in Step 0.4)
MATCH28_DOUBLES_CORNERS = (
    (412.2, 302.6),  # top-left
    (863.8, 300.8),  # top-right
    (289.4, 660.4),  # bottom-left
    (989.0, 658.6),  # bottom-right
)
SAMPLE_RALLIES = [1, 3, 4, 7, 9, 13]
PAD_FRAMES = 20

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def decode_frame_range(
    video_path: Path,
    pts_index: list,
    start_f: int,
    end_f: int,
) -> tuple[list[int], list[np.ndarray]]:
    """Decode contiguous exact-PTS frame range [start_f, end_f] inclusive."""
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}
    frames_map: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        seek_pts = pts_index[max(0, start_f - 15)].pts
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            fidx = pts_to_idx.get(int(frame.pts))
            if fidx is None:
                continue
            if start_f <= fidx <= end_f:
                frames_map[fidx] = frame.to_ndarray(format="bgr24")
            if fidx > end_f:
                break
    ordered_ids = sorted(frames_map.keys())
    return ordered_ids, [frames_map[i] for i in ordered_ids]


def draw_skeleton(img: np.ndarray, obs: PlayerObservation | None, color: tuple[int, int, int]) -> None:
    if obs is None:
        return
    kpts = obs.keypoints_xyc
    for a, b in SKELETON_EDGES:
        if kpts[a, 2] > 0.35 and kpts[b, 2] > 0.35:
            p1 = (int(kpts[a, 0]), int(kpts[a, 1]))
            p2 = (int(kpts[b, 0]), int(kpts[b, 1]))
            cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    for k in range(len(kpts)):
        if kpts[k, 2] > 0.35:
            cv2.circle(img, (int(kpts[k, 0]), int(kpts[k, 1])), 3, color, -1, cv2.LINE_AA)
    if obs.anchor_px is not None:
        ac = (0, 165, 255) if obs.anchor_uncertainty_flag else (0, 255, 255)
        cv2.circle(img, (int(obs.anchor_px[0]), int(obs.anchor_px[1])), 6, ac, -1, cv2.LINE_AA)
        cv2.circle(img, (int(obs.anchor_px[0]), int(obs.anchor_px[1])), 6, (0, 0, 0), 1, cv2.LINE_AA)


def run_yolo_on_frames(
    model_path: Path,
    frames_bgr: list[np.ndarray],
    calibration: CourtCalibration,
    batch_size: int = 8,
) -> tuple[list[PlayerObservation | None], list[PlayerObservation | None], dict]:
    """Run YOLOv8-Pose on frames and return smoothed (top_obs, bot_obs, perf_stats)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(model_path))
    top_raw: list[PlayerObservation | None] = []
    bot_raw: list[PlayerObservation | None] = []

    t0 = time.perf_counter()
    for i in range(0, len(frames_bgr), batch_size):
        batch = frames_bgr[i : i + batch_size]
        results = model.predict(batch, verbose=False, conf=0.25, imgsz=640, device=0 if torch.cuda.is_available() else "cpu")
        for res in results:
            if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                top_raw.append(None)
                bot_raw.append(None)
                continue
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            kpts = res.keypoints.data.detach().cpu().numpy()  # (N, 17, 3)
            picked = select_singles_players(boxes, kpts, calibration)
            top_raw.append(picked["player_top"])
            bot_raw.append(picked["player_bottom"])
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
    )

    top_sm = smooth_court_anchors(top_raw, window=5)
    bot_sm = smooth_court_anchors(bot_raw, window=5)

    # Compute raw vs smoothed frame-to-frame anchor jitter (median step in meters)
    def _jitter(obs_list: list[PlayerObservation | None]) -> float:
        steps = []
        for a, b in zip(obs_list[:-1], obs_list[1:]):
            if a and b and a.anchor_court_m != "UNKNOWN" and b.anchor_court_m != "UNKNOWN":
                steps.append(float(np.hypot(b.anchor_court_m[0] - a.anchor_court_m[0], b.anchor_court_m[1] - a.anchor_court_m[1])))
        return round(float(np.median(steps)), 4) if steps else -1.0

    stats = {
        "model": model_path.name,
        "frames": len(frames_bgr),
        "elapsed_sec": round(elapsed, 3),
        "fps": round(len(frames_bgr) / max(1e-6, elapsed), 2),
        "peak_cuda_mem_mb": peak_vram_mb,
        "both_players_locked_rate": round(
            sum(1 for a, b in zip(top_sm, bot_sm) if a is not None and b is not None) / max(1, len(frames_bgr)),
            4,
        ),
        "top_mean_pose_conf": round(
            float(np.mean([o.pose_confidence_mean for o in top_sm if o is not None])), 4
        ),
        "bot_mean_pose_conf": round(
            float(np.mean([o.pose_confidence_mean for o in bot_sm if o is not None])), 4
        ),
        "anchor_uncertain_rate": round(
            sum(
                1
                for o in (top_sm + bot_sm)
                if o is not None and o.anchor_uncertainty_flag
            )
            / max(1, sum(1 for o in (top_sm + bot_sm) if o is not None)),
            4,
        ),
        "median_step_raw_top_m": _jitter(top_raw),
        "median_step_smooth_top_m": _jitter(top_sm),
        "median_step_raw_bot_m": _jitter(bot_raw),
        "median_step_smooth_bot_m": _jitter(bot_sm),
    }
    return top_sm, bot_sm, stats


def compile_rally_to_v31_ir(
    rally_id: int,
    rally_df: pd.DataFrame,
    frame_ids: list[int],
    pts_index: list,
    time_base: str,
    top_obs: list[PlayerObservation | None],
    bot_obs: list[PlayerObservation | None],
    shuttle_traj: list[ShuttlePoint],
    calibration: CourtCalibration,
) -> TacticalIRDocument:
    """Compile one rally into a strictly validated v3.1 `TacticalIRDocument`."""
    idx_to_local = {fid: i for i, fid in enumerate(frame_ids)}
    shuttle_by_f = {p.frame_idx: p for p in shuttle_traj}

    events: list[StrokeEvent] = []
    rally_rows = rally_df.sort_values("ball_round").reset_index(drop=True)

    prev_hitter: str | None = None
    prev_hit_ts: float | None = None
    prev_opp_anchor_by_side: dict[str, tuple[float, float] | None] = {
        "player_top": None,
        "player_bottom": None,
    }

    for row_i, row in rally_rows.iterrows():
        hf = int(float(row["frame_num"]))
        stroke_idx = int(float(row["ball_round"]))
        fi = pts_index[hf]
        local_i = idx_to_local[hf]
        win_start = max(frame_ids[0], hf - 15)
        win_end = min(frame_ids[-1], hf + 15)

        t_obs = top_obs[local_i]
        b_obs = bot_obs[local_i]

        # Determine hitter side from ShuttleSet player_location_y (in Phase 0 oracle check)
        # Note: y > ~430 px is bottom half, y < ~430 px is top half
        p_loc_y = float(row["player_location_y"]) if pd.notna(row["player_location_y"]) else None
        if p_loc_y is not None:
            hitter_side: Literal["player_top", "player_bottom", "UNKNOWN"] = (
                "player_bottom" if p_loc_y >= 430.0 else "player_top"
            )
        else:
            hitter_side = "UNKNOWN"

        opp_side: Literal["player_top", "player_bottom"] = (
            "player_top" if hitter_side == "player_bottom" else "player_bottom"
        )
        h_obs = b_obs if hitter_side == "player_bottom" else t_obs
        o_obs = t_obs if hitter_side == "player_bottom" else b_obs

        hitter_anchor = h_obs.anchor_court_m if h_obs is not None else "UNKNOWN"
        opp_anchor = o_obs.anchor_court_m if o_obs is not None else "UNKNOWN"
        anchor_uncertain = bool(
            (h_obs is None or h_obs.anchor_uncertainty_flag)
            or (o_obs is None or o_obs.anchor_uncertainty_flag)
        )

        # Shuttle state at hit and observed ratio in input window
        sp_hit = shuttle_by_f.get(hf)
        shuttle_state = sp_hit.state if sp_hit is not None else "UNKNOWN"
        win_pts = [shuttle_by_f[f] for f in range(win_start, win_end + 1) if f in shuttle_by_f]
        obs_ratio = (
            sum(1 for p in win_pts if p.state == "OBSERVED") / len(win_pts) if win_pts else 0.0
        )

        # Observed 2D shuttle motion around hit (px/frame from adjacent OBSERVED points)
        motion_2d: float | Literal["UNKNOWN"] = "UNKNOWN"
        obs_nearby = [
            p for p in [shuttle_by_f.get(f) for f in range(hf - 3, hf + 4)]
            if p is not None and p.state == "OBSERVED" and p.x is not None and p.y is not None
        ]
        if len(obs_nearby) >= 2:
            speeds = []
            for p1, p2 in zip(obs_nearby[:-1], obs_nearby[1:]):
                dt = p2.frame_idx - p1.frame_idx
                if dt > 0:
                    speeds.append(float(np.hypot(p2.x - p1.x, p2.y - p1.y)) / dt)
            if speeds:
                motion_2d = round(float(np.median(speeds)), 3)

        # Pose confidence mean over window for hitter
        pose_confs = []
        for f in range(win_start, win_end + 1):
            li = idx_to_local.get(f)
            if li is None:
                continue
            cand = bot_obs[li] if hitter_side == "player_bottom" else top_obs[li]
            if cand is not None:
                pose_confs.append(cand.pose_confidence_mean)
        pose_conf_mean = round(float(np.mean(pose_confs)), 4) if pose_confs else 0.0

        # Estimated interception zone = opponent's anchor at NEXT stroke (if exists)
        if row_i + 1 < len(rally_rows):
            next_hf = int(float(rally_rows.iloc[row_i + 1]["frame_num"]))
            next_li = idx_to_local.get(next_hf)
            next_opp_obs = (
                (top_obs[next_li] if opp_side == "player_top" else bot_obs[next_li])
                if next_li is not None
                else None
            )
            next_opp_anchor = next_opp_obs.anchor_court_m if next_opp_obs is not None else "UNKNOWN"
            interception_zone = classify_interception_zone(next_opp_anchor, opp_side)
        else:
            interception_zone = "UNKNOWN"

        # Objective spatial/temporal analytics
        # 1. Opponent displacement from previous stroke to this stroke (or from this to next)
        prev_o = prev_opp_anchor_by_side.get(opp_side)
        if prev_o is not None and opp_anchor != "UNKNOWN":
            opp_disp: float | Literal["UNKNOWN"] = round(
                float(np.hypot(opp_anchor[0] - prev_o[0], opp_anchor[1] - prev_o[1])), 3
            )
        else:
            opp_disp = "UNKNOWN"

        dist_center: float | Literal["UNKNOWN"] = (
            round(distance_to_half_court_center_m(opp_anchor, opp_side), 3)
            if opp_anchor != "UNKNOWN"
            else "UNKNOWN"
        )
        interval_sec: float | Literal["UNKNOWN"] = (
            round(fi.timestamp_sec - prev_hit_ts, 3) if prev_hit_ts is not None else "UNKNOWN"
        )

        # Update trackers for next stroke
        if opp_anchor != "UNKNOWN":
            prev_opp_anchor_by_side[opp_side] = opp_anchor
        if hitter_anchor != "UNKNOWN" and hitter_side != "UNKNOWN":
            prev_opp_anchor_by_side[hitter_side] = hitter_anchor

        # Audit rule conflict checks (non-destructive!)
        conflict_flags: list[str] = []
        if prev_hitter is not None and hitter_side == prev_hitter:
            conflict_flags.append("CONSECUTIVE_SAME_HITTER")
        if shuttle_state == "UNKNOWN":
            conflict_flags.append("SHUTTLE_UNKNOWN_AT_HIT")
        if isinstance(interval_sec, float) and interval_sec < 0.15:
            conflict_flags.append("SUB_PHYSICAL_STROKE_INTERVAL")

        # Phase 0 inferred semantics: populated from ShuttleSet oracle so full v3.1 contract is tested
        raw_type = str(row["type"])
        canonical = map_shuttleset_to_canonical(raw_type)
        is_bh: bool | Literal["UNKNOWN"] = (
            bool(float(row["backhand"]) == 1.0) if pd.notna(row["backhand"]) else False
        )
        is_ah: bool | Literal["UNKNOWN"] = (
            bool(float(row["aroundhead"]) == 1.0) if pd.notna(row["aroundhead"]) else False
        )
        if canonical == "UNKNOWN":
            inferred = InferredSemantics(
                canonical_action="UNKNOWN",
                raw_18_class_top1=raw_type,
                action_confidence=None,
                inference_status="ABSTAIN",
                modality_route="abstained",
                execution=ExecutionAttributes(is_backhand="UNKNOWN", is_aroundhead="UNKNOWN"),
            )
        else:
            inferred = InferredSemantics(
                canonical_action=canonical,
                raw_18_class_top1=raw_type,
                action_confidence=1.0,
                inference_status="ACCEPTED",
                modality_route="oracle",
                execution=ExecutionAttributes(is_backhand=is_bh, is_aroundhead=is_ah),
            )

        events.append(
            StrokeEvent(
                rally_id=rally_id,
                rally_status="COMPLETE",
                stroke_index=stroke_idx,
                timing=EventTiming(
                    hit_frame=hf,
                    pts=fi.pts,
                    timestamp_sec=round(fi.timestamp_sec, 4),
                    input_frame_range=(win_start, win_end),
                ),
                observed=ObservedFacts(
                    hitter_candidate=hitter_side,
                    hitter_court_anchor_m=hitter_anchor,
                    opponent_court_anchor_m=opp_anchor,
                    anchor_uncertainty_flag=anchor_uncertain,
                    shuttle_state_at_hit=shuttle_state,
                    shuttle_observed_ratio_window=round(obs_ratio, 4),
                    pose_confidence_mean=pose_conf_mean,
                    observed_2d_motion_px_per_frame=motion_2d,
                    estimated_interception_zone=interception_zone,
                ),
                inferred=inferred,
                analytics=ObjectiveAnalytics(
                    opponent_displacement_m=opp_disp,
                    distance_to_geometric_center_m=dist_center,
                    stroke_to_stroke_interval_sec=interval_sec,
                ),
                audit=AuditRecord(
                    rule_conflict_flags=conflict_flags,
                    requires_human_review=bool(conflict_flags),
                ),
            )
        )
        prev_hitter = hitter_side
        prev_hit_ts = fi.timestamp_sec

    return TacticalIRDocument(
        pipeline_metadata=PipelineMetadata(
            schema_version="3.1",
            match_id="match28_axelsen_ng_thailand_open_2021_finals_set1_rally1",
            time_base=time_base,
            court_dimensions_m=(5.18, 13.40),
            models=ModelVersions(
                pose="yolov8m-pose",
                shuttle="tracknetv3_raw_phase0",
                stroke_classifier="shuttleset_oracle_phase0",
            ),
            homography_calibration_version=calibration.version,
        ),
        events=events,
    )


def render_rally_debug_video(
    out_mp4: Path,
    frame_ids: list[int],
    frames_bgr: list[np.ndarray],
    top_obs: list[PlayerObservation | None],
    bot_obs: list[PlayerObservation | None],
    shuttle_traj: list[ShuttlePoint],
    ir_doc: TacticalIRDocument,
    calibration: CourtCalibration,
    fps: float = 30.0,
) -> list[np.ndarray]:
    """Render side-by-side debug video (left: overlay, right: 2D singles radar) and return sample keyframes."""
    event_by_frame = {ev.timing.hit_frame: ev for ev in ir_doc.events}
    shuttle_by_f = {p.frame_idx: p for p in shuttle_traj}

    h, w = frames_bgr[0].shape[:2]
    radar_sample = render_2d_court_radar(height_px=h)
    out_w = w + radar_sample.shape[1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (out_w, h))

    active_banner: tuple[str, int] | None = None
    keyframe_snapshots: list[np.ndarray] = []

    state_colors = {
        "OBSERVED": (0, 255, 0),       # green
        "INTERPOLATED": (0, 220, 255), # yellow
        "UNKNOWN": (0, 0, 255),        # red
    }

    for i, (fid, bgr) in enumerate(zip(frame_ids, frames_bgr)):
        vis = calibration.draw_singles_overlay(bgr, draw_doubles_ref=False)
        draw_skeleton(vis, top_obs[i], (255, 130, 60))
        draw_skeleton(vis, bot_obs[i], (80, 255, 120))

        # Draw 12-frame shuttle trail colored by 3-state
        trail_pts: list[ShuttlePoint] = []
        for f_prev in range(fid - 12, fid + 1):
            sp = shuttle_by_f.get(f_prev)
            if sp is not None and sp.x is not None and sp.y is not None:
                trail_pts.append(sp)
        for p1, p2 in zip(trail_pts[:-1], trail_pts[1:]):
            if p2.frame_idx - p1.frame_idx <= 2:
                cv2.line(
                    vis,
                    (int(p1.x), int(p1.y)),
                    (int(p2.x), int(p2.y)),
                    state_colors[p2.state],
                    2,
                    cv2.LINE_AA,
                )
        cur_sp = shuttle_by_f.get(fid)
        if cur_sp is not None and cur_sp.x is not None and cur_sp.y is not None:
            cv2.circle(vis, (int(cur_sp.x), int(cur_sp.y)), 6, state_colors[cur_sp.state], 2, cv2.LINE_AA)

        # HUD header
        cur_state = cur_sp.state if cur_sp else "UNKNOWN"
        cur_conf = cur_sp.confidence if cur_sp else 0.0
        cv2.rectangle(vis, (0, 0), (w, 42), (18, 22, 24), -1)
        cv2.putText(
            vis,
            f"Frame {fid} | Shuttle: {cur_state} (p={cur_conf:.2f})",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            state_colors[cur_state],
            2,
            cv2.LINE_AA,
        )

        # Event banner on hit_frame (hold 12 frames)
        if fid in event_by_frame:
            ev = event_by_frame[fid]
            flag_str = f" [REVIEW: {','.join(ev.audit.rule_conflict_flags)}]" if ev.audit.rule_conflict_flags else ""
            banner = (
                f"HIT S{ev.stroke_index}: {ev.observed.hitter_candidate} -> {ev.inferred.canonical_action.upper()} "
                f"({ev.inferred.raw_18_class_top1}) | zone={ev.observed.estimated_interception_zone}{flag_str}"
            )
            active_banner = (banner, fid + 12)

        if active_banner is not None:
            if fid <= active_banner[1]:
                cv2.rectangle(vis, (0, h - 44), (w, h), (15, 20, 30), -1)
                cv2.putText(
                    vis,
                    active_banner[0],
                    (14, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 240, 120),
                    2,
                    cv2.LINE_AA,
                )
            else:
                active_banner = None

        t_m = top_obs[i].anchor_court_m if (top_obs[i] and top_obs[i].anchor_court_m != "UNKNOWN") else None
        b_m = bot_obs[i].anchor_court_m if (bot_obs[i] and bot_obs[i].anchor_court_m != "UNKNOWN") else None
        radar = render_2d_court_radar(
            height_px=h,
            top_anchor_m=t_m,
            bottom_anchor_m=b_m,
            top_uncertain=bool(top_obs[i].anchor_uncertainty_flag) if top_obs[i] else True,
            bottom_uncertain=bool(bot_obs[i].anchor_uncertainty_flag) if bot_obs[i] else True,
        )
        combined = np.hstack([vis, radar])
        writer.write(combined)

        if fid in event_by_frame and len(keyframe_snapshots) < 6:
            keyframe_snapshots.append(combined)

    writer.release()
    return keyframe_snapshots


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calibration = CourtCalibration.from_doubles_corners(
        *MATCH28_DOUBLES_CORNERS,
        version="match28_set1_singles_from_doubles_4pt_v1",
    )

    print("[1/5] Loading ShuttleSet Set 1 & PyAV PTS index ...")
    df = pd.read_csv(SET1_CSV)
    meta, pts_index = build_frame_pts_index(VIDEO_PATH)

    # Decode the 6 sample rallies
    rally_frames: dict[int, tuple[list[int], list[np.ndarray], pd.DataFrame]] = {}
    all_sample_frames_for_bg: list[np.ndarray] = []
    for rid in SAMPLE_RALLIES:
        rdf = df[df["rally"] == rid].sort_values("ball_round").reset_index(drop=True)
        f0 = int(rdf["frame_num"].min()) - PAD_FRAMES
        f1 = int(rdf["frame_num"].max()) + PAD_FRAMES
        fids, imgs = decode_frame_range(VIDEO_PATH, pts_index, f0, f1)
        rally_frames[rid] = (fids, imgs, rdf)
        # Sample every 15th frame for a super-clean match-level median background
        all_sample_frames_for_bg.extend(imgs[::15])
        print(f"  Rally {rid:2d}: {len(rdf):2d} strokes, frames [{fids[0]}..{fids[-1]}] ({len(fids)} frames)")

    # Compute clean match-level median RGB image for TrackNetV3
    med_resized = np.stack(
        [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (512, 288), interpolation=cv2.INTER_AREA) for im in all_sample_frames_for_bg],
        axis=0,
    )
    match_median_rgb = np.moveaxis(np.median(med_resized, axis=0).astype(np.uint8), -1, 0)

    # [2/5] Benchmark YOLOv8m-pose vs YOLOv8s-pose on Rally 1, then run YOLOv8m-pose across all 6 rallies
    print("\n[2/5] Benchmarking YOLOv8m-pose vs YOLOv8s-pose on RTX 2050 ...")
    r1_fids, r1_imgs, r1_df = rally_frames[1]
    _, _, yolo_s_r1_stats = run_yolo_on_frames(YOLO_S_PATH, r1_imgs, calibration, batch_size=8)
    print("  YOLOv8s-pose (Rally 1):", json.dumps(yolo_s_r1_stats))

    yolo_m_all_stats = []
    anchor_errors_m: list[float] = []
    rally_pose_cache: dict[int, tuple[list[PlayerObservation | None], list[PlayerObservation | None]]] = {}

    for rid in SAMPLE_RALLIES:
        fids, imgs, rdf = rally_frames[rid]
        top_sm, bot_sm, st = run_yolo_on_frames(YOLO_M_PATH, imgs, calibration, batch_size=8)
        st["rally_id"] = rid
        yolo_m_all_stats.append(st)
        rally_pose_cache[rid] = (top_sm, bot_sm)

        # Compare projected anchors against ShuttleSet human-annotated player_location_x/y at hit_frame
        id2loc = {fid: i for i, fid in enumerate(fids)}
        for _, row in rdf.iterrows():
            hf = int(float(row["frame_num"]))
            li = id2loc.get(hf)
            if li is None:
                continue
            for col_x, col_y in [("player_location_x", "player_location_y"), ("opponent_location_x", "opponent_location_y")]:
                if pd.isna(row[col_x]) or pd.isna(row[col_y]):
                    continue
                gt_m = calibration.img_to_court(float(row[col_x]), float(row[col_y]))
                cand = bot_sm[li] if gt_m[1] >= 6.70 else top_sm[li]
                if cand is not None and cand.anchor_court_m != "UNKNOWN":
                    err = float(np.hypot(cand.anchor_court_m[0] - gt_m[0], cand.anchor_court_m[1] - gt_m[1]))
                    anchor_errors_m.append(err)

    print("  YOLOv8m-pose (Rally 1):", json.dumps(yolo_m_all_stats[0]))
    anchor_err_summary = {
        "n_compared_player_hits": len(anchor_errors_m),
        "mean_err_m": round(float(np.mean(anchor_errors_m)), 4),
        "median_err_m": round(float(np.median(anchor_errors_m)), 4),
        "p90_err_m": round(float(np.percentile(anchor_errors_m, 90)), 4),
        "max_err_m": round(float(np.max(anchor_errors_m)), 4),
    }
    print("  Anchor error vs ShuttleSet player_location (meters):", json.dumps(anchor_err_summary))

    # [3/5] Run TrackNetV3 across all 6 rallies & sweep thresholds
    print("\n[3/5] Running TrackNetV3 (TrackNet_best.pt) across 6 rallies on RTX 2050 ...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tn_runner = TrackNetV3Runner(TRACKNET_CKPT, TRACKNET_REPO)
    t_tn0 = time.perf_counter()
    rally_raw_shuttle: dict[int, list[RawShuttleDetection]] = {}
    total_tn_frames = 0
    for rid in SAMPLE_RALLIES:
        fids, imgs, _ = rally_frames[rid]
        dets = tn_runner.predict_frames(
            fids, imgs, median_rgb_resized=match_median_rgb, batch_size=4, ensemble=True
        )
        rally_raw_shuttle[rid] = dets
        total_tn_frames += len(fids)
    tn_elapsed = time.perf_counter() - t_tn0
    tn_peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
    print(f"  TrackNetV3 finished {total_tn_frames} frames in {tn_elapsed:.2f}s ({total_tn_frames/tn_elapsed:.2f} FPS, peak VRAM {tn_peak_vram} MB)")

    # Sweep thresholds & evaluate OBSERVED / INTERPOLATED / UNKNOWN ratios + hit-window coverage
    sweep_results = {}
    for thresh in (0.30, 0.50, 0.70):
        tot = obs = interp = unk = 0
        hit_exact_obs = 0
        hit_pm2_obs = 0
        total_hits = 0
        by_canonical: dict[str, list[int]] = {}  # canonical -> [pm2_obs_count, total]

        for rid in SAMPLE_RALLIES:
            _, _, rdf = rally_frames[rid]
            hit_frames = [int(float(f)) for f in rdf["frame_num"].tolist()]
            traj = build_three_state_trajectory(
                rally_raw_shuttle[rid],
                conf_threshold=thresh,
                max_px_per_frame=110.0,
                max_interp_gap=4,
                protected_hit_frames=hit_frames,
                hit_window_radius=3,
            )
            # Restrict frame stats to active rally span [first_hit, last_hit]
            f_start, f_end = min(hit_frames), max(hit_frames)
            by_f = {p.frame_idx: p for p in traj}
            active_pts = [p for p in traj if f_start <= p.frame_idx <= f_end]
            tot += len(active_pts)
            obs += sum(1 for p in active_pts if p.state == "OBSERVED")
            interp += sum(1 for p in active_pts if p.state == "INTERPOLATED")
            unk += sum(1 for p in active_pts if p.state == "UNKNOWN")

            for _, row in rdf.iterrows():
                hf = int(float(row["frame_num"]))
                canon = map_shuttleset_to_canonical(str(row["type"]))
                total_hits += 1
                if by_f.get(hf) and by_f[hf].state == "OBSERVED":
                    hit_exact_obs += 1
                pm2 = any(by_f.get(hf + d) and by_f[hf + d].state == "OBSERVED" for d in (-2, -1, 0, 1, 2))
                if pm2:
                    hit_pm2_obs += 1
                rec = by_canonical.setdefault(canon, [0, 0])
                rec[0] += int(pm2)
                rec[1] += 1

        sweep_results[f"conf_{thresh:.2f}"] = {
            "active_rally_frames": tot,
            "observed_ratio": round(obs / max(1, tot), 4),
            "interpolated_ratio": round(interp / max(1, tot), 4),
            "unknown_ratio": round(unk / max(1, tot), 4),
            "total_hits": total_hits,
            "hit_exact_frame_observed_ratio": round(hit_exact_obs / max(1, total_hits), 4),
            "hit_pm2_window_observed_ratio": round(hit_pm2_obs / max(1, total_hits), 4),
            "by_canonical_pm2_observed": {
                k: f"{v[0]}/{v[1]} ({100.0*v[0]/v[1]:.0f}%)" for k, v in sorted(by_canonical.items())
            },
        }
    print("  TrackNetV3 3-state threshold sweep:", json.dumps(sweep_results, indent=2))

    # [4/5] Compile Rally 1 to v3.1 `match_tactical_ir.json` & validate strictly via Pydantic v2
    print("\n[4/5] Compiling Rally 1 (17 strokes) to v3.1 match_tactical_ir.json ...")
    r1_hits = [int(float(f)) for f in r1_df["frame_num"].tolist()]
    r1_shuttle_traj = build_three_state_trajectory(
        rally_raw_shuttle[1],
        conf_threshold=0.50,
        max_px_per_frame=110.0,
        max_interp_gap=4,
        protected_hit_frames=r1_hits,
        hit_window_radius=3,
    )
    r1_top, r1_bot = rally_pose_cache[1]
    ir_doc = compile_rally_to_v31_ir(
        rally_id=1,
        rally_df=r1_df,
        frame_ids=r1_fids,
        pts_index=pts_index,
        time_base=meta.time_base,
        top_obs=r1_top,
        bot_obs=r1_bot,
        shuttle_traj=r1_shuttle_traj,
        calibration=calibration,
    )
    ir_json_path = OUT_DIR / "rally1_match_tactical_ir.json"
    ir_json_str = ir_doc.model_dump_json(indent=2)
    ir_json_path.write_text(ir_json_str, encoding="utf-8")
    # Re-validate from disk JSON to guarantee strict round-trip compliance
    validated = TacticalIRDocument.model_validate_json(ir_json_path.read_text(encoding="utf-8"))
    print(f"  VALIDATED v{validated.pipeline_metadata.schema_version} IR saved to {ir_json_path} ({len(validated.events)} events)")

    # [5/5] Render Rally 1 debug video + keyframe verification grid
    print("\n[5/5] Rendering Rally 1 debug video & keyframe verification sheet ...")
    debug_mp4 = OUT_DIR / "rally1_debug.mp4"
    snapshots = render_rally_debug_video(
        debug_mp4, r1_fids, r1_imgs, r1_top, r1_bot, r1_shuttle_traj, ir_doc, calibration, fps=30.0
    )
    if snapshots:
        grid_tiles = [cv2.resize(im, (840, 368), interpolation=cv2.INTER_AREA) for im in snapshots[:6]]
        while len(grid_tiles) < 6:
            grid_tiles.append(np.zeros_like(grid_tiles[0]))
        grid = np.vstack([
            np.hstack(grid_tiles[0:2]),
            np.hstack(grid_tiles[2:4]),
            np.hstack(grid_tiles[4:6]),
        ])
        grid_path = OUT_DIR / "rally1_debug_keyframes.png"
        cv2.imwrite(str(grid_path), grid)
        print(f"  Saved {debug_mp4} and {grid_path}")

    # Save full Phase 0 metrics JSON
    summary = {
        "match_id": "match28_axelsen_ng_thailand_open_2021_finals",
        "sample_rallies": SAMPLE_RALLIES,
        "yolo_s_rally1": yolo_s_r1_stats,
        "yolo_m_per_rally": yolo_m_all_stats,
        "anchor_error_vs_shuttleset_m": anchor_err_summary,
        "tracknetv3_perf": {
            "total_frames": total_tn_frames,
            "elapsed_sec": round(tn_elapsed, 3),
            "fps": round(total_tn_frames / max(1e-6, tn_elapsed), 2),
            "peak_cuda_mem_mb": tn_peak_vram,
        },
        "tracknetv3_threshold_sweep": sweep_results,
        "rally1_ir_summary": {
            "events": len(validated.events),
            "requires_human_review_count": sum(1 for e in validated.events if e.audit.requires_human_review),
            "shuttle_observed_at_hit": sum(1 for e in validated.events if e.observed.shuttle_state_at_hit == "OBSERVED"),
            "anchor_uncertain_events": sum(1 for e in validated.events if e.observed.anchor_uncertainty_flag),
        },
    }
    summary_path = OUT_DIR / "phase0_baseline_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPhase 0 perception & IR pipeline complete! Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
