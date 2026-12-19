"""Stage 2 Probabilistic Hit Detector (shuttle kinematics + player wrist reach).

Operates strictly on Stage 1 raw TrackNetV3 detections (confidence-gated OBSERVED points
only, never interpolated) and YOLOv8-Pose player keypoints/bboxes.
Never uses rigid 0.45s spacing or forced alternating hitter overwrite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from bti.stage1_perception.anchors import LEFT_WRIST, RIGHT_WRIST
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory


@dataclass
class HitDetectorConfig:
    shuttle_conf_thresh: float = 0.40
    max_px_per_frame: float = 110.0
    hit_score_thresh: float = 0.42
    min_hit_gap_frames: int = 7  # ~0.23s physical floor (not rigid 0.45s)
    max_player_reach_px: float = 155.0
    rally_split_gap_sec: float = 3.2
    min_strokes_per_rally: int = 2
    max_bridge_gap_frames: int = 5  # allow hit localization across <=5f occlusion at impact


@dataclass
class DetectedHit:
    local_idx: int
    frame_idx: int
    hit_score: float
    hitter_candidate: Literal["player_top", "player_bottom", "UNKNOWN"]
    rally_local_id: int
    angle_change_deg: float
    impulse_px_per_frame: float
    dist_to_hitter_px: float


def _player_reach_distance(
    sx: float,
    sy: float,
    present: bool,
    bbox: np.ndarray,
    kpts: np.ndarray,
) -> float:
    """Distance from shuttle (sx, sy) to player's closest wrist or upper-body bbox."""
    if not present or np.isnan(bbox[0]):
        return 1e6

    # Distance to expanded bounding box (covers racket extension above head & sides)
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bh = max(20.0, y2 - y1)
    # Racket extends upward ~0.45*bh above head and ~0.35*bh laterally
    ex1, ex2 = x1 - 0.35 * bh, x2 + 0.35 * bh
    ey1, ey2 = y1 - 0.45 * bh, y2 + 0.10 * bh
    dx_box = max(ex1 - sx, 0.0, sx - ex2)
    dy_box = max(ey1 - sy, 0.0, sy - ey2)
    d_box = float(np.hypot(dx_box, dy_box))

    # Distance to visible wrists
    wrist_dists = []
    for wi in (LEFT_WRIST, RIGHT_WRIST):
        if kpts[wi, 2] >= 0.30 and kpts[wi, 0] > 0 and kpts[wi, 1] > 0:
            wrist_dists.append(float(np.hypot(sx - kpts[wi, 0], sy - kpts[wi, 1])))
    d_wrist = min(wrist_dists) if wrist_dists else d_box + 40.0

    # Weighted blend: 0 if inside extended racket box, plus soft pull toward wrist
    return min(d_wrist, d_box + 0.35 * d_wrist)


def _estimate_local_velocity(
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_valid: np.ndarray,
    t: int,
    direction: int,
    max_look: int = 5,
) -> tuple[np.ndarray | None, int | None]:
    """Estimate incoming (direction=-1) or outgoing (direction=+1) 2D velocity vector around frame t."""
    n = len(obs_x)
    pts: list[tuple[int, float, float]] = []

    if obs_valid[t]:
        pts.append((t, float(obs_x[t]), float(obs_y[t])))

    step = direction
    k = t + step
    while 0 <= k < n and abs(k - t) <= max_look and len(pts) < 3:
        if obs_valid[k]:
            pts.append((k, float(obs_x[k]), float(obs_y[k])))
        k += step

    if len(pts) < 2:
        return None, None

    # Order chronologically (earlier -> later)
    pts.sort(key=lambda p: p[0])
    # Use the two points closest to t for sharpest local derivative
    if direction < 0:
        p0, p1 = pts[-2], pts[-1]
    else:
        p0, p1 = pts[0], pts[1]
    dt = p1[0] - p0[0]
    if dt <= 0 or dt > max_look:
        return None, None
    vx = (p1[1] - p0[1]) / dt
    vy = (p1[2] - p0[2]) / dt
    anchor_t = pts[-1][0] if direction < 0 else pts[0][0]
    return np.array([vx, vy], dtype=np.float64), anchor_t


def detect_segment_hits(
    frame_ids: np.ndarray,
    timestamp_sec: np.ndarray,
    shuttle_x: np.ndarray,
    shuttle_y: np.ndarray,
    shuttle_conf: np.ndarray,
    top_present: np.ndarray,
    top_bbox: np.ndarray,
    top_kpts: np.ndarray,
    bot_present: np.ndarray,
    bot_bbox: np.ndarray,
    bot_kpts: np.ndarray,
    config: HitDetectorConfig | None = None,
) -> list[DetectedHit]:
    """Detect probable stroke hits & segment active rallies inside one LIVE_MAIN_CAM segment."""
    cfg = config or HitDetectorConfig()
    n = len(frame_ids)
    if n < 10:
        return []

    # Step 1: Confidence + spike filter ONLY (no interpolation before hit detection!)
    raw_dets = [
        RawShuttleDetection(
            frame_idx=int(frame_ids[i]),
            x=None if np.isnan(shuttle_x[i]) else float(shuttle_x[i]),
            y=None if np.isnan(shuttle_y[i]) else float(shuttle_y[i]),
            confidence=float(shuttle_conf[i]),
        )
        for i in range(n)
    ]
    clean_pts = build_three_state_trajectory(
        raw_dets,
        conf_threshold=cfg.shuttle_conf_thresh,
        max_px_per_frame=cfg.max_px_per_frame,
        max_interp_gap=0,  # strict: zero interpolation prior to hit detection
    )
    obs_valid = np.array([p.state == "OBSERVED" for p in clean_pts], dtype=bool)
    obs_x = np.array([p.x if p.x is not None else np.nan for p in clean_pts], dtype=np.float64)
    obs_y = np.array([p.y if p.y is not None else np.nan for p in clean_pts], dtype=np.float64)

    # Step 2: Score every frame t
    scores = np.zeros(n, dtype=np.float64)
    angles = np.zeros(n, dtype=np.float64)
    impulses = np.zeros(n, dtype=np.float64)
    best_side: list[Literal["player_top", "player_bottom", "UNKNOWN"]] = ["UNKNOWN"] * n
    best_dist = np.full(n, 1e6, dtype=np.float64)

    for t in range(2, n - 2):
        # Need both players present nearby (filters warm-up / single-player walking)
        if not (top_present[t] and bot_present[t]):
            continue

        v_in, t_in = _estimate_local_velocity(obs_x, obs_y, obs_valid, t, direction=-1, max_look=cfg.max_bridge_gap_frames)
        v_out, t_out = _estimate_local_velocity(obs_x, obs_y, obs_valid, t, direction=+1, max_look=cfg.max_bridge_gap_frames)

        # Estimate shuttle position at t (observed at t, or midpoint of tight bracketing observations)
        if obs_valid[t]:
            sx, sy = obs_x[t], obs_y[t]
        elif t_in is not None and t_out is not None and (t_out - t_in) <= cfg.max_bridge_gap_frames:
            alpha = (t - t_in) / max(1, t_out - t_in)
            sx = obs_x[t_in] + alpha * (obs_x[t_out] - obs_x[t_in])
            sy = obs_y[t_in] + alpha * (obs_y[t_out] - obs_y[t_in])
        elif t_out is not None and (t_out - t) <= 2:
            sx, sy = obs_x[t_out], obs_y[t_out]
        else:
            continue

        d_top = _player_reach_distance(sx, sy, bool(top_present[t]), top_bbox[t], top_kpts[t])
        d_bot = _player_reach_distance(sx, sy, bool(bot_present[t]), bot_bbox[t], bot_kpts[t])
        d_min = min(d_top, d_bot)
        if d_min > cfg.max_player_reach_px:
            continue

        # Smooth proximity factor in [0, 1] (decays sharply outside player reach)
        prox_score = float(np.clip(1.0 - (d_min / cfg.max_player_reach_px) ** 1.5, 0.0, 1.0))

        # Case A: Standard mid-rally contact (both v_in and v_out available)
        if v_in is not None and v_out is not None:
            sp_in = float(np.linalg.norm(v_in))
            sp_out = float(np.linalg.norm(v_out))
            imp = float(np.linalg.norm(v_out - v_in))
            impulses[t] = imp

            if sp_in > 1.5 and sp_out > 1.5:
                cos_a = float(np.clip(np.dot(v_in, v_out) / (sp_in * sp_out), -1.0, 1.0))
                ang_deg = float(np.degrees(np.arccos(cos_a)))
            elif sp_out >= 5.0 and sp_in <= 1.5:
                # Serve launch from nearly stationary hand
                ang_deg = 90.0
            else:
                ang_deg = 0.0
            angles[t] = ang_deg

            # Gravity-apex rejection: mild downward bend (v_in.y < 0, v_out.y > 0) with small impulse
            # is free-fall apex, NOT a racket strike!
            if imp < 5.5 and ang_deg < 45.0:
                continue

            # Vertical flight reversal (court-to-court exchange): vy flips sign strongly
            vy_flip = 1.0 if (v_in[1] * v_out[1] < -4.0) else (0.5 if (v_in[1] * v_out[1] < 0) else 0.0)
            ang_score = float(np.clip((ang_deg - 25.0) / 95.0, 0.0, 1.0))
            imp_score = float(np.clip((imp - 4.0) / 22.0, 0.0, 1.0))

            kinematic_score = 0.45 * ang_score + 0.35 * imp_score + 0.20 * vy_flip
            score = kinematic_score * (0.35 + 0.65 * prox_score)

            # Determine hitter side using BOTH proximity AND outgoing vertical direction
            # Bottom player hits upward (vy_out < 0); top player hits downward (vy_out > 0)
            top_vote = (1.0 / (d_top + 25.0)) + (0.015 if v_out[1] > 2.5 else 0.0)
            bot_vote = (1.0 / (d_bot + 25.0)) + (0.015 if v_out[1] < -2.5 else 0.0)
            side: Literal["player_top", "player_bottom", "UNKNOWN"] = (
                "player_top" if top_vote > bot_vote else "player_bottom"
            )
            scores[t] = score
            best_side[t] = side
            best_dist[t] = d_top if side == "player_top" else d_bot

        # Case B: Serve / rally start where shuttle only appears right after impact (v_out only)
        elif v_in is None and v_out is not None:
            sp_out = float(np.linalg.norm(v_out))
            # Check shuttle was NOT observed for at least 4 frames prior (true serve onset)
            prior_obs = int(obs_valid[max(0, t - 6) : t].sum())
            if prior_obs == 0 and sp_out >= 5.5 and d_min <= 95.0:
                impulses[t] = sp_out
                angles[t] = 90.0
                score = float(np.clip((sp_out - 4.0) / 16.0, 0.0, 1.0)) * prox_score * 0.85
                side = "player_top" if (d_top < d_bot) else "player_bottom"
                scores[t] = score
                best_side[t] = side
                best_dist[t] = d_min

    # Step 3: Non-maximum suppression (greedy peak picking with physical refractory floor)
    candidates = [int(t) for t in np.flatnonzero(scores >= cfg.hit_score_thresh)]
    candidates.sort(key=lambda t: -scores[t])
    selected: list[int] = []
    for t in candidates:
        if all(abs(t - s) >= cfg.min_hit_gap_frames for s in selected):
            selected.append(t)
    selected.sort()

    if not selected:
        return []

    # Step 4: Group hits into rallies (split on > rally_split_gap_sec) and filter isolated 1-hit noise
    rallies: list[list[int]] = [[selected[0]]]
    for t in selected[1:]:
        dt_sec = float(timestamp_sec[t] - timestamp_sec[rallies[-1][-1]])
        if dt_sec > cfg.rally_split_gap_sec:
            rallies.append([t])
        else:
            rallies[-1].append(t)

    detected: list[DetectedHit] = []
    rally_local_id = 0
    for r_hits in rallies:
        if len(r_hits) < cfg.min_strokes_per_rally:
            continue
        rally_local_id += 1
        for t in r_hits:
            detected.append(
                DetectedHit(
                    local_idx=t,
                    frame_idx=int(frame_ids[t]),
                    hit_score=round(float(scores[t]), 4),
                    hitter_candidate=best_side[t],
                    rally_local_id=rally_local_id,
                    angle_change_deg=round(float(angles[t]), 2),
                    impulse_px_per_frame=round(float(impulses[t]), 2),
                    dist_to_hitter_px=round(float(best_dist[t]), 2),
                )
            )
    return detected

