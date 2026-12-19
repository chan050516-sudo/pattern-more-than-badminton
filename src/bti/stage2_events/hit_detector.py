"""Stage 2 Probabilistic Hit Detector (shuttle kinematics + player wrist reach).

Operates strictly on Stage 1 raw TrackNetV3 detections (confidence-gated OBSERVED points
only, never interpolated) and YOLOv8-Pose player keypoints/bboxes.
Never uses rigid 0.45s spacing, forced alternating hitter overwrite, or same-side
deletion rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from bti.stage1_perception.anchors import LEFT_WRIST, RIGHT_WRIST
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory


@dataclass
class HitDetectorConfig:
    """Unified Stage 2 hit-detection and shuttle-filtering configuration.

    Serialized directly into `pipeline_metadata.stage2_config` so Stage 2,
    Stage 3 inference, and debug visualization always share identical parameters.
    """

    # Unified shuttle filtering parameters (shared with compiler / inference / debug_video)
    shuttle_conf_thresh: float = 0.40
    max_px_per_frame: float = 110.0
    max_interp_gap: int = 4
    reject_two_frame_glitches: bool = False  # isolated optional Bugfix #3

    # Core hit detector parameters (synced to Phase 1 v0 baseline)
    hit_score_thresh: float = 0.48
    min_hit_gap_frames: int = 9  # ~0.30s physical floor (not rigid 0.45s)
    max_player_reach_px: float = 145.0
    min_outgoing_travel_px: float = 32.0
    rally_split_gap_sec: float = 3.2
    min_strokes_per_rally: int = 2
    max_bridge_gap_frames: int = 5  # allow hit localization across <=5f occlusion at impact

    # Bugfix #1 & #2 (pure algorithmic bugfixes + collinear smash acceleration)
    use_local_max_nms: bool = True
    use_chord_velocity: bool = True

    # Fix 1: Scale-normalized Gaussian proximity decay + relaxed overhead reach
    # (Ablated on Val=[21]+Train=[37]: Bugfix #2 already resolved smash/mid-air shifts with
    # lower FP and SameH, so kept False by default; retained as explicit toggle.)
    use_gaussian_prox: bool = False
    prox_sigma_bh: float = 0.42  # normalized by player bbox height bh
    overhead_y_weight: float = 0.55  # relaxed vertical penalty above head (sy < y1)
    prox_min_factor: float = 0.0  # 0.0 removes legacy 0.35 floor

    # Fix 2: Tighter tie-break zone + wrist-velocity / long-horizon tie-breaker (LOCKED ON)
    use_tight_tiebreak: bool = True
    tie_abs_px: float = 10.0
    tie_ratio: float = 1.35

    # Fix 3: Dedicated rally-start Serve Onset branch (LOCKED ON)
    use_serve_onset: bool = True
    serve_score_thresh: float = 0.30
    serve_quiet_pre_sec: float = 1.8
    serve_max_reach_px: float = 42.0
    serve_travel_14f_px: float = 45.0

    # Fix 4: Scale-normalized floor-bounce guard + physical-only trailing dead-ball trim (LOCKED ON)
    use_deadball_filter: bool = True
    bounce_wrist_bh_ratio: float = 0.52  # normalized by player bbox height bh (never hardcoded px)
    deadball_gap_sec: float = 1.3
    deadball_max_travel_px: float = 55.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def _bbox_height(bbox: np.ndarray) -> float:
    if np.isnan(bbox[0]):
        return 120.0
    return float(max(35.0, float(bbox[3]) - float(bbox[1])))


def _raw_wrist_distance(
    sx: float,
    sy: float,
    kpts: np.ndarray,
) -> float | None:
    """Euclidean distance from shuttle (sx, sy) to the closest visible wrist keypoint."""
    dists = []
    for wi in (LEFT_WRIST, RIGHT_WRIST):
        if kpts[wi, 2] >= 0.30 and kpts[wi, 0] > 0 and kpts[wi, 1] > 0:
            dists.append(float(np.hypot(sx - kpts[wi, 0], sy - kpts[wi, 1])))
    return min(dists) if dists else None


def _player_reach_distance(
    sx: float,
    sy: float,
    present: bool,
    bbox: np.ndarray,
    kpts: np.ndarray,
    *,
    overhead_relaxed: bool = False,
    overhead_y_weight: float = 0.55,
) -> float:
    """Distance from shuttle (sx, sy) to player's closest wrist/racket zone or upper-body bbox."""
    if not present or np.isnan(bbox[0]):
        return 1e6

    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bh = max(35.0, y2 - y1)

    if not overhead_relaxed:
        # Legacy Base (v0) geometry
        ex1, ex2 = x1 - 0.35 * bh, x2 + 0.35 * bh
        ey1, ey2 = y1 - 0.45 * bh, y2 + 0.10 * bh
        dx_box = max(ex1 - sx, 0.0, sx - ex2)
        dy_box = max(ey1 - sy, 0.0, sy - ey2)
        d_box = float(np.hypot(dx_box, dy_box))

        d_wrist = _raw_wrist_distance(sx, sy, kpts)
        if d_wrist is None:
            d_wrist = d_box + 40.0
        return min(d_wrist, d_box + 0.35 * d_wrist)

    # Overhead-aware geometry (Fix 1): keeps tight lateral box, relaxes upward overhead reach
    ex1, ex2 = x1 - 0.33 * bh, x2 + 0.33 * bh
    ey1, ey2 = y1 - 0.50 * bh, y2 + 0.08 * bh
    dx_box = max(ex1 - sx, 0.0, sx - ex2)
    dy_box = max(ey1 - sy, 0.0, sy - ey2)
    if sy < y1:
        dy_box *= overhead_y_weight
    d_box = float(np.hypot(dx_box, dy_box))

    # Racket-tip adjusted wrist distance when shuttle is above wrist (overhead smash / clear)
    racket_dists = []
    for wi in (LEFT_WRIST, RIGHT_WRIST):
        if kpts[wi, 2] >= 0.30 and kpts[wi, 0] > 0 and kpts[wi, 1] > 0:
            wx, wy = float(kpts[wi, 0]), float(kpts[wi, 1])
            dx = abs(sx - wx)
            if sy < wy and dx < 0.65 * bh:
                dy_eff = max(0.0, (wy - sy) - 0.35 * bh) * overhead_y_weight
                racket_dists.append(float(np.hypot(dx, dy_eff)))
            else:
                racket_dists.append(float(np.hypot(dx, sy - wy)))

    d_racket = min(racket_dists) if racket_dists else d_box + 0.35 * bh
    return min(d_racket, d_box + 0.35 * d_racket)


def _estimate_local_velocity(
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_valid: np.ndarray,
    t: int,
    direction: int,
    max_look: int = 5,
    use_chord: bool = True,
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
    if use_chord:
        # Bugfix #2: use full 2-3 point chord (reduces single-frame jitter variance)
        p0, p1 = pts[0], pts[-1]
    else:
        # Legacy Base (v0): 1-step adjacent pair closest to t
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


def _max_outgoing_travel(
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_valid: np.ndarray,
    t: int,
    sx: float,
    sy: float,
    horizon_frames: int,
) -> tuple[float, int, float | None, float | None]:
    """Return (max_travel_px, n_obs, min_y_after, max_y_after) over [t+1 .. t+horizon_frames]."""
    n = len(obs_x)
    hi = min(n, t + horizon_frames + 1)
    max_d = 0.0
    n_obs = 0
    min_y: float | None = None
    max_y: float | None = None
    for k in range(t + 1, hi):
        if obs_valid[k]:
            n_obs += 1
            kx, ky = float(obs_x[k]), float(obs_y[k])
            d = float(np.hypot(kx - sx, ky - sy))
            if d > max_d:
                max_d = d
            if min_y is None or ky < min_y:
                min_y = ky
            if max_y is None or ky > max_y:
                max_y = ky
    return max_d, n_obs, min_y, max_y


def _wrist_peak_speed_norm(
    kpts: np.ndarray,
    bbox: np.ndarray,
    present: np.ndarray,
    t: int,
    radius: int = 3,
) -> float:
    """Peak wrist speed in [t-radius .. t+radius] normalized by player bbox height bh."""
    n = len(kpts)
    lo = max(0, t - radius)
    hi = min(n - 1, t + radius)
    bh = _bbox_height(bbox[t]) if present[t] else 120.0
    best = 0.0
    for wi in (LEFT_WRIST, RIGHT_WRIST):
        prev_idx: int | None = None
        for k in range(lo, hi + 1):
            if present[k] and kpts[k, wi, 2] >= 0.30 and kpts[k, wi, 0] > 0 and kpts[k, wi, 1] > 0:
                if prev_idx is not None:
                    dt = k - prev_idx
                    if 1 <= dt <= 2:
                        spd = float(np.hypot(kpts[k, wi, 0] - kpts[prev_idx, wi, 0], kpts[k, wi, 1] - kpts[prev_idx, wi, 1])) / dt
                        norm_spd = spd / bh
                        if norm_spd > best:
                            best = norm_spd
                prev_idx = k
    return best


def _resolve_hitter_side(
    t: int,
    sx: float,
    sy: float,
    d_top: float,
    d_bot: float,
    v_out: np.ndarray,
    obs_y: np.ndarray,
    obs_valid: np.ndarray,
    top_present: np.ndarray,
    top_bbox: np.ndarray,
    top_kpts: np.ndarray,
    bot_present: np.ndarray,
    bot_bbox: np.ndarray,
    bot_kpts: np.ndarray,
    cfg: HitDetectorConfig,
) -> Literal["player_top", "player_bottom"]:
    """Determine hitter side cleanly (Fix 2 removes short-horizon v_out[1] bias outside ties)."""
    if not cfg.use_tight_tiebreak:
        # Legacy Base (v0) voting
        top_vote = (1.0 / (d_top + 25.0)) + (0.015 if v_out[1] > 2.5 else 0.0)
        bot_vote = (1.0 / (d_bot + 25.0)) + (0.015 if v_out[1] < -2.5 else 0.0)
        return "player_top" if top_vote > bot_vote else "player_bottom"

    d_lo = min(d_top, d_bot)
    d_hi = max(d_top, d_bot)
    is_tight_tie = (abs(d_top - d_bot) < cfg.tie_abs_px) and (d_hi / max(1.0, d_lo) < cfg.tie_ratio)
    if not is_tight_tie:
        return "player_top" if d_top < d_bot else "player_bottom"

    # Genuine tie: 1) normalized wrist-speed peak in [t-3..t+3]
    w_top = _wrist_peak_speed_norm(top_kpts, top_bbox, top_present, t, radius=3)
    w_bot = _wrist_peak_speed_norm(bot_kpts, bot_bbox, bot_present, t, radius=3)
    if max(w_top, w_bot) >= 0.04:
        if w_top > 1.25 * w_bot:
            return "player_top"
        if w_bot > 1.25 * w_top:
            return "player_bottom"

    # Genuine tie: 2) long-horizon destination trend [t+12..t+22]
    n = len(obs_y)
    far_ys = [
        float(obs_y[k])
        for k in range(min(n, t + 12), min(n, t + 23))
        if obs_valid[k]
    ]
    if far_ys:
        med_y = float(np.median(far_ys))
        if med_y > sy + 20.0:
            return "player_top"
        if med_y < sy - 20.0:
            return "player_bottom"

    return "player_top" if d_top <= d_bot else "player_bottom"


def _is_floor_bounce(
    sx: float,
    sy: float,
    v_in: np.ndarray,
    v_out: np.ndarray,
    bbox: np.ndarray,
    kpts: np.ndarray,
    cfg: HitDetectorConfig,
) -> bool:
    """Scale-normalized floor-bounce guard (Fix 4a).

    Rejects a frame ONLY when:
      1. Shuttle is near or below the player's feet (`sy >= y2 - 0.14 * bh`),
      2. Incoming shuttle was falling (`v_in[1] > 2.5`) and bounced/slowed, AND
      3. Player's visible wrist is far from the shuttle (`d_wrist > bounce_wrist_bh_ratio * bh`),
         or wrists are invisible and shuttle is strictly below the feet with low exit speed.
    """
    if np.isnan(bbox[0]):
        return False
    y2 = float(bbox[3])
    bh = _bbox_height(bbox)
    if sy < y2 - 0.14 * bh:
        return False

    sp_in = float(np.linalg.norm(v_in))
    sp_out = float(np.linalg.norm(v_out))
    falling_bounce = (v_in[1] > 2.5) and (v_out[1] < 0.5 or sp_out < 0.65 * sp_in)
    if not falling_bounce:
        return False

    d_wrist = _raw_wrist_distance(sx, sy, kpts)
    if d_wrist is not None:
        return d_wrist > (cfg.bounce_wrist_bh_ratio * bh)
    # Wrist occluded: only reject if strictly below feet and weak bounce
    return (sy > y2 + 0.08 * bh) and (sp_out < 6.0)


def _trim_physical_trailing_deadball(
    r_hits: list[int],
    timestamp_sec: np.ndarray,
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_valid: np.ndarray,
    hit_xy: np.ndarray,
    scores: np.ndarray,
    impulses: np.ndarray,
    sp_out_arr: np.ndarray,
    best_side: list[Literal["player_top", "player_bottom", "UNKNOWN"]],
    cfg: HitDetectorConfig,
) -> list[int]:
    """Trim trailing dead-ball bounce/pickup hits using ONLY physical dead-ball evidence.

    STRICT GUARDRAIL: Never inspects whether hitter_candidate == previous hitter
    (CONSECUTIVE_SAME_HITTER is NEVER a deletion criterion).
    """
    trimmed = list(r_hits)
    while len(trimmed) >= 3:
        t_last = trimmed[-1]
        t_prev = trimmed[-2]
        dt_prev = float(timestamp_sec[t_last] - timestamp_sec[t_prev])
        sx, sy = float(hit_xy[t_last, 0]), float(hit_xy[t_last, 1])
        if np.isnan(sx) or np.isnan(sy):
            break

        post_travel, _, min_y, max_y = _max_outgoing_travel(
            obs_x, obs_y, obs_valid, t_last, sx, sy, horizon_frames=12
        )
        side = best_side[t_last]
        if side == "player_bottom":
            toward_opp = (min_y is not None) and (min_y < sy - 22.0)
        elif side == "player_top":
            # Top player's real shot either flies down toward bottom court or arcs high up (clear/lift)
            toward_opp = ((max_y is not None) and (max_y > sy + 22.0)) or (
                (min_y is not None) and (min_y < sy - 28.0)
            )
        else:
            toward_opp = post_travel >= cfg.deadball_max_travel_px

        # Physical Dead-Ball Case: slow trailing pause (> deadball_gap_sec) + shuttle stagnates / doesn't cross
        is_slow_dead = (
            dt_prev >= cfg.deadball_gap_sec
            and (
                post_travel < cfg.deadball_max_travel_px
                or (not toward_opp and sp_out_arr[t_last] < 7.5)
            )
        )
        if is_slow_dead:
            trimmed.pop()
        else:
            break
    return trimmed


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

    # Step 1: Confidence + spike filter ONLY (zero interpolation prior to hit detection!)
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
        reject_two_frame_glitches=cfg.reject_two_frame_glitches,
    )
    obs_valid = np.array([p.state == "OBSERVED" for p in clean_pts], dtype=bool)
    obs_x = np.array([p.x if p.x is not None else np.nan for p in clean_pts], dtype=np.float64)
    obs_y = np.array([p.y if p.y is not None else np.nan for p in clean_pts], dtype=np.float64)

    # Step 2: Score every frame t
    scores = np.zeros(n, dtype=np.float64)
    serve_scores = np.zeros(n, dtype=np.float64)
    angles = np.zeros(n, dtype=np.float64)
    impulses = np.zeros(n, dtype=np.float64)
    sp_out_arr = np.zeros(n, dtype=np.float64)
    hit_xy = np.full((n, 2), np.nan, dtype=np.float64)
    best_side: list[Literal["player_top", "player_bottom", "UNKNOWN"]] = ["UNKNOWN"] * n
    best_dist = np.full(n, 1e6, dtype=np.float64)
    serve_side: list[Literal["player_top", "player_bottom", "UNKNOWN"]] = ["UNKNOWN"] * n
    serve_dist = np.full(n, 1e6, dtype=np.float64)
    serve_imp = np.zeros(n, dtype=np.float64)

    for t in range(2, n - 2):
        # Need both players present (filters warm-up / single-player walking)
        if not (top_present[t] and bot_present[t]):
            continue

        v_in, t_in = _estimate_local_velocity(
            obs_x, obs_y, obs_valid, t, direction=-1,
            max_look=cfg.max_bridge_gap_frames, use_chord=cfg.use_chord_velocity,
        )
        v_out, t_out = _estimate_local_velocity(
            obs_x, obs_y, obs_valid, t, direction=+1,
            max_look=cfg.max_bridge_gap_frames, use_chord=cfg.use_chord_velocity,
        )

        # Estimate shuttle position at t (observed at t, or midpoint of tight bracketing observations)
        if obs_valid[t]:
            sx, sy = float(obs_x[t]), float(obs_y[t])
        elif t_in is not None and t_out is not None and (t_out - t_in) <= cfg.max_bridge_gap_frames:
            alpha = (t - t_in) / max(1, t_out - t_in)
            sx = float(obs_x[t_in] + alpha * (obs_x[t_out] - obs_x[t_in]))
            sy = float(obs_y[t_in] + alpha * (obs_y[t_out] - obs_y[t_in]))
        elif t_out is not None and (t_out - t) <= 2:
            sx, sy = float(obs_x[t_out]), float(obs_y[t_out])
        else:
            continue

        hit_xy[t, 0] = sx
        hit_xy[t, 1] = sy

        d_top = _player_reach_distance(
            sx, sy, bool(top_present[t]), top_bbox[t], top_kpts[t],
            overhead_relaxed=cfg.use_gaussian_prox,
            overhead_y_weight=cfg.overhead_y_weight,
        )
        d_bot = _player_reach_distance(
            sx, sy, bool(bot_present[t]), bot_bbox[t], bot_kpts[t],
            overhead_relaxed=cfg.use_gaussian_prox,
            overhead_y_weight=cfg.overhead_y_weight,
        )
        d_min = min(d_top, d_bot)
        if d_min > cfg.max_player_reach_px:
            continue

        closest_bh = _bbox_height(top_bbox[t] if d_top <= d_bot else bot_bbox[t])
        if cfg.use_gaussian_prox:
            sigma = max(20.0, cfg.prox_sigma_bh * closest_bh)
            prox_score = float(np.exp(-0.5 * (d_min / sigma) ** 2))
            prox_mult = cfg.prox_min_factor + (1.0 - cfg.prox_min_factor) * prox_score
        else:
            prox_score = float(np.clip(1.0 - (d_min / cfg.max_player_reach_px) ** 1.5, 0.0, 1.0))
            prox_mult = 0.35 + 0.65 * prox_score

        # Fix 3: Dedicated Serve Onset candidate scoring (gated later by quiet pre-window + rally follow-up)
        if cfg.use_serve_onset and v_out is not None:
            sp_in_val = float(np.linalg.norm(v_in)) if v_in is not None else 0.0
            sp_out_val = float(np.linalg.norm(v_out))
            # Scale-aware tight reach near server's body/hand
            serve_reach_cap = max(cfg.serve_max_reach_px, 0.34 * closest_bh)
            if (v_in is None or sp_in_val < 2.2) and sp_out_val >= 3.2 and d_min <= serve_reach_cap:
                travel_14f, n_obs_14f, _, _ = _max_outgoing_travel(
                    obs_x, obs_y, obs_valid, t, sx, sy, horizon_frames=14
                )
                if travel_14f >= cfg.serve_travel_14f_px and n_obs_14f >= 3:
                    srv_score = float(np.clip((sp_out_val - 2.2) / 10.5, 0.0, 1.0)) * prox_score * 0.90
                    if srv_score >= cfg.serve_score_thresh:
                        serve_scores[t] = srv_score
                        serve_side[t] = "player_top" if d_top <= d_bot else "player_bottom"
                        serve_dist[t] = d_min
                        serve_imp[t] = sp_out_val

        # Case A: Standard mid-rally contact (both v_in and v_out available)
        if v_in is not None and v_out is not None:
            sp_in = float(np.linalg.norm(v_in))
            sp_out = float(np.linalg.norm(v_out))
            imp = float(np.linalg.norm(v_out - v_in))
            impulses[t] = imp
            sp_out_arr[t] = sp_out

            if sp_in > 1.5 and sp_out > 1.5:
                cos_a = float(np.clip(np.dot(v_in, v_out) / (sp_in * sp_out), -1.0, 1.0))
                ang_deg = float(np.degrees(np.arccos(cos_a)))
            elif sp_out >= 5.0 and sp_in <= 1.5:
                ang_deg = 90.0
            else:
                ang_deg = 0.0
            angles[t] = ang_deg

            # Gravity-apex rejection: mild downward bend with small impulse is free-fall apex
            if imp < 5.5 and ang_deg < 45.0:
                continue

            # Outgoing travel guard (rejects stationary shuttle jitter / in-hand fidgeting)
            if cfg.min_outgoing_travel_px > 0.0:
                out_travel_8f, _, _, _ = _max_outgoing_travel(
                    obs_x, obs_y, obs_valid, t, sx, sy, horizon_frames=8
                )
                if out_travel_8f < cfg.min_outgoing_travel_px:
                    continue

            side = _resolve_hitter_side(
                t, sx, sy, d_top, d_bot, v_out, obs_y, obs_valid,
                top_present, top_bbox, top_kpts, bot_present, bot_bbox, bot_kpts, cfg,
            )

            # Fix 4a: Scale-normalized floor-bounce guard
            if cfg.use_deadball_filter:
                h_bbox = top_bbox[t] if side == "player_top" else bot_bbox[t]
                h_kpts = top_kpts[t] if side == "player_top" else bot_kpts[t]
                if _is_floor_bounce(sx, sy, v_in, v_out, h_bbox, h_kpts, cfg):
                    continue

            vy_flip = 1.0 if (v_in[1] * v_out[1] < -4.0) else (0.5 if (v_in[1] * v_out[1] < 0) else 0.0)
            ang_score = float(np.clip((ang_deg - 25.0) / 95.0, 0.0, 1.0))
            imp_score = float(np.clip((imp - 4.0) / 22.0, 0.0, 1.0))

            dir_kinematic = 0.45 * ang_score + 0.35 * imp_score + 0.20 * vy_flip
            if cfg.use_chord_velocity:
                # Collinear smash acceleration: a falling lob smashed steep downward has small
                # angle change & no vy_flip, but huge positive speed impulse (sp_out >> sp_in)
                # that free-fall gravity (~1 px/f^2) cannot produce.
                accel_gain = max(0.0, sp_out - sp_in)
                accel_score = float(np.clip((accel_gain - 7.0) / 15.0, 0.0, 1.0)) if sp_out >= 14.0 else 0.0
                kinematic_score = max(dir_kinematic, 0.55 * accel_score + 0.45 * imp_score)
            else:
                kinematic_score = dir_kinematic
            score = kinematic_score * prox_mult

            scores[t] = score
            best_side[t] = side
            best_dist[t] = d_top if side == "player_top" else d_bot

        # Case B: Serve / rally start where shuttle only appears right after impact (v_out only)
        elif v_in is None and v_out is not None:
            sp_out = float(np.linalg.norm(v_out))
            sp_out_arr[t] = sp_out
            prior_obs = int(obs_valid[max(0, t - 6) : t].sum())
            if prior_obs == 0 and sp_out >= 5.5 and d_min <= 95.0:
                if cfg.min_outgoing_travel_px > 0.0:
                    out_travel_8f, _, _, _ = _max_outgoing_travel(
                        obs_x, obs_y, obs_valid, t, sx, sy, horizon_frames=8
                    )
                    if out_travel_8f < cfg.min_outgoing_travel_px:
                        continue
                impulses[t] = sp_out
                angles[t] = 90.0
                score = float(np.clip((sp_out - 4.0) / 16.0, 0.0, 1.0)) * prox_score * 0.85
                side = "player_top" if (d_top < d_bot) else "player_bottom"
                scores[t] = score
                best_side[t] = side
                best_dist[t] = d_min

    # Step 3: Non-maximum suppression (Bugfix #1: strict local maximum before greedy NMS)
    raw_cands = [int(t) for t in np.flatnonzero(scores >= cfg.hit_score_thresh)]
    if cfg.use_local_max_nms:
        candidates = [
            t for t in raw_cands
            if (t == 0 or scores[t] >= scores[t - 1])
            and (t == n - 1 or scores[t] >= scores[t + 1])
        ]
    else:
        candidates = raw_cands

    candidates.sort(key=lambda t: -scores[t])
    selected: list[int] = []
    for t in candidates:
        if all(abs(t - s) >= cfg.min_hit_gap_frames for s in selected):
            selected.append(t)
    selected.sort()

    # Step 3b (Fix 3): Inject rally-start Serve Onset hits ONLY when preceded by quiet pre-window
    # and followed by a real rally stroke within rally_split_gap_sec
    if cfg.use_serve_onset and selected:
        # Group preliminary hits into tentative rallies (include 1-hit tentative clusters that might be
        # a 2-stroke rally missing its serve!)
        tent_rallies: list[list[int]] = [[selected[0]]]
        for t in selected[1:]:
            if float(timestamp_sec[t] - timestamp_sec[tent_rallies[-1][-1]]) > cfg.rally_split_gap_sec:
                tent_rallies.append([t])
            else:
                tent_rallies[-1].append(t)

        # Collect local maxima of serve_scores
        srv_raw = [int(t) for t in np.flatnonzero(serve_scores >= cfg.serve_score_thresh)]
        srv_cands = [
            t for t in srv_raw
            if (t == 0 or serve_scores[t] >= serve_scores[t - 1])
            and (t == n - 1 or serve_scores[t] >= serve_scores[t + 1])
        ]
        if srv_cands:
            added_serves: list[int] = []
            for r_idx, r_cluster in enumerate(tent_rallies):
                first_hit = r_cluster[0]
                prev_rally_end_ts = (
                    float(timestamp_sec[tent_rallies[r_idx - 1][-1]]) if r_idx > 0 else -1e9
                )
                first_ts = float(timestamp_sec[first_hit])

                # Look for serve onset candidate strictly before first_hit (within 0.3s..2.2s prior)
                # and at least serve_quiet_pre_sec after the previous rally ended
                valid_srv = [
                    t for t in srv_cands
                    if (first_hit - t) >= cfg.min_hit_gap_frames
                    and 0.25 <= (first_ts - float(timestamp_sec[t])) <= min(2.2, cfg.rally_split_gap_sec)
                    and (float(timestamp_sec[t]) - prev_rally_end_ts) >= cfg.serve_quiet_pre_sec
                    and all(abs(t - s) >= cfg.min_hit_gap_frames for s in selected)
                    and all(abs(t - s) >= cfg.min_hit_gap_frames for s in added_serves)
                ]
                if not valid_srv:
                    continue
                # Pick highest-scoring serve candidate in this pre-rally window
                t_best = max(valid_srv, key=lambda t: (serve_scores[t], -abs(first_ts - float(timestamp_sec[t]))))
                added_serves.append(t_best)
                scores[t_best] = serve_scores[t_best]
                angles[t_best] = 90.0
                impulses[t_best] = serve_imp[t_best]
                sp_out_arr[t_best] = serve_imp[t_best]
                best_side[t_best] = serve_side[t_best]
                best_dist[t_best] = serve_dist[t_best]

            if added_serves:
                selected = sorted(selected + added_serves)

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
        if cfg.use_deadball_filter and len(r_hits) >= 3:
            r_hits = _trim_physical_trailing_deadball(
                r_hits, timestamp_sec, obs_x, obs_y, obs_valid, hit_xy,
                scores, impulses, sp_out_arr, best_side, cfg,
            )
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
