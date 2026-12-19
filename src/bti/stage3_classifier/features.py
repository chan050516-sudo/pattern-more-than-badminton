"""Stage 3 feature extraction: hip-normalized pose sequences, OBSERVED-only trajectory
sequences, and handcrafted tabular features for traditional ML baselines.
"""

from __future__ import annotations

import numpy as np

from bti.stage1_perception.court import COURT_LENGTH_M, NET_Y_M, SINGLES_WIDTH_M

WINDOW_RADIUS = 15
WINDOW_LEN = 2 * WINDOW_RADIUS + 1  # 31 frames (~1.03s @ 30fps)

# Canonical 8 tactical super-classes (exact Proposal v3.1 order)
CANONICAL_CLASSES: tuple[str, ...] = (
    "serve",
    "clear",
    "smash",
    "drop",
    "drive_push",
    "lift",
    "net",
    "rush",
)
CANONICAL_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
NUM_CANONICAL = len(CANONICAL_CLASSES)

# ShuttleSet official 18 classes (canonical Traditional Chinese strings observed in CSVs)
RAW18_CLASSES: tuple[str, ...] = (
    "發短球",
    "發長球",
    "長球",
    "殺球",
    "點扣",
    "切球",
    "過度切球",
    "平球",
    "小平球",
    "後場抽平球",
    "推球",
    "防守回抽",
    "挑球",
    "防守回挑",
    "放小球",
    "擋小球",
    "勾球",
    "撲球",
)
RAW18_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(RAW18_CLASSES)}
NUM_RAW18 = len(RAW18_CLASSES)

# Sequence dimensions:
# Pose: 12 body keypoints (5..16) * (norm_x, norm_y, conf) = 36 + hitter_anchor(2) + opp_anchor(2) + side_sign(1) = 41
POSE_DIM = 41
# Traj: rel_sx, rel_sy, sx_norm, sy_norm, vx_norm, vy_norm, ax_norm, ay_norm, cos_turn, obs_mask = 10
TRAJ_DIM = 10


def _body_anchor_and_scale(kpts_17: np.ndarray) -> tuple[float, float, float]:
    """Compute hitter hip-center (cx, cy) and torso scale (px) for scale-invariant normalization."""
    l_sh, r_sh = kpts_17[5], kpts_17[6]
    l_hp, r_hp = kpts_17[11], kpts_17[12]

    sh_pts = [p[:2] for p in (l_sh, r_sh) if p[2] > 0.25 and p[0] > 0]
    hp_pts = [p[:2] for p in (l_hp, r_hp) if p[2] > 0.25 and p[0] > 0]

    if hp_pts:
        hip_c = np.mean(hp_pts, axis=0)
    elif sh_pts:
        hip_c = np.mean(sh_pts, axis=0) + np.array([0.0, 40.0])
    else:
        valid = kpts_17[5:17]
        valid = valid[valid[:, 2] > 0.25]
        hip_c = np.mean(valid[:, :2], axis=0) if len(valid) > 0 else np.array([640.0, 450.0])

    if sh_pts and hp_pts:
        sh_c = np.mean(sh_pts, axis=0)
        scale = float(np.linalg.norm(sh_c - hip_c))
    else:
        scale = 45.0

    scale = float(np.clip(scale, 18.0, 180.0))
    return float(hip_c[0]), float(hip_c[1]), scale


def extract_stroke_window_features(
    hitter_kpts_win: np.ndarray,       # (31, 17, 3)
    hitter_anchor_win: np.ndarray,     # (31, 2) meters (may contain NaN)
    opp_anchor_win: np.ndarray,        # (31, 2) meters (may contain NaN)
    shuttle_xy_win: np.ndarray,        # (31, 2) pixels (NaN when not OBSERVED)
    shuttle_obs_mask_win: np.ndarray,  # (31,) bool (True ONLY for OBSERVED frames!)
    hitter_is_bottom: bool,
    frame_w: float = 1280.0,
    frame_h: float = 720.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Extract aligned (X_pose [31,41], X_traj [31,10], X_tab [D], quality_meta) for one stroke."""
    T = WINDOW_LEN
    side_sign = 1.0 if hitter_is_bottom else -1.0

    # Reference torso scale from central frames [12..18] for temporal consistency
    scales = []
    hip_centers = np.zeros((T, 2), dtype=np.float32)
    for t in range(T):
        cx, cy, sc = _body_anchor_and_scale(hitter_kpts_win[t])
        hip_centers[t] = (cx, cy)
        if 11 <= t <= 19:
            scales.append(sc)
    ref_scale = float(np.median(scales)) if scales else 45.0

    # --- 1. Pose sequence (31, 41) ---
    x_pose = np.zeros((T, POSE_DIM), dtype=np.float32)
    for t in range(T):
        cx, cy = float(hip_centers[t, 0]), float(hip_centers[t, 1])
        body = hitter_kpts_win[t, 5:17]  # (12, 3)
        norm_xy = np.zeros((12, 2), dtype=np.float32)
        confs = body[:, 2].astype(np.float32)
        valid = (confs > 0.15) & (body[:, 0] > 0) & (body[:, 1] > 0)
        norm_xy[valid, 0] = np.clip((body[valid, 0] - cx) / ref_scale, -4.0, 4.0)
        norm_xy[valid, 1] = np.clip((body[valid, 1] - cy) / ref_scale, -4.0, 4.0)

        h_anc = hitter_anchor_win[t]
        o_anc = opp_anchor_win[t]
        if not np.isnan(h_anc[0]):
            hx_n = float(h_anc[0]) / SINGLES_WIDTH_M
            hd_n = ((float(h_anc[1]) - NET_Y_M) if hitter_is_bottom else (NET_Y_M - float(h_anc[1]))) / NET_Y_M
        else:
            hx_n, hd_n = 0.5, 0.5
        if not np.isnan(o_anc[0]):
            ox_n = float(o_anc[0]) / SINGLES_WIDTH_M
            od_n = ((NET_Y_M - float(o_anc[1])) if hitter_is_bottom else (float(o_anc[1]) - NET_Y_M)) / NET_Y_M
        else:
            ox_n, od_n = 0.5, 0.5

        x_pose[t, 0:24] = norm_xy.reshape(-1)
        x_pose[t, 24:36] = confs
        x_pose[t, 36:41] = [
            np.clip(hx_n, -0.5, 1.5),
            np.clip(hd_n, -0.5, 1.5),
            np.clip(ox_n, -0.5, 1.5),
            np.clip(od_n, -0.5, 1.5),
            side_sign,
        ]

    # --- 2. OBSERVED-only Trajectory sequence (31, 10) ---
    x_traj = np.zeros((T, TRAJ_DIM), dtype=np.float32)
    vel = np.zeros((T, 2), dtype=np.float32)
    vel_valid = np.zeros(T, dtype=bool)
    obs = shuttle_obs_mask_win.astype(bool)

    for t in range(T):
        if obs[t] and not np.isnan(shuttle_xy_win[t, 0]):
            sx, sy = float(shuttle_xy_win[t, 0]), float(shuttle_xy_win[t, 1])
            cx, cy = float(hip_centers[t, 0]), float(hip_centers[t, 1])
            x_traj[t, 0] = float(np.clip((sx - cx) / ref_scale, -12.0, 12.0))
            x_traj[t, 1] = float(np.clip((sy - cy) / ref_scale, -12.0, 12.0))
            x_traj[t, 2] = sx / frame_w
            x_traj[t, 3] = sy / frame_h
            x_traj[t, 9] = 1.0

    # Velocity strictly between nearby OBSERVED frames (dt <= 3)
    obs_idx = np.flatnonzero(obs & (~np.isnan(shuttle_xy_win[:, 0])))
    for k in range(1, len(obs_idx)):
        t0, t1 = int(obs_idx[k - 1]), int(obs_idx[k])
        dt = t1 - t0
        if 1 <= dt <= 3:
            vx = (shuttle_xy_win[t1, 0] - shuttle_xy_win[t0, 0]) / dt
            vy = (shuttle_xy_win[t1, 1] - shuttle_xy_win[t0, 1]) / dt
            vel[t1] = (vx, vy)
            vel_valid[t1] = True
            x_traj[t1, 4] = float(np.clip(vx / 40.0, -3.0, 3.0))
            x_traj[t1, 5] = float(np.clip(vy / 40.0, -3.0, 3.0))

    # Acceleration & turn cosine strictly between valid velocities
    for k in range(2, len(obs_idx)):
        t_prev, t_cur = int(obs_idx[k - 1]), int(obs_idx[k])
        if vel_valid[t_prev] and vel_valid[t_cur] and (t_cur - t_prev) <= 3:
            dt = t_cur - t_prev
            ax = (vel[t_cur, 0] - vel[t_prev, 0]) / dt
            ay = (vel[t_cur, 1] - vel[t_prev, 1]) / dt
            x_traj[t_cur, 6] = float(np.clip(ax / 40.0, -3.0, 3.0))
            x_traj[t_cur, 7] = float(np.clip(ay / 40.0, -3.0, 3.0))
            n1 = float(np.linalg.norm(vel[t_prev]))
            n2 = float(np.linalg.norm(vel[t_cur]))
            if n1 > 2.0 and n2 > 2.0:
                x_traj[t_cur, 8] = float(np.clip(np.dot(vel[t_prev], vel[t_cur]) / (n1 * n2), -1.0, 1.0))

    # --- 3. Handcrafted domain tabular features (~66 dims for LogisticRegression / RF / LightGBM) ---
    tab: list[float] = []
    center_t = WINDOW_RADIUS

    # 3a. Court spatial context (hitter & opponent at t=0, pre/post displacement)
    tab.extend(x_pose[center_t, 36:41].tolist())  # 5 dims: hx, h_dist_net, ox, o_dist_net, side_sign
    # Hitter displacement pre [-8..0] & post [0..+8]
    for a, b in ((center_t - 8, center_t), (center_t, center_t + 8)):
        if not np.isnan(hitter_anchor_win[a, 0]) and not np.isnan(hitter_anchor_win[b, 0]):
            d = hitter_anchor_win[b] - hitter_anchor_win[a]
            tab.extend([float(d[0]), float(d[1]), float(np.linalg.norm(d))])
        else:
            tab.extend([0.0, 0.0, 0.0])  # +6 -> 11

    # 3b. Pose dynamics at key moments (wrists 9,10 -> body idx 4,5; elbows 7,8 -> 2,3; shoulders 5,6 -> 0,1)
    # Extract normalized x, y of L/R wrist & L/R shoulder at t = -6, -3, 0, +3, +6
    for tt in (center_t - 6, center_t - 3, center_t, center_t + 3, center_t + 6):
        pts = x_pose[tt, 0:24].reshape(12, 2)
        # L_sh(0), R_sh(1), L_wr(4), R_wr(5)
        tab.extend(pts[4].tolist())  # L wrist
        tab.extend(pts[5].tolist())  # R wrist
        # Shoulder horizontal twist (great for backhand/aroundhead!)
        tab.append(float(pts[1, 0] - pts[0, 0]))
        # Higher wrist y above shoulder (negative y = above!)
        sh_y = 0.5 * (float(pts[0, 1]) + float(pts[1, 1]))
        tab.append(float(min(pts[4, 1], pts[5, 1]) - sh_y))  # +6 per timestamp * 5 = +30 -> 41

    # Wrist velocity around impact (t=-2 -> t=+2)
    p_m2 = x_pose[center_t - 2, 0:24].reshape(12, 2)
    p_p2 = x_pose[center_t + 2, 0:24].reshape(12, 2)
    lw_v = p_p2[4] - p_m2[4]
    rw_v = p_p2[5] - p_m2[5]
    tab.extend([float(lw_v[0]), float(lw_v[1]), float(np.linalg.norm(lw_v)),
                float(rw_v[0]), float(rw_v[1]), float(np.linalg.norm(rw_v))])  # +6 -> 47

    # 3c. Shuttle trajectory kinematics (OBSERVED-only!)
    pre_obs = obs_idx[(obs_idx >= center_t - 7) & (obs_idx <= center_t)]
    post_obs = obs_idx[(obs_idx >= center_t) & (obs_idx <= center_t + 7)]
    post_far = obs_idx[(obs_idx >= center_t) & (obs_idx <= center_t + 14)]

    # Pre-hit velocity
    if len(pre_obs) >= 2:
        t0, t1 = int(pre_obs[0]), int(pre_obs[-1])
        v_pre = (shuttle_xy_win[t1] - shuttle_xy_win[t0]) / max(1, t1 - t0)
        sp_pre = float(np.linalg.norm(v_pre))
    else:
        v_pre, sp_pre = np.zeros(2), 0.0

    # Post-hit initial velocity & launch angle
    if len(post_obs) >= 2:
        t0, t1 = int(post_obs[0]), int(post_obs[-1])
        v_post = (shuttle_xy_win[t1] - shuttle_xy_win[t0]) / max(1, t1 - t0)
        sp_post = float(np.linalg.norm(v_post))
        launch_ang = float(np.degrees(np.arctan2(-v_post[1], max(abs(v_post[0]), 1e-3))))
    else:
        v_post, sp_post, launch_ang = np.zeros(2), 0.0, 0.0

    # Post-hit far travel & peak height (distinguishes clear/lift vs drop/net/smash!)
    if len(post_far) >= 2:
        t0, t1 = int(post_far[0]), int(post_far[-1])
        far_disp = shuttle_xy_win[t1] - shuttle_xy_win[t0]
        min_y_norm = float(np.min(shuttle_xy_win[post_far, 1])) / frame_h
        max_y_norm = float(np.max(shuttle_xy_win[post_far, 1])) / frame_h
        exited_top = 1.0 if (min_y_norm <= 0.085 and np.any(~obs[t0 : min(T, t1 + 4)])) else 0.0
    else:
        far_disp = np.zeros(2)
        min_y_norm, max_y_norm, exited_top = 0.5, 0.5, 0.0

    # Turn angle & impulse at impact
    impulse = float(np.linalg.norm(v_post - v_pre)) if (sp_pre > 0 and sp_post > 0) else sp_post
    if sp_pre > 1.5 and sp_post > 1.5:
        turn_cos = float(np.clip(np.dot(v_pre, v_post) / (sp_pre * sp_post), -1.0, 1.0))
    else:
        turn_cos = 0.0

    # Contact height relative to shoulder/hip at t=0 (or nearest observed within ±2)
    near_obs = obs_idx[np.abs(obs_idx - center_t) <= 2]
    if len(near_obs) > 0:
        nt = int(near_obs[np.argmin(np.abs(near_obs - center_t))])
        rel_sx, rel_sy = float(x_traj[nt, 0]), float(x_traj[nt, 1])
        has_hit_obs = 1.0
    else:
        rel_sx, rel_sy, has_hit_obs = 0.0, 0.0, 0.0

    obs_ratio_all = float(obs.mean())
    obs_ratio_post = float(obs[center_t:].mean())
    pose_conf_mean = float(np.mean(x_pose[:, 24:36]))

    tab.extend([
        float(v_pre[0]) / 40.0,
        float(v_pre[1]) / 40.0,
        sp_pre / 40.0,
        float(v_post[0]) / 40.0,
        float(v_post[1]) / 40.0,
        sp_post / 40.0,
        launch_ang / 90.0,
        float(far_disp[0]) / frame_w,
        float(far_disp[1]) / frame_h,
        min_y_norm,
        max_y_norm,
        exited_top,
        impulse / 40.0,
        turn_cos,
        rel_sx,
        rel_sy,
        has_hit_obs,
        obs_ratio_all,
        obs_ratio_post,
        pose_conf_mean,
    ])  # +20 -> 67 dims total

    x_tab = np.nan_to_num(np.array(tab, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    quality = {
        "shuttle_obs_ratio": round(obs_ratio_all, 4),
        "shuttle_obs_ratio_post": round(obs_ratio_post, 4),
        "pose_conf_mean": round(pose_conf_mean, 4),
        "has_hit_obs": bool(has_hit_obs > 0.5),
    }
    return x_pose, x_traj, x_tab, quality
