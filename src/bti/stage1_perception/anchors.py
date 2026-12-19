"""Player dual-variable position decoupling (body_position_2d vs court_anchor_position).

Follows v3.1 physical definitions:
  - `body_position_2d`: 17 COCO keypoints in image coordinates (for pose/action modeling only).
  - `court_anchor_position`: ground contact point projected to the 5.18m x 13.40m singles plane,
    estimated from bounding-box bottom center + visible ankle points + ground-contact/jump check.
    Never naively averages hip/knee/ankle as a ground point.
    Flags `anchor_uncertainty_flag=True` (or UNKNOWN) on jump, slide, or severe lower-body occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from bti.stage1_perception.court import CourtCalibration, NET_Y_M

# COCO keypoint indices (body/limb keypoints 5..16 exclude face 0..4 to avoid
# directional confidence bias when player_bottom faces away from camera)
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16
BODY_KEYPOINT_SLICE = slice(5, 17)


@dataclass
class PlayerObservation:
    side: Literal["player_top", "player_bottom"]
    bbox_xyxy: tuple[float, float, float, float]
    keypoints_xyc: np.ndarray  # (17, 3): x, y, conf
    pose_confidence_mean: float
    anchor_px: tuple[float, float] | None
    anchor_court_m: tuple[float, float] | Literal["UNKNOWN"]
    anchor_uncertainty_flag: bool
    uncertainty_reasons: list[str]
    method: str


def estimate_ground_anchor(
    bbox_xyxy: tuple[float, float, float, float],
    keypoints_xyc: np.ndarray,
    calibration: CourtCalibration,
    ankle_conf_thresh: float = 0.45,
    bbox_bottom_jump_ratio: float = 0.20,
    ankle_asym_ratio: float = 0.26,
) -> tuple[tuple[float, float] | None, tuple[float, float] | Literal["UNKNOWN"], bool, list[str], str]:
    """Estimate ground-contact anchor (px and meters) plus explicit uncertainty signals.

    Strategy:
      - Primary anchor: when both ankles are visible (>= ankle_conf_thresh) and consistent with
        bbox bottom, use weighted midpoint of lower/contact ankles blended with bbox bottom x.
      - Single visible ankle: blend that ankle y with bbox bottom x, mark mild uncertainty if
        large discrepancy exists.
      - Occluded ankles: fall back to bbox bottom-center, set `anchor_uncertainty_flag=True`.
      - Jump/airborne check: if both visible ankles sit abnormally high above bbox bottom or
        if vertical ankle-to-bbox-height ratio shrinks/elevates sharply (refined temporally in
        `smooth_player_anchors`), flag uncertainty.
    """
    x1, y1, x2, y2 = bbox_xyxy
    bbox_h = max(1.0, y2 - y1)
    bbox_bot_center = (0.5 * (x1 + x2), float(y2))

    la = keypoints_xyc[LEFT_ANKLE]
    ra = keypoints_xyc[RIGHT_ANKLE]
    la_vis = float(la[2]) >= ankle_conf_thresh and la[0] > 0 and la[1] > 0
    ra_vis = float(ra[2]) >= ankle_conf_thresh and ra[0] > 0 and ra[1] > 0

    reasons: list[str] = []
    uncertain = False

    if la_vis and ra_vis:
        # Take ground-contact weighted estimate: the lower ankle (larger y in image coords)
        # is closer to the ground during lunges/strides.
        ankle_x = 0.5 * (float(la[0]) + float(ra[0]))
        ankle_y_low = max(float(la[1]), float(ra[1]))
        ankle_y_mid = 0.5 * (float(la[1]) + float(ra[1]))
        # Check if ankles are suspended far above bbox bottom (occlusion/bbox artifact)
        if (y2 - ankle_y_low) / bbox_h > bbox_bottom_jump_ratio:
            uncertain = True
            reasons.append("ANKLES_ELEVATED_IN_BBOX")
        # Blend lower-ankle y and bbox bottom for stability on court plane
        anchor_px = (0.65 * ankle_x + 0.35 * bbox_bot_center[0], 0.70 * ankle_y_low + 0.30 * float(y2))
        method = "both_ankles_bbox_blend"
        # Extreme vertical spread between ankles indicates aerial scissor-kick / jump takeoff
        # (grounded near-court lunges routinely reach ~0.16-0.23*bh under monocular perspective)
        if abs(float(la[1]) - float(ra[1])) / bbox_h > ankle_asym_ratio:
            uncertain = True
            reasons.append("ASYMMETRIC_ANKLE_HEIGHT")
        _ = ankle_y_mid
    elif la_vis or ra_vis:
        vis_a = la if la_vis else ra
        anchor_px = (0.5 * float(vis_a[0]) + 0.5 * bbox_bot_center[0], 0.5 * float(vis_a[1]) + 0.5 * float(y2))
        uncertain = True
        reasons.append("SINGLE_ANKLE_VISIBLE")
        method = "single_ankle_bbox_blend"
    else:
        anchor_px = bbox_bot_center
        uncertain = True
        reasons.append("LOWER_BODY_OCCLUDED_BBOX_FALLBACK")
        method = "bbox_bottom_fallback"

    court_m = calibration.img_to_court(anchor_px[0], anchor_px[1])
    if not (-3.0 <= court_m[0] <= 8.5 and -4.0 <= court_m[1] <= 17.5):
        reasons.append("OUT_OF_COURT_BOUNDS")
        return anchor_px, "UNKNOWN", True, reasons, method

    return anchor_px, (round(court_m[0], 4), round(court_m[1], 4)), uncertain, reasons, method


def select_singles_players(
    boxes_xyxy: np.ndarray,
    keypoints_xyc: np.ndarray,
    calibration: CourtCalibration,
) -> dict[Literal["player_top", "player_bottom"], PlayerObservation | None]:
    """Filter YOLOv8-Pose detections to the 2 active singles players inside the court polygon."""
    court_poly = calibration.court_polygon_px(margin_x_m=1.4, margin_y_m=2.0)

    top_candidates: list[tuple[float, PlayerObservation]] = []
    bot_candidates: list[tuple[float, PlayerObservation]] = []

    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        kpts = keypoints_xyc[i]
        foot_pt = (0.5 * (x1 + x2), float(y2))
        inside = cv2.pointPolygonTest(court_poly, foot_pt, False) >= 0
        if not inside:
            continue

        anchor_px, anchor_m, uncertain, reasons, method = estimate_ground_anchor(
            (x1, y1, x2, y2), kpts, calibration
        )
        if anchor_m == "UNKNOWN":
            continue

        # Score candidate by proximity to court center + bbox area (filters line judges at edges)
        cx_m, cy_m = anchor_m
        dist_from_centerline = abs(cx_m - 2.59)
        bbox_area = max(1.0, (x2 - x1) * (y2 - y1))
        # Use body/limb keypoints (5..16) so rear-facing bottom player isn't penalized by face keypoints
        pose_mean = float(np.mean(kpts[BODY_KEYPOINT_SLICE, 2])) if len(kpts) >= 17 else 0.0
        score = pose_mean * np.sqrt(bbox_area) - 18.0 * dist_from_centerline

        side: Literal["player_top", "player_bottom"] = "player_top" if cy_m < NET_Y_M else "player_bottom"
        obs = PlayerObservation(
            side=side,
            bbox_xyxy=(x1, y1, x2, y2),
            keypoints_xyc=kpts,
            pose_confidence_mean=round(pose_mean, 4),
            anchor_px=anchor_px,
            anchor_court_m=anchor_m,
            anchor_uncertainty_flag=uncertain,
            uncertainty_reasons=reasons,
            method=method,
        )
        if side == "player_top":
            top_candidates.append((score, obs))
        else:
            bot_candidates.append((score, obs))

    top_best = max(top_candidates, key=lambda x: x[0])[1] if top_candidates else None
    bot_best = max(bot_candidates, key=lambda x: x[0])[1] if bot_candidates else None
    return {"player_top": top_best, "player_bottom": bot_best}


def smooth_court_anchors(
    observations: list[PlayerObservation | None],
    window: int = 5,
    jump_y_spike_px: float = 22.0,
) -> list[PlayerObservation | None]:
    """Apply light temporal median smoothing to 2D court anchors and detect jump spikes.

    If a player's bbox bottom rises abruptly (negative delta_y in image coords) relative to
    the local temporal baseline, flag `POSSIBLE_JUMP_AIRBORNE` rather than silently corrupting
    the ground plane projection.
    """
    n = len(observations)
    if n == 0:
        return observations

    half = window // 2
    y_bots = [obs.bbox_xyxy[3] if obs is not None else np.nan for obs in observations]
    xs = [
        obs.anchor_court_m[0] if (obs is not None and obs.anchor_court_m != "UNKNOWN") else np.nan
        for obs in observations
    ]
    ys = [
        obs.anchor_court_m[1] if (obs is not None and obs.anchor_court_m != "UNKNOWN") else np.nan
        for obs in observations
    ]

    out: list[PlayerObservation | None] = []
    for i, obs in enumerate(observations):
        if obs is None or obs.anchor_court_m == "UNKNOWN":
            out.append(obs)
            continue

        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        local_y_bots = [v for v in y_bots[lo:hi] if not np.isnan(v)]
        local_xs = [v for v in xs[lo:hi] if not np.isnan(v)]
        local_ys = [v for v in ys[lo:hi] if not np.isnan(v)]

        reasons = list(obs.uncertainty_reasons)
        uncertain = obs.anchor_uncertainty_flag

        if local_y_bots:
            baseline_y_bot = float(np.percentile(local_y_bots, 85))
            if baseline_y_bot - obs.bbox_xyxy[3] > jump_y_spike_px:
                uncertain = True
                if "POSSIBLE_JUMP_AIRBORNE" not in reasons:
                    reasons.append("POSSIBLE_JUMP_AIRBORNE")

        sm_x = float(np.median(local_xs)) if local_xs else obs.anchor_court_m[0]
        sm_y = float(np.median(local_ys)) if local_ys else obs.anchor_court_m[1]

        out.append(
            PlayerObservation(
                side=obs.side,
                bbox_xyxy=obs.bbox_xyxy,
                keypoints_xyc=obs.keypoints_xyc,
                pose_confidence_mean=obs.pose_confidence_mean,
                anchor_px=obs.anchor_px,
                anchor_court_m=(round(sm_x, 4), round(sm_y, 4)),
                anchor_uncertainty_flag=uncertain,
                uncertainty_reasons=reasons,
                method=obs.method,
            )
        )
    return out


def extract_torso_color_descriptor(frame_bgr: np.ndarray, obs: PlayerObservation) -> np.ndarray | None:
    """Extract a court-masked HSV histogram of a player's jersey/torso for side-switch Re-ID."""
    h, w = frame_bgr.shape[:2]
    kpts = obs.keypoints_xyc
    x1, y1, x2, y2 = obs.bbox_xyxy

    # Prefer shoulder-to-hip crop when visible, fallback to upper-middle bbox
    torso_pts = [kpts[i] for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP) if kpts[i, 2] > 0.35]
    if len(torso_pts) >= 3:
        xs = [float(p[0]) for p in torso_pts]
        ys = [float(p[1]) for p in torso_pts]
        rx1, rx2 = max(0, int(min(xs)) - 2), min(w, int(max(xs)) + 2)
        ry1, ry2 = max(0, int(min(ys)) - 2), min(h, int(max(ys)) + 2)
    else:
        bh = y2 - y1
        bw = x2 - x1
        rx1, rx2 = max(0, int(x1 + 0.25 * bw)), min(w, int(x2 - 0.25 * bw))
        ry1, ry2 = max(0, int(y1 + 0.20 * bh)), min(h, int(y1 + 0.55 * bh))

    if rx2 - rx1 < 4 or ry2 - ry1 < 4:
        return None

    crop = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Exclude green court background pixels
    not_court = ~((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 45))
    mask = (not_court.astype(np.uint8) * 255)
    if int(not_court.sum()) < 16:
        return None

    # Combine H-S (chroma) and V (brightness: crucial for white vs dark-blue jerseys!)
    hist_hs = cv2.calcHist([hsv], [0, 1], mask, [12, 6], [0, 180, 0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], mask, [16], [0, 256]).flatten()
    hist_hs = hist_hs / max(1e-6, float(hist_hs.sum()))
    hist_v = hist_v / max(1e-6, float(hist_v.sum()))
    desc = np.concatenate([0.55 * hist_hs, 0.45 * hist_v]).astype(np.float32)
    return desc / max(1e-6, float(np.linalg.norm(desc)))


class JerseyIdentityResolver:
    """Resolves persistent P1 / P2 player IDs across sets and side switches via torso color."""

    def __init__(
        self,
        p1_ref: np.ndarray,
        p2_ref: np.ndarray,
        min_margin: float = 0.06,
    ) -> None:
        self.p1_ref = p1_ref / max(1e-6, float(np.linalg.norm(p1_ref)))
        self.p2_ref = p2_ref / max(1e-6, float(np.linalg.norm(p2_ref)))
        self.min_margin = min_margin

    def resolve_segment(
        self,
        frames_bgr: list[np.ndarray],
        top_obs: list[PlayerObservation | None],
        bot_obs: list[PlayerObservation | None],
        sample_stride: int = 10,
    ) -> tuple[str, str, float, bool]:
        """Determine (top_player_id, bottom_player_id, margin, is_ambiguous) for one segment."""
        normal_scores: list[float] = []  # top=P1, bot=P2
        swapped_scores: list[float] = []  # top=P2, bot=P1

        for i in range(0, len(frames_bgr), max(1, sample_stride)):
            t_o, b_o = top_obs[i], bot_obs[i]
            if t_o is None or b_o is None:
                continue
            dt = extract_torso_color_descriptor(frames_bgr[i], t_o)
            db = extract_torso_color_descriptor(frames_bgr[i], b_o)
            if dt is None or db is None:
                continue
            s_norm = float(np.dot(dt, self.p1_ref) + np.dot(db, self.p2_ref))
            s_swap = float(np.dot(dt, self.p2_ref) + np.dot(db, self.p1_ref))
            normal_scores.append(s_norm)
            swapped_scores.append(s_swap)

        if not normal_scores:
            return "UNKNOWN", "UNKNOWN", 0.0, True

        margin = float(np.median(normal_scores) - np.median(swapped_scores))
        if abs(margin) < self.min_margin:
            return "UNKNOWN", "UNKNOWN", round(margin, 4), True
        if margin > 0:
            return "P1", "P2", round(margin, 4), False
        return "P2", "P1", round(margin, 4), False
