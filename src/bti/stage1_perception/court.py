"""BWF Singles Court (5.18m x 13.40m) homography calibration & 2D radar rendering.

All metric coordinates strictly use the BWF singles playing area:
  x in [0.0, 5.18] meters  (left singles sideline -> right singles sideline)
  y in [0.0, 13.40] meters (far/top baseline -> near/bottom baseline)
  Net sits at y = 6.70m.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from bti.schemas.ontology import InterceptionZone

SINGLES_WIDTH_M = 5.18
DOUBLES_WIDTH_M = 6.10
SIDE_ALLEY_M = (DOUBLES_WIDTH_M - SINGLES_WIDTH_M) / 2.0  # 0.46 m exact BWF spec
COURT_LENGTH_M = 13.40
NET_Y_M = COURT_LENGTH_M / 2.0  # 6.70 m
SHORT_SERVICE_OFFSET_M = 1.98
DOUBLES_LONG_SERVICE_OFFSET_M = 0.76


@dataclass(frozen=True)
class CourtCalibration:
    """Perspective calibration mapping image pixels <-> BWF singles meters (5.18m x 13.40m)."""

    version: str
    singles_corners_px: np.ndarray  # shape (4, 2): TL, TR, BL, BR
    h_img_to_court: np.ndarray  # 3x3 float64
    h_court_to_img: np.ndarray  # 3x3 float64

    @classmethod
    def from_singles_corners(
        cls,
        top_left: tuple[float, float],
        top_right: tuple[float, float],
        bottom_left: tuple[float, float],
        bottom_right: tuple[float, float],
        version: str = "manual_singles_4pt_v1",
    ) -> CourtCalibration:
        src = np.array([top_left, top_right, bottom_left, bottom_right], dtype=np.float64)
        dst = np.array(
            [
                [0.0, 0.0],
                [SINGLES_WIDTH_M, 0.0],
                [0.0, COURT_LENGTH_M],
                [SINGLES_WIDTH_M, COURT_LENGTH_M],
            ],
            dtype=np.float64,
        )
        h_img_to_court = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(
            np.float64
        )
        h_court_to_img = np.linalg.inv(h_img_to_court)
        return cls(
            version=version,
            singles_corners_px=src,
            h_img_to_court=h_img_to_court,
            h_court_to_img=h_court_to_img,
        )

    @classmethod
    def from_doubles_corners(
        cls,
        top_left: tuple[float, float],
        top_right: tuple[float, float],
        bottom_left: tuple[float, float],
        bottom_right: tuple[float, float],
        version: str = "derived_singles_from_doubles_4pt_v1",
    ) -> CourtCalibration:
        """Convert 4 outer doubles corners (6.10m x 13.40m) to exact singles corners (5.18m x 13.40m)."""
        src_doubles = np.array([top_left, top_right, bottom_left, bottom_right], dtype=np.float32)
        dst_doubles = np.array(
            [
                [0.0, 0.0],
                [DOUBLES_WIDTH_M, 0.0],
                [0.0, COURT_LENGTH_M],
                [DOUBLES_WIDTH_M, COURT_LENGTH_M],
            ],
            dtype=np.float32,
        )
        h_d2i = cv2.getPerspectiveTransform(dst_doubles, src_doubles)
        singles_in_doubles = np.array(
            [
                [[SIDE_ALLEY_M, 0.0]],
                [[DOUBLES_WIDTH_M - SIDE_ALLEY_M, 0.0]],
                [[SIDE_ALLEY_M, COURT_LENGTH_M]],
                [[DOUBLES_WIDTH_M - SIDE_ALLEY_M, COURT_LENGTH_M]],
            ],
            dtype=np.float32,
        )
        singles_px = cv2.perspectiveTransform(singles_in_doubles, h_d2i).reshape(4, 2)
        return cls.from_singles_corners(
            top_left=tuple(singles_px[0]),
            top_right=tuple(singles_px[1]),
            bottom_left=tuple(singles_px[2]),
            bottom_right=tuple(singles_px[3]),
            version=version,
        )

    def img_to_court(self, x_px: float, y_px: float) -> tuple[float, float]:
        pt = np.array([[[x_px, y_px]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, self.h_img_to_court)[0, 0]
        return (float(out[0]), float(out[1]))

    def court_to_img(self, x_m: float, y_m: float) -> tuple[float, float]:
        pt = np.array([[[x_m, y_m]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, self.h_court_to_img)[0, 0]
        return (float(out[0]), float(out[1]))

    def draw_singles_overlay(self, frame_bgr: np.ndarray, draw_doubles_ref: bool = True) -> np.ndarray:
        """Overlay reprojected BWF singles lines (green) and optional doubles outer ref (yellow)."""
        vis = frame_bgr.copy()

        def _line(p1_m: tuple[float, float], p2_m: tuple[float, float], color: tuple[int, int, int], thick: int = 2):
            q1 = tuple(int(round(v)) for v in self.court_to_img(*p1_m))
            q2 = tuple(int(round(v)) for v in self.court_to_img(*p2_m))
            cv2.line(vis, q1, q2, color, thick, cv2.LINE_AA)

        # Optional outer doubles sidelines reference (-0.46m and 5.18+0.46m)
        if draw_doubles_ref:
            _line((-SIDE_ALLEY_M, 0.0), (-SIDE_ALLEY_M, COURT_LENGTH_M), (0, 215, 255), 1)
            _line((SINGLES_WIDTH_M + SIDE_ALLEY_M, 0.0), (SINGLES_WIDTH_M + SIDE_ALLEY_M, COURT_LENGTH_M), (0, 215, 255), 1)

        # Singles outer boundary (5.18m x 13.40m)
        _line((0.0, 0.0), (SINGLES_WIDTH_M, 0.0), (0, 255, 0), 2)
        _line((0.0, COURT_LENGTH_M), (SINGLES_WIDTH_M, COURT_LENGTH_M), (0, 255, 0), 2)
        _line((0.0, 0.0), (0.0, COURT_LENGTH_M), (0, 255, 0), 2)
        _line((SINGLES_WIDTH_M, 0.0), (SINGLES_WIDTH_M, COURT_LENGTH_M), (0, 255, 0), 2)

        # Net line (ground projection at y=6.70m)
        _line((0.0, NET_Y_M), (SINGLES_WIDTH_M, NET_Y_M), (255, 200, 0), 2)

        # Short service lines
        _line((0.0, NET_Y_M - SHORT_SERVICE_OFFSET_M), (SINGLES_WIDTH_M, NET_Y_M - SHORT_SERVICE_OFFSET_M), (0, 255, 0), 1)
        _line((0.0, NET_Y_M + SHORT_SERVICE_OFFSET_M), (SINGLES_WIDTH_M, NET_Y_M + SHORT_SERVICE_OFFSET_M), (0, 255, 0), 1)

        # Center service lines
        mid_x = SINGLES_WIDTH_M / 2.0
        _line((mid_x, 0.0), (mid_x, NET_Y_M - SHORT_SERVICE_OFFSET_M), (0, 255, 0), 1)
        _line((mid_x, NET_Y_M + SHORT_SERVICE_OFFSET_M), (mid_x, COURT_LENGTH_M), (0, 255, 0), 1)

        return vis

    def court_polygon_px(self, margin_x_m: float = 1.2, margin_y_m: float = 1.8) -> np.ndarray:
        """Return image-space polygon covering the singles court plus player run-off margin."""
        corners_m = [
            (-margin_x_m, -margin_y_m),
            (SINGLES_WIDTH_M + margin_x_m, -margin_y_m),
            (SINGLES_WIDTH_M + margin_x_m, COURT_LENGTH_M + margin_y_m),
            (-margin_x_m, COURT_LENGTH_M + margin_y_m),
        ]
        pts = [self.court_to_img(x, y) for x, y in corners_m]
        return np.array(pts, dtype=np.float32)

    def line_alignment_score(self, frame_bgr: np.ndarray, corridor_px: int = 3) -> float:
        """Measure how accurately projected static BWF court lines sit on painted white lines.

        Used by Stage 1 before reusing H on each kept shot segment to detect mid-match
        zoom/pan drift (v3.1 Stage 1 drift check).
        Returns a score in [0, 1]; values >= 0.55 indicate well-aligned static court lines.
        """
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # White court lines on green mat: high brightness V and low saturation S
        white_mask = ((hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 95)).astype(np.uint8)
        if corridor_px > 0:
            k = 2 * corridor_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            white_mask = cv2.dilate(white_mask, kernel)

        # Sample points along static painted lines (sidelines, baselines, short service lines)
        segments_m = [
            ((0.0, 0.0), (0.0, COURT_LENGTH_M), 40),
            ((SINGLES_WIDTH_M, 0.0), (SINGLES_WIDTH_M, COURT_LENGTH_M), 40),
            ((0.0, 0.0), (SINGLES_WIDTH_M, 0.0), 25),
            ((0.0, COURT_LENGTH_M), (SINGLES_WIDTH_M, COURT_LENGTH_M), 25),
            ((0.0, NET_Y_M - SHORT_SERVICE_OFFSET_M), (SINGLES_WIDTH_M, NET_Y_M - SHORT_SERVICE_OFFSET_M), 20),
            ((0.0, NET_Y_M + SHORT_SERVICE_OFFSET_M), (SINGLES_WIDTH_M, NET_Y_M + SHORT_SERVICE_OFFSET_M), 20),
        ]
        hits = 0
        total = 0
        for (x1, y1), (x2, y2), n_pts in segments_m:
            for t in np.linspace(0.05, 0.95, n_pts):
                px, py = self.court_to_img(x1 + t * (x2 - x1), y1 + t * (y2 - y1))
                ix, iy = int(round(px)), int(round(py))
                if 0 <= ix < w and 0 <= iy < h:
                    total += 1
                    if white_mask[iy, ix] > 0:
                        hits += 1
        return round(hits / max(1, total), 4)


def classify_interception_zone(
    anchor_m: tuple[float, float] | Literal["UNKNOWN"],
    side: Literal["player_top", "player_bottom"],
) -> InterceptionZone:
    """Map a receiver's 2D court anchor (m) into a 9-zone singles tactical grid.

    Depth bands along each 6.70m half-court:
      front: [0.0, 2.23m) from net
      mid:   [2.23m, 4.47m) from net
      back:  [4.47m, inf) from net
    Lateral bands along 5.18m singles width (camera left -> right):
      left:   x < 1.727m
      center: 1.727m <= x <= 3.453m
      right:  x > 3.453m
    """
    if anchor_m == "UNKNOWN":
        return "UNKNOWN"
    x, y = anchor_m
    dist_from_net = (NET_Y_M - y) if side == "player_top" else (y - NET_Y_M)
    if dist_from_net < -1.0:
        return "UNKNOWN"
    if dist_from_net < 2.233:
        depth = "front"
    elif dist_from_net < 4.467:
        depth = "mid"
    else:
        depth = "back"

    if x < SINGLES_WIDTH_M / 3.0:
        lat = "left"
    elif x <= 2.0 * SINGLES_WIDTH_M / 3.0:
        lat = "center"
    else:
        lat = "right"

    return f"{depth}_{lat}"  # type: ignore[return-value]


def distance_to_half_court_center_m(
    anchor_m: tuple[float, float],
    side: Literal["player_top", "player_bottom"],
) -> float:
    """Euclidean distance from anchor to the geometric center of that player's singles half-court."""
    cx = SINGLES_WIDTH_M / 2.0  # 2.59m
    cy = (NET_Y_M / 2.0) if side == "player_top" else (NET_Y_M + NET_Y_M / 2.0)  # 3.35m or 10.05m
    return float(np.hypot(anchor_m[0] - cx, anchor_m[1] - cy))


def render_2d_court_radar(
    height_px: int = 720,
    top_anchor_m: tuple[float, float] | None = None,
    bottom_anchor_m: tuple[float, float] | None = None,
    top_uncertain: bool = False,
    bottom_uncertain: bool = False,
    title: str = "Singles Radar (5.18m x 13.4m)",
) -> np.ndarray:
    """Render a clean 2D top-down BWF singles court radar panel."""
    width_px = int(round(height_px * 0.52))
    canvas = np.full((height_px, width_px, 3), (34, 42, 36), dtype=np.uint8)

    pad_x = int(width_px * 0.16)
    pad_top = int(height_px * 0.10)
    pad_bot = int(height_px * 0.08)
    usable_h = height_px - pad_top - pad_bot
    scale = usable_h / COURT_LENGTH_M
    court_w_px = int(round(SINGLES_WIDTH_M * scale))
    ox = (width_px - court_w_px) // 2
    oy = pad_top

    def m2p(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(ox + xm * scale)), int(round(oy + ym * scale)))

    # Court fill
    cv2.rectangle(canvas, m2p(0.0, 0.0), m2p(SINGLES_WIDTH_M, COURT_LENGTH_M), (58, 118, 62), -1)
    # Outer boundary
    cv2.rectangle(canvas, m2p(0.0, 0.0), m2p(SINGLES_WIDTH_M, COURT_LENGTH_M), (245, 245, 245), 2)
    # Net
    cv2.line(canvas, m2p(0.0, NET_Y_M), m2p(SINGLES_WIDTH_M, NET_Y_M), (0, 220, 255), 2)
    # Short service lines
    cv2.line(canvas, m2p(0.0, NET_Y_M - SHORT_SERVICE_OFFSET_M), m2p(SINGLES_WIDTH_M, NET_Y_M - SHORT_SERVICE_OFFSET_M), (235, 235, 235), 1)
    cv2.line(canvas, m2p(0.0, NET_Y_M + SHORT_SERVICE_OFFSET_M), m2p(SINGLES_WIDTH_M, NET_Y_M + SHORT_SERVICE_OFFSET_M), (235, 235, 235), 1)
    # Center service lines
    mid_x = SINGLES_WIDTH_M / 2.0
    cv2.line(canvas, m2p(mid_x, 0.0), m2p(mid_x, NET_Y_M - SHORT_SERVICE_OFFSET_M), (235, 235, 235), 1)
    cv2.line(canvas, m2p(mid_x, NET_Y_M + SHORT_SERVICE_OFFSET_M), m2p(mid_x, COURT_LENGTH_M), (235, 235, 235), 1)

    # Geometric centers (crosshairs)
    for cy in (NET_Y_M / 2.0, NET_Y_M + NET_Y_M / 2.0):
        px, py = m2p(mid_x, cy)
        cv2.drawMarker(canvas, (px, py), (180, 220, 180), cv2.MARKER_CROSS, 10, 1)

    # Plot anchors
    if top_anchor_m is not None:
        pt = m2p(*top_anchor_m)
        color = (0, 165, 255) if top_uncertain else (255, 110, 60)
        cv2.circle(canvas, pt, 9, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"TOP ({top_anchor_m[0]:.1f},{top_anchor_m[1]:.1f})", (max(6, pt[0] - 55), max(20, pt[1] - 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    if bottom_anchor_m is not None:
        pt = m2p(*bottom_anchor_m)
        color = (0, 165, 255) if bottom_uncertain else (80, 255, 120)
        cv2.circle(canvas, pt, 9, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"BOT ({bottom_anchor_m[0]:.1f},{bottom_anchor_m[1]:.1f})", (max(6, pt[0] - 55), min(height_px - 8, pt[1] + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas
