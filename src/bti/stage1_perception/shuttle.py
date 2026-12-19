"""Three-state shuttle trajectory post-processor (OBSERVED / INTERPOLATED / UNKNOWN).

Enforces v3.1 invariants:
  1. OBSERVED requires calibrated heatmap confidence >= threshold AND physical speed limit.
  2. INTERPOLATED is strictly capped at <= max_interp_gap frames (default 4) AND
     FORBIDDEN whenever the gap overlaps a protected hit window or exhibits an
     impact-like velocity reversal across the gap.
  3. All other missing spans remain explicitly UNKNOWN (never hallucinated via parabola).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

ShuttleState = Literal["OBSERVED", "INTERPOLATED", "UNKNOWN"]


@dataclass
class RawShuttleDetection:
    frame_idx: int
    x: float | None
    y: float | None
    confidence: float


@dataclass
class ShuttlePoint:
    frame_idx: int
    x: float | None
    y: float | None
    confidence: float
    state: ShuttleState


def build_three_state_trajectory(
    raw_detections: Sequence[RawShuttleDetection],
    conf_threshold: float = 0.50,
    max_px_per_frame: float = 110.0,
    max_interp_gap: int = 4,
    protected_hit_frames: Sequence[int] = (),
    hit_window_radius: int = 3,
    max_direction_change_deg: float = 45.0,
    reject_two_frame_glitches: bool = False,
) -> list[ShuttlePoint]:
    """Convert raw per-frame TrackNetV3 detections into a v3.1 three-state trajectory."""
    ordered = sorted(raw_detections, key=lambda d: d.frame_idx)
    n = len(ordered)
    if n == 0:
        return []

    # Step 1: Confidence gating
    pts: list[ShuttlePoint] = []
    for d in ordered:
        if d.x is not None and d.y is not None and d.confidence >= conf_threshold and not (d.x == 0 and d.y == 0):
            pts.append(ShuttlePoint(d.frame_idx, float(d.x), float(d.y), float(d.confidence), "OBSERVED"))
        else:
            pts.append(ShuttlePoint(d.frame_idx, None, None, float(d.confidence), "UNKNOWN"))

    # Step 2: Physical displacement outlier filter (reject isolated impossible jumps)
    obs_indices = [i for i, p in enumerate(pts) if p.state == "OBSERVED"]
    to_reject: set[int] = set()
    for pos, idx in enumerate(obs_indices):
        cur = pts[idx]
        assert cur.x is not None and cur.y is not None
        bad_prev = False
        bad_next = False
        if pos > 0:
            prev = pts[obs_indices[pos - 1]]
            assert prev.x is not None and prev.y is not None
            dt = max(1, cur.frame_idx - prev.frame_idx)
            speed = float(np.hypot(cur.x - prev.x, cur.y - prev.y)) / dt
            if speed > max_px_per_frame:
                bad_prev = True
        if pos + 1 < len(obs_indices):
            nxt = pts[obs_indices[pos + 1]]
            assert nxt.x is not None and nxt.y is not None
            dt = max(1, nxt.frame_idx - cur.frame_idx)
            speed = float(np.hypot(nxt.x - cur.x, nxt.y - cur.y)) / dt
            if speed > max_px_per_frame:
                bad_next = True
        # Reject isolated single-frame teleport spikes (violates both neighbors)
        if bad_prev and bad_next:
            to_reject.add(idx)

    # Optional Step 2b (isolated ablation): reject 2-frame consecutive teleport glitches (e.g. LED flicker)
    if reject_two_frame_glitches:
        rem = [i for i in obs_indices if i not in to_reject]
        for pos in range(1, len(rem) - 2):
            i_prev, i_a, i_b, i_next = rem[pos - 1], rem[pos], rem[pos + 1], rem[pos + 2]
            p_prev, p_a, p_b, p_next = pts[i_prev], pts[i_a], pts[i_b], pts[i_next]
            assert (
                p_prev.x is not None and p_prev.y is not None
                and p_a.x is not None and p_a.y is not None
                and p_b.x is not None and p_b.y is not None
                and p_next.x is not None and p_next.y is not None
            )
            sp_in = float(np.hypot(p_a.x - p_prev.x, p_a.y - p_prev.y)) / max(1, p_a.frame_idx - p_prev.frame_idx)
            sp_out = float(np.hypot(p_next.x - p_b.x, p_next.y - p_b.y)) / max(1, p_next.frame_idx - p_b.frame_idx)
            sp_bridge = float(np.hypot(p_next.x - p_prev.x, p_next.y - p_prev.y)) / max(1, p_next.frame_idx - p_prev.frame_idx)
            if sp_in > max_px_per_frame and sp_out > max_px_per_frame and sp_bridge <= max_px_per_frame:
                to_reject.add(i_a)
                to_reject.add(i_b)

    for idx in to_reject:
        pts[idx] = ShuttlePoint(pts[idx].frame_idx, None, None, pts[idx].confidence, "UNKNOWN")

    # Build forbidden frame set around potential hit windows
    protected_frames: set[int] = set()
    for hf in protected_hit_frames:
        for f in range(hf - hit_window_radius, hf + hit_window_radius + 1):
            protected_frames.add(f)

    # Step 3: Short-gap linear interpolation (<= max_interp_gap) with hard hit-window ban
    i = 0
    while i < n:
        if pts[i].state != "UNKNOWN":
            i += 1
            continue
        gap_start = i
        while i < n and pts[i].state == "UNKNOWN":
            i += 1
        gap_end = i - 1  # inclusive
        gap_len = gap_end - gap_start + 1

        left_idx = gap_start - 1
        right_idx = gap_end + 1
        if left_idx < 0 or right_idx >= n:
            continue
        if gap_len > max_interp_gap:
            continue

        # Hard constraint 1: never interpolate across a protected hit window
        gap_frame_ids = [pts[k].frame_idx for k in range(gap_start, gap_end + 1)]
        if any(fid in protected_frames for fid in gap_frame_ids):
            continue

        # Also reject if endpoint speed violates physical cap
        left = pts[left_idx]
        right = pts[right_idx]
        assert left.x is not None and left.y is not None and right.x is not None and right.y is not None
        span_frames = right.frame_idx - left.frame_idx
        if span_frames <= 0:
            continue
        if float(np.hypot(right.x - left.x, right.y - left.y)) / span_frames > max_px_per_frame:
            continue

        # Hard constraint 2: velocity direction continuity check (avoid smoothing over unannotated hits)
        if left_idx - 1 >= 0 and right_idx + 1 < n:
            p_before = pts[left_idx - 1]
            p_after = pts[right_idx + 1]
            if p_before.state == "OBSERVED" and p_after.state == "OBSERVED":
                assert p_before.x is not None and p_before.y is not None
                assert p_after.x is not None and p_after.y is not None
                v_in = np.array([left.x - p_before.x, left.y - p_before.y], dtype=np.float64)
                v_out = np.array([p_after.x - right.x, p_after.y - right.y], dtype=np.float64)
                n_in = float(np.linalg.norm(v_in))
                n_out = float(np.linalg.norm(v_out))
                if n_in > 3.0 and n_out > 3.0:
                    cos_ang = float(np.clip(np.dot(v_in, v_out) / (n_in * n_out), -1.0, 1.0))
                    ang_deg = float(np.degrees(np.arccos(cos_ang)))
                    if ang_deg > max_direction_change_deg:
                        continue

        # Safe to interpolate
        for k in range(gap_start, gap_end + 1):
            alpha = (pts[k].frame_idx - left.frame_idx) / span_frames
            ix = left.x + alpha * (right.x - left.x)
            iy = left.y + alpha * (right.y - left.y)
            pts[k] = ShuttlePoint(pts[k].frame_idx, float(ix), float(iy), 0.0, "INTERPOLATED")

    return pts
