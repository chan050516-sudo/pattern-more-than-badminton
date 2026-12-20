"""ROI presets and low-overhead inter-rally frame sampling for Stage 2.5 Scoreboard OCR."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument

# Normalized [x1, y1, x2, y2] ROI presets covering 1-to-3 game BWF overlays while excluding
# lower arena LED scoreboards (which typically begin around y >= 0.21 on 720p BWF feeds).
ROI_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "bwf_top_left": (0.02, 0.02, 0.42, 0.20),
    "bwf_bottom_left": (0.02, 0.78, 0.42, 0.98),
}


@dataclass(frozen=True)
class ScoreboardROIConfig:
    preset: str = "bwf_top_left"
    norm_box: tuple[float, float, float, float] = ROI_PRESETS["bwf_top_left"]
    fallback_boxes: tuple[tuple[float, float, float, float], ...] = (ROI_PRESETS["bwf_bottom_left"],)
    sample_fps: float = 1.0
    pre_first_sec: float = 4.0
    rally_start_offsets_sec: tuple[float, ...] = (0.0, 0.8, 1.6)
    post_rally_offsets_sec: tuple[float, ...] = (3.0, 5.5, 8.0)
    post_last_rally_offsets_sec: tuple[float, ...] = (2.5, 4.5, 6.5, 8.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "norm_box": list(self.norm_box),
            "fallback_boxes": [list(b) for b in self.fallback_boxes],
            "sample_fps": self.sample_fps,
        }


def load_roi_config(path: str | Path | None) -> ScoreboardROIConfig:
    """Load optional JSON/YAML ROI config overriding defaults."""
    if path is None:
        return ScoreboardROIConfig()
    p = Path(path)
    raw_txt = p.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_txt) if p.suffix.lower() in (".yml", ".yaml") else json.loads(raw_txt)
    if not isinstance(data, dict):
        raise ValueError(f"ROI config must be a mapping, got {type(data).__name__}")

    preset = str(data.get("preset", "custom"))
    if "norm_box" in data:
        nb = tuple(float(v) for v in data["norm_box"])
        if len(nb) != 4:
            raise ValueError("norm_box must have 4 normalized coordinates [x1, y1, x2, y2]")
    elif preset in ROI_PRESETS:
        nb = ROI_PRESETS[preset]
    else:
        nb = ROI_PRESETS["bwf_top_left"]

    fb_raw = data.get("fallback_boxes", [list(ROI_PRESETS["bwf_bottom_left"])])
    fbs = tuple(tuple(float(v) for v in b) for b in fb_raw)
    return ScoreboardROIConfig(
        preset=preset,
        norm_box=nb,  # type: ignore[arg-type]
        fallback_boxes=fbs,  # type: ignore[arg-type]
        sample_fps=float(data.get("sample_fps", 1.0)),
    )


@dataclass(frozen=True)
class RallySamplePlan:
    rally_id: int
    start_ts: float
    end_ts: float
    before_timestamps_sec: tuple[float, ...] = field(default_factory=tuple)
    after_timestamps_sec: tuple[float, ...] = field(default_factory=tuple)


def _linspace_fps(t0: float, t1: float, fps: float) -> tuple[float, ...]:
    if t1 < t0:
        return ()
    step = 1.0 / max(0.1, fps)
    out: list[float] = []
    cur = max(0.0, t0)
    while cur <= t1 + 1e-6:
        out.append(round(cur, 3))
        cur += step
    if not out:
        out.append(round(max(0.0, t0), 3))
    return tuple(out)


def build_rally_sample_plans(
    ir_doc: TacticalIRDocument,
    cfg: ScoreboardROIConfig | None = None,
) -> list[RallySamplePlan]:
    """Build low-overhead sampling plans (~350-450 frames/match).

    Samples 3 frames right inside EVERY rally's guaranteed LIVE_MAIN_CAM opening
    (`before_timestamps_sec`, capturing exact `score_before` before the rally finishes)
    plus 3 post-rally frames (`after_timestamps_sec`, capturing set-ending / final-rally
    updates even when followed by a long set break or broadcast end).
    """
    c = cfg or ScoreboardROIConfig()
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    rids = sorted(by_rally.keys())
    if not rids:
        return []

    spans: list[tuple[int, float, float]] = []
    for rid in rids:
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        spans.append((rid, float(evs[0].timing.timestamp_sec), float(evs[-1].timing.timestamp_sec)))

    plans: list[RallySamplePlan] = []
    for idx, (rid, s_ts, e_ts) in enumerate(spans):
        # 1. Sample rally opening on guaranteed LIVE_MAIN_CAM frames for exact score_before
        dur = max(0.0, e_ts - s_ts)
        if dur >= 1.6:
            before_list = [round(max(0.0, s_ts + off), 3) for off in c.rally_start_offsets_sec]
        else:
            # Very short rally: anchor right before/at start so score hasn't incremented yet
            before_list = [
                round(max(0.0, s_ts - 0.8), 3),
                round(max(0.0, s_ts), 3),
                round(max(0.0, s_ts + min(0.5, dur)), 3),
            ]
        if idx == 0:
            # Add two extra pre-first-rally frames to help lock initial scoreboard layout
            before_list = [round(max(0.0, s_ts - 2.5), 3), round(max(0.0, s_ts - 1.2), 3), *before_list]

        # 2. Sample post-rally frames (clipped before next rally starts so we don't bleed into next point)
        if idx + 1 < len(spans):
            next_start = spans[idx + 1][1]
            after_list = [
                round(e_ts + off, 3)
                for off in c.post_rally_offsets_sec
                if (e_ts + off) <= next_start + 1.0
            ]
            if len(after_list) < 2:
                # Tight gap: sample mid-gap and next rally's opening
                mid = 0.5 * (e_ts + next_start)
                after_list = [round(mid, 3), round(next_start, 3), round(next_start + 0.8, 3)]
        else:
            after_list = [round(e_ts + off, 3) for off in c.post_last_rally_offsets_sec]

        plans.append(
            RallySamplePlan(
                rally_id=rid,
                start_ts=s_ts,
                end_ts=e_ts,
                before_timestamps_sec=tuple(before_list),
                after_timestamps_sec=tuple(after_list),
            )
        )
    return plans


def crop_normalized_roi(
    frame_bgr: np.ndarray,
    norm_box: tuple[float, float, float, float],
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(norm_box[0] * w))))
    y1 = max(0, min(h - 1, int(round(norm_box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(norm_box[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(norm_box[3] * h))))
    return frame_bgr[y1:y2, x1:x2]


def sample_video_roi_crops(
    video_path: str | Path,
    timestamps_sec: list[float],
    norm_box: tuple[float, float, float, float],
) -> dict[int, np.ndarray]:
    """Single-pass sorted video seek to extract ROI crops at specified timestamps (keyed by ms)."""
    unique_ms = sorted({max(0, int(round(t * 1000.0))) for t in timestamps_sec})
    if not unique_ms:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")

    crops: dict[int, np.ndarray] = {}
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_ms = int((total_frames / max(1.0, fps)) * 1000.0) if total_frames > 0 else None

        for ms in unique_ms:
            if max_ms is not None and ms >= max_ms:
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                crops[ms] = crop_normalized_roi(frame, norm_box).copy()
    finally:
        cap.release()
    return crops
