"""Stage 0: Broadcast Shot & View Gate (non-destructive `segments.json` builder).

Performs a fast single-pass PyAV scan over the full raw broadcast video:
  1. Reads exact container `PTS` and `time_base` for every frame (zero video trimming).
  2. Samples 160x90 visual descriptors at `scan_stride` (default 3 -> 10fps on 30fps video)
     with optional disk cache (`stage0_scan_cache.npz`) for instant threshold re-evaluation.
  3. Auto-discovers the canonical rear-high BWF main-cam court template and computes
     per-frame normalized cross-correlation (NCC) on the static lower-court region.
  4. Splits shots on BOTH hard cuts AND `is_main_cam` state transitions (cleanly handles
     smooth broadcast dissolves/cross-fades without merging close-ups with live rallies).
  5. Applies Stinger-Sandwich replay interception and conservative dead-ball filtering
     to minimize `False Exclusion Rate` while maximizing `Compute Reduction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import av
import cv2
import numpy as np
import pandas as pd

from bti.io.video_reader import inspect_video
from bti.schemas.segments import SegmentsManifest, ShotSegment, ViewLabel

THUMB_W = 160
THUMB_H = 90


@dataclass
class Stage0Config:
    scan_stride: int = 3  # 10fps visual descriptor scan on 30fps broadcast (~3x faster)
    cut_hist_thresh: float = 0.42
    cut_mad_thresh: float = 28.0
    min_shot_frames: int = 9
    main_cam_ncc_thresh: float = 0.70
    main_cam_green_min: float = 0.26
    main_cam_morph_close_samples: int = 2  # bridge <=0.2s visual glitches only
    stinger_max_frames: int = 55
    stinger_mad_min: float = 18.0
    min_live_segment_frames: int = 45  # 1.5s @ 30fps
    dead_ball_motion_thresh: float = 0.20  # conservative on 160x90 thumbnails
    replay_max_duration_sec: float = 18.0


def _frame_hsv_hist(bgr_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def _court_color_scores(bgr_small: np.ndarray) -> tuple[float, float]:
    """Compute green-court ratio in central lower-mid ROI and horizontal symmetry."""
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    roi = hsv[38:84, 40:120]
    green_mask = (roi[:, :, 0] >= 35) & (roi[:, :, 0] <= 105) & (roi[:, :, 1] >= 45) & (roi[:, :, 2] >= 45)
    green_ratio = float(green_mask.mean())
    left_g = float(green_mask[:, :40].mean())
    right_g = float(green_mask[:, 40:].mean())
    sym = 1.0 - abs(left_g - right_g)
    return green_ratio, sym


def _normalized_cross_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a0.ravel(), b0.ravel()) / denom)


def _auto_build_main_cam_template(
    thumbs_bgr: np.ndarray,
    green_ratios: np.ndarray,
    sym_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover the canonical static rear-high main-cam template via dominant NCC medoid cluster.

    Avoids locking onto zoomed-in green-floor close-ups (which have higher raw green ratio than
    the full wide court) by subsampling across the full match duration and selecting the largest
    high-agreement (NCC >= 0.85) static-camera cluster.
    """
    n = len(thumbs_bgr)
    eligible = np.flatnonzero((green_ratios >= 0.28) & (sym_scores >= 0.70))
    if len(eligible) < 20:
        combined = green_ratios * sym_scores
        eligible = np.argsort(combined)[::-1][: max(30, min(200, n // 8))]

    # Uniformly subsample up to 360 candidates spanning the full video timeline
    if len(eligible) > 360:
        pick_idx = eligible[np.linspace(0, len(eligible) - 1, 360, dtype=int)]
    else:
        pick_idx = eligible

    # Vectorized pairwise NCC on lower-court grayscale ROI [34:90, 10:150]
    vecs = np.empty((len(pick_idx), 56 * 140), dtype=np.float32)
    for i, fi in enumerate(pick_idx):
        g = cv2.cvtColor(thumbs_bgr[fi], cv2.COLOR_BGR2GRAY).astype(np.float32)[34:90, 10:150].ravel()
        g -= g.mean()
        norm = float(np.linalg.norm(g))
        vecs[i] = g / norm if norm > 1e-6 else 0.0

    sim = vecs @ vecs.T
    # Medoid = candidate with most strong-agreement neighbors (NCC >= 0.85)
    neighbor_counts = (sim >= 0.85).sum(axis=1)
    best_i = int(np.argmax(neighbor_counts))
    inliers = pick_idx[sim[best_i] >= 0.85]
    if len(inliers) < 10:
        inliers = pick_idx[np.argsort(sim[best_i])[::-1][: min(40, len(pick_idx))]]

    # Cap median stack to 80 evenly spaced inliers for speed & clean median
    if len(inliers) > 80:
        inliers = inliers[np.linspace(0, len(inliers) - 1, 80, dtype=int)]
    template_bgr = np.median(thumbs_bgr[inliers], axis=0).astype(np.uint8)
    template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return template_bgr, template_gray


def _scan_or_load_descriptors(
    video_path: Path,
    scan_stride: int,
    cache_path: Path | None = None,
) -> dict:
    """Single-pass PyAV scan producing full PTS array and stride-sampled 160x90 descriptors."""
    if cache_path is not None and cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        return {
            "time_base": str(npz["time_base"].item()),
            "time_base_float": float(npz["time_base_float"].item()),
            "fps": float(npz["fps"].item()),
            "total_frames": int(npz["total_frames"].item()),
            "pts_arr": npz["pts_arr"],
            "samp_indices": npz["samp_indices"],
            "samp_mad": npz["samp_mad"],
            "samp_hist_diff": npz["samp_hist_diff"],
            "samp_court_motion": npz["samp_court_motion"],
            "samp_green": npz["samp_green"],
            "samp_sym": npz["samp_sym"],
            "samp_ncc": npz["samp_ncc"],
        }

    meta = inspect_video(video_path)
    pts_list: list[int] = []
    samp_indices: list[int] = []
    samp_mad: list[float] = []
    samp_hist_diff: list[float] = []
    samp_court_motion: list[float] = []
    samp_green: list[float] = []
    samp_sym: list[float] = []
    samp_thumbs: list[np.ndarray] = []

    prev_small: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb_float = float(stream.time_base)
        idx = 0
        for frame in container.decode(stream):
            pts = int(frame.pts) if frame.pts is not None else idx
            pts_list.append(pts)

            if idx % scan_stride == 0:
                small = frame.reformat(width=THUMB_W, height=THUMB_H, format="bgr24").to_ndarray()
                hist = _frame_hsv_hist(small)
                g_ratio, sym = _court_color_scores(small)

                samp_indices.append(idx)
                samp_green.append(g_ratio)
                samp_sym.append(sym)
                samp_thumbs.append(small)

                if prev_small is None:
                    samp_mad.append(0.0)
                    samp_hist_diff.append(0.0)
                    samp_court_motion.append(0.0)
                else:
                    diff = np.abs(small.astype(np.int16) - prev_small.astype(np.int16))
                    samp_mad.append(float(diff.mean()))
                    samp_court_motion.append(float(diff[36:86, 36:124].mean()))
                    samp_hist_diff.append(float(0.5 * np.abs(hist - prev_hist).sum()))

                prev_small = small
                prev_hist = hist

            idx += 1
            if idx % 30000 == 0:
                print(f"  [Stage 0] scanned {idx} frames ...", flush=True)

    thumbs_arr = np.stack(samp_thumbs, axis=0)
    green_arr = np.array(samp_green, dtype=np.float32)
    sym_arr = np.array(samp_sym, dtype=np.float32)
    _, template_gray = _auto_build_main_cam_template(thumbs_arr, green_arr, sym_arr)

    tpl_court = template_gray[34:90, 10:150]
    samp_ncc = np.empty(len(thumbs_arr), dtype=np.float32)
    for i in range(len(thumbs_arr)):
        g = cv2.cvtColor(thumbs_arr[i], cv2.COLOR_BGR2GRAY).astype(np.float32)[34:90, 10:150]
        samp_ncc[i] = _normalized_cross_corr(g, tpl_court)

    out = {
        "time_base": meta.time_base,
        "time_base_float": tb_float,
        "fps": float(meta.average_rate or meta.guessed_rate or 30.0),
        "total_frames": len(pts_list),
        "pts_arr": np.array(pts_list, dtype=np.int64),
        "samp_indices": np.array(samp_indices, dtype=np.int64),
        "samp_mad": np.array(samp_mad, dtype=np.float32),
        "samp_hist_diff": np.array(samp_hist_diff, dtype=np.float32),
        "samp_court_motion": np.array(samp_court_motion, dtype=np.float32),
        "samp_green": green_arr,
        "samp_sym": sym_arr,
        "samp_ncc": samp_ncc,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def run_stage0_gate(
    video_path: str | Path,
    match_id: str,
    config: Stage0Config | None = None,
    scan_cache_path: str | Path | None = None,
) -> tuple[SegmentsManifest, dict]:
    """Run Stage 0 non-destructive shot segmentation, main-cam gate, and replay filtering."""
    cfg = config or Stage0Config()
    vpath = Path(video_path)
    cache_p = Path(scan_cache_path) if scan_cache_path is not None else None

    desc = _scan_or_load_descriptors(vpath, scan_stride=cfg.scan_stride, cache_path=cache_p)
    n_frames = desc["total_frames"]
    tb_float = desc["time_base_float"]
    fps = desc["fps"]
    pts_arr = desc["pts_arr"]
    samp_idx = desc["samp_indices"]
    samp_mad = desc["samp_mad"]
    samp_hist = desc["samp_hist_diff"]
    samp_cmot = desc["samp_court_motion"]
    samp_green = desc["samp_green"]
    samp_sym = desc["samp_sym"]
    samp_ncc = desc["samp_ncc"]

    # Step 1: Per-sample binary main-cam state with tiny morphological gap bridging (<=0.2s)
    is_main_s = (samp_ncc >= cfg.main_cam_ncc_thresh) & (samp_green >= cfg.main_cam_green_min)
    # Bridge isolated 1-2 sample blips inside LIVE_MAIN_CAM without bridging real cuts
    m = len(is_main_s)
    bridged = is_main_s.copy()
    i = 0
    while i < m:
        if bridged[i]:
            i += 1
            continue
        j = i
        while j < m and not bridged[j]:
            j += 1
        if i > 0 and j < m and (j - i) <= cfg.main_cam_morph_close_samples:
            bridged[i:j] = True
        i = j
    is_main_s = bridged

    # Step 2: Shot boundaries = union of main-cam state transitions (handles cross-fades!) + hard cuts
    cut_sample_positions = [0]
    for k in range(1, m):
        state_flip = bool(is_main_s[k] != is_main_s[k - 1])
        hard_cut = bool(
            (samp_hist[k] >= cfg.cut_hist_thresh)
            or (samp_mad[k] >= cfg.cut_mad_thresh and samp_hist[k] >= 0.22)
        )
        if state_flip or (hard_cut and int(samp_idx[k] - samp_idx[cut_sample_positions[-1]]) >= cfg.min_shot_frames):
            cut_sample_positions.append(k)

    # Convert sample boundaries to exact frame intervals [start_frame, end_frame] inclusive
    raw_shots: list[tuple[int, int, int, int]] = []  # (sf, ef, s_lo, s_hi_excl)
    for pos_i in range(len(cut_sample_positions)):
        s_lo = cut_sample_positions[pos_i]
        s_hi = cut_sample_positions[pos_i + 1] if pos_i + 1 < len(cut_sample_positions) else m
        sf = int(samp_idx[s_lo])
        ef = int(samp_idx[s_hi] - 1) if s_hi < m else (n_frames - 1)
        if ef >= sf:
            raw_shots.append((sf, ef, s_lo, s_hi))

    # Step 3: Per-shot view classification & stinger detection
    shot_meta: list[dict] = []
    for sid, (sf, ef, s_lo, s_hi) in enumerate(raw_shots):
        length = ef - sf + 1
        main_frac = float(is_main_s[s_lo:s_hi].mean()) if s_hi > s_lo else 0.0
        med_ncc = float(np.median(samp_ncc[s_lo:s_hi])) if s_hi > s_lo else 0.0
        med_green = float(np.median(samp_green[s_lo:s_hi])) if s_hi > s_lo else 0.0
        med_sym = float(np.median(samp_sym[s_lo:s_hi])) if s_hi > s_lo else 0.0
        mean_mad = float(np.mean(samp_mad[s_lo + 1 : s_hi])) if (s_hi - s_lo) > 1 else 0.0
        p75_cmot = float(np.percentile(samp_cmot[s_lo + 1 : s_hi], 75)) if (s_hi - s_lo) > 1 else 0.0

        flags: list[str] = []
        is_stinger = (length <= cfg.stinger_max_frames) and (mean_mad >= cfg.stinger_mad_min) and (main_frac < 0.5)

        if is_stinger:
            view_label: ViewLabel = "TRANSITION"
            flags.append("STINGER_DETECTED")
        elif main_frac >= 0.65:
            view_label = "LIVE_MAIN_CAM"
        elif med_green >= 0.20 and med_sym < 0.85:
            view_label = "SIDE_CAM"
        elif med_green < 0.12:
            view_label = "CROWD" if mean_mad < 10.0 else "CLOSEUP"
        else:
            view_label = "CLOSEUP"

        shot_meta.append(
            {
                "shot_id": sid,
                "start_frame": sf,
                "end_frame": ef,
                "length": length,
                "med_ncc": med_ncc,
                "med_green": med_green,
                "p75_court_motion": p75_cmot,
                "view_label": view_label,
                "is_replay": False,
                "flags": flags,
            }
        )

    # Step 4: Replay interception via Stinger Sandwich (ONLY when bracketed by stingers AND
    # interior contains non-main-cam replay angles; protects genuine live main-cam rallies!)
    stinger_ids = [i for i, s in enumerate(shot_meta) if s["view_label"] == "TRANSITION"]
    for a_idx in range(len(stinger_ids) - 1):
        s1 = stinger_ids[a_idx]
        s2 = stinger_ids[a_idx + 1]
        gap_frames = shot_meta[s2]["start_frame"] - shot_meta[s1]["end_frame"]
        if 45 <= gap_frames <= int(24.0 * fps):
            inner = shot_meta[s1 + 1 : s2]
            non_main_frames = sum(sh["length"] for sh in inner if sh["view_label"] != "LIVE_MAIN_CAM")
            if non_main_frames >= 30:
                for sh in inner:
                    sh["is_replay"] = True
                    if sh["view_label"] == "LIVE_MAIN_CAM":
                        sh["view_label"] = "REPLAY"
                    if "STINGER_SANDWICH_REPLAY" not in sh["flags"]:
                        sh["flags"].append("STINGER_SANDWICH_REPLAY")

    # Step 5: Final keep_for_pipeline decision (conservative to keep False Exclusion Rate near 0)
    segments: list[ShotSegment] = []
    kept_frames = 0
    for sh in shot_meta:
        sf, ef, length = sh["start_frame"], sh["end_frame"], sh["length"]
        view_label = sh["view_label"]
        is_replay = sh["is_replay"]
        flags = list(sh["flags"])

        is_in_play = False
        keep = False
        if view_label == "LIVE_MAIN_CAM" and not is_replay:
            if length < cfg.min_live_segment_frames:
                flags.append("TOO_SHORT_MAIN_CAM")
            elif sh["p75_court_motion"] < cfg.dead_ball_motion_thresh:
                flags.append("STATIC_DEAD_BALL")
            else:
                is_in_play = True
                keep = True
                kept_frames += length

        segments.append(
            ShotSegment(
                shot_id=sh["shot_id"],
                start_frame=sf,
                end_frame=ef,
                start_pts=round(float(pts_arr[sf]) * tb_float, 4),
                end_pts=round(float(pts_arr[ef]) * tb_float, 4),
                view_label=view_label,
                is_replay=is_replay,
                is_in_play=is_in_play,
                keep_for_pipeline=keep,
                flags=flags,
            )
        )

    manifest = SegmentsManifest(
        schema_version="3.1",
        match_id=match_id,
        source_video=str(vpath),
        time_base=desc["time_base"],
        fps=round(float(fps), 4),
        total_frames=n_frames,
        segments=segments,
    )

    stats = {
        "total_frames": n_frames,
        "total_shots": len(segments),
        "kept_segments": sum(1 for s in segments if s.keep_for_pipeline),
        "kept_frames": kept_frames,
        "kept_frame_ratio": round(kept_frames / max(1, n_frames), 4),
        "compute_reduction": round(1.0 - kept_frames / max(1, n_frames), 4),
        "view_label_counts": {
            lbl: sum(1 for s in segments if s.view_label == lbl)
            for lbl in sorted({s.view_label for s in segments})
        },
        "replay_segments": sum(1 for s in segments if s.is_replay),
    }
    return manifest, stats


def evaluate_stage0_against_shuttleset(
    manifest: SegmentsManifest,
    set_csv_paths: Sequence[str | Path],
) -> dict:
    """Compute v3.1 Stage 0 quantitative metrics against ShuttleSet ground-truth strokes & rallies."""
    kept_mask = np.zeros(manifest.total_frames, dtype=bool)
    for seg in manifest.segments:
        if seg.keep_for_pipeline:
            kept_mask[seg.start_frame : seg.end_frame + 1] = True

    total_strokes = 0
    retained_strokes = 0
    clean_strokes = 0
    retained_clean_strokes = 0

    total_rallies = 0
    retained_rallies_full = 0
    retained_rallies_90pct = 0
    excluded_stroke_examples: list[dict] = []
    gt_rally_mask = np.zeros(manifest.total_frames, dtype=bool)

    for set_idx, csv_path in enumerate(set_csv_paths, start=1):
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=["frame_num"]).copy()
        df["frame_int"] = df["frame_num"].astype(int)

        for rid, grp in df.groupby("rally"):
            f_min = max(0, int(grp["frame_int"].min()) - 15)
            f_max = min(manifest.total_frames - 1, int(grp["frame_int"].max()) + 15)
            gt_rally_mask[f_min : f_max + 1] = True

            total_rallies += 1
            grp_clean = grp[grp["type"] != "未知球種"]
            clean_frames = [f for f in grp_clean["frame_int"].tolist() if 0 <= f < manifest.total_frames]
            all_frames = [f for f in grp["frame_int"].tolist() if 0 <= f < manifest.total_frames]

            hit_kept_all = sum(1 for f in all_frames if kept_mask[f])
            hit_kept_clean = sum(1 for f in clean_frames if kept_mask[f])

            total_strokes += len(all_frames)
            retained_strokes += hit_kept_all
            clean_strokes += len(clean_frames)
            retained_clean_strokes += hit_kept_clean

            if clean_frames:
                ratio = hit_kept_clean / len(clean_frames)
                if ratio == 1.0:
                    retained_rallies_full += 1
                if ratio >= 0.90:
                    retained_rallies_90pct += 1

            for _, row in grp_clean.iterrows():
                f = int(row["frame_int"])
                if 0 <= f < manifest.total_frames and not kept_mask[f]:
                    if len(excluded_stroke_examples) < 20:
                        excluded_stroke_examples.append(
                            {
                                "set": set_idx,
                                "rally": int(rid),
                                "ball_round": int(float(row["ball_round"])),
                                "frame": f,
                                "type": str(row["type"]),
                            }
                        )

    invalid_frames_total = int((~gt_rally_mask).sum())
    invalid_frames_filtered = int(((~gt_rally_mask) & (~kept_mask)).sum())
    kept_frames = int(kept_mask.sum())

    return {
        "total_rallies": total_rallies,
        "rally_retention_rate_full_clean": round(retained_rallies_full / max(1, total_rallies), 4),
        "rally_retention_rate_ge90pct": round(retained_rallies_90pct / max(1, total_rallies), 4),
        "total_strokes_all": total_strokes,
        "stroke_frame_retention_all": round(retained_strokes / max(1, total_strokes), 4),
        "total_strokes_clean_main_cam": clean_strokes,
        "stroke_frame_retention_clean": round(retained_clean_strokes / max(1, clean_strokes), 4),
        "false_exclusion_rate_clean": round(1.0 - retained_clean_strokes / max(1, clean_strokes), 4),
        "invalid_segment_filtering_rate": round(invalid_frames_filtered / max(1, invalid_frames_total), 4),
        "compute_reduction": round(1.0 - kept_frames / max(1, manifest.total_frames), 4),
        "kept_frames": kept_frames,
        "total_frames": manifest.total_frames,
        "excluded_clean_stroke_examples": excluded_stroke_examples,
    }
