"""Stage 1 full-match perception pipeline with homography drift checks, Re-ID, and disk caching.

Processes only Stage 0 `keep_for_pipeline=True` segments, caching per-segment perception
tracks (`seg_<shot_id>.npz`) so downstream Stage 2/3 iteration never needs to re-run GPU models.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import torch

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[3] / "outputs" / ".ultralytics"))
from ultralytics import YOLO

from bti.io.video_reader import build_frame_pts_index
from bti.schemas.segments import SegmentsManifest, ShotSegment
from bti.stage1_perception.anchors import (
    JerseyIdentityResolver,
    PlayerObservation,
    extract_torso_color_descriptor,
    select_singles_players,
    smooth_court_anchors,
)
from bti.stage1_perception.court import CourtCalibration
from bti.stage1_perception.tracknet_runner import TRACKNET_HEIGHT, TRACKNET_WIDTH, TrackNetV3Runner


@dataclass
class Stage1Config:
    yolo_weights: Path
    tracknet_weights: Path
    tracknet_repo: Path
    yolo_batch_size: int = 8
    tracknet_batch_size: int = 4
    tracknet_sliding_step: int = 8
    tracknet_use_fp16: bool = True
    drift_alignment_min: float = 0.50
    initial_top_player_id: str = "P1"
    initial_bottom_player_id: str = "P2"
    reid_min_margin: float = 0.05


def _decode_segment_frames(
    video_path: Path,
    pts_index: list,
    start_f: int,
    end_f: int,
) -> tuple[list[int], list[np.ndarray]]:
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
    ordered = sorted(frames_map.keys())
    return ordered, [frames_map[i] for i in ordered]


def _compute_global_main_cam_median(
    video_path: Path,
    pts_index: list,
    kept_segments: list[ShotSegment],
    max_samples: int = 90,
) -> np.ndarray:
    """Estimate a clean match-wide RGB median background (3, 288, 512) from kept main-cam segments."""
    sample_frames: list[int] = []
    for seg in kept_segments:
        mid = (seg.start_frame + seg.end_frame) // 2
        sample_frames.append(mid)
    if len(sample_frames) > max_samples:
        pick = np.linspace(0, len(sample_frames) - 1, max_samples, dtype=int)
        sample_frames = [sample_frames[i] for i in pick]

    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}
    wanted = set(sample_frames)
    rgb_list: list[np.ndarray] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for sf in sorted(wanted):
            target_pts = pts_index[max(0, sf - 5)].pts
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fidx = pts_to_idx.get(int(frame.pts))
                if fidx == sf:
                    bgr = frame.to_ndarray(format="bgr24")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb_list.append(cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA))
                    break
                if fidx is not None and fidx > sf:
                    break

    if not rgb_list:
        return np.zeros((3, TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.uint8)
    med = np.median(np.stack(rgb_list, axis=0), axis=0).astype(np.uint8)
    return np.moveaxis(med, -1, 0)


def _pack_player_arrays(
    obs_list: list[PlayerObservation | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert PlayerObservation list into compact numpy arrays for disk caching."""
    n = len(obs_list)
    present = np.zeros(n, dtype=bool)
    bboxes = np.full((n, 4), np.nan, dtype=np.float32)
    kpts = np.zeros((n, 17, 3), dtype=np.float32)
    pose_conf = np.zeros(n, dtype=np.float32)
    anchor_m = np.full((n, 2), np.nan, dtype=np.float32)
    anchor_uncertain = np.ones(n, dtype=bool)

    for i, obs in enumerate(obs_list):
        if obs is None:
            continue
        present[i] = True
        bboxes[i] = np.array(obs.bbox_xyxy, dtype=np.float32)
        kpts[i] = obs.keypoints_xyc.astype(np.float32)
        pose_conf[i] = float(obs.pose_confidence_mean)
        if obs.anchor_court_m != "UNKNOWN":
            anchor_m[i] = np.array(obs.anchor_court_m, dtype=np.float32)
        anchor_uncertain[i] = bool(obs.anchor_uncertainty_flag)
    return present, bboxes, kpts, pose_conf, anchor_m, anchor_uncertain


def run_stage1_perception(
    video_path: str | Path,
    manifest: SegmentsManifest,
    calibration: CourtCalibration,
    config: Stage1Config,
    cache_dir: str | Path,
    force_recompute: bool = False,
) -> dict:
    """Run Stage 1 across all Stage 0 kept segments with resumable per-segment caching."""
    vpath = Path(video_path)
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    # Keep Ultralytics config inside workspace (sandbox-friendly)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cdir / ".ultralytics"))

    kept_segments = [s for s in manifest.segments if s.keep_for_pipeline]
    print(f"[Stage 1] {len(kept_segments)} kept segments ({sum(s.end_frame - s.start_frame + 1 for s in kept_segments)} frames)", flush=True)

    _, pts_index = build_frame_pts_index(vpath)

    # Global main-cam median background (cached)
    med_path = cdir / "global_median_rgb.npy"
    if med_path.exists() and not force_recompute:
        global_median_rgb = np.load(med_path)
    else:
        print("[Stage 1] Estimating match-wide main-cam median background ...", flush=True)
        global_median_rgb = _compute_global_main_cam_median(vpath, pts_index, kept_segments)
        np.save(med_path, global_median_rgb)

    # Load models lazily only if at least one segment needs inference
    need_any = force_recompute or any(not (cdir / f"seg_{s.shot_id:04d}.npz").exists() for s in kept_segments)
    yolo_model = None
    tn_runner = None
    device_arg = 0 if torch.cuda.is_available() else "cpu"
    if need_any:
        yolo_model = YOLO(str(config.yolo_weights))
        tn_runner = TrackNetV3Runner(config.tracknet_weights, config.tracknet_repo)

    # Persistent player jersey resolver (saved/loaded so resume stays consistent)
    reid_path = cdir / "reid_refs.npz"
    resolver: JerseyIdentityResolver | None = None
    if reid_path.exists() and not force_recompute:
        ref_data = np.load(reid_path)
        resolver = JerseyIdentityResolver(
            ref_data["p1_ref"], ref_data["p2_ref"], min_margin=config.reid_min_margin
        )

    seg_records: list[dict] = []
    t_total0 = time.perf_counter()
    total_processed_frames = 0

    for seg_i, seg in enumerate(kept_segments):
        npz_path = cdir / f"seg_{seg.shot_id:04d}.npz"
        meta_path = cdir / f"seg_{seg.shot_id:04d}.json"

        if npz_path.exists() and meta_path.exists() and not force_recompute:
            seg_records.append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue

        assert yolo_model is not None and tn_runner is not None
        t_s0 = time.perf_counter()
        fids, frames_bgr = _decode_segment_frames(vpath, pts_index, seg.start_frame, seg.end_frame)
        if not fids:
            continue

        # 1. Homography drift check on 3 representative frames in segment
        probe_ids = np.linspace(0, len(frames_bgr) - 1, min(3, len(frames_bgr)), dtype=int)
        align_scores = [calibration.line_alignment_score(frames_bgr[i]) for i in probe_ids]
        med_align = round(float(np.median(align_scores)), 4)
        drift_flag = bool(med_align < config.drift_alignment_min)

        # 2. YOLOv8m-pose batched inference
        top_raw: list[PlayerObservation | None] = []
        bot_raw: list[PlayerObservation | None] = []
        for b0 in range(0, len(frames_bgr), config.yolo_batch_size):
            batch = frames_bgr[b0 : b0 + config.yolo_batch_size]
            results = yolo_model.predict(
                batch,
                verbose=False,
                conf=0.25,
                imgsz=640,
                device=device_arg,
                half=torch.cuda.is_available(),
            )
            for res in results:
                if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                    top_raw.append(None)
                    bot_raw.append(None)
                    continue
                boxes = res.boxes.xyxy.detach().cpu().numpy()
                kpts = res.keypoints.data.detach().cpu().numpy()
                picked = select_singles_players(boxes, kpts, calibration)
                top_raw.append(picked["player_top"])
                bot_raw.append(picked["player_bottom"])

        top_sm = smooth_court_anchors(top_raw, window=5)
        bot_sm = smooth_court_anchors(bot_raw, window=5)

        # 3. Initialize or resolve persistent P1/P2 jersey identity
        if resolver is None:
            # Find strong dual-locked frames in this opening live segment to anchor P1/P2
            top_descs = []
            bot_descs = []
            for i in range(0, len(frames_bgr), 5):
                if top_sm[i] is not None and bot_sm[i] is not None:
                    dt = extract_torso_color_descriptor(frames_bgr[i], top_sm[i])
                    db = extract_torso_color_descriptor(frames_bgr[i], bot_sm[i])
                    if dt is not None and db is not None:
                        top_descs.append(dt)
                        bot_descs.append(db)
            if len(top_descs) >= 3:
                top_ref = np.median(np.stack(top_descs, axis=0), axis=0)
                bot_ref = np.median(np.stack(bot_descs, axis=0), axis=0)
                if config.initial_top_player_id == "P1":
                    p1_ref, p2_ref = top_ref, bot_ref
                else:
                    p1_ref, p2_ref = bot_ref, top_ref
                np.savez(reid_path, p1_ref=p1_ref, p2_ref=p2_ref)
                resolver = JerseyIdentityResolver(p1_ref, p2_ref, min_margin=config.reid_min_margin)

        if resolver is not None:
            top_pid, bot_pid, reid_margin, reid_ambig = resolver.resolve_segment(
                frames_bgr, top_sm, bot_sm, sample_stride=8
            )
        else:
            top_pid, bot_pid, reid_margin, reid_ambig = "UNKNOWN", "UNKNOWN", 0.0, True

        # 4. TrackNetV3 FP16 batched inference
        raw_dets = tn_runner.predict_frames(
            fids,
            frames_bgr,
            median_rgb_resized=global_median_rgb,
            batch_size=config.tracknet_batch_size,
            sliding_step=config.tracknet_sliding_step,
            use_fp16=config.tracknet_use_fp16,
        )

        # 5. Persist compact segment cache
        t_pres, t_box, t_kpt, t_pconf, t_anc, t_unc = _pack_player_arrays(top_sm)
        b_pres, b_box, b_kpt, b_pconf, b_anc, b_unc = _pack_player_arrays(bot_sm)
        sh_x = np.array([d.x if d.x is not None else np.nan for d in raw_dets], dtype=np.float32)
        sh_y = np.array([d.y if d.y is not None else np.nan for d in raw_dets], dtype=np.float32)
        sh_c = np.array([d.confidence for d in raw_dets], dtype=np.float32)
        pts_arr = np.array([pts_index[f].pts for f in fids], dtype=np.int64)
        ts_arr = np.array([pts_index[f].timestamp_sec for f in fids], dtype=np.float64)

        np.savez_compressed(
            npz_path,
            frame_ids=np.array(fids, dtype=np.int32),
            pts=pts_arr,
            timestamp_sec=ts_arr,
            top_present=t_pres,
            top_bbox=t_box,
            top_kpts=t_kpt,
            top_pose_conf=t_pconf,
            top_anchor_m=t_anc,
            top_uncertain=t_unc,
            bot_present=b_pres,
            bot_bbox=b_box,
            bot_kpts=b_kpt,
            bot_pose_conf=b_pconf,
            bot_anchor_m=b_anc,
            bot_uncertain=b_unc,
            shuttle_x=sh_x,
            shuttle_y=sh_y,
            shuttle_conf=sh_c,
        )

        seg_sec = time.perf_counter() - t_s0
        total_processed_frames += len(fids)
        rec = {
            "shot_id": seg.shot_id,
            "start_frame": int(fids[0]),
            "end_frame": int(fids[-1]),
            "n_frames": len(fids),
            "line_alignment_score": med_align,
            "homography_drift_suspected": drift_flag,
            "top_player_id": top_pid,
            "bottom_player_id": bot_pid,
            "reid_margin": reid_margin,
            "reid_ambiguous": reid_ambig,
            "both_locked_rate": round(float((t_pres & b_pres).mean()), 4),
            "shuttle_ge04_rate": round(float((sh_c >= 0.40).mean()), 4),
            "elapsed_sec": round(seg_sec, 2),
            "npz_file": npz_path.name,
        }
        meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        seg_records.append(rec)

        if (seg_i + 1) % 5 == 0 or seg_i == len(kept_segments) - 1:
            print(
                f"  [{seg_i+1}/{len(kept_segments)}] shot={seg.shot_id} frames={len(fids)} "
                f"align={med_align:.2f} ids=({top_pid}/{bot_pid} m={reid_margin:+.2f}) "
                f"sh>=0.4:{rec['shuttle_ge04_rate']*100:.0f}% ({seg_sec:.1f}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_total0
    index_summary = {
        "video_path": str(vpath),
        "time_base": manifest.time_base,
        "homography_calibration_version": calibration.version,
        "n_segments": len(seg_records),
        "total_cached_frames": sum(r["n_frames"] for r in seg_records),
        "newly_processed_frames": total_processed_frames,
        "elapsed_sec": round(total_sec, 2),
        "drift_flagged_segments": sum(1 for r in seg_records if r["homography_drift_suspected"]),
        "reid_ambiguous_segments": sum(1 for r in seg_records if r["reid_ambiguous"]),
        "segments": seg_records,
    }
    (cdir / "stage1_index.json").write_text(json.dumps(index_summary, indent=2), encoding="utf-8")
    return index_summary
