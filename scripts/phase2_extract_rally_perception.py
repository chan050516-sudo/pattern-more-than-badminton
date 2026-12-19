"""Phase 2 Step 3: Extract & cache Stage 1 rally-level perception & Stage 3 window features
across all PTS-verified ShuttleSet matches.

- For Match #28, directly reuses Phase 1's cached `stage1_cache/` (zero GPU re-run!).
- For all other matches, decodes ONLY active ShuttleSet rally windows [rally_f0-18 .. rally_f1+18]
  (~25% of full broadcast) and runs YOLOv8m-pose + TrackNetV3 FP16 with per-match caching.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "outputs" / ".ultralytics"))
from ultralytics import YOLO

from bti.io.video_reader import build_frame_pts_index
from bti.schemas.ontology import map_shuttleset_to_canonical
from bti.stage1_perception.anchors import select_singles_players, smooth_court_anchors
from bti.stage1_perception.court import CourtCalibration
from bti.stage1_perception.pipeline import _decode_segment_frames
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory
from bti.stage1_perception.tracknet_runner import TRACKNET_HEIGHT, TRACKNET_WIDTH, TrackNetV3Runner
from bti.stage3_classifier.features import (
    CANONICAL_TO_IDX,
    RAW18_TO_IDX,
    WINDOW_LEN,
    WINDOW_RADIUS,
    extract_stroke_window_features,
)

REPO = Path(__file__).resolve().parents[1]
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
MANIFEST_PATH = REPO / "outputs/phase2_dataset/matches_manifest.json"
CACHE_DIR = REPO / "outputs/phase2_dataset/match_cache"
PHASE1_M28_CACHE = REPO / "outputs/phase1_match28/stage1_cache"


def _load_match_strokes(match_entry: dict) -> pd.DataFrame:
    folder = SET_DIR / match_entry["video_folder"]
    dfs = []
    for set_idx, csv_p in enumerate(sorted(folder.glob("set*.csv")), start=1):
        df = pd.read_csv(csv_p).dropna(subset=["frame_num", "type"]).copy()
        df["set_idx"] = set_idx
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    all_df["frame_int"] = all_df["frame_num"].astype(int)
    # Keep only valid labeled 18-class strokes (exclude ShuttleSet `未知球種` closeups)
    all_df = all_df[all_df["type"].isin(RAW18_TO_IDX)].copy()
    all_df = all_df.sort_values("frame_int").reset_index(drop=True)
    return all_df


def _slice_padded_window(arr: np.ndarray, center: int, radius: int = WINDOW_RADIUS) -> np.ndarray:
    """Extract [center-radius .. center+radius] with edge-clamped padding."""
    n = len(arr)
    idxs = np.clip(np.arange(center - radius, center + radius + 1), 0, n - 1)
    return arr[idxs]


def _extract_from_phase1_cache_m28(match_entry: dict, strokes_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build Match #28 stroke feature arrays directly from Phase 1's cached Stage 1 segments."""
    s1_idx = json.loads((PHASE1_M28_CACHE / "stage1_index.json").read_text(encoding="utf-8"))
    # Map frame_idx -> (seg_idx, local_idx) and preload segment npz
    seg_npzs = []
    frame_to_seg: dict[int, tuple[int, int]] = {}
    for si, sm in enumerate(s1_idx["segments"]):
        npz = np.load(PHASE1_M28_CACHE / sm["npz_file"])
        # Precompute 3-state shuttle per segment (protected at GT hit frames in this segment)
        fids = npz["frame_ids"]
        seg_hits = strokes_df[
            (strokes_df["frame_int"] >= int(fids[0])) & (strokes_df["frame_int"] <= int(fids[-1]))
        ]["frame_int"].tolist()
        raw_dets = [
            RawShuttleDetection(
                int(fids[i]),
                None if np.isnan(npz["shuttle_x"][i]) else float(npz["shuttle_x"][i]),
                None if np.isnan(npz["shuttle_y"][i]) else float(npz["shuttle_y"][i]),
                float(npz["shuttle_conf"][i]),
            )
            for i in range(len(fids))
        ]
        traj = build_three_state_trajectory(
            raw_dets, conf_threshold=0.40, max_interp_gap=4, protected_hit_frames=seg_hits, hit_window_radius=3
        )
        sh_xy = np.array(
            [[p.x, p.y] if (p.state == "OBSERVED" and p.x is not None) else [np.nan, np.nan] for p in traj],
            dtype=np.float32,
        )
        sh_obs = np.array([p.state == "OBSERVED" for p in traj], dtype=bool)
        seg_npzs.append((npz, sh_xy, sh_obs))
        for li, f in enumerate(fids):
            frame_to_seg[int(f)] = (si, li)

    return _compile_stroke_arrays(match_entry, strokes_df, seg_npzs, frame_to_seg)


def _compute_rally_median_rgb(video_path: Path, pts_index: list, intervals: list[tuple[int, int]]) -> np.ndarray:
    sample_fs = [((a + b) // 2) for a, b in intervals]
    if len(sample_fs) > 60:
        pick = np.linspace(0, len(sample_fs) - 1, 60, dtype=int)
        sample_fs = [sample_fs[i] for i in pick]
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}
    rgb_list = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for sf in sorted(set(sample_fs)):
            container.seek(pts_index[max(0, sf - 5)].pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fi = pts_to_idx.get(int(frame.pts))
                if fi == sf:
                    rgb = cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2RGB)
                    rgb_list.append(cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA))
                    break
                if fi is not None and fi > sf:
                    break
    med = np.median(np.stack(rgb_list, axis=0), axis=0).astype(np.uint8)
    return np.moveaxis(med, -1, 0)


def _extract_fresh_match(
    match_entry: dict,
    strokes_df: pd.DataFrame,
    yolo_model: YOLO,
    tn_runner: TrackNetV3Runner,
) -> dict[str, np.ndarray]:
    """Decode only active ShuttleSet rally intervals and run YOLOv8m-pose + TrackNetV3 FP16."""
    vpath = Path(match_entry["video_path"])
    _, pts_index = build_frame_pts_index(vpath)
    n_vid = len(pts_index)

    dc = [tuple(pt) for pt in match_entry["doubles_corners"]]
    calibration = CourtCalibration.from_doubles_corners(*dc, version=f"m{match_entry['match_id']}_v1")

    # Build contiguous active rally intervals with ±18 frame buffer
    raw_intervals: list[tuple[int, int]] = []
    for (_, _), grp in strokes_df.groupby(["set_idx", "rally"]):
        f0 = max(0, int(grp["frame_int"].min()) - 18)
        f1 = min(n_vid - 1, int(grp["frame_int"].max()) + 18)
        raw_intervals.append((f0, f1))
    raw_intervals.sort()

    merged: list[tuple[int, int]] = []
    for a, b in raw_intervals:
        if merged and a <= merged[-1][1] + 25:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    total_f = sum(b - a + 1 for a, b in merged)
    print(f"  [Match {match_entry['match_id']:02d}] {len(strokes_df)} strokes across {len(merged)} rally blocks ({total_f} frames)", flush=True)

    median_rgb = _compute_rally_median_rgb(vpath, pts_index, merged)
    device_arg = 0 if torch.cuda.is_available() else "cpu"
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}

    seg_npzs = []
    frame_to_seg: dict[int, tuple[int, int]] = {}
    t0 = time.perf_counter()

    with av.open(str(vpath)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        for bi, (a, b) in enumerate(merged):
            frames_map: dict[int, np.ndarray] = {}
            seek_pts = pts_index[max(0, a - 15)].pts
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fidx = pts_to_idx.get(int(frame.pts))
                if fidx is None:
                    continue
                if a <= fidx <= b:
                    frames_map[fidx] = frame.to_ndarray(format="bgr24")
                if fidx > b:
                    break
            fids = sorted(frames_map.keys())
            frames_bgr = [frames_map[i] for i in fids]
            if not fids:
                continue

            top_raw = []
            bot_raw = []
            for k0 in range(0, len(frames_bgr), 12):
                batch = frames_bgr[k0 : k0 + 12]
                results = yolo_model.predict(batch, verbose=False, conf=0.25, imgsz=512, device=device_arg)
                for res in results:
                    if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                        top_raw.append(None)
                        bot_raw.append(None)
                        continue
                    picked = select_singles_players(
                        res.boxes.xyxy.detach().cpu().numpy(),
                        res.keypoints.data.detach().cpu().numpy(),
                        calibration,
                    )
                    top_raw.append(picked["player_top"])
                    bot_raw.append(picked["player_bottom"])

            top_sm = smooth_court_anchors(top_raw, window=5)
            bot_sm = smooth_court_anchors(bot_raw, window=5)

            raw_dets = tn_runner.predict_frames(
                fids, frames_bgr, median_rgb_resized=median_rgb, batch_size=4, sliding_step=8, use_fp16=True
            )
            block_hits = strokes_df[(strokes_df["frame_int"] >= fids[0]) & (strokes_df["frame_int"] <= fids[-1])]["frame_int"].tolist()
            traj = build_three_state_trajectory(
                raw_dets, conf_threshold=0.40, max_interp_gap=4, protected_hit_frames=block_hits, hit_window_radius=3
            )

            nf = len(fids)
            top_kpts = np.zeros((nf, 17, 3), dtype=np.float32)
            bot_kpts = np.zeros((nf, 17, 3), dtype=np.float32)
            top_anc = np.full((nf, 2), np.nan, dtype=np.float32)
            bot_anc = np.full((nf, 2), np.nan, dtype=np.float32)
            for i in range(nf):
                if top_sm[i] is not None:
                    top_kpts[i] = top_sm[i].keypoints_xyc
                    if top_sm[i].anchor_court_m != "UNKNOWN":
                        top_anc[i] = top_sm[i].anchor_court_m
                if bot_sm[i] is not None:
                    bot_kpts[i] = bot_sm[i].keypoints_xyc
                    if bot_sm[i].anchor_court_m != "UNKNOWN":
                        bot_anc[i] = bot_sm[i].anchor_court_m

            sh_xy = np.array(
                [[p.x, p.y] if (p.state == "OBSERVED" and p.x is not None) else [np.nan, np.nan] for p in traj],
                dtype=np.float32,
            )
            sh_obs = np.array([p.state == "OBSERVED" for p in traj], dtype=bool)
            blk_dict = {"top_kpts": top_kpts, "bot_kpts": bot_kpts, "top_anchor_m": top_anc, "bot_anchor_m": bot_anc}
            si = len(seg_npzs)
            seg_npzs.append((blk_dict, sh_xy, sh_obs))
            for li, f in enumerate(fids):
                frame_to_seg[int(f)] = (si, li)

            if (bi + 1) % 15 == 0 or bi == len(merged) - 1:
                dt = time.perf_counter() - t0
                print(f"    block {bi+1}/{len(merged)} elapsed={dt:.1f}s", flush=True)

    return _compile_stroke_arrays(match_entry, strokes_df, seg_npzs, frame_to_seg)


def _compile_stroke_arrays(
    match_entry: dict,
    strokes_df: pd.DataFrame,
    seg_npzs: list,
    frame_to_seg: dict[int, tuple[int, int]],
) -> dict[str, np.ndarray]:
    xs_pose, xs_traj, xs_tab = [], [], []
    ys_8, ys_18, ys_bh, ys_ah = [], [], [], []
    obs_ratios, pose_confs, hit_frames, match_ids, set_ids, rally_ids = [], [], [], [], [], []
    player_names: list[str] = []
    hitter_is_bots: list[bool] = []

    winner_name = str(match_entry["winner"]).strip()
    loser_name = str(match_entry["loser"]).strip()
    mid = int(match_entry["match_id"])

    for _, row in strokes_df.iterrows():
        hf = int(row["frame_int"])
        loc = frame_to_seg.get(hf)
        if loc is None:
            continue
        si, li = loc
        blk, sh_xy, sh_obs = seg_npzs[si]

        raw_type = str(row["type"])
        canon = map_shuttleset_to_canonical(raw_type)
        if canon not in CANONICAL_TO_IDX or raw_type not in RAW18_TO_IDX:
            continue

        # Determine hitter court half from ShuttleSet player_location_y
        py = float(row["player_location_y"]) if pd.notna(row["player_location_y"]) else None
        if py is None:
            continue
        is_bot = bool(py >= 430.0)

        h_kpts = _slice_padded_window(blk["bot_kpts"] if is_bot else blk["top_kpts"], li)
        h_anc = _slice_padded_window(blk["bot_anchor_m"] if is_bot else blk["top_anchor_m"], li)
        o_anc = _slice_padded_window(blk["top_anchor_m"] if is_bot else blk["bot_anchor_m"], li)
        s_xy = _slice_padded_window(sh_xy, li)
        s_obs = _slice_padded_window(sh_obs, li)

        xp, xt, xtab, qual = extract_stroke_window_features(
            hitter_kpts_win=h_kpts,
            hitter_anchor_win=h_anc,
            opp_anchor_win=o_anc,
            shuttle_xy_win=s_xy,
            shuttle_obs_mask_win=s_obs,
            hitter_is_bottom=is_bot,
        )

        xs_pose.append(xp)
        xs_traj.append(xt)
        xs_tab.append(xtab)
        ys_8.append(CANONICAL_TO_IDX[canon])
        ys_18.append(RAW18_TO_IDX[raw_type])
        ys_bh.append(1 if (pd.notna(row["backhand"]) and float(row["backhand"]) == 1.0) else 0)
        ys_ah.append(1 if (pd.notna(row["aroundhead"]) and float(row["aroundhead"]) == 1.0) else 0)
        obs_ratios.append(qual["shuttle_obs_ratio"])
        pose_confs.append(qual["pose_conf_mean"])
        hit_frames.append(hf)
        match_ids.append(mid)
        set_ids.append(int(row["set_idx"]))
        rally_ids.append(int(row["rally"]))
        player_names.append(winner_name if str(row["player"]).strip() == "A" else loser_name)
        hitter_is_bots.append(is_bot)

    return {
        "X_pose": np.stack(xs_pose, axis=0).astype(np.float32),
        "X_traj": np.stack(xs_traj, axis=0).astype(np.float32),
        "X_tab": np.stack(xs_tab, axis=0).astype(np.float32),
        "y_canon8": np.array(ys_8, dtype=np.int64),
        "y_raw18": np.array(ys_18, dtype=np.int64),
        "y_backhand": np.array(ys_bh, dtype=np.int64),
        "y_aroundhead": np.array(ys_ah, dtype=np.int64),
        "shuttle_obs_ratio": np.array(obs_ratios, dtype=np.float32),
        "pose_conf_mean": np.array(pose_confs, dtype=np.float32),
        "hit_frames": np.array(hit_frames, dtype=np.int32),
        "match_ids": np.array(match_ids, dtype=np.int32),
        "set_ids": np.array(set_ids, dtype=np.int32),
        "rally_ids": np.array(rally_ids, dtype=np.int32),
        "player_names": np.array(player_names),
        "hitter_is_bot": np.array(hitter_is_bots, dtype=bool),
    }


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    matches = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    yolo_model = None
    tn_runner = None

    for entry in matches:
        mid = int(entry["match_id"])
        out_npz = CACHE_DIR / f"match{mid:02d}_strokes.npz"
        if out_npz.exists():
            d = np.load(out_npz)
            print(f"[Match {mid:02d}] Cached: {len(d['y_canon8'])} strokes", flush=True)
            continue

        strokes_df = _load_match_strokes(entry)
        if mid == 28 and PHASE1_M28_CACHE.exists():
            print(f"[Match 28] Building feature arrays directly from Phase 1 cache ...", flush=True)
            arrays = _extract_from_phase1_cache_m28(entry, strokes_df)
        else:
            if yolo_model is None:
                yolo_model = YOLO(str(REPO / "weights/yolov8m-pose.pt"))
                tn_runner = TrackNetV3Runner(
                    REPO / "weights/tracknetv3/ckpts/TrackNet_best.pt",
                    REPO / "third_party/TrackNetV3",
                )
            assert tn_runner is not None
            arrays = _extract_fresh_match(entry, strokes_df, yolo_model, tn_runner)

        np.savez_compressed(out_npz, **arrays)
        print(
            f"  Saved {out_npz.name}: {len(arrays['y_canon8'])} strokes, "
            f"mean shuttle_obs={arrays['shuttle_obs_ratio'].mean():.3f}, "
            f"mean pose_conf={arrays['pose_conf_mean'].mean():.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
