"""Phase 0.3 Audit Script: PyAV PTS Diagnostics & 20-Hit Zero-Drift Contact Sheet.

Usage:
  python scripts/phase0_pts_audit.py \
      --video data/raw/match.mp4 \
      --set-csv third_party/CoachAI-Projects/ShuttleSet/set/<match>/set1.csv \
      --out-dir outputs/phase0_pts_audit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bti.io.video_reader import build_frame_pts_index, extract_frame_windows


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 PTS & ShuttleSet hit_frame alignment audit")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--set-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase0_pts_audit"))
    parser.add_argument("--num-samples", type=int, default=20)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Scanning container PTS index for {args.video} ...")
    meta, pts_index = build_frame_pts_index(args.video)
    pts_vals = np.array([fi.pts for fi in pts_index], dtype=np.int64)
    deltas = np.diff(pts_vals) if len(pts_vals) > 1 else np.array([0])
    dt_sec = deltas * meta.time_base_float

    unique_deltas, counts = np.unique(deltas, return_counts=True)
    top_deltas = sorted(zip(unique_deltas.tolist(), counts.tolist()), key=lambda x: -x[1])[:5]

    diagnostics = {
        "video": str(args.video),
        "width": meta.width,
        "height": meta.height,
        "codec": meta.codec_name,
        "time_base": meta.time_base,
        "average_rate": meta.average_rate,
        "guessed_rate": meta.guessed_rate,
        "duration_sec": meta.duration_sec,
        "stream_frames_header": meta.stream_frames,
        "demuxed_frames_actual": len(pts_index),
        "pts_delta_top5": top_deltas,
        "frame_interval_ms_min": round(float(np.min(dt_sec) * 1000.0), 4),
        "frame_interval_ms_median": round(float(np.median(dt_sec) * 1000.0), 4),
        "frame_interval_ms_max": round(float(np.max(dt_sec) * 1000.0), 4),
        "frame_interval_ms_std": round(float(np.std(dt_sec) * 1000.0), 6),
        "is_vfr_suspected": bool(np.std(dt_sec) * 1000.0 > 0.5),
    }
    (args.out_dir / "pts_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2))

    print(f"\n[2/4] Sampling {args.num_samples} evenly spaced hits from {args.set_csv} ...")
    df = pd.read_csv(args.set_csv)
    df = df.dropna(subset=["frame_num"]).copy()
    df["frame_num_int"] = df["frame_num"].astype(int)
    df = df[(df["frame_num_int"] >= 2) & (df["frame_num_int"] < len(pts_index) - 2)].reset_index(drop=True)

    sample_indices = np.linspace(0, len(df) - 1, min(args.num_samples, len(df)), dtype=int)
    sampled = df.iloc[sample_indices].reset_index(drop=True)

    offsets = (-2, -1, 0, 1, 2)
    target_frames = sampled["frame_num_int"].tolist()

    print(f"[3/4] Decoding exact PTS-matched 5-frame windows for {len(target_frames)} hits ...")
    _, decoded = extract_frame_windows(args.video, target_frames, offsets=offsets)

    print("[4/4] Rendering audit strips and contact sheets ...")
    tile_w, tile_h = 384, 216
    rows_per_sheet = 5
    sheet_rows: list[np.ndarray] = []
    sheet_idx = 0
    audit_records: list[dict] = []

    for row_i, row in sampled.iterrows():
        hf = int(row["frame_num_int"])
        rally = int(row["rally"])
        ball_round = int(float(row["ball_round"]))
        shot_type = str(row["type"])
        player = str(row["player"])
        csv_time = str(row["time"])

        tiles: list[np.ndarray] = []
        hit_pts = None
        hit_ts = None
        for off in offsets:
            fidx = hf + off
            item = decoded.get(fidx)
            if item is None:
                tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                cv2.putText(tile, f"MISSING {fidx}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                fi, bgr = item
                if off == 0:
                    hit_pts = fi.pts
                    hit_ts = fi.timestamp_sec
                tile = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                # Highlight center offset=0 frame with bright green border
                border_color = (0, 255, 0) if off == 0 else (90, 90, 90)
                border_thick = 4 if off == 0 else 1
                cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), border_color, border_thick)
                label1 = f"off={off:+d} f={fidx} t={fi.timestamp_sec:.3f}s"
                label2 = f"R{rally} S{ball_round} P={player} csv={csv_time}"
                cv2.rectangle(tile, (0, 0), (tile_w, 36), (0, 0, 0), -1)
                cv2.putText(tile, label1, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255) if off == 0 else (230, 230, 230), 1, cv2.LINE_AA)
                cv2.putText(tile, label2, (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 255), 1, cv2.LINE_AA)
            tiles.append(tile)

        strip = np.hstack(tiles)
        sheet_rows.append(strip)

        # Parse csv HH:MM:SS to rough seconds for quick drift sanity check
        parts = csv_time.split(":")
        csv_sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]) if len(parts) == 3 else None
        audit_records.append(
            {
                "sample_idx": int(row_i) + 1,
                "rally": rally,
                "ball_round": ball_round,
                "player": player,
                "raw_type": shot_type,
                "csv_time": csv_time,
                "csv_sec_approx": csv_sec,
                "hit_frame": hf,
                "pts": hit_pts,
                "pts_timestamp_sec": hit_ts,
                "delta_vs_csv_sec": round(hit_ts - csv_sec, 3) if (hit_ts is not None and csv_sec is not None) else None,
            }
        )

        if len(sheet_rows) == rows_per_sheet or row_i == len(sampled) - 1:
            sheet_idx += 1
            sheet = np.vstack(sheet_rows)
            out_img = args.out_dir / f"contact_sheet_{sheet_idx:02d}.png"
            cv2.imwrite(str(out_img), sheet)
            print(f"  Saved {out_img}")
            sheet_rows = []

    (args.out_dir / "sampled_hits_audit.json").write_text(
        json.dumps(audit_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Done. Audit artifacts written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
