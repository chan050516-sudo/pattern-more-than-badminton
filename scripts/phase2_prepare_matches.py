"""Phase 2 Step 2: Download diverse ShuttleSet matches (720p/30fps H.264) and run PTS audit."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bti.io.video_reader import build_frame_pts_index

REPO = Path(__file__).resolve().parents[1]
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
RAW_DIR = REPO / "data/raw"
OUT_DIR = REPO / "outputs/phase2_dataset"
YTDLP = REPO / ".venv/Scripts/yt-dlp.exe"

# Primary 7 matches to pair with Match #28 (total 8 matches: MS + WS, L+R handed, 5 tournaments)
# Plus backup candidates if any video is unavailable on YouTube.
TARGET_MATCH_IDS = [35, 21, 37, 23, 43, 13, 10]
BACKUP_MATCH_IDS = [26, 33, 34, 42, 3, 25, 29]
DESIRED_NEW_MATCHES = 7


def _probe_format_136(url: str) -> str | None:
    """Return best 720p 30fps H.264 video-only format id (prefer 136) if available."""
    proc = subprocess.run([str(YTDLP), "-F", url], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    lines = proc.stdout.splitlines()
    # Prefer exact 136 (1280x720 30fps avc1 mp4_dash)
    for ln in lines:
        if ln.startswith("136 ") and "1280x720" in ln:
            return "136"
    # Fallback: any 1280x720 mp4 30fps video-only avc1
    for ln in lines:
        if "1280x720" in ln and "mp4" in ln and "avc1" in ln:
            return ln.split()[0]
    return None


def _audit_video_pts(video_path: Path, match_folder: Path) -> dict:
    meta, pts_index = build_frame_pts_index(video_path)
    pts_vals = np.array([fi.pts for fi in pts_index], dtype=np.int64)
    deltas = np.diff(pts_vals) if len(pts_vals) > 1 else np.array([0])
    dt_ms = deltas * meta.time_base_float * 1000.0

    # Check delta vs ShuttleSet csv HH:MM:SS across set1 & set2
    max_abs_delta_sec = 0.0
    total_clean_strokes = 0
    in_bounds = 0
    for csv_p in sorted(match_folder.glob("set*.csv")):
        df = pd.read_csv(csv_p).dropna(subset=["frame_num"])
        df = df[df["type"] != "未知球種"]
        total_clean_strokes += len(df)
        for _, row in df.iloc[:: max(1, len(df) // 20)].iterrows():
            f = int(float(row["frame_num"]))
            if 0 <= f < len(pts_index):
                in_bounds += 1
                parts = str(row["time"]).split(":")
                if len(parts) == 3:
                    csv_s = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                    diff = abs(pts_index[f].timestamp_sec - csv_s)
                    max_abs_delta_sec = max(max_abs_delta_sec, diff)

    ok = (
        meta.width == 1280
        and meta.height == 720
        and (meta.average_rate is not None and abs(meta.average_rate - 30.0) < 0.2)
        and max_abs_delta_sec <= 2.5
        and in_bounds > 0
    )
    return {
        "width": meta.width,
        "height": meta.height,
        "codec": meta.codec_name,
        "time_base": meta.time_base,
        "fps": round(float(meta.average_rate or 0.0), 4),
        "total_frames": len(pts_index),
        "frame_interval_ms_std": round(float(np.std(dt_ms)), 6),
        "total_clean_strokes": total_clean_strokes,
        "max_abs_delta_vs_csv_sec": round(max_abs_delta_sec, 3),
        "pts_audit_pass": ok,
    }


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    match_df = pd.read_csv(SET_DIR / "match.csv").set_index("id")
    hom_df = pd.read_csv(SET_DIR / "homography.csv").set_index("id")

    manifest_entries: list[dict] = []

    # Always include Match #28 first (already downloaded & audited in Phase 0/1)
    m28_path = RAW_DIR / "match28_axelsen_ng_thailand_open_2021_finals.mp4"
    m28_row = match_df.loc[28]
    m28_hom = hom_df.loc[28]
    manifest_entries.append(
        {
            "match_id": 28,
            "video_folder": str(m28_row["video"]),
            "video_path": str(m28_path),
            "tournament": str(m28_row["tournament"]),
            "winner": str(m28_row["winner"]),
            "loser": str(m28_row["loser"]),
            "doubles_corners": [
                [float(m28_hom["upleft_x"]), float(m28_hom["upleft_y"])],
                [float(m28_hom["upright_x"]), float(m28_hom["upright_y"])],
                [float(m28_hom["downleft_x"]), float(m28_hom["downleft_y"])],
                [float(m28_hom["downright_x"]), float(m28_hom["downright_y"])],
            ],
            "audit": _audit_video_pts(m28_path, SET_DIR / str(m28_row["video"])),
        }
    )
    print(f"[Match 28] Ready: {manifest_entries[-1]['audit']}", flush=True)

    downloaded_new = 0
    for mid in TARGET_MATCH_IDS + BACKUP_MATCH_IDS:
        if downloaded_new >= DESIRED_NEW_MATCHES:
            break
        row = match_df.loc[mid]
        hrow = hom_df.loc[mid]
        url = str(row["url"])
        out_mp4 = RAW_DIR / f"match{mid:02d}.mp4"
        folder = SET_DIR / str(row["video"])

        if not out_mp4.exists():
            print(f"\n[Match {mid:02d}] Probing {row['video']} ({url}) ...", flush=True)
            fmt = _probe_format_136(url)
            if fmt is None:
                print(f"  SKIP: 720p/30fps H.264 unavailable for Match {mid}", flush=True)
                continue
            print(f"  Downloading format {fmt} -> {out_mp4.name} ...", flush=True)
            dl = subprocess.run([str(YTDLP), "-f", fmt, "-o", str(out_mp4), url])
            if dl.returncode != 0 or not out_mp4.exists():
                print(f"  SKIP: Download failed for Match {mid}", flush=True)
                continue

        audit = _audit_video_pts(out_mp4, folder)
        print(f"  [Match {mid:02d}] PTS audit: {audit}", flush=True)
        if not audit["pts_audit_pass"]:
            print(f"  SKIP: Failed PTS/720p/30fps audit for Match {mid} (drift={audit['max_abs_delta_vs_csv_sec']}s)", flush=True)
            continue

        manifest_entries.append(
            {
                "match_id": int(mid),
                "video_folder": str(row["video"]),
                "video_path": str(out_mp4),
                "tournament": str(row["tournament"]),
                "winner": str(row["winner"]),
                "loser": str(row["loser"]),
                "doubles_corners": [
                    [float(hrow["upleft_x"]), float(hrow["upleft_y"])],
                    [float(hrow["upright_x"]), float(hrow["upright_y"])],
                    [float(hrow["downleft_x"]), float(hrow["downleft_y"])],
                    [float(hrow["downright_x"]), float(hrow["downright_y"])],
                ],
                "audit": audit,
            }
        )
        downloaded_new += 1

    out_manifest = OUT_DIR / "matches_manifest.json"
    out_manifest.write_text(json.dumps(manifest_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(manifest_entries)} verified matches to {out_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
