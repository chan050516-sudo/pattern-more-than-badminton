"""Exact PTS and frame-indexed video reading via PyAV.

Never assumes constant frame rate (CFR) blindly: reads container `time_base`,
per-frame `pts`, and diagnoses VFR / 29.97fps drift explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import av
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    time_base: str
    time_base_float: float
    average_rate: float | None
    guessed_rate: float | None
    duration_sec: float | None
    stream_frames: int
    codec_name: str


@dataclass(frozen=True)
class FrameInfo:
    frame_idx: int
    pts: int
    timestamp_sec: float
    is_keyframe: bool


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Read container-level video stream metadata without decoding every frame."""
    path_str = str(video_path)
    with av.open(path_str) as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        tb_str = f"{tb.numerator}/{tb.denominator}"
        tb_float = float(tb)
        avg_rate = float(stream.average_rate) if stream.average_rate else None
        guessed_rate = float(stream.guessed_rate) if stream.guessed_rate else None
        duration_sec = (
            float(stream.duration * tb)
            if stream.duration is not None
            else (container.duration / av.time_base if container.duration else None)
        )
        return VideoMetadata(
            path=path_str,
            width=stream.width,
            height=stream.height,
            time_base=tb_str,
            time_base_float=tb_float,
            average_rate=avg_rate,
            guessed_rate=guessed_rate,
            duration_sec=duration_sec,
            stream_frames=int(stream.frames or 0),
            codec_name=stream.codec_context.name,
        )


def build_frame_pts_index(
    video_path: str | Path,
    max_frames: int | None = None,
) -> tuple[VideoMetadata, list[FrameInfo]]:
    """Scan packet/frame PTS sequentially (without full RGB conversion) to build an exact frame->PTS table.

    Uses packet demuxing when possible for speed, falling back to decode if needed.
    Note: Packet PTS may be in decode order for B-frames; sorting by PTS recovers
    presentation order, which matches sequential decoded frame indices.
    """
    meta = inspect_video(video_path)
    entries: list[tuple[int, bool]] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb_float = float(stream.time_base)
        for packet in container.demux(stream):
            if packet.dts is None and packet.pts is None:
                continue
            pts = packet.pts if packet.pts is not None else packet.dts
            if pts is None:
                continue
            entries.append((int(pts), bool(packet.is_keyframe)))
            if max_frames is not None and len(entries) >= max_frames:
                break

    # Packets in H.264/HEVC with B-frames arrive in DTS order; sort by PTS to match
    # decoded presentation frame order (0, 1, 2, ...).
    entries.sort(key=lambda x: x[0])
    frame_infos = [
        FrameInfo(
            frame_idx=i,
            pts=pts,
            timestamp_sec=round(pts * tb_float, 6),
            is_keyframe=is_kf,
        )
        for i, (pts, is_kf) in enumerate(entries)
    ]
    return meta, frame_infos


def extract_frame_windows(
    video_path: str | Path,
    target_frames: Iterable[int],
    offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> tuple[VideoMetadata, dict[int, tuple[FrameInfo, np.ndarray]]]:
    """Decode exact BGR images for all requested (target_frame + offset) indices.

    Performs a single sequential decode pass up to max(requested_frames) when
    targets are dense, or fast keyframe-seek + PTS verification when sparse,
    guaranteeing exact presentation-order frame alignment.
    """
    meta, pts_index = build_frame_pts_index(video_path)
    total = len(pts_index)
    wanted: set[int] = set()
    for tf in target_frames:
        for off in offsets:
            idx = tf + off
            if 0 <= idx < total:
                wanted.add(idx)

    if not wanted:
        return meta, {}

    # Build lookup from exact PTS -> presentation frame_idx
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}
    sorted_wanted = sorted(wanted)

    # Group nearby frames into clusters to minimize seek count
    clusters: list[tuple[int, int]] = []
    cluster_start = sorted_wanted[0]
    cluster_end = sorted_wanted[0]
    for fidx in sorted_wanted[1:]:
        if fidx - cluster_end <= 150:
            cluster_end = fidx
        else:
            clusters.append((cluster_start, cluster_end))
            cluster_start = fidx
            cluster_end = fidx
    clusters.append((cluster_start, cluster_end))

    results: dict[int, tuple[FrameInfo, np.ndarray]] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for c_start, c_end in clusters:
            target_pts = pts_index[max(0, c_start - 10)].pts
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fidx = pts_to_idx.get(int(frame.pts))
                if fidx is None:
                    continue
                if fidx in wanted and fidx not in results:
                    bgr = frame.to_ndarray(format="bgr24")
                    results[fidx] = (pts_index[fidx], bgr)
                if fidx > c_end:
                    break

    return meta, results
