"""Auditable Debug Video renderer (`annotated_debug.mp4`).

Left panel: 5.18m x 13.40m singles lines, YOLOv8-Pose skeletons, P1/P2 identity badges,
color-coded 3-state shuttle trail (Green=OBSERVED, Yellow=INTERPOLATED, Red=UNKNOWN),
stroke hit banners (strictly ASCII-safe), and audit conflict alerts.
Right panel: synchronized 2D top-down BWF singles court radar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import av
import cv2
import numpy as np

from bti.io.video_reader import build_frame_pts_index
from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument
from bti.stage1_perception.court import CourtCalibration, render_2d_court_radar
from bti.stage1_perception.shuttle import RawShuttleDetection, ShuttlePoint, build_three_state_trajectory

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

STATE_COLORS = {
    "OBSERVED": (0, 255, 0),
    "INTERPOLATED": (0, 220, 255),
    "UNKNOWN": (0, 0, 255),
}


def _draw_kpts_and_label(
    img: np.ndarray,
    present: bool,
    kpts: np.ndarray,
    bbox: np.ndarray,
    label: str,
    color: tuple[int, int, int],
    uncertain: bool,
) -> None:
    if not present or np.isnan(bbox[0]):
        return
    for a, b in SKELETON_EDGES:
        if kpts[a, 2] > 0.35 and kpts[b, 2] > 0.35:
            p1 = (int(kpts[a, 0]), int(kpts[a, 1]))
            p2 = (int(kpts[b, 0]), int(kpts[b, 1]))
            cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    for k in range(5, 17):
        if kpts[k, 2] > 0.35:
            cv2.circle(img, (int(kpts[k, 0]), int(kpts[k, 1])), 3, color, -1, cv2.LINE_AA)

    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    tag_color = (0, 165, 255) if uncertain else color
    cv2.putText(img, label, (max(4, x1), max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, tag_color, 2, cv2.LINE_AA)


def render_match_debug_highlights(
    video_path: str | Path,
    stage1_cache_dir: str | Path,
    ir_doc: TacticalIRDocument,
    calibration: CourtCalibration,
    out_mp4: str | Path,
    rally_ids: Sequence[int] | None = None,
    max_rallies: int = 6,
    fps: float = 30.0,
    keyframe_grid_path: str | Path | None = None,
) -> dict:
    """Render selected rallies from a compiled match into an auditable side-by-side debug MP4."""
    vpath = Path(video_path)
    cdir = Path(stage1_cache_dir)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage1_index = json.loads((cdir / "stage1_index.json").read_text(encoding="utf-8"))
    _, pts_index = build_frame_pts_index(vpath)
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}

    # Group IR events by rally_id
    by_rally: dict[int, list[StrokeEvent]] = {}
    for ev in ir_doc.events:
        by_rally.setdefault(ev.rally_id, []).append(ev)

    if rally_ids is None:
        # Pick representative rallies spanning Game 1, Game 2 (side switch), and review-flagged rallies
        all_rids = sorted(by_rally.keys())
        g1 = [r for r in all_rids if (by_rally[r][0].rally_context and by_rally[r][0].rally_context.game_number == 1) and len(by_rally[r]) >= 5]
        g2 = [r for r in all_rids if (by_rally[r][0].rally_context and by_rally[r][0].rally_context.game_number == 2) and len(by_rally[r]) >= 5]
        picked: list[int] = []
        if g1:
            picked.extend(g1[: max(1, max_rallies // 2)])
        if g2:
            picked.extend(g2[: max(1, max_rallies - len(picked))])
        if len(picked) < max_rallies:
            for r in all_rids:
                if r not in picked and len(by_rally[r]) >= 4:
                    picked.append(r)
                if len(picked) >= max_rallies:
                    break
        selected_rids = picked[:max_rallies]
    else:
        selected_rids = [r for r in rally_ids if r in by_rally]

    # Map frame_idx -> segment cache metadata
    seg_lookup = stage1_index["segments"]

    def _find_seg(frame_idx: int) -> dict | None:
        for s in seg_lookup:
            if s["start_frame"] <= frame_idx <= s["end_frame"]:
                return s
        return None

    writer = None
    total_written = 0
    keyframe_snaps: list[np.ndarray] = []

    for rid in selected_rids:
        r_events = by_rally[rid]
        ev_by_frame = {e.timing.hit_frame: e for e in r_events}
        f0 = max(0, min(e.timing.hit_frame for e in r_events) - 18)
        f1 = max(e.timing.hit_frame for e in r_events) + 24

        seg_meta = _find_seg(r_events[0].timing.hit_frame)
        if seg_meta is None:
            continue
        npz = np.load(cdir / seg_meta["npz_file"])
        fids = npz["frame_ids"]
        id2loc = {int(f): i for i, f in enumerate(fids)}
        f0 = max(int(fids[0]), f0)
        f1 = min(int(fids[-1]), f1)

        raw_dets = [
            RawShuttleDetection(
                int(fids[i]),
                None if np.isnan(npz["shuttle_x"][i]) else float(npz["shuttle_x"][i]),
                None if np.isnan(npz["shuttle_y"][i]) else float(npz["shuttle_y"][i]),
                float(npz["shuttle_conf"][i]),
            )
            for i in range(len(fids))
        ]
        s2_cfg = ir_doc.pipeline_metadata.stage2_config or {}
        traj = build_three_state_trajectory(
            raw_dets,
            conf_threshold=float(s2_cfg.get("shuttle_conf_thresh", 0.40)),
            max_px_per_frame=float(s2_cfg.get("max_px_per_frame", 110.0)),
            max_interp_gap=int(s2_cfg.get("max_interp_gap", 4)),
            protected_hit_frames=[e.timing.hit_frame for e in r_events],
            hit_window_radius=3,
            reject_two_frame_glitches=bool(s2_cfg.get("reject_two_frame_glitches", False)),
        )
        shuttle_by_f: dict[int, ShuttlePoint] = {p.frame_idx: p for p in traj}

        # Decode [f0..f1]
        decoded: dict[int, np.ndarray] = {}
        with av.open(str(vpath)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            seek_pts = pts_index[max(0, f0 - 15)].pts
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fi = pts_to_idx.get(int(frame.pts))
                if fi is None:
                    continue
                if f0 <= fi <= f1:
                    decoded[fi] = frame.to_ndarray(format="bgr24")
                if fi > f1:
                    break

        top_pid = str(seg_meta["top_player_id"])
        bot_pid = str(seg_meta["bottom_player_id"])
        game_num = r_events[0].rally_context.game_number if r_events[0].rally_context else None
        active_banner: tuple[str, tuple[int, int, int], int] | None = None

        for fi in sorted(decoded.keys()):
            li = id2loc.get(fi)
            if li is None:
                continue
            bgr = decoded[fi]
            h, w = bgr.shape[:2]

            vis = calibration.draw_singles_overlay(bgr, draw_doubles_ref=False)
            _draw_kpts_and_label(
                vis,
                bool(npz["top_present"][li]),
                npz["top_kpts"][li],
                npz["top_bbox"][li],
                f"{top_pid} (TOP)",
                (255, 140, 60),
                bool(npz["top_uncertain"][li]),
            )
            _draw_kpts_and_label(
                vis,
                bool(npz["bot_present"][li]),
                npz["bot_kpts"][li],
                npz["bot_bbox"][li],
                f"{bot_pid} (BOT)",
                (80, 255, 120),
                bool(npz["bot_uncertain"][li]),
            )

            # 12-frame shuttle trail
            trail: list[ShuttlePoint] = []
            for fp in range(fi - 12, fi + 1):
                sp = shuttle_by_f.get(fp)
                if sp is not None and sp.x is not None and sp.y is not None:
                    trail.append(sp)
            for p1, p2 in zip(trail[:-1], trail[1:]):
                if p2.frame_idx - p1.frame_idx <= 2:
                    cv2.line(vis, (int(p1.x), int(p1.y)), (int(p2.x), int(p2.y)), STATE_COLORS[p2.state], 2, cv2.LINE_AA)
            cur_sp = shuttle_by_f.get(fi)
            if cur_sp is not None and cur_sp.x is not None and cur_sp.y is not None:
                cv2.circle(vis, (int(cur_sp.x), int(cur_sp.y)), 6, STATE_COLORS[cur_sp.state], 2, cv2.LINE_AA)

            # Header bar (strictly ASCII)
            cur_state = cur_sp.state if cur_sp else "UNKNOWN"
            cur_conf = cur_sp.confidence if cur_sp else 0.0
            cv2.rectangle(vis, (0, 0), (w, 42), (18, 22, 24), -1)
            hdr = f"G{game_num or '?'} R{rid} | f={fi} | Shuttle: {cur_state} (p={cur_conf:.2f}) | DriftAlign={seg_meta['line_alignment_score']:.2f}"
            cv2.putText(vis, hdr, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, STATE_COLORS[cur_state], 2, cv2.LINE_AA)

            if fi in ev_by_frame:
                ev = ev_by_frame[fi]
                fl_str = f" [AUDIT: {','.join(ev.audit.rule_conflict_flags)}]" if ev.audit.rule_conflict_flags else " [OK]"
                b_txt = (
                    f"HIT S{ev.stroke_index}: {ev.observed.hitter_player_id} ({ev.observed.hitter_candidate}) "
                    f"h={ev.observed.contact_height_rel} ang={ev.observed.shuttle_2d_launch_angle_deg} "
                    f"dir={ev.analytics.shot_direction}{fl_str}"
                )
                b_col = (0, 140, 255) if ev.audit.requires_human_review else (140, 255, 180)
                active_banner = (b_txt, b_col, fi + 14)

            if active_banner is not None:
                if fi <= active_banner[2]:
                    cv2.rectangle(vis, (0, h - 42), (w, h), (14, 18, 26), -1)
                    cv2.putText(vis, active_banner[0], (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, active_banner[1], 1, cv2.LINE_AA)
                else:
                    active_banner = None

            t_anc = npz["top_anchor_m"][li]
            b_anc = npz["bot_anchor_m"][li]
            t_m = None if np.isnan(t_anc[0]) else (float(t_anc[0]), float(t_anc[1]))
            b_m = None if np.isnan(b_anc[0]) else (float(b_anc[0]), float(b_anc[1]))
            radar = render_2d_court_radar(
                height_px=h,
                top_anchor_m=t_m,
                bottom_anchor_m=b_m,
                top_uncertain=bool(npz["top_uncertain"][li]),
                bottom_uncertain=bool(npz["bot_uncertain"][li]),
                title=f"Radar G{game_num or '?'} ({top_pid} top / {bot_pid} bot)",
            )
            combined = np.hstack([vis, radar])
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (combined.shape[1], combined.shape[0]))
            writer.write(combined)
            total_written += 1

            if fi in ev_by_frame and len(keyframe_snaps) < 6:
                if len(keyframe_snaps) < len(selected_rids) and (not keyframe_snaps or rid != selected_rids[0] or ev_by_frame[fi].stroke_index in (1, 3)):
                    keyframe_snaps.append(combined)

    if writer is not None:
        writer.release()

    if keyframe_grid_path is not None and keyframe_snaps:
        tiles = [cv2.resize(im, (840, 368), interpolation=cv2.INTER_AREA) for im in keyframe_snaps[:6]]
        while len(tiles) < 6:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([
            np.hstack(tiles[0:2]),
            np.hstack(tiles[2:4]),
            np.hstack(tiles[4:6]),
        ])
        cv2.imwrite(str(keyframe_grid_path), grid)

    return {
        "out_mp4": str(out_path),
        "rallies_rendered": selected_rids,
        "frames_written": total_written,
    }

