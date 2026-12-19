"""Compact Sharded Viewer Track Exporter (`viewer_bundle/`).

Follows docs/live_commentary_and_viewer_design.md anti-bloat design:
  - Exports integer-quantized pixel coordinates (skeletons & 3-state shuttle) and
    centimeter-quantized court anchors into per-segment lazy-loadable JSON shards
    under `tracks/seg_XXXX.json`, keeping a full 50-min match within ~5-8 MB.
  - Copies `match_tactical_ir.json`, `tactical_patterns.json`, `segments.json`, and
    writes `viewer_manifest.json` containing singles court overlay lines, segment
    timestamp index (for binary search with `requestVideoFrameCallback`), and rally index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bti.schemas import SegmentsManifest, TacticalIRDocument
from bti.stage1_perception.court import COURT_LENGTH_M, SINGLES_WIDTH_M, CourtCalibration
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory
from bti.stage4_tactics.patterns import extract_tactical_patterns

# Compact 12-body-keypoint indices (COCO 5..16: shoulders, elbows, wrists, hips, knees, ankles)
BODY_KPT_INDICES = tuple(range(5, 17))
STATE_CODE = {"UNKNOWN": 0, "OBSERVED": 1, "INTERPOLATED": 2}


def _pack_kpts(present: bool, kpts: np.ndarray) -> list[int] | None:
    """Pack 12 COCO body keypoints (5..16) into flat 24-int list [x0,y0,...], -1 if invisible."""
    if not present:
        return None
    out: list[int] = []
    for k in BODY_KPT_INDICES:
        if kpts[k, 2] >= 0.35 and kpts[k, 0] > 0 and kpts[k, 1] > 0:
            out.append(int(round(float(kpts[k, 0]))))
            out.append(int(round(float(kpts[k, 1]))))
        else:
            out.append(-1)
            out.append(-1)
    return out


def _pack_anchor_cm(anc: np.ndarray) -> list[int] | None:
    if np.isnan(anc[0]) or np.isnan(anc[1]):
        return None
    return [int(round(float(anc[0]) * 100.0)), int(round(float(anc[1]) * 100.0))]


def _court_overlay_lines_px(cal: CourtCalibration) -> list[list[list[int]]]:
    """Compute singles court overlay line segments in integer image coordinates."""
    w, l = SINGLES_WIDTH_M, COURT_LENGTH_M
    segs_m = [
        ((0.0, 0.0), (w, 0.0)),
        ((w, 0.0), (w, l)),
        ((w, l), (0.0, l)),
        ((0.0, l), (0.0, 0.0)),
        ((0.0, l / 2.0), (w, l / 2.0)),  # net
        ((0.0, l / 2.0 - 1.98), (w, l / 2.0 - 1.98)),  # top short service
        ((0.0, l / 2.0 + 1.98), (w, l / 2.0 + 1.98)),  # bottom short service
        ((w / 2.0, 0.0), (w / 2.0, l / 2.0 - 1.98)),  # top center line
        ((w / 2.0, l / 2.0 + 1.98), (w / 2.0, l)),  # bottom center line
    ]
    out: list[list[list[int]]] = []
    for (x0, y0), (x1, y1) in segs_m:
        p0 = cal.court_to_img(x0, y0)
        p1 = cal.court_to_img(x1, y1)
        out.append([[int(round(p0[0])), int(round(p0[1]))], [int(round(p1[0])), int(round(p1[1]))]])
    return out


def update_bundles_index(
    index_path: str | Path,
    bundle_id: str,
    label: str,
    bundle_rel_path: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Create or update a multi-match `bundles/index.json` catalog for the Viewer Match Selector."""
    ipath = Path(index_path)
    ipath.parent.mkdir(parents=True, exist_ok=True)
    if ipath.exists():
        doc = json.loads(ipath.read_text(encoding="utf-8"))
        matches = [m for m in doc.get("matches", []) if m.get("id") != bundle_id]
    else:
        matches = []

    matches.append(
        {
            "id": bundle_id,
            "label": label,
            "match_id": manifest["match_id"],
            "bundle_path": bundle_rel_path.replace("\\", "/"),
            "video_filename": manifest.get("video_filename"),
            "total_rallies": manifest.get("total_rallies", 0),
            "total_events": manifest.get("total_events", 0),
            "tracks_total_mb": manifest.get("tracks_total_mb", 0.0),
            "players": manifest.get("players", {}),
        }
    )
    out = {"schema_version": "3.1.1", "matches": matches}
    ipath.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def export_viewer_bundle(
    ir_doc: TacticalIRDocument,
    stage1_cache_dir: str | Path,
    calibration: CourtCalibration,
    out_dir: str | Path,
    segments_manifest: SegmentsManifest | None = None,
    patterns_doc: dict[str, Any] | None = None,
    video_filename: str | None = None,
    bundles_index_path: str | Path | None = None,
    bundle_id: str | None = None,
    bundle_label: str | None = None,
) -> dict[str, Any]:
    """Export sharded integer-quantized `viz_tracks` + manifests for the React+Canvas Viewer."""
    cdir = Path(stage1_cache_dir)
    odir = Path(out_dir)
    tracks_dir = odir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)

    s1_idx = json.loads((cdir / "stage1_index.json").read_text(encoding="utf-8"))
    s2_cfg = ir_doc.pipeline_metadata.stage2_config or {}
    sh_conf = float(s2_cfg.get("shuttle_conf_thresh", 0.40))
    sh_max_px = float(s2_cfg.get("max_px_per_frame", 110.0))
    sh_max_gap = int(s2_cfg.get("max_interp_gap", 4))
    sh_rej_2f = bool(s2_cfg.get("reject_two_frame_glitches", False))

    if patterns_doc is None:
        patterns_doc = extract_tactical_patterns(ir_doc)

    # Save IR, patterns, and optional segments
    (odir / "match_tactical_ir.json").write_text(ir_doc.model_dump_json(), encoding="utf-8")
    (odir / "tactical_patterns.json").write_text(
        json.dumps(patterns_doc, separators=(",", ":")), encoding="utf-8"
    )
    if segments_manifest is not None:
        (odir / "segments.json").write_text(segments_manifest.model_dump_json(), encoding="utf-8")

    # Export compact sharded tracks per Stage 1 segment
    shard_index: list[dict[str, Any]] = []
    total_bytes = 0
    total_frames = 0

    for seg_i, sm in enumerate(s1_idx["segments"]):
        npz = np.load(cdir / sm["npz_file"])
        fids = npz["frame_ids"]
        ts_arr = npz["timestamp_sec"]
        n = len(fids)
        if n == 0:
            continue

        ev_hits = [
            e.timing.hit_frame
            for e in ir_doc.events
            if int(fids[0]) <= e.timing.hit_frame <= int(fids[-1])
        ]
        raw_dets = [
            RawShuttleDetection(
                int(fids[i]),
                None if np.isnan(npz["shuttle_x"][i]) else float(npz["shuttle_x"][i]),
                None if np.isnan(npz["shuttle_y"][i]) else float(npz["shuttle_y"][i]),
                float(npz["shuttle_conf"][i]),
            )
            for i in range(n)
        ]
        traj = build_three_state_trajectory(
            raw_dets,
            conf_threshold=sh_conf,
            max_px_per_frame=sh_max_px,
            max_interp_gap=sh_max_gap,
            protected_hit_frames=ev_hits,
            hit_window_radius=3,
            reject_two_frame_glitches=sh_rej_2f,
        )

        # Compact columnar arrays (minimal JSON size)
        t_ms = [int(round(float(x) * 1000.0)) for x in ts_arr]
        sh_arr = [
            [
                STATE_CODE[p.state],
                -1 if p.x is None else int(round(p.x)),
                -1 if p.y is None else int(round(p.y)),
                int(round(p.confidence * 100.0)),
            ]
            for p in traj
        ]
        top_k = [_pack_kpts(bool(npz["top_present"][i]), npz["top_kpts"][i]) for i in range(n)]
        bot_k = [_pack_kpts(bool(npz["bot_present"][i]), npz["bot_kpts"][i]) for i in range(n)]
        top_a = [_pack_anchor_cm(npz["top_anchor_m"][i]) for i in range(n)]
        bot_a = [_pack_anchor_cm(npz["bot_anchor_m"][i]) for i in range(n)]
        top_u = [1 if bool(npz["top_uncertain"][i]) else 0 for i in range(n)]
        bot_u = [1 if bool(npz["bot_uncertain"][i]) else 0 for i in range(n)]

        shard_name = f"seg_{seg_i:04d}.json"
        shard_payload = {
            "shot_id": int(sm["shot_id"]),
            "top_player_id": str(sm["top_player_id"]),
            "bottom_player_id": str(sm["bottom_player_id"]),
            "line_alignment_score": round(float(sm["line_alignment_score"]), 3),
            "frames": [int(f) for f in fids],
            "t_ms": t_ms,
            "sh": sh_arr,
            "tk": top_k,
            "bk": bot_k,
            "ta": top_a,
            "ba": bot_a,
            "tu": top_u,
            "bu": bot_u,
        }
        shard_text = json.dumps(shard_payload, separators=(",", ":"))
        shard_path = tracks_dir / shard_name
        shard_path.write_text(shard_text, encoding="utf-8")
        total_bytes += shard_path.stat().st_size
        total_frames += n

        shard_index.append(
            {
                "shard": f"tracks/{shard_name}",
                "shot_id": int(sm["shot_id"]),
                "start_frame": int(fids[0]),
                "end_frame": int(fids[-1]),
                "start_sec": round(float(ts_arr[0]), 3),
                "end_sec": round(float(ts_arr[-1]), 3),
                "n_frames": n,
                "top_player_id": str(sm["top_player_id"]),
                "bottom_player_id": str(sm["bottom_player_id"]),
            }
        )

    # Compact rally timeline index for Scrubber + "Skip Dead-Ball & Replays"
    rallies_by_id: dict[int, list] = {}
    for ev in ir_doc.events:
        rallies_by_id.setdefault(ev.rally_id, []).append(ev)

    rally_index = []
    for rid in sorted(rallies_by_id.keys()):
        evs = sorted(rallies_by_id[rid], key=lambda e: e.stroke_index)
        rally_index.append(
            {
                "rally_id": rid,
                "game_number": evs[0].rally_context.game_number if evs[0].rally_context else None,
                "rally_status": evs[0].rally_status,
                "n_strokes": len(evs),
                "start_sec": round(max(0.0, float(evs[0].timing.timestamp_sec) - 0.8), 3),
                "end_sec": round(float(evs[-1].timing.timestamp_sec) + 1.2, 3),
                "first_hit_sec": float(evs[0].timing.timestamp_sec),
                "last_hit_sec": float(evs[-1].timing.timestamp_sec),
                "n_review": sum(1 for e in evs if e.audit.requires_human_review),
                "n_abstain": sum(1 for e in evs if e.inferred.inference_status != "ACCEPTED"),
            }
        )

    manifest = {
        "schema_version": "3.1.1",
        "match_id": ir_doc.pipeline_metadata.match_id,
        "video_filename": video_filename,
        "video_size": [1280, 720],
        "court_dimensions_m": [SINGLES_WIDTH_M, COURT_LENGTH_M],
        "court_lines_px": _court_overlay_lines_px(calibration),
        "players": {
            pid: {"name": p.name, "handedness": p.handedness}
            for pid, p in ir_doc.pipeline_metadata.players.items()
        },
        "total_events": len(ir_doc.events),
        "total_rallies": len(rally_index),
        "total_track_frames": total_frames,
        "tracks_total_mb": round(total_bytes / (1024 * 1024), 3),
        "shards": shard_index,
        "rallies": rally_index,
    }
    (odir / "viewer_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if bundles_index_path is not None:
        ipath = Path(bundles_index_path)
        bid = bundle_id or ir_doc.pipeline_metadata.match_id
        blabel = bundle_label or ir_doc.pipeline_metadata.match_id
        try:
            rel = str(odir.resolve().relative_to(ipath.parent.resolve()))
        except ValueError:
            rel = str(odir.resolve())
        update_bundles_index(ipath, bid, blabel, rel, manifest)

    return {
        "out_dir": str(odir),
        "n_shards": len(shard_index),
        "total_track_frames": total_frames,
        "tracks_total_mb": manifest["tracks_total_mb"],
    }
