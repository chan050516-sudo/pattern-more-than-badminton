"""Extract 4 real auditable failure boundary slices from Match #28 with video frames + audit metadata
for docs/failure_boundary_catalog.md (Proposal Section 9.4).
"""

from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import numpy as np

from bti.io.video_reader import build_frame_pts_index
from bti.schemas import TacticalIRDocument
from bti.stage1_perception.court import CourtCalibration

REPO = Path(__file__).resolve().parents[1]
VIDEO_PATH = REPO / "data/raw/match28_axelsen_ng_thailand_open_2021_finals.mp4"
IR_PATH = REPO / "outputs/phase2_experiments/match28_end_to_end_tactical_ir.json"
PAT_PATH = REPO / "outputs/phase3_match28/tactical_report/tactical_patterns.json"
CACHE_DIR = REPO / "outputs/phase1_match28/stage1_cache"
ASSETS_DIR = REPO / "docs/assets/failure_cases"

MATCH28_DOUBLES_CORNERS = (
    (412.2, 302.6),
    (863.8, 300.8),
    (289.4, 660.4),
    (989.0, 658.6),
)


def _decode_frames(video_path: Path, target_frames: list[int]) -> dict[int, np.ndarray]:
    _, pts_index = build_frame_pts_index(video_path)
    pts_to_idx = {fi.pts: fi.frame_idx for fi in pts_index}
    out: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for tf in sorted(set(target_frames)):
            seek_pts = pts_index[max(0, tf - 15)].pts
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                fi = pts_to_idx.get(int(frame.pts))
                if fi is None:
                    continue
                if fi == tf:
                    out[tf] = frame.to_ndarray(format="bgr24")
                    break
                if fi > tf + 2:
                    break
    return out


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ir = TacticalIRDocument.model_validate_json(IR_PATH.read_text(encoding="utf-8"))
    pats = json.loads(PAT_PATH.read_text(encoding="utf-8"))["patterns"]
    cal = CourtCalibration.from_doubles_corners(*MATCH28_DOUBLES_CORNERS, version="m28_failure_catalog")

    # Select 4 distinct real failure slices from Match #28
    # 1) High-speed shuttle dropout + ABSTAIN
    c1 = next(
        e for e in ir.events
        if "SHUTTLE_UNKNOWN_AT_HIT" in e.audit.rule_conflict_flags and e.inferred.inference_status == "ABSTAIN"
    )
    # 2) Jump/occlusion anchor uncertainty flag (pick a clean-ish smash or overhead stroke with anchor_uncertainty_flag=True)
    c2 = next(
        e for e in ir.events
        if e.observed.anchor_uncertainty_flag
        and e.timing.hit_frame != c1.timing.hit_frame
        and e.observed.shuttle_state_at_hit == "OBSERVED"
    )
    # 3) Mid-rally broadcast camera cut
    c3 = next(
        e for e in ir.events
        if "CAMERA_CUT_MID_RALLY" in e.audit.rule_conflict_flags
    )
    # 4) Non-destructive CONSECUTIVE_SAME_HITTER conflict interception (shuttle observed, no camera cut)
    c4 = next(
        e for e in ir.events
        if "CONSECUTIVE_SAME_HITTER" in e.audit.rule_conflict_flags
        and "SHUTTLE_UNKNOWN_AT_HIT" not in e.audit.rule_conflict_flags
        and "CAMERA_CUT_MID_RALLY" not in e.audit.rule_conflict_flags
        and e.timing.hit_frame not in {c1.timing.hit_frame, c2.timing.hit_frame, c3.timing.hit_frame}
    )

    cases = [
        ("case1_shuttle_dropout_abstain", "Case 1: High-Speed Shuttle Dropout -> ABSTAIN & Pattern Suppressed", c1),
        ("case2_anchor_uncertainty", "Case 2: Jump/Occlusion Anchor Uncertainty -> Excluded From Spatial Metrics", c2),
        ("case3_camera_cut_mid_rally", "Case 3: Mid-Rally Broadcast Camera Cut -> INCOMPLETE_RALLY", c3),
        ("case4_consecutive_same_hitter", "Case 4: Missed Touch / Net Scramble -> Non-Destructive Conflict Flag", c4),
    ]

    frames = _decode_frames(VIDEO_PATH, [ev.timing.hit_frame for _, _, ev in cases])
    s1_idx = json.loads((CACHE_DIR / "stage1_index.json").read_text(encoding="utf-8"))

    manifest_out = []
    for slug, title, ev in cases:
        hf = ev.timing.hit_frame
        img = frames[hf].copy()
        img = cal.draw_singles_overlay(img, draw_doubles_ref=False)

        # Draw players from Stage 1 cache
        seg = next(s for s in s1_idx["segments"] if s["start_frame"] <= hf <= s["end_frame"])
        npz = np.load(CACHE_DIR / seg["npz_file"])
        li = int(np.searchsorted(npz["frame_ids"], hf))
        for p_key, b_key, u_key, col, lbl in (
            ("top_present", "top_bbox", "top_uncertain", (255, 140, 60), seg["top_player_id"]),
            ("bot_present", "bot_bbox", "bot_uncertain", (80, 255, 120), seg["bottom_player_id"]),
        ):
            if bool(npz[p_key][li]) and not np.isnan(npz[b_key][li, 0]):
                x1, y1, x2, y2 = [int(v) for v in npz[b_key][li]]
                unc = bool(npz[u_key][li])
                box_col = (0, 165, 255) if unc else col
                cv2.rectangle(img, (x1, y1), (x2, y2), box_col, 2)
                cv2.putText(img, f"{lbl}{'[UNC]' if unc else ''}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 2, cv2.LINE_AA)

        # Top & bottom audit banners
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 44), (16, 20, 28), -1)
        cv2.putText(img, f"{title}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 220, 255), 2, cv2.LINE_AA)

        fl_txt = ",".join(ev.audit.rule_conflict_flags) if ev.audit.rule_conflict_flags else "ANCHOR_UNCERTAIN_ONLY"
        bot_txt = (
            f"R{ev.rally_id} S{ev.stroke_index} f={hf} (t={ev.timing.timestamp_sec:.2f}s) | "
            f"status={ev.inferred.inference_status} route={ev.inferred.modality_route} | "
            f"shuttle={ev.observed.shuttle_state_at_hit} (obs={ev.observed.shuttle_observed_ratio_window:.2f}) | "
            f"flags=[{fl_txt}]"
        )
        cv2.rectangle(img, (0, h - 38), (w, h), (18, 12, 16), -1)
        cv2.putText(img, bot_txt, (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 180, 255), 1, cv2.LINE_AA)

        out_png = ASSETS_DIR / f"{slug}.png"
        cv2.imwrite(str(out_png), img)

        # Check matching PATTERN_SUPPRESSED entry
        sup = next((p for p in pats if p["rally_id"] == ev.rally_id and ev.stroke_index in p["stroke_indices"] and p["code"] == "PATTERN_SUPPRESSED"), None)

        manifest_out.append(
            {
                "slug": slug,
                "title": title,
                "image": str(out_png),
                "rally_id": ev.rally_id,
                "rally_status": ev.rally_status,
                "stroke_index": ev.stroke_index,
                "hit_frame": hf,
                "timestamp_sec": ev.timing.timestamp_sec,
                "hitter_player_id": ev.observed.hitter_player_id,
                "shuttle_state_at_hit": ev.observed.shuttle_state_at_hit,
                "shuttle_observed_ratio_window": ev.observed.shuttle_observed_ratio_window,
                "anchor_uncertainty_flag": ev.observed.anchor_uncertainty_flag,
                "inference_status": ev.inferred.inference_status,
                "modality_route": ev.inferred.modality_route,
                "canonical_action": ev.inferred.canonical_action,
                "action_confidence": ev.inferred.action_confidence,
                "rule_conflict_flags": ev.audit.rule_conflict_flags,
                "requires_human_review": ev.audit.requires_human_review,
                "pattern_suppressed": sup["commentary"] if sup else None,
            }
        )

    # Also collect overall Match #28 audit flag statistics
    flag_counts: dict[str, int] = {}
    for e in ir.events:
        for fl in e.audit.rule_conflict_flags:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
    summary = {
        "total_events": len(ir.events),
        "anchor_uncertain_events": sum(1 for e in ir.events if e.observed.anchor_uncertainty_flag),
        "abstained_events": sum(1 for e in ir.events if e.inferred.inference_status != "ACCEPTED"),
        "incomplete_rally_events": sum(1 for e in ir.events if e.rally_status != "COMPLETE"),
        "human_review_events": sum(1 for e in ir.events if e.audit.requires_human_review),
        "conflict_flag_counts": flag_counts,
        "cases": manifest_out,
    }
    (ASSETS_DIR / "failure_cases_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
