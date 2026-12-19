"""Phase 3 External & Cross-Match Verification Cache Builder (Stage 0 + Stage 1).

Builds full uncropped Stage 0 segments.json + Stage 1 perception caches for:
  - Match #25: Held-out Test WS (Carolina Marin [L] vs Supanida Katethong [L], Thailand Open 2021, 30fps)
  - Match #10: External Cross-Venue MS (Chou Tien Chen [R] vs Ng Ka Long [R], Sudirman Cup 2019, 25fps)
Neither match was ever used in Stage 2 ablation or Stage 3 training/validation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from bti.schemas import SegmentsManifest
from bti.stage0_shot_gate import Stage0Config, evaluate_stage0_against_shuttleset, run_stage0_gate
from bti.stage1_perception.court import CourtCalibration
from bti.stage1_perception.pipeline import Stage1Config, run_stage1_perception

REPO = Path(__file__).resolve().parents[1]
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
OUT_ROOT = REPO / "outputs/phase3_external"

EXTERNAL_MATCHES = [
    {
        "match_id": "match25_marin_katethong_thailand_open_2021_qf",
        "short_id": "match25",
        "video_path": REPO / "data/raw/match25.mp4",
        "gt_folder": "Carolina_Marin_Supanida_Katethong_YONEX_Thailand_Open_2021_QuarterFinals",
        "has_pts_aligned_gt": True,
        "doubles_corners": (
            (410.4, 303.4),
            (862.8, 305.6),
            (296.0, 656.6),
            (989.6, 658.0),
        ),
        "p1": {"name": "Carolina Marin", "handedness": "L"},
        "p2": {"name": "Supanida Katethong", "handedness": "L"},
    },
    {
        "match_id": "match10_chou_ng_sudirman_cup_2019_gs",
        "short_id": "match10",
        "video_path": REPO / "data/raw/match10.mp4",
        "gt_folder": "CHOU_Tien_Chen_NG_Ka_Long_Angus_Sudirman_Cup_2019_Group_Stage",
        "has_pts_aligned_gt": False,  # 25fps external cross-venue broadcast (unaligned to 30fps CSV)
        "doubles_corners": (
            (356.0, 332.2),
            (928.2, 333.2),
            (162.2, 673.4),
            (1110.4, 673.6),
        ),
        "p1": {"name": "Chou Tien Chen", "handedness": "R"},
        "p2": {"name": "Ng Ka Long Angus", "handedness": "R"},
    },
]


def main() -> int:
    for cfg in EXTERNAL_MATCHES:
        out_dir = OUT_ROOT / cfg["short_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        vpath: Path = cfg["video_path"]
        seg_path = out_dir / "segments.json"

        if seg_path.exists():
            manifest = SegmentsManifest.model_validate_json(seg_path.read_text(encoding="utf-8"))
            print(f"[{cfg['short_id']}] Loaded cached Stage 0 manifest ({len(manifest.segments)} shots)", flush=True)
        else:
            t0 = time.perf_counter()
            print(f"[{cfg['short_id']}] Running full Stage 0 scan on {vpath.name} ...", flush=True)
            manifest, s0_stats = run_stage0_gate(
                vpath,
                match_id=cfg["match_id"],
                config=Stage0Config(),
                scan_cache_path=out_dir / "stage0_scan_cache.npz",
            )
            seg_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            s0_payload: dict = {"elapsed_sec": round(time.perf_counter() - t0, 2), "stats": s0_stats}
            if cfg["has_pts_aligned_gt"]:
                set_csvs = sorted((SET_DIR / cfg["gt_folder"]).glob("set*.csv"))
                s0_eval = evaluate_stage0_against_shuttleset(manifest, set_csvs)
                s0_payload["eval"] = s0_eval
                print(
                    f"  Stage 0 done: clean_ret={s0_eval['stroke_frame_retention_clean']:.4f}, "
                    f"false_excl={s0_eval['false_exclusion_rate_clean']:.4f}, "
                    f"compute_red={s0_eval['compute_reduction']:.4f}, kept={s0_eval['kept_frames']}",
                    flush=True,
                )
            else:
                print(
                    f"  Stage 0 done (external 25fps): kept_segs={s0_stats['kept_segments']}, "
                    f"kept_frames={s0_stats['kept_frames']}/{s0_stats['total_frames']} "
                    f"(compute_red={s0_stats['compute_reduction']:.4f}), replays={s0_stats['replay_segments']}",
                    flush=True,
                )
            (out_dir / "stage0_report.json").write_text(json.dumps(s0_payload, indent=2), encoding="utf-8")

        cal = CourtCalibration.from_doubles_corners(
            *cfg["doubles_corners"],
            version=f"{cfg['short_id']}_singles_from_doubles_v1",
        )
        s1_cfg = Stage1Config(
            yolo_weights=REPO / "weights/yolov8m-pose.pt",
            tracknet_weights=REPO / "weights/tracknetv3/ckpts/TrackNet_best.pt",
            tracknet_repo=REPO / "third_party/TrackNetV3",
            yolo_batch_size=12,
            tracknet_batch_size=4,
            tracknet_sliding_step=8,
            tracknet_use_fp16=True,
        )
        print(f"[{cfg['short_id']}] Running Stage 1 perception cache ...", flush=True)
        s1_idx = run_stage1_perception(vpath, manifest, cal, s1_cfg, cache_dir=out_dir / "stage1_cache")
        print(
            f"[{cfg['short_id']}] Stage 1 cached: {s1_idx['n_segments']} segs, {s1_idx['total_cached_frames']} frames, "
            f"drift={s1_idx['drift_flagged_segments']}, reid_ambig={s1_idx['reid_ambiguous_segments']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
