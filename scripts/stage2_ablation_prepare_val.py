"""Prepare full Stage 0 (non-destructive, uncropped) + Stage 1 caches on Val=[21] and Train=[37]
for leakage-free Stage 2 ablation (never touches Test Match #28!).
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
MANIFEST_PATH = REPO / "outputs/phase2_dataset/matches_manifest.json"
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
ABLATION_ROOT = REPO / "outputs/stage2_ablation_val"

# Strictly Val=[21] (WS) + Train=[37] (MS) — NEVER Test Match #28 or #25!
ABLATION_MATCH_IDS = [21, 37]


def main() -> int:
    matches = {int(m["match_id"]): m for m in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}

    for mid in ABLATION_MATCH_IDS:
        entry = matches[mid]
        out_dir = ABLATION_ROOT / f"match{mid:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        vpath = Path(entry["video_path"])
        folder = SET_DIR / entry["video_folder"]
        set_csvs = sorted(folder.glob("set*.csv"))

        # Stage 0 full broadcast scan (cached)
        seg_path = out_dir / "segments.json"
        if seg_path.exists():
            manifest = SegmentsManifest.model_validate_json(seg_path.read_text(encoding="utf-8"))
            print(f"[Match {mid:02d}] Loaded cached Stage 0 manifest ({len(manifest.segments)} shots)", flush=True)
        else:
            t0 = time.perf_counter()
            print(f"[Match {mid:02d}] Running full Stage 0 scan on {vpath.name} ...", flush=True)
            manifest, s0_stats = run_stage0_gate(
                vpath,
                match_id=f"match{mid:02d}_{entry['video_folder']}",
                config=Stage0Config(),
                scan_cache_path=out_dir / "stage0_scan_cache.npz",
            )
            seg_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            s0_eval = evaluate_stage0_against_shuttleset(manifest, set_csvs)
            (out_dir / "stage0_eval_report.json").write_text(
                json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 2), "stats": s0_stats, "eval": s0_eval}, indent=2),
                encoding="utf-8",
            )
            print(
                f"  Stage 0 done: clean_retention={s0_eval['stroke_frame_retention_clean']:.4f}, "
                f"false_excl={s0_eval['false_exclusion_rate_clean']:.4f}, "
                f"compute_red={s0_eval['compute_reduction']:.4f}, kept_frames={s0_eval['kept_frames']}",
                flush=True,
            )

        # Stage 1 full-segment perception cache (includes pre-serve & post-rally buffer frames!)
        dc = [tuple(pt) for pt in entry["doubles_corners"]]
        cal = CourtCalibration.from_doubles_corners(*dc, version=f"match{mid:02d}_singles_from_doubles_v1")
        s1_cfg = Stage1Config(
            yolo_weights=REPO / "weights/yolov8m-pose.pt",
            tracknet_weights=REPO / "weights/tracknetv3/ckpts/TrackNet_best.pt",
            tracknet_repo=REPO / "third_party/TrackNetV3",
            yolo_batch_size=12,
            tracknet_batch_size=4,
            tracknet_sliding_step=8,
            tracknet_use_fp16=True,
        )
        print(f"[Match {mid:02d}] Running Stage 1 cache on full Stage 0 kept segments ...", flush=True)
        s1_idx = run_stage1_perception(vpath, manifest, cal, s1_cfg, cache_dir=out_dir / "stage1_cache")
        print(
            f"[Match {mid:02d}] Stage 1 cached: {s1_idx['n_segments']} segs, {s1_idx['total_cached_frames']} frames, "
            f"drift={s1_idx['drift_flagged_segments']}, reid_ambig={s1_idx['reid_ambiguous_segments']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
