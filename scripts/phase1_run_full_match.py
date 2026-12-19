"""Phase 1 Steps 3–6: Run Stage 1 full-match perception, Stage 2 hit detection & v3.1.1 IR,
evaluate against ShuttleSet Set 1 + Set 2, and render auditable debug highlights.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from bti.schemas import PlayerInfo, SegmentsManifest, TacticalIRDocument
from bti.stage1_perception.court import CourtCalibration
from bti.stage1_perception.pipeline import Stage1Config, run_stage1_perception
from bti.stage2_events import HitDetectorConfig, compile_match_tactical_ir
from bti.stage2_events.eval_hits import evaluate_hits_against_shuttleset
from bti.viz import render_match_debug_highlights

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = REPO_ROOT / "data/raw/match28_axelsen_ng_thailand_open_2021_finals.mp4"
SET1_CSV = (
    REPO_ROOT
    / "third_party/CoachAI-Projects/ShuttleSet/set/"
    "Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals/set1.csv"
)
SET2_CSV = (
    REPO_ROOT
    / "third_party/CoachAI-Projects/ShuttleSet/set/"
    "Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals/set2.csv"
)
OUT_DIR = REPO_ROOT / "outputs/phase1_match28"

MATCH28_DOUBLES_CORNERS = (
    (412.2, 302.6),
    (863.8, 300.8),
    (289.4, 660.4),
    (989.0, 658.6),
)


def main() -> int:
    seg_path = OUT_DIR / "segments.json"
    manifest = SegmentsManifest.model_validate_json(seg_path.read_text(encoding="utf-8"))
    calibration = CourtCalibration.from_doubles_corners(
        *MATCH28_DOUBLES_CORNERS,
        version="match28_singles_from_doubles_4pt_v1",
    )

    s1_cfg = Stage1Config(
        yolo_weights=REPO_ROOT / "weights/yolov8m-pose.pt",
        tracknet_weights=REPO_ROOT / "weights/tracknetv3/ckpts/TrackNet_best.pt",
        tracknet_repo=REPO_ROOT / "third_party/TrackNetV3",
        yolo_batch_size=8,
        tracknet_batch_size=4,
        tracknet_sliding_step=8,
        tracknet_use_fp16=True,
        drift_alignment_min=0.50,
        initial_top_player_id="P1",  # Set 1 top = Viktor Axelsen (A)
        initial_bottom_player_id="P2",  # Set 1 bottom = Ng Ka Long Angus (B)
    )
    cache_dir = OUT_DIR / "stage1_cache"

    print("=== [Phase 1] Running Stage 1 Perception (resumable cache) ===", flush=True)
    s1_index = run_stage1_perception(
        video_path=VIDEO_PATH,
        manifest=manifest,
        calibration=calibration,
        config=s1_cfg,
        cache_dir=cache_dir,
    )
    print(
        f"Stage 1 done: {s1_index['n_segments']} segments, {s1_index['total_cached_frames']} frames, "
        f"drift_flagged={s1_index['drift_flagged_segments']}, reid_ambiguous={s1_index['reid_ambiguous_segments']}",
        flush=True,
    )

    print("\n=== [Phase 1] Running Stage 2 Hit Detection, Validator & v3.1.1 Compiler ===", flush=True)
    players = {
        "P1": PlayerInfo(name="Viktor Axelsen", handedness="R"),
        "P2": PlayerInfo(name="Ng Ka Long Angus", handedness="R"),
    }
    t2 = time.perf_counter()
    ir_doc, s2_stats = compile_match_tactical_ir(
        match_id="match28_axelsen_ng_thailand_open_2021_finals",
        stage1_cache_dir=cache_dir,
        players=players,
        hit_config=HitDetectorConfig(),
        game_split_frame=47500,  # clean inter-set break between Set 1 (<=46084) and Set 2 (>=49647)
    )
    ir_path = OUT_DIR / "match_tactical_ir.json"
    ir_path.write_text(ir_doc.model_dump_json(indent=2), encoding="utf-8")
    # Strict Pydantic v2 round-trip check
    TacticalIRDocument.model_validate_json(ir_path.read_text(encoding="utf-8"))
    print(f"Stage 2 compiled in {time.perf_counter() - t2:.2f}s: {json.dumps(s2_stats, indent=2)}", flush=True)

    print("\n=== [Phase 1] Evaluating Stage 2 against ShuttleSet (Set 1 + Set 2) ===", flush=True)
    hit_eval = evaluate_hits_against_shuttleset(ir_doc, [SET1_CSV, SET2_CSV], tolerances_frames=(3, 5))
    eval_path = OUT_DIR / "stage2_eval_report.json"
    eval_path.write_text(
        json.dumps({"compile_stats": s2_stats, "hit_eval": hit_eval}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(hit_eval, indent=2), flush=True)

    print("\n=== [Phase 1] Rendering Auditable Debug Video ===", flush=True)
    viz_res = render_match_debug_highlights(
        video_path=VIDEO_PATH,
        stage1_cache_dir=cache_dir,
        ir_doc=ir_doc,
        calibration=calibration,
        out_mp4=OUT_DIR / "annotated_debug.mp4",
        max_rallies=6,
        keyframe_grid_path=OUT_DIR / "annotated_debug_keyframes.png",
    )
    print(json.dumps(viz_res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
