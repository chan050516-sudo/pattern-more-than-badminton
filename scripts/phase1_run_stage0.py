"""Phase 1 Step 1: Run Stage 0 Shot & Replay Gate on full Match #28 and evaluate against ShuttleSet."""

from __future__ import annotations

import json
import time
from pathlib import Path

from bti.schemas import SegmentsManifest
from bti.stage0_shot_gate import Stage0Config, evaluate_stage0_against_shuttleset, run_stage0_gate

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


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Running Stage 0 full scan on {VIDEO_PATH} ...", flush=True)
    manifest, stats = run_stage0_gate(
        VIDEO_PATH,
        match_id="match28_axelsen_ng_thailand_open_2021_finals",
        config=Stage0Config(),
        scan_cache_path=OUT_DIR / "stage0_scan_cache.npz",
    )
    elapsed = time.perf_counter() - t0
    print(f"Stage 0 scan finished in {elapsed:.1f}s ({manifest.total_frames / elapsed:.1f} FPS)", flush=True)

    seg_path = OUT_DIR / "segments.json"
    seg_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    # Strict Pydantic v2 round-trip check
    SegmentsManifest.model_validate_json(seg_path.read_text(encoding="utf-8"))

    eval_res = evaluate_stage0_against_shuttleset(manifest, [SET1_CSV, SET2_CSV])
    report = {
        "elapsed_sec": round(elapsed, 2),
        "stage0_stats": stats,
        "stage0_eval": eval_res,
    }
    report_path = OUT_DIR / "stage0_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Stage 0 Summary ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
