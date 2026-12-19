"""Run full Stage 2 -> Stage 3 -> Stage 4 -> Viewer Export -> Quantitative Evaluation
on Phase 3 external verification matches:
  - Match #25 (Held-out Test WS, 30fps, Left-handed Marin vs Katethong, PTS-aligned GT)
  - Match #10 (External Cross-Venue MS, Sudirman Cup 2019, 25fps, new camera/arena)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from bti.schemas import PlayerInfo, SegmentsManifest, TacticalIRDocument
from bti.stage1_perception.court import CourtCalibration
from bti.stage2_events import HitDetectorConfig, compile_match_tactical_ir
from bti.stage2_events.eval_hits import evaluate_hits_against_shuttleset
from bti.stage3_classifier.inference import classify_tactical_ir_with_stage3
from bti.stage4_tactics import compute_oracle_vs_e2e_transition_fidelity, export_tactical_report
from bti.viz import export_viewer_bundle, render_match_debug_highlights

REPO = Path(__file__).resolve().parents[1]
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
OUT_ROOT = REPO / "outputs/phase3_external"
WEIGHTS_DIR = REPO / "weights/stage3"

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
        "players": {
            "P1": PlayerInfo(name="Carolina Marin", handedness="L"),
            "P2": PlayerInfo(name="Supanida Katethong", handedness="L"),
        },
    },
    {
        "match_id": "match10_chou_ng_sudirman_cup_2019_gs",
        "short_id": "match10",
        "video_path": REPO / "data/raw/match10.mp4",
        "gt_folder": "CHOU_Tien_Chen_NG_Ka_Long_Angus_Sudirman_Cup_2019_Group_Stage",
        "has_pts_aligned_gt": False,
        "doubles_corners": (
            (356.0, 332.2),
            (928.2, 333.2),
            (162.2, 673.4),
            (1110.4, 673.6),
        ),
        "players": {
            "P1": PlayerInfo(name="Chou Tien Chen", handedness="R"),
            "P2": PlayerInfo(name="Ng Ka Long Angus", handedness="R"),
        },
    },
]


def main() -> int:
    summary_all: dict = {}
    for cfg in EXTERNAL_MATCHES:
        sid = cfg["short_id"]
        odir = OUT_ROOT / sid
        s1_cache = odir / "stage1_cache"
        if not (s1_cache / "stage1_index.json").exists():
            print(f"[{sid}] Missing Stage 1 cache at {s1_cache}; skipping.", flush=True)
            continue

        t0 = time.perf_counter()
        s0_rep = json.loads((odir / "stage0_report.json").read_text(encoding="utf-8"))
        s1_idx = json.loads((s1_cache / "stage1_index.json").read_text(encoding="utf-8"))
        manifest = SegmentsManifest.model_validate_json((odir / "segments.json").read_text(encoding="utf-8"))
        cal = CourtCalibration.from_doubles_corners(*cfg["doubles_corners"], version=f"{sid}_singles_v1")

        # Stage 2 (locked defaults)
        ir_s2, s2_stats = compile_match_tactical_ir(
            match_id=cfg["match_id"],
            stage1_cache_dir=s1_cache,
            players=cfg["players"],
            hit_config=HitDetectorConfig(),
        )
        # Stage 3 + Reliability Router (saved checkpoints, zero retraining)
        ir_full, s3_stats = classify_tactical_ir_with_stage3(
            ir_doc=ir_s2,
            stage1_cache_dir=s1_cache,
            stage3_weights_dir=WEIGHTS_DIR,
        )
        ir_path = odir / "match_tactical_ir.json"
        ir_path.write_text(ir_full.model_dump_json(indent=2), encoding="utf-8")
        TacticalIRDocument.model_validate_json(ir_path.read_text(encoding="utf-8"))

        # Stage 4 Tactical Reports & Patterns
        s4_res = export_tactical_report(ir_full, out_dir=odir / "tactical_report")

        # Compact Viewer Bundle
        v_res = export_viewer_bundle(
            ir_doc=ir_full,
            stage1_cache_dir=s1_cache,
            calibration=cal,
            out_dir=odir / "viewer_bundle",
            segments_manifest=manifest,
            video_filename=cfg["video_path"].name,
        )

        # Debug video (3 representative rallies for quick visual audit)
        dbg_res = render_match_debug_highlights(
            video_path=cfg["video_path"],
            stage1_cache_dir=s1_cache,
            ir_doc=ir_full,
            calibration=cal,
            out_mp4=odir / "annotated_debug.mp4",
            max_rallies=3,
            keyframe_grid_path=odir / "annotated_debug_keyframes.png",
        )

        entry_summary: dict = {
            "match_id": cfg["match_id"],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "stage0": s0_rep["stats"],
            "stage0_eval": s0_rep.get("eval"),
            "stage1": {
                "n_segments": s1_idx["n_segments"],
                "total_cached_frames": s1_idx["total_cached_frames"],
                "drift_flagged_segments": s1_idx["drift_flagged_segments"],
                "reid_ambiguous_segments": s1_idx["reid_ambiguous_segments"],
            },
            "stage2": s2_stats,
            "stage3": s3_stats,
            "stage4": s4_res,
            "viewer_bundle": v_res,
            "debug_video": dbg_res,
        }

        if cfg["has_pts_aligned_gt"]:
            set_csvs = sorted((SET_DIR / cfg["gt_folder"]).glob("set*.csv"))
            hit_eval = evaluate_hits_against_shuttleset(ir_full, set_csvs, tolerances_frames=(3, 5))
            trans_fid = compute_oracle_vs_e2e_transition_fidelity(set_csvs, ir_full)
            entry_summary["stage2_hit_eval"] = hit_eval
            entry_summary["stage4_transition_fidelity"] = trans_fid
            (odir / "tactical_report/oracle_vs_e2e_transition_fidelity.json").write_text(
                json.dumps(trans_fid, indent=2), encoding="utf-8"
            )

        summary_all[sid] = entry_summary
        print(
            f"[{sid}] DONE: events={s2_stats['total_events']}, rallies={s2_stats['total_rallies']}, "
            f"clean={s4_res['filter_audit']['clean_events']} ({s4_res['filter_audit']['clean_coverage']*100:.1f}%), "
            f"routes={s3_stats['route_counts']}, viewer_mb={v_res['tracks_total_mb']}",
            flush=True,
        )
        if "stage2_hit_eval" in entry_summary:
            t5 = entry_summary["stage2_hit_eval"]["tolerances"]["pm5f"]
            t3 = entry_summary["stage2_hit_eval"]["tolerances"]["pm3f"]
            tf = entry_summary["stage4_transition_fidelity"]
            print(
                f"  [{sid} GT Eval] ±3f F1={t3['f1_total']*100:.2f}% | ±5f P={t5['precision_total']*100:.2f}% R={t5['recall']*100:.2f}% F1={t5['f1_total']*100:.2f}% Side={t5['hitter_side_accuracy']*100:.2f}% | "
                f"TransRowL1: unfilt={tf['e2e_unfiltered']['weighted_row_l1']:.4f} -> clean={tf['e2e_clean_audited']['weighted_row_l1']:.4f}",
                flush=True,
            )

    (OUT_ROOT / "external_verification_summary.json").write_text(
        json.dumps(summary_all, indent=2), encoding="utf-8"
    )
    print(f"\nSaved external verification summary to {OUT_ROOT / 'external_verification_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
