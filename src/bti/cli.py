"""CLI entrypoint for Badminton Tactical Intelligence (BTI v3.1.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bti.io.video_reader import inspect_video
from bti.schemas import PlayerInfo, SegmentsManifest, TacticalIRDocument
from bti.stage0_shot_gate import Stage0Config, run_stage0_gate
from bti.stage1_perception.court import CourtCalibration
from bti.stage1_perception.pipeline import Stage1Config, run_stage1_perception
from bti.stage2_events import HitDetectorConfig, compile_match_tactical_ir
from bti.stage25_scoreboard import enrich_ir_with_scoreboard, load_roi_config
from bti.stage3_classifier.inference import classify_tactical_ir_with_stage3
from bti.stage4_tactics import (
    TacticalFilterConfig,
    export_tactical_report,
    generate_verified_tactical_brief,
)
from bti.viz import (
    export_viewer_bundle,
    render_match_debug_highlights,
    sync_viewer_bundle_with_ir,
)


def _parse_corners(raw: str) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 8:
        raise ValueError("Expected 8 comma-separated numbers: tl_x,tl_y,tr_x,tr_y,bl_x,bl_y,br_x,br_y")
    return (
        (parts[0], parts[1]),
        (parts[2], parts[3]),
        (parts[4], parts[5]),
        (parts[6], parts[7]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bti",
        description="Badminton Tactical Intelligence (v3.1.1) Broadcast-to-Tactical-IR Compiler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("video-info", help="Inspect container PTS and stream metadata")
    p_info.add_argument("video", type=Path)

    p_val_ir = sub.add_parser("validate-ir", help="Validate match_tactical_ir.json against v3.1.1 schema")
    p_val_ir.add_argument("path", type=Path)

    p_val_seg = sub.add_parser("validate-segments", help="Validate segments.json against v3.1 schema")
    p_val_seg.add_argument("path", type=Path)

    p_comp = sub.add_parser("compile", help="Compile a raw BWF singles video through Stage 0 -> 1 -> 2 -> Debug Video")
    p_comp.add_argument("video", type=Path, help="Raw unedited BWF singles MP4/MKV")
    p_comp.add_argument("--match-id", type=str, required=True)
    p_comp.add_argument("--out-dir", type=Path, required=True)
    p_comp.add_argument("--corners", type=str, required=True, help="tl_x,tl_y,tr_x,tr_y,bl_x,bl_y,br_x,br_y")
    p_comp.add_argument("--corners-type", choices=["singles", "doubles"], default="doubles")
    p_comp.add_argument("--p1-name", type=str, default="Player_1")
    p_comp.add_argument("--p1-hand", choices=["R", "L", "UNKNOWN"], default="UNKNOWN")
    p_comp.add_argument("--p2-name", type=str, default="Player_2")
    p_comp.add_argument("--p2-hand", choices=["R", "L", "UNKNOWN"], default="UNKNOWN")
    p_comp.add_argument("--yolo-weights", type=Path, default=Path("weights/yolov8m-pose.pt"))
    p_comp.add_argument("--tracknet-weights", type=Path, default=Path("weights/tracknetv3/ckpts/TrackNet_best.pt"))
    p_comp.add_argument("--tracknet-repo", type=Path, default=Path("third_party/TrackNetV3"))
    p_comp.add_argument("--tracknet-step", type=int, default=8)
    p_comp.add_argument("--stage3-weights-dir", type=Path, default=None, help="Optional weights/stage3 dir to run Stage 3 + Reliability Routing")
    p_comp.add_argument("--skip-tactics", action="store_true", help="Skip Stage 4 tactical reports & pattern extraction")
    p_comp.add_argument("--export-viewer", action="store_true", help="Also export compact sharded viewer_bundle/ for React+Canvas player")
    p_comp.add_argument("--skip-debug-video", action="store_true")

    p_ana = sub.add_parser("analyze", help="Run Stage 4 tactical analytics, transition matrices & deterministic patterns on an IR JSON")
    p_ana.add_argument("ir_path", type=Path, help="Path to match_tactical_ir.json")
    p_ana.add_argument("--out-dir", type=Path, required=True, help="Output directory for CSV/JSON/PNG tactical reports")
    p_ana.add_argument("--include-flagged", action="store_true", help="Include human-review/incomplete/abstain events (default filters them out)")

    p_exp = sub.add_parser("export-viewer", help="Export compact sharded viewer_bundle/ for React+Canvas player")
    p_exp.add_argument("ir_path", type=Path)
    p_exp.add_argument("--stage1-cache", type=Path, required=True)
    p_exp.add_argument("--corners", type=str, required=True, help="tl_x,tl_y,tr_x,tr_y,bl_x,bl_y,br_x,br_y")
    p_exp.add_argument("--corners-type", choices=["singles", "doubles"], default="doubles")
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--segments", type=Path, default=None)
    p_exp.add_argument("--video-filename", type=str, default=None)
    p_exp.add_argument("--bundles-index", type=Path, default=None, help="Optional bundles/index.json to register this match")
    p_exp.add_argument("--bundle-id", type=str, default=None)
    p_exp.add_argument("--bundle-label", type=str, default=None)

    p_score = sub.add_parser(
        "enrich-score",
        help="Run Stage 2.5 non-destructive broadcast scoreboard OCR + BWF 21-point FSM on an IR JSON",
    )
    p_score.add_argument("--ir", type=Path, required=True, help="Input match_tactical_ir.json")
    p_score.add_argument("--video", type=Path, required=True, help="Raw broadcast MP4/MKV")
    p_score.add_argument("--roi-config", type=Path, default=None, help="Optional JSON/YAML normalized ROI config")
    p_score.add_argument("--row0-player", choices=["P1", "P2"], default=None, help="Optional manual override for top scoreboard row")
    p_score.add_argument("--out-ir", type=Path, default=None, help="Output IR path (defaults to overwriting --ir)")
    p_score.add_argument("--report-dir", type=Path, default=None, help="Optional Stage 4 tactical_report/ dir to refresh")
    p_score.add_argument("--bundle-dir", type=Path, default=None, help="Optional viewer_bundle/ dir to sync enriched IR")

    p_brief = sub.add_parser(
        "generate-brief",
        help="Run Stage 4b constrained Vertex AI tactical brief compiler + deterministic citation verifier",
    )
    p_brief.add_argument("--report-dir", type=Path, required=True, help="Stage 4a tactical_report/ directory")
    p_brief.add_argument("--ir", type=Path, required=True, help="Match match_tactical_ir.json path")
    p_brief.add_argument("--model", type=str, default="gemini-3.8-flash", help="Vertex AI Gemini model name")
    p_brief.add_argument("--location", type=str, default=None, help="Optional Vertex AI location override (default from .env or asia-southeast1)")
    p_brief.add_argument("--timeout-sec", type=int, default=120, help="Total streaming timeout in seconds (default 120)")
    p_brief.add_argument("--ttft-timeout-sec", type=int, default=15, help="First-chunk / per-chunk read timeout in seconds (default 15)")
    p_brief.add_argument("--max-tries", type=int, default=3, help="Max transient transport retries per request (default 3)")
    p_brief.add_argument(
        "--thinking-level",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
        default="MEDIUM",
        help="Vertex AI Gemini thinking_level (default MEDIUM)",
    )
    p_brief.add_argument("--bundle-dir", type=Path, default=None, help="Optional viewer_bundle/ dir to copy tactical_brief.json")
    p_brief.add_argument("--dry-run", action="store_true", help="Compile and inspect <12 KB prompt payload without calling Vertex AI")

    args = parser.parse_args(argv)

    if args.command == "video-info":
        meta = inspect_video(args.video)
        print(json.dumps(meta.__dict__, indent=2))
        return 0
    if args.command == "validate-ir":
        data = json.loads(args.path.read_text(encoding="utf-8"))
        doc = TacticalIRDocument.model_validate(data)
        print(f"OK: valid Tactical IR v{doc.pipeline_metadata.schema_version} ({len(doc.events)} events)")
        return 0
    if args.command == "validate-segments":
        data = json.loads(args.path.read_text(encoding="utf-8"))
        doc = SegmentsManifest.model_validate(data)
        print(f"OK: valid SegmentsManifest v{doc.schema_version} ({len(doc.segments)} segments)")
        return 0
    if args.command == "compile":
        out_dir: Path = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        corners = _parse_corners(args.corners)
        if args.corners_type == "doubles":
            cal = CourtCalibration.from_doubles_corners(*corners, version=f"{args.match_id}_singles_from_doubles_v1")
        else:
            cal = CourtCalibration.from_singles_corners(*corners, version=f"{args.match_id}_singles_v1")

        # Stage 0 (reuse cached segments.json if present)
        seg_path = out_dir / "segments.json"
        if seg_path.exists():
            manifest = SegmentsManifest.model_validate_json(seg_path.read_text(encoding="utf-8"))
            print(f"[CLI] Loaded existing Stage 0 manifest: {seg_path}", flush=True)
        else:
            manifest, s0_stats = run_stage0_gate(args.video, match_id=args.match_id, config=Stage0Config())
            seg_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            print(f"[CLI] Stage 0 complete: {json.dumps(s0_stats)}", flush=True)

        # Stage 1 (resumable cache)
        s1_cfg = Stage1Config(
            yolo_weights=args.yolo_weights,
            tracknet_weights=args.tracknet_weights,
            tracknet_repo=args.tracknet_repo,
            tracknet_sliding_step=args.tracknet_step,
        )
        s1_cache = out_dir / "stage1_cache"
        run_stage1_perception(args.video, manifest, cal, s1_cfg, cache_dir=s1_cache)

        # Stage 2
        players = {
            "P1": PlayerInfo(name=args.p1_name, handedness=args.p1_hand),
            "P2": PlayerInfo(name=args.p2_name, handedness=args.p2_hand),
        }
        ir_doc, s2_stats = compile_match_tactical_ir(
            match_id=args.match_id,
            stage1_cache_dir=s1_cache,
            players=players,
            hit_config=HitDetectorConfig(),
        )
        if args.stage3_weights_dir is not None and (args.stage3_weights_dir / "dual_stream_best.pt").exists():
            ir_doc, s3_stats = classify_tactical_ir_with_stage3(
                ir_doc=ir_doc,
                stage1_cache_dir=s1_cache,
                stage3_weights_dir=args.stage3_weights_dir,
            )
            print(f"[CLI] Stage 3 complete: {json.dumps(s3_stats)}", flush=True)
        ir_path = out_dir / "match_tactical_ir.json"
        ir_path.write_text(ir_doc.model_dump_json(indent=2), encoding="utf-8")
        TacticalIRDocument.model_validate_json(ir_path.read_text(encoding="utf-8"))
        print(f"[CLI] Stage 2 complete: {json.dumps(s2_stats)}", flush=True)

        if not args.skip_tactics:
            t4_res = export_tactical_report(ir_doc, out_dir=out_dir / "tactical_report")
            print(f"[CLI] Stage 4 complete: {json.dumps(t4_res)}", flush=True)

        if args.export_viewer:
            v_res = export_viewer_bundle(
                ir_doc=ir_doc,
                stage1_cache_dir=s1_cache,
                calibration=cal,
                out_dir=out_dir / "viewer_bundle",
                segments_manifest=manifest,
                video_filename=args.video.name,
            )
            print(f"[CLI] Viewer bundle exported: {json.dumps(v_res)}", flush=True)

        if not args.skip_debug_video:
            viz_res = render_match_debug_highlights(
                video_path=args.video,
                stage1_cache_dir=s1_cache,
                ir_doc=ir_doc,
                calibration=cal,
                out_mp4=out_dir / "annotated_debug.mp4",
                keyframe_grid_path=out_dir / "annotated_debug_keyframes.png",
            )
            print(f"[CLI] Debug video rendered: {json.dumps(viz_res)}", flush=True)
        return 0
    if args.command == "analyze":
        ir_doc = TacticalIRDocument.model_validate_json(args.ir_path.read_text(encoding="utf-8"))
        f_cfg = TacticalFilterConfig(
            exclude_human_review=not args.include_flagged,
            exclude_incomplete_rallies=not args.include_flagged,
            exclude_abstained=not args.include_flagged,
        )
        res = export_tactical_report(ir_doc, out_dir=args.out_dir, config=f_cfg)
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.command == "export-viewer":
        ir_doc = TacticalIRDocument.model_validate_json(args.ir_path.read_text(encoding="utf-8"))
        corners = _parse_corners(args.corners)
        if args.corners_type == "doubles":
            cal = CourtCalibration.from_doubles_corners(*corners, version=f"{ir_doc.pipeline_metadata.match_id}_viewer_v1")
        else:
            cal = CourtCalibration.from_singles_corners(*corners, version=f"{ir_doc.pipeline_metadata.match_id}_viewer_v1")
        seg_m = (
            SegmentsManifest.model_validate_json(args.segments.read_text(encoding="utf-8"))
            if args.segments is not None and args.segments.exists()
            else None
        )
        res = export_viewer_bundle(
            ir_doc=ir_doc,
            stage1_cache_dir=args.stage1_cache,
            calibration=cal,
            out_dir=args.out_dir,
            segments_manifest=seg_m,
            video_filename=args.video_filename,
            bundles_index_path=args.bundles_index,
            bundle_id=args.bundle_id,
            bundle_label=args.bundle_label,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.command == "enrich-score":
        ir_doc = TacticalIRDocument.model_validate_json(args.ir.read_text(encoding="utf-8"))
        roi_cfg = load_roi_config(args.roi_config)
        enriched_ir, audit = enrich_ir_with_scoreboard(
            ir_doc=ir_doc,
            video_path=args.video,
            roi_config=roi_cfg,
            row0_override=args.row0_player,
        )
        out_ir = args.out_ir or args.ir
        out_ir.parent.mkdir(parents=True, exist_ok=True)
        out_ir.write_text(enriched_ir.model_dump_json(indent=2), encoding="utf-8")
        TacticalIRDocument.model_validate_json(out_ir.read_text(encoding="utf-8"))
        if args.report_dir is not None:
            export_tactical_report(enriched_ir, out_dir=args.report_dir)
        if args.bundle_dir is not None and args.bundle_dir.exists():
            sync_viewer_bundle_with_ir(args.bundle_dir, enriched_ir)
        print(json.dumps(audit, indent=2), flush=True)
        return 0
    if args.command == "generate-brief":
        summary_path = args.report_dir / "tactical_summary.json"
        patterns_path = args.report_dir / "tactical_patterns.json"
        if not summary_path.exists() or not patterns_path.exists():
            raise FileNotFoundError(
                f"Expected tactical_summary.json and tactical_patterns.json in {args.report_dir}"
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        patterns_doc = json.loads(patterns_path.read_text(encoding="utf-8"))
        ir_doc = TacticalIRDocument.model_validate_json(args.ir.read_text(encoding="utf-8"))

        brief_doc, meta = generate_verified_tactical_brief(
            summary=summary,
            patterns_doc=patterns_doc,
            ir_doc=ir_doc,
            model_name=args.model,
            location_override=args.location,
            timeout_sec=args.timeout_sec,
            ttft_timeout_sec=args.ttft_timeout_sec,
            max_tries=args.max_tries,
            thinking_level=args.thinking_level,
            dry_run=args.dry_run,
        )
        if args.dry_run or brief_doc is None:
            print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
            return 0

        out_brief = args.report_dir / "tactical_brief.json"
        out_brief.write_text(brief_doc.model_dump_json(indent=2), encoding="utf-8")
        if args.bundle_dir is not None:
            args.bundle_dir.mkdir(parents=True, exist_ok=True)
            (args.bundle_dir / "tactical_brief.json").write_text(
                brief_doc.model_dump_json(indent=2), encoding="utf-8"
            )
        print(
            json.dumps(
                {
                    "out_brief": str(out_brief),
                    "bundle_synced": str(args.bundle_dir / "tactical_brief.json") if args.bundle_dir else None,
                    "match_id": brief_doc.match_id,
                    "reliability_tier": brief_doc.audit_disclosure.reliability_tier,
                    "n_findings": len(brief_doc.key_findings),
                    "n_resolved_citations": len(brief_doc.resolved_citations),
                    "verification_meta": brief_doc.verification_meta.model_dump(),
                    "payload_bytes": meta["payload_bytes"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
