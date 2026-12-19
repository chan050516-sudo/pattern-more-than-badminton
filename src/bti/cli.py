"""CLI entrypoint for Badminton Tactical Intelligence (BTI)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bti.io.video_reader import inspect_video
from bti.schemas import SegmentsManifest, TacticalIRDocument


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bti",
        description="Badminton Tactical Intelligence (v3.1) CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("video-info", help="Inspect container PTS and stream metadata")
    p_info.add_argument("video", type=Path)

    p_val_ir = sub.add_parser("validate-ir", help="Validate a match_tactical_ir.json file against v3.1 schema")
    p_val_ir.add_argument("path", type=Path)

    p_val_seg = sub.add_parser("validate-segments", help="Validate a segments.json file against v3.1 schema")
    p_val_seg.add_argument("path", type=Path)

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
