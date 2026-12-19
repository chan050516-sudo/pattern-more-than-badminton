"""Leakage-free incremental Stage 2 ablation on full uncropped Stage 0 segments
of Val=[21] (WS) + Train=[37] (MS).

Strictly NEVER touches held-out Test Match #28!
Reports ±3f / ±5f P/R/F1, smash recall, serve recall, rally-ending recall,
Hitter Side Acc, CONSECUTIVE_SAME_HITTER, and FP breakdown (pre-serve / post-rally /
mid-rally double / shifted 6-10f).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bti.schemas.ontology import map_shuttleset_to_canonical
from bti.stage2_events.compiler import compile_match_tactical_ir
from bti.stage2_events.hit_detector import HitDetectorConfig

REPO = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO / "outputs/phase2_dataset/matches_manifest.json"
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"
ABLATION_ROOT = REPO / "outputs/stage2_ablation_val"
ABLATION_MATCH_IDS = [21, 37]


def _load_clean_gt_rows(set_csvs: list[Path]) -> tuple[list[dict], list[tuple[int, int]]]:
    """Load clean GT strokes and rally frame intervals [(min_f, max_f), ...]."""
    gt_rows: list[dict] = []
    rally_spans: list[tuple[int, int]] = []
    for set_idx, p in enumerate(set_csvs, start=1):
        df = pd.read_csv(p).dropna(subset=["frame_num"]).copy()
        # Full rally spans (including unknown strokes) for honest pre-serve / post-rally FP classification
        for _, rgrp in df.groupby("rally"):
            fs = rgrp["frame_num"].astype(int).tolist()
            if fs:
                rally_spans.append((min(fs), max(fs)))

        df_clean = df[df["type"] != "未知球種"].copy()
        # Determine last stroke of each rally in full df
        rally_max_f = df.groupby("rally")["frame_num"].max().to_dict()
        for _, row in df_clean.iterrows():
            py = float(row["player_location_y"]) if pd.notna(row["player_location_y"]) else None
            gt_side = ("player_bottom" if py >= 430.0 else "player_top") if py is not None else "UNKNOWN"
            fnum = int(float(row["frame_num"]))
            r_id = int(row["rally"])
            b_round = int(float(row["ball_round"]))
            canon = map_shuttleset_to_canonical(str(row["type"]))
            gt_rows.append(
                {
                    "set": set_idx,
                    "rally": r_id,
                    "ball_round": b_round,
                    "frame": fnum,
                    "gt_side": gt_side,
                    "raw_type": str(row["type"]),
                    "canonical": canon,
                    "is_serve": (canon == "serve") or (b_round == 1),
                    "is_smash": (canon == "smash"),
                    "is_ending": (fnum == int(float(rally_max_f[r_id]))),
                }
            )
    rally_spans.sort()
    return gt_rows, rally_spans


def _evaluate_match(ir_doc, gt_rows: list[dict], rally_spans: list[tuple[int, int]]) -> dict:
    """Compute ±3f and ±5f metrics plus smash/serve/ending recall and FP breakdown."""
    pred_events = ir_doc.events
    pred_frames = [e.timing.hit_frame for e in pred_events]
    gt_frames = [r["frame"] for r in gt_rows]

    out: dict = {
        "n_gt": len(gt_rows),
        "n_pred": len(pred_events),
        "consec_same_hitter": sum(
            1 for e in pred_events if "CONSECUTIVE_SAME_HITTER" in e.audit.rule_conflict_flags
        ),
        "review_events": sum(1 for e in pred_events if e.audit.requires_human_review),
        "games_detected": sorted({
            e.rally_context.game_number
            for e in pred_events
            if e.rally_context and e.rally_context.game_number is not None
        }),
    }

    for tol in (3, 5):
        pairs: list[tuple[int, int, int]] = []
        for gi, gf in enumerate(gt_frames):
            for pi, pf in enumerate(pred_frames):
                d = abs(pf - gf)
                if d <= tol:
                    pairs.append((d, gi, pi))
        pairs.sort(key=lambda x: x[0])

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        side_ok = 0
        side_tot = 0
        for d, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            gr = gt_rows[gi]
            ev = pred_events[pi]
            if gr["gt_side"] != "UNKNOWN" and ev.observed.hitter_candidate != "UNKNOWN":
                side_tot += 1
                if ev.observed.hitter_candidate == gr["gt_side"]:
                    side_ok += 1

        tp = len(matched_gt)
        fp = len(pred_events) - tp
        fn = len(gt_rows) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)

        m: dict = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "prec": round(prec, 4),
            "rec": round(rec, 4),
            "f1": round(f1, 4),
            "side_ok": side_ok,
            "side_tot": side_tot,
            "side_acc": round(side_ok / max(1, side_tot), 4),
        }

        if tol == 5:
            for key, flag in (("smash", "is_smash"), ("serve", "is_serve"), ("ending", "is_ending")):
                idxs = [gi for gi, r in enumerate(gt_rows) if r[flag]]
                hits = sum(1 for gi in idxs if gi in matched_gt)
                m[f"{key}_tp"] = hits
                m[f"{key}_tot"] = len(idxs)
                m[f"{key}_rec"] = round(hits / max(1, len(idxs)), 4)

            # FP breakdown
            fp_buckets = {"pre_serve": 0, "post_rally": 0, "shifted_6_10f": 0, "mid_rally_double": 0, "other": 0}
            for pi, pf in enumerate(pred_frames):
                if pi in matched_pred:
                    continue
                min_gt_d = min(abs(pf - gf) for gf in gt_frames) if gt_frames else 9999
                if 6 <= min_gt_d <= 10:
                    fp_buckets["shifted_6_10f"] += 1
                    continue
                # Check position relative to rally spans
                in_span = any(a <= pf <= b for a, b in rally_spans)
                if in_span:
                    fp_buckets["mid_rally_double"] += 1
                elif any(0 < (a - pf) <= 120 for a, _ in rally_spans):
                    fp_buckets["pre_serve"] += 1
                elif any(0 < (pf - b) <= 180 for _, b in rally_spans):
                    fp_buckets["post_rally"] += 1
                else:
                    fp_buckets["other"] += 1
            m["fp_breakdown"] = fp_buckets

        out[f"pm{tol}f"] = m
    return out


def _aggregate(per_match: dict[int, dict]) -> dict:
    """Micro-aggregate metrics across Val=[21] + Train=[37]."""
    agg: dict = {
        "n_gt": sum(v["n_gt"] for v in per_match.values()),
        "n_pred": sum(v["n_pred"] for v in per_match.values()),
        "consec_same_hitter": sum(v["consec_same_hitter"] for v in per_match.values()),
        "review_events": sum(v["review_events"] for v in per_match.values()),
    }
    for tol in (3, 5):
        k = f"pm{tol}f"
        tp = sum(v[k]["tp"] for v in per_match.values())
        fp = sum(v[k]["fp"] for v in per_match.values())
        fn = sum(v[k]["fn"] for v in per_match.values())
        s_ok = sum(v[k]["side_ok"] for v in per_match.values())
        s_tot = sum(v[k]["side_tot"] for v in per_match.values())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        m: dict = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "prec": round(prec, 4),
            "rec": round(rec, 4),
            "f1": round(f1, 4),
            "side_acc": round(s_ok / max(1, s_tot), 4),
        }
        if tol == 5:
            for key in ("smash", "serve", "ending"):
                ht = sum(v[k][f"{key}_tp"] for v in per_match.values())
                tt = sum(v[k][f"{key}_tot"] for v in per_match.values())
                m[f"{key}_tp"] = ht
                m[f"{key}_tot"] = tt
                m[f"{key}_rec"] = round(ht / max(1, tt), 4)
            fp_b: dict[str, int] = {}
            for v in per_match.values():
                for bk, bv in v[k]["fp_breakdown"].items():
                    fp_b[bk] = fp_b.get(bk, 0) + bv
            m["fp_breakdown"] = fp_b
        agg[k] = m
    return agg


def build_ablation_configs() -> list[tuple[str, HitDetectorConfig]]:
    base_v0 = HitDetectorConfig(
        shuttle_conf_thresh=0.40,
        max_px_per_frame=110.0,
        max_interp_gap=4,
        reject_two_frame_glitches=False,
        hit_score_thresh=0.48,
        min_hit_gap_frames=9,
        max_player_reach_px=145.0,
        min_outgoing_travel_px=32.0,
        use_local_max_nms=False,
        use_chord_velocity=False,
        use_gaussian_prox=False,
        use_tight_tiebreak=False,
        use_serve_onset=False,
        use_deadball_filter=False,
    )
    step1 = replace(base_v0, use_local_max_nms=True, use_chord_velocity=True)
    step2 = replace(step1, use_gaussian_prox=True)
    step3 = replace(step2, use_tight_tiebreak=True)
    step4 = replace(step3, use_serve_onset=True)
    step5 = replace(step4, use_deadball_filter=True)
    step6 = replace(step5, reject_two_frame_glitches=True)
    return [
        ("0_Base_v0", base_v0),
        ("1_+Bugfix1&2", step1),
        ("2_+Fix1_Gauss", step2),
        ("3_+Fix2_TieBrk", step3),
        ("4_+Fix3_Serve", step4),
        ("5_+Fix4_DeadBl", step5),
        ("6_+Opt_2fGlitch", step6),
    ]


def main() -> int:
    matches = {int(m["match_id"]): m for m in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
    match_ids = ABLATION_MATCH_IDS
    if len(sys.argv) >= 3 and sys.argv[1] == "--matches":
        match_ids = [int(x) for x in sys.argv[2].split(",")]
        assert 28 not in match_ids and 25 not in match_ids, "NEVER run ablation on held-out Test matches!"

    # Load GT for selected ablation matches
    gt_by_match: dict[int, tuple[list[dict], list[tuple[int, int]]]] = {}
    for mid in match_ids:
        entry = matches[mid]
        cdir = ABLATION_ROOT / f"match{mid:02d}" / "stage1_cache"
        if not (cdir / "stage1_index.json").exists():
            print(f"ERROR: Missing Stage 1 cache for Match #{mid:02d} at {cdir}", file=sys.stderr)
            return 2
        set_csvs = sorted((SET_DIR / entry["video_folder"]).glob("set*.csv"))
        gt_by_match[mid] = _load_clean_gt_rows(set_csvs)

    configs = build_ablation_configs()
    all_results: list[dict] = []

    hdr = (
        f"{'Step':<16} | {'±3f F1':>6} {'±5f P':>6} {'±5f R':>6} {'±5f F1':>6} | "
        f"{'SmashR':>6} {'ServeR':>6} {'EndR':>6} | {'SideA':>6} {'SameH':>5} {'FP':>4} | "
        f"FP(pre/post/dbl/shf)"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for name, cfg in configs:
        t0 = time.perf_counter()
        per_m: dict[int, dict] = {}
        for mid in match_ids:
            cdir = ABLATION_ROOT / f"match{mid:02d}" / "stage1_cache"
            doc, _ = compile_match_tactical_ir(
                match_id=f"match{mid:02d}",
                stage1_cache_dir=cdir,
                hit_config=cfg,
            )
            gt_rows, rally_spans = gt_by_match[mid]
            per_m[mid] = _evaluate_match(doc, gt_rows, rally_spans)

        agg = _aggregate(per_m)
        m3 = agg["pm3f"]
        m5 = agg["pm5f"]
        fb = m5["fp_breakdown"]
        print(
            f"{name:<16} | {m3['f1']*100:5.2f}% {m5['prec']*100:5.2f}% {m5['rec']*100:5.2f}% {m5['f1']*100:5.2f}% | "
            f"{m5['smash_rec']*100:5.2f}% {m5['serve_rec']*100:5.2f}% {m5['ending_rec']*100:5.2f}% | "
            f"{m5['side_acc']*100:5.2f}% {agg['consec_same_hitter']:5d} {m5['fp']:4d} | "
            f"{fb['pre_serve']}/{fb['post_rally']}/{fb['mid_rally_double']}/{fb['shifted_6_10f']}",
            flush=True,
        )
        all_results.append({
            "step": name,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "config": cfg.to_dict(),
            "combined": agg,
            "per_match": {str(k): v for k, v in per_m.items()},
        })

    out_path = ABLATION_ROOT / "ablation_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full ablation report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
