"""Stage 2 quantitative evaluation against ShuttleSet ground-truth stroke timestamps & sides."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from bti.schemas.tactical_ir import TacticalIRDocument


def evaluate_hits_against_shuttleset(
    ir_doc: TacticalIRDocument,
    set_csv_paths: Sequence[str | Path],
    tolerances_frames: tuple[int, ...] = (3, 5),
    exclude_unknown_gt: bool = True,
) -> dict:
    """Match predicted IR hit frames 1-to-1 (greedy nearest) against ShuttleSet GT strokes."""
    gt_rows: list[dict] = []
    for set_idx, p in enumerate(set_csv_paths, start=1):
        df = pd.read_csv(p).dropna(subset=["frame_num"]).copy()
        if exclude_unknown_gt:
            df = df[df["type"] != "未知球種"]
        for _, row in df.iterrows():
            py = float(row["player_location_y"]) if pd.notna(row["player_location_y"]) else None
            gt_side = ("player_bottom" if py >= 430.0 else "player_top") if py is not None else "UNKNOWN"
            gt_rows.append(
                {
                    "set": set_idx,
                    "rally": int(row["rally"]),
                    "ball_round": int(float(row["ball_round"])),
                    "frame": int(float(row["frame_num"])),
                    "player_ab": str(row["player"]),  # A = winner (Axelsen), B = loser (Ng Ka Long)
                    "gt_side": gt_side,
                    "type": str(row["type"]),
                }
            )

    pred_events = ir_doc.events
    pred_frames = [e.timing.hit_frame for e in pred_events]

    # Restrict pred evaluation window to active match span [first_gt - 60, last_gt + 60] as well as full-video
    gt_min_f = min(r["frame"] for r in gt_rows) - 60
    gt_max_f = max(r["frame"] for r in gt_rows) + 60

    results: dict = {
        "n_gt_strokes": len(gt_rows),
        "n_pred_events_total": len(pred_events),
        "n_pred_events_in_match_span": sum(1 for f in pred_frames if gt_min_f <= f <= gt_max_f),
        "tolerances": {},
    }

    for tol in tolerances_frames:
        # Build all candidate pairs within tolerance sorted by |delta|
        pairs: list[tuple[int, int, int]] = []
        for gi, gr in enumerate(gt_rows):
            gf = gr["frame"]
            for pi, pf in enumerate(pred_frames):
                d = abs(pf - gf)
                if d <= tol:
                    pairs.append((d, gi, pi))
        pairs.sort(key=lambda x: x[0])

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        deltas: list[int] = []
        side_correct = 0
        side_total = 0
        pid_correct = 0
        pid_total = 0
        # In Match #28, A = Viktor Axelsen (P1), B = Ng Ka Long (P2)
        ab_to_pid = {"A": "P1", "B": "P2"}

        for d, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            deltas.append(d)

            ev = pred_events[pi]
            gr = gt_rows[gi]
            if gr["gt_side"] != "UNKNOWN" and ev.observed.hitter_candidate != "UNKNOWN":
                side_total += 1
                if ev.observed.hitter_candidate == gr["gt_side"]:
                    side_correct += 1
            expected_pid = ab_to_pid.get(gr["player_ab"])
            if expected_pid and ev.observed.hitter_player_id != "UNKNOWN":
                pid_total += 1
                if ev.observed.hitter_player_id == expected_pid:
                    pid_correct += 1

        tp = len(matched_gt)
        fp_all = len(pred_events) - tp
        fp_span = sum(1 for pi, pf in enumerate(pred_frames) if (gt_min_f <= pf <= gt_max_f) and pi not in matched_pred)
        fn = len(gt_rows) - tp

        prec_all = tp / max(1, tp + fp_all)
        prec_span = tp / max(1, tp + fp_span)
        rec = tp / max(1, tp + fn)
        f1_all = 2 * prec_all * rec / max(1e-9, prec_all + rec)
        f1_span = 2 * prec_span * rec / max(1e-9, prec_span + rec)

        results["tolerances"][f"pm{tol}f"] = {
            "tp": tp,
            "fp_total": fp_all,
            "fp_in_match_span": fp_span,
            "fn": fn,
            "precision_total": round(prec_all, 4),
            "precision_in_match_span": round(prec_span, 4),
            "recall": round(rec, 4),
            "f1_total": round(f1_all, 4),
            "f1_in_match_span": round(f1_span, 4),
            "median_abs_frame_err": round(float(np.median(deltas)), 2) if deltas else None,
            "mean_abs_frame_err": round(float(np.mean(deltas)), 2) if deltas else None,
            "hitter_side_accuracy": round(side_correct / max(1, side_total), 4),
            "persistent_player_id_accuracy": round(pid_correct / max(1, pid_total), 4),
        }

    return results
