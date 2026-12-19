"""One-shot blind regression test on held-out Test Match #28 + Phase 2 Experiment E.

IMPORTANT: Run ONLY ONCE after locking the final HitDetectorConfig defaults from
Val=[21] + Train=[37] ablation! Never use Match #28 output to retune parameters.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from bti.schemas import PlayerInfo, TacticalIRDocument
from bti.schemas.ontology import map_shuttleset_to_canonical
from bti.stage2_events import HitDetectorConfig, compile_match_tactical_ir
from bti.stage2_events.eval_hits import evaluate_hits_against_shuttleset
from bti.stage3_classifier.inference import classify_tactical_ir_with_stage3
from bti.stage3_classifier.features import CANONICAL_TO_IDX, NUM_CANONICAL, RAW18_TO_IDX

REPO = Path(__file__).resolve().parents[1]
M28_DIR = REPO / "outputs/phase1_match28"
P2_DIR = REPO / "outputs/phase2_experiments"
WEIGHTS_DIR = REPO / "weights/stage3"
GT_DIR = (
    REPO
    / "third_party/CoachAI-Projects/ShuttleSet/set/"
    "Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals"
)
SET_CSVS = [GT_DIR / "set1.csv", GT_DIR / "set2.csv"]


def _class_recall_pm5f(ir_doc: TacticalIRDocument) -> dict:
    gt_rows = []
    for p in SET_CSVS:
        df = pd.read_csv(p).dropna(subset=["frame_num", "type"])
        rally_max_f = df.groupby("rally")["frame_num"].max().to_dict()
        df = df[df["type"] != "未知球種"]
        for _, r in df.iterrows():
            fnum = int(float(r["frame_num"]))
            rid = int(r["rally"])
            bround = int(float(r["ball_round"]))
            canon = map_shuttleset_to_canonical(str(r["type"]))
            gt_rows.append(
                {
                    "frame": fnum,
                    "canon": canon,
                    "is_smash": canon == "smash",
                    "is_serve": canon == "serve" or bround == 1,
                    "is_ending": fnum == int(float(rally_max_f[rid])),
                }
            )
    pred_frames = [e.timing.hit_frame for e in ir_doc.events]
    pairs = []
    for gi, gr in enumerate(gt_rows):
        for pi, pf in enumerate(pred_frames):
            d = abs(pf - gr["frame"])
            if d <= 5:
                pairs.append((d, gi, pi))
    pairs.sort(key=lambda x: x[0])
    m_gt, m_pr = set(), set()
    for _, gi, pi in pairs:
        if gi in m_gt or pi in m_pr:
            continue
        m_gt.add(gi)
        m_pr.add(pi)

    res = {}
    for k, flag in (("smash", "is_smash"), ("serve", "is_serve"), ("ending", "is_ending")):
        idxs = [gi for gi, r in enumerate(gt_rows) if r[flag]]
        tp = sum(1 for gi in idxs if gi in m_gt)
        res[f"{k}_tp"] = tp
        res[f"{k}_tot"] = len(idxs)
        res[f"{k}_rec"] = round(tp / max(1, len(idxs)), 4)
    return res


def _eval_experiment_e(upgraded_doc: TacticalIRDocument) -> dict:
    gt_rows = []
    for p in SET_CSVS:
        df = pd.read_csv(p).dropna(subset=["frame_num", "type"])
        df = df[df["type"].isin(RAW18_TO_IDX)]
        for _, r in df.iterrows():
            gt_rows.append((int(float(r["frame_num"])), CANONICAL_TO_IDX[map_shuttleset_to_canonical(str(r["type"]))]))

    y_gt_all = np.array([g[1] for g in gt_rows], dtype=np.int64)
    gt_dist = np.bincount(y_gt_all, minlength=NUM_CANONICAL).astype(np.float64)
    gt_dist /= max(1.0, gt_dist.sum())

    def _dist_err(pred_classes: np.ndarray) -> tuple[float, float]:
        if len(pred_classes) == 0:
            return 2.0, 9.9
        pd_v = np.bincount(pred_classes, minlength=NUM_CANONICAL).astype(np.float64)
        pd_v /= max(1.0, pd_v.sum())
        l1 = float(np.sum(np.abs(pd_v - gt_dist)))
        kl = float(np.sum(np.where(gt_dist > 0, gt_dist * np.log((gt_dist + 1e-9) / (pd_v + 1e-9)), 0.0)))
        return round(l1, 4), round(kl, 4)

    events = upgraded_doc.events
    e2e_top_preds = [
        CANONICAL_TO_IDX[max(ev.inferred.action_probs.items(), key=lambda x: x[1])[0]]
        for ev in events
        if ev.inferred.action_probs is not None
    ]

    pairs = []
    for gi, (gf, _) in enumerate(gt_rows):
        for pi, ev in enumerate(events):
            d = abs(ev.timing.hit_frame - gf)
            if d <= 5:
                pairs.append((d, gi, pi))
    pairs.sort(key=lambda x: x[0])

    m_gt, m_pr = set(), set()
    yt_all, yp_all = [], []
    yt_clean, yp_clean = [], []
    for _, gi, pi in pairs:
        if gi in m_gt or pi in m_pr:
            continue
        m_gt.add(gi)
        m_pr.add(pi)
        yt = gt_rows[gi][1]
        yp = e2e_top_preds[pi]
        yt_all.append(yt)
        yp_all.append(yp)
        ev = events[pi]
        if ev.inferred.inference_status == "ACCEPTED" and not ev.audit.requires_human_review:
            yt_clean.append(yt)
            yp_clean.append(yp)

    e2e_all_cls = np.array(e2e_top_preds, dtype=np.int64)
    e2e_clean_cls = np.array(
        [
            CANONICAL_TO_IDX[ev.inferred.canonical_action]
            for ev in events
            if ev.inferred.inference_status == "ACCEPTED"
            and not ev.audit.requires_human_review
            and ev.inferred.canonical_action in CANONICAL_TO_IDX
        ],
        dtype=np.int64,
    )
    l1_all, kl_all = _dist_err(e2e_all_cls)
    l1_clean, kl_clean = _dist_err(e2e_clean_cls)

    return {
        "end_to_end_match28_all_matched": {
            "n_total_e2e_events": len(events),
            "n_matched_pm5f": len(yt_all),
            "acc_8": round(float(accuracy_score(yt_all, yp_all)), 4) if yt_all else 0.0,
            "macro_f1_8": round(float(f1_score(yt_all, yp_all, average="macro", zero_division=0)), 4) if yt_all else 0.0,
            "weighted_f1_8": round(float(f1_score(yt_all, yp_all, average="weighted", zero_division=0)), 4) if yt_all else 0.0,
            "dist_l1_vs_gt": l1_all,
            "dist_kl_vs_gt": kl_all,
        },
        "end_to_end_match28_clean_audited": {
            "n_clean_e2e_events": int(len(e2e_clean_cls)),
            "clean_coverage_of_e2e": round(len(e2e_clean_cls) / max(1, len(events)), 4),
            "n_matched_pm5f": len(yt_clean),
            "acc_8": round(float(accuracy_score(yt_clean, yp_clean)), 4) if yt_clean else 0.0,
            "macro_f1_8": round(float(f1_score(yt_clean, yp_clean, average="macro", zero_division=0)), 4) if yt_clean else 0.0,
            "weighted_f1_8": round(float(f1_score(yt_clean, yp_clean, average="weighted", zero_division=0)), 4) if yt_clean else 0.0,
            "dist_l1_vs_gt": l1_clean,
            "dist_kl_vs_gt": kl_clean,
        },
        "end_to_end_route_counts": {
            r: sum(1 for e in events if e.inferred.modality_route == r)
            for r in ("dual_stream", "pose_only", "abstained")
        },
    }


def main() -> int:
    # Load frozen BEFORE baseline snapshots for side-by-side comparison
    before_s2 = json.loads((M28_DIR / "stage2_eval_report.json").read_text(encoding="utf-8"))
    before_ir = TacticalIRDocument.model_validate_json((M28_DIR / "match_tactical_ir.json").read_text(encoding="utf-8"))
    before_cls_rec = _class_recall_pm5f(before_ir)
    before_p2_full = json.loads((P2_DIR / "phase2_experiments_report.json").read_text(encoding="utf-8"))
    before_exp_e = before_p2_full["experiment_e_oracle_vs_end_to_end_match28"]

    # Compile AFTER using locked HitDetectorConfig() defaults (blind one-shot!)
    cfg = HitDetectorConfig()
    players = {
        "P1": PlayerInfo(name="Viktor Axelsen", handedness="R"),
        "P2": PlayerInfo(name="Ng Ka Long Angus", handedness="R"),
    }
    t0 = time.perf_counter()
    after_ir, after_stats = compile_match_tactical_ir(
        match_id="match28_axelsen_ng_thailand_open_2021_finals",
        stage1_cache_dir=M28_DIR / "stage1_cache",
        players=players,
        hit_config=cfg,
        game_split_frame=47500,
    )
    after_hit_eval = evaluate_hits_against_shuttleset(after_ir, SET_CSVS, tolerances_frames=(3, 5))
    after_cls_rec = _class_recall_pm5f(after_ir)

    # Write updated Stage 2 IR and Stage 2 eval report (validated via Pydantic v2)
    ir_path = M28_DIR / "match_tactical_ir.json"
    ir_path.write_text(after_ir.model_dump_json(indent=2), encoding="utf-8")
    TacticalIRDocument.model_validate_json(ir_path.read_text(encoding="utf-8"))
    (M28_DIR / "stage2_eval_report.json").write_text(
        json.dumps({"compile_stats": after_stats, "hit_eval": after_hit_eval}, indent=2),
        encoding="utf-8",
    )

    # Run Phase 2 Experiment E with saved Stage 3 checkpoints (no retraining!)
    upgraded_ir, route_info = classify_tactical_ir_with_stage3(
        after_ir,
        stage1_cache_dir=M28_DIR / "stage1_cache",
        stage3_weights_dir=WEIGHTS_DIR,
    )
    e2e_ir_path = P2_DIR / "match28_end_to_end_tactical_ir.json"
    e2e_ir_path.write_text(upgraded_ir.model_dump_json(indent=2), encoding="utf-8")
    TacticalIRDocument.model_validate_json(e2e_ir_path.read_text(encoding="utf-8"))
    after_exp_e = _eval_experiment_e(upgraded_ir)

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locked_stage2_config": cfg.to_dict(),
        "code_revision": after_ir.pipeline_metadata.code_revision,
        "before": {
            "compile_stats": before_s2["compile_stats"],
            "hit_eval": before_s2["hit_eval"],
            "class_recall_pm5f": before_cls_rec,
            "experiment_e": {
                "end_to_end_match28_all_matched": before_exp_e["end_to_end_match28_all_matched"],
                "end_to_end_match28_clean_audited": before_exp_e["end_to_end_match28_clean_audited"],
                "end_to_end_route_counts": before_exp_e["end_to_end_route_counts"],
            },
        },
        "after": {
            "compile_stats": after_stats,
            "hit_eval": after_hit_eval,
            "class_recall_pm5f": after_cls_rec,
            "experiment_e": after_exp_e,
        },
    }
    out_path = REPO / "outputs/stage2_ablation_val/match28_blind_regression.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console table
    b3 = before_s2["hit_eval"]["tolerances"]["pm3f"]
    a3 = after_hit_eval["tolerances"]["pm3f"]
    b5 = before_s2["hit_eval"]["tolerances"]["pm5f"]
    a5 = after_hit_eval["tolerances"]["pm5f"]
    b_sh = before_s2["compile_stats"]["conflict_flag_counts"].get("CONSECUTIVE_SAME_HITTER", 0)
    a_sh = after_stats["conflict_flag_counts"].get("CONSECUTIVE_SAME_HITTER", 0)
    be_all = before_exp_e["end_to_end_match28_all_matched"]
    ae_all = after_exp_e["end_to_end_match28_all_matched"]
    be_cln = before_exp_e["end_to_end_match28_clean_audited"]
    ae_cln = after_exp_e["end_to_end_match28_clean_audited"]

    print("\n=== ONE-SHOT BLIND TEST: MATCH #28 (BEFORE vs AFTER) ===", flush=True)
    rows = [
        ("Pred Events", f"{before_s2['compile_stats']['total_events']}", f"{after_stats['total_events']}"),
        ("±3f Precision", f"{b3['precision_total']*100:.2f}%", f"{a3['precision_total']*100:.2f}%"),
        ("±3f Recall", f"{b3['recall']*100:.2f}%", f"{a3['recall']*100:.2f}%"),
        ("±3f F1", f"{b3['f1_total']*100:.2f}%", f"{a3['f1_total']*100:.2f}%"),
        ("±5f Precision", f"{b5['precision_total']*100:.2f}%", f"{a5['precision_total']*100:.2f}%"),
        ("±5f Recall", f"{b5['recall']*100:.2f}%", f"{a5['recall']*100:.2f}%"),
        ("±5f F1", f"{b5['f1_total']*100:.2f}%", f"{a5['f1_total']*100:.2f}%"),
        ("±5f Smash Recall", f"{before_cls_rec['smash_rec']*100:.2f}% ({before_cls_rec['smash_tp']}/{before_cls_rec['smash_tot']})", f"{after_cls_rec['smash_rec']*100:.2f}% ({after_cls_rec['smash_tp']}/{after_cls_rec['smash_tot']})"),
        ("±5f Serve Recall", f"{before_cls_rec['serve_rec']*100:.2f}% ({before_cls_rec['serve_tp']}/{before_cls_rec['serve_tot']})", f"{after_cls_rec['serve_rec']*100:.2f}% ({after_cls_rec['serve_tp']}/{after_cls_rec['serve_tot']})"),
        ("±5f Ending Recall", f"{before_cls_rec['ending_rec']*100:.2f}% ({before_cls_rec['ending_tp']}/{before_cls_rec['ending_tot']})", f"{after_cls_rec['ending_rec']*100:.2f}% ({after_cls_rec['ending_tp']}/{after_cls_rec['ending_tot']})"),
        ("±5f Hitter/PID Acc", f"{b5['hitter_side_accuracy']*100:.2f}%", f"{a5['hitter_side_accuracy']*100:.2f}%"),
        ("CONSECUTIVE_SAME_HITTER", f"{b_sh}", f"{a_sh}"),
        ("Requires Human Review", f"{before_s2['compile_stats']['requires_human_review_events']} ({before_s2['compile_stats']['requires_human_review_ratio']*100:.1f}%)", f"{after_stats['requires_human_review_events']} ({after_stats['requires_human_review_ratio']*100:.1f}%)"),
        ("E2E All Acc / Macro-F1", f"{be_all['acc_8']*100:.2f}% / {be_all['macro_f1_8']*100:.2f}%", f"{ae_all['acc_8']*100:.2f}% / {ae_all['macro_f1_8']*100:.2f}%"),
        ("E2E All Dist L1 / KL", f"{be_all['dist_l1_vs_gt']:.4f} / {be_all['dist_kl_vs_gt']:.4f}", f"{ae_all['dist_l1_vs_gt']:.4f} / {ae_all['dist_kl_vs_gt']:.4f}"),
        ("E2E Clean Coverage", f"{be_cln['clean_coverage_of_e2e']*100:.2f}% ({be_cln['n_clean_e2e_events']})", f"{ae_cln['clean_coverage_of_e2e']*100:.2f}% ({ae_cln['n_clean_e2e_events']})"),
        ("E2E Clean Acc / Macro-F1", f"{be_cln['acc_8']*100:.2f}% / {be_cln['macro_f1_8']*100:.2f}%", f"{ae_cln['acc_8']*100:.2f}% / {ae_cln['macro_f1_8']*100:.2f}%"),
        ("E2E Clean Dist L1 / KL", f"{be_cln['dist_l1_vs_gt']:.4f} / {be_cln['dist_kl_vs_gt']:.4f}", f"{ae_cln['dist_l1_vs_gt']:.4f} / {ae_cln['dist_kl_vs_gt']:.4f}"),
    ]
    for k, b, a in rows:
        print(f"  {k:<26} | {b:<22} -> {a}", flush=True)
    print(f"\nSaved blind regression report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
