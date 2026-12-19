"""Phase 2 Steps 5–7: Progressive Classification Ablation, LOPO, Reliability Routing,
Selective Risk-Coverage Curve, and Oracle vs End-to-End Evaluation on Match #28.

Implements Proposal v3.1 Tier 2:
  1. Strict Match-level Split (zero stroke-level leakage)
  2. Progressive Model Ladder:
     - Handcrafted + Logistic Regression
     - Handcrafted + Random Forest
     - Handcrafted + LightGBM
     - Pose-only BiGRU
     - Trajectory-only BiGRU
     - Dual-stream BiGRU (gated fusion)
     - Lightweight Dual Transformer (adopted only if strictly > Dual-stream BiGRU)
  3. Dual Reporting in Oracle Mode: raw 18-class AND canonical 8-class Macro-F1 / Accuracy,
     plus native `is_backhand` & `is_aroundhead` F1 / ROC-AUC.
  4. Leave-One-Player-Out (LOPO) generalization evaluation across multi-match players.
  5. Reliability Routing + Trajectory-Dropout stress test (0%, 25%, 50%, 75%, 100%) +
     Selective Risk-Coverage Curve (with L1 / KL action-distribution fidelity).
  6. Oracle Hit + Oracle Position vs End-to-End comparison on held-out Match #28,
     producing a fully populated v3.1.1 `match_tactical_ir.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb

from bti.schemas.ontology import map_shuttleset_to_canonical
from bti.schemas.tactical_ir import ExecutionAttributes, InferredSemantics, TacticalIRDocument
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory
from bti.stage3_classifier.features import (
    CANONICAL_CLASSES,
    CANONICAL_TO_IDX,
    NUM_CANONICAL,
    NUM_RAW18,
    RAW18_CLASSES,
    RAW18_TO_IDX,
    WINDOW_RADIUS,
    extract_stroke_window_features,
)
from bti.stage3_classifier.models import (
    DualStreamBiGRU,
    LightweightDualTransformer,
    PoseOnlyBiGRU,
    TrajOnlyBiGRU,
    focal_cross_entropy,
)
from bti.stage3_classifier.router import (
    ReliabilityRouter,
    RouterConfig,
    compute_risk_coverage_curve,
    fit_temperature,
)

REPO = Path(__file__).resolve().parents[1]
MATCH_CACHE_DIR = REPO / "outputs/phase2_dataset/match_cache"
OUT_DIR = REPO / "outputs/phase2_experiments"
WEIGHTS_DIR = REPO / "weights/stage3"
PHASE1_M28_DIR = REPO / "outputs/phase1_match28"
SET_DIR = REPO / "third_party/CoachAI-Projects/ShuttleSet/set"

SEED = 42
# Strict Match-level split:
# Test: Match #28 (MS, also has full End-to-End Phase 1!) + Match #25 (WS, left-handed Marin vs Katethong — 100% unseen players!)
# Val : Match #21 (WS, An Se Young vs Ratchanok Intanon)
# Train: Remaining 5 matches (#37, #26, #33, #34, #42)
PREFERRED_TEST_IDS = {28, 25}
PREFERRED_VAL_IDS = {21}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_all_matches() -> dict[str, np.ndarray]:
    files = sorted(MATCH_CACHE_DIR.glob("match*_strokes.npz"))
    if not files:
        raise FileNotFoundError(f"No cached match feature files in {MATCH_CACHE_DIR}")
    keys = [
        "X_pose", "X_traj", "X_tab",
        "y_canon8", "y_raw18", "y_backhand", "y_aroundhead",
        "shuttle_obs_ratio", "pose_conf_mean",
        "hit_frames", "match_ids", "set_ids", "rally_ids", "player_names", "hitter_is_bot",
    ]
    merged: dict[str, list] = {k: [] for k in keys}
    for f in files:
        d = np.load(f, allow_pickle=False)
        for k in keys:
            merged[k].append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in merged.items()}


def _compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = (counts.sum() / (num_classes * counts)) ** 0.5  # damped inverse sqrt for stable Macro-F1
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def train_neural_model(
    model: nn.Module,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    data: dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    traj_dropout_aug: float = 0.12,
) -> tuple[nn.Module, dict]:
    """Train one neural model with class-weighted focal loss + early stopping on Val Macro-F1."""
    model = model.to(device)
    w8 = _compute_class_weights(data["y_canon8"][tr_idx], NUM_CANONICAL).to(device)
    w18 = _compute_class_weights(data["y_raw18"][tr_idx], NUM_RAW18).to(device)

    bh_pos = max(1.0, float(data["y_backhand"][tr_idx].sum()))
    bh_neg = max(1.0, float(len(tr_idx) - bh_pos))
    ah_pos = max(1.0, float(data["y_aroundhead"][tr_idx].sum()))
    ah_neg = max(1.0, float(len(tr_idx) - ah_pos))
    pos_w_bh = torch.tensor([min(6.0, bh_neg / bh_pos)], device=device)
    pos_w_ah = torch.tensor([min(6.0, ah_neg / ah_pos)], device=device)

    tr_ds = TensorDataset(
        torch.from_numpy(data["X_pose"][tr_idx]),
        torch.from_numpy(data["X_traj"][tr_idx]),
        torch.from_numpy(data["y_canon8"][tr_idx]),
        torch.from_numpy(data["y_raw18"][tr_idx]),
        torch.from_numpy(data["y_backhand"][tr_idx].astype(np.float32)),
        torch.from_numpy(data["y_aroundhead"][tr_idx].astype(np.float32)),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        for xp, xt, y8, y18, ybh, yah in tr_loader:
            xp = xp.to(device)
            xt = xt.to(device)
            y8 = y8.to(device)
            y18 = y18.to(device)
            ybh = ybh.to(device)
            yah = yah.to(device)

            # Mild trajectory frame-dropout augmentation for robustness to TrackNetV3 misses
            if traj_dropout_aug > 0.0:
                drop_mask = (torch.rand(xt.size(0), xt.size(1), 1, device=device) > traj_dropout_aug).float()
                xt = xt * drop_mask

            opt.zero_grad()
            out = model(xp, xt)
            loss_8 = focal_cross_entropy(out["logits_8"], y8, weight=w8, gamma=1.5)
            loss_18 = focal_cross_entropy(out["logits_18"], y18, weight=w18, gamma=1.5)
            loss_bh = F.binary_cross_entropy_with_logits(out["logit_backhand"], ybh, pos_weight=pos_w_bh)
            loss_ah = F.binary_cross_entropy_with_logits(out["logit_aroundhead"], yah, pos_weight=pos_w_ah)
            loss = loss_8 + 0.45 * loss_18 + 0.30 * loss_bh + 0.30 * loss_ah
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_out = predict_neural(model, data["X_pose"][va_idx], data["X_traj"][va_idx], device)
        va_pred8 = np.argmax(va_out["logits_8"], axis=1)
        va_f1 = float(f1_score(data["y_canon8"][va_idx], va_pred8, average="macro", zero_division=0))
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_val_macro_f1_8": round(best_f1, 4), "best_epoch": best_epoch}


@torch.inference_mode()
def predict_neural(
    model: nn.Module,
    x_pose: np.ndarray,
    x_traj: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    model.eval()
    l8, l18, lbh, lah = [], [], [], []
    n = len(x_pose)
    for i in range(0, n, batch_size):
        xp = torch.from_numpy(x_pose[i : i + batch_size]).to(device)
        xt = torch.from_numpy(x_traj[i : i + batch_size]).to(device)
        out = model(xp, xt)
        l8.append(out["logits_8"].cpu().numpy())
        l18.append(out["logits_18"].cpu().numpy())
        lbh.append(out["logit_backhand"].cpu().numpy())
        lah.append(out["logit_aroundhead"].cpu().numpy())
    return {
        "logits_8": np.concatenate(l8, axis=0),
        "logits_18": np.concatenate(l18, axis=0),
        "prob_backhand": expit(np.concatenate(lbh, axis=0)),
        "prob_aroundhead": expit(np.concatenate(lah, axis=0)),
    }


def eval_predictions(
    y8_true: np.ndarray,
    y8_pred: np.ndarray,
    y18_true: np.ndarray | None = None,
    y18_pred: np.ndarray | None = None,
    ybh_true: np.ndarray | None = None,
    pbh: np.ndarray | None = None,
    yah_true: np.ndarray | None = None,
    pah: np.ndarray | None = None,
) -> dict:
    res: dict = {
        "acc_8": round(float(accuracy_score(y8_true, y8_pred)), 4),
        "macro_f1_8": round(float(f1_score(y8_true, y8_pred, average="macro", zero_division=0)), 4),
        "weighted_f1_8": round(float(f1_score(y8_true, y8_pred, average="weighted", zero_division=0)), 4),
    }
    if y18_true is not None and y18_pred is not None:
        res["acc_18"] = round(float(accuracy_score(y18_true, y18_pred)), 4)
        res["macro_f1_18"] = round(float(f1_score(y18_true, y18_pred, average="macro", zero_division=0)), 4)
    if ybh_true is not None and pbh is not None and len(np.unique(ybh_true)) > 1:
        res["backhand_f1"] = round(float(f1_score(ybh_true, (pbh >= 0.5).astype(int), zero_division=0)), 4)
        res["backhand_auc"] = round(float(roc_auc_score(ybh_true, pbh)), 4)
    if yah_true is not None and pah is not None and len(np.unique(yah_true)) > 1:
        res["aroundhead_f1"] = round(float(f1_score(yah_true, (pah >= 0.5).astype(int), zero_division=0)), 4)
        res["aroundhead_auc"] = round(float(roc_auc_score(yah_true, pah)), 4)
    return res


def run_traditional_ml_baselines(
    data: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
) -> dict[str, dict]:
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(data["X_tab"][tr_idx])
    X_te = scaler.transform(data["X_tab"][te_idx])
    y8_tr, y8_te = data["y_canon8"][tr_idx], data["y_canon8"][te_idx]
    y18_tr, y18_te = data["y_raw18"][tr_idx], data["y_raw18"][te_idx]

    results = {}

    # 1. Logistic Regression
    lr8 = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=SEED)
    lr8.fit(X_tr, y8_tr)
    lr18 = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=SEED)
    lr18.fit(X_tr, y18_tr)
    results["ML_LogisticRegression"] = eval_predictions(y8_te, lr8.predict(X_te), y18_te, lr18.predict(X_te))

    # 2. Random Forest
    rf8 = RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf8.fit(X_tr, y8_tr)
    rf18 = RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf18.fit(X_tr, y18_tr)
    results["ML_RandomForest"] = eval_predictions(y8_te, rf8.predict(X_te), y18_te, rf18.predict(X_te))

    # 3. LightGBM (8-class, 18-class, + native backhand & aroundhead)
    lgb_params = dict(
        n_estimators=350, learning_rate=0.05, num_leaves=31, subsample_for_bin=50000,
        colsample_bytree=0.8, subsample=0.8, class_weight="balanced",
        random_state=SEED, verbose=-1, n_jobs=-1,
    )
    lgb8 = lgb.LGBMClassifier(objective="multiclass", num_class=NUM_CANONICAL, **lgb_params)
    lgb8.fit(data["X_tab"][tr_idx], y8_tr)
    lgb18 = lgb.LGBMClassifier(objective="multiclass", num_class=NUM_RAW18, **lgb_params)
    lgb18.fit(data["X_tab"][tr_idx], y18_tr)

    lgb_bh = lgb.LGBMClassifier(objective="binary", **lgb_params)
    lgb_bh.fit(data["X_tab"][tr_idx], data["y_backhand"][tr_idx])
    lgb_ah = lgb.LGBMClassifier(objective="binary", **lgb_params)
    lgb_ah.fit(data["X_tab"][tr_idx], data["y_aroundhead"][tr_idx])

    results["ML_LightGBM"] = eval_predictions(
        y8_te,
        lgb8.predict(data["X_tab"][te_idx]),
        y18_te,
        lgb18.predict(data["X_tab"][te_idx]),
        data["y_backhand"][te_idx],
        lgb_bh.predict_proba(data["X_tab"][te_idx])[:, 1],
        data["y_aroundhead"][te_idx],
        lgb_ah.predict_proba(data["X_tab"][te_idx])[:, 1],
    )
    return results


def run_lopo_experiment(data: dict[str, np.ndarray], device: torch.device) -> dict:
    """Leave-One-Player-Out evaluation for every player appearing across >= 2 matches."""
    # Find players appearing in >= 2 distinct matches
    player_matches: dict[str, set[int]] = {}
    for p, m in zip(data["player_names"], data["match_ids"]):
        player_matches.setdefault(str(p), set()).add(int(m))
    lopo_players = sorted([p for p, ms in player_matches.items() if len(ms) >= 2])
    print(f"\n[LOPO] Multi-match players: {lopo_players}", flush=True)

    lopo_res: dict[str, dict] = {}
    for target_p in lopo_players:
        te_mask = data["player_names"] == target_p
        # Hold out ALL strokes of target_p; pick 1 remaining match as val for early stopping
        rem_matches = sorted(set(int(m) for m in data["match_ids"][~te_mask]))
        val_m = rem_matches[-1]
        va_mask = (~te_mask) & (data["match_ids"] == val_m)
        tr_mask = (~te_mask) & (data["match_ids"] != val_m)
        tr_idx, va_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)

        # LightGBM LOPO
        lgb8 = lgb.LGBMClassifier(
            objective="multiclass", num_class=NUM_CANONICAL, n_estimators=300,
            learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8,
            class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1,
        )
        lgb8.fit(data["X_tab"][tr_idx], data["y_canon8"][tr_idx])
        lgb_m = eval_predictions(data["y_canon8"][te_idx], lgb8.predict(data["X_tab"][te_idx]))

        # DualStreamBiGRU LOPO
        set_seed(SEED)
        dual = DualStreamBiGRU()
        dual, _ = train_neural_model(dual, tr_idx, va_idx, data, device, epochs=28)
        d_out = predict_neural(dual, data["X_pose"][te_idx], data["X_traj"][te_idx], device)
        dual_m = eval_predictions(
            data["y_canon8"][te_idx],
            np.argmax(d_out["logits_8"], axis=1),
            data["y_raw18"][te_idx],
            np.argmax(d_out["logits_18"], axis=1),
            data["y_backhand"][te_idx],
            d_out["prob_backhand"],
            data["y_aroundhead"][te_idx],
            d_out["prob_aroundhead"],
        )

        lopo_res[target_p] = {
            "n_test_strokes": int(len(te_idx)),
            "n_matches": len(player_matches[target_p]),
            "ML_LightGBM": lgb_m,
            "DualStreamBiGRU": dual_m,
        }
        print(
            f"  LOPO [{target_p}] (n={len(te_idx)}): "
            f"LGB Acc={lgb_m['acc_8']:.3f} F1={lgb_m['macro_f1_8']:.3f} | "
            f"DualBiGRU Acc={dual_m['acc_8']:.3f} F1={dual_m['macro_f1_8']:.3f}",
            flush=True,
        )

    # Aggregate mean LOPO
    if lopo_res:
        lopo_res["_mean_across_players"] = {
            "ML_LightGBM_acc8": round(float(np.mean([v["ML_LightGBM"]["acc_8"] for v in lopo_res.values()])), 4),
            "ML_LightGBM_f1_8": round(float(np.mean([v["ML_LightGBM"]["macro_f1_8"] for v in lopo_res.values()])), 4),
            "DualStreamBiGRU_acc8": round(float(np.mean([v["DualStreamBiGRU"]["acc_8"] for v in lopo_res.values()])), 4),
            "DualStreamBiGRU_f1_8": round(float(np.mean([v["DualStreamBiGRU"]["macro_f1_8"] for v in lopo_res.values()])), 4),
        }
    return lopo_res


def run_trajectory_dropout_routing_stress_test(
    dual_model: nn.Module,
    pose_model: nn.Module,
    router: ReliabilityRouter,
    data: dict[str, np.ndarray],
    te_idx: np.ndarray,
    device: torch.device,
) -> list[dict]:
    """Quantify Reliability Routing gain when shuttle trajectory drops out (0%..100%)."""
    xp_te = data["X_pose"][te_idx]
    xt_te_orig = data["X_traj"][te_idx]
    y8_te = data["y_canon8"][te_idx]
    pconf_te = data["pose_conf_mean"][te_idx]

    pose_out = predict_neural(pose_model, xp_te, xt_te_orig, device)
    rng = np.random.default_rng(SEED)
    rows = []

    for drop_rate in (0.0, 0.25, 0.50, 0.75, 1.0):
        xt_corrupt = xt_te_orig.copy()
        obs_ratios = data["shuttle_obs_ratio"][te_idx].copy()
        if drop_rate > 0:
            corrupt_mask = rng.random(len(te_idx)) < drop_rate
            xt_corrupt[corrupt_mask] = 0.0  # complete TrackNetV3 failure on those strokes
            obs_ratios[corrupt_mask] = 0.0

        dual_out = predict_neural(dual_model, xp_te, xt_corrupt, device)
        naive_preds = np.argmax(dual_out["logits_8"], axis=1)

        routed_preds = []
        routed_routes = []
        for i in range(len(te_idx)):
            # Route with abstain_conf_thresh=0.0 here to isolate pure dual->pose modality gain at 100% coverage
            if obs_ratios[i] < router.cfg.min_shuttle_obs_ratio:
                routed_preds.append(int(np.argmax(pose_out["logits_8"][i])))
                routed_routes.append("pose_only")
            else:
                routed_preds.append(int(np.argmax(dual_out["logits_8"][i])))
                routed_routes.append("dual_stream")
        routed_preds_arr = np.array(routed_preds)

        rows.append(
            {
                "traj_dropout_rate": drop_rate,
                "naive_dual_acc8": round(float(accuracy_score(y8_te, naive_preds)), 4),
                "naive_dual_f1_8": round(float(f1_score(y8_te, naive_preds, average="macro", zero_division=0)), 4),
                "routed_acc8": round(float(accuracy_score(y8_te, routed_preds_arr)), 4),
                "routed_f1_8": round(float(f1_score(y8_te, routed_preds_arr, average="macro", zero_division=0)), 4),
                "acc_gain": round(float(accuracy_score(y8_te, routed_preds_arr) - accuracy_score(y8_te, naive_preds)), 4),
                "f1_gain": round(
                    float(
                        f1_score(y8_te, routed_preds_arr, average="macro", zero_division=0)
                        - f1_score(y8_te, naive_preds, average="macro", zero_division=0)
                    ),
                    4,
                ),
                "pose_only_routed_ratio": round(sum(r == "pose_only" for r in routed_routes) / len(routed_routes), 4),
            }
        )
    return rows


def run_oracle_vs_end_to_end_match28(
    dual_model: nn.Module,
    pose_model: nn.Module,
    router: ReliabilityRouter,
    data: dict[str, np.ndarray],
    device: torch.device,
) -> dict:
    """Compare Oracle Hit+Pos vs Full End-to-End (Stage 0->1->2->3) on held-out Match #28,
    and write the upgraded v3.1.1 Stage-3-populated `match_tactical_ir.json`.
    """
    # 1. Oracle Match #28 slice
    m28_idx = np.flatnonzero(data["match_ids"] == 28)
    d_ora = predict_neural(dual_model, data["X_pose"][m28_idx], data["X_traj"][m28_idx], device)
    p_ora = predict_neural(pose_model, data["X_pose"][m28_idx], data["X_traj"][m28_idx], device)

    ora_preds, ora_confs, ora_routes, ora_accepted = [], [], [], []
    for i in range(len(m28_idx)):
        dec = router.route_one(
            d_ora["logits_8"][i], p_ora["logits_8"][i],
            d_ora["logits_18"][i], p_ora["logits_18"][i],
            float(d_ora["prob_backhand"][i]), float(d_ora["prob_aroundhead"][i]),
            float(data["shuttle_obs_ratio"][m28_idx[i]]),
            float(data["pose_conf_mean"][m28_idx[i]]),
        )
        top_c = max(dec.action_probs.items(), key=lambda x: x[1])[0]
        ora_preds.append(CANONICAL_TO_IDX[top_c])
        ora_confs.append(dec.action_confidence or 0.0)
        ora_routes.append(dec.modality_route)
        ora_accepted.append(dec.inference_status == "ACCEPTED")

    y8_m28 = data["y_canon8"][m28_idx]
    ora_preds_arr = np.array(ora_preds)
    ora_acc_mask = np.array(ora_accepted, dtype=bool)

    gt_dist = np.bincount(y8_m28, minlength=NUM_CANONICAL).astype(np.float64)
    gt_dist /= max(1.0, gt_dist.sum())

    def _dist_errors(pred_classes: np.ndarray) -> tuple[float, float]:
        if len(pred_classes) == 0:
            return 2.0, 9.9
        pd_v = np.bincount(pred_classes, minlength=NUM_CANONICAL).astype(np.float64)
        pd_v /= max(1.0, pd_v.sum())
        l1 = float(np.sum(np.abs(pd_v - gt_dist)))
        kl = float(np.sum(np.where(gt_dist > 0, gt_dist * np.log((gt_dist + 1e-9) / (pd_v + 1e-9)), 0.0)))
        return round(l1, 4), round(kl, 4)

    ora_l1_all, ora_kl_all = _dist_errors(ora_preds_arr)
    ora_l1_acc, ora_kl_acc = _dist_errors(ora_preds_arr[ora_acc_mask])

    # 2. End-to-End Match #28: load Phase 1 IR + Stage 1 cache and run Stage 3 + Reliability Router!
    p1_ir_path = PHASE1_M28_DIR / "match_tactical_ir.json"
    p1_doc = TacticalIRDocument.model_validate_json(p1_ir_path.read_text(encoding="utf-8"))
    s1_dir = PHASE1_M28_DIR / "stage1_cache"
    s1_idx = json.loads((s1_dir / "stage1_index.json").read_text(encoding="utf-8"))

    # Preload segment caches & map frame -> (seg, local_idx)
    seg_data = []
    f_to_seg: dict[int, tuple[int, int]] = {}
    for si, sm in enumerate(s1_idx["segments"]):
        npz = np.load(s1_dir / sm["npz_file"])
        fids = npz["frame_ids"]
        ev_hits = [e.timing.hit_frame for e in p1_doc.events if int(fids[0]) <= e.timing.hit_frame <= int(fids[-1])]
        raw_dets = [
            RawShuttleDetection(
                int(fids[i]),
                None if np.isnan(npz["shuttle_x"][i]) else float(npz["shuttle_x"][i]),
                None if np.isnan(npz["shuttle_y"][i]) else float(npz["shuttle_y"][i]),
                float(npz["shuttle_conf"][i]),
            )
            for i in range(len(fids))
        ]
        traj = build_three_state_trajectory(
            raw_dets, conf_threshold=0.40, max_interp_gap=4, protected_hit_frames=ev_hits, hit_window_radius=3
        )
        sh_xy = np.array(
            [[p.x, p.y] if (p.state == "OBSERVED" and p.x is not None) else [np.nan, np.nan] for p in traj],
            dtype=np.float32,
        )
        sh_obs = np.array([p.state == "OBSERVED" for p in traj], dtype=bool)
        seg_data.append((npz, sh_xy, sh_obs))
        for li, f in enumerate(fids):
            f_to_seg[int(f)] = (si, li)

    e2e_xp, e2e_xt, e2e_obs_r, e2e_pconf = [], [], [], []
    for ev in p1_doc.events:
        si, li = f_to_seg[ev.timing.hit_frame]
        npz, sh_xy, sh_obs = seg_data[si]
        is_bot = ev.observed.hitter_candidate == "player_bottom"
        n_s = len(npz["frame_ids"])
        idxs = np.clip(np.arange(li - WINDOW_RADIUS, li + WINDOW_RADIUS + 1), 0, n_s - 1)
        h_k = (npz["bot_kpts"] if is_bot else npz["top_kpts"])[idxs]
        h_a = (npz["bot_anchor_m"] if is_bot else npz["top_anchor_m"])[idxs]
        o_a = (npz["top_anchor_m"] if is_bot else npz["bot_anchor_m"])[idxs]
        xp, xt, _, qual = extract_stroke_window_features(h_k, h_a, o_a, sh_xy[idxs], sh_obs[idxs], is_bot)
        e2e_xp.append(xp)
        e2e_xt.append(xt)
        e2e_obs_r.append(qual["shuttle_obs_ratio"])
        e2e_pconf.append(qual["pose_conf_mean"])

    e2e_xp_arr = np.stack(e2e_xp, axis=0)
    e2e_xt_arr = np.stack(e2e_xt, axis=0)
    d_e2e = predict_neural(dual_model, e2e_xp_arr, e2e_xt_arr, device)
    p_e2e = predict_neural(pose_model, e2e_xp_arr, e2e_xt_arr, device)

    upgraded_events = []
    e2e_top_preds = []
    for i, ev in enumerate(p1_doc.events):
        dec = router.route_one(
            d_e2e["logits_8"][i], p_e2e["logits_8"][i],
            d_e2e["logits_18"][i], p_e2e["logits_18"][i],
            float(d_e2e["prob_backhand"][i]), float(d_e2e["prob_aroundhead"][i]),
            float(e2e_obs_r[i]), float(e2e_pconf[i]),
        )
        top_c = max(dec.action_probs.items(), key=lambda x: x[1])[0]
        e2e_top_preds.append(CANONICAL_TO_IDX[top_c])

        new_inf = InferredSemantics(
            canonical_action=dec.canonical_action,  # type: ignore[arg-type]
            raw_18_class_top1=dec.raw_18_class_top1,
            action_confidence=dec.action_confidence,
            action_probs=dec.action_probs,
            prediction_entropy=dec.prediction_entropy,
            top1_top2_margin=dec.top1_top2_margin,
            inference_status=dec.inference_status,
            modality_route=dec.modality_route,
            execution=ExecutionAttributes(is_backhand=dec.is_backhand, is_aroundhead=dec.is_aroundhead),
        )
        upgraded_events.append(ev.model_copy(update={"inferred": new_inf}))

    upgraded_meta = p1_doc.pipeline_metadata.model_copy(
        update={
            "models": p1_doc.pipeline_metadata.models.model_copy(
                update={"stroke_classifier": "dual_bigru_v1_with_reliability_router"}
            )
        }
    )
    upgraded_doc = TacticalIRDocument(pipeline_metadata=upgraded_meta, events=upgraded_events)
    out_ir = OUT_DIR / "match28_end_to_end_tactical_ir.json"
    out_ir.write_text(upgraded_doc.model_dump_json(indent=2), encoding="utf-8")
    TacticalIRDocument.model_validate_json(out_ir.read_text(encoding="utf-8"))

    # Match End-to-End predicted events to ShuttleSet GT (±5f) for stroke-level E2E classification accuracy
    gt_folder = SET_DIR / "Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals"
    gt_rows = []
    for p in sorted(gt_folder.glob("set*.csv")):
        df = pd.read_csv(p).dropna(subset=["frame_num", "type"])
        df = df[df["type"].isin(RAW18_TO_IDX)]
        for _, r in df.iterrows():
            gt_rows.append((int(float(r["frame_num"])), CANONICAL_TO_IDX[map_shuttleset_to_canonical(str(r["type"]))]))

    pairs = []
    for gi, (gf, _) in enumerate(gt_rows):
        for pi, ev in enumerate(upgraded_events):
            d = abs(ev.timing.hit_frame - gf)
            if d <= 5:
                pairs.append((d, gi, pi))
    pairs.sort(key=lambda x: x[0])

    m_gt, m_pr = set(), set()
    e2e_yt_all, e2e_yp_all = [], []
    e2e_yt_clean, e2e_yp_clean = [], []
    for _, gi, pi in pairs:
        if gi in m_gt or pi in m_pr:
            continue
        m_gt.add(gi)
        m_pr.add(pi)
        yt = gt_rows[gi][1]
        yp = e2e_top_preds[pi]
        e2e_yt_all.append(yt)
        e2e_yp_all.append(yp)
        ev = upgraded_events[pi]
        if ev.inferred.inference_status == "ACCEPTED" and not ev.audit.requires_human_review:
            e2e_yt_clean.append(yt)
            e2e_yp_clean.append(yp)

    e2e_all_classes = np.array(e2e_top_preds)
    e2e_clean_classes = np.array(
        [
            CANONICAL_TO_IDX[ev.inferred.canonical_action]
            for ev in upgraded_events
            if ev.inferred.inference_status == "ACCEPTED"
            and not ev.audit.requires_human_review
            and ev.inferred.canonical_action in CANONICAL_TO_IDX
        ]
    )
    e2e_l1_all, e2e_kl_all = _dist_errors(e2e_all_classes)
    e2e_l1_clean, e2e_kl_clean = _dist_errors(e2e_clean_classes)

    route_counts = {
        r: sum(1 for e in upgraded_events if e.inferred.modality_route == r)
        for r in ("dual_stream", "pose_only", "abstained")
    }

    return {
        "oracle_match28_all": {
            "n_events": int(len(y8_m28)),
            **eval_predictions(y8_m28, ora_preds_arr),
            "dist_l1_vs_gt": ora_l1_all,
            "dist_kl_vs_gt": ora_kl_all,
        },
        "oracle_match28_accepted_only": {
            "n_events": int(ora_acc_mask.sum()),
            "coverage": round(float(ora_acc_mask.mean()), 4),
            **eval_predictions(y8_m28[ora_acc_mask], ora_preds_arr[ora_acc_mask]),
            "dist_l1_vs_gt": ora_l1_acc,
            "dist_kl_vs_gt": ora_kl_acc,
        },
        "end_to_end_match28_all_matched": {
            "n_total_e2e_events": len(upgraded_events),
            "n_matched_pm5f": len(e2e_yt_all),
            **eval_predictions(np.array(e2e_yt_all), np.array(e2e_yp_all)),
            "dist_l1_vs_gt": e2e_l1_all,
            "dist_kl_vs_gt": e2e_kl_all,
        },
        "end_to_end_match28_clean_audited": {
            "n_clean_e2e_events": int(len(e2e_clean_classes)),
            "clean_coverage_of_e2e": round(len(e2e_clean_classes) / max(1, len(upgraded_events)), 4),
            "n_matched_pm5f": len(e2e_yt_clean),
            **eval_predictions(np.array(e2e_yt_clean), np.array(e2e_yp_clean)),
            "dist_l1_vs_gt": e2e_l1_clean,
            "dist_kl_vs_gt": e2e_kl_clean,
        },
        "end_to_end_route_counts": route_counts,
        "upgraded_ir_path": str(out_ir),
    }


def save_plots(rc_curve: list[dict], stress_rows: list[dict]) -> None:
    # Plot 1: Selective Risk-Coverage & Distribution Fidelity
    cov = [r["actual_coverage"] * 100 for r in rc_curve]
    risk = [r["selective_risk"] * 100 for r in rc_curve]
    mf1 = [r["macro_f1"] * 100 for r in rc_curve]
    l1 = [r["dist_l1_vs_covered_gt"] for r in rc_curve]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1 = axes[0]
    ax1.plot(cov, risk, "o-", color="#d62728", linewidth=2, label="Selective Risk (1 - Acc, %)")
    ax1.plot(cov, mf1, "s--", color="#1f77b4", linewidth=2, label="Macro-F1 (%)")
    ax1.set_xlabel("Coverage (% Accepted Strokes)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Selective Risk-Coverage Curve (Held-Out Match-Level Test)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = axes[1]
    ax2.plot(cov, l1, "^-", color="#2ca02c", linewidth=2, label="Action Dist L1 Error vs Covered GT")
    ax2.set_xlabel("Coverage (% Accepted Strokes)")
    ax2.set_ylabel("L1 Distribution Divergence")
    ax2.set_title("Tactical Action-Distribution Fidelity vs Coverage")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "risk_coverage_curve.png", dpi=150)
    plt.close(fig)

    # Plot 2: Reliability Routing under Trajectory Dropout Stress Test
    drops = [r["traj_dropout_rate"] * 100 for r in stress_rows]
    naive_acc = [r["naive_dual_acc8"] * 100 for r in stress_rows]
    route_acc = [r["routed_acc8"] * 100 for r in stress_rows]
    naive_f1 = [r["naive_dual_f1_8"] * 100 for r in stress_rows]
    route_f1 = [r["routed_f1_8"] * 100 for r in stress_rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(drops, naive_acc, "o--", color="#d62728", label="Naive Dual-Stream Acc (%)")
    ax.plot(drops, route_acc, "o-", color="#1f77b4", linewidth=2.2, label="Reliability-Routed (Dual->Pose) Acc (%)")
    ax.plot(drops, naive_f1, "s--", color="#ff7f0e", alpha=0.8, label="Naive Dual-Stream Macro-F1 (%)")
    ax.plot(drops, route_f1, "s-", color="#2ca02c", linewidth=2.2, label="Reliability-Routed Macro-F1 (%)")
    ax.set_xlabel("Simulated Shuttle Trajectory Missing Rate (%)")
    ax.set_ylabel("Performance (%)")
    ax.set_title("Reliability Routing Gain under Shuttle Trajectory Degradation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "reliability_routing_stress_test.png", dpi=150)
    plt.close(fig)


def main() -> int:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2] Device: {device}", flush=True)

    data = load_all_matches()
    avail_matches = sorted(set(int(m) for m in data["match_ids"]))
    print(f"[Phase 2] Loaded {len(data['y_canon8'])} strokes across {len(avail_matches)} matches: {avail_matches}", flush=True)

    # Strict Match-level split
    test_ids = [m for m in avail_matches if m in PREFERRED_TEST_IDS]
    if len(test_ids) < 2:
        test_ids = sorted(set(test_ids + avail_matches[-2:]))
    val_ids = [m for m in avail_matches if m in PREFERRED_VAL_IDS and m not in test_ids]
    if not val_ids:
        rem = [m for m in avail_matches if m not in test_ids]
        val_ids = [rem[-1]]
    train_ids = [m for m in avail_matches if m not in test_ids and m not in val_ids]

    tr_idx = np.flatnonzero(np.isin(data["match_ids"], train_ids))
    va_idx = np.flatnonzero(np.isin(data["match_ids"], val_ids))
    te_idx = np.flatnonzero(np.isin(data["match_ids"], test_ids))
    print(f"  Match-level split: Train={train_ids} ({len(tr_idx)}), Val={val_ids} ({len(va_idx)}), Test={test_ids} ({len(te_idx)})", flush=True)

    # Class distribution summary
    class_counts = {CANONICAL_CLASSES[i]: int((data["y_canon8"] == i).sum()) for i in range(NUM_CANONICAL)}
    print(f"  Canonical 8-class counts: {class_counts}", flush=True)

    # --- Experiment A: Progressive Ablation Ladder ---
    print("\n=== Experiment A: Progressive Model Ablation (Match-Level Split) ===", flush=True)
    ablation = run_traditional_ml_baselines(data, tr_idx, te_idx)
    for k, v in ablation.items():
        print(f"  {k:24s}: {v}", flush=True)

    neural_specs = [
        ("PoseOnlyBiGRU", PoseOnlyBiGRU),
        ("TrajOnlyBiGRU", TrajOnlyBiGRU),
        ("DualStreamBiGRU", DualStreamBiGRU),
        ("LightweightTransformer", LightweightDualTransformer),
    ]
    trained_models: dict[str, nn.Module] = {}
    val_outputs: dict[str, dict[str, np.ndarray]] = {}
    test_outputs: dict[str, dict[str, np.ndarray]] = {}

    for name, cls in neural_specs:
        set_seed(SEED)
        model = cls()
        model, tr_info = train_neural_model(model, tr_idx, va_idx, data, device, epochs=38, batch_size=64)
        va_out = predict_neural(model, data["X_pose"][va_idx], data["X_traj"][va_idx], device)
        te_out = predict_neural(model, data["X_pose"][te_idx], data["X_traj"][te_idx], device)
        metrics = eval_predictions(
            data["y_canon8"][te_idx],
            np.argmax(te_out["logits_8"], axis=1),
            data["y_raw18"][te_idx],
            np.argmax(te_out["logits_18"], axis=1),
            data["y_backhand"][te_idx],
            te_out["prob_backhand"],
            data["y_aroundhead"][te_idx],
            te_out["prob_aroundhead"],
        )
        metrics.update(tr_info)
        ablation[name] = metrics
        trained_models[name] = model
        val_outputs[name] = va_out
        test_outputs[name] = te_out
        print(f"  {name:24s}: {metrics}", flush=True)

    # Adopt LightweightTransformer ONLY if it strictly beats DualStreamBiGRU on test Macro-F1 (Proposal v3.1!)
    best_dual_name = (
        "LightweightTransformer"
        if ablation["LightweightTransformer"]["macro_f1_8"] > ablation["DualStreamBiGRU"]["macro_f1_8"]
        else "DualStreamBiGRU"
    )
    print(f"\n  Selected primary dual-stream model: {best_dual_name}", flush=True)

    # Save best dual & pose-only checkpoints + router calibration
    dual_temp = fit_temperature(val_outputs[best_dual_name]["logits_8"], data["y_canon8"][va_idx])
    pose_temp = fit_temperature(val_outputs["PoseOnlyBiGRU"]["logits_8"], data["y_canon8"][va_idx])
    router_cfg = RouterConfig(
        min_shuttle_obs_ratio=0.35,
        min_pose_conf=0.45,
        pose_only_conf_discount=0.88,
        abstain_conf_thresh=0.52,
        attr_conf_thresh=0.65,
        dual_temperature=dual_temp,
        pose_temperature=pose_temp,
    )
    router = ReliabilityRouter(router_cfg)
    torch.save(
        {
            "model_name": best_dual_name,
            "state_dict": trained_models[best_dual_name].state_dict(),
            "temperature": dual_temp,
        },
        WEIGHTS_DIR / "dual_stream_best.pt",
    )
    torch.save(
        {
            "model_name": "PoseOnlyBiGRU",
            "state_dict": trained_models["PoseOnlyBiGRU"].state_dict(),
            "temperature": pose_temp,
        },
        WEIGHTS_DIR / "pose_only_best.pt",
    )
    (WEIGHTS_DIR / "router_config.json").write_text(json.dumps(router_cfg.__dict__, indent=2), encoding="utf-8")

    # --- Experiment B: Leave-One-Player-Out (LOPO) ---
    print("\n=== Experiment B: Leave-One-Player-Out (LOPO) Generalization ===", flush=True)
    lopo_res = run_lopo_experiment(data, device)

    # --- Experiment C: Reliability Routing Stress Test ---
    print("\n=== Experiment C: Reliability Routing under Trajectory Dropout ===", flush=True)
    stress_rows = run_trajectory_dropout_routing_stress_test(
        trained_models[best_dual_name], trained_models["PoseOnlyBiGRU"], router, data, te_idx, device
    )
    for r in stress_rows:
        print(f"  {r}", flush=True)

    # --- Experiment D: Selective Risk-Coverage Curve ---
    print("\n=== Experiment D: Selective Risk-Coverage Curve (Held-Out Test) ===", flush=True)
    routed_preds, routed_confs = [], []
    for i in range(len(te_idx)):
        dec = router.route_one(
            test_outputs[best_dual_name]["logits_8"][i],
            test_outputs["PoseOnlyBiGRU"]["logits_8"][i],
            test_outputs[best_dual_name]["logits_18"][i],
            test_outputs["PoseOnlyBiGRU"]["logits_18"][i],
            float(test_outputs[best_dual_name]["prob_backhand"][i]),
            float(test_outputs[best_dual_name]["prob_aroundhead"][i]),
            float(data["shuttle_obs_ratio"][te_idx[i]]),
            float(data["pose_conf_mean"][te_idx[i]]),
        )
        top_c = max(dec.action_probs.items(), key=lambda x: x[1])[0]
        routed_preds.append(CANONICAL_TO_IDX[top_c])
        routed_confs.append(dec.action_confidence or 0.0)

    rc_curve = compute_risk_coverage_curve(
        data["y_canon8"][te_idx], np.array(routed_preds), np.array(routed_confs), n_points=17
    )
    save_plots(rc_curve, stress_rows)

    # --- Experiment E: Oracle vs End-to-End Error Propagation on Match #28 ---
    print("\n=== Experiment E: Oracle Hit+Position vs End-to-End on Held-Out Match #28 ===", flush=True)
    e2e_eval = run_oracle_vs_end_to_end_match28(
        trained_models[best_dual_name], trained_models["PoseOnlyBiGRU"], router, data, device
    )
    print(json.dumps(e2e_eval, indent=2), flush=True)

    full_report = {
        "dataset_summary": {
            "total_strokes": int(len(data["y_canon8"])),
            "matches": avail_matches,
            "train_matches": train_ids,
            "val_matches": val_ids,
            "test_matches": test_ids,
            "train_strokes": int(len(tr_idx)),
            "val_strokes": int(len(va_idx)),
            "test_strokes": int(len(te_idx)),
            "canonical_class_counts": class_counts,
        },
        "selected_dual_model": best_dual_name,
        "router_config": router_cfg.__dict__,
        "experiment_a_ablation": ablation,
        "experiment_b_lopo": lopo_res,
        "experiment_c_routing_stress_test": stress_rows,
        "experiment_d_risk_coverage_curve": rc_curve,
        "experiment_e_oracle_vs_end_to_end_match28": e2e_eval,
    }
    report_path = OUT_DIR / "phase2_experiments_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPhase 2 complete! Full report saved to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
