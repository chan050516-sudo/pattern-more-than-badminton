"""Stage 3 Reliability Router, Temperature Calibration & Selective Risk-Coverage Analysis.

Implements Proposal v3.1 dynamic routing:
  - Both modalities healthy -> `dual_stream`
  - Shuttle trajectory missing/degraded -> gracefully degrade to `pose_only` with confidence discount
  - Both modalities unreliable OR low calibrated confidence / high uncertainty -> `ABSTAIN`
Also computes Selective Risk-Coverage curves & downstream action-distribution fidelity (L1 / KL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from bti.stage3_classifier.features import CANONICAL_CLASSES, NUM_CANONICAL, RAW18_CLASSES


@dataclass
class RouterConfig:
    min_shuttle_obs_ratio: float = 0.35
    min_pose_conf: float = 0.45
    pose_only_conf_discount: float = 0.88
    abstain_conf_thresh: float = 0.50
    attr_conf_thresh: float = 0.65  # below this -> is_backhand/is_aroundhead = "UNKNOWN"
    dual_temperature: float = 1.0
    pose_temperature: float = 1.0


@dataclass
class RoutingDecision:
    canonical_action: str
    raw_18_class_top1: str
    action_confidence: float | None
    action_probs: dict[str, float]
    prediction_entropy: float
    top1_top2_margin: float
    inference_status: Literal["ACCEPTED", "ABSTAIN"]
    modality_route: Literal["dual_stream", "pose_only", "abstained"]
    is_backhand: bool | Literal["UNKNOWN"]
    is_aroundhead: bool | Literal["UNKNOWN"]


def _entropy_and_margin(probs: np.ndarray) -> tuple[float, float]:
    p = np.clip(probs, 1e-9, 1.0)
    ent = float(-np.sum(p * np.log(p)))
    s = np.sort(probs)[::-1]
    margin = float(s[0] - s[1]) if len(s) >= 2 else float(s[0])
    return round(ent, 4), round(margin, 4)


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """Grid-search scalar temperature T in [0.4, 3.0] minimizing validation NLL."""
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.4, 3.0, 53):
        probs = softmax(val_logits / t, axis=-1)
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(val_targets)), val_targets], 1e-9, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


class ReliabilityRouter:
    """Routes each stroke event across dual_stream / pose_only / ABSTAIN using modality quality."""

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.cfg = config or RouterConfig()

    def route_one(
        self,
        dual_logits_8: np.ndarray,
        pose_logits_8: np.ndarray,
        dual_logits_18: np.ndarray,
        pose_logits_18: np.ndarray,
        bh_prob: float,
        ah_prob: float,
        shuttle_obs_ratio: float,
        pose_conf_mean: float,
    ) -> RoutingDecision:
        cfg = self.cfg

        # Attribute gating (outputs UNKNOWN when uncertain)
        def _gate_attr(p: float) -> bool | Literal["UNKNOWN"]:
            if p >= cfg.attr_conf_thresh:
                return True
            if (1.0 - p) >= cfg.attr_conf_thresh:
                return False
            return "UNKNOWN"

        is_bh = _gate_attr(bh_prob)
        is_ah = _gate_attr(ah_prob)

        # Severe pose degradation -> abstain immediately
        if pose_conf_mean < cfg.min_pose_conf:
            p_zero = softmax(pose_logits_8 / cfg.pose_temperature)
            ent, margin = _entropy_and_margin(p_zero)
            return RoutingDecision(
                canonical_action="UNKNOWN",
                raw_18_class_top1="UNKNOWN",
                action_confidence=None,
                action_probs={c: round(float(p_zero[i]), 4) for i, c in enumerate(CANONICAL_CLASSES)},
                prediction_entropy=ent,
                top1_top2_margin=margin,
                inference_status="ABSTAIN",
                modality_route="abstained",
                is_backhand="UNKNOWN",
                is_aroundhead="UNKNOWN",
            )

        # Modality routing based on shuttle trajectory observability
        if shuttle_obs_ratio < cfg.min_shuttle_obs_ratio:
            route: Literal["dual_stream", "pose_only"] = "pose_only"
            probs_8 = softmax(pose_logits_8 / cfg.pose_temperature)
            probs_18 = softmax(pose_logits_18 / cfg.pose_temperature)
            conf = float(np.max(probs_8)) * cfg.pose_only_conf_discount
        else:
            route = "dual_stream"
            probs_8 = softmax(dual_logits_8 / cfg.dual_temperature)
            probs_18 = softmax(dual_logits_18 / cfg.dual_temperature)
            conf = float(np.max(probs_8))

        ent, margin = _entropy_and_margin(probs_8)
        probs_dict = {c: round(float(probs_8[i]), 4) for i, c in enumerate(CANONICAL_CLASSES)}
        # Normalize rounding drift so sum is strictly 1.0000
        diff = round(1.0 - sum(probs_dict.values()), 4)
        top_idx = int(np.argmax(probs_8))
        probs_dict[CANONICAL_CLASSES[top_idx]] = round(max(0.0, probs_dict[CANONICAL_CLASSES[top_idx]] + diff), 4)

        if conf < cfg.abstain_conf_thresh:
            return RoutingDecision(
                canonical_action="UNKNOWN",
                raw_18_class_top1="UNKNOWN",
                action_confidence=round(conf, 4),
                action_probs=probs_dict,
                prediction_entropy=ent,
                top1_top2_margin=margin,
                inference_status="ABSTAIN",
                modality_route="abstained",
                is_backhand=is_bh,
                is_aroundhead=is_ah,
            )

        return RoutingDecision(
            canonical_action=CANONICAL_CLASSES[top_idx],
            raw_18_class_top1=RAW18_CLASSES[int(np.argmax(probs_18))],
            action_confidence=round(conf, 4),
            action_probs=probs_dict,
            prediction_entropy=ent,
            top1_top2_margin=margin,
            inference_status="ACCEPTED",
            modality_route=route,
            is_backhand=is_bh,
            is_aroundhead=is_ah,
        )


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    n_points: int = 17,
) -> list[dict]:
    """Sweep confidence threshold to produce the Selective Risk-Coverage curve + L1/KL fidelity."""
    n = len(y_true)
    if n == 0:
        return []

    # True class distribution over full set
    gt_dist = np.bincount(y_true, minlength=NUM_CANONICAL).astype(np.float64)
    gt_dist = gt_dist / max(1.0, gt_dist.sum())

    order = np.argsort(confidences)[::-1]
    coverages = np.linspace(0.20, 1.00, n_points)
    curve: list[dict] = []

    for cov in coverages:
        k = max(1, int(round(cov * n)))
        sel = order[:k]
        yt = y_true[sel]
        yp = y_pred[sel]
        acc = float((yt == yp).mean())
        risk = 1.0 - acc
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))

        # Compare predicted distribution on covered events vs GT distribution on covered events
        p_dist = np.bincount(yp, minlength=NUM_CANONICAL).astype(np.float64)
        p_dist = p_dist / max(1.0, p_dist.sum())
        gt_cov = np.bincount(yt, minlength=NUM_CANONICAL).astype(np.float64)
        gt_cov = gt_cov / max(1.0, gt_cov.sum())

        l1_vs_cov_gt = float(np.sum(np.abs(p_dist - gt_cov)))
        kl_vs_cov_gt = float(np.sum(np.where(gt_cov > 0, gt_cov * np.log((gt_cov + 1e-9) / (p_dist + 1e-9)), 0.0)))
        l1_vs_full_gt = float(np.sum(np.abs(p_dist - gt_dist)))

        curve.append(
            {
                "target_coverage": round(float(cov), 3),
                "actual_coverage": round(k / n, 4),
                "conf_threshold": round(float(confidences[sel[-1]]), 4),
                "n_accepted": k,
                "accuracy": round(acc, 4),
                "selective_risk": round(risk, 4),
                "macro_f1": round(mf1, 4),
                "dist_l1_vs_covered_gt": round(l1_vs_cov_gt, 4),
                "dist_kl_vs_covered_gt": round(kl_vs_cov_gt, 4),
                "dist_l1_vs_full_gt": round(l1_vs_full_gt, 4),
            }
        )
    return curve
