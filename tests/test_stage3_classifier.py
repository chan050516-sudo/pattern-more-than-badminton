"""Unit tests for Stage 3 feature extraction, neural models, and reliability routing."""

import numpy as np
import torch

from bti.stage3_classifier import (
    DualStreamBiGRU,
    LightweightDualTransformer,
    NUM_CANONICAL,
    NUM_RAW18,
    POSE_DIM,
    PoseOnlyBiGRU,
    ReliabilityRouter,
    RouterConfig,
    TRAJ_DIM,
    TrajOnlyBiGRU,
    WINDOW_LEN,
    compute_risk_coverage_curve,
    extract_stroke_window_features,
)


def test_feature_extraction_shapes_and_finite() -> None:
    kpts = np.ones((WINDOW_LEN, 17, 3), dtype=np.float32) * 0.9
    kpts[:, :, 0] = 640.0
    kpts[:, 5:7, 1] = 450.0
    kpts[:, 11:13, 1] = 510.0
    h_anc = np.tile(np.array([2.5, 10.0], dtype=np.float32), (WINDOW_LEN, 1))
    o_anc = np.tile(np.array([2.5, 3.0], dtype=np.float32), (WINDOW_LEN, 1))
    sh_xy = np.stack([np.linspace(600, 680, WINDOW_LEN), np.linspace(500, 300, WINDOW_LEN)], axis=1).astype(np.float32)
    sh_obs = np.ones(WINDOW_LEN, dtype=bool)
    sh_obs[15] = False  # missing hit frame

    xp, xt, xtab, qual = extract_stroke_window_features(kpts, h_anc, o_anc, sh_xy, sh_obs, hitter_is_bottom=True)
    assert xp.shape == (WINDOW_LEN, POSE_DIM)
    assert xt.shape == (WINDOW_LEN, TRAJ_DIM)
    assert xtab.ndim == 1 and len(xtab) == 67
    assert np.all(np.isfinite(xp)) and np.all(np.isfinite(xt)) and np.all(np.isfinite(xtab))
    assert xt[15, 9] == 0.0  # obs_mask strictly 0 on missing frame
    assert 0.9 < qual["shuttle_obs_ratio"] < 1.0


def test_all_four_neural_models_forward() -> None:
    xp = torch.randn(4, WINDOW_LEN, POSE_DIM)
    xt = torch.randn(4, WINDOW_LEN, TRAJ_DIM)
    xt[:, :, 9] = 1.0

    for model in (PoseOnlyBiGRU(), TrajOnlyBiGRU(), DualStreamBiGRU(), LightweightDualTransformer()):
        out = model(xp, xt)
        assert out["logits_8"].shape == (4, NUM_CANONICAL)
        assert out["logits_18"].shape == (4, NUM_RAW18)
        assert out["logit_backhand"].shape == (4,)
        assert out["logit_aroundhead"].shape == (4,)


def test_reliability_router_degrades_and_abstains() -> None:
    router = ReliabilityRouter(RouterConfig(min_shuttle_obs_ratio=0.35, min_pose_conf=0.45, abstain_conf_thresh=0.55))
    dual_l8 = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # smash
    pose_l8 = np.array([0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # drop
    l18 = np.zeros(NUM_RAW18, dtype=np.float32)

    # 1. Healthy both -> dual_stream
    d1 = router.route_one(dual_l8, pose_l8, l18, l18, 0.9, 0.1, shuttle_obs_ratio=0.80, pose_conf_mean=0.90)
    assert d1.modality_route == "dual_stream"
    assert d1.inference_status == "ACCEPTED"
    assert d1.canonical_action == "smash"
    assert d1.is_backhand is True and d1.is_aroundhead is False

    # 2. Missing shuttle -> degrades to pose_only
    d2 = router.route_one(dual_l8, pose_l8, l18, l18, 0.5, 0.5, shuttle_obs_ratio=0.10, pose_conf_mean=0.90)
    assert d2.modality_route == "pose_only"
    assert d2.canonical_action == "drop"
    assert d2.is_backhand == "UNKNOWN" and d2.is_aroundhead == "UNKNOWN"

    # 3. Low pose conf -> ABSTAIN
    d3 = router.route_one(dual_l8, pose_l8, l18, l18, 0.9, 0.1, shuttle_obs_ratio=0.90, pose_conf_mean=0.20)
    assert d3.modality_route == "abstained"
    assert d3.inference_status == "ABSTAIN"
    assert d3.canonical_action == "UNKNOWN"


def test_risk_coverage_curve_monotonic_trend() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, NUM_CANONICAL, size=200)
    conf = np.linspace(0.2, 0.99, 200)
    y_pred = y_true.copy()
    y_pred[:80] = (y_true[:80] + 1) % NUM_CANONICAL  # low-confidence errors
    curve = compute_risk_coverage_curve(y_true, y_pred, conf, n_points=5)
    assert len(curve) == 5
    assert curve[0]["selective_risk"] < curve[-1]["selective_risk"]
