"""Stage 3: Factorized stroke classification, progressive neural models, and reliability routing."""

from bti.stage3_classifier.features import (
    CANONICAL_CLASSES,
    NUM_CANONICAL,
    RAW18_CLASSES,
    NUM_RAW18,
    WINDOW_LEN,
    POSE_DIM,
    TRAJ_DIM,
    extract_stroke_window_features,
)
from bti.stage3_classifier.models import (
    DualStreamBiGRU,
    LightweightDualTransformer,
    PoseOnlyBiGRU,
    TrajOnlyBiGRU,
)
from bti.stage3_classifier.router import (
    ReliabilityRouter,
    RouterConfig,
    RoutingDecision,
    compute_risk_coverage_curve,
)

__all__ = [
    "CANONICAL_CLASSES",
    "DualStreamBiGRU",
    "LightweightDualTransformer",
    "NUM_CANONICAL",
    "NUM_RAW18",
    "POSE_DIM",
    "PoseOnlyBiGRU",
    "RAW18_CLASSES",
    "ReliabilityRouter",
    "RouterConfig",
    "RoutingDecision",
    "TRAJ_DIM",
    "TrajOnlyBiGRU",
    "WINDOW_LEN",
    "compute_risk_coverage_curve",
    "extract_stroke_window_features",
]
