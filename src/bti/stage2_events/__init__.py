"""Stage 2: Probabilistic hit detection, non-destructive rule validation, and v3.1.1 IR compilation."""

from bti.stage2_events.compiler import compile_match_tactical_ir
from bti.stage2_events.hit_detector import DetectedHit, HitDetectorConfig, detect_segment_hits
from bti.stage2_events.validator import validate_rally_events

__all__ = [
    "DetectedHit",
    "HitDetectorConfig",
    "compile_match_tactical_ir",
    "detect_segment_hits",
    "validate_rally_events",
]
