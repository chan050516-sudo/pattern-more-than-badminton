"""Stage 2.5: Non-destructive broadcast scoreboard OCR & BWF 21-point scoring FSM."""

from bti.stage25_scoreboard.fsm import (
    RallyScoreResult,
    RallyWindowInput,
    WindowScoreObservation,
    game_winner_of_score,
    is_valid_bwf_score,
    run_scoring_fsm,
)
from bti.stage25_scoreboard.identity import (
    IdentityBinding,
    resolve_row_to_player,
    score_name_match,
)
from bti.stage25_scoreboard.ocr import (
    FrameScoreReading,
    ScoreboardOCRReader,
    parse_score_cell_text,
    vote_window_readings,
)
from bti.stage25_scoreboard.pipeline import (
    align_hitter_ids_with_serve_rule,
    enrich_ir_with_scoreboard,
)
from bti.stage25_scoreboard.roi import (
    ROI_PRESETS,
    RallySamplePlan,
    ScoreboardROIConfig,
    build_mid_rally_fallback_timestamps,
    build_rally_sample_plans,
    load_roi_config,
)

__all__ = [
    "FrameScoreReading",
    "IdentityBinding",
    "ROI_PRESETS",
    "RallySamplePlan",
    "RallyScoreResult",
    "RallyWindowInput",
    "ScoreboardOCRReader",
    "ScoreboardROIConfig",
    "WindowScoreObservation",
    "align_hitter_ids_with_serve_rule",
    "build_mid_rally_fallback_timestamps",
    "build_rally_sample_plans",
    "enrich_ir_with_scoreboard",
    "game_winner_of_score",
    "is_valid_bwf_score",
    "load_roi_config",
    "parse_score_cell_text",
    "resolve_row_to_player",
    "run_scoring_fsm",
    "score_name_match",
    "vote_window_readings",
]
