"""Stage 4: Deterministic Tactical Analytics, Conditional Transition Matrices & Auditable Pattern Engine."""

from bti.stage4_tactics.engine import (
    TacticalFilterConfig,
    analyze_tactical_ir,
    compute_oracle_vs_e2e_transition_fidelity,
    filter_clean_events,
)
from bti.stage4_tactics.outcomes import (
    OutcomeClassificationConfig,
    classify_rally_outcomes,
    is_clutch_point,
    is_game_point,
)
from bti.stage4_tactics.patterns import extract_tactical_patterns
from bti.stage4_tactics.reports import export_tactical_report

__all__ = [
    "OutcomeClassificationConfig",
    "TacticalFilterConfig",
    "analyze_tactical_ir",
    "classify_rally_outcomes",
    "compute_oracle_vs_e2e_transition_fidelity",
    "export_tactical_report",
    "extract_tactical_patterns",
    "filter_clean_events",
    "is_clutch_point",
    "is_game_point",
]
