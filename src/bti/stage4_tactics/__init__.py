"""Stage 4: Deterministic Tactical Analytics, Conditional Transition Matrices & Auditable Pattern Engine."""

from bti.stage4_tactics.engine import (
    TacticalFilterConfig,
    analyze_tactical_ir,
    compute_oracle_vs_e2e_transition_fidelity,
    filter_clean_events,
)
from bti.stage4_tactics.patterns import extract_tactical_patterns
from bti.stage4_tactics.reports import export_tactical_report

__all__ = [
    "TacticalFilterConfig",
    "analyze_tactical_ir",
    "compute_oracle_vs_e2e_transition_fidelity",
    "export_tactical_report",
    "extract_tactical_patterns",
    "filter_clean_events",
]
