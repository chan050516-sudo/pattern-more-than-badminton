"""Stage 4: Deterministic Tactical Analytics, Conditional Transition Matrices & Auditable Pattern Engine."""

from bti.stage4_tactics.brief_generator import (
    MAX_PAYLOAD_BYTES,
    SYSTEM_INSTRUCTION,
    VertexAIGenAIProvider,
    build_prompt_payload,
    generate_verified_tactical_brief,
    load_vertex_env,
)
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
from bti.stage4_tactics.verifier import (
    AuditDisclosure,
    LLMTacticalBriefResponse,
    PlayerProfiles,
    PlayerTacticalProfile,
    ResolvedCitation,
    TacticalBriefDocument,
    TacticalFinding,
    VerificationMeta,
    assert_schema_has_no_additional_properties,
    compute_expected_reliability_tier,
    normalize_ref,
    verify_and_compile_brief,
)

__all__ = [
    "AuditDisclosure",
    "LLMTacticalBriefResponse",
    "MAX_PAYLOAD_BYTES",
    "OutcomeClassificationConfig",
    "PlayerProfiles",
    "PlayerTacticalProfile",
    "ResolvedCitation",
    "SYSTEM_INSTRUCTION",
    "TacticalBriefDocument",
    "TacticalFilterConfig",
    "TacticalFinding",
    "VerificationMeta",
    "VertexAIGenAIProvider",
    "analyze_tactical_ir",
    "assert_schema_has_no_additional_properties",
    "build_prompt_payload",
    "classify_rally_outcomes",
    "compute_expected_reliability_tier",
    "compute_oracle_vs_e2e_transition_fidelity",
    "export_tactical_report",
    "extract_tactical_patterns",
    "filter_clean_events",
    "generate_verified_tactical_brief",
    "is_clutch_point",
    "is_game_point",
    "load_vertex_env",
    "normalize_ref",
    "verify_and_compile_brief",
]
