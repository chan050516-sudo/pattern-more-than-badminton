"""Stage 4b Pydantic v2 Brief Contracts (Vertex AI Schema-Compatible) & Deterministic Citation Verifier.

Design invariants:
  - ZERO `dict[str, ...]` fields in any Pydantic model sent as Vertex AI `response_schema`
    (prevents `additionalProperties` rejection on Vertex AI Structured Output).
  - Every `evidence_ref` (`"R{rally_id}·S{stroke_index}"`) is deterministically checked
    against BOTH the compressed input whitelist AND the source `match_tactical_ir.json`.
  - Semantic grounding checks:
      * Multi-tag citation preservation (`codes: list[str]`) so co-occurring patterns &
        terminal outcomes on the same stroke never overwrite each other.
      * Player-profile actor consistency (`player_profiles.P1/P2` cannot cite the other
        player's self-execution stroke as their own).
      * Finding-to-citation topical alignment (findings citing `TERMINAL_LOSS_UNATTRIBUTED`
        or specific high-support pattern codes must cite matching whitelist refs; non-boundary
        findings cannot rely exclusively on `low_support` refs).
      * Deterministic `KF-01..KF-0N` ID normalization.
  - Resolves exact `(frame, timestamp_sec)` for every verified ref so the frontend `REPORT`
    tab can seek directly with zero client-side guesswork.
  - Enforces OOD reliability-tier disclosure (`OOD_DEGRADED` when `clean_coverage < 0.60`
    or `abstain_rate > 0.20`) and bans misrepresenting `TERMINAL_LOSS_UNATTRIBUTED` as
    an "unforced error".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument

ReliabilityTier = Literal["HIGH", "MODERATE", "OOD_DEGRADED"]
FindingCategory = Literal[
    "OFFENSE",
    "PRESSURE_CONTROL",
    "DEFENSE_RECOVERY",
    "SCORING_CAUSALITY",
    "RELIABILITY_BOUNDARY",
]

_REF_RE = re.compile(r"^R(\d+)[·.\-:\s]+S(\d+)$")
_BANNED_UNFORCED_RE = re.compile(r"\b(?:unforced|non[- ]forced)\s+errors?\b", re.IGNORECASE)

# Pattern codes whose actor is strictly one specific player (used for player-profile alignment)
SELF_EXECUTION_PATTERN_CODES: frozenset[str] = frozenset(
    {
        "DEFENSIVE_SCRAMBLE",
        "AROUNDHEAD_ATTACK",
        "BACKHAND_EXECUTION",
        "HIGH_CLEAR_RESET",
        "OFFENSIVE_PRESSURE",
        "SMASH_AND_FOLLOW",
        "BACKHAND_SIDE_PINNING",
        "NET_DOMINANCE_FORCED_LIFT",
        "FRONT_BACK_STRETCH",
        "CROSS_COURT_PULL",
        "TEMPO_ACCELERATION",
        "CLEAR_DROP_SMASH_SETUP",
    }
)

# Canonical topic keywords -> whitelist code for finding-level topical verification
_TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "TERMINAL_LOSS_UNATTRIBUTED": re.compile(
        r"\bTERMINAL_LOSS_UNATTRIBUTED\b|\bunattributed\s+terminal\s+loss", re.IGNORECASE
    ),
    "SMASH_AND_FOLLOW": re.compile(r"\bSMASH_AND_FOLLOW\b|\bsmash[- ]and[- ]follow\b", re.IGNORECASE),
    "BACKHAND_SIDE_PINNING": re.compile(
        r"\bBACKHAND_SIDE_PINNING\b|\bbackhand[- ]side\s+pinning\b", re.IGNORECASE
    ),
    "DEFENSIVE_SCRAMBLE": re.compile(r"\bDEFENSIVE_SCRAMBLE\b|\bdefensive\s+scramble", re.IGNORECASE),
    "HIGH_CLEAR_RESET": re.compile(r"\bHIGH_CLEAR_RESET\b|\bhigh\s+clear\s+reset", re.IGNORECASE),
    "AROUNDHEAD_ATTACK": re.compile(r"\bAROUNDHEAD_ATTACK\b|\baround[- ]the[- ]head\b", re.IGNORECASE),
    "OFFENSIVE_PRESSURE": re.compile(r"\bOFFENSIVE_PRESSURE\b", re.IGNORECASE),
    "NET_DOMINANCE_FORCED_LIFT": re.compile(r"\bNET_DOMINANCE_FORCED_LIFT\b", re.IGNORECASE),
    "FRONT_BACK_STRETCH": re.compile(r"\bFRONT_BACK_STRETCH\b", re.IGNORECASE),
    "CROSS_COURT_PULL": re.compile(r"\bCROSS_COURT_PULL\b", re.IGNORECASE),
}


class AuditDisclosure(BaseModel):
    clean_coverage: float = Field(..., ge=0.0, le=1.0)
    abstain_rate: float = Field(..., ge=0.0, le=1.0)
    reliability_tier: ReliabilityTier
    disclosure_text: str = Field(..., min_length=10)


class TacticalFinding(BaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=3)
    category: FindingCategory
    claim: str = Field(..., min_length=10)
    metric_basis: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    caveat: str | None = None


class PlayerTacticalProfile(BaseModel):
    player_id: Literal["P1", "P2"]
    player_name: str = Field(..., min_length=1)
    dominant_patterns: list[str] = Field(default_factory=list)
    vulnerabilities: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class PlayerProfiles(BaseModel):
    """Explicit P1/P2 fields — avoids `dict[str, ...]` for Vertex AI response_schema compatibility."""

    P1: PlayerTacticalProfile
    P2: PlayerTacticalProfile


class LLMTacticalBriefResponse(BaseModel):
    """Exact Pydantic v2 schema passed to Vertex AI Structured Output (`response_schema`)."""

    audit_disclosure: AuditDisclosure
    executive_summary: str = Field(..., min_length=20)
    key_findings: list[TacticalFinding] = Field(..., min_length=3, max_length=6)
    player_profiles: PlayerProfiles
    suppressed_or_low_support_topics: list[str] = Field(default_factory=list)


class ResolvedCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str
    rally_id: int = Field(..., ge=1)
    stroke_index: int = Field(..., ge=1)
    frame: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    hitter: str
    action: str
    code: str | None = None
    codes: list[str] = Field(default_factory=list)


class VerificationMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    all_citations_verified: bool
    invalid_refs_stripped: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0, le=1)
    model_name: str = Field(..., min_length=1)
    generated_at: str = Field(..., min_length=1)


class TacticalBriefDocument(BaseModel):
    """Final verified `tactical_brief.json` consumed read-only by the `viewer/` REPORT tab."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["bti-brief-v1"] = "bti-brief-v1"
    match_id: str = Field(..., min_length=1)
    audit_disclosure: AuditDisclosure
    executive_summary: str
    key_findings: list[TacticalFinding]
    player_profiles: PlayerProfiles
    suppressed_or_low_support_topics: list[str]
    resolved_citations: list[ResolvedCitation] = Field(default_factory=list)
    verification_meta: VerificationMeta


def compute_expected_reliability_tier(clean_coverage: float, abstain_rate: float) -> ReliabilityTier:
    if clean_coverage < 0.60 or abstain_rate > 0.20:
        return "OOD_DEGRADED"
    if clean_coverage >= 0.70 and abstain_rate <= 0.10:
        return "HIGH"
    return "MODERATE"


def normalize_ref(raw: str) -> str | None:
    """Normalize `"R22·S6"` (or minor punctuation variants like `"R22.S6"`) into `"R22·S6"`."""
    m = _REF_RE.match(raw.strip())
    if not m:
        return None
    return f"R{int(m.group(1))}·S{int(m.group(2))}"


def _build_ir_stroke_index(ir_doc: TacticalIRDocument) -> dict[str, StrokeEvent]:
    return {f"R{ev.rally_id}·S{ev.stroke_index}": ev for ev in ir_doc.events}


def assert_schema_has_no_additional_properties(
    model_cls: type[BaseModel],
    *,
    allow_false: bool = False,
) -> None:
    """Guardrail verifying Vertex AI Structured Output compatibility (no additionalProperties keys)."""
    schema = model_cls.model_json_schema()

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if "additionalProperties" in node:
                ap = node["additionalProperties"]
                if not (allow_false and ap is False):
                    raise ValueError(
                        f"Vertex AI incompatible additionalProperties at {path}: additionalProperties={ap!r}"
                    )
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(schema, model_cls.__name__)


def _ref_codes(wl_meta: dict[str, Any]) -> list[str]:
    codes = wl_meta.get("codes")
    if isinstance(codes, list) and codes:
        return [str(c) for c in codes]
    single = wl_meta.get("code")
    return [str(single)] if single else []


def _ref_actors(wl_meta: dict[str, Any], ev: StrokeEvent) -> set[str]:
    actors: set[str] = set()
    abc = wl_meta.get("actors_by_code")
    if isinstance(abc, dict):
        for vals in abc.values():
            if isinstance(vals, (list, set, tuple)):
                actors.update(str(v) for v in vals)
            elif vals:
                actors.add(str(vals))
    if not actors:
        actors.add(ev.observed.hitter_player_id)
    return actors


def _ref_is_only_low_support(wl_meta: dict[str, Any]) -> bool:
    if "has_high_support" in wl_meta:
        return not bool(wl_meta["has_high_support"])
    return False


@dataclass
class VerificationResult:
    ok: bool
    retryable_errors: list[str]
    document: TacticalBriefDocument | None
    invalid_refs_stripped: list[str]


def verify_and_compile_brief(
    raw_json_text: str,
    *,
    ir_doc: TacticalIRDocument,
    whitelist_refs: dict[str, dict[str, Any]],
    clean_coverage: float,
    abstain_rate: float,
    model_name: str,
    retry_count: int = 0,
    finalize_on_error: bool = False,
) -> VerificationResult:
    """Deterministically validate LLM JSON against schema, whitelist, IR, and semantic alignment."""
    try:
        parsed = LLMTacticalBriefResponse.model_validate_json(raw_json_text)
    except ValidationError as exc:
        return VerificationResult(
            ok=False,
            retryable_errors=[f"Pydantic schema validation failed: {exc}"],
            document=None,
            invalid_refs_stripped=[],
        )

    ir_index = _build_ir_stroke_index(ir_doc)
    expected_tier = compute_expected_reliability_tier(clean_coverage, abstain_rate)
    retryable_errors: list[str] = []
    invalid_stripped: list[str] = []
    used_valid_refs: dict[str, ResolvedCitation] = {}

    # Pre-index available whitelist refs by code so error messages can guide single retry precisely
    refs_by_code: dict[str, list[str]] = {}
    any_high_support_in_wl = False
    for ref_key, meta in whitelist_refs.items():
        if not _ref_is_only_low_support(meta):
            any_high_support_in_wl = True
        for code in _ref_codes(meta):
            refs_by_code.setdefault(code, []).append(ref_key)

    def _register_resolved(norm: str) -> None:
        if norm in used_valid_refs:
            return
        ev = ir_index[norm]
        wl_meta = whitelist_refs[norm]
        codes = _ref_codes(wl_meta)
        used_valid_refs[norm] = ResolvedCitation(
            ref=norm,
            rally_id=ev.rally_id,
            stroke_index=ev.stroke_index,
            frame=ev.timing.hit_frame,
            timestamp_sec=round(float(ev.timing.timestamp_sec), 3),
            hitter=ev.observed.hitter_player_id,
            action=ev.inferred.canonical_action,
            code=codes[0] if codes else wl_meta.get("code"),
            codes=codes,
        )

    def _check_refs(
        refs: list[str],
        context_label: str,
        *,
        require_non_empty: bool,
        required_player: str | None = None,
    ) -> list[str]:
        valid_out: list[str] = []
        seen: set[str] = set()
        for raw_r in refs:
            norm = normalize_ref(raw_r)
            if norm is None or norm not in whitelist_refs or norm not in ir_index:
                invalid_stripped.append(raw_r)
                retryable_errors.append(
                    f"{context_label}: citation {raw_r!r} is NOT in the allowed input whitelist or IR."
                )
                continue
            if norm in seen:
                continue
            wl_meta = whitelist_refs[norm]
            ev = ir_index[norm]
            codes = _ref_codes(wl_meta)

            # Semantic Guard 1: player_profiles actor ownership check
            if required_player is not None:
                actors = _ref_actors(wl_meta, ev)
                self_exec_only = bool(codes) and all(c in SELF_EXECUTION_PATTERN_CODES for c in codes)
                if (
                    self_exec_only
                    and required_player not in actors
                    and "ALL" not in actors
                    and ev.observed.hitter_player_id != required_player
                ):
                    invalid_stripped.append(raw_r)
                    retryable_errors.append(
                        f"{context_label}: citation {norm!r} belongs to actor(s) {sorted(actors)} "
                        f"(codes={codes}), NOT {required_player}. Cite a {required_player} stroke instead."
                    )
                    continue

            seen.add(norm)
            valid_out.append(norm)
            _register_resolved(norm)

        if require_non_empty and not valid_out:
            retryable_errors.append(f"{context_label}: must contain at least 1 verified whitelist citation.")
        return valid_out[:4]

    # 1. Verify findings' citations, topical alignment, low-support misuse & banned phrasing
    cleaned_findings: list[TacticalFinding] = []
    for idx, f in enumerate(parsed.key_findings, start=1):
        norm_id = f"KF-{idx:02d}"
        if _BANNED_UNFORCED_RE.search(f.claim) or _BANNED_UNFORCED_RE.search(f.title):
            retryable_errors.append(
                f"Finding {norm_id}: banned term 'unforced error' detected; "
                "TERMINAL_LOSS_UNATTRIBUTED must never be called an unforced error."
            )
        v_refs = _check_refs(f.evidence_refs, f"Finding {norm_id}", require_non_empty=True)

        if v_refs:
            cited_codes: set[str] = set()
            for r in v_refs:
                cited_codes.update(_ref_codes(whitelist_refs[r]))

            # Semantic Guard 2: non-RELIABILITY_BOUNDARY finding must not rely ONLY on low-support refs
            if (
                any_high_support_in_wl
                and f.category != "RELIABILITY_BOUNDARY"
                and all(_ref_is_only_low_support(whitelist_refs[r]) for r in v_refs)
            ):
                retryable_errors.append(
                    f"Finding {norm_id} ({f.category}): all cited refs {v_refs} belong exclusively to "
                    "low-support (n < 10) patterns. Cite matching high-support pattern, transition, or outcome refs."
                )

            # Semantic Guard 3: explicit topic-to-citation alignment
            combined_text = f"{f.title} {f.claim} {' '.join(f.metric_basis)}"
            mentioned_available_codes: list[str] = []
            for topic_code, pat in _TOPIC_PATTERNS.items():
                if pat.search(combined_text) and topic_code in refs_by_code:
                    mentioned_available_codes.append(topic_code)

            # If TERMINAL_LOSS_UNATTRIBUTED is explicitly discussed & available in whitelist, require a matching ref
            if (
                "TERMINAL_LOSS_UNATTRIBUTED" in mentioned_available_codes
                and "TERMINAL_LOSS_UNATTRIBUTED" not in cited_codes
            ):
                avail = sorted(refs_by_code["TERMINAL_LOSS_UNATTRIBUTED"])[:4]
                retryable_errors.append(
                    f"Finding {norm_id}: discusses TERMINAL_LOSS_UNATTRIBUTED but none of {v_refs} is tagged "
                    f"TERMINAL_LOSS_UNATTRIBUTED. Available whitelist refs: {avail}."
                )
            elif (
                mentioned_available_codes
                and f.category != "RELIABILITY_BOUNDARY"
                and not any(c in cited_codes for c in mentioned_available_codes)
            ):
                suggestions = {c: sorted(refs_by_code[c])[:3] for c in mentioned_available_codes[:3]}
                retryable_errors.append(
                    f"Finding {norm_id}: mentions {mentioned_available_codes} but cited refs {v_refs} "
                    f"carry codes {sorted(cited_codes)}. Cite matching refs from: {suggestions}."
                )

        cleaned_findings.append(f.model_copy(update={"id": norm_id, "evidence_refs": v_refs}))

    if _BANNED_UNFORCED_RE.search(parsed.executive_summary):
        retryable_errors.append("executive_summary: banned term 'unforced error' detected.")

    # 2. Verify player profiles' citations with strict actor ownership check
    p1_refs = _check_refs(
        parsed.player_profiles.P1.evidence_refs,
        "player_profiles.P1",
        require_non_empty=False,
        required_player="P1",
    )
    p2_refs = _check_refs(
        parsed.player_profiles.P2.evidence_refs,
        "player_profiles.P2",
        require_non_empty=False,
        required_player="P2",
    )
    cleaned_profiles = PlayerProfiles(
        P1=parsed.player_profiles.P1.model_copy(update={"evidence_refs": p1_refs}),
        P2=parsed.player_profiles.P2.model_copy(update={"evidence_refs": p2_refs}),
    )

    # 3. Verify mandatory reliability_tier & audit numbers
    if expected_tier == "OOD_DEGRADED" and parsed.audit_disclosure.reliability_tier != "OOD_DEGRADED":
        retryable_errors.append(
            f"audit_disclosure.reliability_tier must be 'OOD_DEGRADED' when "
            f"clean_coverage={clean_coverage:.3f} (<0.60) or abstain_rate={abstain_rate:.3f} (>0.20)."
        )

    if retryable_errors and not finalize_on_error:
        return VerificationResult(
            ok=False,
            retryable_errors=retryable_errors,
            document=None,
            invalid_refs_stripped=list(dict.fromkeys(invalid_stripped)),
        )

    # Finalize deterministically: clamp audit numbers & reliability_tier to exact ground facts,
    # normalize finding IDs (KF-01..KF-0N), sanitize residual banned wording, and record stripped refs.
    fixed_disclosure = parsed.audit_disclosure.model_copy(
        update={
            "clean_coverage": round(float(clean_coverage), 4),
            "abstain_rate": round(float(abstain_rate), 4),
            "reliability_tier": expected_tier,
        }
    )
    sanitized_summary = _BANNED_UNFORCED_RE.sub("unattributed terminal loss", parsed.executive_summary)
    sanitized_findings = [
        f.model_copy(
            update={
                "title": _BANNED_UNFORCED_RE.sub("unattributed terminal loss", f.title),
                "claim": _BANNED_UNFORCED_RE.sub("unattributed terminal loss", f.claim),
            }
        )
        for f in cleaned_findings
    ]

    # Recompute used citations from finalized surviving refs only
    surviving_refs: set[str] = set()
    for f in sanitized_findings:
        surviving_refs.update(f.evidence_refs)
    surviving_refs.update(cleaned_profiles.P1.evidence_refs)
    surviving_refs.update(cleaned_profiles.P2.evidence_refs)

    final_resolved = [
        used_valid_refs[r] for r in sorted(surviving_refs) if r in used_valid_refs
    ]
    final_resolved.sort(key=lambda c: (c.rally_id, c.stroke_index))

    dedup_stripped = list(dict.fromkeys(invalid_stripped))
    all_verified = len(dedup_stripped) == 0 and all(len(f.evidence_refs) > 0 for f in sanitized_findings)
    doc = TacticalBriefDocument(
        schema_version="bti-brief-v1",
        match_id=ir_doc.pipeline_metadata.match_id,
        audit_disclosure=fixed_disclosure,
        executive_summary=sanitized_summary,
        key_findings=sanitized_findings,
        player_profiles=cleaned_profiles,
        suppressed_or_low_support_topics=list(parsed.suppressed_or_low_support_topics),
        resolved_citations=final_resolved,
        verification_meta=VerificationMeta(
            all_citations_verified=all_verified,
            invalid_refs_stripped=dedup_stripped,
            retry_count=retry_count,
            model_name=model_name,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    return VerificationResult(
        ok=all_verified,
        retryable_errors=retryable_errors,
        document=doc,
        invalid_refs_stripped=dedup_stripped,
    )
