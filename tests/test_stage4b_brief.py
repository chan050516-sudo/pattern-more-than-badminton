"""Unit tests for Stage 4b Constrained Tactical Brief Compiler & Deterministic Verifier.

100% offline with Mock Provider — ZERO network calls and ZERO GCP credentials required.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from bti.schemas.tactical_ir import (
    AuditRecord,
    EventTiming,
    ExecutionAttributes,
    InferredSemantics,
    ModelVersions,
    ObjectiveAnalytics,
    ObservedFacts,
    PipelineMetadata,
    PlayerInfo,
    RallyContext,
    StrokeEvent,
    TacticalIRDocument,
)
from bti.stage4_tactics import (
    MAX_PAYLOAD_BYTES,
    LLMTacticalBriefResponse,
    TacticalBriefDocument,
    analyze_tactical_ir,
    assert_schema_has_no_additional_properties,
    build_prompt_payload,
    extract_tactical_patterns,
    generate_verified_tactical_brief,
    load_vertex_env,
)


def _make_synthetic_ir(
    *,
    clean_rallies: int = 8,
    abstain_rallies: int = 0,
    with_scoreboard: bool = True,
) -> TacticalIRDocument:
    events: list[StrokeEvent] = []
    frame = 100
    actions = ["serve", "net", "lift", "smash"]
    for r in range(1, clean_rallies + abstain_rallies + 1):
        is_abs_rally = r > clean_rallies
        winner = "P1" if (r % 2 == 1) else "P2"
        sb_before = {"P1": (r - 1) // 2, "P2": (r - 1) - (r - 1) // 2}
        sb_after = dict(sb_before)
        sb_after[winner] += 1
        for s in range(1, 5):
            hitter = "P1" if (s % 2 == 1) else "P2"
            act = actions[(s - 1) % len(actions)]
            is_abs = is_abs_rally
            events.append(
                StrokeEvent(
                    rally_id=r,
                    stroke_index=s,
                    rally_status="COMPLETE",
                    timing=EventTiming(
                        hit_frame=frame,
                        pts=frame * 3000,
                        timestamp_sec=round(frame / 30.0, 3),
                        input_frame_range=(max(0, frame - 8), frame + 8),
                    ),
                    rally_context=RallyContext(
                        game_number=1 if with_scoreboard else None,
                        score_before=sb_before if with_scoreboard else None,
                        score_after=sb_after if with_scoreboard else None,
                        rally_winner=winner if with_scoreboard else "UNKNOWN",
                        score_confidence=0.95 if with_scoreboard else None,
                        score_sync_flags=[],
                        is_rally_ending_stroke=(s == 4),
                    ),
                    observed=ObservedFacts(
                        hitter_candidate="player_bottom" if hitter == "P1" else "player_top",
                        hitter_player_id=hitter,
                        hitter_court_anchor_m=(2.5, 10.5) if hitter == "P1" else (2.5, 2.5),
                        opponent_court_anchor_m=(2.5, 2.5) if hitter == "P1" else (2.5, 10.5),
                        anchor_uncertainty_flag=False,
                        shuttle_state_at_hit="OBSERVED",
                        shuttle_observed_ratio_window=0.92,
                        pose_confidence_mean=0.88,
                        observed_2d_motion_px_per_frame=18.0,
                        contact_height_rel="above_shoulder" if act in ("smash", "clear") else "mid_body",
                        shuttle_2d_launch_angle_deg=-32.0 if act == "smash" else 42.0,
                        shuttle_exited_top_frame=(act == "lift"),
                        estimated_interception_zone="back_left" if s == 4 else "front_center",
                    ),
                    inferred=InferredSemantics(
                        canonical_action="UNKNOWN" if is_abs else act,
                        raw_18_class_top1="UNKNOWN" if is_abs else act,
                        action_confidence=0.32 if is_abs else 0.91,
                        action_probs={"smash": 0.91, "drop": 0.06, "net": 0.03} if not is_abs else None,
                        prediction_entropy=0.35,
                        top1_top2_margin=0.85,
                        execution=ExecutionAttributes(
                            is_aroundhead=(act == "smash"),
                            is_backhand=(act == "net"),
                        ),
                        modality_route="abstained" if is_abs else "dual_stream",
                        inference_status="ABSTAIN" if is_abs else "ACCEPTED",
                    ),
                    analytics=ObjectiveAnalytics(
                        stroke_to_stroke_interval_sec=0.85 if s > 1 else "UNKNOWN",
                        shot_direction="cross_court",
                        opponent_displacement_m=1.8,
                        distance_to_geometric_center_m=1.4,
                        hitter_speed_at_hit_mps=1.2,
                        opponent_vel_pre_hit_mps=(0.3, 0.2),
                        opponent_vel_post_hit_mps=(-0.4, -0.3),
                    ),
                    audit=AuditRecord(
                        requires_human_review=is_abs,
                        rule_conflict_flags=["INFERENCE_ABSTAIN"] if is_abs else [],
                    ),
                )
            )
            frame += 25
        frame += 150

    return TacticalIRDocument(
        pipeline_metadata=PipelineMetadata(
            match_id="synthetic_stage4b_match",
            time_base="1/90000",
            homography_calibration_version="test_v1",
            models=ModelVersions(pose="yolo8m", shuttle="tracknetv3", stroke_classifier="bigru"),
            players={
                "P1": PlayerInfo(name="Player One", handedness="R"),
                "P2": PlayerInfo(name="Player Two", handedness="L"),
            },
            scoreboard_audit={"games_detected": 1} if with_scoreboard else None,
        ),
        events=events,
    )


def _valid_brief_json(
    refs: list[str],
    *,
    tier: str = "HIGH",
    clean_cov: float = 1.0,
    abstain_rate: float = 0.0,
    claim_override: str | None = None,
) -> str:
    r0 = refs[0]
    r1 = refs[min(1, len(refs) - 1)]
    r2 = refs[min(2, len(refs) - 1)]
    obj = {
        "audit_disclosure": {
            "clean_coverage": clean_cov,
            "abstain_rate": abstain_rate,
            "reliability_tier": tier,
            "disclosure_text": "Grounded strictly in audited Stage 4a telemetry and verified stroke citations.",
        },
        "executive_summary": (
            "Across the audited clean stroke subset, P1 and P2 traded net exchanges into overhead attacks. "
            "All tactical statements remain bounded by verified event coverage and sample sizes."
        ),
        "key_findings": [
            {
                "id": "F1",
                "title": "Overhead Smash Attack Volume",
                "category": "OFFENSE",
                "claim": claim_override
                or "P2 converted overhead attack sequences following mid-rally lifts across the audited subset.",
                "metric_basis": ["clean_coverage: 100.0%", "smash actions observed"],
                "evidence_refs": [r0],
                "caveat": None,
            },
            {
                "id": "F2",
                "title": "Forecourt Net Control",
                "category": "PRESSURE_CONTROL",
                "claim": "Repeated forecourt net exchanges forced high lift recoveries from both sides.",
                "metric_basis": ["net -> lift sequence observed"],
                "evidence_refs": [r1],
                "caveat": None,
            },
            {
                "id": "F3",
                "title": "Audit Reliability Envelope",
                "category": "RELIABILITY_BOUNDARY",
                "claim": "Low-support categories with n < 10 were withheld from definitive tactical claims.",
                "metric_basis": ["support_n threshold: 10"],
                "evidence_refs": [r2],
                "caveat": "Small synthetic rally sample (n < 10).",
            },
        ],
        "player_profiles": {
            "P1": {
                "player_id": "P1",
                "player_name": "Player One",
                "dominant_patterns": ["Forecourt net pressure"],
                "vulnerabilities": ["Exposed to deep backhand lifts"],
                "evidence_refs": [],
            },
            "P2": {
                "player_id": "P2",
                "player_name": "Player Two",
                "dominant_patterns": ["Overhead smash follow-up"],
                "vulnerabilities": ["Tight net exchanges"],
                "evidence_refs": [],
            },
        },
        "suppressed_or_low_support_topics": ["rush (n < 10)", "low-support depth transitions"],
    }
    return json.dumps(obj)


class _ScriptedMockProvider:
    model_name = "mock-gemini-2.5-flash"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system_instruction: str, user_prompt: str) -> str:
        self.calls.append((system_instruction, user_prompt))
        if not self._responses:
            raise AssertionError("Mock provider called more times than expected!")
        return self._responses.pop(0)


def test_vertex_schema_has_no_freeform_dicts_and_converts_via_google_genai():
    assert_schema_has_no_additional_properties(LLMTacticalBriefResponse)
    assert_schema_has_no_additional_properties(TacticalBriefDocument, allow_false=True)

    # Verify offline google-genai GenerateContentConfig + _transformers.t_schema (vertexai=True)
    # emit ZERO additional_properties keys anywhere in the serialized Vertex AI schema.
    from types import SimpleNamespace
    from google.genai import _transformers, types

    cfg = types.GenerateContentConfig(
        system_instruction="test",
        response_mime_type="application/json",
        response_schema=LLMTacticalBriefResponse,
        temperature=0.2,
    )
    assert cfg.response_schema is LLMTacticalBriefResponse
    converted = _transformers.t_schema(SimpleNamespace(vertexai=True), LLMTacticalBriefResponse)
    assert converted is not None
    dumped = json.dumps(converted.model_dump(exclude_none=True))
    assert "additional_properties" not in dumped
    assert "additionalProperties" not in dumped
    assert "player_profiles" in converted.properties
    assert set(converted.properties["player_profiles"].properties.keys()) == {"P1", "P2"}


def test_build_prompt_payload_under_12kb_with_and_without_scoreboard():
    ir_scored = _make_synthetic_ir(clean_rallies=8, with_scoreboard=True)
    sum_scored = analyze_tactical_ir(ir_scored)
    pat_scored = extract_tactical_patterns(ir_scored)
    payload_s, wl_s = build_prompt_payload(sum_scored, pat_scored, ir_scored)

    raw_bytes = len(json.dumps(payload_s, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert raw_bytes < MAX_PAYLOAD_BYTES
    assert len(wl_s) > 0
    assert isinstance(payload_s["scoring_attribution"], dict)
    assert payload_s["scoring_attribution"]["rally_outcomes"] is not None

    ir_unscored = _make_synthetic_ir(clean_rallies=6, with_scoreboard=False)
    sum_unscored = analyze_tactical_ir(ir_unscored)
    pat_unscored = extract_tactical_patterns(ir_unscored)
    payload_u, _ = build_prompt_payload(sum_unscored, pat_unscored, ir_unscored)
    assert payload_u["scoring_attribution"] == "SCOREBOARD_UNAVAILABLE"


def test_happy_path_mock_provider_verifies_and_resolves_timestamps():
    ir_doc = _make_synthetic_ir(clean_rallies=12, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    _, wl_map = build_prompt_payload(summary, patterns, ir_doc)
    wl_refs = [r for r, m in wl_map.items() if m.get("has_high_support")]
    assert len(wl_refs) >= 1

    provider = _ScriptedMockProvider([_valid_brief_json(wl_refs, tier="HIGH")])
    doc, meta = generate_verified_tactical_brief(summary, patterns, ir_doc, provider=provider)

    assert doc is not None
    assert len(provider.calls) == 1
    assert doc.verification_meta.all_citations_verified is True
    assert doc.verification_meta.retry_count == 0
    assert doc.verification_meta.invalid_refs_stripped == []
    assert [f.id for f in doc.key_findings] == ["KF-01", "KF-02", "KF-03"]
    assert len(doc.resolved_citations) >= 1
    assert all(c.timestamp_sec > 0 for c in doc.resolved_citations)
    assert all(len(c.codes) >= 1 for c in doc.resolved_citations)
    assert meta["payload_bytes"] < MAX_PAYLOAD_BYTES


def test_fabricated_citation_triggers_exactly_one_retry_and_strips_on_persist():
    ir_doc = _make_synthetic_ir(clean_rallies=8, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    payload, _ = build_prompt_payload(summary, patterns, ir_doc)
    wl_refs = payload["whitelist_refs"]

    bad_payload = json.loads(_valid_brief_json(wl_refs))
    bad_payload["key_findings"][0]["evidence_refs"] = [wl_refs[0], "R999·S99"]
    bad_json = json.dumps(bad_payload)

    # Case A: retry fixes the fabricated citation -> 2 calls total, all_citations_verified == True
    provider_fix = _ScriptedMockProvider([bad_json, _valid_brief_json(wl_refs)])
    doc_fix, _ = generate_verified_tactical_brief(summary, patterns, ir_doc, provider=provider_fix)
    assert doc_fix is not None
    assert len(provider_fix.calls) == 2
    assert "R999·S99" in provider_fix.calls[1][1]
    assert doc_fix.verification_meta.retry_count == 1
    assert doc_fix.verification_meta.all_citations_verified is True
    assert doc_fix.verification_meta.invalid_refs_stripped == []

    # Case B: retry STILL emits R999·S99 -> strictly capped at 1 retry, deterministically stripped
    provider_persist = _ScriptedMockProvider([bad_json, bad_json])
    doc_strip, _ = generate_verified_tactical_brief(summary, patterns, ir_doc, provider=provider_persist)
    assert doc_strip is not None
    assert len(provider_persist.calls) == 2
    assert doc_strip.verification_meta.retry_count == 1
    assert doc_strip.verification_meta.all_citations_verified is False
    assert doc_strip.verification_meta.invalid_refs_stripped == ["R999·S99"]
    assert "R999·S99" not in doc_strip.key_findings[0].evidence_refs


def test_ood_degraded_enforced_when_low_coverage_or_high_abstain():
    # 4 clean rallies + 4 abstained rallies => 50% clean_coverage, 50% abstain_rate -> OOD_DEGRADED
    ir_doc = _make_synthetic_ir(clean_rallies=4, abstain_rallies=4, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    payload, _ = build_prompt_payload(summary, patterns, ir_doc)
    assert payload["audit_envelope"]["expected_reliability_tier"] == "OOD_DEGRADED"

    wl_refs = payload["whitelist_refs"]
    # LLM falsely claims HIGH on attempt 0 -> triggers retry; even if attempt 1 still claims HIGH, verifier clamps it
    wrong_tier = _valid_brief_json(wl_refs, tier="HIGH", clean_cov=0.5, abstain_rate=0.5)
    provider = _ScriptedMockProvider([wrong_tier, wrong_tier])
    doc, _ = generate_verified_tactical_brief(summary, patterns, ir_doc, provider=provider)
    assert doc is not None
    assert len(provider.calls) == 2
    assert doc.audit_disclosure.reliability_tier == "OOD_DEGRADED"
    assert doc.audit_disclosure.clean_coverage == pytest.approx(0.5, abs=1e-3)


def test_banned_unforced_error_phrase_caught_and_sanitized():
    ir_doc = _make_synthetic_ir(clean_rallies=8, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    payload, _ = build_prompt_payload(summary, patterns, ir_doc)
    wl_refs = payload["whitelist_refs"]

    bad_claim = _valid_brief_json(
        wl_refs,
        claim_override="P1 committed an unforced error on the final lift.",
    )
    provider = _ScriptedMockProvider([bad_claim, bad_claim])
    doc, _ = generate_verified_tactical_brief(summary, patterns, ir_doc, provider=provider)
    assert doc is not None
    assert "unforced error" not in doc.key_findings[0].claim.lower()
    assert "unattributed terminal loss" in doc.key_findings[0].claim.lower()


def test_dry_run_requires_zero_gcp_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    ir_doc = _make_synthetic_ir(clean_rallies=6, with_scoreboard=False)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    doc, meta = generate_verified_tactical_brief(summary, patterns, ir_doc, dry_run=True)

    assert doc is None
    assert meta["dry_run"] is True
    assert meta["payload_bytes"] < MAX_PAYLOAD_BYTES
    assert meta["payload"]["scoring_attribution"] == "SCOREBOARD_UNAVAILABLE"


def test_load_vertex_env_resolves_relative_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".env").write_text(
        "GOOGLE_CLOUD_PROJECT=demo-proj\nGOOGLE_CLOUD_LOCATION=global\nGOOGLE_APPLICATION_CREDENTIALS=keys/sa.json\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    proj, loc = load_vertex_env(project_root=tmp_path)
    assert proj == "demo-proj"
    assert loc == "global"
    assert Path(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]) == (tmp_path / "keys/sa.json").resolve()


def test_player_profile_rejects_cross_player_self_execution_citation():
    ir_doc = _make_synthetic_ir(clean_rallies=12, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    payload, wl_map = build_prompt_payload(summary, patterns, ir_doc)
    assert "own_backhand_stroke_rate" in payload["action_distribution"]["P1"]

    # Pick a ref strictly belonging to P1 (self-execution pattern) and try citing it inside P2's profile
    p1_only_refs = [
        ref
        for ref, m in wl_map.items()
        if m["hitter"] == "P1"
        and m["codes"]
        and all(
            c in {"DEFENSIVE_SCRAMBLE", "AROUNDHEAD_ATTACK", "BACKHAND_EXECUTION", "HIGH_CLEAR_RESET"}
            for c in m["codes"]
        )
    ]
    # Also find any high-support ref for findings
    high_refs = [ref for ref, m in wl_map.items() if m.get("has_high_support")]
    assert len(high_refs) >= 1

    # Construct a deterministic custom whitelist ref belonging strictly to P1
    from bti.stage4_tactics.verifier import verify_and_compile_brief

    p1_ev = next(e for e in ir_doc.events if e.observed.hitter_player_id == "P1")
    p1_ref = f"R{p1_ev.rally_id}·S{p1_ev.stroke_index}"
    wl_test = dict(wl_map)
    wl_test[p1_ref] = {
        "ref": p1_ref,
        "rally_id": p1_ev.rally_id,
        "stroke_index": p1_ev.stroke_index,
        "frame": p1_ev.timing.hit_frame,
        "timestamp_sec": p1_ev.timing.timestamp_sec,
        "hitter": "P1",
        "action": p1_ev.inferred.canonical_action,
        "code": "DEFENSIVE_SCRAMBLE",
        "codes": ["DEFENSIVE_SCRAMBLE"],
        "actors_by_code": {"DEFENSIVE_SCRAMBLE": ["P1"]},
        "has_high_support": True,
    }
    bad_obj = json.loads(_valid_brief_json(high_refs, tier="HIGH"))
    bad_obj["player_profiles"]["P2"]["evidence_refs"] = [p1_ref]

    res = verify_and_compile_brief(
        json.dumps(bad_obj),
        ir_doc=ir_doc,
        whitelist_refs=wl_test,
        clean_coverage=1.0,
        abstain_rate=0.0,
        model_name="mock",
        finalize_on_error=False,
    )
    assert not res.ok
    assert any("player_profiles.P2" in e and p1_ref in e for e in res.retryable_errors)


def test_finding_topic_alignment_and_low_support_guard():
    from bti.stage4_tactics.verifier import verify_and_compile_brief

    ir_doc = _make_synthetic_ir(clean_rallies=12, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    _, wl_map = build_prompt_payload(summary, patterns, ir_doc)

    ev_unattr = ir_doc.events[3]
    ev_other = ir_doc.events[7]
    r_unattr = f"R{ev_unattr.rally_id}·S{ev_unattr.stroke_index}"
    r_other = f"R{ev_other.rally_id}·S{ev_other.stroke_index}"

    wl_test = {
        r_unattr: {
            "ref": r_unattr,
            "code": "TERMINAL_LOSS_UNATTRIBUTED",
            "codes": ["TERMINAL_LOSS_UNATTRIBUTED"],
            "actors_by_code": {"TERMINAL_LOSS_UNATTRIBUTED": [ev_unattr.observed.hitter_player_id]},
            "has_high_support": True,
        },
        r_other: {
            "ref": r_other,
            "code": "BACKHAND_SIDE_PINNING",
            "codes": ["BACKHAND_SIDE_PINNING"],
            "actors_by_code": {"BACKHAND_SIDE_PINNING": [ev_other.observed.hitter_player_id]},
            "has_high_support": False,
        },
    }

    # Case 1: Finding discusses TERMINAL_LOSS_UNATTRIBUTED & is OFFENSE, but cites only low-support BACKHAND_SIDE_PINNING
    bad = json.loads(_valid_brief_json([r_other], tier="HIGH"))
    bad["key_findings"][0]["claim"] = "P2 recorded 10 TERMINAL_LOSS_UNATTRIBUTED outcomes in the classified subset."
    res_bad = verify_and_compile_brief(
        json.dumps(bad),
        ir_doc=ir_doc,
        whitelist_refs=wl_test,
        clean_coverage=1.0,
        abstain_rate=0.0,
        model_name="mock",
        finalize_on_error=False,
    )
    assert not res_bad.ok
    assert any("TERMINAL_LOSS_UNATTRIBUTED" in e for e in res_bad.retryable_errors)
    assert any("low-support" in e for e in res_bad.retryable_errors)

    # Case 2: Citing the matching TERMINAL_LOSS_UNATTRIBUTED ref passes cleanly
    good = json.loads(_valid_brief_json([r_unattr], tier="HIGH"))
    good["key_findings"][0]["claim"] = "P2 recorded 10 TERMINAL_LOSS_UNATTRIBUTED outcomes in the classified subset."
    res_good = verify_and_compile_brief(
        json.dumps(good),
        ir_doc=ir_doc,
        whitelist_refs=wl_test,
        clean_coverage=1.0,
        abstain_rate=0.0,
        model_name="mock",
        finalize_on_error=False,
    )
    assert res_good.ok
    assert res_good.document is not None
    assert [f.id for f in res_good.document.key_findings] == ["KF-01", "KF-02", "KF-03"]


def test_multitag_preserves_cooccurring_codes_and_transition_sample_refs():
    ir_doc = _make_synthetic_ir(clean_rallies=12, with_scoreboard=True)
    summary = analyze_tactical_ir(ir_doc)
    patterns = extract_tactical_patterns(ir_doc)
    payload, wl_map = build_prompt_payload(summary, patterns, ir_doc)

    # High-support action transitions must receive clean sample_ref entries
    high_tr = [t for t in payload["top_transitions"]["action"] if not t["low_support"]]
    assert len(high_tr) >= 1
    assert all("sample_ref" in t and t["sample_ref"] in wl_map for t in high_tr)
    for t in high_tr:
        ref = t["sample_ref"]
        assert any(c.startswith("TRANSITION:") for c in wl_map[ref]["codes"])


def test_stream_chunk_filters_thoughts_and_retry_classifier():
    from types import SimpleNamespace
    from bti.stage4_tactics.brief_generator import _extract_stream_chunk_parts, _is_retryable_vertex_error

    chunk = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="internal reasoning...", thought=True),
                        SimpleNamespace(text='{"audit_disclosure":', thought=False),
                    ]
                )
            )
        ]
    )
    txt, th_len = _extract_stream_chunk_parts(chunk)
    assert txt == '{"audit_disclosure":'
    assert th_len == len("internal reasoning...")

    class _Fake404(Exception):
        code = 404

    class _Fake503(Exception):
        code = 503

    assert _is_retryable_vertex_error(_Fake404("not found")) is False
    assert _is_retryable_vertex_error(_Fake503("unavailable")) is True
    assert _is_retryable_vertex_error(TimeoutError("read timed out")) is True


