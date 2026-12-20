"""Stage 2.5 Orchestrator: Non-destructive scoreboard OCR + BWF FSM enrichment for Tactical IR."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from bti.schemas.tactical_ir import RallyContext, TacticalIRDocument
from bti.stage25_scoreboard.fsm import (
    RallyScoreResult,
    RallyWindowInput,
    run_scoring_fsm,
)
from bti.stage25_scoreboard.identity import PlayerSlot, resolve_row_to_player
from bti.stage25_scoreboard.ocr import (
    FrameScoreReading,
    ScoreboardOCRReader,
    vote_window_readings,
)
from bti.stage25_scoreboard.roi import (
    ScoreboardROIConfig,
    build_mid_rally_fallback_timestamps,
    build_rally_sample_plans,
    sample_video_roi_crops,
)


def enrich_ir_with_scoreboard(
    ir_doc: TacticalIRDocument,
    video_path: str | Path,
    *,
    roi_config: ScoreboardROIConfig | None = None,
    row0_override: PlayerSlot | None = None,
    ocr_reader: ScoreboardOCRReader | None = None,
) -> tuple[TacticalIRDocument, dict[str, Any]]:
    """Enrich a TacticalIRDocument with broadcast scoreboard scores & rally winners (non-destructive).

    Does NOT re-run Stage 0-3. Returns a new validated TacticalIRDocument and an audit summary dict.
    """
    cfg = roi_config or ScoreboardROIConfig()
    reader = ocr_reader or ScoreboardOCRReader()
    plans = build_rally_sample_plans(ir_doc, cfg)

    known_names = [
        ir_doc.pipeline_metadata.players[k].name
        for k in ("P1", "P2")
        if k in ir_doc.pipeline_metadata.players
    ]

    all_timestamps: list[float] = []
    for p in plans:
        all_timestamps.extend(p.before_timestamps_sec)
        all_timestamps.extend(p.after_timestamps_sec)

    # Try primary ROI first; fall back to secondary ROIs only if primary yields < 2 valid name pairs
    candidate_boxes = [cfg.norm_box, *cfg.fallback_boxes]
    used_box = cfg.norm_box
    readings_by_ms: dict[int, FrameScoreReading | None] = {}

    for box_idx, box in enumerate(candidate_boxes):
        reader.reset_anchor()
        crops = sample_video_roi_crops(video_path, all_timestamps, box)
        cur_readings: dict[int, FrameScoreReading | None] = {}
        valid_name_pairs = 0
        for ms, crop in crops.items():
            r = reader.read_crop(crop, timestamp_sec=ms / 1000.0, known_names=known_names or None)
            cur_readings[ms] = r
            if r is not None and r.row0_name and r.row1_name:
                valid_name_pairs += 1
        readings_by_ms = cur_readings
        used_box = box
        if valid_name_pairs >= 2 or box_idx == len(candidate_boxes) - 1:
            break

    # 1. Deterministic row0/row1 <-> P1/P2 identity binding (first 10 valid name samples)
    row0_texts: list[str] = []
    row1_texts: list[str] = []
    for ms in sorted(readings_by_ms.keys()):
        r = readings_by_ms[ms]
        if r is not None and r.row0_name and r.row1_name:
            row0_texts.append(r.row0_name)
            row1_texts.append(r.row1_name)
            if len(row0_texts) >= 10:
                break

    binding = resolve_row_to_player(
        row0_texts,
        row1_texts,
        ir_doc.pipeline_metadata.players,
        row0_override=row0_override,
    )

    # Build cloned IR document for non-destructive enrichment
    enriched = ir_doc.model_copy(deep=True)
    by_rally: dict[int, list[Any]] = defaultdict(list)
    for ev in enriched.events:
        by_rally[ev.rally_id].append(ev)

    if not binding.bound or binding.row_to_player is None:
        # Graceful degradation: mark SCOREBOARD_NOT_DETECTED without breaking pipeline
        for rid, evs in by_rally.items():
            for ev in evs:
                existing_g = ev.rally_context.game_number if ev.rally_context else None
                existing_end = ev.rally_context.is_rally_ending_stroke if ev.rally_context else None
                ev.rally_context = RallyContext(
                    game_number=existing_g,
                    is_rally_ending_stroke=existing_end,
                    score_before=None,
                    score_after=None,
                    rally_winner="UNKNOWN",
                    score_confidence=0.0,
                    score_sync_flags=["SCOREBOARD_NOT_DETECTED"],
                )
        audit = {
            "status": "SCOREBOARD_NOT_DETECTED",
            "ocr_engine": reader.engine_name,
            "roi_config": cfg.to_dict(),
            "used_norm_box": list(used_box),
            "sampled_frames": len(readings_by_ms),
            "identity_binding": binding.to_dict(),
            "total_rallies": len(plans),
            "scored_rallies": 0,
            "scored_rally_coverage": 0.0,
            "games_detected": [],
            "flag_counts": {"SCOREBOARD_NOT_DETECTED": len(plans)},
        }
        enriched.pipeline_metadata.scoreboard_audit = audit
        return TacticalIRDocument.model_validate(enriched.model_dump()), audit

    # 2. Majority-vote per rally window (with lazy mid-rally fallback if opening had no scoreboard)
    lazy_fallback_ts: list[float] = []
    lazy_fallback_by_rally: dict[int, tuple[float, ...]] = {}
    initial_b_obs: dict[int, Any] = {}

    for p in plans:
        b_obs = None
        if p.before_timestamps_sec:
            b_reads = [readings_by_ms.get(int(round(t * 1000.0))) for t in p.before_timestamps_sec]
            b_obs = vote_window_readings(b_reads, binding.row_to_player, prefer_late_on_step=False)
            if b_obs.unstable and b_obs.n_valid_frames == 0:
                fb_ts = build_mid_rally_fallback_timestamps(p)
                if fb_ts:
                    lazy_fallback_by_rally[p.rally_id] = fb_ts
                    lazy_fallback_ts.extend(fb_ts)
        initial_b_obs[p.rally_id] = b_obs

    # Single-pass lazy video seek ONLY for rallies whose opening had 0 scoreboard readings
    if lazy_fallback_ts:
        fb_crops = sample_video_roi_crops(video_path, lazy_fallback_ts, used_box)
        for ms, crop in fb_crops.items():
            if ms not in readings_by_ms:
                readings_by_ms[ms] = reader.read_crop(
                    crop, timestamp_sec=ms / 1000.0, known_names=known_names or None
                )

    fsm_inputs: list[RallyWindowInput] = []
    for p in plans:
        b_obs = initial_b_obs[p.rally_id]
        if p.rally_id in lazy_fallback_by_rally:
            fb_reads = [readings_by_ms.get(int(round(t * 1000.0))) for t in lazy_fallback_by_rally[p.rally_id]]
            b_obs = vote_window_readings(fb_reads, binding.row_to_player, prefer_late_on_step=False)
        a_reads = [readings_by_ms.get(int(round(t * 1000.0))) for t in p.after_timestamps_sec]
        a_obs = vote_window_readings(a_reads, binding.row_to_player, prefer_late_on_step=True)
        fsm_inputs.append(RallyWindowInput(rally_id=p.rally_id, before_obs=b_obs, after_obs=a_obs))

    # 3. Run BWF 21-point scoring FSM
    fsm_results: list[RallyScoreResult] = run_scoring_fsm(fsm_inputs)
    res_by_rally = {r.rally_id: r for r in fsm_results}

    # 4. Write back onto every event's RallyContext
    flag_counts: dict[str, int] = defaultdict(int)
    games_seen: set[int] = set()
    scored_clean = 0

    for rid, evs in sorted(by_rally.items()):
        rres = res_by_rally.get(rid)
        if rres is None:
            continue
        if rres.game_number is not None:
            games_seen.add(rres.game_number)
        for fl in rres.score_sync_flags:
            flag_counts[fl] += 1
        non_blocking = set(rres.score_sync_flags) <= {"SCORE_GAP_UNILATERAL_INFERRED"}
        if rres.rally_winner in ("P1", "P2") and non_blocking:
            scored_clean += 1

        for ev in evs:
            existing_end = ev.rally_context.is_rally_ending_stroke if ev.rally_context else None
            ev.rally_context = RallyContext(
                game_number=rres.game_number,
                is_rally_ending_stroke=existing_end,
                score_before=rres.score_before,
                score_after=rres.score_after,
                rally_winner=rres.rally_winner,
                score_confidence=rres.score_confidence,
                score_sync_flags=list(rres.score_sync_flags),
            )

    total_r = len(plans)
    audit = {
        "status": "ENRICHED",
        "ocr_engine": reader.engine_name,
        "roi_config": cfg.to_dict(),
        "used_norm_box": list(used_box),
        "sampled_frames": len(readings_by_ms),
        "ocr_stats": reader.stats,
        "identity_binding": binding.to_dict(),
        "total_rallies": total_r,
        "scored_rallies": scored_clean,
        "scored_rally_coverage": round(scored_clean / max(1, total_r), 4),
        "games_detected": sorted(games_seen),
        "flag_counts": dict(sorted(flag_counts.items())),
    }
    enriched.pipeline_metadata.scoreboard_audit = audit
    validated = TacticalIRDocument.model_validate(enriched.model_dump())
    return validated, audit
