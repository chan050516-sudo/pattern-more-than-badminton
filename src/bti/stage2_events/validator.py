"""Stage 2 Non-Destructive Deterministic Rule Validator (v3.1.1).

Strictly adheres to Proposal v3.1:
  - NEVER overwrites hitter_candidate or fabricates/deletes hits to mask errors.
  - Only inspects factual anomalies and appends explicit flags to `audit.rule_conflict_flags`,
    automatically setting `audit.requires_human_review = True`.
"""

from __future__ import annotations

from bti.schemas.tactical_ir import AuditRecord, StrokeEvent

MIN_PHYSICAL_INTERVAL_SEC = 0.18


def validate_rally_events(
    events: list[StrokeEvent],
    homography_drift_suspected: bool = False,
    reid_ambiguous: bool = False,
    cut_mid_rally: bool = False,
) -> list[StrokeEvent]:
    """Run non-destructive rule conflict checks over one rally's ordered StrokeEvents."""
    prev_hitter: str | None = None
    validated: list[StrokeEvent] = []

    for idx, ev in enumerate(events):
        flags = list(ev.audit.rule_conflict_flags)

        if (
            prev_hitter is not None
            and ev.observed.hitter_candidate != "UNKNOWN"
            and ev.observed.hitter_candidate == prev_hitter
        ):
            if "CONSECUTIVE_SAME_HITTER" not in flags:
                flags.append("CONSECUTIVE_SAME_HITTER")

        if ev.observed.shuttle_state_at_hit == "UNKNOWN":
            if "SHUTTLE_UNKNOWN_AT_HIT" not in flags:
                flags.append("SHUTTLE_UNKNOWN_AT_HIT")

        interval = ev.analytics.stroke_to_stroke_interval_sec
        if isinstance(interval, (int, float)) and interval < MIN_PHYSICAL_INTERVAL_SEC:
            if "SUB_PHYSICAL_STROKE_INTERVAL" not in flags:
                flags.append("SUB_PHYSICAL_STROKE_INTERVAL")

        if homography_drift_suspected and "HOMOGRAPHY_DRIFT_SUSPECTED" not in flags:
            flags.append("HOMOGRAPHY_DRIFT_SUSPECTED")

        if reid_ambiguous and "PLAYER_ID_SWAP_AMBIGUOUS" not in flags:
            flags.append("PLAYER_ID_SWAP_AMBIGUOUS")

        if cut_mid_rally and idx == len(events) - 1:
            if "CAMERA_CUT_MID_RALLY" not in flags:
                flags.append("CAMERA_CUT_MID_RALLY")

        rally_status = "INCOMPLETE_RALLY" if cut_mid_rally else ev.rally_status

        validated.append(
            ev.model_copy(
                update={
                    "rally_status": rally_status,
                    "audit": AuditRecord(
                        rule_conflict_flags=flags,
                        requires_human_review=bool(flags),
                    ),
                }
            )
        )
        prev_hitter = ev.observed.hitter_candidate

    return validated
