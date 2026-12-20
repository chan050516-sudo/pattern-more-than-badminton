"""Stage 4a Deterministic Rally-Outcome Classifier (v3 Conservative Closed-Loop).

Pure Tactical IR consumer (zero stage1_cache coupling, zero LLM calls).
Strict separation of:
  1. Mutually exclusive `outcome_type`:
       - `SERVICE_FAULT`
       - `TERMINAL_WINNER`
       - `PRESSURED_LOSS`
       - `TERMINAL_LOSS_UNATTRIBUTED`  (NEVER interpreted as unforced error)
       - `OUTCOME_ABSTAIN`             (explicit `abstain_reason`)
  2. Multi-label `fact_tags` (objective context & pass-through stroke facts).
  3. Multi-label `attribution_tags` + single `primary_attribution` (ONLY on `PRESSURED_LOSS`).

Gate calibration & empirical justification (Val #21 WS + Train #37 MS, n=126 GT-aligned rallies):
  - Full-rally `e_0 == serve` + full-rally alternation passed only 17/177 rallies across 3 matches.
  - Tail-window gating (`e_last` clean + last 2-3 strokes alternating + `n<=2` serve check)
    preserves ~45-50% rally coverage with 87.5% overall Winner/Loss axis precision
    (97.1% on LOSS-axis n>=3, 71.4% on TERMINAL_WINNER; 0% hitter-ID errors).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Literal

from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument
from bti.stage1_perception.court import distance_to_half_court_center_m

OutcomeType = Literal[
    "SERVICE_FAULT",
    "TERMINAL_WINNER",
    "PRESSURED_LOSS",
    "TERMINAL_LOSS_UNATTRIBUTED",
    "OUTCOME_ABSTAIN",
]

OUTCOME_CLASSES: tuple[OutcomeType, ...] = (
    "SERVICE_FAULT",
    "TERMINAL_WINNER",
    "PRESSURED_LOSS",
    "TERMINAL_LOSS_UNATTRIBUTED",
)

WINNER_ACTION_WHITELIST: frozenset[str] = frozenset(
    {"smash", "rush", "drop", "net", "drive_push"}
)

KNOWN_CANONICAL_ACTIONS: frozenset[str] = frozenset(
    {"serve", "clear", "smash", "drop", "drive_push", "lift", "net", "rush"}
)

# Explicit attacker/defender role polarity for every hard-pressure Stage 4 pattern:
#   "attacker" -> pattern["player_id"] is the attacking / pressuring player
#   "defender" -> pattern["player_id"] is the scrambling / defending player
HARD_PRESSURE_PATTERN_ROLES: dict[str, dict[str, Any]] = {
    "SMASH_AND_FOLLOW": {
        "pid_role": "attacker",
        "allow_end_on_last": False,
        "attr_tag": "PRESSURED_BY_SMASH_AND_FOLLOW",
    },
    "OFFENSIVE_PRESSURE": {
        "pid_role": "attacker",
        "allow_end_on_last": False,
        "attr_tag": "PRESSURED_BY_OFFENSIVE_PRESSURE",
    },
    "FRONT_BACK_STRETCH": {
        "pid_role": "attacker",
        "allow_end_on_last": True,
        "attr_tag": "PRESSURED_BY_COURT_STRETCH",
    },
    "CROSS_COURT_PULL": {
        "pid_role": "attacker",
        "allow_end_on_last": True,
        "attr_tag": "PRESSURED_BY_COURT_STRETCH",
    },
    "NET_DOMINANCE_FORCED_LIFT": {
        "pid_role": "attacker",
        "allow_end_on_last": True,
        "require_last_action_in": frozenset({"lift", "net"}),
        "attr_tag": "PRESSURED_BY_NET_TRAP",
    },
    "OPPONENT_MOMENTUM_REVERSAL": {
        "pid_role": "attacker",
        "allow_end_on_last": False,
        "attr_tag": "PRESSURED_BY_MOMENTUM_REVERSAL",
    },
    "DEFENSIVE_SCRAMBLE": {
        "pid_role": "defender",
        "allow_end_on_last": True,
        "only_on_last": True,
        "attr_tag": "PRESSURED_BY_SCRAMBLE",
    },
}

PRIMARY_ATTRIBUTION_PRIORITY: tuple[str, ...] = (
    "PRESSURED_BY_PREV_SMASH_OR_RUSH",
    "PRESSURED_BY_SMASH_AND_FOLLOW",
    "PRESSURED_BY_OFFENSIVE_PRESSURE",
    "PRESSURED_BY_COURT_STRETCH",
    "PRESSURED_BY_NET_TRAP",
    "PRESSURED_BY_MOMENTUM_REVERSAL",
    "PRESSURED_BY_SCRAMBLE",
)


@dataclass(frozen=True)
class OutcomeClassificationConfig:
    game_to: int = 21
    deuce_cap: int = 30
    clutch_margin_from_game: int = 3  # 21 - 3 = 18
    short_rally_max_strokes: int = 4
    long_rally_min_strokes: int = 10
    opp_off_center_m: float = 2.0
    low_support_threshold: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opp_pid(pid: str) -> str:
    if pid == "P1":
        return "P2"
    if pid == "P2":
        return "P1"
    return "UNKNOWN"


def _extract_score_pair(sc: dict[str, int] | tuple[int, int] | None) -> tuple[int, int] | None:
    if sc is None:
        return None
    if isinstance(sc, dict):
        if "P1" in sc and "P2" in sc:
            return (int(sc["P1"]), int(sc["P2"]))
        return None
    return (int(sc[0]), int(sc[1]))


def is_game_point(
    score_before: tuple[int, int] | None,
    *,
    game_to: int = 21,
    deuce_cap: int = 30,
) -> bool:
    """Parameterized BWF game-point check (never hardcodes 20/29)."""
    if score_before is None:
        return False
    p1, p2 = score_before
    # Game already finished -> not a live game point
    if (p1 >= game_to and p1 - p2 >= 2) or (p2 >= game_to and p2 - p1 >= 2) or max(p1, p2) >= deuce_cap:
        return False
    p1_wins_next = ((p1 + 1) >= game_to and (p1 + 1 - p2) >= 2) or ((p1 + 1) == deuce_cap)
    p2_wins_next = ((p2 + 1) >= game_to and (p2 + 1 - p1) >= 2) or ((p2 + 1) == deuce_cap)
    return p1_wins_next or p2_wins_next


def is_clutch_point(
    score_before: tuple[int, int] | None,
    *,
    game_to: int = 21,
    clutch_margin_from_game: int = 3,
) -> bool:
    if score_before is None:
        return False
    return max(score_before[0], score_before[1]) >= (game_to - clutch_margin_from_game)


def _stroke_is_clean(ev: StrokeEvent) -> bool:
    return (
        not ev.audit.requires_human_review
        and ev.inferred.inference_status == "ACCEPTED"
        and ev.inferred.canonical_action in KNOWN_CANONICAL_ACTIONS
    )


def _format_ref(rally_id: int, stroke_index: int) -> str:
    return f"R{rally_id}·S{stroke_index}"


def _resolve_pattern_sides(pat: dict[str, Any]) -> tuple[str, str, bool]:
    """Return (attacker_side, defender_side, direction_verified) for a Stage 4 pattern."""
    code = pat.get("code", "")
    pid = pat.get("player_id", "UNKNOWN")
    role_spec = HARD_PRESSURE_PATTERN_ROLES.get(code)
    if role_spec is None or pid not in ("P1", "P2"):
        return ("UNKNOWN", "UNKNOWN", False)
    if role_spec["pid_role"] == "attacker":
        return (pid, _opp_pid(pid), True)
    return (_opp_pid(pid), pid, True)


def classify_rally_outcomes(
    ir_doc: TacticalIRDocument,
    patterns_doc: dict[str, Any],
    *,
    config: OutcomeClassificationConfig | None = None,
) -> dict[str, Any]:
    """Classify every rally into mutually exclusive v3 outcomes + fact_tags + attribution_tags."""
    cfg = config or OutcomeClassificationConfig()

    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    pats_by_rally: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in patterns_doc.get("patterns", []):
        if p.get("code") != "PATTERN_SUPPRESSED":
            pats_by_rally[int(p["rally_id"])].append(p)

    rally_records: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()
    outcome_by_player: dict[str, Counter[str]] = {"P1": Counter(), "P2": Counter()}
    abstain_reasons: Counter[str] = Counter()
    fact_tag_counts: Counter[str] = Counter()
    attr_tag_counts: Counter[str] = Counter()
    primary_attr_counts: Counter[str] = Counter()

    for rid in sorted(by_rally.keys()):
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        n = len(evs)
        if n == 0:
            outcome_counts["OUTCOME_ABSTAIN"] += 1
            abstain_reasons["EMPTY_RALLY"] += 1
            continue

        e_first = evs[0]
        e_last = evs[-1]
        e_prev = evs[-2] if n >= 2 else None
        ev_by_idx = {e.stroke_index: e for e in evs}
        rc = e_first.rally_context

        winner: str = rc.rally_winner if (rc and rc.rally_winner in ("P1", "P2")) else "UNKNOWN"
        sb = _extract_score_pair(rc.score_before) if rc else None
        sa = _extract_score_pair(rc.score_after) if rc else None
        sync_flags = list(rc.score_sync_flags) if rc else []
        unilateral_inferred = "SCORE_GAP_UNILATERAL_INFERRED" in sync_flags
        blocking_flags = [f for f in sync_flags if f != "SCORE_GAP_UNILATERAL_INFERRED"]

        # Sequence checks
        timestamps_ok = all(
            evs[i].timing.timestamp_sec >= evs[i - 1].timing.timestamp_sec for i in range(1, n)
        )
        first_serve_ok = _stroke_is_clean(e_first) and e_first.inferred.canonical_action == "serve"
        full_alt_ok = all(
            evs[i].observed.hitter_player_id != evs[i - 1].observed.hitter_player_id
            and evs[i].observed.hitter_player_id in ("P1", "P2")
            for i in range(1, n)
        )
        tail_k = evs[-min(n, 3) :]
        tail_alt_ok = all(
            tail_k[i].observed.hitter_player_id != tail_k[i - 1].observed.hitter_player_id
            and tail_k[i].observed.hitter_player_id in ("P1", "P2")
            for i in range(1, len(tail_k))
        )
        last_clean = (
            _stroke_is_clean(e_last)
            and e_last.observed.hitter_player_id in ("P1", "P2")
            and e_last.observed.shuttle_state_at_hit != "UNKNOWN"
        )
        prev_clean = (
            e_prev is not None
            and _stroke_is_clean(e_prev)
            and e_prev.observed.hitter_player_id in ("P1", "P2")
        )

        # Build fact_tags (objective pass-through facts, independent of attribution)
        fact_tags: list[str] = []
        if sb is not None:
            if not unilateral_inferred:
                if is_clutch_point(sb, game_to=cfg.game_to, clutch_margin_from_game=cfg.clutch_margin_from_game):
                    fact_tags.append("CTX_CLUTCH_POINT")
                if is_game_point(sb, game_to=cfg.game_to, deuce_cap=cfg.deuce_cap):
                    fact_tags.append("CTX_GAME_POINT")
            else:
                # Conservative bound for unilateral-inferred gaps: only tag clutch if lower bound >= threshold
                if is_clutch_point(sb, game_to=cfg.game_to, clutch_margin_from_game=cfg.clutch_margin_from_game):
                    fact_tags.append("CTX_CLUTCH_POINT")

        if n <= cfg.short_rally_max_strokes:
            if e_first.rally_status == "COMPLETE" and first_serve_ok and full_alt_ok and last_clean:
                fact_tags.append("CTX_SHORT_RALLY")
            else:
                fact_tags.append("DETECTED_SHORT_RALLY")
        elif n >= cfg.long_rally_min_strokes and tail_alt_ok:
            fact_tags.append("CTX_LONG_RALLY")

        if last_clean:
            fact_tags.append(f"END_ACTION_{e_last.inferred.canonical_action.upper()}")
            if e_last.inferred.execution.is_aroundhead is True:
                fact_tags.append("END_AROUNDHEAD")
            if e_last.inferred.execution.is_backhand is True:
                fact_tags.append("END_BACKHAND")
            if (
                not e_last.observed.anchor_uncertainty_flag
                and isinstance(e_last.analytics.distance_to_geometric_center_m, (int, float))
                and float(e_last.analytics.distance_to_geometric_center_m) > cfg.opp_off_center_m
            ):
                fact_tags.append("END_OPP_OFF_CENTER")

        # Collect clean ending-window patterns (window overlaps e_prev or e_last and ends <= e_last)
        ending_stroke_set = {e_last.stroke_index} | ({e_prev.stroke_index} if e_prev is not None else set())
        triggered_patterns: list[dict[str, Any]] = []
        for p in pats_by_rally.get(rid, []):
            s_idxs = [int(x) for x in p.get("stroke_indices", [])]
            if not s_idxs:
                continue
            if max(s_idxs) > e_last.stroke_index:
                continue
            if not (set(s_idxs) & ending_stroke_set):
                continue
            # Enforce evidence quality gate: every stroke in pattern window must be ACCEPTED & clean
            win_evs = [ev_by_idx[si] for si in s_idxs if si in ev_by_idx]
            if len(win_evs) != len(s_idxs) or not all(_stroke_is_clean(we) for we in win_evs):
                continue
            code = str(p["code"])
            atk, dfd, dir_ok = _resolve_pattern_sides(p)
            triggered_patterns.append(
                {
                    "code": code,
                    "window_refs": [_format_ref(rid, si) for si in s_idxs],
                    "stroke_indices": s_idxs,
                    "attacker_side": atk,
                    "defender_side": dfd,
                    "direction_verified": dir_ok,
                    "window_quality": "ACCEPTED",
                }
            )
            det_tag = f"DETECTED_PATTERN_{code}"
            if det_tag not in fact_tags:
                fact_tags.append(det_tag)

        # ---- Pre-Gates -> OUTCOME_ABSTAIN ----
        abstain_reason: str | None = None
        if winner not in ("P1", "P2"):
            abstain_reason = "WINNER_UNKNOWN"
        elif blocking_flags:
            abstain_reason = f"SCORE_SYNC_{blocking_flags[0]}"
        elif e_first.rally_status != "COMPLETE":
            abstain_reason = "INCOMPLETE_RALLY"
        elif not timestamps_ok:
            abstain_reason = "NON_MONOTONIC_TIMESTAMPS"
        elif not last_clean:
            abstain_reason = "LAST_STROKE_NOT_ACCEPTED"
        elif not tail_alt_ok:
            abstain_reason = "TAIL_HITTER_ALTERNATION_BROKEN"
        elif n <= 2 and not first_serve_ok:
            abstain_reason = "SHORT_RALLY_FIRST_SERVE_MISSING"
        elif sb is not None and sa is not None:
            w_idx = 0 if winner == "P1" else 1
            l_idx = 1 - w_idx
            dw = sa[w_idx] - sb[w_idx]
            dl = sa[l_idx] - sb[l_idx]
            if unilateral_inferred:
                if not (1 <= dw <= 3 and dl == 0):
                    abstain_reason = "SCORE_WINNER_MISMATCH"
            else:
                if not (dw == 1 and dl == 0):
                    abstain_reason = "SCORE_WINNER_MISMATCH"

        outcome_type: OutcomeType = "OUTCOME_ABSTAIN"
        attribution_tags: list[str] = []
        primary_attribution: str | None = None
        loser_stroke_ref: str | None = None
        decisive_setup_ref: str | None = None

        if abstain_reason is None:
            last_hitter = e_last.observed.hitter_player_id
            last_action = e_last.inferred.canonical_action

            if n == 1:
                if last_action == "serve" and last_hitter != winner:
                    outcome_type = "SERVICE_FAULT"
                    loser_stroke_ref = _format_ref(rid, e_last.stroke_index)
                else:
                    outcome_type = "OUTCOME_ABSTAIN"
                    abstain_reason = "N1_SERVER_WIN_NO_ACE"
            elif last_hitter == winner:
                if last_action in WINNER_ACTION_WHITELIST:
                    outcome_type = "TERMINAL_WINNER"
                    decisive_setup_ref = _format_ref(rid, e_last.stroke_index)
                else:
                    outcome_type = "OUTCOME_ABSTAIN"
                    abstain_reason = "NON_TERMINAL_WINNER_ACTION"
            else:
                # last_hitter != winner (Loss axis)
                if n == 2:
                    outcome_type = "OUTCOME_ABSTAIN"
                    abstain_reason = "N2_LOSS_CONSERVATIVE_ABSTAIN"
                else:
                    loser_stroke_ref = _format_ref(rid, e_last.stroke_index)
                    # 1. Check previous stroke smash/rush by winner
                    if (
                        prev_clean
                        and e_prev is not None
                        and e_prev.observed.hitter_player_id == winner
                        and e_prev.inferred.canonical_action in ("smash", "rush")
                    ):
                        attribution_tags.append("PRESSURED_BY_PREV_SMASH_OR_RUSH")
                        decisive_setup_ref = _format_ref(rid, e_prev.stroke_index)

                    # 2. Check direction-verified hard-pressure patterns (window_end <= e_last!)
                    for tp in triggered_patterns:
                        code = tp["code"]
                        spec = HARD_PRESSURE_PATTERN_ROLES.get(code)
                        if spec is None or not tp["direction_verified"]:
                            continue
                        if tp["attacker_side"] != winner or tp["defender_side"] != last_hitter:
                            continue
                        max_si = max(tp["stroke_indices"])
                        if spec.get("only_on_last") and max_si != e_last.stroke_index:
                            continue
                        if not spec.get("allow_end_on_last", False) and max_si >= e_last.stroke_index:
                            continue
                        req_acts = spec.get("require_last_action_in")
                        if req_acts is not None and last_action not in req_acts:
                            continue
                        tag = str(spec["attr_tag"])
                        if tag not in attribution_tags:
                            attribution_tags.append(tag)
                        if decisive_setup_ref is None and e_prev is not None:
                            decisive_setup_ref = _format_ref(rid, e_prev.stroke_index)

                    if attribution_tags:
                        outcome_type = "PRESSURED_LOSS"
                        for cand_attr in PRIMARY_ATTRIBUTION_PRIORITY:
                            if cand_attr in attribution_tags:
                                primary_attribution = cand_attr
                                break
                        if primary_attribution is None:
                            primary_attribution = attribution_tags[0]
                    else:
                        outcome_type = "TERMINAL_LOSS_UNATTRIBUTED"

        # Aggregate counts
        outcome_counts[outcome_type] += 1
        if outcome_type == "OUTCOME_ABSTAIN":
            abstain_reasons[abstain_reason or "UNSPECIFIED"] += 1
        elif winner in ("P1", "P2"):
            # Credit TERMINAL_WINNER to winner; credit faults/losses to the losing hitter
            owner = winner if outcome_type == "TERMINAL_WINNER" else _opp_pid(winner)
            if owner in outcome_by_player:
                outcome_by_player[owner][outcome_type] += 1

        for ft in fact_tags:
            fact_tag_counts[ft] += 1
        if outcome_type == "PRESSURED_LOSS":
            for at in attribution_tags:
                attr_tag_counts[at] += 1
            if primary_attribution is not None:
                primary_attr_counts[primary_attribution] += 1

        # Compute hitter own distance to center for audit evidence
        h_dist_ctr: float | None = None
        if (
            isinstance(e_last.observed.hitter_court_anchor_m, tuple)
            and e_last.observed.hitter_candidate in ("player_top", "player_bottom")
            and not e_last.observed.anchor_uncertainty_flag
        ):
            h_dist_ctr = round(
                distance_to_half_court_center_m(
                    e_last.observed.hitter_court_anchor_m,
                    e_last.observed.hitter_candidate,
                ),
                3,
            )

        rally_records.append(
            {
                "rally_id": rid,
                "game_number": rc.game_number if rc else None,
                "score_before": {"P1": sb[0], "P2": sb[1]} if sb is not None else None,
                "score_after": {"P1": sa[0], "P2": sa[1]} if sa is not None else None,
                "rally_winner": winner,
                "outcome_type": outcome_type,
                "abstain_reason": abstain_reason,
                "fact_tags": fact_tags,
                "attribution_tags": attribution_tags if outcome_type == "PRESSURED_LOSS" else [],
                "primary_attribution": primary_attribution if outcome_type == "PRESSURED_LOSS" else None,
                "loser_stroke_ref": loser_stroke_ref,
                "decisive_setup_ref": decisive_setup_ref,
                "evidence": {
                    "n_strokes": n,
                    "first_serve_ok": first_serve_ok,
                    "tail_alternating_ok": tail_alt_ok,
                    "full_alternating_ok": full_alt_ok,
                    "last_stroke_clean": last_clean,
                    "unilateral_gap_inferred": unilateral_inferred,
                    "last_hitter": e_last.observed.hitter_player_id,
                    "last_action": e_last.inferred.canonical_action,
                    "prev_hitter": e_prev.observed.hitter_player_id if e_prev else None,
                    "prev_action": e_prev.inferred.canonical_action if e_prev else None,
                    "triggered_patterns": [
                        {k: v for k, v in tp.items() if k != "stroke_indices"}
                        for tp in triggered_patterns
                    ],
                    "last_hitter_speed_mps": (
                        e_last.analytics.hitter_speed_at_hit_mps
                        if isinstance(e_last.analytics.hitter_speed_at_hit_mps, (int, float))
                        else None
                    ),
                    "last_hitter_dist_ctr_m": h_dist_ctr,
                    "opp_dist_ctr_m": (
                        e_last.analytics.distance_to_geometric_center_m
                        if isinstance(e_last.analytics.distance_to_geometric_center_m, (int, float))
                        else None
                    ),
                    "anchor_uncertainty_flag": e_last.observed.anchor_uncertainty_flag,
                },
            }
        )

    total_rallies = len(rally_records)
    n_abstain = int(outcome_counts.get("OUTCOME_ABSTAIN", 0))
    n_classified = total_rallies - n_abstain

    # Mutually exclusive outcome shares summing to 100% over classified rallies; ABSTAIN reported separately
    classified_dist: dict[str, Any] = {}
    for oc in OUTCOME_CLASSES:
        cnt = int(outcome_counts.get(oc, 0))
        classified_dist[oc] = {
            "count": cnt,
            "share_of_classified": round(cnt / n_classified, 4) if n_classified > 0 else None,
            "low_support": cnt < cfg.low_support_threshold,
        }

    by_player_dist: dict[str, dict[str, Any]] = {}
    for pid in ("P1", "P2"):
        by_player_dist[pid] = {
            oc: {
                "count": int(outcome_by_player[pid].get(oc, 0)),
                "low_support": int(outcome_by_player[pid].get(oc, 0)) < cfg.low_support_threshold,
            }
            for oc in OUTCOME_CLASSES
        }

    n_pressured = int(outcome_counts.get("PRESSURED_LOSS", 0))
    primary_attr_dist = {
        k: {
            "count": int(v),
            "share_of_pressured_loss": round(v / n_pressured, 4) if n_pressured > 0 else None,
            "low_support": int(v) < cfg.low_support_threshold,
        }
        for k, v in primary_attr_counts.most_common()
    }

    return {
        "schema_version": "bti-outcomes-v3",
        "config": cfg.to_dict(),
        "total_rallies": total_rallies,
        "classified_rallies": n_classified,
        "abstained_rallies": n_abstain,
        "classified_coverage": round(n_classified / max(1, total_rallies), 4),
        "abstain_rate": round(n_abstain / max(1, total_rallies), 4),
        "abstain_reason_counts": dict(abstain_reasons.most_common()),
        "outcome_distribution": classified_dist,
        "outcome_by_player": by_player_dist,
        "primary_attribution_distribution": primary_attr_dist,
        "attribution_tag_counts": dict(attr_tag_counts.most_common()),
        "fact_tag_counts": dict(fact_tag_counts.most_common()),
        "semantics_note": (
            "TERMINAL_LOSS_UNATTRIBUTED indicates insufficient detected pressure evidence and MUST NOT "
            "be interpreted as an unforced error. PRESSURED_LOSS vs TERMINAL_LOSS_UNATTRIBUTED is "
            "rule-based (not GT-verifiable from ShuttleSet win_reason/lose_reason)."
        ),
        "rallies": rally_records,
    }
