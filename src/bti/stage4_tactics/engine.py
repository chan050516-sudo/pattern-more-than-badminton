"""Stage 4 Core Tactical Analytics Engine (pure deterministic consumer of v3.1.1 Tactical IR).

By default filters out `requires_human_review=True`, `rally_status="INCOMPLETE_RALLY"`,
and `inference_status="ABSTAIN"` events before computing:
  1. Canonical action distribution & execution attribute rates per player (P1 / P2 / ALL).
  2. Action-to-action & full conditional tactical transition matrices:
     P(Return Action, Interception Zone | Incoming Action, Receiving Zone)
     strictly annotated with sample Support Counts (never hides small-N).
  3. Objective Spatial Three Metrics (Opponent Displacement, Distance to Geometric Center,
     Stroke-to-Stroke Interval) + v3.1.1 kinematics by player and by action.
  4. Oracle vs End-to-End transition matrix fidelity (L1 / TV error) for error-propagation audit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from bti.schemas.ontology import map_shuttleset_to_canonical
from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument
from bti.stage4_tactics.outcomes import classify_rally_outcomes
from bti.stage4_tactics.patterns import extract_tactical_patterns

CANONICAL_ORDER: tuple[str, ...] = (
    "serve",
    "clear",
    "smash",
    "drop",
    "drive_push",
    "lift",
    "net",
    "rush",
)


@dataclass
class TacticalFilterConfig:
    exclude_human_review: bool = True
    exclude_incomplete_rallies: bool = True
    exclude_abstained: bool = True
    min_transition_support: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _zone_depth(zone: str) -> str:
    if zone.startswith("front_"):
        return "front"
    if zone.startswith("mid_"):
        return "mid"
    if zone.startswith("back_"):
        return "back"
    return "UNKNOWN"


def _is_clean_event(ev: StrokeEvent, cfg: TacticalFilterConfig) -> bool:
    if cfg.exclude_incomplete_rallies and ev.rally_status != "COMPLETE":
        return False
    if cfg.exclude_human_review and ev.audit.requires_human_review:
        return False
    if cfg.exclude_abstained and (
        ev.inferred.inference_status != "ACCEPTED" or ev.inferred.canonical_action == "UNKNOWN"
    ):
        return False
    return True


def filter_clean_events(
    ir_doc: TacticalIRDocument,
    config: TacticalFilterConfig | None = None,
) -> tuple[list[StrokeEvent], dict[str, Any]]:
    """Apply Stage 4 audit gating and return (clean_events, filter_audit_summary)."""
    cfg = config or TacticalFilterConfig()
    total = len(ir_doc.events)
    n_incomplete = sum(1 for e in ir_doc.events if e.rally_status != "COMPLETE")
    n_review = sum(1 for e in ir_doc.events if e.audit.requires_human_review)
    n_abstain = sum(
        1 for e in ir_doc.events if e.inferred.inference_status != "ACCEPTED" or e.inferred.canonical_action == "UNKNOWN"
    )
    clean = [e for e in ir_doc.events if _is_clean_event(e, cfg)]
    summary = {
        "total_events": total,
        "clean_events": len(clean),
        "clean_coverage": round(len(clean) / max(1, total), 4),
        "flagged_incomplete_rally_events": n_incomplete,
        "flagged_human_review_events": n_review,
        "flagged_abstained_events": n_abstain,
        "filter_config": cfg.to_dict(),
    }
    return clean, summary


def _numeric_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "std": None, "p90": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _compute_action_dist_for_subset(events: Sequence[StrokeEvent]) -> dict[str, Any]:
    n = len(events)
    counts = Counter(e.inferred.canonical_action for e in events)
    dist = {c: int(counts.get(c, 0)) for c in CANONICAL_ORDER}
    ratios = {c: round(dist[c] / max(1, n), 4) for c in CANONICAL_ORDER}

    bh_known = [e.inferred.execution.is_backhand for e in events if isinstance(e.inferred.execution.is_backhand, bool)]
    ah_known = [e.inferred.execution.is_aroundhead for e in events if isinstance(e.inferred.execution.is_aroundhead, bool)]
    route_counts = Counter(e.inferred.modality_route for e in events)
    return {
        "n_events": n,
        "counts": dist,
        "ratios": ratios,
        "backhand_true_rate": round(sum(bh_known) / len(bh_known), 4) if bh_known else None,
        "backhand_known_n": len(bh_known),
        "aroundhead_true_rate": round(sum(ah_known) / len(ah_known), 4) if ah_known else None,
        "aroundhead_known_n": len(ah_known),
        "modality_routes": {r: int(route_counts.get(r, 0)) for r in ("dual_stream", "pose_only", "abstained")},
    }


def _compute_spatial_for_subset(events: Sequence[StrokeEvent]) -> dict[str, Any]:
    disp = [
        float(e.analytics.opponent_displacement_m)
        for e in events
        if isinstance(e.analytics.opponent_displacement_m, (int, float)) and not e.observed.anchor_uncertainty_flag
    ]
    d_center = [
        float(e.analytics.distance_to_geometric_center_m)
        for e in events
        if isinstance(e.analytics.distance_to_geometric_center_m, (int, float)) and not e.observed.anchor_uncertainty_flag
    ]
    interval = [
        float(e.analytics.stroke_to_stroke_interval_sec)
        for e in events
        if isinstance(e.analytics.stroke_to_stroke_interval_sec, (int, float))
    ]
    h_speed = [
        float(e.analytics.hitter_speed_at_hit_mps)
        for e in events
        if isinstance(e.analytics.hitter_speed_at_hit_mps, (int, float)) and not e.observed.anchor_uncertainty_flag
    ]
    dirs = Counter(e.analytics.shot_direction for e in events if e.analytics.shot_direction != "UNKNOWN")
    heights = Counter(e.observed.contact_height_rel for e in events if e.observed.contact_height_rel != "UNKNOWN")
    exited_known = [e.observed.shuttle_exited_top_frame for e in events if isinstance(e.observed.shuttle_exited_top_frame, bool)]
    return {
        "n_events": len(events),
        "opponent_displacement_m": _numeric_stats(disp),
        "distance_to_geometric_center_m": _numeric_stats(d_center),
        "stroke_to_stroke_interval_sec": _numeric_stats(interval),
        "hitter_speed_at_hit_mps": _numeric_stats(h_speed),
        "shot_direction_counts": {k: int(dirs.get(k, 0)) for k in ("straight", "cross_court", "center")},
        "contact_height_counts": {k: int(heights.get(k, 0)) for k in ("above_shoulder", "mid_body", "below_hip")},
        "shuttle_exited_top_rate": round(sum(exited_known) / len(exited_known), 4) if exited_known else None,
        "shuttle_exited_top_n": len(exited_known),
    }


def _collect_valid_pairs(
    ir_doc: TacticalIRDocument,
    cfg: TacticalFilterConfig,
) -> list[tuple[StrokeEvent, StrokeEvent]]:
    """Collect strictly adjacent clean (incoming, return) pairs inside the same rally."""
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    pairs: list[tuple[StrokeEvent, StrokeEvent]] = []
    for rid in sorted(by_rally.keys()):
        r_evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        for prev_e, cur_e in zip(r_evs[:-1], r_evs[1:]):
            if cur_e.stroke_index != prev_e.stroke_index + 1:
                continue
            if not (_is_clean_event(prev_e, cfg) and _is_clean_event(cur_e, cfg)):
                continue
            pairs.append((prev_e, cur_e))
    return pairs


def _build_action_transition_rows(
    pairs: Sequence[tuple[StrokeEvent, StrokeEvent]],
    player_scope: str,
) -> list[dict[str, Any]]:
    cond_totals: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for prev_e, cur_e in pairs:
        if player_scope != "ALL" and cur_e.observed.hitter_player_id != player_scope:
            continue
        inc_a = prev_e.inferred.canonical_action
        ret_a = cur_e.inferred.canonical_action
        cond_totals[inc_a] += 1
        pair_counts[(inc_a, ret_a)] += 1

    rows: list[dict[str, Any]] = []
    for inc_a in CANONICAL_ORDER:
        sup = int(cond_totals.get(inc_a, 0))
        for ret_a in CANONICAL_ORDER:
            cnt = int(pair_counts.get((inc_a, ret_a), 0))
            rows.append(
                {
                    "player_scope": player_scope,
                    "incoming_action": inc_a,
                    "return_action": ret_a,
                    "pair_count": cnt,
                    "condition_support": sup,
                    "probability": round(cnt / sup, 4) if sup > 0 else 0.0,
                }
            )
    return rows


def _build_conditional_zone_transition_rows(
    pairs: Sequence[tuple[StrokeEvent, StrokeEvent]],
    player_scope: str,
    use_depth_zones: bool = False,
) -> list[dict[str, Any]]:
    """Compute P(Return Action, Interception Zone | Incoming Action, Receiving Zone) with support."""
    cond_totals: Counter[tuple[str, str]] = Counter()
    cell_counts: Counter[tuple[str, str, str, str]] = Counter()
    for prev_e, cur_e in pairs:
        if player_scope != "ALL" and cur_e.observed.hitter_player_id != player_scope:
            continue
        inc_a = prev_e.inferred.canonical_action
        ret_a = cur_e.inferred.canonical_action
        rec_z_raw = prev_e.observed.estimated_interception_zone
        int_z_raw = cur_e.observed.estimated_interception_zone
        if rec_z_raw == "UNKNOWN" or int_z_raw == "UNKNOWN":
            continue
        rec_z = _zone_depth(rec_z_raw) if use_depth_zones else rec_z_raw
        int_z = _zone_depth(int_z_raw) if use_depth_zones else int_z_raw
        if rec_z == "UNKNOWN" or int_z == "UNKNOWN":
            continue
        cond_totals[(inc_a, rec_z)] += 1
        cell_counts[(inc_a, rec_z, ret_a, int_z)] += 1

    rows: list[dict[str, Any]] = []
    for (inc_a, rec_z, ret_a, int_z), cnt in sorted(
        cell_counts.items(),
        key=lambda kv: (-cond_totals[(kv[0][0], kv[0][1])], -kv[1], kv[0]),
    ):
        sup = int(cond_totals[(inc_a, rec_z)])
        rows.append(
            {
                "player_scope": player_scope,
                "zone_granularity": "depth_3zone" if use_depth_zones else "grid_9zone",
                "incoming_action": inc_a,
                "receiving_zone": rec_z,
                "return_action": ret_a,
                "interception_zone": int_z,
                "pair_count": int(cnt),
                "condition_support": sup,
                "probability": round(cnt / sup, 4) if sup > 0 else 0.0,
            }
        )
    return rows


def _compute_rally_loads(ir_doc: TacticalIRDocument) -> list[dict[str, Any]]:
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    rows: list[dict[str, Any]] = []
    for rid in sorted(by_rally.keys()):
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        p_disp: dict[str, float] = defaultdict(float)
        intervals: list[float] = []
        for ev in evs:
            # opponent_displacement_m measures displacement of the opponent of ev.observed.hitter_player_id
            h_pid = ev.observed.hitter_player_id
            o_pid = "P2" if h_pid == "P1" else ("P1" if h_pid == "P2" else "UNKNOWN")
            if (
                o_pid in ("P1", "P2")
                and isinstance(ev.analytics.opponent_displacement_m, (int, float))
                and not ev.observed.anchor_uncertainty_flag
            ):
                p_disp[o_pid] += float(ev.analytics.opponent_displacement_m)
            if isinstance(ev.analytics.stroke_to_stroke_interval_sec, (int, float)):
                intervals.append(float(ev.analytics.stroke_to_stroke_interval_sec))

        g_num = evs[0].rally_context.game_number if evs[0].rally_context else None
        rows.append(
            {
                "rally_id": rid,
                "game_number": g_num,
                "rally_status": evs[0].rally_status,
                "n_strokes": len(evs),
                "n_review_flagged": sum(1 for e in evs if e.audit.requires_human_review),
                "n_abstained": sum(1 for e in evs if e.inferred.inference_status != "ACCEPTED"),
                "start_frame": evs[0].timing.hit_frame,
                "end_frame": evs[-1].timing.hit_frame,
                "duration_sec": round(float(evs[-1].timing.timestamp_sec - evs[0].timing.timestamp_sec), 3),
                "p1_cumulative_disp_m": round(p_disp["P1"], 2),
                "p2_cumulative_disp_m": round(p_disp["P2"], 2),
                "mean_interval_sec": round(float(np.mean(intervals)), 3) if intervals else None,
            }
        )
    return rows


def _extract_score_pair(sc: dict[str, int] | tuple[int, int] | None) -> tuple[int, int] | None:
    if sc is None:
        return None
    if isinstance(sc, dict):
        if "P1" in sc and "P2" in sc:
            return (int(sc["P1"]), int(sc["P2"]))
        return None
    return (int(sc[0]), int(sc[1]))


def _compute_scoring_attribution(
    ir_doc: TacticalIRDocument,
    cfg: TacticalFilterConfig,
) -> dict[str, Any] | None:
    """Compute audit-gated rally win/loss causality when Stage 2.5 scoreboard data is present.

    Returns None when no rally has a valid scoreboard `rally_winner` in ('P1', 'P2').
    Strictly gates on:
      - `rally_winner in ('P1', 'P2')`
      - `score_sync_flags` empty
      - `rally_status == 'COMPLETE'` (when `cfg.exclude_incomplete_rallies` is True)
      - clean audited strokes for stroke-level / ending-window breakdowns
    """
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    total_rallies = len(by_rally)
    if total_rallies == 0:
        return None

    # Identify rallies with valid, conflict-free scoreboard winner & complete rally status
    scored_rallies: dict[int, dict[str, Any]] = {}
    any_scored_winner = False
    for rid, evs in sorted(by_rally.items()):
        evs_sorted = sorted(evs, key=lambda e: e.stroke_index)
        rc = evs_sorted[0].rally_context
        if rc is None or rc.rally_winner not in ("P1", "P2"):
            continue
        any_scored_winner = True
        if set(rc.score_sync_flags) - {"SCORE_GAP_UNILATERAL_INFERRED"}:
            continue
        if cfg.exclude_incomplete_rallies and evs_sorted[0].rally_status != "COMPLETE":
            continue
        scored_rallies[rid] = {
            "winner": rc.rally_winner,
            "game_number": rc.game_number,
            "score_before": _extract_score_pair(rc.score_before),
            "score_after": _extract_score_pair(rc.score_after),
            "unilateral_inferred": "SCORE_GAP_UNILATERAL_INFERRED" in rc.score_sync_flags,
            "events": evs_sorted,
        }

    if not any_scored_winner:
        return None

    n_valid = len(scored_rallies)
    coverage = round(n_valid / max(1, total_rallies), 4)

    # 1. Ending-window (last 2 strokes of each rally) action win rate by player
    ending_stats: dict[str, dict[str, dict[str, int]]] = {
        pid: {act: {"wins": 0, "support_n": 0} for act in CANONICAL_ORDER}
        for pid in ("P1", "P2")
    }
    for info in scored_rallies.values():
        winner = info["winner"]
        evs_s = info["events"]
        max_idx = evs_s[-1].stroke_index
        for ev in evs_s:
            if ev.stroke_index < max_idx - 1:
                continue
            if not _is_clean_event(ev, cfg):
                continue
            pid = ev.observed.hitter_player_id
            act = ev.inferred.canonical_action
            if pid in ending_stats and act in ending_stats[pid]:
                ending_stats[pid][act]["support_n"] += 1
                if pid == winner:
                    ending_stats[pid][act]["wins"] += 1

    ending_win_rates: dict[str, dict[str, Any]] = {}
    for pid in ("P1", "P2"):
        ending_win_rates[pid] = {}
        for act in CANONICAL_ORDER:
            sup = ending_stats[pid][act]["support_n"]
            wins = ending_stats[pid][act]["wins"]
            ending_win_rates[pid][act] = {
                "wins": wins,
                "support_n": sup,
                "win_rate": round(wins / sup, 4) if sup > 0 else None,
            }

    # 2. Tactical pattern win rates (deduplicated per rally + player + pattern code)
    pat_doc = extract_tactical_patterns(ir_doc)
    tracked_codes = (
        "SMASH_AND_FOLLOW",
        "NET_DOMINANCE_FORCED_LIFT",
        "FRONT_BACK_STRETCH",
        "CROSS_COURT_PULL",
        "BACKHAND_SIDE_PINNING",
        "DEFENSIVE_SCRAMBLE",
        "OFFENSIVE_PRESSURE",
        "TEMPO_ACCELERATION",
        "HIGH_CLEAR_RESET",
        "OPPONENT_MOMENTUM_REVERSAL",
    )
    seen_pat_rally: set[tuple[int, str, str]] = set()
    pat_agg: dict[str, dict[str, dict[str, int]]] = {
        code: {scope: {"wins": 0, "support_n": 0} for scope in ("ALL", "P1", "P2")}
        for code in tracked_codes
    }
    for p in pat_doc["patterns"]:
        code = p["code"]
        rid = int(p["rally_id"])
        pid = p["player_id"]
        if code not in pat_agg or rid not in scored_rallies or pid not in ("P1", "P2"):
            continue
        key = (rid, pid, code)
        if key in seen_pat_rally:
            continue
        seen_pat_rally.add(key)
        won = 1 if scored_rallies[rid]["winner"] == pid else 0
        for scope in ("ALL", pid):
            pat_agg[code][scope]["support_n"] += 1
            pat_agg[code][scope]["wins"] += won

    pattern_win_rates: dict[str, Any] = {}
    for code in tracked_codes:
        pattern_win_rates[code] = {}
        for scope in ("ALL", "P1", "P2"):
            sup = pat_agg[code][scope]["support_n"]
            wins = pat_agg[code][scope]["wins"]
            pattern_win_rates[code][scope] = {
                "wins": wins,
                "support_n": sup,
                "win_rate": round(wins / sup, 4) if sup > 0 else None,
            }

    # 3. Clutch (max(score_before) >= 18) vs Regular (< 18) shot distribution & loss tendency
    buckets: dict[str, list[dict[str, Any]]] = {"clutch_ge18": [], "regular_lt18": []}
    for info in scored_rallies.values():
        sb = info["score_before"]
        if sb is None:
            continue
        # For unilateral-inferred rallies (where exact score_before may be 1-2 pts above lower bound),
        # only assign to a bucket when both bounds lie strictly on the same side of 18.
        if info.get("unilateral_inferred"):
            sa = info["score_after"]
            if max(sb[0], sb[1]) >= 18:
                bkey = "clutch_ge18"
            elif sa is not None and max(sa[0], sa[1]) < 18:
                bkey = "regular_lt18"
            elif max(sb[0], sb[1]) + 2 < 18:
                bkey = "regular_lt18"
            else:
                continue
        else:
            bkey = "clutch_ge18" if max(sb[0], sb[1]) >= 18 else "regular_lt18"
        buckets[bkey].append(info)

    clutch_vs_regular: dict[str, Any] = {}
    for bkey, rlist in buckets.items():
        clean_strokes = [e for r in rlist for e in r["events"] if _is_clean_event(e, cfg)]
        act_counts = Counter(e.inferred.canonical_action for e in clean_strokes)
        n_st = len(clean_strokes)
        # Losing player's final clean stroke in the rally (error / losing-shot tendency)
        loser_final_acts: Counter[str] = Counter()
        loser_final_n = 0
        p1_wins = sum(1 for r in rlist if r["winner"] == "P1")
        p2_wins = sum(1 for r in rlist if r["winner"] == "P2")
        for r in rlist:
            loser = "P2" if r["winner"] == "P1" else "P1"
            loser_clean = [e for e in r["events"] if e.observed.hitter_player_id == loser and _is_clean_event(e, cfg)]
            if loser_clean:
                loser_final_acts[loser_clean[-1].inferred.canonical_action] += 1
                loser_final_n += 1

        clutch_vs_regular[bkey] = {
            "support_rallies_n": len(rlist),
            "p1_wins": p1_wins,
            "p2_wins": p2_wins,
            "support_clean_strokes_n": n_st,
            "action_counts": {c: int(act_counts.get(c, 0)) for c in CANONICAL_ORDER},
            "action_ratios": {c: round(act_counts.get(c, 0) / max(1, n_st), 4) for c in CANONICAL_ORDER},
            "losing_player_final_stroke_support_n": loser_final_n,
            "losing_player_final_stroke_counts": {c: int(loser_final_acts.get(c, 0)) for c in CANONICAL_ORDER},
            "losing_player_final_stroke_ratios": {
                c: round(loser_final_acts.get(c, 0) / max(1, loser_final_n), 4) for c in CANONICAL_ORDER
            },
        }

    return {
        "total_rallies": total_rallies,
        "valid_scored_clean_rallies": n_valid,
        "scored_rally_coverage": coverage,
        "ending_window_win_rate_by_player_action": ending_win_rates,
        "pattern_win_rate": pattern_win_rates,
        "clutch_vs_regular": clutch_vs_regular,
        "rally_outcomes": classify_rally_outcomes(ir_doc, pat_doc),
    }


def analyze_tactical_ir(
    ir_doc: TacticalIRDocument,
    config: TacticalFilterConfig | None = None,
) -> dict[str, Any]:
    """Run full Stage 4 deterministic tactical analytics on a v3.1.1 TacticalIRDocument."""
    cfg = config or TacticalFilterConfig()
    clean_events, filter_audit = filter_clean_events(ir_doc, cfg)
    valid_pairs = _collect_valid_pairs(ir_doc, cfg)

    players_meta = {
        pid: {"name": p.name, "handedness": p.handedness}
        for pid, p in ir_doc.pipeline_metadata.players.items()
    }
    player_scopes = ["ALL"] + sorted(
        {e.observed.hitter_player_id for e in clean_events if e.observed.hitter_player_id != "UNKNOWN"}
    )

    action_dist_by_player = {
        scope: _compute_action_dist_for_subset(
            clean_events if scope == "ALL" else [e for e in clean_events if e.observed.hitter_player_id == scope]
        )
        for scope in player_scopes
    }
    spatial_by_player = {
        scope: _compute_spatial_for_subset(
            clean_events if scope == "ALL" else [e for e in clean_events if e.observed.hitter_player_id == scope]
        )
        for scope in player_scopes
    }
    spatial_by_action = {
        act: _compute_spatial_for_subset([e for e in clean_events if e.inferred.canonical_action == act])
        for act in CANONICAL_ORDER
    }

    action_transitions: list[dict[str, Any]] = []
    cond_transitions_9zone: list[dict[str, Any]] = []
    cond_transitions_depth: list[dict[str, Any]] = []
    for scope in player_scopes:
        action_transitions.extend(_build_action_transition_rows(valid_pairs, scope))
        cond_transitions_9zone.extend(_build_conditional_zone_transition_rows(valid_pairs, scope, use_depth_zones=False))
        cond_transitions_depth.extend(_build_conditional_zone_transition_rows(valid_pairs, scope, use_depth_zones=True))

    top_tactical_tendencies = [
        r for r in cond_transitions_depth
        if r["player_scope"] != "ALL" and r["condition_support"] >= cfg.min_transition_support and r["pair_count"] >= 2
    ]
    top_tactical_tendencies.sort(key=lambda r: (-r["probability"], -r["condition_support"]))

    return {
        "match_id": ir_doc.pipeline_metadata.match_id,
        "schema_version": ir_doc.pipeline_metadata.schema_version,
        "code_revision": ir_doc.pipeline_metadata.code_revision,
        "players": players_meta,
        "filter_audit": filter_audit,
        "n_valid_transition_pairs": len(valid_pairs),
        "action_distribution_by_player": action_dist_by_player,
        "spatial_metrics_by_player": spatial_by_player,
        "spatial_metrics_by_action": spatial_by_action,
        "transition_matrix_action": action_transitions,
        "transition_matrix_conditional_9zone": cond_transitions_9zone,
        "transition_matrix_conditional_depth": cond_transitions_depth,
        "top_tactical_tendencies": top_tactical_tendencies[:30],
        "rally_loads": _compute_rally_loads(ir_doc),
        "scoring_attribution": _compute_scoring_attribution(ir_doc, cfg),
    }


def _transition_matrix_from_pairs(pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Return (row_probs [8,8], row_counts [8]) for canonical action pairs."""
    idx = {c: i for i, c in enumerate(CANONICAL_ORDER)}
    mat = np.zeros((len(CANONICAL_ORDER), len(CANONICAL_ORDER)), dtype=np.float64)
    for a, b in pairs:
        if a in idx and b in idx:
            mat[idx[a], idx[b]] += 1.0
    row_sums = mat.sum(axis=1)
    probs = np.zeros_like(mat)
    for i in range(len(CANONICAL_ORDER)):
        if row_sums[i] > 0:
            probs[i] = mat[i] / row_sums[i]
    return probs, row_sums


def compute_oracle_vs_e2e_transition_fidelity(
    set_csv_paths: Sequence[str | Path],
    ir_doc: TacticalIRDocument,
) -> dict[str, Any]:
    """Quantify upstream error propagation onto downstream action transition matrices (Proposal Sec 9.3).

    Compares ShuttleSet GT (Oracle) transition matrix P(Return | Incoming) against:
      - E2E Unfiltered (all consecutive strokes with top-1 action_probs, no audit filtering)
      - E2E Clean Audited (Stage 4 default: excludes ABSTAIN, INCOMPLETE_RALLY, requires_human_review)
    """
    gt_pairs: list[tuple[str, str]] = []
    for p in set_csv_paths:
        df = pd.read_csv(p).dropna(subset=["frame_num", "type"])
        for _, grp in df.groupby("rally"):
            grp = grp.sort_values("ball_round")
            prev_round: int | None = None
            prev_act: str | None = None
            for _, r in grp.iterrows():
                br = int(float(r["ball_round"]))
                act = map_shuttleset_to_canonical(str(r["type"]))
                if prev_act is not None and prev_round is not None and br == prev_round + 1:
                    if prev_act != "UNKNOWN" and act != "UNKNOWN":
                        gt_pairs.append((prev_act, act))
                prev_round = br
                prev_act = act

    gt_probs, gt_sup = _transition_matrix_from_pairs(gt_pairs)
    gt_weights = gt_sup / max(1.0, gt_sup.sum())

    # E2E Unfiltered: use argmax(action_probs) even on abstained/review events
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)
    unfilt_pairs: list[tuple[str, str]] = []
    for rid in sorted(by_rally.keys()):
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        for p_e, c_e in zip(evs[:-1], evs[1:]):
            if c_e.stroke_index != p_e.stroke_index + 1:
                continue
            pa = (
                max(p_e.inferred.action_probs.items(), key=lambda x: x[1])[0]
                if p_e.inferred.action_probs
                else p_e.inferred.canonical_action
            )
            ca = (
                max(c_e.inferred.action_probs.items(), key=lambda x: x[1])[0]
                if c_e.inferred.action_probs
                else c_e.inferred.canonical_action
            )
            if pa != "UNKNOWN" and ca != "UNKNOWN":
                unfilt_pairs.append((pa, ca))

    # E2E Clean Audited
    clean_pairs_ev = _collect_valid_pairs(ir_doc, TacticalFilterConfig())
    clean_pairs = [(p.inferred.canonical_action, c.inferred.canonical_action) for p, c in clean_pairs_ev]

    def _fidelity(pred_pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
        pr_probs, pr_sup = _transition_matrix_from_pairs(pred_pairs)
        row_l1 = np.sum(np.abs(pr_probs - gt_probs), axis=1)
        row_tv = 0.5 * row_l1
        # Support-weighted average row TV & L1 (weights = GT incoming-action frequency)
        weighted_l1 = float(np.sum(gt_weights * row_l1))
        weighted_tv = float(np.sum(gt_weights * row_tv))
        # Joint distribution L1 across all 64 (incoming, return) cells
        gt_joint = np.zeros((8, 8), dtype=np.float64)
        pr_joint = np.zeros((8, 8), dtype=np.float64)
        idx = {c: i for i, c in enumerate(CANONICAL_ORDER)}
        for a, b in gt_pairs:
            gt_joint[idx[a], idx[b]] += 1.0
        for a, b in pred_pairs:
            if a in idx and b in idx:
                pr_joint[idx[a], idx[b]] += 1.0
        gt_joint /= max(1.0, gt_joint.sum())
        pr_joint /= max(1.0, pr_joint.sum())
        joint_l1 = float(np.sum(np.abs(pr_joint - gt_joint)))

        per_row = {
            c: {
                "gt_support": int(gt_sup[i]),
                "pred_support": int(pr_sup[i]),
                "row_l1": round(float(row_l1[i]), 4),
                "row_tv": round(float(row_tv[i]), 4),
            }
            for i, c in enumerate(CANONICAL_ORDER)
            if gt_sup[i] > 0
        }
        return {
            "n_pairs": len(pred_pairs),
            "pair_coverage_vs_gt": round(len(pred_pairs) / max(1, len(gt_pairs)), 4),
            "weighted_row_l1": round(weighted_l1, 4),
            "weighted_row_tv": round(weighted_tv, 4),
            "joint_64cell_l1": round(joint_l1, 4),
            "per_incoming_action": per_row,
        }

    return {
        "n_gt_pairs": len(gt_pairs),
        "e2e_unfiltered": _fidelity(unfilt_pairs),
        "e2e_clean_audited": _fidelity(clean_pairs),
    }
