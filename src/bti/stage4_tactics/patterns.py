"""Stage 4 Deterministic Sliding-Window Tactical Commentary & Pattern Engine.

Produces `tactical_patterns.json` directly from v3.1.1 `match_tactical_ir.json`
with ZERO LLM calls and 100% auditable evidence chains:
  - Layer A (7 geometric/kinematic patterns from observed + analytics fields)
  - Layer B (5 Stage-3 semantic, attribute & reliability-routing patterns)
  - Strict `PATTERN_SUPPRESSED` circuit breaker whenever ANY stroke in the active
    window is ABSTAIN, requires_human_review=True, or part of an INCOMPLETE_RALLY.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from bti.schemas.tactical_ir import StrokeEvent, TacticalIRDocument


def _player_label(ir_doc: TacticalIRDocument, pid: str) -> str:
    info = ir_doc.pipeline_metadata.players.get(pid)
    if info is not None and info.name:
        return f"{pid} ({info.name})"
    return pid


def _opponent_pid(pid: str) -> str:
    if pid == "P1":
        return "P2"
    if pid == "P2":
        return "P1"
    return "UNKNOWN"


def _zone_depth(zone: str) -> str:
    if zone.startswith("front_"):
        return "front"
    if zone.startswith("mid_"):
        return "mid"
    if zone.startswith("back_"):
        return "back"
    return "UNKNOWN"


def _is_backhand_zone(
    zone: str,
    opp_handedness: str,
    opp_court_half: str,
) -> bool:
    """Determine whether a camera-frame interception zone targets the opponent's backhand wing.

    `classify_interception_zone` defines `left`/`right` in camera coordinates (left/right of screen):
      - `player_bottom` faces AWAY from camera -> right-handed backhand is `*_left`, left-handed is `*_right`.
      - `player_top` faces TOWARD camera -> mirrored! Right-handed backhand is `*_right`, left-handed is `*_left`.
    """
    if zone == "UNKNOWN" or opp_handedness not in ("R", "L") or opp_court_half not in ("player_top", "player_bottom"):
        return False
    if opp_court_half == "player_bottom":
        target_suffix = "_left" if opp_handedness == "R" else "_right"
    else:
        target_suffix = "_right" if opp_handedness == "R" else "_left"
    return zone.endswith(target_suffix)


def _is_clean_stroke(ev: StrokeEvent) -> bool:
    """Stroke-level cleanliness for live commentary windows.

    Note: Stage 4 statistical transition matrices (`engine.py`) still exclude entire
    `INCOMPLETE_RALLY` rallies by default. In live commentary (`patterns.py`), strokes
    occurring *before* a trailing `CAMERA_CUT_MID_RALLY` remain clean if they have no
    stroke-level conflicts or abstentions, while the cut stroke itself (`requires_human_review=True`)
    emits a single `PATTERN_SUPPRESSED` notice instead of spamming every prior stroke.
    """
    return (
        not ev.audit.requires_human_review
        and ev.inferred.inference_status == "ACCEPTED"
        and ev.inferred.canonical_action != "UNKNOWN"
    )


def _window_clean(evs: list[StrokeEvent]) -> bool:
    return all(_is_clean_stroke(e) for e in evs)


def _make_pattern(
    idx: int,
    layer: str,
    code: str,
    severity: str,
    player_id: str,
    evs: list[StrokeEvent],
    title: str,
    commentary: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pattern_id": f"PAT-{idx:04d}",
        "rally_id": evs[0].rally_id,
        "layer": layer,
        "code": code,
        "severity": severity,
        "player_id": player_id,
        "stroke_indices": [e.stroke_index for e in evs],
        "start_frame": evs[0].timing.hit_frame,
        "end_frame": evs[-1].timing.hit_frame,
        "start_pts": evs[0].timing.pts,
        "end_pts": evs[-1].timing.pts,
        "start_sec": evs[0].timing.timestamp_sec,
        "end_sec": evs[-1].timing.timestamp_sec,
        "title": title,
        "commentary": commentary,
        "evidence": evidence,
    }


def extract_tactical_patterns(ir_doc: TacticalIRDocument) -> dict[str, Any]:
    """Run deterministic Layer A + Layer B pattern matching with strict uncertainty circuit breaker."""
    by_rally: dict[int, list[StrokeEvent]] = defaultdict(list)
    for ev in ir_doc.events:
        by_rally[ev.rally_id].append(ev)

    patterns: list[dict[str, Any]] = []
    pat_seq = 0
    suppressed_count = 0

    def emit(
        layer: str,
        code: str,
        severity: str,
        player_id: str,
        evs: list[StrokeEvent],
        title: str,
        commentary: str,
        evidence: dict[str, Any],
    ) -> None:
        nonlocal pat_seq
        pat_seq += 1
        patterns.append(_make_pattern(pat_seq, layer, code, severity, player_id, evs, title, commentary, evidence))

    for rid in sorted(by_rally.keys()):
        evs = sorted(by_rally[rid], key=lambda e: e.stroke_index)
        n = len(evs)
        if n == 0:
            continue

        # Track cumulative per-player displacement across the rally
        cum_disp = {"P1": 0.0, "P2": 0.0}
        for ev in evs:
            opp = _opponent_pid(ev.observed.hitter_player_id)
            if (
                opp in cum_disp
                and isinstance(ev.analytics.opponent_displacement_m, (int, float))
                and not ev.observed.anchor_uncertainty_flag
            ):
                cum_disp[opp] += float(ev.analytics.opponent_displacement_m)

        for i, ev in enumerate(evs):
            h_pid = ev.observed.hitter_player_id
            o_pid = _opponent_pid(h_pid)
            h_lbl = _player_label(ir_doc, h_pid)
            o_lbl = _player_label(ir_doc, o_pid)

            # ------------------------------------------------------------------
            # CIRCUIT BREAKER: Explicit Pattern Suppressed on ABSTAIN / REVIEW / INCOMPLETE
            # ------------------------------------------------------------------
            if not _is_clean_stroke(ev):
                suppressed_count += 1
                reasons: list[str] = []
                if ev.rally_status != "COMPLETE":
                    reasons.append(ev.rally_status)
                if ev.inferred.inference_status != "ACCEPTED":
                    reasons.append(f"INFERENCE_{ev.inferred.inference_status}")
                reasons.extend(ev.audit.rule_conflict_flags)
                reason_txt = ", ".join(dict.fromkeys(reasons)) or "AUDIT_FLAGGED"
                emit(
                    "CIRCUIT_BREAKER",
                    "PATTERN_SUPPRESSED",
                    "suppressed",
                    h_pid,
                    [ev],
                    f"Pattern Suppressed (Stroke {ev.stroke_index})",
                    f"Stroke {ev.stroke_index} gated out ({reason_txt}); multi-stroke tactical chain paused to prevent hallucination.",
                    {
                        "reasons": list(dict.fromkeys(reasons)),
                        "shuttle_state_at_hit": ev.observed.shuttle_state_at_hit,
                        "shuttle_observed_ratio_window": ev.observed.shuttle_observed_ratio_window,
                        "modality_route": ev.inferred.modality_route,
                        "action_confidence": ev.inferred.action_confidence,
                    },
                )
                continue

            # ------------------------------------------------------------------
            # LAYER B-5: Reliability Routing Notice (Pose-Only Degradation)
            # ------------------------------------------------------------------
            if ev.inferred.modality_route == "pose_only":
                emit(
                    "B_SEMANTICS",
                    "RELIABILITY_POSE_ONLY",
                    "info",
                    h_pid,
                    [ev],
                    "Reliability Route: POSE_ONLY",
                    f"Shuttle track degraded (obs={ev.observed.shuttle_observed_ratio_window:.0%}); routed to Pose-Only head ({ev.inferred.canonical_action}, p={ev.inferred.action_confidence:.2f}).",
                    {
                        "shuttle_observed_ratio_window": ev.observed.shuttle_observed_ratio_window,
                        "pose_confidence_mean": ev.observed.pose_confidence_mean,
                        "canonical_action": ev.inferred.canonical_action,
                        "action_confidence": ev.inferred.action_confidence,
                    },
                )

            # ------------------------------------------------------------------
            # LAYER A-3: High Clear / Deep Reset (Top-Frame Exit or High Arc)
            # ------------------------------------------------------------------
            launch_ang = ev.observed.shuttle_2d_launch_angle_deg
            iv_sec = ev.analytics.stroke_to_stroke_interval_sec
            if ev.observed.shuttle_exited_top_frame is True or (
                isinstance(launch_ang, (int, float))
                and launch_ang > 45.0
                and isinstance(iv_sec, (int, float))
                and iv_sec > 1.10
            ):
                emit(
                    "A_GEOMETRY",
                    "HIGH_CLEAR_RESET",
                    "tactical",
                    h_pid,
                    [ev],
                    "High Deep Reset",
                    f"{h_lbl} lofts a deep high ball (exited_top={ev.observed.shuttle_exited_top_frame}, angle={launch_ang} deg), buying recovery time.",
                    {
                        "shuttle_exited_top_frame": ev.observed.shuttle_exited_top_frame,
                        "shuttle_2d_launch_angle_deg": launch_ang,
                        "stroke_to_stroke_interval_sec": iv_sec,
                        "canonical_action": ev.inferred.canonical_action,
                    },
                )

            # ------------------------------------------------------------------
            # LAYER A-4: Initiative / Pressure State (Attacking vs Defensive Scramble)
            # ------------------------------------------------------------------
            h_spd = ev.analytics.hitter_speed_at_hit_mps
            d_ctr = ev.analytics.distance_to_geometric_center_m
            if (
                ev.observed.contact_height_rel == "above_shoulder"
                and isinstance(launch_ang, (int, float))
                and launch_ang < -18.0
                and isinstance(h_spd, (int, float))
                and h_spd < 2.2
            ):
                emit(
                    "A_GEOMETRY",
                    "OFFENSIVE_PRESSURE",
                    "tactical",
                    h_pid,
                    [ev],
                    "High-Point Attacking Pressure",
                    f"{h_lbl} strikes stably above shoulder (v={h_spd:.2f} m/s) with steep downward launch ({launch_ang:.1f} deg).",
                    {
                        "contact_height_rel": ev.observed.contact_height_rel,
                        "shuttle_2d_launch_angle_deg": launch_ang,
                        "hitter_speed_at_hit_mps": h_spd,
                        "canonical_action": ev.inferred.canonical_action,
                    },
                )
            elif (
                ev.observed.contact_height_rel == "below_hip"
                and isinstance(h_spd, (int, float))
                and h_spd > 2.2
                and not ev.observed.anchor_uncertainty_flag
            ):
                emit(
                    "A_GEOMETRY",
                    "DEFENSIVE_SCRAMBLE",
                    "tactical",
                    h_pid,
                    [ev],
                    "Low-Contact Defensive Scramble",
                    f"{h_lbl} forced into a below-hip rescue at high running speed ({h_spd:.2f} m/s).",
                    {
                        "contact_height_rel": ev.observed.contact_height_rel,
                        "hitter_speed_at_hit_mps": h_spd,
                        "distance_to_geometric_center_m": d_ctr,
                        "canonical_action": ev.inferred.canonical_action,
                    },
                )

            # ------------------------------------------------------------------
            # LAYER A-6: Opponent Momentum Reversal (Pure Physical Vector Reversal)
            # ------------------------------------------------------------------
            v_pre = ev.analytics.opponent_vel_pre_hit_mps
            v_post = ev.analytics.opponent_vel_post_hit_mps
            if (
                not ev.observed.anchor_uncertainty_flag
                and isinstance(v_pre, tuple)
                and isinstance(v_post, tuple)
            ):
                sp_pre = float(np.hypot(v_pre[0], v_pre[1]))
                sp_post = float(np.hypot(v_post[0], v_post[1]))
                if sp_pre >= 1.35 and sp_post >= 1.35:
                    cos_t = float(np.clip((v_pre[0] * v_post[0] + v_pre[1] * v_post[1]) / (sp_pre * sp_post), -1.0, 1.0))
                    rev_deg = float(np.degrees(np.arccos(cos_t)))
                    if rev_deg >= 118.0:
                        emit(
                            "A_GEOMETRY",
                            "OPPONENT_MOMENTUM_REVERSAL",
                            "tactical",
                            h_pid,
                            [ev],
                            "Opponent Momentum Reversal",
                            f"{o_lbl} reverses movement direction sharply ({rev_deg:.0f} deg) on {h_lbl}'s {ev.inferred.canonical_action} (pre={sp_pre:.2f} -> post={sp_post:.2f} m/s).",
                            {
                                "reversal_angle_deg": round(rev_deg, 1),
                                "opp_speed_pre_mps": round(sp_pre, 2),
                                "opp_speed_post_mps": round(sp_post, 2),
                                "opponent_vel_pre_hit_mps": list(v_pre),
                                "opponent_vel_post_hit_mps": list(v_post),
                            },
                        )

            # ------------------------------------------------------------------
            # LAYER B-4: Confident Execution Style Highlight (Aroundhead / Backhand)
            # ------------------------------------------------------------------
            if ev.inferred.execution.is_aroundhead is True and ev.inferred.canonical_action in ("smash", "drop", "clear"):
                emit(
                    "B_SEMANTICS",
                    "AROUNDHEAD_ATTACK",
                    "tactical",
                    h_pid,
                    [ev],
                    f"Around-the-Head {ev.inferred.canonical_action.title()}",
                    f"{h_lbl} steps around to execute an overhead around-the-head {ev.inferred.canonical_action} (p={ev.inferred.action_confidence:.2f}).",
                    {
                        "canonical_action": ev.inferred.canonical_action,
                        "is_aroundhead": True,
                        "action_confidence": ev.inferred.action_confidence,
                    },
                )
            elif ev.inferred.execution.is_backhand is True and ev.inferred.canonical_action in ("clear", "drop", "drive_push"):
                emit(
                    "B_SEMANTICS",
                    "BACKHAND_EXECUTION",
                    "info",
                    h_pid,
                    [ev],
                    f"Backhand {ev.inferred.canonical_action.replace('_', '/').title()}",
                    f"{h_lbl} executes a backhand {ev.inferred.canonical_action} under pressure.",
                    {
                        "canonical_action": ev.inferred.canonical_action,
                        "is_backhand": True,
                        "action_confidence": ev.inferred.action_confidence,
                    },
                )

            # ------------------------------------------------------------------
            # MULTI-STROKE SLIDING WINDOWS (strictly require ALL strokes in window clean + explicit alternation!)
            # ------------------------------------------------------------------
            # 1) Layer A-2: Tempo Acceleration / Flat Exchange (3 consecutive fast flat alternating strokes)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                e0, e1, e2 = win3
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and e0.observed.hitter_player_id == h_pid
                    and e1.observed.hitter_player_id == o_pid
                ):
                    ivs = [e.analytics.stroke_to_stroke_interval_sec for e in win3]
                    angs = [e.observed.shuttle_2d_launch_angle_deg for e in win3]
                    if all(isinstance(x, (int, float)) and x < 0.58 for x in ivs) and all(
                        isinstance(a, (int, float)) and -22.0 <= a <= 25.0 for a in angs
                    ):
                        mean_iv = float(np.mean(ivs))  # type: ignore[arg-type]
                        emit(
                            "A_GEOMETRY",
                            "TEMPO_ACCELERATION",
                            "tactical",
                            h_pid,
                            win3,
                            "High-Speed Flat Exchange",
                            f"3-stroke rapid flat exchange averaging {mean_iv:.2f}s/stroke.",
                            {
                                "intervals_sec": ivs,
                                "mean_interval_sec": round(mean_iv, 3),
                                "launch_angles_deg": angs,
                            },
                        )

            # 2) Layer A-1: Front-Back Stretch / Cross-Court Pull (explicit H -> O -> H)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                prev_own, mid_opp, _ = win3
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and prev_own.observed.hitter_player_id == h_pid
                    and mid_opp.observed.hitter_player_id == o_pid
                ):
                    z1 = _zone_depth(prev_own.observed.estimated_interception_zone)
                    z2 = _zone_depth(ev.observed.estimated_interception_zone)
                    disps = [
                        float(e.analytics.opponent_displacement_m)
                        for e in (prev_own, ev)
                        if isinstance(e.analytics.opponent_displacement_m, (int, float))
                        and not e.observed.anchor_uncertainty_flag
                    ]
                    if (
                        {z1, z2} == {"front", "back"}
                        and disps
                        and max(disps) >= 3.0
                    ):
                        emit(
                            "A_GEOMETRY",
                            "FRONT_BACK_STRETCH",
                            "tactical",
                            h_pid,
                            win3,
                            "Front-Back Court Stretch",
                            f"{h_lbl} alternates {prev_own.observed.estimated_interception_zone} -> {ev.observed.estimated_interception_zone}, forcing {o_lbl} to cover up to {max(disps):.1f}m.",
                            {
                                "zones": [prev_own.observed.estimated_interception_zone, ev.observed.estimated_interception_zone],
                                "opponent_displacements_m": disps,
                                "actions": [prev_own.inferred.canonical_action, ev.inferred.canonical_action],
                            },
                        )
                    elif (
                        prev_own.analytics.shot_direction == "cross_court"
                        and ev.analytics.shot_direction == "cross_court"
                        and disps
                        and max(disps) >= 2.8
                    ):
                        emit(
                            "A_GEOMETRY",
                            "CROSS_COURT_PULL",
                            "tactical",
                            h_pid,
                            win3,
                            "Repeated Cross-Court Mobilization",
                            f"{h_lbl} chains back-to-back cross-court shots, stretching {o_lbl} ({max(disps):.1f}m displacement).",
                            {
                                "shot_directions": [prev_own.analytics.shot_direction, ev.analytics.shot_direction],
                                "opponent_displacements_m": disps,
                            },
                        )

            # 3) Layer A-5: Backhand-Side Pinning (explicit H -> O -> H + court-half mirrored backhand wing)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                prev_own, mid_opp, _ = win3
                opp_info = ir_doc.pipeline_metadata.players.get(o_pid)
                opp_hand = opp_info.handedness if opp_info is not None else "UNKNOWN"
                opp_half_prev = (
                    "player_top" if prev_own.observed.hitter_candidate == "player_bottom"
                    else ("player_bottom" if prev_own.observed.hitter_candidate == "player_top" else "UNKNOWN")
                )
                opp_half_cur = (
                    "player_top" if ev.observed.hitter_candidate == "player_bottom"
                    else ("player_bottom" if ev.observed.hitter_candidate == "player_top" else "UNKNOWN")
                )
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and prev_own.observed.hitter_player_id == h_pid
                    and mid_opp.observed.hitter_player_id == o_pid
                    and _is_backhand_zone(prev_own.observed.estimated_interception_zone, opp_hand, opp_half_prev)
                    and _is_backhand_zone(ev.observed.estimated_interception_zone, opp_hand, opp_half_cur)
                ):
                    emit(
                        "A_GEOMETRY",
                        "BACKHAND_SIDE_PINNING",
                        "tactical",
                        h_pid,
                        win3,
                        "Backhand-Side Pinning",
                        f"{h_lbl} pins {o_lbl} (handedness={opp_hand}, {opp_half_cur}) on the backhand wing for 2 consecutive shots ({prev_own.observed.estimated_interception_zone} -> {ev.observed.estimated_interception_zone}).",
                        {
                            "opponent_handedness": opp_hand,
                            "opponent_court_half": opp_half_cur,
                            "target_zones": [prev_own.observed.estimated_interception_zone, ev.observed.estimated_interception_zone],
                            "actions": [prev_own.inferred.canonical_action, ev.inferred.canonical_action],
                        },
                    )

            # 4) Layer B-1: Smash-and-Follow (explicit H -> O -> H: smash -> defense -> follow-up)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                e0, e1, e2 = win3
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and e0.observed.hitter_player_id == h_pid
                    and e1.observed.hitter_player_id == o_pid
                    and e0.inferred.canonical_action == "smash"
                    and e1.inferred.canonical_action in ("net", "lift", "drive_push")
                    and e2.inferred.canonical_action in ("rush", "net", "smash")
                ):
                    emit(
                        "B_SEMANTICS",
                        "SMASH_AND_FOLLOW",
                        "tactical",
                        h_pid,
                        win3,
                        "Smash-and-Follow Sequence",
                        f"{h_lbl} attacks with smash -> {o_lbl} defends ({e1.inferred.canonical_action}) -> {h_lbl} follows up ({e2.inferred.canonical_action}).",
                        {
                            "sequence_actions": [e0.inferred.canonical_action, e1.inferred.canonical_action, e2.inferred.canonical_action],
                            "confidences": [e0.inferred.action_confidence, e1.inferred.action_confidence, e2.inferred.action_confidence],
                        },
                    )

            # 5) Layer B-2: Clear/Drop-Smash Setup (explicit H -> O -> H: clear/drop -> reply -> smash)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                e0, e1, e2 = win3
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and e0.observed.hitter_player_id == h_pid
                    and e1.observed.hitter_player_id == o_pid
                    and e0.inferred.canonical_action in ("clear", "drop")
                    and e2.inferred.canonical_action == "smash"
                ):
                    emit(
                        "B_SEMANTICS",
                        "CLEAR_DROP_SMASH_SETUP",
                        "tactical",
                        h_pid,
                        win3,
                        "Mobilize-and-Smash Setup",
                        f"{h_lbl} opens the court with {e0.inferred.canonical_action} before accelerating into a smash.",
                        {
                            "setup_action": e0.inferred.canonical_action,
                            "opponent_reply": e1.inferred.canonical_action,
                            "finish_action": e2.inferred.canonical_action,
                            "confidences": [e0.inferred.action_confidence, e1.inferred.action_confidence, e2.inferred.action_confidence],
                        },
                    )

            # 6) Layer B-3: Net Dominance -> Forced Lift (explicit H -> O -> H: net -> net -> lift)
            if i >= 2:
                win3 = evs[i - 2 : i + 1]
                e0, e1, e2 = win3
                if (
                    _window_clean(win3)
                    and h_pid in ("P1", "P2")
                    and e0.observed.hitter_player_id == h_pid
                    and e1.observed.hitter_player_id == o_pid
                    and e0.inferred.canonical_action == "net"
                    and e1.inferred.canonical_action == "net"
                    and e2.inferred.canonical_action == "lift"
                ):
                    emit(
                        "B_SEMANTICS",
                        "NET_DOMINANCE_FORCED_LIFT",
                        "tactical",
                        e1.observed.hitter_player_id,
                        win3,
                        "Net Battle -> Forced Lift",
                        f"Tight net exchange forces {h_lbl} to lift out of the forecourt.",
                        {
                            "sequence_actions": ["net", "net", "lift"],
                            "forced_lifter": h_pid,
                        },
                    )

        # Layer A-7: Rally Load Milestone (end of long rally >= 8 strokes, honest lower-bound disclosure)
        n_clean_rally = sum(1 for e in evs if _is_clean_stroke(e))
        n_anc_unc_rally = sum(1 for e in evs if e.observed.anchor_uncertainty_flag)
        if n >= 8 and n_clean_rally >= 4:
            dur = round(float(evs[-1].timing.timestamp_sec - evs[0].timing.timestamp_sec), 2)
            is_lower_bound = (
                n_clean_rally < n
                or n_anc_unc_rally > 0
                or evs[0].rally_status != "COMPLETE"
            )
            qual_note = (
                f" [lower-bound; {n_clean_rally}/{n} clean strokes]"
                if is_lower_bound
                else ""
            )
            emit(
                "A_GEOMETRY",
                "RALLY_LOAD_SUMMARY",
                "info",
                "ALL",
                [evs[0], evs[-1]],
                f"Extended Rally ({n} Strokes, {dur:.1f}s)",
                f"{n}-stroke rally ({dur:.1f}s): P1 covered {cum_disp['P1']:.1f}m vs P2 {cum_disp['P2']:.1f}m{qual_note}.",
                {
                    "n_strokes": n,
                    "n_clean_strokes": n_clean_rally,
                    "n_anchor_uncertain_strokes": n_anc_unc_rally,
                    "rally_status": evs[0].rally_status,
                    "is_lower_bound": is_lower_bound,
                    "duration_sec": dur,
                    "p1_cumulative_disp_m": round(cum_disp["P1"], 2),
                    "p2_cumulative_disp_m": round(cum_disp["P2"], 2),
                },
            )

    code_counts: dict[str, int] = defaultdict(int)
    layer_counts: dict[str, int] = defaultdict(int)
    for p in patterns:
        code_counts[p["code"]] += 1
        layer_counts[p["layer"]] += 1

    return {
        "match_id": ir_doc.pipeline_metadata.match_id,
        "schema_version": ir_doc.pipeline_metadata.schema_version,
        "summary": {
            "total_patterns": len(patterns),
            "suppressed_events": suppressed_count,
            "by_layer": dict(sorted(layer_counts.items())),
            "by_code": dict(sorted(code_counts.items(), key=lambda kv: -kv[1])),
        },
        "patterns": patterns,
    }
