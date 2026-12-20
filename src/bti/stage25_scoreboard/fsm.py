"""Deterministic BWF 21-point (30-cap, best-of-3) Badminton Scoring State Machine.

Anti-deadlock design:
  - Clean single-point transitions (+1 / 0 or 0 / +1) deterministically infer rally_winner.
  - Set rollovers (game point -> 0-0 / 1-0 / 0-1) advance game_number (1 -> 2 -> 3) and
    infer the game-ending rally winner when unique.
  - Missed short rallies (delta in {2, 3}): NEVER fabricates a winner; emits UNKNOWN +
    SCORE_GAP_REANCHORED and confirms re-anchoring as soon as the next window continues
    consistently (or rejects a 1-window OCR glitch if the next window resumes the old score).
  - Illegal transitions (decreases, >30, delta > 3): emits SCORE_SYNC_CONFLICT and holds
    the previous reliable state until >= 2 consecutive self-consistent windows re-anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

WinnerType = Literal["P1", "P2", "UNKNOWN"]
ScorePair = tuple[int, int]


@dataclass(frozen=True)
class WindowScoreObservation:
    p1_score: int | None
    p2_score: int | None
    confidence: float | None
    n_valid_frames: int = 0
    n_total_frames: int = 0
    game_col_count: int | None = None
    unstable: bool = False

    @property
    def score(self) -> ScorePair | None:
        if self.p1_score is None or self.p2_score is None:
            return None
        return (self.p1_score, self.p2_score)


@dataclass(frozen=True)
class RallyWindowInput:
    rally_id: int
    before_obs: WindowScoreObservation | None = None
    after_obs: WindowScoreObservation | None = None


@dataclass
class RallyScoreResult:
    rally_id: int
    game_number: int | None
    score_before: dict[str, int] | None
    score_after: dict[str, int] | None
    rally_winner: WinnerType = "UNKNOWN"
    score_confidence: float | None = None
    score_sync_flags: list[str] = field(default_factory=list)


def _as_score_dict(sc: ScorePair | None) -> dict[str, int] | None:
    if sc is None:
        return None
    return {"P1": int(sc[0]), "P2": int(sc[1])}


def is_valid_bwf_score(p1: int, p2: int) -> bool:
    if p1 < 0 or p2 < 0 or p1 > 30 or p2 > 30:
        return False
    hi, lo = max(p1, p2), min(p1, p2)
    # Scores above 21 are only legal in deuce progression (hi - lo <= 2, or 30-29)
    if hi > 21 and (hi - lo) > 2:
        return False
    return True


def game_winner_of_score(sc: ScorePair) -> Literal["P1", "P2"] | None:
    p1, p2 = sc
    if (p1 >= 21 and (p1 - p2) >= 2) or p1 == 30:
        return "P1"
    if (p2 >= 21 and (p2 - p1) >= 2) or p2 == 30:
        return "P2"
    return None


def _one_point_game_winners(sc: ScorePair) -> list[tuple[Literal["P1", "P2"], ScorePair]]:
    p1, p2 = sc
    out: list[tuple[Literal["P1", "P2"], ScorePair]] = []
    if game_winner_of_score((p1 + 1, p2)) == "P1":
        out.append(("P1", (p1 + 1, p2)))
    if game_winner_of_score((p1, p2 + 1)) == "P2":
        out.append(("P2", (p1, p2 + 1)))
    return out


def _is_clean_step(prev_sc: ScorePair, next_sc: ScorePair) -> Literal["P1", "P2"] | None:
    dp1 = next_sc[0] - prev_sc[0]
    dp2 = next_sc[1] - prev_sc[1]
    if dp1 == 1 and dp2 == 0 and is_valid_bwf_score(*next_sc):
        return "P1"
    if dp1 == 0 and dp2 == 1 and is_valid_bwf_score(*next_sc):
        return "P2"
    return None


def _is_small_forward_gap(prev_sc: ScorePair, next_sc: ScorePair) -> bool:
    dp1 = next_sc[0] - prev_sc[0]
    dp2 = next_sc[1] - prev_sc[1]
    return dp1 >= 0 and dp2 >= 0 and 2 <= (dp1 + dp2) <= 3 and is_valid_bwf_score(*next_sc)


def _is_consistent_continuation(base_sc: ScorePair, next_sc: ScorePair) -> bool:
    """True if next_sc cleanly continues from base_sc (+1, +2/+3 gap, or legal set rollover)."""
    if _is_clean_step(base_sc, next_sc) is not None:
        return True
    if _is_small_forward_gap(base_sc, next_sc):
        return True
    if (game_winner_of_score(base_sc) is not None or _one_point_game_winners(base_sc)) and next_sc in (
        (0, 0),
        (1, 0),
        (0, 1),
    ):
        return True
    return False


def run_scoring_fsm(rally_inputs: list[RallyWindowInput]) -> list[RallyScoreResult]:
    """Run BWF 21-point scoring FSM across ordered rally observations."""
    if not rally_inputs:
        return []

    results: list[RallyScoreResult] = []
    current_game: int = 1
    rallies_in_current_game: int = 0
    current_score: ScorePair | None = None
    # Pending re-anchor candidate awaiting 2nd consecutive self-consistent window:
    # tuple of (candidate_score, candidate_game, origin_flag)
    pending_reanchor: tuple[ScorePair, int, str] | None = None

    def _can_rollover() -> bool:
        # A BWF 21-pt game cannot roll over unless the current game has reached late-game
        # score (>=19, allowing at most 2 missed set-ending rallies) AND is not a fresh game start.
        return (
            current_game < 3
            and current_score is not None
            and max(current_score) >= 19
            and (rallies_in_current_game >= 10 or max(current_score) >= 20)
        )

    for idx, inp in enumerate(rally_inputs):
        rallies_in_current_game += 1
        flags: list[str] = []

        # 1. Handle explicit before_obs (every rally's LIVE_MAIN_CAM opening)
        next_before_obs = (
            rally_inputs[idx + 1].before_obs
            if (idx + 1 < len(rally_inputs))
            else None
        )
        if inp.before_obs is not None and inp.before_obs.score is not None and not inp.before_obs.unstable:
            b_sc = inp.before_obs.score
            if is_valid_bwf_score(*b_sc):
                if current_score is None:
                    current_score = b_sc
                    if inp.before_obs.game_col_count in (1, 2, 3):
                        current_game = int(inp.before_obs.game_col_count)
                else:
                    col_adv = (
                        inp.before_obs.game_col_count is not None
                        and inp.before_obs.game_col_count == current_game + 1
                        and _can_rollover()
                    )
                    at_set_end = (
                        game_winner_of_score(current_score) is not None
                        or bool(_one_point_game_winners(current_score))
                    ) and _can_rollover()
                    if (at_set_end or col_adv) and (b_sc[0] + b_sc[1]) <= 4:
                        # Clean set rollover detected at the start of the new game
                        current_game += 1
                        rallies_in_current_game = 1
                        current_score = b_sc
                        pending_reanchor = None
                    elif b_sc != current_score:
                        # Check if a short rally was missed BEFORE this rally: accept b_sc if it
                        # advances monotonically (+1..+3) from current_score AND is corroborated by
                        # either after_obs or next_before_obs (+1 step from b_sc).
                        dp1 = b_sc[0] - current_score[0]
                        dp2 = b_sc[1] - current_score[1]
                        is_monotonic_ahead = dp1 >= 0 and dp2 >= 0 and 1 <= (dp1 + dp2) <= 3
                        corroborated = False
                        for cand_after in (inp.after_obs, next_before_obs):
                            if (
                                cand_after is not None
                                and cand_after.score is not None
                                and not cand_after.unstable
                                and _is_clean_step(b_sc, cand_after.score) is not None
                            ):
                                corroborated = True
                                break
                        if is_monotonic_ahead and corroborated:
                            current_score = b_sc
                            pending_reanchor = None

        # Bootstrap initial (0, 0) if Rally 1 before_obs was missing/unstable but after_obs is (1, 0)/(0, 1)
        if current_score is None and idx == 0 and inp.after_obs is not None and inp.after_obs.score is not None:
            if inp.after_obs.score in ((1, 0), (0, 1)):
                current_score = (0, 0)
            elif is_valid_bwf_score(*inp.after_obs.score):
                current_score = inp.after_obs.score
                if inp.after_obs.game_col_count in (1, 2, 3):
                    current_game = int(inp.after_obs.game_col_count)
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before=None,
                        score_after=_as_score_dict(current_score),
                        rally_winner="UNKNOWN",
                        score_confidence=inp.after_obs.confidence,
                        score_sync_flags=["SCORE_GAP_REANCHORED"],
                    )
                )
                continue

        # Choose the best post-rally score observation:
        # Prefer `after_obs` whenever it yields a clean +1 step (or game-winning rollover);
        # otherwise, if `next_before_obs` (next rally's LIVE_MAIN_CAM opening) gives a clean +1
        # step (or 1-pt game-win -> 0-0 rollover), use it to rescue delayed-umpire/replay gaps!
        obs = inp.after_obs
        after_is_clean = (
            obs is not None
            and obs.score is not None
            and not obs.unstable
            and current_score is not None
            and _is_clean_step(current_score, obs.score) is not None
        )
        if (
            not after_is_clean
            and current_score is not None
            and next_before_obs is not None
            and next_before_obs.score is not None
            and not next_before_obs.unstable
        ):
            nb_sc = next_before_obs.score
            same_game_col = (
                next_before_obs.game_col_count is None
                or next_before_obs.game_col_count == current_game
            )
            if same_game_col and _is_clean_step(current_score, nb_sc) is not None:
                obs = next_before_obs
            elif _one_point_game_winners(current_score) and nb_sc == (0, 0):
                obs = next_before_obs
            elif obs is None or obs.score is None or obs.unstable:
                obs = next_before_obs
        if obs is None or obs.score is None or obs.unstable:
            flags.append("SCORE_OCR_UNSTABLE")
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=current_game,
                    score_before=_as_score_dict(current_score),
                    score_after=None,
                    rally_winner="UNKNOWN",
                    score_confidence=obs.confidence if obs else None,
                    score_sync_flags=flags,
                )
            )
            continue

        obs_sc = obs.score
        obs_conf = obs.confidence

        # Reject out-of-range / impossible BWF scores immediately
        if not is_valid_bwf_score(*obs_sc):
            flags.append("SCORE_SYNC_CONFLICT")
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=current_game,
                    score_before=_as_score_dict(current_score),
                    score_after=None,
                    rally_winner="UNKNOWN",
                    score_confidence=obs_conf,
                    score_sync_flags=flags,
                )
            )
            continue

        # If we still have no anchor (early unstable windows), anchor here without inventing winner
        if current_score is None:
            current_score = obs_sc
            if obs.game_col_count in (1, 2, 3):
                current_game = int(obs.game_col_count)
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=current_game,
                    score_before=None,
                    score_after=_as_score_dict(current_score),
                    rally_winner="UNKNOWN",
                    score_confidence=obs_conf,
                    score_sync_flags=["SCORE_GAP_REANCHORED"],
                )
            )
            continue

        # 2. Check if pending_reanchor is CONFIRMED by this window (anti-deadlock 2-window confirm)
        if pending_reanchor is not None:
            cand_sc, cand_game, _ = pending_reanchor
            # Prefer continuing from old reliable current_score if obs_sc is a clean +1 from it
            # (meaning the previous window was a 1-frame OCR glitch rather than a real jump).
            if _is_clean_step(current_score, obs_sc) is not None:
                pending_reanchor = None
            elif _is_consistent_continuation(cand_sc, obs_sc):
                if cand_game > current_game:
                    rallies_in_current_game = 1
                current_score = cand_sc
                current_game = cand_game
                pending_reanchor = None

        # 3. Check Set Rollover transitions (strictly gated on _can_rollover() to prevent double-increment)
        # 3a. Previous rally already ended the set (e.g. 21-14) -> this rally is Game+1 starting at 0-0
        prev_game_won = game_winner_of_score(current_score) is not None
        if prev_game_won and _can_rollover() and obs_sc in ((0, 0), (1, 0), (0, 1)):
            current_game += 1
            rallies_in_current_game = 1
            score_before = (0, 0)
            winner = _is_clean_step(score_before, obs_sc)
            current_score = obs_sc
            if winner is not None:
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before=_as_score_dict(score_before),
                        score_after=_as_score_dict(obs_sc),
                        rally_winner=winner,
                        score_confidence=obs_conf,
                        score_sync_flags=[],
                    )
                )
            else:
                # obs_sc == (0, 0): rally ended before scoreboard incremented or false split at 0-0
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before=_as_score_dict(score_before),
                        score_after=_as_score_dict(obs_sc),
                        rally_winner="UNKNOWN",
                        score_confidence=obs_conf,
                        score_sync_flags=["SCORE_SYNC_CONFLICT"],
                    )
                )
            continue

        # 3b. Previous state was 1 point from winning the set, and scoreboard immediately rolled to (0, 0)
        one_pt_wins = _one_point_game_winners(current_score)
        if one_pt_wins and obs_sc == (0, 0):
            if len(one_pt_wins) == 1:
                w_pid, final_sc = one_pt_wins[0]
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before=_as_score_dict(current_score),
                        score_after=_as_score_dict(final_sc),
                        rally_winner=w_pid,
                        score_confidence=obs_conf,
                        score_sync_flags=[],
                    )
                )
            else:
                # 29-29 -> 0-0: ambiguous who won 30-29
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before=_as_score_dict(current_score),
                        score_after=None,
                        rally_winner="UNKNOWN",
                        score_confidence=obs_conf,
                        score_sync_flags=["SCORE_GAP_REANCHORED"],
                    )
                )
            if _can_rollover():
                current_game += 1
                rallies_in_current_game = 0
            current_score = (0, 0)
            pending_reanchor = None
            continue

        # 3c. Explicit column-count increment + low new score -> set rolled over across missed rallies
        if (
            obs.game_col_count is not None
            and obs.game_col_count == current_game + 1
            and _can_rollover()
            and (obs_sc[0] + obs_sc[1]) <= 4
        ):
            next_g = current_game + 1
            if obs_sc in ((1, 0), (0, 1)) and prev_game_won:
                current_game = next_g
                rallies_in_current_game = 1
                w_pid = "P1" if obs_sc == (1, 0) else "P2"
                current_score = obs_sc
                results.append(
                    RallyScoreResult(
                        rally_id=inp.rally_id,
                        game_number=current_game,
                        score_before={"P1": 0, "P2": 0},
                        score_after=_as_score_dict(obs_sc),
                        rally_winner=w_pid,
                        score_confidence=obs_conf,
                        score_sync_flags=[],
                    )
                )
                continue
            # Missed set-ending rally; stage re-anchor into next game
            pending_reanchor = (obs_sc, next_g, "SCORE_GAP_REANCHORED")
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=next_g,
                    score_before=None,
                    score_after=_as_score_dict(obs_sc),
                    rally_winner="UNKNOWN",
                    score_confidence=obs_conf,
                    score_sync_flags=["SCORE_GAP_REANCHORED"],
                )
            )
            continue

        # 4. Standard single-point transition (+1 / 0 or 0 / +1)
        clean_w = _is_clean_step(current_score, obs_sc)
        if clean_w is not None:
            sb = current_score
            current_score = obs_sc
            pending_reanchor = None
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=current_game,
                    score_before=_as_score_dict(sb),
                    score_after=_as_score_dict(obs_sc),
                    rally_winner=clean_w,
                    score_confidence=obs_conf,
                    score_sync_flags=[],
                )
            )
            continue

        # 5. Small forward jump (delta in {2, 3}): missed short rally (e.g. quick service fault)
        if _is_small_forward_gap(current_score, obs_sc):
            pending_reanchor = (obs_sc, current_game, "SCORE_GAP_REANCHORED")
            results.append(
                RallyScoreResult(
                    rally_id=inp.rally_id,
                    game_number=current_game,
                    score_before=_as_score_dict(current_score),
                    score_after=_as_score_dict(obs_sc),
                    rally_winner="UNKNOWN",
                    score_confidence=obs_conf,
                    score_sync_flags=["SCORE_GAP_REANCHORED"],
                )
            )
            continue

        # 6. No change (0, 0) or illegal jump (decrease, delta > 3): conflict, hold reliable state
        #    Stage pending_reanchor only if obs_sc differs from current_score so >=2 consistent windows can recover
        if obs_sc != current_score:
            cand_g = (
                int(obs.game_col_count)
                if obs.game_col_count in (1, 2, 3)
                and int(obs.game_col_count) == current_game + 1
                and _can_rollover()
                else current_game
            )
            pending_reanchor = (obs_sc, cand_g, "SCORE_SYNC_CONFLICT")
        results.append(
            RallyScoreResult(
                rally_id=inp.rally_id,
                game_number=current_game,
                score_before=_as_score_dict(current_score),
                score_after=None,
                rally_winner="UNKNOWN",
                score_confidence=obs_conf,
                score_sync_flags=["SCORE_SYNC_CONFLICT"],
            )
        )

    _backfill_confirmed_unilateral_gaps(results)
    return results


def _backfill_confirmed_unilateral_gaps(results: list[RallyScoreResult]) -> None:
    """Deterministically infer rally_winner across confirmed unilateral score gaps.

    If rally `k` is UNKNOWN with confirmed `score_before = (a1, a2)` in game `g`, and the
    immediately following confirmed rally `j` (`k < j <= k + 2`) in the SAME game `g` starts at
    confirmed `score_before = (b1, b2)` where ONLY ONE player scored (`1 <= dp <= 3` and the
    other player's delta is `0`), then every point in `[k, j-1]` was mathematically won by that
    player with zero ambiguity. Mixed gaps (`dp1 > 0 and dp2 > 0`) and unconfirmed glitches
    remain `UNKNOWN`.
    """
    n = len(results)
    for k in range(n):
        rk = results[k]
        if rk.rally_winner in ("P1", "P2") or rk.score_before is None or rk.game_number is None:
            continue

        # Find next confirmed clean rally j within 2 steps in the same game
        j_match: int | None = None
        for j in range(k + 1, min(n, k + 3)):
            rj = results[j]
            if rj.game_number != rk.game_number:
                break
            if rj.rally_winner in ("P1", "P2") and not rj.score_sync_flags and rj.score_before is not None:
                j_match = j
                break
            # Only bridge across UNKNOWN rallies; if an intermediate rally already has a winner, stop
            if rj.rally_winner in ("P1", "P2"):
                break

        if j_match is None:
            continue

        a1, a2 = rk.score_before["P1"], rk.score_before["P2"]
        b1, b2 = results[j_match].score_before["P1"], results[j_match].score_before["P2"]  # type: ignore[index]
        dp1, dp2 = b1 - a1, b2 - a2

        if 1 <= dp1 <= 3 and dp2 == 0:
            inferred_w: WinnerType = "P1"
        elif dp1 == 0 and 1 <= dp2 <= 3:
            inferred_w = "P2"
        else:
            continue

        # Backfill every UNKNOWN rally in [k, j_match - 1]
        for m in range(k, j_match):
            rm = results[m]
            if rm.rally_winner == "UNKNOWN":
                rm.rally_winner = inferred_w
                rm.score_sync_flags = ["SCORE_GAP_UNILATERAL_INFERRED"]
