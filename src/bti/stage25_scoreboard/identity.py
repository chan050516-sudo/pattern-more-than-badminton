"""Deterministic scoreboard row-index <-> P1/P2 identity binding (NEVER guesses by court half)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal, Mapping, Sequence

from bti.schemas.tactical_ir import PlayerInfo

PlayerSlot = Literal["P1", "P2"]


def normalize_name_tokens(text: str) -> list[str]:
    """Uppercase, strip accents & punctuation, and split into alphanumeric tokens."""
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    norm = re.sub(r"[^A-Za-z0-9]+", " ", norm.upper()).strip()
    return [tok for tok in norm.split() if tok]


def score_name_match(ocr_text: str, player_name: str) -> float:
    """Compute [0, 1] similarity between broadcast scoreboard name and full player name.

    Handles:
      - Surname-only overlays: `AXELSEN` <-> `Viktor Axelsen`, `MARIN` <-> `Carolina Marin`
      - Surname + initials: `NG K.L.A.` <-> `Ng Ka Long Angus`, `CHOU T.C.` <-> `Chou Tien Chen`
      - Minor 1-character OCR noise via SequenceMatcher fallback.
    """
    ocr_toks = normalize_name_tokens(ocr_text)
    full_toks = normalize_name_tokens(player_name)
    if not ocr_toks or not full_toks:
        return 0.0

    # 1. Token-level matching (full words & single-letter initials)
    used_full: set[int] = set()
    word_matches = 0.0
    initial_matches = 0.0
    long_ocr_toks = [t for t in ocr_toks if len(t) >= 2]
    short_ocr_toks = [t for t in ocr_toks if len(t) == 1]

    for ot in long_ocr_toks:
        best_sim = 0.0
        best_idx = -1
        for j, ft in enumerate(full_toks):
            if j in used_full:
                continue
            if ot == ft:
                sim = 1.0
            elif len(ot) >= 4 and (ot in ft or ft in ot):
                sim = 0.92
            else:
                sim = SequenceMatcher(None, ot, ft).ratio()
            if sim > best_sim:
                best_sim = sim
                best_idx = j
        if best_idx >= 0 and best_sim >= 0.65:
            used_full.add(best_idx)
            word_matches += best_sim

    for it in short_ocr_toks:
        for j, ft in enumerate(full_toks):
            if j in used_full:
                continue
            if ft.startswith(it):
                used_full.add(j)
                initial_matches += 1.0
                break

    total_ocr = len(long_ocr_toks) + 0.5 * len(short_ocr_toks)
    token_score = (word_matches + 0.5 * initial_matches) / max(1e-6, total_ocr)

    # Require at least one substantial word (>= 2 chars) to match well when long tokens exist
    if long_ocr_toks and word_matches < 0.65:
        token_score *= 0.45

    # 2. Whole-string SequenceMatcher fallback (useful for merged tokens like `CHOUTC`)
    ocr_joined = "".join(ocr_toks)
    full_joined = "".join(full_toks)
    seq_sim = SequenceMatcher(None, ocr_joined, full_joined).ratio()
    return round(float(min(1.0, max(token_score, seq_sim * 0.90))), 4)


@dataclass(frozen=True)
class IdentityBinding:
    bound: bool
    row_to_player: dict[int, PlayerSlot] | None
    row0_consensus_text: str | None
    row1_consensus_text: str | None
    assignment_score: float
    alternative_score: float
    method: str
    flag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bound": self.bound,
            "row_to_player": {str(k): v for k, v in self.row_to_player.items()} if self.row_to_player else None,
            "row0_consensus_text": self.row0_consensus_text,
            "row1_consensus_text": self.row1_consensus_text,
            "assignment_score": round(self.assignment_score, 4),
            "alternative_score": round(self.alternative_score, 4),
            "method": self.method,
            "flag": self.flag,
        }


def resolve_row_to_player(
    row0_texts: Sequence[str],
    row1_texts: Sequence[str],
    players: Mapping[str, PlayerInfo],
    *,
    row0_override: PlayerSlot | None = None,
    min_pair_score: float = 0.55,
    min_margin: float = 0.15,
) -> IdentityBinding:
    """Bind scoreboard row 0 / row 1 to P1 / P2 via fuzzy name matching (or explicit CLI override)."""
    c0 = Counter(t.strip().upper() for t in row0_texts if t and t.strip())
    c1 = Counter(t.strip().upper() for t in row1_texts if t and t.strip())
    top0 = c0.most_common(1)[0][0] if c0 else None
    top1 = c1.most_common(1)[0][0] if c1 else None

    if row0_override in ("P1", "P2"):
        other: PlayerSlot = "P2" if row0_override == "P1" else "P1"
        return IdentityBinding(
            bound=True,
            row_to_player={0: row0_override, 1: other},
            row0_consensus_text=top0,
            row1_consensus_text=top1,
            assignment_score=1.0,
            alternative_score=0.0,
            method="manual_override",
        )

    p1_info = players.get("P1")
    p2_info = players.get("P2")
    if p1_info is None or p2_info is None or not row0_texts or not row1_texts:
        return IdentityBinding(
            bound=False,
            row_to_player=None,
            row0_consensus_text=top0,
            row1_consensus_text=top1,
            assignment_score=0.0,
            alternative_score=0.0,
            method="name_match_failed",
            flag="SCOREBOARD_NOT_DETECTED",
        )

    # Evaluate up to first 10 valid samples per row
    s0_list = [t for t in row0_texts if t and t.strip()][:10]
    s1_list = [t for t in row1_texts if t and t.strip()][:10]

    def _avg_match(samples: Sequence[str], pname: str) -> float:
        vals = sorted(score_name_match(t, pname) for t in samples)
        # Use upper-half mean so 1-2 noisy frames don't drag down clean samples
        half = vals[len(vals) // 2 :]
        return float(sum(half) / max(1, len(half)))

    s0_p1 = _avg_match(s0_list, p1_info.name)
    s0_p2 = _avg_match(s0_list, p2_info.name)
    s1_p1 = _avg_match(s1_list, p1_info.name)
    s1_p2 = _avg_match(s1_list, p2_info.name)

    # Assignment A: row0=P1, row1=P2 vs Assignment B: row0=P2, row1=P1
    score_a = 0.5 * (s0_p1 + s1_p2)
    min_a = min(s0_p1, s1_p2)
    score_b = 0.5 * (s0_p2 + s1_p1)
    min_b = min(s0_p2, s1_p1)

    if score_a >= score_b:
        best_map: dict[int, PlayerSlot] = {0: "P1", 1: "P2"}
        best_score, alt_score, best_min = score_a, score_b, min_a
    else:
        best_map = {0: "P2", 1: "P1"}
        best_score, alt_score, best_min = score_b, score_a, min_b

    if best_min >= min_pair_score and (best_score - alt_score) >= min_margin:
        return IdentityBinding(
            bound=True,
            row_to_player=best_map,
            row0_consensus_text=top0,
            row1_consensus_text=top1,
            assignment_score=best_score,
            alternative_score=alt_score,
            method="fuzzy_name_match",
        )

    return IdentityBinding(
        bound=False,
        row_to_player=None,
        row0_consensus_text=top0,
        row1_consensus_text=top1,
        assignment_score=best_score,
        alternative_score=alt_score,
        method="name_match_ambiguous",
        flag="SCOREBOARD_NOT_DETECTED",
    )
