"""Lightweight CPU-only BWF Scoreboard OCR reader (RapidOCR ONNX + fast anchored rec-only tracking).

Speed & accuracy design:
  - Runs full RapidOCR `det+rec` (with `use_cls=False`) ONLY to lock the pixel-fixed broadcast
    scoreboard layout (~2-4 frames per match: match start + each set column expansion).
  - On all remaining sampled frames, verifies overlay presence via <1ms grayscale template NCC
    against the locked player-name bar, then runs `rec`-only (~20ms/cell) directly on the two
    isolated live score cells (avoiding single-digit DBNet drops and multi-column merges).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from bti.stage25_scoreboard.fsm import WindowScoreObservation
from bti.stage25_scoreboard.identity import score_name_match

# Classic single/two-digit OCR homoglyph map used strictly inside isolated numeric score cells
_DIGIT_HOMOGLYPHS = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "!": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "Z": "2",
        "z": "2",
        "G": "6",
    }
)

_IGNORE_TOKENS = {"TOTAL", "BWF", "GP", "GVP", "SAT", "HSBC", "YONEX", "TOYOTA"}


@dataclass(frozen=True)
class OCRBox:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str
    conf: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)


@dataclass(frozen=True)
class FrameScoreReading:
    timestamp_sec: float
    row0_name: str | None
    row1_name: str | None
    row0_score: int | None
    row1_score: int | None
    confidence: float
    game_col_count: int | None = None


@dataclass
class _AnchoredLayout:
    scale: float
    row0_name: str
    row1_name: str
    name_patch_bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in upscaled space
    name_template_gray: np.ndarray
    row0_y: tuple[int, int]
    row1_y: tuple[int, int]
    live_col_x: tuple[int, int]  # current rightmost live-score column x1, x2
    col_width: int
    n_cols: int
    rh: float


def parse_score_cell_text(raw_text: str) -> int | None:
    """Parse an isolated score-cell OCR string into a valid BWF integer in [0, 30]."""
    cleaned = raw_text.strip().replace(" ", "")
    if not cleaned or len(cleaned) > 3:
        return None
    mapped = cleaned.translate(_DIGIT_HOMOGLYPHS)
    if not mapped.isdigit():
        return None
    val = int(mapped)
    return val if 0 <= val <= 30 else None


def _is_player_name_candidate(b: OCRBox) -> bool:
    txt = b.text.strip()
    if not txt or "-" in txt or ":" in txt:
        return False
    letters = re.sub(r"[^A-Za-z]", "", txt)
    if len(letters) < 3:
        return False
    if txt.upper() in _IGNORE_TOKENS:
        return False
    if re.search(r"\d", txt):
        return False
    return True


def _select_player_name_pair(
    name_boxes: Sequence[OCRBox],
    known_names: Sequence[str] | None = None,
) -> tuple[OCRBox, OCRBox] | None:
    """Pick the two vertically stacked player-name boxes (left-edge aligned, matching height)."""
    if len(name_boxes) < 2:
        return None

    best_pair: tuple[OCRBox, OCRBox] | None = None
    best_rank = -1e9
    for i in range(len(name_boxes)):
        for j in range(i + 1, len(name_boxes)):
            a, b = name_boxes[i], name_boxes[j]
            top, bot = (a, b) if a.cy <= b.cy else (b, a)
            rh = max(top.h, bot.h)
            dy = bot.cy - top.cy
            if not (0.9 * rh <= dy <= 3.0 * rh):
                continue
            h_ratio = min(top.h, bot.h) / max(1.0, rh)
            if h_ratio < 0.55:
                continue
            dx1 = abs(top.x1 - bot.x1)
            if dx1 > max(40.0, 2.0 * rh):
                continue

            align_bonus = max(0.0, 1.0 - dx1 / max(20.0, rh))
            height_bonus = min(1.0, rh / 20.0)
            conf_bonus = 0.5 * (top.conf + bot.conf)
            name_bonus = 0.0
            if known_names and len(known_names) >= 2:
                s_direct = 0.5 * (
                    score_name_match(top.text, known_names[0]) + score_name_match(bot.text, known_names[1])
                )
                s_swap = 0.5 * (
                    score_name_match(top.text, known_names[1]) + score_name_match(bot.text, known_names[0])
                )
                name_bonus = 2.0 * max(s_direct, s_swap)

            rank = 1.5 * align_bonus + 0.8 * height_bonus + 0.6 * conf_bonus + name_bonus
            if rank > best_rank:
                best_rank = rank
                best_pair = (top, bot)

    return best_pair


def _mask_serving_bar(cell_bgr: np.ndarray) -> np.ndarray:
    """Mask out bright yellow vertical serving indicator bar on the left edge of a score cell."""
    c = cell_bgr.copy()
    if c.ndim != 3 or c.shape[1] < 6:
        return c
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    yel = (hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 44) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 130)
    edge_w = max(3, int(c.shape[1] * 0.24))
    edge_mask = np.zeros_like(yel)
    edge_mask[:, :edge_w] = True
    c[yel & edge_mask] = (42, 42, 42)
    return c


def _apply_clahe(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _ncc_score(patch_gray: np.ndarray, template_gray: np.ndarray) -> float:
    if patch_gray.shape != template_gray.shape or patch_gray.size == 0:
        return 0.0
    p = patch_gray.astype(np.float32) - float(np.mean(patch_gray))
    t = template_gray.astype(np.float32) - float(np.mean(template_gray))
    denom = float(np.linalg.norm(p) * np.linalg.norm(t))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(p * t) / denom)


class ScoreboardOCRReader:
    """CPU-only RapidOCR wrapper with fast anchored rec-only tracking across a match."""

    def __init__(
        self,
        *,
        ocr_engine: Any | None = None,
        upscale_factor: float = 1.5,
        engine_name: str = "rapidocr-onnxruntime",
        use_anchored_fast_path: bool = True,
    ) -> None:
        self.upscale_factor = upscale_factor
        self.engine_name = engine_name
        self.use_anchored_fast_path = use_anchored_fast_path
        self._anchor: _AnchoredLayout | None = None
        self._det_calls = 0
        self._fast_calls = 0
        self._skipped_no_overlay = 0
        if ocr_engine is not None:
            self._ocr = ocr_engine
        else:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR(
                det_use_cuda=False,
                cls_use_cuda=False,
                rec_use_cuda=False,
                intra_op_num_threads=4,
            )

    def reset_anchor(self) -> None:
        self._anchor = None

    @property
    def stats(self) -> dict[str, int]:
        return {
            "det_calls": self._det_calls,
            "fast_rec_calls": self._fast_calls,
            "skipped_no_overlay": self._skipped_no_overlay,
        }

    def _run_det_rec(self, img_bgr: np.ndarray) -> list[OCRBox]:
        self._det_calls += 1
        res, _ = self._ocr(img_bgr, use_det=True, use_cls=False, use_rec=True)
        out: list[OCRBox] = []
        for item in res or []:
            box, txt, sc = item[0], str(item[1]), float(item[2])
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            out.append(OCRBox(min(xs), min(ys), max(xs), max(ys), txt.strip(), sc))
        return out

    def _rec_cell(self, cell_bgr: np.ndarray) -> tuple[int | None, float]:
        if cell_bgr.size == 0 or cell_bgr.shape[0] < 8 or cell_bgr.shape[1] < 8:
            return None, 0.0
        cleaned = _mask_serving_bar(cell_bgr)
        res, _ = self._ocr(cleaned, use_det=False, use_cls=False, use_rec=True)
        if res:
            val = parse_score_cell_text(str(res[0][0]))
            conf = float(res[0][1])
            if val is not None:
                return val, conf
        res2, _ = self._ocr(_apply_clahe(cleaned), use_det=False, use_cls=False, use_rec=True)
        if res2:
            val2 = parse_score_cell_text(str(res2[0][0]))
            conf2 = float(res2[0][1])
            if val2 is not None:
                return val2, conf2
        return None, 0.0

    def _read_anchored_fast(
        self,
        up_bgr: np.ndarray,
        timestamp_sec: float,
        known_names: Sequence[str] | None,
    ) -> FrameScoreReading | None:
        anc = self._anchor
        assert anc is not None
        x1, y1, x2, y2 = anc.name_patch_bbox
        if y2 > up_bgr.shape[0] or x2 > up_bgr.shape[1]:
            return None

        # 1. Ultra-fast (<0.3ms) template NCC check: is the broadcast scoreboard actually on screen?
        patch_gray = cv2.cvtColor(up_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        if _ncc_score(patch_gray, anc.name_template_gray) < 0.72:
            self._skipped_no_overlay += 1
            return None

        self._fast_calls += 1
        y0_1, y0_2 = anc.row0_y
        y1_1, y1_2 = anc.row1_y
        cx1, cx2 = anc.live_col_x

        # 2. Fast rec-only on the locked live-score cells FIRST
        s0, cf0 = self._rec_cell(up_bgr[y0_1:y0_2, cx1:cx2])
        s1, cf1 = self._rec_cell(up_bgr[y1_1:y1_2, cx1:cx2])

        # 3. ONLY check for a new set column to the right when the current column shows a
        #    completed-set score (e.g. 21-14 or 30-29). Eliminates spurious det re-anchors mid-set!
        cur_col_set_finished = (
            s0 is not None
            and s1 is not None
            and (
                (max(s0, s1) >= 21 and abs(s0 - s1) >= 2)
                or max(s0, s1) == 30
            )
        )
        if anc.n_cols < 3 and cur_col_set_finished:
            nx1 = cx2 - int(round(anc.rh * 0.12))
            nx2 = min(up_bgr.shape[1], nx1 + anc.col_width)
            if nx2 - nx1 >= max(14, int(anc.col_width * 0.75)):
                ns0, ncf0 = self._rec_cell(up_bgr[y0_1:y0_2, nx1:nx2])
                ns1, ncf1 = self._rec_cell(up_bgr[y1_1:y1_2, nx1:nx2])
                if (
                    ns0 is not None
                    and ns1 is not None
                    and min(ncf0, ncf1) >= 0.75
                    and (ns0 + ns1) <= 20
                ):
                    re_read = self._parse_full_det(up_bgr, timestamp_sec, known_names, update_anchor=True)
                    if re_read is not None and re_read.row0_score is not None and re_read.row1_score is not None:
                        return re_read
        if s0 is None or s1 is None:
            return FrameScoreReading(
                timestamp_sec=timestamp_sec,
                row0_name=anc.row0_name,
                row1_name=anc.row1_name,
                row0_score=s0,
                row1_score=s1,
                confidence=0.0,
                game_col_count=anc.n_cols,
            )

        return FrameScoreReading(
            timestamp_sec=timestamp_sec,
            row0_name=anc.row0_name,
            row1_name=anc.row1_name,
            row0_score=s0,
            row1_score=s1,
            confidence=round(float(min(cf0, cf1)), 4),
            game_col_count=anc.n_cols,
        )

    def _parse_full_det(
        self,
        up_bgr: np.ndarray,
        timestamp_sec: float,
        known_names: Sequence[str] | None,
        *,
        update_anchor: bool = True,
    ) -> FrameScoreReading | None:
        boxes = self._run_det_rec(up_bgr)
        name_cands = [b for b in boxes if _is_player_name_candidate(b)]
        pair = _select_player_name_pair(name_cands, known_names=known_names)
        if pair is None:
            return None

        r0, r1 = pair
        rh = max(r0.h, r1.h)
        r0_y, r1_y = r0.cy, r1.cy
        min_nx2 = min(r0.x2, r1.x2)
        row_tol = max(0.75 * rh, 0.48 * abs(r1_y - r0_y))

        num_boxes: list[OCRBox] = []
        for b in boxes:
            if b is r0 or b is r1:
                continue
            compact = b.text.replace(" ", "")
            if not re.fullmatch(r"[0-9OoIl|]{1,6}", compact):
                continue
            if b.x1 <= min_nx2 - 0.15 * rh:
                continue
            if abs(b.cy - r0_y) <= row_tol or abs(b.cy - r1_y) <= row_tol:
                num_boxes.append(b)

        if not num_boxes:
            return FrameScoreReading(
                timestamp_sec=timestamp_sec,
                row0_name=r0.text,
                row1_name=r1.text,
                row0_score=None,
                row1_score=None,
                confidence=0.0,
                game_col_count=None,
            )

        x_left = min(b.x1 for b in num_boxes)
        x_right = max(b.x2 for b in num_boxes)
        span_w = x_right - x_left
        if span_w > rh * 4.1:
            n_cols = 3
        elif span_w > rh * 2.15:
            n_cols = 2
        else:
            n_cols = 1

        if n_cols == 1:
            cx1 = max(0, int(round(x_left - rh * 0.45)))
            cx2 = min(up_bgr.shape[1], int(round(x_right + rh * 0.45)))
            col_width = max(int(round(rh * 1.95)), cx2 - cx1)
        else:
            col_w_f = span_w / n_cols
            cx1 = max(0, int(round(x_right - col_w_f - rh * 0.15)))
            cx2 = min(up_bgr.shape[1], int(round(x_right + rh * 0.35)))
            col_width = max(int(round(col_w_f + rh * 0.35)), cx2 - cx1)

        pad_y = int(round(rh * 0.32))
        y0_1 = max(0, int(round(r0.y1 - pad_y)))
        y0_2 = min(up_bgr.shape[0], int(round(r0.y2 + pad_y)))
        y1_1 = max(0, int(round(r1.y1 - pad_y)))
        y1_2 = min(up_bgr.shape[0], int(round(r1.y2 + pad_y)))

        s0, cf0 = self._rec_cell(up_bgr[y0_1:y0_2, cx1:cx2])
        s1, cf1 = self._rec_cell(up_bgr[y1_1:y1_2, cx1:cx2])

        if n_cols == 1:
            for b in num_boxes:
                parsed = parse_score_cell_text(b.text)
                if parsed is None:
                    continue
                if s0 is None and abs(b.cy - r0_y) < abs(b.cy - r1_y):
                    s0, cf0 = parsed, b.conf
                elif s1 is None and abs(b.cy - r1_y) <= abs(b.cy - r0_y):
                    s1, cf1 = parsed, b.conf

        conf = min(cf0, cf1) if (s0 is not None and s1 is not None) else 0.0
        if update_anchor and self.use_anchored_fast_path and s0 is not None and s1 is not None and conf >= 0.65:
            nx1 = max(0, int(round(min(r0.x1, r1.x1) - 4)))
            ny1 = max(0, int(round(min(r0.y1, r1.y1) - 4)))
            nx2 = min(up_bgr.shape[1], int(round(max(r0.x2, r1.x2) + 4)))
            ny2 = min(up_bgr.shape[0], int(round(max(r0.y2, r1.y2) + 4)))
            if nx2 > nx1 + 10 and ny2 > ny1 + 10:
                tmpl = cv2.cvtColor(up_bgr[ny1:ny2, nx1:nx2], cv2.COLOR_BGR2GRAY).copy()
                self._anchor = _AnchoredLayout(
                    scale=self.upscale_factor,
                    row0_name=r0.text,
                    row1_name=r1.text,
                    name_patch_bbox=(nx1, ny1, nx2, ny2),
                    name_template_gray=tmpl,
                    row0_y=(y0_1, y0_2),
                    row1_y=(y1_1, y1_2),
                    live_col_x=(cx1, cx2),
                    col_width=col_width,
                    n_cols=n_cols,
                    rh=rh,
                )

        return FrameScoreReading(
            timestamp_sec=timestamp_sec,
            row0_name=r0.text,
            row1_name=r1.text,
            row0_score=s0,
            row1_score=s1,
            confidence=round(float(conf), 4),
            game_col_count=n_cols,
        )

    def read_crop(
        self,
        crop_bgr: np.ndarray,
        timestamp_sec: float,
        known_names: Sequence[str] | None = None,
    ) -> FrameScoreReading | None:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        fx = self.upscale_factor if crop_bgr.shape[0] < 220 else 1.0
        up = cv2.resize(crop_bgr, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC) if fx != 1.0 else crop_bgr

        if self.use_anchored_fast_path and self._anchor is not None:
            return self._read_anchored_fast(up, timestamp_sec, known_names)

        reading = self._parse_full_det(up, timestamp_sec, known_names, update_anchor=True)
        if reading is not None and reading.row0_score is not None and reading.row1_score is not None:
            return reading
        reading2 = self._parse_full_det(_apply_clahe(up), timestamp_sec, known_names, update_anchor=True)
        if reading2 is not None and reading2.row0_score is not None and reading2.row1_score is not None:
            return reading2
        return reading or reading2


def vote_window_readings(
    readings: Sequence[FrameScoreReading | None],
    row_to_player: dict[int, str],
    *,
    min_votes: int = 2,
    min_ratio: float = 0.50,
    prefer_late_on_step: bool = True,
) -> WindowScoreObservation:
    """Majority vote over a sampling window's valid (row0_score, row1_score) observations.

    Supports mid-window scoreboard updates: when a post-rally window contains an early stable
    pre-update score followed chronologically by a late stable post-update score (each >= 2 frames),
    selects the late stable score as `score_after` when `prefer_late_on_step=True`.
    """
    n_total = len(readings)
    valid: list[tuple[float, int, int, int | None]] = []
    for r in readings:
        if r is None or r.row0_score is None or r.row1_score is None:
            continue
        if row_to_player.get(0) == "P1":
            p1_s, p2_s = r.row0_score, r.row1_score
        else:
            p1_s, p2_s = r.row1_score, r.row0_score
        valid.append((r.timestamp_sec, p1_s, p2_s, r.game_col_count))

    n_valid = len(valid)
    if n_valid < min_votes:
        return WindowScoreObservation(
            p1_score=None,
            p2_score=None,
            confidence=0.0 if n_total > 0 else None,
            n_valid_frames=n_valid,
            n_total_frames=n_total,
            game_col_count=None,
            unstable=True,
        )

    valid.sort(key=lambda x: x[0])
    counts = Counter((p1, p2) for _, p1, p2, _ in valid)
    ranked = counts.most_common()
    top_pair, top_cnt = ranked[0]
    ratio = top_cnt / n_valid

    chosen_pair: tuple[int, int] | None = None
    chosen_cnt = 0
    if prefer_late_on_step and len(ranked) >= 2:
        # Find any trailing >=2-frame stable cluster `tail_pair` that represents a chronological
        # +1 step (or set rollover to 0-0) after an earlier >=2-frame stable cluster `early_pair`.
        tail_pair = (valid[-1][1], valid[-1][2])
        tail_run = 0
        for _, p1, p2, _ in reversed(valid):
            if (p1, p2) == tail_pair:
                tail_run += 1
            else:
                break
        if tail_run >= min_votes:
            tail_first_ts = min(t for t, p1, p2, _ in valid[-tail_run:])
            earlier_counts = Counter(
                (p1, p2) for t, p1, p2, _ in valid if t < tail_first_ts and (p1, p2) != tail_pair
            )
            for early_pair, early_cnt in earlier_counts.most_common():
                if early_cnt < min_votes:
                    continue
                dp1 = tail_pair[0] - early_pair[0]
                dp2 = tail_pair[1] - early_pair[1]
                is_step_up = (dp1 == 1 and dp2 == 0) or (dp1 == 0 and dp2 == 1)
                is_rollover = tail_pair == (0, 0) and max(early_pair) >= 20
                if is_step_up or is_rollover:
                    chosen_pair = tail_pair
                    chosen_cnt = tail_run
                    break

    if chosen_pair is None:
        if top_cnt >= min_votes and ratio >= min_ratio:
            chosen_pair = top_pair
            chosen_cnt = top_cnt

    if chosen_pair is None:
        return WindowScoreObservation(
            p1_score=None,
            p2_score=None,
            confidence=round(ratio, 4),
            n_valid_frames=n_valid,
            n_total_frames=n_total,
            game_col_count=None,
            unstable=True,
        )

    col_votes = Counter(c for _, p1, p2, c in valid if (p1, p2) == chosen_pair and c is not None)
    game_cols = col_votes.most_common(1)[0][0] if col_votes else None

    return WindowScoreObservation(
        p1_score=chosen_pair[0],
        p2_score=chosen_pair[1],
        confidence=round(chosen_cnt / n_valid, 4),
        n_valid_frames=n_valid,
        n_total_frames=n_total,
        game_col_count=game_cols,
        unstable=False,
    )
