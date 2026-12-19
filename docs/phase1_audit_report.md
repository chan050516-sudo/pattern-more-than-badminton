# Phase 1 Full-Match Compilation Audit Report (Tier 1 Closed Loop)

- **Date**: 2026-12-19
- **Compiled Match**: ShuttleSet Match #28 (`Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals`, `1280×720 H.264 @ 30.0 fps`, `114,600` frames / `63m 40s`, 2 sets)
- **Contract Version**: `segments.json` (`v3.1`, 518 shots) + `match_tactical_ir.json` (`v3.1.1`, 732 events across 67 detected rallies), both passing strict Pydantic v2 CLI validation (`bti validate-segments` / `bti validate-ir`).

---

## 1. Stage 0: Broadcast Shot & View Gate (`segments.json`)

Evaluated against all 69 ShuttleSet rallies (862 total strokes; 814 clean `LIVE_MAIN_CAM` strokes excluding ShuttleSet's own `未知球種` close-ups):

| Metric | Match #28 Result | Notes |
| :--- | :---: | :--- |
| **Stroke Frame Retention (Clean Main-Cam)** | **100.00%** (814 / 814) | Zero valid main-cam strokes lost |
| **False Exclusion Rate (Clean Main-Cam)** | **0.00%** (0 / 814) | Core Stage 0 safety target satisfied |
| **Stroke Frame Retention (All incl. Close-ups)** | **95.94%** (827 / 862) | Remaining 35 strokes occur during broadcast close-up serve cuts |
| **Rally Retention Rate (100% Clean Strokes)** | **98.55%** (68 / 69) | Remaining 1 rally contains only `未知球種` rows |
| **Invalid Segment Filtering Rate** | **85.68%** | Non-rally broadcast frames excluded |
| **Compute Reduction** | **69.85%** | `114,600 → 34,557` kept frames (84 segments) |
| **Replays Intercepted** | **65 segments** | Stinger-sandwich + non-main-cam filtering |

- **Scan throughput**: `464.8 FPS` (`246.6s` for 63.7 min HD video, cached in `stage0_scan_cache.npz`).

---

## 2. Stage 1: Full-Match Perception, Drift Check & Side-Switch Re-ID (`stage1_cache/`)

Processed all **84 kept segments (`34,557` frames)** on RTX 2050 (4 GB VRAM) with resumable per-segment `.npz` caching:

- **Homography Drift Check (`5.18m × 13.40m` singles plane)**:
  - **0 / 84** segments flagged for drift; painted court-line alignment scores stayed consistently at **`0.84–0.91`** across both Set 1 and Set 2.
- **Persistent Player Identity (`P1` Viktor Axelsen vs `P2` Ng Ka Long Angus) across Set 1 → Set 2 Side Switch**:
  - Set 1 active segments resolved cleanly to `top=P1 / bottom=P2` (`reid_margin ≈ +1.08 to +1.57`).
  - Set 2 active segments flipped cleanly to `top=P2 / bottom=P1` (`reid_margin ≈ -0.70 to -1.04`).
  - Only 3 empty/pre-match segments (`both_locked_rate <= 4%`, zero emitted events) were marked `reid_ambiguous=True` (`UNKNOWN`).
- **Body-Keypoint Pose Confidence (`COCO 5–16`) & TrackNetV3 FP16**:
  - Removed rear-facing facial-keypoint bias on `player_bottom`.
  - TrackNetV3 `FP16 + sliding_step=8 + batch_size=4` preserved `94.8%` `OBSERVED` ratio and `17/17` hit coverage on Rally 1 while fitting safely inside 4 GB VRAM.

---

## 3. Stage 2: Probabilistic Hit Detection, Non-Destructive Validator & v3.1.1 IR (`match_tactical_ir.json`)

Evaluated end-to-end **without any Oracle hit frames or Oracle positions** against all 814 clean ShuttleSet GT strokes across Set 1 + Set 2:

| Metric | Initial Pass | Refined Pass (Final Phase 1) | Delta |
| :--- | :---: | :---: | :---: |
| **Detected Rallies / Events** | 70 / 955 | **67 / 732** (0 out-of-match FPs) | Cleaner rally boundary |
| **Precision / Recall / F1 (`±3f = ±0.10s`)** | 69.21% / 81.20% / 74.73% | **83.47% / 75.06% / 79.04%** | **+14.26% Prec / +4.31% F1** |
| **Precision / Recall / F1 (`±5f = ±0.17s`)** | 72.04% / 84.52% / 77.78% | **86.34% / 77.64% / 81.76%** | **+14.30% Prec / +3.98% F1** |
| **Median `|Δframe|` Localization Error** | 1.0 frame (`33 ms`) | **1.0 frame (`33 ms`)** | Tight sub-0.05s timing |
| **Hitter Side Accuracy (`±3f`)** | 85.63% | **94.60%** | **+8.97%** |
| **Persistent Player ID Accuracy (`P1`/`P2`, `±3f`)** | 85.63% | **94.60%** | **100% side-switch fidelity** |
| **Human Review Queue (`requires_human_review`)** | 39.90% (381 events) | **29.51% (216 events)** | 70.5% clean auto-pass |

- **Non-Destructive Conflict Audit Breakdown** (zero forced overwrites):
  - `CONSECUTIVE_SAME_HITTER`: `181` (mostly genuine missed intermediate fast exchanges cleanly caught by validator)
  - `SHUTTLE_UNKNOWN_AT_HIT`: `49` (cross-hit-window interpolation ban preserved)
  - `CAMERA_CUT_MID_RALLY`: `3` (`incomplete_rallies = 3`)
- **v3.1.1 Enriched Signals Populated**:
  - `players` + `hitter_player_id` (`P1`: 378, `P2`: 354), `rally_context` (`game_number`, `is_rally_ending_stroke`), `contact_height_rel`, `shuttle_2d_launch_angle_deg`, `shuttle_exited_top_frame` (`32` high clears/lifts detected), `shot_direction`, `hitter_speed_at_hit_mps`, `opponent_vel_pre/post_hit_mps`.

---

## 4. Phase 1 Exit Gate Verdict: **PASS (Ready for Phase 2)**

- End-to-end CLI entrypoint (`bti compile`) implemented and verified.
- Full Match #28 compiled into Pydantic-validated `segments.json` + `match_tactical_ir.json` + side-by-side `annotated_debug.mp4` (Game 1 + Game 2 side-switch highlights) with 17/17 unit tests passing.
