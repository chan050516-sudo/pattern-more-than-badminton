# Honest Failure Boundary Catalog (Proposal v3.1.1 Section 9.4)

**Philosophy**: Instead of hiding monocular broadcast failures behind smooth interpolation, forced alternating hitter overwrites, or LLM hallucination, the BTI compiler treats uncertainty as a **first-class auditable signal**. Below are 4 real breakdown slices extracted directly from held-out **Match #28** (`Viktor Axelsen vs Ng Ka Long Angus`, 728 compiled events), documenting exactly how each failure occurs and how `audit.rule_conflict_flags`, `ABSTAIN`, and `PATTERN_SUPPRESSED` intercept it before it can corrupt downstream Stage 4 tactical statistics.

---

## Match #28 Full-Match Audit Interception Summary

| Uncertainty / Audit Signal | Events Flagged | Share of 728 Events | Downstream Stage 4 Treatment |
| :--- | :---: | :---: | :--- |
| `anchor_uncertainty_flag = true` | 328 | 45.1% | Excluded from `opponent_displacement_m`, `distance_to_geometric_center_m`, `hitter_speed_at_hit_mps`, and `OPPONENT_MOMENTUM_REVERSAL` |
| `CONSECUTIVE_SAME_HITTER` | 104 | 14.3% | Non-destructive flag (`requires_human_review = true`); hitter is **never** overwritten; adjacent pairs excluded from transition matrices |
| `SHUTTLE_UNKNOWN_AT_HIT` | 63 | 8.7% | Cross-hit-window interpolation strictly banned; flagged for human review |
| `inference_status = ABSTAIN` | 44 | 6.0% | `canonical_action = "UNKNOWN"`; triggers `PATTERN_SUPPRESSED` circuit breaker |
| `CAMERA_CUT_MID_RALLY` (`INCOMPLETE_RALLY`) | 2 cuts (32 strokes) | 4.4% | Never stitched across broadcast cut; entire incomplete rally excluded from transition matrices |
| **Total Clean Audited Events (`Stage 4` default)** | **518 / 728** | **71.2%** | **Reduces downstream transition matrix error (`weighted_row_L1`: `0.3129 → 0.2629`, `-16.0%`)** |

---

## Real Breakdown Slices (With Frame Evidence & Interception Proof)

### Case 1: High-Speed Shuttle Dropout → `ABSTAIN` & `PATTERN_SUPPRESSED`
- **Location**: Rally #42, Stroke #5, `hit_frame = 59115` (`t = 1970.50s`), `hitter_player_id = P2`
- **What Happened**: During rapid mid-court exchange, TrackNetV3 loses the shuttle right at contact (`shuttle_state_at_hit = "UNKNOWN"`), and cross-hit-window interpolation is strictly forbidden to avoid flattening the impact cusp.
- **System Interception**:
  - Stage 2 writes `rule_conflict_flags = ["CONSECUTIVE_SAME_HITTER", "SHUTTLE_UNKNOWN_AT_HIT"]` and `requires_human_review = true`.
  - Stage 3 Reliability Router sees low confidence (`0.3362 < 0.52`) and explicitly emits `inference_status = "ABSTAIN"`, `modality_route = "abstained"`, `canonical_action = "UNKNOWN"`.
  - Stage 4 Commentary Engine fires **`PATTERN_SUPPRESSED`**: *"Stroke 5 gated out (INFERENCE_ABSTAIN, CONSECUTIVE_SAME_HITTER, SHUTTLE_UNKNOWN_AT_HIT); multi-stroke tactical chain paused to prevent hallucination."*

![Case 1: High-Speed Shuttle Dropout](assets/failure_cases/case1_shuttle_dropout_abstain.png)

---

### Case 2: Jump / Lower-Limb Occlusion Anchor Uncertainty → Spatial Metric Exclusion
- **Location**: Rally #1, Stroke #1, `hit_frame = 11567` (`t = 385.57s`), `hitter_player_id = P2`
- **What Happened**: Lower-limb / ankle visibility drops below the ground-contact confidence threshold (`anchor_uncertainty_flag = true`), and shuttle window observability is only `19.4%`. Projecting a floating/occluded bbox onto the `5.18m × 13.40m` ground homography plane would fabricate false displacement and speed spikes.
- **System Interception**:
  - Stage 1 explicitly marks `anchor_uncertainty_flag = true` (shown as an orange `[UNC]` box in the frame and a dashed orange halo in the 2D Singles Radar).
  - Stage 3 abstains (`action_confidence = 0.3573`), and Stage 4 excludes this frame from `opponent_displacement_m`, `hitter_speed_at_hit_mps`, and `OPPONENT_MOMENTUM_REVERSAL`.

![Case 2: Anchor Uncertainty](assets/failure_cases/case2_anchor_uncertainty.png)

---

### Case 3: Mid-Rally Broadcast Camera Cut → `CAMERA_CUT_MID_RALLY` & `INCOMPLETE_RALLY`
- **Location**: Rally #21, Stroke #6, `hit_frame = 35220` (`t = 1174.00s`), `hitter_player_id = P1`
- **What Happened**: The BWF broadcast director cuts away from the rear-high main camera while the shuttle is still live in play (final detected hit occurs within 10 frames of the segment boundary).
- **System Interception**:
  - Stage 0 cleanly splits the shot without merging close-ups into `LIVE_MAIN_CAM`.
  - Stage 2 refuses to stitch across the missing broadcast gap, setting `rally_status = "INCOMPLETE_RALLY"` across the rally and appending `CAMERA_CUT_MID_RALLY` (`requires_human_review = true`).
  - Stage 4 excludes the entire incomplete rally from conditional transition matrices and emits **`PATTERN_SUPPRESSED`**.

![Case 3: Mid-Rally Broadcast Camera Cut](assets/failure_cases/case3_camera_cut_mid_rally.png)

---

### Case 4: Missed Intermediate Touch / Net Scramble → Non-Destructive Conflict Flag
- **Location**: Rally #1, Stroke #2, `hit_frame = 11656` (`t = 388.53s`), `hitter_player_id = P2`
- **What Happened**: An early soft serve/return touch was missed between two detected hits attributed to `P2`. A naive pipeline would force alternating hitters (`P2 → P1`), silently fabricating a wrong player attribution and corrupting P1's shot statistics.
- **System Interception**:
  - Stage 2 keeps `hitter_player_id = "P2"` intact (zero destructive overwrite) and appends `CONSECUTIVE_SAME_HITTER` with `requires_human_review = true`.
  - Stage 4 refuses to bridge transition pairs across Stroke #2 and pauses multi-stroke tactical commentary with **`PATTERN_SUPPRESSED`**.

![Case 4: Non-Destructive Conflict Flag](assets/failure_cases/case4_consecutive_same_hitter.png)

---

## Known System Boundaries (Honest Scope Limitations)

1. **Monocular 2D Projection & High Clears**: Without stereo depth, high clears exiting the top of the 720p frame lose shuttle visibility (`shuttle_exited_top_frame = true`), and `estimated_interception_zone` approximates landing via the receiver's next interception anchor rather than exact floor bounce coordinates.
2. **Low-Frequency Shot Classes (`rush`) & Prior Shift (`drive_push` / `drop`)**: Across ShuttleSet, `rush` accounts for only `1.3%` of strokes (`66 / 5,065`), leading to high variance on low-support transition rows (`pred_support = 3`). Stage 4 therefore attaches explicit `condition_support (n)` to every transition cell.
3. **25fps vs 30fps Broadcast Pulldown & Cross-Venue Calibration**: While Stage 0's NCC medoid template discovery generalizes across venues (Match #21/#25/#28/#37 all achieve `99.8%–100.0%` clean stroke retention), Stage 1 currently relies on per-match 4-corner court calibration (`homography`) plus automatic segment-level `line_alignment_score` drift monitoring.
