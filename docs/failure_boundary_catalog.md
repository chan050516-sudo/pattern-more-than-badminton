# Honest Failure Boundary Catalog (Proposal v3.1.1 Section 9.4)

**Philosophy**: Instead of hiding monocular broadcast failures behind smooth interpolation, forced alternating hitter overwrites, or LLM hallucination, the BTI compiler treats uncertainty as a **first-class auditable signal**. Below are 4 real breakdown slices extracted directly from held-out **Match #28** (`Viktor Axelsen vs Ng Ka Long Angus`, 728 compiled events), documenting exactly how each failure occurs and how `audit.rule_conflict_flags`, `ABSTAIN`, and `PATTERN_SUPPRESSED` intercept it before it can corrupt downstream Stage 4 tactical statistics.

---

## Match #28 Full-Match Audit Interception Summary

| Uncertainty / Audit Signal | Events Flagged | Share of 728 Events | Downstream Stage 4 Treatment |
| :--- | :---: | :---: | :--- |
| `anchor_uncertainty_flag = true` | 20 *(occlusion / extreme split)* | 2.7% | Excluded from `opponent_displacement_m`, `distance_to_geometric_center_m`, `hitter_speed_at_hit_mps`, and `OPPONENT_MOMENTUM_REVERSAL` (`valid_disp_n = 456`; see **Known Boundary #2** for symmetric two-foot jump smashes) |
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

### Case 2: Extreme Lunge / Elevated-Ankle Anchor Uncertainty → Spatial Metric Exclusion
- **Location**: Rally #1, Stroke #6, `hit_frame = 11773` (`t = 392.43s`), `hitter_player_id = P2`
- **What Happened**: Shuttle tracking and shot classification are completely healthy (`shuttle_observed_ratio_window = 1.00`, `canonical_action = "net"`, `action_confidence = 0.9674`), so the stroke remains `ACCEPTED` for tactical transitions. However, extreme vertical ankle elevation / split exceeds the calibrated ground-contact gate (`bbox_bottom_jump_ratio = 0.20`, `ankle_asym_ratio = 0.26`), so projecting the ankle to the `5.18m × 13.40m` court plane risks ground-projection error.
- **System Interception**:
  - Stage 1 explicitly marks `anchor_uncertainty_flag = true` (orange `[UNC]` box in the frame and dashed orange halo in the 2D Singles Radar).
  - Stage 4 keeps the valid `net` action in the transition matrix while cleanly excluding this frame from `opponent_displacement_m`, `hitter_speed_at_hit_mps`, and `OPPONENT_MOMENTUM_REVERSAL` (decoupled spatial vs semantic gating).
  - *Non-test calibration basis & honest blind spot*: Static ankle thresholds (`bbox_bottom_jump_ratio = 0.20`, `ankle_asym_ratio = 0.26`) are verified on non-test **Val Match #21 + Train Match #37** (`1,201` strokes: far-court standing `elev p50 = 0.124–0.130*bh`, `p95 = 0.163–0.185*bh`, `p99 = 0.203–0.217*bh`; near-court grounded lunge `asym p75 = 0.136–0.139*bh`, `p95 = 0.212–0.227*bh`, `p99 = 0.242–0.270*bh`). Setting `0.20 / 0.26` removes false alarms on standing shoes and grounded lunges (`anchor_uncertainty_flag`: `2.7%` on Match #28, `4.5%` on Match #25, `1.7%` on Match #10), **but does NOT capture symmetric two-foot aerial jump smashes** (see Known Boundary #2 below).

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
2. **Symmetric Two-Foot Aerial Jump-Smash Blind Spot (Monocular 2D BBox Limitation)**:
   - Auditing Match #28's `90` predicted smashes over a wider `±12`-frame (`0.8s`) vertical takeoff window reveals **`51` clear jump smashes** with `y2` vertical takeoff rise `≥ 25px` (reaching `66–75px` on full jump smashes such as `R30 S5 f=43340`, `R58 S13 f=82050`, `R18 S3 f=30515`, `R7 S2 f=18699`, `R58 S7 f=81880`), yet **`0 / 51` triggered `anchor_uncertainty_flag`**.
   - **Physical root cause**: During a symmetric two-foot jump smash, YOLO's bbox bottom `y2` rises synchronously with the shoes (so `ANKLES_ELEVATED_IN_BBOX` stays small), and `smooth_court_anchors`'s narrow 5-frame (`±2f`, `0.13s`) local baseline rises smoothly along the jump apex (`rise_±2f = 2.4–14.8px < 22px`).
   - **Honest scope statement**: The current `anchor_uncertainty_flag` reliably intercepts **ankle occlusion, extreme asymmetric ankle splits, and abrupt `±2f` bbox spikes**, while **symmetric two-foot aerial jump smashes remain a known monocular blind spot** whose homography projection can inject mild upward displacement bias until v2 adds a wider `±12f` takeoff-baseline / knee-tuck airborne detector.
3. **Low-Frequency Shot Classes (`rush`) & Prior Shift (`drive_push` / `drop`)**: Across ShuttleSet, `rush` accounts for only `1.3%` of strokes (`66 / 5,065`), leading to high variance on low-support transition rows (`pred_support = 3`). Stage 4 therefore attaches explicit `condition_support (n)` to every transition cell.
4. **25fps vs 30fps Broadcast Pulldown & Cross-Venue Calibration**: While Stage 0's NCC medoid template discovery generalizes across venues (Match #21/#25/#28/#37 all achieve `99.8%–100.0%` clean stroke retention), Stage 1 currently relies on per-match 4-corner court calibration (`homography`) plus automatic segment-level `line_alignment_score` drift monitoring.
5. **Why `pose_only` Triggers Rarely (`5 / 1,843 = 0.27%`) End-to-End vs High Gain in Phase 2 Stress Tests (Stage 2 → Stage 3 Selection Bias)**:
   - Phase 2's trajectory-dropout stress test (`+10.5%` to `+20.7%` Macro-F1 gain) measures the **Oracle-hit theoretical fault-tolerance upper bound** (assuming hit timestamps are known externally).
   - In Phase 3 end-to-end execution across Match #28, Match #25, and Match #10 (`1,843` strokes), **`99.24%` (`1,829 / 1,843`)** of strokes passing Stage 2 already have `shuttle_observed_ratio_window >= 0.35` (median `0.94–1.00`, p05 `0.50–0.68`). Because Stage 2 hit detection relies on shuttle kinematics (`v_in`, `v_out`, outgoing travel), severe TrackNetV3 blackouts (`obs_ratio < 0.35`) are absorbed as Stage 2 misses (FNs) rather than reaching Stage 3.
   - Among the `14` strokes (`0.76%`) reaching Stage 3 with `obs_ratio < 0.35`, `5` (`35.7%`) succeeded via `pose_only` and `9` (`64.3%`) honestly abstained at calibrated `conf < 0.52` (mean `0.39–0.43`). Meanwhile, **`96.5%` (`247 / 256`)** of all abstentions came from `dual_stream` low-confidence OOD strokes. `PoseOnlyBiGRU` therefore acts as a low-frequency safety net today and only receives full live traffic once v2 adds an orthogonal Stage 2 hit trigger (e.g., Audio Onset).
6. **Low-Sample OOD Safe Degradation (Match #25 Left-Handed Women's Singles)**:
   - On Match #25 (`Carolina Marin [L]` vs `Supanida Katethong [L]`), Stage 2 Recall (`71.85%`) and Stage 3 abstention (`31.8%`) yield `50.0%` clean coverage (`97` valid transition pairs). Rather than silently outputting noisy transitions on an underrepresented handedness/gender slice, safe abstention cuts downstream transition-matrix error by `-17.2%` (`weighted_row_L1`: `0.7031 → 0.5819`).
