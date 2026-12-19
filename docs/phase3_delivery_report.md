# Phase 3 Delivery Report: Stage 4 Tactical Engine, External Verification & Live Auditable Viewer

**Date**: 2026-12-20  
**Status**: **PASS** (All Proposal v3.1.1 Phase 3 & Section 9 Prototype Delivery Criteria Met)

---

## 1. Phase 3 Exit Gate Audit (Proposal v3.1.1 Sections 8 & 9)

| Deliverable / Acceptance Criterion | Status | Verified Artifact / Metric |
| :--- | :---: | :--- |
| **1. Stage 4 Conditional Tactical Transition Matrix & Objective Spatial 3-Metrics** | **PASS** | `src/bti/stage4_tactics/` (`engine.py`, `reports.py`); exports CSV tables, `tactical_summary.json`, and 3 publication PNG charts with explicit `condition_support (n)` on every transition cell |
| **2. Deterministic Sliding-Window Commentary Engine + `PATTERN_SUPPRESSED` Circuit Breaker** | **PASS** | `src/bti/stage4_tactics/patterns.py` (`Layer A` 7 geometric/kinematic + `Layer B` 5 semantic/reliability patterns, zero LLM, 100% numeric evidence chains) |
| **3. One-Command Reproducible CLI (`bti compile` / `analyze` / `export-viewer`)** | **PASS** | `src/bti/cli.py` executes Stage 0 → 1 → 2 → 3 → 4 → Debug Video → Viewer Bundle; all outputs pass `bti validate-ir` (Pydantic v2) |
| **4. Error-Propagation Proof on Downstream Transition Matrices (Sec 9.3)** | **PASS** | Clean audit gating cuts transition matrix `weighted_row_L1` by **-16.0%** on Match #28 (`0.3129 → 0.2629`) and **-17.2%** on Match #25 (`0.7031 → 0.5819`, `joint_64cell_L1` `-18.3%`) |
| **5. Preliminary Cross-Match / Cross-Venue External Verification (3 Independent Matches)** | **PASS** | Verified end-to-end on **Match #28** (MS, 30fps, R vs R), **Match #25** (WS, 30fps, L vs L), and **Match #10** (Sudirman Cup 2019, MS, 25fps, unseen arena/camera) |
| **6. Honest Failure Boundary Catalog (Sec 9.4, ≥3 real breakdown slices)** | **PASS** | `docs/failure_boundary_catalog.md` + 4 real Match #28 annotated PNG failure slices (`SHUTTLE_UNKNOWN_AT_HIT`, `anchor_uncertainty_flag`, `CAMERA_CUT_MID_RALLY`, `CONSECUTIVE_SAME_HITTER`) |
| **7. Read-Only Live-Sync React + Canvas Viewer + Sharded `viz_tracks`** | **PASS** | `viewer/` (`vite build` green in 1.06s, `requestVideoFrameCallback`, Commentary/Audit views, Rally Timeline Scrubber, 2D Radar, Clickable Evidence Inspector) + `5.3–8.0 MB` sharded bundles |

---

## 2. Three-Match External & Cross-Venue Verification Matrix

All three matches were compiled end-to-end through the **exact locked pipeline** (Stage 0 Medoid Shot Gate → Stage 1 Singles Calibration + YOLOv8m-Pose + TrackNetV3 FP16 → Stage 2 Locked Hit Detector → Stage 3 `DualStreamBiGRU` + `PoseOnlyBiGRU` + `ReliabilityRouter` → Stage 4 Tactical Engine + Viewer Bundle + Debug Video). **None of the three matches were ever used in Stage 2 ablation or Stage 3 training/validation.**

| Metric | **Match #28** (Held-Out Test)<br>Thailand Open 2021 Finals (MS, 30fps, R vs R) | **Match #25** (Held-Out Test)<br>Thailand Open 2021 QF (WS, 30fps, L vs L) | **Match #10** (Cross-Venue External)<br>Sudirman Cup 2019 (MS, 25fps, R vs R) |
| :--- | :---: | :---: | :---: |
| **Stage 0 Clean Retention / False Excl** | **100.00% / 0.00%** | **100.00% / 0.00%** | *External 25fps (unaligned CSV)* |
| **Stage 0 Compute Reduction** | 69.85% (84 segs, 34,557 f) | 70.98% (77 segs, 27,420 f) | **73.61%** (71 segs, 22,689 f) |
| **Stage 1 Drift / ReID Ambig Segs** | 1 / 0 | **0 / 0** | 2 / **0** |
| **Stage 2 Compiled Events / Rallies** | 728 / 65 | 462 / 73 | 653 / 72 |
| **Stage 2 ±3f F1 (vs ShuttleSet)** | **90.66%** (P 96.02% / R 85.87%) | **80.30%** (P 92.64% / R 70.86%) | *External 25fps* |
| **Stage 2 ±5f Prec / Rec / F1** | **96.84% / 86.61% / 91.44%** | **93.94% / 71.85% / 81.43%** | *External 25fps* |
| **Stage 2 ±5f Hitter Side Accuracy** | **95.60%** | **95.16%** | *External 25fps* |
| **Stage 3 Routes (`dual / pose / abstain`)** | `683 / 1 / 44` (6.0% abstain) | `314 / 1 / 147` (31.8% abstain*) | `585 / 3 / 65` (10.0% abstain) |
| **Stage 4 Clean Audited Events (%)** | **518 (71.2%)** | 231 (50.0%) | **371 (56.8%)** |
| **Stage 4 Valid Clean Transition Pairs** | 363 | 97 | 243 |
| **Stage 4 Patterns (`A / B / Suppressed`)** | `183 / 133 / 210` (`MOMENTUM_REV=8`, `SCRAMBLE=28`) | `79 / 20 / 231` (`MOMENTUM_REV=4`) | `189 / 84 / 282` (`MOMENTUM_REV=7`) |
| **Event `anchor_uncertainty_flag` (Val/Train-Calibrated)** | **2.7%** (20 / 728, `valid_disp_n=456`)† | **4.5%** (21 / 462, `valid_disp_n=182`)† | **1.7%** (11 / 653, `valid_disp_n=324`)† |
| **Transition Matrix `weighted_row_L1`**<br>*(Unfiltered → Clean Audited)* | `0.3129 → 0.2629` (**-16.0%**) | `0.7031 → 0.5819` (**-17.2%**) | *N/A (no aligned GT)* |
| **Sharded `viewer_bundle` Size** | **8.00 MB** (84 shards) | **5.81 MB** (77 shards) | **5.35 MB** (71 shards) |
| **Pydantic v2 `validate-ir`** | **PASS** | **PASS** | **PASS** |

*\*Honest Cross-Domain & Architectural Observations*:
1. **OOD Safe Degradation on Match #25 (Left-Handed Women's Singles)**: Match #25 features two **left-handed** women's singles players (`Carolina Marin [L]` vs `Supanida Katethong [L]`), a stroke-pose distribution underrepresented in the 5-match Stage 3 training set. Instead of overconfidently emitting wrong labels, the Reliability Router safely abstained on `31.8%` of strokes (`147 / 462`), which directly cut downstream transition-matrix `weighted_row_L1` from `0.7031 → 0.5819` (`-17.2%`) and `joint_64cell_l1` from `0.8350 → 0.6826` (`-18.3%`). Also note that because Match #25 Set 1 started with Player A on the bottom half while `Stage1Config` defaults `initial_top_player_id="P1"`, `P1/P2` slot names track both players with `95.16%` cross-set consistency (swappable via `--initial-top-player-id`).
2. **Why `pose_only` Triggers on `5 / 1,843` (`0.27%`) Strokes End-to-End**: Phase 2's trajectory-dropout stress test (`+10.5%` to `+20.7%` Macro-F1) measures the **Oracle-hit theoretical fault-tolerance upper bound**. In Phase 3 end-to-end execution, Stage 2's shuttle-kinematics hit detector pre-filters `99.24%` (`1,829 / 1,843`) of detected hits to `shuttle_obs_ratio >= 0.35`. Only `14` strokes (`0.76%`) entered `pose_only` (`5` accepted, `9` honestly abstained at `conf < 0.52`), while `96.5%` (`247 / 256`) of abstentions were `dual_stream` low-confidence OOD rejections. `PoseOnlyBiGRU` serves as a safety net today and receives full live traffic once v2 adds an orthogonal Stage 2 hit trigger (e.g., Audio Onset).
3. **†Anchor Uncertainty Calibration & Known Aerial Jump-Smash Blind Spot**: Static thresholds (`bbox_bottom_jump_ratio = 0.20`, `ankle_asym_ratio = 0.26`) are verified on non-test **Val Match #21 + Train Match #37** (`1,201` strokes: `elev p95 = 0.163–0.185*bh`, `p99 = 0.203–0.217*bh`; `asym p95 = 0.212–0.227*bh`, `p99 = 0.242–0.270*bh`), eliminating standing-shoe and grounded-lunge false alarms. However, auditing Match #28 smashes over a `±12`-frame takeoff window confirms that **symmetric two-foot aerial jump smashes** (`51` smashes with `≥ 25px` vertical rise, up to `75px`) are **not** caught by `anchor_uncertainty_flag` because YOLO's bbox bottom `y2` rises synchronously with the shoes and the `±2f` smoothing window rides the jump apex. This rule therefore intercepts ankle occlusion, extreme vertical splits, and abrupt `±2f` spikes, while full aerial jump-smash gating is documented as an explicit v2 boundary in `docs/failure_boundary_catalog.md`.
4. **Cross-Venue Scope Statement**: Three independent matches across two tournaments (Thailand Open 2021 & Sudirman Cup 2019), two frame rates (30fps & 25fps), MS + WS, and R/L handedness establish strong **preliminary cross-match verification**—not universal multi-venue generalization across arbitrary camera rigs or non-green courts without per-match 4-corner homography calibration.

---

## 3. Stage 4 Tactical Insights & Error-Propagation Summary (Match #28)

On held-out Match #28 (`Viktor Axelsen [P1, R]` vs `Ng Ka Long Angus [P2, R]`):
- **Audit-Gated Transition Fidelity**: Filtering `INCOMPLETE_RALLY`, `requires_human_review=True`, and `ABSTAIN` strokes (`71.2%` clean coverage, `363` valid adjacent pairs) cuts transition matrix Total Variation error on `clear` to **`0.0196` (98.0% faithful)**, `drop` to **`0.0310` (96.9% faithful)**, `smash` to **`0.0423` (95.8% faithful)**, and `lift` by more than 2× (`0.1969 → 0.0875`).
- **Deterministic Commentary Highlights (`tactical_patterns.json`, post anchor-threshold calibration)**:
  - `HIGH_CLEAR_RESET: 57`, `AROUNDHEAD_ATTACK: 56`, `RALLY_LOAD_SUMMARY: 43`, `OFFENSIVE_PRESSURE: 32`, `NET_DOMINANCE_FORCED_LIFT: 31`, `DEFENSIVE_SCRAMBLE: 28`, `BACKHAND_EXECUTION: 23`, `SMASH_AND_FOLLOW: 21`, `BACKHAND_SIDE_PINNING: 15`, `OPPONENT_MOMENTUM_REVERSAL: 8`, `RELIABILITY_POSE_ONLY: 1`, `CLEAR_DROP_SMASH_SETUP: 1`.
  - **`PATTERN_SUPPRESSED: 210`**: Every unverified stroke explicitly pauses multi-stroke tactical inference with auditable reasons.

---

## 4. Deliverables & Paths

- **Stage 4 Package**: `src/bti/stage4_tactics/` (`engine.py`, `patterns.py`, `reports.py`)
- **Compact Viewer Exporter**: `src/bti/viz/viewer_export.py`
- **Live-Sync React + Canvas Viewer**: `viewer/` (`npm run dev` serves Match #28 directly at `http://localhost:5173`)
- **Compiled Match Reports & Bundles**:
  - Match #28: `outputs/phase3_match28/tactical_report/` & `outputs/phase3_match28/viewer_bundle/`
  - Match #25: `outputs/phase3_external/match25/` (`match_tactical_ir.json`, `tactical_report/`, `viewer_bundle/`, `annotated_debug.mp4`)
  - Match #10: `outputs/phase3_external/match10/` (`match_tactical_ir.json`, `tactical_report/`, `viewer_bundle/`, `annotated_debug.mp4`)
- **Failure Boundary Catalog**: `docs/failure_boundary_catalog.md` + `docs/assets/failure_cases/`
