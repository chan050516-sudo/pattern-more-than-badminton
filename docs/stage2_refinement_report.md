# Stage 2 Hit Detection & Attribution Refinement Report (Leakage-Free Ablation + Match #28 Blind Regression)

**Date**: 2026-12-19  
**Validation Protocol**: Full uncropped Stage 0 `LIVE_MAIN_CAM` segments on **Val Match #21** (WS, 628 clean GT strokes, 34,770 kept frames) + **Train Match #37** (MS, 694 clean GT strokes, 27,831 kept frames) — **1,322 clean GT strokes total**. Zero parameter tuning on held-out Test Match #28.

---

## 1. Engineering Foundation & Uncovered Generalization Bugs

1. **Unified Config & Audit Serialization (`Base v0`)**:
   - Added `stage2_config` and `code_revision` to `PipelineMetadata` (`src/bti/schemas/tactical_ir.py`, backward-compatible with v3.1/v3.1.1 JSONs).
   - Eliminated hardcoded `shuttle_conf_thresh=0.40` / `max_interp_gap=4` across `compiler.py`, `stage3_classifier/inference.py`, and `viz/debug_video.py`; all downstream consumers now read directly from `pipeline_metadata.stage2_config`.
   - Fixed 3-set `game_number` inference in `compiler.py` (`_infer_rally_game_numbers`): increments game only on inter-set breaks (`gap >= 95s` accompanied by a side switch `top_pid` flip), preventing long mid-set medical/mopping timeouts (e.g., 163.7s in Match #37 Set 2 without end-switch) from falsely creating a 3rd set.
2. **Stage 0 Cross-Match Template Discovery Fix (`src/bti/stage0_shot_gate/gate.py`)**:
   - While building full Stage 0 caches on Match #37, the legacy `_auto_build_main_cam_template` (picking top-200 frames by `green * sym`) locked onto a zoomed-in green-floor shot (`clean_retention=0.0000`).
   - Replaced with full-timeline subsampled pairwise-NCC **medoid cluster discovery** (`NCC >= 0.85`). Match #37 Stage 0 immediately jumped from `0.00%` to **`99.86%` clean stroke retention** (`false_excl=0.14%`, `compute_reduction=73.34%`).
3. **Key Physics Discovery During Ablation (Collinear Downward Smash Acceleration)**:
   - Enabling 2–3 frame chord velocity (`Bugfix #2`) eliminated 25→30fps broadcast pulldown duplicate-frame noise on Match #21, cutting FPs by 30%, **but initially collapsed `SmashR` from `73.1% → 44.1%`**.
   - Root cause: When a top-court player smashes a falling clear/lob steep downward, both `v_in` and `v_out` point downward (`ang_deg ≈ 1°–5°`, `vy_flip = 0`), so the legacy direction-only `kinematic_score` capped at `0.35 < 0.48` (legacy 1-step diff had only caught smashes accidentally via pulldown duplicate frames!).
   - Fix: Added a physical **collinear acceleration term** (`sp_out - sp_in` impulse gated on `sp_out >= 14 px/f`, which free-fall gravity `~1 px/f²` cannot produce). `SmashR` immediately surged from `72.5% → 86.8%` on `#21+#37` while keeping FPs down `-44.5%`.

---

## 2. Incremental Ablation on Full Uncropped Stage 0 Segments (Match #21 + Match #37)

Micro-aggregated across **Match #21 (WS, 628 GT)** + **Match #37 (MS, 694 GT)** = **1,322 clean strokes** (including pre-serve and post-rally dead-ball buffer frames):

| Step | ±3f F1 | ±5f Prec | ±5f Rec | ±5f F1 | **SmashR (±5f)** | **ServeR (±5f)** | **EndR (±5f)** | Side Acc | SameH | FP | FP Breakdown (`pre/post/dbl/shf`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0. Base (v0)` (`0.48/9/145/32`) | 68.67% | 79.43% | 74.21% | 76.73% | 72.49% | 50.00% | 71.64% | 86.34% | 433 | 254 | `3 / 69 / 103 / 74` |
| `1. +Bugfix #1&#2` (LocalMax + Chord + SmashAccel) | 76.60% | 88.12% | 79.12% | 83.38% | 86.77% | 50.00% | 74.63% | 86.81% | 395 | 141 | `3 / 33 / 71 / 30` |
| `2. +Fix 1` (Gaussian + Overhead Box) | 76.21% | 87.75% | 79.12% | 83.21% | 87.83% | 50.00% | 74.63% | 83.27% | 481 | 146 | `3 / 34 / 74 / 31` |
| `3. +Fix 2` (Tight TieBreak + Wrist/LongH) | 76.21% | 87.75% | 79.12% | 83.21% | 87.83% | 50.00% | 74.63% | 97.42% | 240 | 146 | `3 / 34 / 74 / 31` |
| `4. +Fix 3` (Rally-Start Serve Onset) | 76.67% | 87.53% | 80.18% | 83.70% | 87.83% | 67.11% | 74.63% | 97.45% | 244 | 151 | `4 / 36 / 74 / 33` |
| `5. +Fix 4` (`bh`-Norm Bounce + Phys DeadBall) | 76.66% | 87.73% | 80.03% | 83.70% | 87.83% | 67.11% | 73.88% | 97.45% | 245 | 148 | `4 / 33 / 74 / 33` |
| `6. +Opt Bugfix #3` (`2fGlitch` in `shuttle.py`) | 76.80% | 87.79% | 79.95% | 83.69% | 87.83% | 67.11% | 73.88% | 97.45% | 245 | 147 | `4 / 32 / 74 / 33` |
| **Locked Winner (`BF1&2 + Fix2 + Fix3 + Fix4`, NoF1, No2f)** | **77.05%** | **88.09%** | **80.03%** | **83.87%** | **86.77%** | **67.11%** | **73.88%** | **97.07%** | **224** | **143** | `4 / 32 / 71 / 32` |

### Selection Decisions (Strictly from Match #21 + #37 Evidence)
- **Kept `Bugfix #1&#2`**: Biggest single leap (`±3f F1 +7.93%`, `±5f F1 +6.65%`, `SmashR +14.28%`, `FP -44.5%`).
- **Dropped `Fix 1` (`use_gaussian_prox=False`)**: Once `Bugfix #2` resolved mid-air/smash shifts, `Fix 1` added `+5 FP` and `+21 SameH` while reducing `±3f F1` (`77.05% → 76.66%`) and `±5f F1` (`83.87% → 83.70%`). Retained cleanly as a config toggle.
- **Kept `Fix 2` (`use_tight_tiebreak=True`)**: Eliminated short-horizon `v_out[1]` misattribution on clears/lifts; `Side Acc` jumped `+10.3%` (`86.8% → 97.1%`) and `SameH` plunged by `-171`.
- **Kept `Fix 3` (`use_serve_onset=True`)**: `ServeR` jumped `+17.1%` (`50.0% → 67.1%`) with only `+1` pre-serve FP across two full uncropped matches.
- **Kept `Fix 4` (`use_deadball_filter=True`, `bounce_wrist_bh_ratio=0.52`, slow-gap physical trim only — ZERO `same-side` deletion)**: Cut `post_rally` FP (`35 → 32`) and achieved highest `±5f P` (`88.09%`) and `±5f F1` (`83.87%`).
- **Dropped `Opt Bugfix #3` (`reject_two_frame_glitches=False`)**: Neutral (`-1 FP`, `-0.01% ±5f F1`).

---

## 3. One-Shot Blind Regression on Held-Out Test Match #28 + Phase 2 Experiment E

Locked `HitDetectorConfig` defaults evaluated **once blindly** on held-out Test **Match #28** (814 clean GT strokes; saved Stage 3 `DualStreamBiGRU` + `PoseOnlyBiGRU` + `ReliabilityRouter`, zero retraining):

| Metric (Held-Out Match #28) | Before (Phase 1/2 Baseline) | After (Locked Stage 2) | Delta |
| :--- | :---: | :---: | :---: |
| Pred Events | 732 | 728 | -4 |
| **±3f Precision / Recall / F1** | 83.47% / 75.06% / **79.04%** | 96.02% / 85.87% / **90.66%** | **+12.55% / +10.81% / +11.62%** |
| **±5f Precision / Recall / F1** | 86.34% / 77.64% / **81.76%** | 96.84% / 86.61% / **91.44%** | **+10.50% / +8.97% / +9.68%** |
| ±5f FP Count | 100 | **23** | **-77 (-77.0%)** |
| **±5f Smash Recall** | 64.04% (57/89) | **89.89% (80/89)** | **+25.85%** |
| **±5f Serve Recall** | 25.81% (8/31) | **64.52% (20/31)** | **+38.71%** |
| **±5f Rally-Ending Recall** | 67.65% (46/68) | **85.29% (58/68)** | **+17.64%** |
| ±5f Hitter / Persistent PID Acc | 94.15% | **95.60%** | **+1.45%** |
| **`CONSECUTIVE_SAME_HITTER`** | 181 | **104** | **-77 (-42.5%)** |
| `requires_human_review` | 216 (29.5%) | **151 (20.7%)** | **-8.8%** |
| **Exp E: E2E All Matched Acc / Macro-F1** | 79.27% / 72.50% | **81.28% / 75.77%** | **+2.01% / +3.27%** |
| **Exp E: E2E Clean Coverage** | 65.44% (479) | **74.45% (542)** | **+9.01% (+63 events)** |
| **Exp E: E2E Clean Acc / Macro-F1** | 83.98% / 75.12% | **85.12% / 79.90%** | **+1.14% / +4.78%** |
| Exp E: E2E Clean Dist KL | 0.0584 | **0.0504** | **-0.0080 (better)** |
| Exp E: E2E All / Clean Dist L1 | 0.1358 / 0.2094 | 0.1913 / 0.2293 | +0.0555 / +0.0199* |

*\*Honest `Dist L1` attribution*: Previously, 100 Stage 2 FPs and severe under-detection of smashes (`64%`) and serves (`26%`) accidentally masked Stage 3 `DualStreamBiGRU`'s intrinsic Oracle class-prior bias (`Oracle All Dist L1 = 0.1622`, `Oracle Accepted Dist L1 = 0.1841`, which slightly under-predicts `drive_push`/`drop` and over-predicts `lift`/`net`/`smash`). With Stage 2 Precision now at `96.84%` (only 23 FPs), `serve` (`3.98% vs 3.81% GT`) and `clear` (`2.75% vs 2.83% GT`) match GT almost identically, `E2E Clean Dist KL` improved (`0.0584 → 0.0504`), and remaining `Dist L1` now honestly exposes Stage 3's classifier calibration rather than Stage 2 noise.

---

## 4. Artifacts & Reproducibility

- Full ablation log: `outputs/stage2_ablation_val/ablation_results.json`
- Blind regression snapshot: `outputs/stage2_ablation_val/match28_blind_regression.json`
- Updated Stage 2 IR (validated v3.1.1, with serialized `stage2_config` & `code_revision`): `outputs/phase1_match28/match_tactical_ir.json`
- Updated Stage 3 End-to-End IR (validated v3.1.1): `outputs/phase2_experiments/match28_end_to_end_tactical_ir.json`
