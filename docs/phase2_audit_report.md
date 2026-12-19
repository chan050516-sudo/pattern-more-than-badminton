# Phase 2 Research Core Audit Report (Factorized Classification, LOPO & Reliability Routing)

- **Date**: 2026-12-19
- **Dataset**: **8 PTS-verified BWF singles matches** (`5,065` clean strokes, 4 Men's Singles + 4 Women's Singles, 11 distinct players including left-handed Carolina Marin, across 3 BWF tournaments: YONEX Thailand Open 2021, TOYOTA Thailand Open 2021, HSBC BWF World Tour Finals 2020).
- **Strict Anti-Leakage Splits**:
  - **Match-Level Split**: `Train = [26, 33, 34, 37, 42]` (`3,019` strokes) | `Val = [21]` (`628` strokes) | `Test = [25, 28]` (`1,418` strokes — includes Match #25 with 100% unseen players & left-handed Carolina Marin, plus Match #28 with full Phase 1 End-to-End outputs).
  - **Leave-One-Player-Out (LOPO)**: 3 multi-match unseen-player folds (`PUSARLA V. Sindhu`, `Ratchanok INTANON`, `Viktor AXELSEN`).

---

## 1. Experiment A: Progressive Model Ablation Ladder (Match-Level Split, `Test = [25, 28]`)

Dual reporting on **canonical 8 classes** (`serve, clear, smash, drop, drive_push, lift, net, rush`) AND **raw ShuttleSet 18 classes**, plus native **`is_backhand`** / **`is_aroundhead`**:

| Model | 8-Class Acc | 8-Class Macro-F1 | 18-Class Acc | 18-Class Macro-F1 | `is_backhand` F1 / AUC | `is_aroundhead` F1 / AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Handcrafted + LogisticRegression** | 76.87% | 70.97% | 60.51% | 44.84% | — | — |
| **2. Handcrafted + RandomForest** | 82.37% | 77.58% | **70.38%** | **54.11%** | — | — |
| **3. Handcrafted + LightGBM** | **82.93%** | **77.94%** | 69.82% | 51.65% | 0.6729 / 0.7951 | **0.2974 / 0.8958** |
| **4. Pose-only BiGRU** | 50.71% | 44.14% | 36.74% | 27.83% | **0.7507 / 0.8769** | 0.2298 / 0.7679 |
| **5. Trajectory-only BiGRU** | 76.59% | 71.40% | 59.10% | 47.72% | 0.6426 / 0.7578 | 0.1948 / 0.7456 |
| **6. Dual-stream BiGRU (Selected Neural)** | 74.68% | 67.75% | 56.35% | 43.81% | 0.6727 / 0.8045 | 0.2767 / 0.8008 |
| **7. Lightweight Dual Transformer** | 71.86% | 66.82% | 56.91% | 45.19% | 0.6557 / 0.7600 | 0.2270 / 0.8246 |

### Key Scientific Takeaways (Validating Proposal v3.1 Section 5 & Section 10)
1. **Why `LightweightTransformer` was rejected**: Under limited matches (5 train matches / 3,019 strokes), `DualStreamBiGRU` consistently outperformed `LightweightTransformer` on both Val (`79.30%` vs `75.57%`) and Test (`74.68%` vs `71.86%`), validating Proposal v3.1's discipline against over-parameterized models.
2. **Strong physics-informed LightGBM baseline (`82.93% Acc / 77.94% Macro-F1`)**: On Match #28 (clean pose `0.943`), `DualStreamBiGRU` matches LightGBM (`82.68% Acc / 78.52% Macro-F1`), whereas on Match #25 (unseen left-handed player + degraded pose `0.535`), tree splits on our 67 domain features (shuttle launch angle, top-frame exit, far displacement, court anchors) remain far more resilient to noisy pose inputs.
3. **Modality complementarity**: `PoseOnlyBiGRU` is weak on overall shot type (`50.7%`) without trajectory context, yet achieves the **highest `is_backhand` score (`F1 = 0.7507`, `ROC-AUC = 0.8769`)**, proving that execution-style attributes are strongly pose-driven.

---

## 2. Experiment B: Leave-One-Player-Out (LOPO) Generalization

| Held-Out Unseen Player | Test Strokes | `ML_LightGBM` Acc / Macro-F1 | `DualStreamBiGRU` Acc / Macro-F1 |
| :--- | :---: | :---: | :---: |
| **PUSARLA V. Sindhu** | 563 | 78.51% / 74.02% | 77.26% / **78.90%** |
| **Ratchanok INTANON** | 592 | 78.89% / 74.61% | **80.24% / 77.41%** |
| **Viktor AXELSEN** | 1,332 | **85.44% / 79.30%** | 80.33% / 73.92% |
| **Mean across LOPO Players** | — | **80.95% / 75.98%** | 79.28% / **76.74%** |

Both LightGBM (`76.0%` mean Macro-F1) and DualStreamBiGRU (`76.7%` mean Macro-F1) generalize cleanly to unseen players without identity memorization.

---

## 3. Experiment C & D: Reliability Routing & Selective Risk-Coverage

### 3.1 Controlled Shuttle Trajectory Dropout Stress Test (`outputs/phase2_experiments/reliability_routing_stress_test.png`)
| Simulated TrackNetV3 Dropout | Naive Dual-Stream Acc / F1 | Reliability-Routed (`Dual → Pose`) Acc / F1 | **Routing Gain** |
| :---: | :---: | :---: | :---: |
| `0%` | 74.68% / 67.75% | 74.54% / 67.40% | -0.14% / -0.34% |
| `25%` | 60.79% / 55.98% | **67.84% / 60.59%** | **+7.05% / +4.61%** |
| `50%` | 46.47% / 44.86% | **63.12% / 56.69%** | **+16.64% / +11.83%** |
| `75%` | 31.38% / 28.82% | **56.70% / 48.85%** | **+25.32% / +20.03%** |
| `100%` | 17.21% / 12.82% | **50.71% / 44.14%** | **+33.50% / +31.32%** |

### 3.2 Selective Risk-Coverage Curve (`outputs/phase2_experiments/risk_coverage_curve.png`)
- At **75% coverage** (abstaining on the bottom 25% lowest-confidence strokes):
  - Selective Risk drops from `32.7% → ~21%`, Macro-F1 rises from `~59% → ~70%`, and **Action-Distribution L1 Divergence vs Covered GT is cut nearly in half (`0.114 → 0.060`)**.

---

## 4. Experiment E: `Oracle Hit + Oracle Position` vs `End-to-End` on Held-Out Match #28

| Evaluation Regime (Match #28) | Events / Coverage | 8-Class Acc | 8-Class Macro-F1 | Weighted-F1 | Dist L1 vs Full GT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Oracle (All 814 strokes)** | 814 (100.0%) | 82.68% | 78.52% | 81.50% | 0.1622 |
| **Oracle (`ACCEPTED` only)** | 768 (94.4%) | **84.51%** | **80.19%** | **83.25%** | 0.1841 |
| **End-to-End (All 732 auto events, 632 matched ±5f)** | 732 (100% E2E) | 79.27% | 72.50% | 77.96% | 0.1358 |
| **End-to-End (`ACCEPTED` & `!requires_human_review`)** | 479 (65.4% E2E) | **83.98%** | **75.12%** | **82.80%** | 0.2094* |

- **Cascade Error Attribution**: Moving from Oracle hits/positions to fully automatic Stage 0→1→2→3 attenuates accuracy by `-3.41%` (`82.68% → 79.27%`) and Macro-F1 by `-6.02%` (`78.52% → 72.50%`).
- **Recovery via Audit + Abstention Isolation**: Filtering out `ABSTAIN` (`54` events) and `requires_human_review = true` recovers End-to-End accuracy by **`+4.71%`** (`79.27% → 83.98%`), surpassing unfiltered Oracle accuracy (`82.68%`).
- **\*Honest Selection-Bias Observation**: Filtering to 65.4% clean E2E events slightly raises L1 divergence against the *full* GT distribution (`0.1358 → 0.2094`) because fast/rare exchanges (`smash`/`rush`) disproportionately trigger `CONSECUTIVE_SAME_HITTER` / `ABSTAIN` compared to slower `net`/`lift` strokes. Reporting both covered accuracy and distribution-shift tradeoffs ensures transparent tactical reporting in Stage 4.

---

## 5. Phase 2 Exit Gate Verdict: **PASS (Ready for Phase 3)**

- Saved calibrated Stage 3 checkpoints (`weights/stage3/dual_stream_best.pt`, `pose_only_best.pt`, `router_config.json`) and wired `--stage3-weights-dir` into `bti compile`.
- Upgraded Match #28 End-to-End `match28_end_to_end_tactical_ir.json` passes strict Pydantic v2 v3.1.1 validation (`bti validate-ir`), with 21/21 unit tests passing.
