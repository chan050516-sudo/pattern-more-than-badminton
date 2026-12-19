# Phase 0 Feasibility Audit Report — **GO**

- **Date**: 2026-12-19
- **Reference Match**: ShuttleSet Match #28 (`Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals`, YouTube `IuXmsimDOW8`, Format `136`: `1280×720`, H.264, `30.0 fps`)
- **Hardware**: NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows, Python 3.11.9 (`.venv`), PyTorch `2.6.0+cu124`, PyAV `18.1.1`, Pydantic `2.14.4`, Ultralytics `8.4.249`

---

## 1. Go / No-Go Exit Gate Verdict: **PASS (GO)**

| Exit Gate Item | Result | Evidence |
| :--- | :--- | :--- |
| **1. Data availability & `PTS` zero-drift alignment** | **PASS** | `time_base = 1/15360`, 114,599 consecutive PTS deltas are identically `512` ticks (`33.3333 ms`, `std = 0.0 ms`, no VFR). Visual contact sheets over 20 Set 1 hits + 5 Set 2 hits (spanning 00:06:28 → 00:50:54) confirm zero frame drift (`offset = 0` at racket-shuttle contact). |
| **2. Singles court calibration (`5.18m × 13.40m`)** | **PASS** | Verified visually that ShuttleSet `homography.csv` corners are **doubles outer corners (`6.10m × 13.40m`)**. Converting inward by exact BWF `0.46m` per side (`CourtCalibration.from_doubles_corners`) aligns singles sidelines, short service lines, center lines, and net line pixel-for-pixel. |
| **3. YOLOv8-Pose & TrackNetV3 real baselines** | **PASS** | Measured across 6 clean Set 1 rallies (68 strokes, 1,859 frames): YOLOv8m-pose runs at `25–37 FPS` (`439–684 MB` VRAM) with `92.4%–100%` 2-player lock; TrackNetV3 reaches `87.8%–91.9%` `OBSERVED` ratio and `98.5%–100%` `±2`-frame hit-window coverage (`conf ∈ [0.30, 0.50]`). |
| **4. Single-rally v3.1 IR compilation** | **PASS** | Rally 1 (17 strokes) compiled end-to-end into `outputs/phase0_audit/rally1_match_tactical_ir.json`, passing strict Pydantic v2 v3.1 round-trip validation, plus `outputs/phase0_audit/rally1_debug.mp4`. |

---

## 2. Quantitative Baseline Summary

### 2.1 YOLOv8-Pose & Ground Anchor Baseline (6 Rallies, 1,859 Frames)
- **Model comparison (Rally 1, 504 frames)**:
  - `yolov8m-pose`: `36.66 FPS` (warm), `439.2 MB` peak VRAM, `100.0%` 2-player lock, `0.9196` top / `0.7683` bottom mean pose confidence.
  - `yolov8s-pose`: `217.9 MB` peak VRAM, `99.8%` 2-player lock, `0.9004` top / `0.7591` bottom mean pose confidence.
  - **Decision**: Adopt **`yolov8m-pose`** as default (comfortably fits RTX 2050 4 GB VRAM at 25–37 FPS with stronger keypoint confidence).
- **Anchor stability & comparison**:
  - Temporal median smoothing (`w=5`) cuts frame-to-frame anchor step jitter from `~0.06–0.07 m` down to `~0.03–0.05 m`.
  - Distance to ShuttleSet human-clicked `player_location_x/y` (134 comparisons): median `0.544 m`, mean `0.577 m`, P90 `0.974 m`. (ShuttleSet clicks vary between torso/feet; visual inspection confirms our foot-plane anchors track real court contact cleanly.)

### 2.2 TrackNetV3 Three-State Threshold Sweep (6 Rallies, 1,619 Active Frames, 68 Strokes)
With cross-hit-window interpolation ban (`hit_frame ± 3`) and `max_interp_gap = 4`:

| Conf Threshold | `OBSERVED` | `INTERPOLATED` | `UNKNOWN` | Exact Hit `OBSERVED` | `±2f` Hit Window `OBSERVED` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.30` | **91.91%** | 0.25% | 7.84% | 88.24% (60/68) | **100.0%** (68/68) |
| `0.50` | **87.77%** | 0.25% | 11.98% | 76.47% (52/68) | **98.53%** (67/68) |
| `0.70` | 43.36% | 4.82% | 51.82% | 16.18% (11/68) | 70.59% (48/68) |

- **Runtime**: `7.75 FPS` (`1,898.6 MB` peak VRAM) in FP32 with full `sliding_step=1` 8× temporal ensemble.
- **Takeaway**: `conf = 0.70` is over-conservative under temporal ensembling; calibrated working range is `0.35–0.50`.

---

## 3. Real-World Findings Discovered During Phase 0 (Action Items for Phase 1)

1. **ShuttleSet Label Spelling Variant Caught**: Across all 44 matches (104 CSVs), `過度切球` is used in CSV data while the README states `過渡切球`. Both variants are now mapped to `drop` in `src/bti/schemas/ontology.py` (19/19 unique ShuttleSet strings verified).
2. **Real Mid-Rally Close-Up Serve Cut Observed**: Match 28 Set 1 `R29 S1` (`f=38750`) is a broadcast close-up of the server's hand (labeled `未知球種` in ShuttleSet), directly motivating Stage 0's `CLOSEUP` filter and `INCOMPLETE_RALLY` tagging.
3. **Directional Pose Confidence Bias**: `player_bottom` faces away from the camera, lowering COCO facial keypoint (0–4) confidences (`0.76` vs `0.92` for `player_top`). In Phase 1, compute `pose_confidence_mean` over **body keypoints 5–16** so reliability routing treats both sides symmetrically.
4. **TrackNetV3 Throughput Optimization**: Adding FP16 autocast (`torch.amp.autocast('cuda')`) + `sliding_step=2` or `4` in Phase 1 will speed up full-match inference 3–6× on RTX 2050.
5. **Debug Video Text Rendering**: Replace OpenCV ASCII-only `putText` for Chinese `raw_18_class_top1` on the HUD with ASCII/English ontology names (or PIL font rendering) so labels never display as `???`.
6. **Ultralytics Config Path**: Set `YOLO_CONFIG_DIR` inside the workspace to avoid sandbox permission warnings on `%APPDATA%\Ultralytics\settings.json`.
