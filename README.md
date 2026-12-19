# Pattern > Badminton — Broadcast-to-Tactical-IR Compiler (`bti` v3.1.1)

An auditable, uncertainty-first **5-stage monocular BWF singles broadcast compiler** that converts raw, unedited badminton broadcast videos (`.mp4`) into schema-validated `match_tactical_ir.json` (Pydantic v2), conditional tactical transition matrices, deterministic commentary patterns, debug videos, and a zero-latency React + Canvas live-sync viewer.

> **Core Engineering Principle (`Pattern > Badminton`)**: Never fabricate missing physics. Separate observed facts from model inferences, ban trajectory interpolation across hit windows, never overwrite conflicting hitter attributions, route degraded frames to `pose_only` or `ABSTAIN`, and explicitly suppress multi-stroke tactical chains (`PATTERN_SUPPRESSED`) whenever upstream uncertainty appears.

---

## 1. Five-Stage Decoupled Architecture

```text
Raw BWF .mp4
  │
  ▼ [Stage 0] Broadcast Shot & View Gate (PyAV exact PTS + pairwise-NCC medoid main-cam discovery)
  │           └─> segments.json (99.8%–100.0% clean stroke retention, ~70% compute reduction)
  ▼ [Stage 1] Singles 5.18m×13.40m Calibration + Drift Check + YOLOv8m-Pose + TrackNetV3 FP16
  │           └─> stage1_cache/ (ground anchors w/ uncertainty flag + 3-state shuttle w/ cross-hit ban)
  ▼ [Stage 2] Probabilistic Hit Detector + Non-Destructive Validator + v3.1.1 IR Compiler
  │           └─> match_tactical_ir.json (local-max NMS, chord + collinear smash accel, wrist tie-break, serve onset)
  ▼ [Stage 3] Factorized Stroke Classifier (DualStreamBiGRU + PoseOnlyBiGRU) + Reliability Router
  │           └─> 8 canonical classes + 18 raw + native backhand/aroundhead + Selective ABSTAIN
  ▼ [Stage 4] Deterministic Tactical Engine + Sliding-Window Pattern Matcher + Live Viewer Exporter
              ├─> tactical_report/ (CSV matrices w/ support counts, spatial 3-metrics, PNG charts, tactical_patterns.json)
              ├─> annotated_debug.mp4 (broadcast overlay + 2D 5.18m×13.40m radar)
              └─> viewer_bundle/ (5–8 MB integer-quantized sharded tracks for React+Canvas Viewer)
```

---

## 2. Quickstart (One-Command CLI)

### Install (Python 3.11+ via `uv` or `pip`)
```bash
pip install -e .
pytest -v tests
```

### Compile a Full Raw BWF Singles Match End-to-End (Stage 0 → 4 + Viewer Bundle + Debug Video)
```bash
bti compile data/raw/match28_axelsen_ng_thailand_open_2021_finals.mp4 \
  --match-id match28_axelsen_ng_thailand_open_2021_finals \
  --out-dir outputs/match28_full \
  --corners 412.2,302.6,863.8,300.8,289.4,660.4,989.0,658.6 \
  --corners-type doubles \
  --p1-name "Viktor Axelsen" --p1-hand R \
  --p2-name "Ng Ka Long Angus" --p2-hand R \
  --stage3-weights-dir weights/stage3 \
  --export-viewer
```

### Standalone Stage 4 Analytics, Viewer Export & Schema Validation
```bash
# Run Stage 4 tactical reports + deterministic commentary patterns on an existing IR
bti analyze outputs/phase2_experiments/match28_end_to_end_tactical_ir.json \
  --out-dir outputs/phase3_match28/tactical_report

# Export compact sharded viewer tracks (~5–8 MB per 50-min match)
bti export-viewer outputs/phase2_experiments/match28_end_to_end_tactical_ir.json \
  --stage1-cache outputs/phase1_match28/stage1_cache \
  --corners 412.2,302.6,863.8,300.8,289.4,660.4,989.0,658.6 \
  --segments outputs/phase1_match28/segments.json \
  --video-filename match28_axelsen_ng_thailand_open_2021_finals.mp4 \
  --out-dir outputs/phase3_match28/viewer_bundle

# Strict Pydantic v2 validation
bti validate-ir outputs/phase2_experiments/match28_end_to_end_tactical_ir.json
bti validate-segments outputs/phase1_match28/segments.json
```

### Launch the Read-Only Live-Sync React + Canvas Viewer
```bash
cd viewer
npm install
npm run dev
# Open http://localhost:5173 (streams local MP4 + lazy-loaded shards with requestVideoFrameCallback)
```
Features: **Commentary View vs Audit View**, **Rally Timeline Scrubber + Skip Dead-Ball & Replays**, **3-State Shuttle Trail**, **2D Singles Radar (3s footprint + uncertainty halo + live distance bar)**, and **Live Deterministic Commentary Feed with `PATTERN_SUPPRESSED` circuit breakers & clickable Audit Evidence Drawer**.

---

## 3. Verified Benchmark Summary (Leakage-Free Match-Level & LOPO Protocol)

### Stage 0–4 End-to-End Verification Across 3 Held-Out / External Matches
| Match (Zero Tuning / Zero Training Leakage) | Stage 0 Clean Ret / Compute Red | Stage 2 ±3f F1 | Stage 2 ±5f Prec / Rec / F1 | Stage 2 Side Acc | Stage 4 Clean Coverage | Transition Matrix `weighted_row_L1` (Unfilt → Clean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Match #28** (Thailand Open 2021 MS Finals, 30fps, R vs R) | 100.0% / 69.9% | **90.66%** | **96.84% / 86.61% / 91.44%** | 95.60% | 71.2% (518/728) | `0.3129 → 0.2629` (**-16.0%**) |
| **Match #25** (Thailand Open 2021 WS QF, 30fps, L vs L) | 100.0% / 71.0% | **80.30%** | **93.94% / 71.85% / 81.43%** | 95.16% | 50.0% (231/462) | `0.7031 → 0.5819` (**-17.2%**) |
| **Match #10** (Sudirman Cup 2019 MS, 25fps, unseen venue) | *25fps* / 73.6% | — | *653 events / 72 rallies, 0 ReID ambig* | — | 56.8% (371/653) | *Valid IR + full reports* |

### Stage 3 Classification & Reliability Routing Highlights (Match #28 Blind E2E)
- **End-to-End Clean Audited Stroke Accuracy / Macro-F1**: **`85.12% / 79.90%`** at `74.45%` clean coverage (exceeding Oracle All `82.68% / 78.52%`).
- **Trajectory Dropout Stress Test**: Reliability routing to `PoseOnlyBiGRU` gains **`+10.5%` to `+20.7%` Macro-F1** under `50%–100%` shuttle dropout.

---

## 4. Audit & Engineering Reports

- [Project Proposal v3.1.1](Project_Proposal.md)
- [Phase 0 Feasibility Audit](docs/phase0_audit_report.md)
- [Phase 1 Single-Match Audit](docs/phase1_audit_report.md)
- [Phase 2 Classification & Reliability Routing Report](docs/phase2_audit_report.md)
- [Stage 2 Leakage-Free Ablation & Blind Regression Report](docs/stage2_refinement_report.md)
- [Phase 3 Delivery & Cross-Match Verification Report](docs/phase3_delivery_report.md)
- [Honest Failure Boundary Catalog (4 Real Breakdown Slices)](docs/failure_boundary_catalog.md)
- [Live Commentary & Viewer Architecture Memo](docs/live_commentary_and_viewer_design.md)
