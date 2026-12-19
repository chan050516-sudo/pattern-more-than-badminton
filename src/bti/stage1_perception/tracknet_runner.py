"""Standalone TrackNetV3 inference wrapper with continuous heatmap confidence extraction.

Loads official TrackNet_best.pt weights without pulling in extra Dash/parse dependencies,
runs temporal sliding-window ensemble on CUDA/CPU, and returns per-frame
`RawShuttleDetection(frame_idx, x, y, confidence)` ready for v3.1 three-state gating.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

from bti.stage1_perception.shuttle import RawShuttleDetection

TRACKNET_WIDTH = 512
TRACKNET_HEIGHT = 288


def _load_tracknet_class(repo_dir: Path):
    model_py = repo_dir / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"TrackNetV3 model.py not found at {model_py}")
    spec = importlib.util.spec_from_file_location("tracknetv3_model", model_py)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TrackNet


def _triangular_weights(seq_len: int) -> np.ndarray:
    """Symmetric center-peaked temporal ensemble weights matching TrackNetV3."""
    if seq_len % 2 == 0:
        half = np.arange(1, seq_len // 2 + 1, dtype=np.float32)
        w = np.concatenate([half, half[::-1]])
    else:
        half = np.arange(1, seq_len // 2 + 2, dtype=np.float32)
        w = np.concatenate([half, half[-2::-1]])
    return w / w.sum()


class TrackNetV3Runner:
    """Runs TrackNetV3 trajectory prediction module with raw confidence preservation."""

    def __init__(
        self,
        ckpt_path: str | Path,
        tracknet_repo_dir: str | Path = Path("third_party/TrackNetV3"),
        device: str | None = None,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        TrackNetCls = _load_tracknet_class(Path(tracknet_repo_dir))
        ckpt = torch.load(str(self.ckpt_path), map_location=self.device, weights_only=False)
        params = ckpt["param_dict"]
        self.seq_len: int = int(params["seq_len"])
        self.bg_mode: str = str(params["bg_mode"])

        if self.bg_mode == "concat":
            in_dim = (self.seq_len + 1) * 3
        elif self.bg_mode == "subtract":
            in_dim = self.seq_len
        elif self.bg_mode == "subtract_concat":
            in_dim = self.seq_len * 4
        else:
            in_dim = self.seq_len * 3

        self.model = TrackNetCls(in_dim=in_dim, out_dim=self.seq_len).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.inference_mode()
    def predict_frames(
        self,
        frame_indices: Sequence[int],
        frames_bgr: Sequence[np.ndarray],
        median_rgb_resized: np.ndarray | None = None,
        batch_size: int = 8,
        ensemble: bool = True,
        sliding_step: int | None = None,
        use_fp16: bool = True,
        min_extract_conf: float = 0.05,
    ) -> list[RawShuttleDetection]:
        """Run TrackNetV3 over a contiguous list of BGR frames.

        Args:
            frame_indices: Video frame index corresponding to each frame in `frames_bgr`.
            frames_bgr: Sequence of BGR uint8 frames (H, W, 3).
            median_rgb_resized: Optional precomputed median RGB image of shape (3, 288, 512) uint8/float32.
                                If None, computed from `frames_bgr`.
            batch_size: Mini-batch size (8 with FP16 fits comfortably inside RTX 2050 4GB VRAM).
            ensemble: If True and `sliding_step` is None, uses sliding_step=4 (2x temporal ensemble);
                      if False, uses sliding_step=seq_len (non-overlap).
            sliding_step: Explicit sliding stride (1..seq_len). Overrides `ensemble` when provided.
            use_fp16: Enable CUDA FP16 autocast for ~2-3x speedup and ~50% lower VRAM.
            min_extract_conf: Minimum heatmap peak below which (x, y) is left as None.
        """
        n = len(frames_bgr)
        if n == 0:
            return []

        orig_h, orig_w = frames_bgr[0].shape[:2]
        w_scale = orig_w / TRACKNET_WIDTH
        h_scale = orig_h / TRACKNET_HEIGHT

        # Resize all frames to RGB (N, 3, 288, 512) float32 in [0, 1]
        resized_rgb = np.empty((n, TRACKNET_HEIGHT, TRACKNET_WIDTH, 3), dtype=np.uint8)
        for i, bgr in enumerate(frames_bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized_rgb[i] = cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)

        if median_rgb_resized is None:
            # Sample up to 120 frames evenly for fast median background estimation
            sample_ids = np.linspace(0, n - 1, min(n, 120), dtype=int)
            med = np.median(resized_rgb[sample_ids], axis=0).astype(np.uint8)
            med_chw = np.moveaxis(med, -1, 0).astype(np.float32) / 255.0
        else:
            med_chw = median_rgb_resized.astype(np.float32)
            if med_chw.max() > 1.5:
                med_chw = med_chw / 255.0

        frames_chw = np.moveaxis(resized_rgb, -1, 1).astype(np.float32) / 255.0  # (N, 3, H, W)

        # Build sliding windows
        if sliding_step is not None:
            step = max(1, min(self.seq_len, int(sliding_step)))
        else:
            step = max(1, self.seq_len // 2) if ensemble else self.seq_len
        windows: list[list[int]] = []
        if n < self.seq_len:
            pad = list(range(n)) + [n - 1] * (self.seq_len - n)
            windows.append(pad)
        else:
            for start in range(0, n - self.seq_len + 1, step):
                windows.append(list(range(start, start + self.seq_len)))
            if windows[-1][-1] < n - 1:
                windows.append(list(range(n - self.seq_len, n)))

        hm_acc = np.zeros((n, TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.float32)
        wt_acc = np.zeros((n,), dtype=np.float32)
        pos_weights = _triangular_weights(self.seq_len) if step < self.seq_len else np.ones(self.seq_len, dtype=np.float32)
        amp_enabled = bool(use_fp16 and self.device.type == "cuda")

        for b_start in range(0, len(windows), batch_size):
            batch_wins = windows[b_start : b_start + batch_size]
            bsz = len(batch_wins)
            if self.bg_mode == "concat":
                x_np = np.empty((bsz, (self.seq_len + 1) * 3, TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.float32)
                for bi, win in enumerate(batch_wins):
                    x_np[bi, :3] = med_chw
                    x_np[bi, 3:] = frames_chw[win].reshape(self.seq_len * 3, TRACKNET_HEIGHT, TRACKNET_WIDTH)
            else:
                x_np = np.empty((bsz, self.seq_len * 3, TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.float32)
                for bi, win in enumerate(batch_wins):
                    x_np[bi] = frames_chw[win].reshape(self.seq_len * 3, TRACKNET_HEIGHT, TRACKNET_WIDTH)

            x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                y_t = self.model(x_t)
            y_np = y_t.float().detach().cpu().numpy()  # (B, L, H, W)

            for bi, win in enumerate(batch_wins):
                for li, f_local in enumerate(win):
                    w = float(pos_weights[li])
                    hm_acc[f_local] += w * y_np[bi, li]
                    wt_acc[f_local] += w

        detections: list[RawShuttleDetection] = []
        for i in range(n):
            hm = hm_acc[i] / max(1e-6, wt_acc[i])
            peak = float(hm.max())
            if peak < min_extract_conf:
                detections.append(RawShuttleDetection(int(frame_indices[i]), None, None, round(peak, 4)))
                continue

            # Weighted centroid within the local peak blob (>= 50% of peak, clipped to 7x7 around argmax)
            py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
            y0, y1 = max(0, py - 4), min(TRACKNET_HEIGHT, py + 5)
            x0, x1 = max(0, px - 4), min(TRACKNET_WIDTH, px + 5)
            patch = hm[y0:y1, x0:x1]
            mask = patch >= max(0.5 * peak, min_extract_conf)
            weights = np.where(mask, patch, 0.0)
            w_sum = float(weights.sum())
            if w_sum > 0:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                cx = float((xx * weights).sum() / w_sum) * w_scale
                cy = float((yy * weights).sum() / w_sum) * h_scale
            else:
                cx = float(px) * w_scale
                cy = float(py) * h_scale

            detections.append(
                RawShuttleDetection(
                    frame_idx=int(frame_indices[i]),
                    x=round(cx, 2),
                    y=round(cy, 2),
                    confidence=round(peak, 4),
                )
            )
        return detections
