"""Quick benchmark comparing TrackNetV3 FP16 sliding_step=4 vs Phase 0 FP32 step=1 on Rally 1."""

import time
from pathlib import Path

import pandas as pd
import torch

from bti.io.video_reader import build_frame_pts_index
from bti.stage1_perception.pipeline import _decode_segment_frames
from bti.stage1_perception.shuttle import build_three_state_trajectory
from bti.stage1_perception.tracknet_runner import TrackNetV3Runner

REPO = Path(__file__).resolve().parents[1]
VP = REPO / "data/raw/match28_axelsen_ng_thailand_open_2021_finals.mp4"
CSV = REPO / "third_party/CoachAI-Projects/ShuttleSet/set/Viktor_Axelsen_Ng_Ka_Long_Angus_YONEX_Thailand_Open_2021_Finals/set1.csv"


def main() -> int:
    _, pi = build_frame_pts_index(VP)
    fids, imgs = _decode_segment_frames(VP, pi, 11637, 12140)
    df = pd.read_csv(CSV)
    hits = [int(f) for f in df[df["rally"] == 1]["frame_num"]]

    tn = TrackNetV3Runner(REPO / "weights/tracknetv3/ckpts/TrackNet_best.pt", REPO / "third_party/TrackNetV3")
    for step in (4, 8):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        dets = tn.predict_frames(fids, imgs, batch_size=8, sliding_step=step, use_fp16=True)
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / (1024**2)
        traj = build_three_state_trajectory(dets, conf_threshold=0.40, max_interp_gap=4, protected_hit_frames=hits)
        act = [p for p in traj if min(hits) <= p.frame_idx <= max(hits)]
        byf = {p.frame_idx: p for p in traj}
        obs_r = sum(p.state == "OBSERVED" for p in act) / len(act)
        pm2 = sum(1 for h in hits if any(byf.get(h + d) and byf[h + d].state == "OBSERVED" for d in (-2, -1, 0, 1, 2)))
        print(
            f"FP16 step={step}: {len(fids)}f in {dt:.2f}s ({len(fids)/dt:.1f} FPS), "
            f"peak VRAM={vram:.1f} MB, obs={obs_r:.4f}, hit_pm2={pm2}/{len(hits)}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
