"""Stage 3 runtime inference engine (loads trained Dual-Stream + Pose-Only checkpoints & ReliabilityRouter)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bti.schemas.tactical_ir import ExecutionAttributes, InferredSemantics, TacticalIRDocument
from bti.stage1_perception.shuttle import RawShuttleDetection, build_three_state_trajectory
from bti.stage3_classifier.features import WINDOW_RADIUS, extract_stroke_window_features
from bti.stage3_classifier.models import DualStreamBiGRU, LightweightDualTransformer, PoseOnlyBiGRU
from bti.stage3_classifier.router import ReliabilityRouter, RouterConfig


def _build_model_from_name(name: str) -> torch.nn.Module:
    if name == "DualStreamBiGRU":
        return DualStreamBiGRU()
    if name == "LightweightTransformer":
        return LightweightDualTransformer()
    if name == "PoseOnlyBiGRU":
        return PoseOnlyBiGRU()
    raise ValueError(f"Unknown Stage 3 model name: {name}")


@torch.inference_mode()
def classify_tactical_ir_with_stage3(
    ir_doc: TacticalIRDocument,
    stage1_cache_dir: str | Path,
    stage3_weights_dir: str | Path,
    device: str | None = None,
) -> tuple[TacticalIRDocument, dict]:
    """Populate `inferred` fields of a Stage-2 TacticalIRDocument using trained Stage 3 + Reliability Router."""
    if not ir_doc.events:
        return ir_doc, {"events": 0, "route_counts": {}}

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wdir = Path(stage3_weights_dir)
    dual_ckpt = torch.load(wdir / "dual_stream_best.pt", map_location=dev, weights_only=False)
    pose_ckpt = torch.load(wdir / "pose_only_best.pt", map_location=dev, weights_only=False)
    router_cfg = RouterConfig(**json.loads((wdir / "router_config.json").read_text(encoding="utf-8")))
    router = ReliabilityRouter(router_cfg)

    dual_model = _build_model_from_name(str(dual_ckpt["model_name"])).to(dev)
    dual_model.load_state_dict(dual_ckpt["state_dict"])
    dual_model.eval()

    pose_model = PoseOnlyBiGRU().to(dev)
    pose_model.load_state_dict(pose_ckpt["state_dict"])
    pose_model.eval()

    cdir = Path(stage1_cache_dir)
    s1_idx = json.loads((cdir / "stage1_index.json").read_text(encoding="utf-8"))
    s2_cfg = ir_doc.pipeline_metadata.stage2_config or {}
    sh_conf_thresh = float(s2_cfg.get("shuttle_conf_thresh", 0.40))
    sh_max_px = float(s2_cfg.get("max_px_per_frame", 110.0))
    sh_max_gap = int(s2_cfg.get("max_interp_gap", 4))
    sh_reject_2f = bool(s2_cfg.get("reject_two_frame_glitches", False))
    seg_data = []
    f_to_seg: dict[int, tuple[int, int]] = {}
    for si, sm in enumerate(s1_idx["segments"]):
        npz = np.load(cdir / sm["npz_file"])
        fids = npz["frame_ids"]
        ev_hits = [e.timing.hit_frame for e in ir_doc.events if int(fids[0]) <= e.timing.hit_frame <= int(fids[-1])]
        raw_dets = [
            RawShuttleDetection(
                int(fids[i]),
                None if np.isnan(npz["shuttle_x"][i]) else float(npz["shuttle_x"][i]),
                None if np.isnan(npz["shuttle_y"][i]) else float(npz["shuttle_y"][i]),
                float(npz["shuttle_conf"][i]),
            )
            for i in range(len(fids))
        ]
        traj = build_three_state_trajectory(
            raw_dets,
            conf_threshold=sh_conf_thresh,
            max_px_per_frame=sh_max_px,
            max_interp_gap=sh_max_gap,
            protected_hit_frames=ev_hits,
            hit_window_radius=3,
            reject_two_frame_glitches=sh_reject_2f,
        )
        sh_xy = np.array(
            [[p.x, p.y] if (p.state == "OBSERVED" and p.x is not None) else [np.nan, np.nan] for p in traj],
            dtype=np.float32,
        )
        sh_obs = np.array([p.state == "OBSERVED" for p in traj], dtype=bool)
        seg_data.append((npz, sh_xy, sh_obs))
        for li, f in enumerate(fids):
            f_to_seg[int(f)] = (si, li)

    x_poses, x_trajs, obs_rs, pose_cs = [], [], [], []
    for ev in ir_doc.events:
        si, li = f_to_seg[ev.timing.hit_frame]
        npz, sh_xy, sh_obs = seg_data[si]
        is_bot = ev.observed.hitter_candidate == "player_bottom"
        n_s = len(npz["frame_ids"])
        idxs = np.clip(np.arange(li - WINDOW_RADIUS, li + WINDOW_RADIUS + 1), 0, n_s - 1)
        h_k = (npz["bot_kpts"] if is_bot else npz["top_kpts"])[idxs]
        h_a = (npz["bot_anchor_m"] if is_bot else npz["top_anchor_m"])[idxs]
        o_a = (npz["top_anchor_m"] if is_bot else npz["bot_anchor_m"])[idxs]
        xp, xt, _, qual = extract_stroke_window_features(h_k, h_a, o_a, sh_xy[idxs], sh_obs[idxs], is_bot)
        x_poses.append(xp)
        x_trajs.append(xt)
        obs_rs.append(qual["shuttle_obs_ratio"])
        pose_cs.append(qual["pose_conf_mean"])

    xp_t = torch.from_numpy(np.stack(x_poses, axis=0)).to(dev)
    xt_t = torch.from_numpy(np.stack(x_trajs, axis=0)).to(dev)
    d_out = dual_model(xp_t, xt_t)
    p_out = pose_model(xp_t, xt_t)

    d_l8 = d_out["logits_8"].cpu().numpy()
    d_l18 = d_out["logits_18"].cpu().numpy()
    p_l8 = p_out["logits_8"].cpu().numpy()
    p_l18 = p_out["logits_18"].cpu().numpy()
    p_bh = torch.sigmoid(d_out["logit_backhand"]).cpu().numpy()
    p_ah = torch.sigmoid(d_out["logit_aroundhead"]).cpu().numpy()

    new_events = []
    for i, ev in enumerate(ir_doc.events):
        dec = router.route_one(
            d_l8[i], p_l8[i], d_l18[i], p_l18[i],
            float(p_bh[i]), float(p_ah[i]),
            float(obs_rs[i]), float(pose_cs[i]),
        )
        new_events.append(
            ev.model_copy(
                update={
                    "inferred": InferredSemantics(
                        canonical_action=dec.canonical_action,  # type: ignore[arg-type]
                        raw_18_class_top1=dec.raw_18_class_top1,
                        action_confidence=dec.action_confidence,
                        action_probs=dec.action_probs,
                        prediction_entropy=dec.prediction_entropy,
                        top1_top2_margin=dec.top1_top2_margin,
                        inference_status=dec.inference_status,
                        modality_route=dec.modality_route,
                        execution=ExecutionAttributes(
                            is_backhand=dec.is_backhand,
                            is_aroundhead=dec.is_aroundhead,
                        ),
                    )
                }
            )
        )

    new_meta = ir_doc.pipeline_metadata.model_copy(
        update={
            "models": ir_doc.pipeline_metadata.models.model_copy(
                update={"stroke_classifier": f"{dual_ckpt['model_name']}_reliability_router_v1"}
            )
        }
    )
    out_doc = TacticalIRDocument(pipeline_metadata=new_meta, events=new_events)
    route_counts = {
        r: sum(1 for e in new_events if e.inferred.modality_route == r)
        for r in ("dual_stream", "pose_only", "abstained")
    }
    return out_doc, {"events": len(new_events), "route_counts": route_counts}
