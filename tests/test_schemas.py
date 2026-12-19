"""Unit tests for v3.1 Pydantic data contracts (segments.json & match_tactical_ir.json)."""

import pytest
from pydantic import ValidationError

from bti.schemas import (
    SegmentsManifest,
    ShotSegment,
    TacticalIRDocument,
    map_shuttleset_to_canonical,
)


def _example_ir_payload() -> dict:
    """Exact payload structure from Project_Proposal.md Section 4.2."""
    return {
        "pipeline_metadata": {
            "schema_version": "3.1",
            "match_id": "bwf_2023_example_ms",
            "time_base": "1/90000",
            "court_dimensions_m": [5.18, 13.40],
            "models": {
                "pose": "yolov8m-pose",
                "shuttle": "tracknetv3_calibrated_v1",
                "stroke_classifier": "dual_bigru_v1",
            },
            "homography_calibration_version": "game1_manual_4pt_v1",
        },
        "events": [
            {
                "rally_id": 12,
                "rally_status": "COMPLETE",
                "stroke_index": 5,
                "timing": {
                    "hit_frame": 1482,
                    "pts": 4449000,
                    "timestamp_sec": 49.433,
                    "input_frame_range": [1467, 1497],
                },
                "observed": {
                    "hitter_candidate": "player_bottom",
                    "hitter_court_anchor_m": [1.45, 11.20],
                    "opponent_court_anchor_m": [3.05, 3.80],
                    "anchor_uncertainty_flag": False,
                    "shuttle_state_at_hit": "OBSERVED",
                    "shuttle_observed_ratio_window": 0.84,
                    "pose_confidence_mean": 0.91,
                    "observed_2d_motion_px_per_frame": 18.4,
                    "estimated_interception_zone": "front_right",
                },
                "inferred": {
                    "canonical_action": "drop",
                    "raw_18_class_top1": "drop",
                    "action_confidence": 0.87,
                    "inference_status": "ACCEPTED",
                    "modality_route": "dual_stream",
                    "execution": {
                        "is_backhand": False,
                        "is_aroundhead": True,
                    },
                },
                "analytics": {
                    "opponent_displacement_m": 4.12,
                    "distance_to_geometric_center_m": 1.35,
                    "stroke_to_stroke_interval_sec": 0.82,
                },
                "audit": {
                    "rule_conflict_flags": [],
                    "requires_human_review": False,
                },
            }
        ],
    }


def test_proposal_example_ir_validates() -> None:
    doc = TacticalIRDocument.model_validate(_example_ir_payload())
    assert doc.pipeline_metadata.schema_version == "3.1"
    assert len(doc.events) == 1
    assert doc.events[0].observed.shuttle_state_at_hit == "OBSERVED"


def test_abstain_and_unknown_fields_validate() -> None:
    payload = _example_ir_payload()
    ev = payload["events"][0]
    ev["observed"]["hitter_court_anchor_m"] = "UNKNOWN"
    ev["observed"]["anchor_uncertainty_flag"] = True
    ev["observed"]["shuttle_state_at_hit"] = "UNKNOWN"
    ev["observed"]["observed_2d_motion_px_per_frame"] = "UNKNOWN"
    ev["inferred"]["canonical_action"] = "UNKNOWN"
    ev["inferred"]["raw_18_class_top1"] = "UNKNOWN"
    ev["inferred"]["action_confidence"] = None
    ev["inferred"]["inference_status"] = "ABSTAIN"
    ev["inferred"]["modality_route"] = "abstained"
    ev["inferred"]["execution"]["is_backhand"] = "UNKNOWN"
    ev["inferred"]["execution"]["is_aroundhead"] = "UNKNOWN"
    ev["analytics"]["opponent_displacement_m"] = "UNKNOWN"
    ev["audit"]["rule_conflict_flags"] = ["SHUTTLE_UNKNOWN_AT_HIT"]
    ev["audit"]["requires_human_review"] = True

    doc = TacticalIRDocument.model_validate(payload)
    assert doc.events[0].inferred.inference_status == "ABSTAIN"


def test_rejects_doubles_court_dimensions() -> None:
    payload = _example_ir_payload()
    payload["pipeline_metadata"]["court_dimensions_m"] = [6.10, 13.40]
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload)


def test_rejects_pixel_coordinates_in_meter_anchor() -> None:
    payload = _example_ir_payload()
    payload["events"][0]["observed"]["hitter_court_anchor_m"] = [640.0, 520.0]
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload)


def test_rejects_conflict_without_human_review() -> None:
    payload = _example_ir_payload()
    payload["events"][0]["audit"]["rule_conflict_flags"] = ["CONSECUTIVE_SAME_HITTER"]
    payload["events"][0]["audit"]["requires_human_review"] = False
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload)


def test_rejects_abstain_with_concrete_action() -> None:
    payload = _example_ir_payload()
    payload["events"][0]["inferred"]["inference_status"] = "ABSTAIN"
    payload["events"][0]["inferred"]["modality_route"] = "abstained"
    payload["events"][0]["inferred"]["canonical_action"] = "smash"
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload)


def test_segments_schema_rules() -> None:
    seg = ShotSegment(
        shot_id=42,
        start_frame=18240,
        end_frame=18890,
        start_pts=608.608,
        end_pts=630.296,
        view_label="LIVE_MAIN_CAM",
        is_replay=False,
        is_in_play=True,
        keep_for_pipeline=True,
        flags=[],
    )
    manifest = SegmentsManifest(
        match_id="bwf_2023_example_ms",
        source_video="data/raw/example.mp4",
        time_base="1/90000",
        fps=30.0,
        total_frames=100000,
        segments=[seg],
    )
    assert manifest.segments[0].shot_id == 42

    with pytest.raises(ValidationError):
        ShotSegment(
            shot_id=43,
            start_frame=100,
            end_frame=200,
            start_pts=3.3,
            end_pts=6.6,
            view_label="LIVE_MAIN_CAM",
            is_replay=True,
            is_in_play=False,
            keep_for_pipeline=True,
            flags=["STINGER_DETECTED"],
        )


def test_ontology_mapping() -> None:
    assert map_shuttleset_to_canonical("rush") == "rush"
    assert map_shuttleset_to_canonical("扑球") == "rush"
    assert map_shuttleset_to_canonical("Wrist Smash") == "smash"
    assert map_shuttleset_to_canonical("Defensive Return Lob") == "lift"
    assert map_shuttleset_to_canonical("Short Service") == "serve"
    assert map_shuttleset_to_canonical("過度切球") == "drop"
    assert map_shuttleset_to_canonical("not_a_real_shot") == "UNKNOWN"


def test_v311_enriched_payload_validates() -> None:
    payload = _example_ir_payload()
    payload["pipeline_metadata"]["schema_version"] = "3.1.1"
    payload["pipeline_metadata"]["players"] = {
        "P1": {"name": "Viktor Axelsen", "handedness": "R"},
        "P2": {"name": "Ng Ka Long Angus", "handedness": "R"},
    }
    ev = payload["events"][0]
    ev["rally_context"] = {
        "game_number": 1,
        "is_rally_ending_stroke": False,
        "score_before": None,
        "score_after": None,
        "rally_winner": None,
    }
    ev["observed"]["hitter_player_id"] = "P1"
    ev["observed"]["contact_height_rel"] = "above_shoulder"
    ev["observed"]["shuttle_2d_launch_angle_deg"] = -28.5
    ev["observed"]["shuttle_exited_top_frame"] = False
    ev["inferred"]["action_probs"] = {
        "serve": 0.0,
        "clear": 0.02,
        "smash": 0.08,
        "drop": 0.87,
        "drive_push": 0.01,
        "lift": 0.01,
        "net": 0.01,
        "rush": 0.0,
    }
    ev["inferred"]["prediction_entropy"] = 0.51
    ev["inferred"]["top1_top2_margin"] = 0.79
    ev["analytics"]["shot_direction"] = "cross_court"
    ev["analytics"]["hitter_speed_at_hit_mps"] = 0.65
    ev["analytics"]["opponent_vel_pre_hit_mps"] = [0.40, -0.25]
    ev["analytics"]["opponent_vel_post_hit_mps"] = [1.85, 1.10]

    doc = TacticalIRDocument.model_validate(payload)
    assert doc.pipeline_metadata.schema_version == "3.1.1"
    assert doc.pipeline_metadata.players["P1"].handedness == "R"
    assert doc.events[0].observed.hitter_player_id == "P1"
    assert doc.events[0].analytics.shot_direction == "cross_court"
    assert doc.events[0].inferred.top1_top2_margin == 0.79


def test_v311_rejects_invalid_launch_angle_and_bad_probs() -> None:
    payload = _example_ir_payload()
    payload["events"][0]["observed"]["shuttle_2d_launch_angle_deg"] = 120.0
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload)

    payload2 = _example_ir_payload()
    payload2["events"][0]["inferred"]["action_probs"] = {"drop": 0.5, "smash": 0.1}
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload2)

    payload3 = _example_ir_payload()
    payload3["events"][0]["analytics"]["hitter_speed_at_hit_mps"] = -0.5
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload3)

    payload4 = _example_ir_payload()
    payload4["events"][0]["rally_context"] = {"game_number": 1, "score_before": (-1, 0)}
    with pytest.raises(ValidationError):
        TacticalIRDocument.model_validate(payload4)


def test_stage2_config_and_code_revision_serialize_roundtrip() -> None:
    payload = _example_ir_payload()
    payload["pipeline_metadata"]["stage2_config"] = {
        "shuttle_conf_thresh": 0.40,
        "max_interp_gap": 4,
        "hit_score_thresh": 0.48,
        "min_hit_gap_frames": 9,
    }
    payload["pipeline_metadata"]["code_revision"] = "56f1eda6"
    doc = TacticalIRDocument.model_validate(payload)
    assert doc.pipeline_metadata.stage2_config is not None
    assert doc.pipeline_metadata.stage2_config["hit_score_thresh"] == 0.48
    assert doc.pipeline_metadata.code_revision == "56f1eda6"

    # Backward compatibility: omitting stage2_config/code_revision still validates
    legacy_doc = TacticalIRDocument.model_validate(_example_ir_payload())
    assert legacy_doc.pipeline_metadata.stage2_config is None
    assert legacy_doc.pipeline_metadata.code_revision is None


