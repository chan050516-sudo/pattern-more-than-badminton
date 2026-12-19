"""Stage 4 Report Exporter: CSV tables, JSON summaries, tactical_patterns.json & Matplotlib charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bti.schemas.tactical_ir import TacticalIRDocument
from bti.stage4_tactics.engine import (
    CANONICAL_ORDER,
    TacticalFilterConfig,
    analyze_tactical_ir,
)
from bti.stage4_tactics.patterns import extract_tactical_patterns


def _plot_action_distribution(summary: dict[str, Any], out_png: Path) -> None:
    dist_map = summary["action_distribution_by_player"]
    players = [k for k in ("P1", "P2") if k in dist_map] or ["ALL"]
    labels = list(CANONICAL_ORDER)
    x = np.arange(len(labels))
    width = 0.36 if len(players) == 2 else 0.55

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
    colors = ["#2563eb", "#ea580c"]
    for idx, pid in enumerate(players):
        p_info = summary["players"].get(pid, {})
        disp_name = f"{pid}: {p_info.get('name', pid)} (n={dist_map[pid]['n_events']})" if pid != "ALL" else f"ALL (n={dist_map[pid]['n_events']})"
        vals = [dist_map[pid]["ratios"][c] * 100.0 for c in labels]
        offset = (idx - 0.5 * (len(players) - 1)) * width
        bars = ax.bar(x + offset, vals, width=width, label=disp_name, color=colors[idx % len(colors)], alpha=0.9)
        for b, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

    fa = summary["filter_audit"]
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "/") for c in labels], fontsize=9.5)
    ax.set_ylabel("Share of Clean Audited Strokes (%)")
    ax.set_title(
        f"Canonical Shot Distribution ({summary['match_id']})\n"
        f"Clean Audited Coverage: {fa['clean_events']}/{fa['total_events']} ({fa['clean_coverage']*100:.1f}%)"
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(45.0, ax.get_ylim()[1] + 5.0))
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _plot_transition_heatmap(summary: dict[str, Any], out_png: Path) -> None:
    rows = [r for r in summary["transition_matrix_action"] if r["player_scope"] == "ALL"]
    n_cls = len(CANONICAL_ORDER)
    idx = {c: i for i, c in enumerate(CANONICAL_ORDER)}
    prob_mat = np.zeros((n_cls, n_cls), dtype=np.float64)
    cnt_mat = np.zeros((n_cls, n_cls), dtype=np.int32)
    sup_vec = np.zeros(n_cls, dtype=np.int32)
    for r in rows:
        i, j = idx[r["incoming_action"]], idx[r["return_action"]]
        prob_mat[i, j] = r["probability"]
        cnt_mat[i, j] = r["pair_count"]
        sup_vec[i] = r["condition_support"]

    fig, ax = plt.subplots(figsize=(9.2, 7.2), dpi=150)
    im = ax.imshow(prob_mat, cmap="YlGnBu", vmin=0.0, vmax=max(0.65, float(prob_mat.max())))
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels([c.replace("_", "/") for c in CANONICAL_ORDER], rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels([f"{c.replace('_', '/')} (n={sup_vec[i]})" for i, c in enumerate(CANONICAL_ORDER)], fontsize=9)
    ax.set_xlabel("Return Action (Stroke t)")
    ax.set_ylabel("Incoming Action (Stroke t-1, Support n)")
    ax.set_title(
        f"Conditional Tactical Transition Matrix P(Return | Incoming)\n"
        f"{summary['match_id']} | Valid Clean Pairs = {summary['n_valid_transition_pairs']}"
    )

    for i in range(n_cls):
        for j in range(n_cls):
            p = prob_mat[i, j]
            c = cnt_mat[i, j]
            if c > 0:
                txt_col = "white" if p > 0.40 else "#111827"
                ax.text(j, i, f"{p*100:.0f}%\n({c})", ha="center", va="center", color=txt_col, fontsize=7.5)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Conditional Probability")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _plot_spatial_metrics_by_action(summary: dict[str, Any], out_png: Path) -> None:
    by_act = summary["spatial_metrics_by_action"]
    acts = [c for c in CANONICAL_ORDER if by_act[c]["n_events"] >= 3]
    if not acts:
        acts = list(CANONICAL_ORDER)

    metrics = [
        ("opponent_displacement_m", "Opponent Displacement (m)", "#0284c7"),
        ("distance_to_geometric_center_m", "Dist to Geometric Center (m)", "#059669"),
        ("stroke_to_stroke_interval_sec", "Stroke-to-Stroke Interval (s)", "#d97706"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)
    x = np.arange(len(acts))
    for ax, (key, title, col) in zip(axes, metrics):
        means = [by_act[a][key]["mean"] or 0.0 for a in acts]
        ns = [by_act[a][key]["n"] for a in acts]
        bars = ax.bar(x, means, color=col, alpha=0.88)
        for b, m, nv in zip(bars, means, ns):
            if nv > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, m + 0.04 * max(1.0, max(means)), f"{m:.2f}\n(n={nv})", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("_", "/") for a in acts], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_ylim(0, max(1.0, max(means) * 1.25))

    fig.suptitle(f"Objective Spatial Three Metrics by Canonical Action ({summary['match_id']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def export_tactical_report(
    ir_doc: TacticalIRDocument,
    out_dir: str | Path,
    config: TacticalFilterConfig | None = None,
) -> dict[str, Any]:
    """Run Stage 4 analytics + deterministic pattern extraction and export CSV, JSON & PNG artifacts."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    summary = analyze_tactical_ir(ir_doc, config=config)
    patterns_doc = extract_tactical_patterns(ir_doc)

    # 1. JSON deliverables
    (odir / "tactical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (odir / "tactical_patterns.json").write_text(json.dumps(patterns_doc, indent=2), encoding="utf-8")

    # 2. CSV tables
    act_rows = []
    for scope, d in summary["action_distribution_by_player"].items():
        for act in CANONICAL_ORDER:
            act_rows.append(
                {
                    "player_scope": scope,
                    "canonical_action": act,
                    "count": d["counts"][act],
                    "ratio": d["ratios"][act],
                    "total_clean_events": d["n_events"],
                }
            )
    pd.DataFrame(act_rows).to_csv(odir / "action_distribution.csv", index=False)
    pd.DataFrame(summary["transition_matrix_action"]).to_csv(odir / "transition_matrix_action.csv", index=False)
    pd.DataFrame(summary["transition_matrix_conditional_depth"]).to_csv(
        odir / "transition_matrix_conditional_depth.csv", index=False
    )
    pd.DataFrame(summary["transition_matrix_conditional_9zone"]).to_csv(
        odir / "transition_matrix_conditional_9zone.csv", index=False
    )

    def _flatten_spatial(mapping: dict[str, dict[str, Any]], key_name: str) -> pd.DataFrame:
        rows = []
        for k, d in mapping.items():
            row: dict[str, Any] = {key_name: k, "n_events": d["n_events"]}
            for m in (
                "opponent_displacement_m",
                "distance_to_geometric_center_m",
                "stroke_to_stroke_interval_sec",
                "hitter_speed_at_hit_mps",
            ):
                row[f"{m}_n"] = d[m]["n"]
                row[f"{m}_mean"] = d[m]["mean"]
                row[f"{m}_median"] = d[m]["median"]
                row[f"{m}_p90"] = d[m]["p90"]
            row["shuttle_exited_top_rate"] = d["shuttle_exited_top_rate"]
            rows.append(row)
        return pd.DataFrame(rows)

    _flatten_spatial(summary["spatial_metrics_by_player"], "player_scope").to_csv(
        odir / "spatial_metrics_by_player.csv", index=False
    )
    _flatten_spatial(summary["spatial_metrics_by_action"], "canonical_action").to_csv(
        odir / "spatial_metrics_by_action.csv", index=False
    )
    pd.DataFrame(summary["rally_loads"]).to_csv(odir / "rally_load_summary.csv", index=False)

    # 3. Publication figures
    _plot_action_distribution(summary, odir / "action_distribution_by_player.png")
    _plot_transition_heatmap(summary, odir / "transition_matrix_heatmap.png")
    _plot_spatial_metrics_by_action(summary, odir / "spatial_metrics_by_action.png")

    return {
        "out_dir": str(odir),
        "filter_audit": summary["filter_audit"],
        "n_valid_transition_pairs": summary["n_valid_transition_pairs"],
        "patterns_summary": patterns_doc["summary"],
        "files": sorted(p.name for p in odir.iterdir() if p.is_file()),
    }
