"""Stage 0: Non-destructive broadcast shot segmentation, main-cam view gate, and replay filtering."""

from bti.stage0_shot_gate.gate import Stage0Config, evaluate_stage0_against_shuttleset, run_stage0_gate

__all__ = [
    "Stage0Config",
    "evaluate_stage0_against_shuttleset",
    "run_stage0_gate",
]
