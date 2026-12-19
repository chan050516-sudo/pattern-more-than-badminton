"""Progressive neural architectures for Stage 3 factorized stroke classification.

Follows exact Proposal v3.1 ablation ladder:
  1. PoseOnlyBiGRU
  2. TrajOnlyBiGRU
  3. DualStreamBiGRU (reliability-aware gated late fusion)
  4. LightweightDualTransformer (2-layer Pre-LN Transformer; adopted only if proven > BiGRU)

All models output factorized multi-task predictions:
  - `logits_8`          : 8 canonical tactical super-classes (serve, clear, smash, drop, drive_push, lift, net, rush)
  - `logits_18`         : raw ShuttleSet 18-class taxonomy (for dual reporting in Oracle mode)
  - `logit_backhand`    : native ShuttleSet `is_backhand`
  - `logit_aroundhead`  : native ShuttleSet `is_aroundhead`
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from bti.stage3_classifier.features import NUM_CANONICAL, NUM_RAW18, POSE_DIM, TRAJ_DIM, WINDOW_LEN


class AttentionPool1D(nn.Module):
    """Learnable temporal attention pooling focusing on impact moment & follow-through."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        weights = torch.softmax(self.proj(x), dim=1)  # (B, T, 1)
        return torch.sum(x * weights, dim=1)


class MultiTaskHead(nn.Module):
    def __init__(self, in_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head_8 = nn.Linear(128, NUM_CANONICAL)
        self.head_18 = nn.Linear(128, NUM_RAW18)
        self.head_bh = nn.Linear(128, 1)
        self.head_ah = nn.Linear(128, 1)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.shared(h)
        return {
            "logits_8": self.head_8(z),
            "logits_18": self.head_18(z),
            "logit_backhand": self.head_bh(z).squeeze(-1),
            "logit_aroundhead": self.head_ah(z).squeeze(-1),
        }


class PoseOnlyBiGRU(nn.Module):
    def __init__(self, pose_dim: int = POSE_DIM, hidden: int = 96, dropout: float = 0.3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(pose_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.pool = AttentionPool1D(hidden * 2)
        self.head = MultiTaskHead(hidden * 2, dropout=dropout)

    def forward(self, x_pose: torch.Tensor, x_traj: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        h, _ = self.gru(self.in_proj(x_pose))
        return self.head(self.pool(h))


class TrajOnlyBiGRU(nn.Module):
    def __init__(self, traj_dim: int = TRAJ_DIM, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(traj_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.pool = AttentionPool1D(hidden * 2)
        self.head = MultiTaskHead(hidden * 2, dropout=dropout)

    def forward(self, x_pose: torch.Tensor | None, x_traj: torch.Tensor) -> dict[str, torch.Tensor]:
        h, _ = self.gru(self.in_proj(x_traj))
        return self.head(self.pool(h))


class DualStreamBiGRU(nn.Module):
    """Dual-stream Pose + Trajectory BiGRU with reliability-aware gated fusion."""

    def __init__(
        self,
        pose_dim: int = POSE_DIM,
        traj_dim: int = TRAJ_DIM,
        pose_hidden: int = 96,
        traj_hidden: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pose_in = nn.Sequential(nn.Linear(pose_dim, pose_hidden), nn.LayerNorm(pose_hidden), nn.GELU())
        self.pose_gru = nn.GRU(
            pose_hidden, pose_hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.pose_pool = AttentionPool1D(pose_hidden * 2)

        self.traj_in = nn.Sequential(nn.Linear(traj_dim, traj_hidden), nn.LayerNorm(traj_hidden), nn.GELU())
        self.traj_gru = nn.GRU(
            traj_hidden, traj_hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.traj_pool = AttentionPool1D(traj_hidden * 2)

        # Modality gate conditioned on trajectory observed ratio & pose conf summary
        self.traj_gate = nn.Sequential(
            nn.Linear(pose_hidden * 2 + traj_hidden * 2 + 2, 32),
            nn.GELU(),
            nn.Linear(32, traj_hidden * 2),
            nn.Sigmoid(),
        )
        self.head = MultiTaskHead(pose_hidden * 2 + traj_hidden * 2, dropout=dropout)

    def forward(self, x_pose: torch.Tensor, x_traj: torch.Tensor) -> dict[str, torch.Tensor]:
        hp, _ = self.pose_gru(self.pose_in(x_pose))
        ht, _ = self.traj_gru(self.traj_in(x_traj))
        vp = self.pose_pool(hp)
        vt = self.traj_pool(ht)

        # Quality summary directly from inputs: obs_mask mean (col 9) & pose conf mean (cols 24:36)
        obs_ratio = x_traj[:, :, 9].mean(dim=1, keepdim=True)
        pose_conf = x_pose[:, :, 24:36].mean(dim=(1, 2)).unsqueeze(-1)
        gate = self.traj_gate(torch.cat([vp, vt, obs_ratio, pose_conf], dim=-1))
        fused = torch.cat([vp, vt * gate], dim=-1)
        return self.head(fused)


class LightweightDualTransformer(nn.Module):
    """Compact 2-layer Pre-LN Transformer Encoder over concatenated pose + trajectory tokens."""

    def __init__(
        self,
        pose_dim: int = POSE_DIM,
        traj_dim: int = TRAJ_DIM,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
        max_len: int = WINDOW_LEN,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(pose_dim + traj_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        pe = torch.zeros(1, max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pool = AttentionPool1D(d_model)
        self.head = MultiTaskHead(d_model, dropout=dropout)

    def forward(self, x_pose: torch.Tensor, x_traj: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([x_pose, x_traj], dim=-1)
        z = self.in_proj(x) + self.pe[:, : x.size(1), :]
        h = self.encoder(z)
        return self.head(self.pool(h))


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Class-weighted Focal Loss for imbalanced badminton stroke classes (e.g., rush/clear)."""
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()
