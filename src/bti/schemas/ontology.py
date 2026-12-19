"""Factorized stroke ontology and court zone definitions (v3.1).

Preserves explicit mapping from ShuttleSet raw 18 classes to 8 canonical tactical
classes (serve, clear, smash, drop, drive_push, lift, net, rush). `rush` stays in
the primary action head rather than being circularly rule-defined.
"""

from __future__ import annotations

from typing import Literal

CanonicalAction = Literal[
    "serve",
    "clear",
    "smash",
    "drop",
    "drive_push",
    "lift",
    "net",
    "rush",
    "UNKNOWN",
]

InterceptionZone = Literal[
    "front_left",
    "front_center",
    "front_right",
    "mid_left",
    "mid_center",
    "mid_right",
    "back_left",
    "back_center",
    "back_right",
    "UNKNOWN",
]

# Official ShuttleSet 18-class taxonomy (English and Chinese labels from CoachAI-Projects)
# mapped explicitly to the 8 canonical tactical super-classes in Proposal v3.1.
SHUTTLESET_TO_CANONICAL: dict[str, CanonicalAction] = {
    # Serve
    "short service": "serve",
    "long service": "serve",
    "发短球": "serve",
    "發短球": "serve",
    "发长球": "serve",
    "發長球": "serve",
    # Clear
    "clear": "clear",
    "长球": "clear",
    "長球": "clear",
    # Smash
    "smash": "smash",
    "wrist smash": "smash",
    "杀球": "smash",
    "殺球": "smash",
    "点扣": "smash",
    "點扣": "smash",
    # Drop
    "drop": "drop",
    "passive drop": "drop",
    "切球": "drop",
    "过渡切球": "drop",
    "過渡切球": "drop",
    "过度切球": "drop",
    "過度切球": "drop",
    # Drive / Push
    "drive": "drive_push",
    "driven flight": "drive_push",
    "back-court drive": "drive_push",
    "push": "drive_push",
    "defensive return drive": "drive_push",
    "平球": "drive_push",
    "小平球": "drive_push",
    "后场抽平球": "drive_push",
    "後場抽平球": "drive_push",
    "推球": "drive_push",
    "防守回抽": "drive_push",
    # Lift / Lob
    "lob": "lift",
    "defensive return lob": "lift",
    "挑球": "lift",
    "防守回挑": "lift",
    # Net
    "net shot": "net",
    "return net": "net",
    "cross-court net shot": "net",
    "放小球": "net",
    "挡小球": "net",
    "擋小球": "net",
    "勾球": "net",
    # Rush
    "rush": "rush",
    "扑球": "rush",
    "撲球": "rush",
    # Unknown / Other
    "unknown": "UNKNOWN",
    "未知球种": "UNKNOWN",
    "未知球種": "UNKNOWN",
}


def map_shuttleset_to_canonical(raw_label: str) -> CanonicalAction:
    """Map a raw ShuttleSet stroke label to one of the 8 canonical classes."""
    key = raw_label.strip().lower()
    if key in SHUTTLESET_TO_CANONICAL:
        return SHUTTLESET_TO_CANONICAL[key]
    return "UNKNOWN"
