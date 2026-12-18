"""Per-frame hand features, computed once and shared by every consumer.

Pose features come from MediaPipe's 3-D *world* landmarks and are divided by
the palm length (wrist → middle knuckle), so they do not change with camera
distance, resolution, or tilt. Reference values measured on real MediaPipe
output (palm-normalized fingertip distance from the palm centre):

    finger   curled (fist / V)   extended (open hand)
    index    0.42 – 0.54         1.11 – 1.17
    middle   0.22 – 0.30         1.18 – 1.41
    ring     0.22 – 0.47         1.09 – 1.19
    pinky    0.36 – 0.42         0.88 – 1.00

The thumb tip touches the index tip at ~0.18 in a *fist* as well as in a
pinch, so a pinch also requires the two fingertips to be out in front of
the palm (``pinch_reach``). In a fist they are tucked in (sum ≈ 0.9); in a
real pinch they are not (≥ 1.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from axis.landmarks import Hand

PALM_IDX = [0, 5, 9, 13, 17]
TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
FINGERS = ("index", "middle", "ring", "pinky")

# Per-finger fingertip reach mapped to an extension score in [0, 1].
EXT_LO = np.array([0.45, 0.30, 0.30, 0.38])
EXT_HI = np.array([1.10, 1.20, 1.10, 0.92])


@dataclass
class HandFeatures:
    hand: Hand
    palm_xy: tuple          # palm centre, normalized image coords (mirrored frame)
    palm_px: float          # palm length in image pixels (for travel & size gates)
    palm_center_px: np.ndarray
    reach: np.ndarray       # (5,) tip→palm-centre / palm, thumb..pinky (3-D)
    extension: np.ndarray   # (4,) 0 = curled … 1 = straight, index..pinky
    pinch_index: float      # thumb–index tip distance / palm (3-D)
    pinch_middle: float     # thumb–middle tip distance / palm (3-D)
    upright: float          # 1 = fingers point straight up in the image, -1 = down

    @property
    def index_reach_sum(self) -> float:
        return float(self.reach[0] + self.reach[1])

    @property
    def middle_reach_sum(self) -> float:
        return float(self.reach[0] + self.reach[2])


def compute_features(hand: Hand) -> HandFeatures:
    w = hand.world
    palm3 = float(np.linalg.norm(w[0] - w[9])) or 1e-6
    center3 = w[PALM_IDX].mean(axis=0)
    reach = np.linalg.norm(w[TIPS] - center3, axis=1) / palm3
    extension = np.clip((reach[1:] - EXT_LO) / (EXT_HI - EXT_LO), 0.0, 1.0)
    pinch_index = float(np.linalg.norm(w[4] - w[8])) / palm3
    pinch_middle = float(np.linalg.norm(w[4] - w[12])) / palm3

    fw = float(hand.frame_w or 1)
    fh = float(hand.frame_h or 1)
    px = hand.image[:, :2] * np.array([fw, fh])
    palm_vec = px[0] - px[9]  # middle knuckle → wrist
    palm_px = float(np.linalg.norm(palm_vec)) or 1e-6
    upright = float(palm_vec[1] / palm_px)  # image y grows downward
    center_px = px[PALM_IDX].mean(axis=0)
    center_norm = hand.image[PALM_IDX, :2].mean(axis=0)
    return HandFeatures(
        hand=hand,
        palm_xy=(float(center_norm[0]), float(center_norm[1])),
        palm_px=palm_px,
        palm_center_px=center_px,
        reach=reach,
        extension=extension,
        pinch_index=pinch_index,
        pinch_middle=pinch_middle,
        upright=upright,
    )


__all__ = ["EXT_HI", "EXT_LO", "FINGERS", "HandFeatures", "compute_features"]
