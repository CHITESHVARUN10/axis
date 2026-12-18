"""Synthetic hands for tests: anatomically plausible 3-D world landmarks.

The palm faces the camera with fingers pointing up; each finger curls
toward the camera by a 0..1 amount. Image landmarks are a scaled
projection into a 1280×720 frame centred on ``center``.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from axis.gestures.features import HandFeatures, compute_features
from axis.landmarks import Hand

FRAME_W, FRAME_H = 1280, 720

MCP = {
    "index": (-0.024, -0.086, 0.0),
    "middle": (-0.004, -0.090, 0.0),
    "ring": (0.015, -0.085, 0.0),
    "pinky": (0.031, -0.075, 0.0),
}
SEGMENTS = {
    "index": (0.040, 0.025, 0.021),
    "middle": (0.045, 0.028, 0.023),
    "ring": (0.042, 0.027, 0.022),
    "pinky": (0.033, 0.020, 0.019),
}
JOINT_MAX = (80.0, 100.0, 70.0)  # MCP, PIP, DIP bend at full curl (degrees)
FINGER_IDX = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}

POSE_CURLS: Dict[str, Dict[str, float]] = {
    "open": dict(index=0.05, middle=0.05, ring=0.05, pinky=0.05),
    "relaxed": dict(index=0.25, middle=0.3, ring=0.3, pinky=0.3),
    "fist": dict(index=1.0, middle=1.0, ring=1.0, pinky=1.0),
    "v": dict(index=0.03, middle=0.03, ring=1.0, pinky=1.0),
    "three": dict(index=0.03, middle=0.03, ring=0.03, pinky=1.0),
    "point": dict(index=0.03, middle=1.0, ring=1.0, pinky=1.0),
    "pinch": dict(index=0.42, middle=0.15, ring=0.15, pinky=0.15),
    "pinch_middle": dict(index=0.05, middle=0.42, ring=0.2, pinky=0.2),
}


def _finger(name: str, curl: float) -> np.ndarray:
    base = np.array(MCP[name])
    pts = [base]
    theta = 0.0
    for seg, jmax in zip(SEGMENTS[name], JOINT_MAX):
        theta += math.radians(jmax * curl)
        d = np.array([0.0, -math.cos(theta), -math.sin(theta)])
        pts.append(pts[-1] + d * seg)
    return np.array(pts)  # MCP, PIP, DIP, TIP


def world_landmarks(pose: str = "open", thumb_to: Optional[str] = None, gap: float = 0.012,
                    curls: Optional[Dict[str, float]] = None) -> np.ndarray:
    w = np.zeros((21, 3))
    c = dict(POSE_CURLS[pose])
    if curls:
        c.update(curls)
    for name, idx in FINGER_IDX.items():
        w[idx: idx + 4] = _finger(name, c[name])
    cmc = np.array([-0.025, -0.022, -0.008])
    if pose == "fist":
        tip = w[8] + np.array([-0.012, 0.004, -0.008])  # wrapped over the curled index
    elif thumb_to or pose in ("pinch", "pinch_middle"):
        target = thumb_to or ("index" if pose == "pinch" else "middle")
        tip = w[FINGER_IDX[target] + 3] + np.array([-gap, 0.0, 0.0])
    else:
        tip = np.array([-0.085, -0.060, -0.010])  # thumb out to the side
    w[1] = cmc
    w[2] = cmc + (tip - cmc) * 0.40 + np.array([-0.008, 0.0, -0.004])
    w[3] = cmc + (tip - cmc) * 0.72 + np.array([-0.004, 0.0, -0.002])
    w[4] = tip
    return w


def make_hand(pose: str = "open", center: Tuple[float, float] = (0.5, 0.4), scale: float = 1.0,
              upright: bool = True, **kw) -> Hand:
    w = world_landmarks(pose, **kw)
    k = 1.9 * scale  # 0.09 m palm ≈ 123 px tall in a 720-px frame
    img = np.zeros((21, 3))
    sign = 1.0 if upright else -1.0
    palm_c = w[[0, 5, 9, 13, 17]].mean(axis=0)
    img[:, 0] = center[0] + (w[:, 0] - palm_c[0]) * k * FRAME_H / FRAME_W
    img[:, 1] = center[1] + sign * (w[:, 1] - palm_c[1]) * k
    img[:, 2] = w[:, 2]
    return Hand(image=img, world=w, handedness="Right", score=0.98, frame_w=FRAME_W, frame_h=FRAME_H)


def features(pose: str = "open", center: Tuple[float, float] = (0.5, 0.4), **kw) -> HandFeatures:
    return compute_features(make_hand(pose, center, **kw))
