"""Static hand-pose classification with hysteresis and debounce.

Poses (priority order, highest first):

    fist          all four fingers curled, index tucked into the palm
    pinch         thumb tip on index tip                       (left button)
    pinch_middle  thumb tip on middle tip, index clearly apart (right click)
    scroll        index + middle extended, ring + pinky down ("V"; a
                  half-curled ring finger is fine)
    three         index + middle + ring extended, pinky curled (swipe)
    open          anything else: the pointer-moving hand

Each finger keeps its own extended/curled state with a dead band between
``curl`` and ``extend`` so a finger hovering near one threshold cannot flip
the pose every frame. A new pose must persist ``frames`` frames (pinches
use the shorter ``pinch.frames``) before it is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from axis.gestures.features import HandFeatures
from axis.settings import PinchSettings, PoseSettings

NONE = "none"
OPEN = "open"
PINCH = "pinch"
PINCH_MIDDLE = "pinch_middle"
SCROLL = "scroll"
THREE = "three"
FIST = "fist"

PINCH_POSES = (PINCH, PINCH_MIDDLE)
ALL_POSES = (NONE, OPEN, PINCH, PINCH_MIDDLE, SCROLL, THREE, FIST)


@dataclass
class PoseReading:
    pose: str = NONE                 # debounced pose
    raw: str = NONE                  # this frame's undebounced pose
    fingers: List[bool] = field(default_factory=lambda: [False] * 4)  # index..pinky extended
    changed: bool = False            # pose changed this frame


class PoseClassifier:
    def __init__(self, pose: Optional[PoseSettings] = None, pinch: Optional[PinchSettings] = None):
        self.cfg = pose or PoseSettings()
        self.pinch = pinch or PinchSettings()
        self.reset()

    def reset(self) -> None:
        self.pose = NONE
        self._missing = 0
        self._fingers = [False] * 4
        self._candidate = NONE
        self._count = 0

    # --- raw classification ----------------------------------------------

    def _update_fingers(self, f: HandFeatures) -> List[bool]:
        for i, e in enumerate(f.extension):
            if e >= self.cfg.extend:
                self._fingers[i] = True
            elif e <= self.cfg.curl:
                self._fingers[i] = False
        return list(self._fingers)

    def classify_raw(self, f: HandFeatures) -> str:
        p = self.pinch
        fingers = self._update_fingers(f)
        index, middle, ring, pinky = fingers

        if all(e <= self.cfg.curl for e in f.extension) and f.reach[1] <= self.cfg.fist_index_reach:
            return FIST

        # Hysteresis: an active pinch stays until the wider release gap.
        in_pinch = self.pose == PINCH
        in_right = self.pose == PINCH_MIDDLE
        reach_slack = 0.12
        thr_i = p.release if in_pinch else p.enter
        reach_i = p.min_reach - (reach_slack if in_pinch else 0.0)
        if f.pinch_index < thr_i and f.index_reach_sum >= reach_i:
            return PINCH

        thr_m = p.release if in_right else p.enter
        reach_m = p.min_reach - (reach_slack if in_right else 0.0)
        if (
            f.pinch_middle < thr_m
            and f.middle_reach_sum >= reach_m
            and f.pinch_index > f.pinch_middle + p.middle_margin
        ):
            return PINCH_MIDDLE

        if index and middle:
            # V vs three fingers hinges on the ring finger, which in a casual
            # V is often only half curled. Judge it on its raw extension with
            # a threshold that leans toward whichever pose is already active,
            # so moving the hand around mid-scroll cannot flip into a swipe.
            ring_e, pinky_e = f.extension[2], f.extension[3]
            ring_up = self.cfg.scroll_ring_max
            if self.pose == SCROLL:
                ring_up += 0.12
            elif self.pose == THREE:
                ring_up -= 0.12
            if ring_e < ring_up and pinky_e < self.cfg.extend:
                return SCROLL
            if ring and not pinky:
                return THREE
        return OPEN

    # --- debounced update ----------------------------------------------------

    def update(self, f: Optional[HandFeatures]) -> PoseReading:
        if f is None:
            # MediaPipe drops the hand for a frame now and then, especially
            # while thumb and index overlap in a pinch. Hold the pose through
            # short gaps so a held pinch is not mistaken for a release.
            self._missing += 1
            if self.pose != NONE and self._missing <= self.cfg.dropout_frames:
                return PoseReading(self.pose, NONE, list(self._fingers), False)
            changed = self.pose != NONE
            self.reset()
            return PoseReading(NONE, NONE, [False] * 4, changed)
        self._missing = 0

        raw = self.classify_raw(f)
        changed = False
        if raw == self.pose:
            self._candidate, self._count = NONE, 0
        else:
            if raw == self._candidate:
                self._count += 1
            else:
                self._candidate, self._count = raw, 1
            if raw in PINCH_POSES or self.pose in PINCH_POSES:
                needed = self.pinch.frames
            else:
                needed = self.cfg.frames
            # Leaving NONE (hand just appeared) only needs one confirming frame
            # for non-click poses: there is nothing to debounce against.
            if self.pose == NONE and raw not in PINCH_POSES:
                needed = 1
            if self._count >= max(needed, 1):
                self.pose = raw
                self._candidate, self._count = NONE, 0
                changed = True
        return PoseReading(self.pose, raw, list(self._fingers), changed)


__all__ = [
    "ALL_POSES",
    "FIST",
    "NONE",
    "OPEN",
    "PINCH",
    "PINCH_MIDDLE",
    "PINCH_POSES",
    "PoseClassifier",
    "PoseReading",
    "SCROLL",
    "THREE",
]
