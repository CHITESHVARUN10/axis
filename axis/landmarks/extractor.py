"""Hand landmark extraction with MediaPipe HandLandmarker (VIDEO mode).

Returns raw (unsmoothed) landmarks: smoothing happens once, downstream, on
the cursor target only. Smoothing every landmark here used to add a frame of
lag to clicks and poses as well as to the pointer.

Each hand carries two landmark sets:
  - ``image``: 21×3, x/y normalized to the (already mirrored) frame
  - ``world``: 21×3, metric 3-D coordinates centred on the hand. Pose
    features use these because they do not foreshorten when the hand tilts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from axis.landmarks.models import ensure_hand_landmarker

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20


@dataclass
class Hand:
    image: np.ndarray       # (21, 3) normalized image coords
    world: np.ndarray       # (21, 3) metres, hand-centred
    handedness: str         # "Left" | "Right" (correct for a mirrored frame)
    score: float
    frame_w: int = 0
    frame_h: int = 0

    @property
    def landmarks(self) -> np.ndarray:  # backwards-compatible alias
        return self.image


class HandLandmarker:
    """Thin wrapper over the MediaPipe Tasks hand landmarker."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = model_path or str(ensure_hand_landmarker())
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1
        self._rgb: Optional[np.ndarray] = None

    def process(self, frame_bgr: np.ndarray, t: float) -> List[Hand]:
        """Detect hands in one BGR frame captured at monotonic time ``t``."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        if self._rgb is None or self._rgb.shape != frame_bgr.shape:
            self._rgb = np.empty(frame_bgr.shape, dtype=np.uint8)
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=self._rgb)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=self._rgb)
        # VIDEO mode needs strictly increasing timestamps; use real capture
        # time so the internal tracker sees true frame spacing.
        ts = max(int(t * 1000.0), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands: List[Hand] = []
        for i, lms in enumerate(result.hand_landmarks):
            img = np.array([(p.x, p.y, p.z) for p in lms], dtype=np.float64)
            if i < len(result.hand_world_landmarks):
                world = np.array(
                    [(p.x, p.y, p.z) for p in result.hand_world_landmarks[i]],
                    dtype=np.float64,
                )
            else:  # pragma: no cover - MediaPipe always returns both
                world = img.copy()
            handedness, score = "Right", 0.0
            if i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                handedness, score = cat.category_name, float(cat.score)
            hands.append(Hand(img, world, handedness, score, w, h))
        return hands

    def close(self) -> None:
        self._landmarker.close()


__all__ = [
    "Hand",
    "HandLandmarker",
    "INDEX_MCP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_TIP",
    "PINKY_MCP",
    "PINKY_TIP",
    "RING_TIP",
    "THUMB_TIP",
    "WRIST",
]
