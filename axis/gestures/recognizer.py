"""Gesture recognition with click priority and explicit two-finger scrolling.

Static rules recognize thumb+index pinch, fist, and open palm. A pinch uses
separate entry/release thresholds and release debounce. The differentiator
owns scroll pose debounce and stroke direction, with templates refining only
the label. Experimental zoom recognition is opt-in. Only the primary hand
(highest confidence) drives recognition, even when two hands are detected.
Unknown static signatures can be saved; custom static label/action routing
is not implemented yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from axis.gestures.definitions import (
    FINGER_INDEX,
    FINGER_MIDDLE,
    GestureDefinition,
    GestureRegistry,
    MotionRegistry,
    PINCH_PAIRS,
    distance_to,
    finger_pattern,
    normalized_signature,
    palm_size,
)
from axis.gestures.differentiator import DifferentiatorConfig, MotionDifferentiator
from axis.landmarks import Hand

# --- built-in gesture builders -----------------------------------------

DEFAULT_TOLERANCE = 0.10
MAX_REGISTRATION_DEVIATION = 0.10
REGISTRATION_DWELL_FRAMES = 10  # ~0.33s at 30fps

# Finger-spread check for open palm (tips away from thumb tip).
SPREAD_MIN_RATIO = 0.50
# Pinch: tip distance / palm size below this.
PINCH_MAX_RATIO = 0.40
PINCH_RELEASE_RATIO = 0.55
PINCH_RELEASE_FRAMES = 2
# Hand-size gate: ignore hands smaller than this fraction of the frame.
MIN_HAND_SIZE_RATIO = 0.04
# Debounce: require the same static gesture for this many consecutive
# frames before it counts (reduces flicker between pinch/fist/open-palm).
STATIC_DEBOUNCE_FRAMES = 3
# Broad extension helper; the differentiator applies the pinky scroll gate.
SCROLL_MIN_FINGERS = FINGER_INDEX | FINGER_MIDDLE


def make_pinch_definition() -> GestureDefinition:
    """Reference signature for the historical index+middle pinch.

    Runtime click classification uses is_pinch_shape (thumb + index).
    """
    return GestureDefinition(
        id="pinch",
        name="Pinch",
        pairs=PINCH_PAIRS,
        ratios=[0.22, 0.22],
        tolerance=DEFAULT_TOLERANCE,
    )


def make_open_palm_definition() -> GestureDefinition:
    """Built-in open palm: all four fingertips spread from thumb tip."""
    return GestureDefinition(
        id="open_palm",
        name="Open Palm",
        pairs=PINCH_PAIRS,
        ratios=[0.85, 0.85],
        tolerance=DEFAULT_TOLERANCE,
    )


def is_spread(lm: np.ndarray) -> bool:
    """True if index/middle/ring/pinky tips are all far from the thumb tip."""
    size = palm_size(lm)
    if size <= 1e-6:
        return False
    tips = lm[[8, 12, 16, 20], :2]
    thumb = lm[4, :2]
    return bool(np.all(np.linalg.norm(tips - thumb, axis=1) / size > SPREAD_MIN_RATIO))


def is_pinch_shape(lm: np.ndarray) -> bool:
    """Thumb + index contact is a click; the other fingers may relax.

    Both the ordinary index-only pinch and the previous index+middle
    pinch work. A closed fist remains the explicit clutch gesture.
    """
    size = palm_size(lm)
    if size <= 1e-6:
        return False
    idx = np.linalg.norm(lm[8, :2] - lm[4, :2]) / size
    return bool(idx < PINCH_MAX_RATIO and not is_fist_shape(lm))


def is_fist_shape(lm: np.ndarray) -> bool:
    """True if all four fingertips are tucked close to the palm (fist-like).

    Distinct from pinch: fingers together *and* close to the palm center.
    """
    size = palm_size(lm)
    if size <= 1e-6:
        return False
    palm_center = np.mean(lm[[0, 5, 9, 13, 17], :2], axis=0)
    tips = lm[[8, 12, 16, 20], :2]
    return bool(np.mean(np.linalg.norm(tips - palm_center, axis=1)) / size < 0.32)


def can_scroll(lm: np.ndarray) -> bool:
    """Broad index+middle extension check; use is_scroll_shape for scroll mode."""
    mask = finger_pattern(lm)
    return (mask & SCROLL_MIN_FINGERS) == SCROLL_MIN_FINGERS


# --- recognizer ---------------------------------------------------------

@dataclass
class Recognition:
    """Output of the gesture recognizer for one frame."""

    kind: str          # "pinch" | "scroll" | "open_palm" | "fist" | "none" | "zoom"
    label: str         # human-readable
    confidence: float  # 0..1
    registration_candidate: Optional[GestureDefinition] = None
    scroll_direction: str = ""  # "up" | "down" | "left" | "right" | ""
    zoom_direction: str = ""    # "in" | "out" | ""
    pinch_proximity: float = 0.0  # 0..1: how close the hand is to a pinch


def pinch_proximity(lm: np.ndarray) -> float:
    """0..1 closeness to a pinch (palm-normalized thumb-to-tip distances).

    0 at a full spread hand (ratio ~0.7), 1 at a formed pinch (≤0.40).
    Drives the pre-click precision slowdown: the closer the fingers get
    to the thumb, the slower the cursor moves, so the click lands where
    the user is aiming.
    """
    size = palm_size(lm)
    if size <= 1e-6:
        return 0.0
    thumb = lm[4, :2]
    idx = float(np.linalg.norm(lm[8, :2] - thumb)) / size
    ratio = idx
    # Open hands read ~0.6–1.0 (thumb-index arc); a formed pinch ≤0.40.
    close, far = PINCH_MAX_RATIO, 0.85
    return max(0.0, min(1.0, (far - ratio) / (far - close)))


class GestureRecognizer:
    def __init__(
        self,
        registry: GestureRegistry,
        motions: Optional[MotionRegistry] = None,
        differentiator_config: Optional[DifferentiatorConfig] = None,
    ):
        self.registry = registry
        self.motions = motions or MotionRegistry()
        # The differentiator owns the dynamic (scroll/zoom) decision.
        self._diff = MotionDifferentiator(differentiator_config)
        self._unknown_frames = 0
        self._last_registration: Optional[GestureDefinition] = None
        self._static_state = ""
        self._static_count = 0
        self._pinch_active = False
        self._pinch_release_frames = 0
        self._primary_hand = None

    # --- static classification -----------------------------------------

    def _classify_static(self, lm: np.ndarray) -> Optional[tuple[str, float]]:
        """Return (kind, confidence) for a static pose, or None if nothing."""
        if is_pinch_shape(lm):
            return "pinch", 0.9
        if is_fist_shape(lm):
            return "fist", 0.8
        if is_spread(lm):
            return "open_palm", 0.8
        return None

    def _debounced_static(self, kind: Optional[tuple[str, float]]) -> Optional[tuple[str, float]]:
        """Require the same static kind for STATIC_DEBOUNCE_FRAMES frames."""
        if kind is None:
            self._static_state = ""
            self._static_count = 0
            return None
        k, conf = kind
        if k == self._static_state:
            self._static_count += 1
        else:
            self._static_state = k
            self._static_count = 1
        if self._static_count >= STATIC_DEBOUNCE_FRAMES:
            return k, conf
        return None

    # --- registration ---------------------------------------------------

    def _update_registration(self, lm: np.ndarray) -> Optional[GestureDefinition]:
        """Detect a held, deliberate, unknown pose → registration candidate."""
        if self._classify_static(lm) is not None:
            self._unknown_frames = 0
            return None
        if is_pinch_shape(lm):
            self._unknown_frames = 0
            return None
        for g in self.registry.definitions.values():
            if distance_to(lm, g) < MAX_REGISTRATION_DEVIATION:
                self._unknown_frames = 0
                return None
        self._unknown_frames += 1
        if self._unknown_frames >= REGISTRATION_DWELL_FRAMES:
            self._unknown_frames = 0
            candidate = GestureDefinition(
                id="custom_" + str(len(self.registry.definitions)),
                name="Unnamed Gesture",
                pairs=PINCH_PAIRS,
                ratios=normalized_signature(lm, PINCH_PAIRS),
                tolerance=DEFAULT_TOLERANCE,
            )
            self._last_registration = candidate
            return candidate
        return None

    # --- main entry -----------------------------------------------------

    def recognize(self, hands: List[Hand]) -> Recognition:
        """Classify one frame's hands into a Recognition result."""
        if not hands:
            self._pinch_active = False
            self._pinch_release_frames = 0
            self._diff.reset()
            self._unknown_frames = 0
            self._static_state = ""
            self._static_count = 0
            return Recognition(kind="none", label="No hand", confidence=0.0)

        primary = max(hands, key=lambda h: h.score)
        lm = primary.landmarks
        size = palm_size(lm)
        if size <= 1e-6 or size < MIN_HAND_SIZE_RATIO:
            self._pinch_active = False
            self._pinch_release_frames = 0
            self._diff.reset()
            self._unknown_frames = 0
            self._static_state = ""
            self._static_count = 0
            return Recognition(kind="none", label="Tracking...", confidence=0.3)

        # Pre-click precision metric (computed once per frame; every path
        # below reports it so the cursor can slow as a click approaches).
        prox = pinch_proximity(primary.landmarks)

        # A click pinch takes priority over finger-articulation (zoom) and
        # scroll history. Hysteresis stops threshold jitter from releasing
        # a held pinch and accidentally producing several clicks.
        if self._primary_hand != primary.handedness:
            self._diff.reset()
            self._pinch_active = False
            self._pinch_release_frames = 0
            self._static_state = ""
            self._static_count = 0
            self._primary_hand = primary.handedness
        raw_static = self._classify_static(lm)
        static = self._debounced_static(raw_static)
        if self._pinch_active:
            if is_fist_shape(lm):
                self._pinch_active = False
                self._pinch_release_frames = 0
                self._diff.reset()
                return Recognition("fist", "Fist", 0.8, pinch_proximity=prox)
            gap = float(np.linalg.norm(lm[8, :2] - lm[4, :2])) / size
            releasing = gap >= PINCH_RELEASE_RATIO
            self._pinch_release_frames = self._pinch_release_frames + 1 if releasing else 0
            if self._pinch_release_frames >= PINCH_RELEASE_FRAMES:
                self._pinch_active = False
                self._pinch_release_frames = 0
                self._diff.reset()
            else:
                return Recognition("pinch", "You are trying to click", 0.9,
                                   pinch_proximity=prox)
        if raw_static is not None and raw_static[0] in ("pinch", "fist"):
            self._diff.reset()
            self._unknown_frames = 0
            if static is not None:
                self._pinch_active = static[0] == "pinch"
                return Recognition(static[0], "You are trying to click" if self._pinch_active else "Fist",
                                   static[1], pinch_proximity=prox)
            return Recognition("none", "Hold pinch" if raw_static[0] == "pinch" else "Tracking...",
                               0.3, pinch_proximity=prox)

        self._diff.update(primary)
        kind, direction, conf, label = self._diff.classify(self.motions)

        if kind == "zoom":
            self._static_state = ""
            self._static_count = 0
            return Recognition(
                kind="zoom",
                label="Zooming in" if direction == "in" else "Zooming out",
                confidence=conf,
                zoom_direction=direction,
                pinch_proximity=prox,
            )

        if kind == "scroll":
            self._unknown_frames = 0
            return Recognition(
                kind="scroll",
                label=label or "You are trying to scroll",
                confidence=conf,
                scroll_direction=direction,
                pinch_proximity=prox,
            )

        # Static branch: pinch / fist / open palm.
        if static is not None:
            kind_static, conf_static = static
            labels = {
                "pinch": "You are trying to click",
                "fist": "Fist",
                "open_palm": "Open palm",
            }
            return Recognition(
                kind=kind_static, label=labels[kind_static], confidence=conf_static,
                pinch_proximity=prox,
            )

        candidate = self._update_registration(lm)
        if candidate is not None:
            return Recognition(
                kind="unknown",
                label="New gesture detected",
                confidence=0.6,
                registration_candidate=candidate,
                pinch_proximity=prox,
            )

        return Recognition(kind="none", label="Tracking...", confidence=0.3,
                           pinch_proximity=prox)
