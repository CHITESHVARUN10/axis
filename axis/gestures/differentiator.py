"""Stateful two-finger scroll recognition and optional zoom labels.

Index+middle extended and pinky relaxed/curling arms scrolling before travel
starts. Displacement accumulates from the stroke origin, so slow strokes are
not lost to a short sliding window. Direction locks until a brief stop or
pose reset. One missed pose frame pauses output without moving the pointer.
Learned embeddings refine labels, never the geometric direction.

Zoom classification uses stationary-palm finger articulation only when
explicitly enabled. The recognizer gives formed click pinches priority;
there is no OS zoom handler. Distances are normalized by palm size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from axis.gestures.definitions import (
    MotionRegistry,
    MotionTemplate,
    SCROLL_GESTURE_DIRECTIONS,
    finger_pattern,
    is_scroll_shape,
    palm_size,
)
from axis.gestures.embedding import embedding_distance, path_embedding
from axis.landmarks import Hand

# Palm-center landmarks: wrist + the four MCPs (stable under rotation).
PALM_CENTER_IDX = [0, 5, 9, 13, 17]
# Thumb tip / index tip for the spread ratio.
THUMB_TIP = 4
INDEX_TIP = 8


@dataclass
class DifferentiatorConfig:
    """Thresholds for the differentiator. All in palm-size-normalized units."""

    window_frames: int = 8
    zoom_enabled: bool = False  # experimental recognition; no OS zoom handler
    scroll_pose_frames: int = 2
    scroll_pose_release_frames: int = 2
    scroll_pinky_margin: float = 0.25
    scroll_stop_speed: float = 0.004  # palm-sizes/frame
    scroll_stop_frames: int = 4
    path_min: float = 0.10        # below this: static branch
    scroll_disp_min: float = 0.12  # net displacement to declare scroll
    zoom_slope_min: float = 0.02  # normalized spread-ratio change / frame
    margin: float = 0.10           # best vs second-best learned score gap
    min_score: float = 0.35        # absolute score floor for learned classes
    hysteresis: float = 0.05       # score must beat the committed class by this
    embedding_tolerance: float = 0.5  # max embedding distance to accept a template

    @classmethod
    def from_dict(cls, d: dict) -> "DifferentiatorConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def load_differentiator_config(path: Optional[Path] = None) -> DifferentiatorConfig:
    """Load runtime recognition tuning, with defaults for absent/invalid JSON."""
    path = path or Path(__file__).resolve().parent.parent / "config" / "differentiator.json"
    try:
        with open(path) as f:
            return DifferentiatorConfig.from_dict(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return DifferentiatorConfig()


@dataclass
class MotionWindow:
    """Sliding window of per-frame features for one hand."""

    centers: List[np.ndarray] = field(default_factory=list)   # palm center xy
    ratios: List[float] = field(default_factory=list)         # spread ratio
    masks: List[int] = field(default_factory=list)            # finger pattern
    sizes: List[float] = field(default_factory=list)          # palm size


def _spread_slope(ratios: List[float]) -> float:
    """Least-squares slope of the spread ratio over time, normalized by mean.

    Closed-form slope (no np.polyfit — fewer FLOPs/allocations on the
    per-frame call). Returns 0.0 for too few samples or a degenerate mean.
    Positive = fingers spreading (zoom in), negative = pinching (zoom out).
    """
    n = len(ratios)
    if n < 3:
        return 0.0
    mean_r = sum(ratios) / n
    if mean_r <= 1e-6:
        return 0.0
    mean_t = (n - 1) / 2.0  # t = 0..n-1
    num = den = 0.0
    for t, r in enumerate(ratios):
        dt = t - mean_t
        num += dt * (r - mean_r)
        den += dt * dt
    if den <= 1e-12:
        return 0.0
    return float((num / den) / mean_r)


class MotionDifferentiator:
    """Classify the primary hand's motion into a dynamic gesture branch."""

    def __init__(self, config: Optional[DifferentiatorConfig] = None):
        self.config = config or DifferentiatorConfig()
        self._window = MotionWindow()
        self._last_committed: Tuple[str, str, float] = ("none", "", 0.0)
        self._reset_scroll()

    def _reset_scroll(self) -> None:
        self._scroll_active = False
        self._scroll_valid = False
        self._pose_frames = 0
        self._pose_misses = 0
        self._stroke_origin = None
        self._previous_center = None
        self._stroke_direction = ""
        self._still_frames = 0

    def _update_scroll(self, hand: Hand, center: np.ndarray, size: float) -> None:
        """Arm from the pose, then accumulate travel until a direction locks.

        Slow strokes can cross the threshold over more than one sliding
        window. One bad pose frame pauses wheel output without moving the
        pointer or discarding the stroke. A brief stop re-arms direction.
        """
        cfg = self.config
        self._scroll_valid = is_scroll_shape(hand.landmarks, cfg.scroll_pinky_margin)
        if not self._scroll_valid:
            self._pose_misses += 1
            if not self._scroll_active or self._pose_misses >= cfg.scroll_pose_release_frames:
                self._reset_scroll()
            else:
                self._previous_center = center.copy()
            return
        self._pose_misses = 0
        self._pose_frames += 1
        if self._stroke_origin is None:
            self._stroke_origin = center.copy()
        self._scroll_active = self._pose_frames >= max(cfg.scroll_pose_frames, 1)
        if self._previous_center is not None:
            speed = float(np.linalg.norm(center - self._previous_center)) / size
            self._still_frames = self._still_frames + 1 if speed < cfg.scroll_stop_speed else 0
            if self._still_frames >= cfg.scroll_stop_frames:
                self._stroke_origin = center.copy()
                self._stroke_direction = ""
        self._previous_center = center.copy()
        delta = (center - self._stroke_origin) / size
        if not self._stroke_direction and np.linalg.norm(delta) >= cfg.scroll_disp_min:
            if abs(delta[1]) >= abs(delta[0]):
                self._stroke_direction = "down" if delta[1] > 0 else "up"
            else:
                self._stroke_direction = "right" if delta[0] > 0 else "left"

    # --- window upkeep --------------------------------------------------

    def update(self, hand: Optional[Hand]) -> None:
        """Append one frame of features for the primary hand (or None)."""
        if hand is None:
            self.reset()
            return
        lm = hand.landmarks
        size = palm_size(lm)
        if size <= 1e-6:
            self.reset()
            return
        center = np.mean(lm[PALM_CENTER_IDX, :2], axis=0)
        self._update_scroll(hand, center, size)
        ratio = float(np.linalg.norm(lm[INDEX_TIP, :2] - lm[THUMB_TIP, :2]) / size)
        w = self._window
        w.centers.append(center)
        w.ratios.append(ratio)
        w.masks.append(finger_pattern(lm))
        w.sizes.append(size)
        n = self.config.window_frames
        if len(w.centers) > n:
            del w.centers[0], w.ratios[0], w.masks[0], w.sizes[0]

    def reset(self) -> None:
        self._window = MotionWindow()
        self._last_committed = ("none", "", 0.0)
        self._reset_scroll()

    # --- features -------------------------------------------------------

    def features(self) -> dict:
        """Compute the window's aggregate features (scale-invariant)."""
        w = self._window
        empty = {"D": np.zeros(2), "L": 0.0, "speed": 0.0,
                 "spread_slope": 0.0, "direction": "", "sizes": [], "centers": []}
        if len(w.centers) < 2:
            return empty
        c = np.asarray(w.centers)
        D = c[-1] - c[0]
        L = float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)))
        speed = L / (len(w.centers) - 1)
        # Normalize displacement/path by mean palm size over the window.
        mean_size = float(np.mean([s for s in w.sizes if s > 1e-6])) or 1.0
        Dn = D / mean_size
        Ln = L / mean_size
        direction = ""
        if np.hypot(*Dn) >= self.config.scroll_disp_min:
            if abs(Dn[1]) >= abs(Dn[0]):
                direction = "down" if Dn[1] > 0 else "up"
            else:
                direction = "right" if Dn[0] > 0 else "left"
        return {
            "D": Dn,
            "L": Ln,
            "speed": speed / mean_size if mean_size else 0.0,
            "spread_slope": _spread_slope(w.ratios),
            "direction": direction,
            "sizes": list(w.sizes),
            "centers": list(w.centers),
            "mask": w.masks[-1] if w.masks else 0,
        }

    # --- classification -------------------------------------------------

    def classify(
        self, motions: MotionRegistry
    ) -> Tuple[str, str, float, str]:
        """Return (kind, direction, confidence, label) for the current window.

        kind: "none" | "zoom" | "scroll" | "static". Label is the learned
        template's name when one refined the result, else "".
        """
        w = self._window
        if len(w.centers) < 2:
            return "none", "", 0.0, ""
        f = self.features()

        # Pose owns scroll mode even before enough travel to emit a wheel
        # event. This prevents a slow scroll from moving the cursor instead.
        if self._pose_frames:
            direction = self._stroke_direction if self._scroll_active and self._scroll_valid else ""
            if not direction:
                return "scroll", "", 0.7, "Two fingers ready — move to scroll"
            f["direction"] = direction
            result = self._scroll_classify(f, motions)
            self._last_committed = result[:3]
            return result

        # Opt-in zoom: finger articulation while the palm stays put. Scroll
        # pose takes priority above; formed pinches are handled by the caller.
        if (
            self.config.zoom_enabled
            and abs(f["spread_slope"]) >= self.config.zoom_slope_min
            and np.hypot(*f["D"]) < self.config.scroll_disp_min
        ):
            direction = "in" if f["spread_slope"] > 0 else "out"
            score = min(1.0, 0.5 + abs(f["spread_slope"]) * 5.0)
            kind, direction, score = self._hysteresis("zoom", direction, score)
            return kind, direction, score, ""

        # 2) Static branch: no meaningful path length at all.
        if f["L"] < self.config.path_min:
            return self._hysteresis("static", "", 0.0) + ("",)

        # Moving with a different pose remains available to the pointer.
        return self._hysteresis("none", "", 0.0) + ("",)

    # --- internals ------------------------------------------------------

    def _scroll_classify(
        self, f: dict, motions: MotionRegistry
    ) -> Tuple[str, str, float, str]:
        """Refine a translating palm with learned templates, else geometric.

        Direction is authoritative: only templates whose direction matches
        the geometric direction are eligible. The learned label + embedding
        shape then confirm the class; if the best template doesn't win by a
        clear margin, fall back to the geometric answer.
        """
        geo_dir = f["direction"]
        geo_score = min(1.0, 0.5 + f["speed"] * 2.0)

        emb = None
        if len(f["centers"]) >= 2:
            emb = path_embedding(f["centers"], f["sizes"])
        mask = f["mask"]

        candidates: List[Tuple[MotionTemplate, float]] = []
        for t in motions.templates.values():
            named_direction = SCROLL_GESTURE_DIRECTIONS.get(t.name)
            if t.mirror_x:
                named_direction = {"left": "right", "right": "left"}.get(named_direction, named_direction)
            if named_direction and named_direction != t.direction:
                continue  # ignore mislabeled return strokes from older training
            if t.direction not in ("up", "down", "left", "right"):
                continue
            if t.direction != geo_dir:
                continue  # geometric direction is authoritative
            emb_score = 0.0
            if emb is not None and emb.size and t.embedding is not None and t.embedding.size:
                d = embedding_distance(emb, t.embedding)
                emb_score = 1.0 - min(d, 1.0)
            else:
                emb_score = 0.5  # neutral when no embedding info
            finger_score = 0.0
            if t.finger_mask:
                finger_score = 1.0 if (mask & t.finger_mask) == t.finger_mask else 0.0
            else:
                finger_score = 0.5
            speed_score = 0.0
            tol = max(t.speed * t.speed_tolerance, 0.02)
            dev = abs(f["speed"] - t.speed)
            if dev <= tol:
                speed_score = 1.0
            elif dev <= tol * 2:
                speed_score = 0.5
            score = (
                0.4 * emb_score
                + 0.3 * 1.0  # direction matches (pre-filtered)
                + 0.15 * finger_score
                + 0.15 * speed_score
            )
            candidates.append((t, score))

        if candidates:
            candidates.sort(key=lambda c: c[1], reverse=True)
            best_t, best_score = candidates[0]
            second = candidates[1][1] if len(candidates) > 1 else 0.0
            if (
                best_score >= self.config.min_score
                and (best_score - second) >= self.config.margin
            ):
                return "scroll", best_t.direction, best_score, best_t.name
        return "scroll", geo_dir, geo_score, ""

    def _hysteresis(
        self, kind: str, direction: str, score: float
    ) -> Tuple[str, str, float]:
        """Prevent scroll↔zoom flapping and scroll direction flips.

        Dynamic-class flips (scroll↔zoom) need the new class to beat the
        committed one by `hysteresis`. A committed scroll DIRECTION is
        additionally locked: mid-stroke wobble reporting the opposite axis
        (e.g. up during a down stroke) holds the latched direction until
        the motion stops (via "none"/"static"). Entering/leaving a dynamic
        gesture is never blocked, so a held gesture still clears as soon
        as the motion stops.
        """
        last_kind, last_dir, last_score = self._last_committed
        if (
            kind in ("scroll", "zoom")
            and last_kind in ("scroll", "zoom")
            and kind != last_kind
            and score < last_score + self.config.hysteresis
        ):
            return last_kind, last_dir, last_score
        if (
            kind == "scroll"
            and last_kind == "scroll"
            and direction
            and last_dir
            and direction != last_dir
        ):
            return last_kind, last_dir, last_score
        self._last_committed = (kind, direction, score)
        return kind, direction, score


__all__ = [
    "DifferentiatorConfig",
    "MotionDifferentiator",
    "MotionWindow",
    "load_differentiator_config",
    "_spread_slope",
]
