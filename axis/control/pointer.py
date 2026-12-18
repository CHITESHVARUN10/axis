"""Hand position → cursor position.

Two modes share one pipeline:

    palm centre ─► active-zone map ─► One Euro ─► target (screen points)
                                                  │
                              gain (precision / locks) applied to target deltas
                                                  ▼
                                               cursor

absolute (default)
    The active zone of the camera frame maps onto the display, so the cursor
    goes where the hand is: no clutching, no drifting off the camera edge.
    Precision slowdown and click locks scale the *deltas*, which leaves an
    offset between the cursor and the hand's mapped position. That offset
    heals only while the hand moves (``converge_px`` of travel heals it
    completely), so a still hand never makes the cursor creep.

relative
    Trackpad-style: deltas with an acceleration curve; a fist is the clutch
    for re-centring the hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from axis.control.filters import OneEuro2D
from axis.settings import PointerSettings


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    def clamp(self, px: float, py: float) -> Tuple[float, float]:
        return (
            min(max(px, self.x), self.x + self.w - 1.0),
            min(max(py, self.y), self.y + self.h - 1.0),
        )


class Pointer:
    def __init__(self, cfg: Optional[PointerSettings] = None, bounds: Optional[Rect] = None):
        self.cfg = cfg or PointerSettings()
        self.bounds = bounds or Rect(0.0, 0.0, 1920.0, 1080.0)
        self._filter = OneEuro2D(self.cfg.min_cutoff, self.cfg.beta, self.cfg.d_cutoff)
        self.x = self.bounds.x + self.bounds.w / 2.0
        self.y = self.bounds.y + self.bounds.h / 2.0
        self.target: Optional[Tuple[float, float]] = None  # filtered hand target
        self._prev: Optional[Tuple[float, float]] = None
        self._prev_t: Optional[float] = None

    @property
    def absolute(self) -> bool:
        return self.cfg.mode != "relative"

    @property
    def pos(self) -> Tuple[float, float]:
        return self.x, self.y

    def map_zone(self, nx: float, ny: float) -> Tuple[float, float]:
        """Normalized (mirrored) camera coords → unclamped screen points."""
        x0, y0, x1, y1 = self.cfg.zone
        u = (nx - x0) / max(x1 - x0, 1e-6)
        v = (ny - y0) / max(y1 - y0, 1e-6)
        return self.bounds.x + u * self.bounds.w, self.bounds.y + v * self.bounds.h

    def reset(self) -> None:
        """Forget motion history (hand lost). Keeps the cursor where it is."""
        self._filter.reset()
        self._prev = None
        self._prev_t = None
        self.target = None

    def place(self, x: float, y: float) -> None:
        self.x, self.y = self.bounds.clamp(x, y)

    def update(self, palm_xy: Tuple[float, float], t: float, gain: float = 1.0) -> Tuple[float, float]:
        mx, my = self.map_zone(*palm_xy)
        # Clamp the target slightly past the screen so the filter cannot
        # wind up far off-screen when the hand leaves the zone.
        mx = min(max(mx, self.bounds.x - 40.0), self.bounds.x + self.bounds.w + 40.0)
        my = min(max(my, self.bounds.y - 40.0), self.bounds.y + self.bounds.h + 40.0)
        tx, ty = self._filter(mx, my, t)
        self.target = (tx, ty)
        if self._prev is None:
            self._prev, self._prev_t = (tx, ty), t
            return self.pos
        dx, dy = tx - self._prev[0], ty - self._prev[1]
        dt = max(t - (self._prev_t or t), 1e-3)
        self._prev, self._prev_t = (tx, ty), t
        gain = min(max(gain, 0.0), 1.0)
        if self.absolute:
            self.x += dx * gain
            self.y += dy * gain
            moved = math.hypot(dx, dy)
            # Heal the offset while the hand moves; fade it out under
            # precision slowdown so aiming stays slow.
            strength = min(max((gain - 0.5) * 2.0, 0.0), 1.0)
            if strength > 0.0 and moved > 0.0 and self.cfg.converge_px > 0:
                k = min(1.0, moved / self.cfg.converge_px) * strength
                self.x += (tx - self.x) * k
                self.y += (ty - self.y) * k
        else:
            speed = math.hypot(dx, dy) / dt  # pt/s
            accel = 1.0 + self.cfg.relative_accel * min(speed / 1500.0, 2.0)
            g = self.cfg.relative_gain * accel * gain
            self.x += dx * g
            self.y += dy * g
        self.x, self.y = self.bounds.clamp(self.x, self.y)
        return self.pos

    def snap_to_target(self) -> None:
        """Absolute mode: jump straight to where the hand points."""
        if self.target is not None:
            self.place(*self.target)


__all__ = ["Pointer", "Rect"]
