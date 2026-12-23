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
        # Steady hold: set while the hand rests; the cursor ignores wobble
        # inside ``dwell_radius_px`` of this point until a deliberate move.
        self._hold: Optional[Tuple[float, float]] = None
        self._still_s = 0.0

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

    @property
    def steady(self) -> bool:
        """True while the steady hold is damping hand wobble."""
        return self._hold is not None

    def reset(self) -> None:
        """Forget motion history (hand lost). Keeps the cursor where it is."""
        self._filter.reset()
        self._prev = None
        self._prev_t = None
        self.target = None
        self._hold = None
        self._still_s = 0.0

    def _steady_gain(self, tx: float, ty: float, speed: float, dt: float) -> float:
        """Damp hand wobble once the hand has come to rest.

        A hand held in the air never stops: it sways a few points and
        trembles. After the target has been slow for ``dwell_ms`` the
        current spot becomes a hold point; inside ``dwell_radius_px`` the
        cursor moves at only ``dwell_gain`` of the hand. Leaving the radius
        or moving fast releases the hold at once, so real moves stay
        responsive. Small precise nudges still work, just slower.
        """
        c = self.cfg
        if c.dwell_ms <= 0 or c.dwell_radius_px <= 0:
            return 1.0
        if self._hold is not None:
            far = math.hypot(tx - self._hold[0], ty - self._hold[1]) > c.dwell_radius_px
            if far or speed > c.dwell_break_speed:
                self._hold = None
                self._still_s = 0.0
                return 1.0
            return c.dwell_gain
        if speed < c.dwell_speed:
            self._still_s += dt
            if self._still_s >= c.dwell_ms / 1000.0:
                self._hold = (tx, ty)
                return c.dwell_gain
        else:
            self._still_s = 0.0
        return 1.0

    def _heal_edges(self, tx: float, ty: float) -> None:
        """Hand at the zone edge → cursor reaches the screen edge.

        Offsets left by click locks normally heal as the hand moves; at an
        edge the target stops moving, so they would never heal and the
        cursor would stall short of the menu bar or the Dock.
        """
        b, k, m = self.bounds, self.cfg.edge_pull, 6.0
        if tx <= b.x + m:
            self.x += (b.x - self.x) * k
        elif tx >= b.x + b.w - 1 - m:
            self.x += (b.x + b.w - 1 - self.x) * k
        if ty <= b.y + m:
            self.y += (b.y - self.y) * k
        elif ty >= b.y + b.h - 1 - m:
            self.y += (b.y + b.h - 1 - self.y) * k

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
        moved = math.hypot(dx, dy)
        if gain > 0.0:
            gain *= self._steady_gain(tx, ty, moved / dt, dt)
        else:
            self._hold, self._still_s = None, 0.0
        if self.absolute:
            self.x += dx * gain
            self.y += dy * gain
            # Heal the offset while the hand moves; fade it out under
            # precision slowdown so aiming stays slow.
            strength = min(max((gain - 0.5) * 2.0, 0.0), 1.0)
            if strength > 0.0 and moved > 0.0 and self.cfg.converge_px > 0:
                k = min(1.0, moved / self.cfg.converge_px) * strength
                self.x += (tx - self.x) * k
                self.y += (ty - self.y) * k
            if gain > 0.0:
                self._heal_edges(tx, ty)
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
