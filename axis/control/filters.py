"""One Euro filter (Casiez et al., 2012): adaptive low-pass for noisy input.

Slow motion → low cutoff (kills jitter); fast motion → high cutoff (no lag).
Applied once, to the cursor target position, in screen points.
"""

from __future__ import annotations

import math
from typing import Optional


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.006, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = float(x), 0.0, t
            return float(x)
        dt = t - self._t
        if dt <= 0:
            dt = 1e-3
        self._t = t
        dx = (x - self._x) / dt
        self._dx = self._dx + self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x = self._x + self._alpha(cutoff, dt) * (x - self._x)
        return self._x


class OneEuro2D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.006, d_cutoff: float = 1.0):
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, t: float):
        return self.fx(x, t), self.fy(y, t)


__all__ = ["OneEuro2D", "OneEuroFilter"]
