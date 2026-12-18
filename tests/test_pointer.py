"""Pointer mapping, filtering and offset healing."""

import pytest

from axis.control import OneEuroFilter, Pointer, Rect
from axis.settings import PointerSettings

SCREEN = Rect(0, 0, 1920, 1080)


def settle(p, xy, gain=1.0, frames=40, t0=0.0):
    t = t0
    for _ in range(frames):
        t += 1 / 30
        p.update(xy, t, gain)
    return t


def test_zone_corners_map_to_screen_corners():
    p = Pointer(PointerSettings(), SCREEN)
    x0, y0, x1, y1 = p.cfg.zone
    assert p.map_zone(x0, y0) == pytest.approx((0, 0))
    assert p.map_zone(x1, y1) == pytest.approx((1920, 1080))


def test_absolute_mode_tracks_hand_position():
    p = Pointer(PointerSettings(), SCREEN)
    settle(p, (0.5, 0.37))
    settle(p, (0.65, 0.37), t0=10)
    assert p.pos == pytest.approx(p.map_zone(0.65, 0.37), abs=3)


def test_zero_gain_freezes_and_movement_heals_the_offset():
    p = Pointer(PointerSettings(), SCREEN)
    t = settle(p, (0.5, 0.37))
    frozen = p.pos
    t = settle(p, (0.55, 0.37), gain=0.0, t0=t)
    assert p.pos == pytest.approx(frozen)
    # Holding still afterwards: no creep toward the hand.
    t = settle(p, (0.55, 0.37), gain=1.0, t0=t)
    assert p.pos == pytest.approx(frozen, abs=1)
    # Moving heals the offset.
    for i in range(60):
        t += 1 / 30
        p.update((0.55 + 0.003 * i, 0.37), t, 1.0)
    target = p.map_zone(0.55 + 0.003 * 59, 0.37)
    assert abs(p.pos[0] - target[0]) < 25


def test_cursor_clamped_to_screen():
    p = Pointer(PointerSettings(), SCREEN)
    settle(p, (0.99, 0.99))
    assert 0 <= p.pos[0] < 1920 and 0 <= p.pos[1] < 1080


def test_relative_mode_moves_by_deltas():
    p = Pointer(PointerSettings(mode="relative"), SCREEN)
    p.place(100, 100)
    t = settle(p, (0.5, 0.4))
    assert p.pos == pytest.approx((100, 100), abs=1)
    settle(p, (0.55, 0.4), t0=t)
    assert p.pos[0] > 200 and p.pos[1] == pytest.approx(100, abs=1)


def test_one_euro_smooths_jitter_but_follows_motion():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.006)
    import random

    random.seed(1)
    t, out = 0.0, []
    for _ in range(90):
        t += 1 / 30
        out.append(f(500 + random.uniform(-6, 6), t))
    spread = max(out[30:]) - min(out[30:])
    assert spread < 6
    for i in range(30):
        t += 1 / 30
        v = f(500 + 40 * i, t)
    assert v > 500 + 40 * 29 - 120  # little lag at speed
