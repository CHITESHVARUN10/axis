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


def test_fingertips_stay_in_frame_at_the_top_of_the_zone():
    from tests.handgen import make_hand

    top = PointerSettings().zone[1]
    hand = make_hand("open", center=(0.5, top), scale=1.15)  # a fairly close hand
    assert hand.image[:, 1].min() > 0.0


def _offset_then_reach_top(edge_pull):
    p = Pointer(PointerSettings(edge_pull=edge_pull, dwell_ms=0), SCREEN)
    y_top = p.cfg.zone[1]
    t = settle(p, (0.5, y_top + 0.04))  # cursor just below the menu bar
    # Pinch/click lock while the hand drifts up past the top of the zone...
    t = settle(p, (0.5, y_top - 0.04), gain=0.0, t0=t)
    # ...then the hand rests at the top, wanting the menu bar.
    settle(p, (0.5, y_top - 0.04), t0=t, frames=30)
    return p.pos[1]


def test_top_edge_reachable_after_an_offset():
    assert _offset_then_reach_top(0.35) < 2.0
    assert _offset_then_reach_top(0.0) > 40.0  # what used to happen: stuck short


def test_bottom_edge_reachable_for_the_dock():
    p = Pointer(PointerSettings(dwell_ms=0), SCREEN)
    t = settle(p, (0.5, 0.5))
    t = settle(p, (0.5, 0.4), gain=0.0, t0=t)
    settle(p, (0.5, p.cfg.zone[3] + 0.05), t0=t)
    assert p.pos[1] >= 1078


def _tremor_amplitude(dwell_ms):
    import math
    import random

    random.seed(3)
    p = Pointer(PointerSettings(dwell_ms=dwell_ms), SCREEN)
    t = settle(p, (0.5, 0.45), frames=30)
    xs = []
    for i in range(90):  # 3 s of a hand held in the air: slow sway + tremor
        t += 1 / 30
        sway = 0.004 * math.sin(i / 9)
        p.update((0.5 + sway + random.uniform(-0.002, 0.002), 0.45 + random.uniform(-0.002, 0.002)), t)
        xs.append(p.pos[0])
    return max(xs) - min(xs), p


def test_steady_hold_damps_wobble():
    held, p = _tremor_amplitude(160)
    free, _ = _tremor_amplitude(0)
    assert p.steady
    assert held < 0.3 * free


def test_deliberate_move_breaks_the_hold():
    _, p = _tremor_amplitude(160)
    t = p._prev_t
    for i in range(1, 9):  # a normal move to the next button
        t += 1 / 30
        p.update((0.5 + 0.006 * i, 0.45), t)
    assert not p.steady
    assert p.pos[0] > 960 + 100
