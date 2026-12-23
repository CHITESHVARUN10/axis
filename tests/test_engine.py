"""Interaction engine: engagement, clicks, drags, scrolling, swipes, freezing."""

import math

import pytest

from axis.control import DRAG, FROZEN, HOVER, IDLE, PINCHING, SCROLLING, Engine, Rect
from axis.gestures import PoseReading
from axis.settings import Settings
from tests.handgen import features

DT = 1 / 30


class Rig:
    """Feeds synthetic frames at 30 fps; poses are given directly."""

    def __init__(self, settings=None, **pointer):
        self.s = settings or Settings()
        for k, v in pointer.items():
            setattr(self.s.pointer, k, v)
        self.engine = Engine(self.s, Rect(0, 0, 1920, 1080), double_click_s=0.5)
        self.t = 100.0
        self.out = None

    def frame(self, pose="open", at=(0.5, 0.4), shape=None, **kw):
        self.t += DT
        f = features(shape or {"scroll": "v", "pinch_middle": "pinch_middle", "pinch": "pinch",
                               "three": "three", "fist": "fist"}.get(pose, "open"), center=at, **kw)
        self.out = self.engine.update(self.t, f, PoseReading(pose=pose))
        return self.out

    def lost(self, frames=1):
        for _ in range(frames):
            self.t += DT
            self.out = self.engine.update(self.t, None, PoseReading())
        return self.out

    def run(self, n, pose="open", at=(0.5, 0.4), **kw):
        cmds = []
        for _ in range(n):
            cmds += self.frame(pose, at, **kw).commands
        return cmds

    def engaged(self, at=(0.5, 0.4)):
        self.run(8, "open", at)
        assert self.engine.state == HOVER
        return self


def start_drag(r):
    """Pinch, then move deliberately until the button goes down."""
    cmds = r.run(6, "pinch")
    for i in range(1, 15):
        cmds += r.run(1, "pinch", at=(0.5 + 0.01 * i, 0.4))
    return cmds


def kinds(cmds):
    return [c.kind for c in cmds]


# --- engagement -------------------------------------------------------------

def test_engages_only_with_an_upright_hand():
    r = Rig()
    for _ in range(5):
        r.t += DT
        from tests.handgen import make_hand
        from axis.gestures import compute_features

        f = compute_features(make_hand("open", upright=False))
        out = r.engine.update(r.t, f, PoseReading(pose="open"))
    assert out.state == IDLE and out.cursor is None
    r.engaged()


def test_absolute_engage_puts_cursor_under_the_hand():
    r = Rig().engaged(at=(0.8, 0.72))  # bottom-right corner of the zone
    x, y = r.out.cursor
    assert x > 1850 and y > 1000


def test_lost_hand_disengages():
    r = Rig().engaged()
    r.lost(3)
    assert r.engine.engaged is True  # brief dropout tolerated
    r.lost(10)
    assert r.engine.state == IDLE and r.out.cursor is None


def test_lowered_hand_releases_control():
    from axis.gestures import compute_features
    from tests.handgen import make_hand

    r = Rig().engaged()
    for _ in range(15):
        r.t += DT
        out = r.engine.update(r.t, compute_features(make_hand("open", upright=False)), PoseReading(pose="open"))
    assert out.state == IDLE


# --- pointer ---------------------------------------------------------------

def test_open_hand_moves_the_cursor():
    r = Rig().engaged(at=(0.5, 0.4))
    x0, _ = r.out.cursor
    r.run(20, "open", at=(0.6, 0.4))
    assert r.out.cursor[0] > x0 + 250


def test_fist_freezes_the_cursor():
    r = Rig().engaged()
    pos = r.out.cursor
    r.run(10, "fist", at=(0.7, 0.5))
    assert r.engine.state == FROZEN
    assert r.out.cursor == pytest.approx(pos, abs=1.0)


def test_approaching_pinch_slows_the_cursor():
    fast = Rig().engaged()
    slow = Rig().engaged()
    fast.run(3, "open", at=(0.55, 0.4))
    slow.run(3, "open", at=(0.55, 0.4), shape="pinch", gap=0.035)  # fingers near, not touching
    assert slow.out.gain < 0.6
    assert (slow.out.cursor[0] - 960) < 0.6 * (fast.out.cursor[0] - 960)


# --- clicks ------------------------------------------------------------------

def test_quick_pinch_clicks_where_the_pinch_started():
    r = Rig().engaged()
    aim = r.out.cursor
    cmds = r.run(4, "pinch", at=(0.503, 0.402))  # tiny wobble while pinching
    assert r.engine.state == PINCHING and cmds == []
    assert r.out.cursor == pytest.approx(aim, abs=0.5)
    cmds = r.run(1, "open")
    assert kinds(cmds) == ["click"]
    assert (cmds[0].x, cmds[0].y) == pytest.approx(aim, abs=0.5)
    assert cmds[0].button == "left" and cmds[0].count == 1


def test_cursor_stays_put_just_after_release():
    r = Rig().engaged()
    r.run(3, "pinch")
    aim = r.out.cursor
    r.run(1, "open")
    r.run(2, "open", at=(0.51, 0.41))  # hand springs open and shifts
    assert r.out.cursor == pytest.approx(aim, abs=0.5)


def test_two_quick_pinches_double_click():
    r = Rig().engaged()
    r.run(3, "pinch")
    first = r.run(2, "open")
    r.run(3, "pinch")
    second = r.run(1, "open")
    assert [c.count for c in first + second if c.kind == "click"] == [1, 2]


def test_slow_second_pinch_is_a_single_click():
    r = Rig().engaged()
    r.run(3, "pinch")
    r.run(30, "open")  # 1 s later
    r.run(3, "pinch")
    cmds = r.run(1, "open")
    assert cmds[0].count == 1


def test_fist_cancels_a_pending_click():
    r = Rig().engaged()
    r.run(3, "pinch")
    cmds = r.run(2, "fist") + r.run(2, "open")
    assert "click" not in kinds(cmds)


def test_middle_pinch_right_clicks_once():
    r = Rig().engaged()
    cmds = r.run(10, "pinch_middle")
    assert [(c.kind, c.button) for c in cmds] == [("click", "right")]
    assert "click" not in kinds(r.run(2, "open"))


# --- drag ---------------------------------------------------------------------

def test_pinch_and_move_drags():
    r = Rig().engaged()
    start = r.out.cursor
    cmds = r.run(6, "pinch")
    for i in range(1, 20):
        cmds += r.run(1, "pinch", at=(0.5 + 0.01 * i, 0.4))
    assert kinds(cmds)[0] == "down"
    assert (cmds[0].x, cmds[0].y) == pytest.approx(start, abs=0.5)
    assert r.engine.state == DRAG and r.engine.button_down
    assert r.out.cursor[0] > start[0] + 200
    up = r.run(2, "open", at=(0.69, 0.4))
    assert kinds(up) == ["up"] and not r.engine.button_down


def test_slow_still_pinch_is_still_a_click():
    r = Rig().engaged()
    cmds = r.run(int(1.0 / DT), "pinch")
    assert cmds == []
    assert kinds(r.run(1, "open")) == ["click"]


def test_hold_to_press_when_enabled():
    s = Settings()
    s.pinch.hold_ms = 450
    r = Rig(s).engaged()
    cmds = r.run(int(0.6 / DT), "pinch")
    assert kinds(cmds) == ["down"]
    assert kinds(r.run(1, "open")) == ["up"]


@pytest.mark.parametrize("seed", range(10))
def test_shaky_hand_pinch_clicks_instead_of_dragging(seed):
    import random

    random.seed(seed)
    r = Rig().engaged()
    aim = r.out.cursor
    cmds = []
    for i in range(25):  # ~0.8 s pinch, hand held in the air: ±32 px jitter + sway
        jx = random.uniform(-0.025, 0.025) + 0.006 * math.sin(i / 3)
        jy = random.uniform(-0.025, 0.025)
        cmds += r.run(1, "pinch", at=(0.5 + jx, 0.4 + jy))
    cmds += r.run(1, "open")
    assert kinds(cmds) == ["click"]
    assert (cmds[0].x, cmds[0].y) == pytest.approx(aim, abs=0.5)


def test_pinch_closing_jerk_is_ignored():
    r = Rig().engaged()
    cmds = r.run(1, "pinch", at=(0.5, 0.4))
    cmds += r.run(2, "pinch", at=(0.53, 0.43))  # hand jumps as the fingers snap shut
    cmds += r.run(10, "pinch", at=(0.53, 0.43))
    cmds += r.run(1, "open", at=(0.53, 0.43))
    assert kinds(cmds) == ["click"]


def test_knuckle_shift_while_opening_is_not_a_drag():
    r = Rig().engaged()
    cmds = r.run(8, "pinch")
    # Fingers loosening (gap above the entry threshold, pose still pinch):
    # the palm centre shifts, but that is a release, not a drag.
    cmds += r.run(3, "pinch", at=(0.56, 0.45), shape="pinch", gap=0.035)
    cmds += r.run(1, "open", at=(0.56, 0.45))
    assert kinds(cmds) == ["click"]


def test_losing_the_hand_mid_drag_drops():
    r = Rig().engaged()
    start_drag(r)
    assert r.engine.button_down
    cmds = []
    for _ in range(20):
        cmds += r.lost().commands
    assert "up" in kinds(cmds) and not r.engine.button_down


# --- scroll ----------------------------------------------------------------------

def _wheel(cmds):
    return sum(c.dy for c in cmds if c.kind == "scroll"), sum(c.dx for c in cmds if c.kind == "scroll")


def scrolled(r, n, at=(0.5, 0.4), **kw):
    """Wheel px over n frames: joystick speed × time plus any discrete commands."""
    dy = dx = 0.0
    for _ in range(n):
        out = r.frame("scroll", at, **kw)
        cy, cx = _wheel(out.commands)
        dy += out.wheel[1] * DT + cy
        dx += out.wheel[0] * DT + cx
    return dy, dx


def start_scroll(r, at=(0.5, 0.4)):
    r.run(6, "scroll", at)  # past settle_ms: the start point is fixed now
    assert r.engine.state == SCROLLING


def test_joystick_scroll_up_and_down():
    r = Rig().engaged()
    start_scroll(r)
    up, _ = scrolled(r, 15, at=(0.5, 0.30))   # hand raised ≈0.6 palms
    assert up > 50
    r.run(3, "open")
    start_scroll(r)
    down, _ = scrolled(r, 15, at=(0.5, 0.50))
    assert down < -50


def test_scroll_stops_when_the_v_opens_or_the_hand_is_lost():
    r = Rig().engaged()
    start_scroll(r)
    scrolled(r, 10, at=(0.5, 0.30))
    assert r.out.wheel[1] > 0
    r.frame("open", at=(0.5, 0.30))
    assert r.out.wheel == (0.0, 0.0)
    start_scroll(r)
    scrolled(r, 10, at=(0.5, 0.20))
    assert r.out.wheel[1] > 0
    r.lost()
    assert r.out.wheel == (0.0, 0.0)


def test_forming_the_v_does_not_scroll():
    """Curling ring + pinky shifts the palm; that must not count as an offset."""
    r = Rig().engaged()
    dy = 0.0
    for i in range(4):  # palm drifts 0.03 while the pose settles
        dy += scrolled(r, 1, at=(0.5, 0.4 - 0.0075 * (i + 1)))[0]
    dy += scrolled(r, 20, at=(0.5, 0.37))[0]
    assert r.engine.state == SCROLLING
    assert dy == 0


def test_scroll_deadzone_and_cursor_frozen():
    r = Rig().engaged()
    pos = r.out.cursor
    start_scroll(r)
    dy, dx = scrolled(r, 20, at=(0.5, 0.405))
    assert dy == 0 and dx == 0
    assert r.out.cursor == pytest.approx(pos, abs=1.0)


def test_scroll_tremor_inside_the_deadzone_never_scrolls():
    import random

    rnd = random.Random(3)
    r = Rig().engaged()
    start_scroll(r)
    total = 0.0
    for _ in range(90):  # 3 s of a shaky V held still
        j = (rnd.uniform(-0.012, 0.012), rnd.uniform(-0.012, 0.012))
        dy, dx = scrolled(r, 1, at=(0.5 + j[0], 0.4 + j[1]))
        total += abs(dy) + abs(dx)
    assert total == 0


def test_scroll_speed_grows_with_offset():
    def speed(offset):
        r = Rig().engaged()
        start_scroll(r)
        scrolled(r, 10, at=(0.5, 0.4 - offset))
        return r.out.wheel[1]

    slow, fast = speed(0.06), speed(0.15)
    assert slow >= Settings().scroll.min_speed  # just past the deadzone: slow but moving
    assert fast > 3 * slow


def test_horizontal_scroll():
    r = Rig().engaged()
    start_scroll(r)
    dy, dx = scrolled(r, 10, at=(0.6, 0.4))  # hand moves right
    assert dx < -20 and dy == 0


def test_drag_mode_scroll_follows_hand():
    s = Settings()
    s.scroll.mode = "drag"
    r = Rig(s).engaged()
    r.run(2, "scroll")
    cmds = []
    for i in range(1, 8):
        cmds += r.run(1, "scroll", at=(0.5, 0.4 - 0.01 * i))  # hand moves up
    dy, _ = _wheel(cmds)
    assert dy < -100  # content follows the hand up = scroll down


def test_invert_scroll():
    s = Settings()
    s.scroll.invert = True
    r = Rig(s).engaged()
    start_scroll(r)
    dy, _ = scrolled(r, 10, at=(0.5, 0.3))
    assert dy < 0


# --- swipe ------------------------------------------------------------------------

def test_three_finger_swipe_fires_once():
    r = Rig().engaged()
    r.run(2, "three")
    cmds = []
    for i in range(1, 10):
        cmds += r.run(1, "three", at=(0.5 + 0.03 * i, 0.4))
    cmds += r.run(10, "three", at=(0.5, 0.4))  # the return stroke
    keys = [c.combo for c in cmds if c.kind == "key"]
    assert keys == ["cmd+["]  # swipe right = back


def test_slow_drift_is_not_a_swipe():
    r = Rig().engaged()
    r.run(2, "three")
    cmds = []
    for i in range(60):
        cmds += r.run(1, "three", at=(0.5 + 0.002 * i, 0.4))
    assert not [c for c in cmds if c.kind == "key"]


def test_swipe_up_mission_control():
    r = Rig().engaged()
    r.run(2, "three")
    cmds = []
    for i in range(1, 10):
        cmds += r.run(1, "three", at=(0.5, 0.45 - 0.03 * i))
    assert [c.combo for c in cmds if c.kind == "key"] == ["ctrl+up"]


# --- pause -------------------------------------------------------------------------

def test_pause_releases_button_and_ignores_hand():
    r = Rig().engaged()
    start_drag(r)
    assert r.engine.button_down
    cmds = r.engine.set_paused(True)
    assert kinds(cmds) == ["up"]
    out = r.frame("pinch")
    assert out.cursor is None and out.commands == []
    r.engine.set_paused(False)
    r.engaged()


def test_relative_mode_clutch_with_fist():
    r = Rig(mode="relative").engaged()
    x0 = r.out.cursor[0]
    r.run(10, "open", at=(0.6, 0.4))
    x1 = r.out.cursor[0]
    assert x1 > x0 + 100
    r.run(5, "fist", at=(0.6, 0.4))
    r.run(10, "fist", at=(0.4, 0.4))  # re-centre the hand while clutched
    r.run(5, "open", at=(0.4, 0.4))
    assert r.out.cursor[0] == pytest.approx(x1, abs=2.0)


def test_tracking_dropout_mid_pinch_does_not_click():
    from axis.gestures import PoseClassifier

    r = Rig().engaged()
    c = PoseClassifier()
    cmds = []

    def feed(f):
        r.t += DT
        out = r.engine.update(r.t, f, c.update(f))
        cmds.extend(out.commands)

    for _ in range(4):
        feed(features("pinch"))
    for _ in range(2):  # MediaPipe loses the hand for two frames
        feed(None)
    for _ in range(4):
        feed(features("pinch"))
    assert cmds == []
    for _ in range(3):
        feed(features("open"))
    assert [c_.kind for c_ in cmds] == ["click"]


def test_reacquired_hand_with_unknown_pose_holds_the_drag():
    r = Rig().engaged()
    start_drag(r)
    assert r.engine.button_down
    r.t += DT
    out = r.engine.update(r.t, features("pinch"), PoseReading(pose="none"))
    assert out.commands == [] and r.engine.button_down
