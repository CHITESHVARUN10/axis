"""Quartz output and the cursor driver, against a fake Quartz module."""

import time
from types import SimpleNamespace

import pytest

from axis.control import Command
from axis.macos.events import CursorDriver, MacOutput, parse_combo


class FakeQuartz:
    kCGEventSourceStateHIDSystemState = 1
    kCGHIDEventTap = 0
    kCGEventMouseMoved = "moved"
    kCGEventLeftMouseDragged = "ldragged"
    kCGEventLeftMouseDown = "ldown"
    kCGEventLeftMouseUp = "lup"
    kCGEventRightMouseDown = "rdown"
    kCGEventRightMouseUp = "rup"
    kCGMouseButtonLeft = 0
    kCGMouseButtonRight = 1
    kCGMouseEventDeltaX = "dx"
    kCGMouseEventDeltaY = "dy"
    kCGMouseEventClickState = "clicks"
    kCGScrollEventUnitPixel = "px"
    kCGEventFlagMaskCommand = 1 << 20
    kCGEventFlagMaskControl = 1 << 18
    kCGEventFlagMaskShift = 1 << 17
    kCGEventFlagMaskAlternate = 1 << 19
    kCGEventFlagMaskSecondaryFn = 1 << 23

    def __init__(self):
        self.posted = []
        self.warped = False

    def CGEventSourceCreate(self, state):
        return "src"

    def CGEventSourceSetLocalEventsSuppressionInterval(self, src, s):
        self.suppression = s

    def CGEventCreate(self, src):
        return "loc"

    def CGEventGetLocation(self, ev):
        return SimpleNamespace(x=10.0, y=20.0)

    def CGEventCreateMouseEvent(self, src, kind, pos, btn):
        return {"type": kind, "pos": tuple(pos), "btn": btn, "fields": {}}

    def CGEventSetIntegerValueField(self, ev, field, value):
        ev["fields"][field] = value

    def CGEventCreateScrollWheelEvent(self, src, unit, n, wy, wx):
        return {"type": "scroll", "wy": wy, "wx": wx}

    def CGEventCreateKeyboardEvent(self, src, code, down):
        return {"type": "key", "code": code, "down": down}

    def CGEventSetFlags(self, ev, flags):
        ev["flags"] = flags

    def CGEventPost(self, tap, ev):
        self.posted.append(ev)

    def CGWarpMouseCursorPosition(self, pos):  # must never be used
        self.warped = True


@pytest.fixture
def q():
    return FakeQuartz()


def types(q):
    return [e["type"] for e in q.posted]


def test_move_posts_mouse_moved_with_deltas_and_no_warp(q):
    out = MacOutput(q)
    out.move(30, 50)
    ev = q.posted[-1]
    assert ev["type"] == "moved" and ev["pos"] == (30, 50)
    assert ev["fields"] == {"dx": 20, "dy": 30}
    assert not q.warped
    assert q.suppression == 0.0


def test_moves_while_button_down_are_drags(q):
    out = MacOutput(q)
    out.button(True, "left", 10, 20)
    out.move(40, 20)
    out.button(False, "left", 40, 20)
    out.move(50, 20)
    assert types(q) == ["ldown", "ldragged", "lup", "moved"]


def test_double_click_carries_click_state(q):
    out = MacOutput(q)
    out.perform(Command("click", "left", 10, 20, count=1))
    out.perform(Command("click", "left", 10, 20, count=2))
    clicks = [(e["type"], e["fields"]["clicks"]) for e in q.posted]
    assert clicks == [("ldown", 1), ("lup", 1), ("ldown", 2), ("lup", 2)]


def test_click_moves_to_aim_point_first(q):
    out = MacOutput(q)
    out.perform(Command("click", "right", 300, 400))
    assert types(q) == ["moved", "rdown", "rup"]
    assert q.posted[1]["pos"] == (300, 400)


def test_scroll_carries_fractional_pixels(q):
    out = MacOutput(q)
    for _ in range(4):
        out.scroll(0.0, 0.4)
    assert [e["wy"] for e in q.posted] == [1]
    out.scroll(0.0, -2.5)  # direction flip drops the stale remainder
    assert q.posted[-1]["wy"] == -2


def test_key_combo(q):
    out = MacOutput(q)
    out.key("cmd+[")
    assert [(e["code"], e["down"], e["flags"]) for e in q.posted] == [
        (33, True, 1 << 20), (33, False, 1 << 20)]


def test_parse_combo_errors():
    assert parse_combo("ctrl+up") == (126, ["kCGEventFlagMaskControl"])
    with pytest.raises(ValueError):
        parse_combo("hyper+x")
    with pytest.raises(ValueError):
        parse_combo("cmd+nope")


def test_driver_synchronous_order(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=0, tau_ms=0)
    d.set_target((100, 100))
    d.submit(Command("down", "left", 100, 100))
    d.set_target((150, 100))
    d.submit(Command("up", "left", 150, 100))
    assert types(q) == ["moved", "ldown", "ldragged", "lup"]


def test_driver_thread_glides_to_target(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=200, tau_ms=10)
    d.start()
    try:
        d.set_target((210, 20))
        time.sleep(0.25)
    finally:
        d.stop()
    xs = [e["pos"][0] for e in q.posted if e["type"] == "moved"]
    assert len(xs) > 3  # several intermediate positions, not one jump
    assert xs == sorted(xs)
    assert xs[-1] == pytest.approx(210, abs=0.5)


def test_driver_stop_releases_held_button(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=0)
    d.submit(Command("down", "left", 10, 20))
    d.stop()
    assert types(q)[-1] == "lup"


def _wheel_px(q):
    return sum(e["wy"] for e in q.posted if e["type"] == "scroll")


def test_wheel_stream_is_smooth_and_matches_the_speed(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=0)
    d.set_wheel(0.0, 600.0)  # 600 px/s up
    for _ in range(120):     # 1 s of 120 Hz ticks
        d._tick_wheel(1 / 120)
    events = [e["wy"] for e in q.posted if e["type"] == "scroll"]
    assert len(events) > 100                  # a steady stream, not a few big jumps
    assert max(events) <= 6                   # ≈5 px per tick
    assert 520 <= _wheel_px(q) <= 610         # eases in, then holds the speed


def test_wheel_stops_when_set_to_zero_or_not_refreshed(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=0)
    d.set_wheel(0.0, 600.0)
    for _ in range(30):
        d._tick_wheel(1 / 120)
    d.set_wheel(0.0, 0.0)
    for _ in range(30):
        d._tick_wheel(1 / 120)
    n = len(q.posted)
    d._tick_wheel(1 / 120)
    assert len(q.posted) == n                 # eased to a stop within 0.25 s

    d.set_wheel(0.0, 600.0)
    d._wheel_t -= 1.0                         # the camera stalled: no refresh for 1 s
    for _ in range(30):
        d._tick_wheel(1 / 120)
    n = len(q.posted)
    d._tick_wheel(1 / 120)
    assert len(q.posted) == n


def test_hand_lost_stops_the_wheel_at_once(q):
    out = MacOutput(q)
    d = CursorDriver(out, hz=0)
    d.set_wheel(0.0, 600.0)
    d._tick_wheel(1 / 120)
    d.set_target(None)
    n = len(q.posted)
    d._tick_wheel(1 / 120)
    assert len(q.posted) == n
