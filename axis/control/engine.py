"""Interaction engine: debounced poses → cursor target + OS commands.

Pure logic: no Quartz, no camera. ``Engine.update`` takes one frame's hand
features and pose and returns where the cursor should be plus any button,
wheel or key commands. ``axis/macos/events.py`` performs them.

Gestures
    open hand        move the pointer
    pinch (index)    quick pinch = click; two quick pinches = double click;
                     pinch + move a few cm = press and drag (jitter and
                     the opening of a pinch never count as movement)
    pinch (middle)   right click
    V (two fingers)  scroll ("joystick": offset from where the V settled
                     sets direction and speed, posted as a smooth 120 Hz
                     wheel stream; "drag": content follows the hand)
    three fingers    swipe left/right/up/down → configurable shortcut
    fist             freeze the pointer (relative mode: clutch)

The cursor is locked while a click pinch is held (until the hand travels
far enough to mean a drag) and for a moment after it releases, so the click
lands exactly where you aimed. As the thumb approaches a fingertip the
pointer slows down for precise aiming.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from axis.control.pointer import Pointer, Rect
from axis.gestures.features import HandFeatures
from axis.gestures.poses import FIST, NONE, PINCH, PINCH_MIDDLE, SCROLL, THREE, PoseReading
from axis.settings import Settings

IDLE = "idle"
HOVER = "hover"
PINCHING = "pinch"
DRAG = "drag"
RIGHT = "right_click"
SCROLLING = "scroll"
SWIPE = "swipe"
FROZEN = "frozen"
PAUSED = "paused"


@dataclass
class Command:
    kind: str                 # "click" | "down" | "up" | "scroll" | "key"
    button: str = "left"
    x: float = 0.0
    y: float = 0.0
    count: int = 1
    dx: float = 0.0           # scroll: horizontal wheel px (+ = left)
    dy: float = 0.0           # scroll: vertical wheel px (+ = up)
    combo: str = ""
    label: str = ""


@dataclass
class Output:
    state: str
    cursor: Optional[Tuple[float, float]]  # None → leave the cursor alone
    commands: List[Command] = field(default_factory=list)
    gain: float = 1.0
    scroll_velocity: Tuple[float, float] = (0.0, 0.0)  # hand-space px/s (+y = down)
    # Joystick scrolling: wheel speed in px/s (dx + = left, dy + = up) that the
    # cursor driver posts continuously until the next frame updates it.
    wheel: Tuple[float, float] = (0.0, 0.0)


def _speed_curve(
    v: float, deadzone: float, rng: float, max_speed: float, curve: float, min_speed: float = 0.0
) -> float:
    a = abs(v) - deadzone
    if a <= 0:
        return 0.0
    u = min(a / max(rng, 1e-6), 1.0)
    return math.copysign(min_speed + (max_speed - min_speed) * (u ** curve), v)


class Engine:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        bounds: Optional[Rect] = None,
        cursor_provider: Optional[Callable[[], Tuple[float, float]]] = None,
        double_click_s: float = 0.5,
    ):
        self.s = settings or Settings()
        self.pointer = Pointer(self.s.pointer, bounds)
        self._cursor_provider = cursor_provider
        self.double_click_s = double_click_s
        self.state = IDLE
        self.engaged = False
        self.paused = False
        self.button_down = False
        self._engage_frames = 0
        self._drop_since: Optional[float] = None
        self._last_seen = -1e9
        self._release_until = -1e9
        self._last_click_t = -1e9
        self._last_click_pos = (0.0, 0.0)
        self._last_click_count = 0
        self._anchor = np.zeros(2)
        self._anchor_palm = 1.0
        self._pinch_t0 = 0.0
        self._pinch_ema = np.zeros(2)
        self._drag_moving = False
        self._scroll_t = 0.0
        self._scroll_prev: Optional[Tuple[float, float]] = None
        self._scroll_v = (0.0, 0.0)
        self._scroll_t0 = 0.0
        self._scroll_off = np.zeros(2)
        self._wheel = (0.0, 0.0)
        self._swipe_hist: deque = deque()
        self._swipe_fired = False
        self.last_action = ""

    # --- public controls --------------------------------------------------

    def set_paused(self, paused: bool) -> List[Command]:
        cmds: List[Command] = []
        self.paused = paused
        if paused:
            self._release_button(cmds)
            self.engaged = False
            self.state = PAUSED
            self.pointer.reset()
        else:
            self.state = IDLE
        return cmds

    def reset(self) -> List[Command]:
        """Drop control (releasing any held button); the hand re-engages."""
        cmds: List[Command] = []
        self._disengage(cmds)
        return cmds

    # --- helpers ----------------------------------------------------------

    def _release_button(self, cmds: List[Command]) -> None:
        if self.button_down:
            x, y = self.pointer.pos
            cmds.append(Command("up", "left", x, y, label="Drop"))
            self.button_down = False

    def _disengage(self, cmds: List[Command]) -> None:
        self._release_button(cmds)
        self.engaged = False
        self.state = IDLE
        self._engage_frames = 0
        self._drop_since = None
        self.pointer.reset()

    def _travel(self, f: HandFeatures) -> np.ndarray:
        return (f.palm_center_px - self._anchor) / max(self._anchor_palm, 1e-6)

    def _pinch_travel(self, t: float, f: HandFeatures) -> float:
        """How far a held pinch has deliberately moved, in palm lengths.

        A hand held in the air is never still, so a click must survive
        jitter. Travel is measured on a smoothed palm position (jitter
        averages out; a real drag keeps going one way), ignored while the
        fingers are only loosely together (opening a pinch shifts the
        knuckles), and re-anchored during the first ``drag_delay_ms`` so
        the jerk of the pinch closing does not count.
        """
        pin = self.s.pinch
        if f.pinch_index <= pin.enter:
            palm = np.asarray(f.palm_center_px, dtype=float)
            self._pinch_ema += pin.travel_smoothing * (palm - self._pinch_ema)
        if t - self._pinch_t0 < pin.drag_delay_ms / 1000.0:
            self._anchor = self._pinch_ema.copy()
            return 0.0
        return float(np.linalg.norm(self._pinch_ema - self._anchor)) / max(self._anchor_palm, 1e-6)

    def _set_anchor(self, f: HandFeatures) -> None:
        self._anchor = np.array(f.palm_center_px, dtype=float)
        self._anchor_palm = f.palm_px

    def _click(self, t: float, button: str, cmds: List[Command]) -> None:
        x, y = self.pointer.pos
        count = 1
        if (
            button == "left"
            and t - self._last_click_t <= self.double_click_s
            and math.hypot(x - self._last_click_pos[0], y - self._last_click_pos[1])
            <= self.s.pinch.double_click_px
        ):
            count = min(self._last_click_count + 1, 3)
        labels = {1: "Click", 2: "Double click", 3: "Triple click"}
        label = "Right click" if button == "right" else labels[count]
        cmds.append(Command("click", button, x, y, count, label=label))
        self.last_action = label
        if button == "left":
            self._last_click_t = t
            self._last_click_pos = (x, y)
            self._last_click_count = count

    def _gain(self, t: float, f: HandFeatures) -> float:
        if self.state in (PINCHING, RIGHT, SCROLLING, SWIPE, FROZEN):
            return 0.0
        if self.state == DRAG:
            return 1.0 if self._drag_moving else 0.0
        if t < self._release_until:
            return 0.0
        ramp = min(1.0, (t - self._release_until) / 0.15)
        p = self.s.pointer
        closest = min(f.pinch_index, f.pinch_middle)
        span = max(p.precision_start - self.s.pinch.enter, 1e-6)
        prox = min(max((p.precision_start - closest) / span, 0.0), 1.0)
        return min(ramp, 1.0 - p.precision * prox)

    # --- per-frame --------------------------------------------------------

    def update(self, t: float, f: Optional[HandFeatures], reading: PoseReading) -> Output:
        cmds: List[Command] = []
        if self.paused:
            return Output(PAUSED, None, cmds, 0.0)
        eng = self.s.engage

        if f is None:
            gap = t - self._last_seen
            if self.engaged:
                self.pointer.reset()
                if self.button_down and gap >= eng.drag_lost_ms / 1000.0:
                    self._release_button(cmds)
                    self.state = HOVER
                if not self.button_down and gap >= eng.lost_ms / 1000.0:
                    self._disengage(cmds)
            else:
                self._engage_frames = 0
            return Output(self.state, None, cmds, 0.0)
        self._last_seen = t

        if not self.engaged:
            self._engage_frames = self._engage_frames + 1 if f.upright >= eng.min_upright else 0
            if self._engage_frames < max(eng.frames, 1):
                return Output(IDLE, None, cmds, 0.0)
            self.engaged = True
            self.state = HOVER
            self._drop_since = None
            self.pointer.reset()
            if not self.pointer.absolute and self._cursor_provider is not None:
                try:
                    self.pointer.place(*self._cursor_provider())
                except Exception:
                    pass
            self.pointer.update(f.palm_xy, t, 0.0)
            if self.pointer.absolute:
                self.pointer.snap_to_target()
            return Output(self.state, self.pointer.pos, cmds, 0.0)

        if f.upright < eng.drop_upright and not self.button_down:
            if self._drop_since is None:
                self._drop_since = t
            elif t - self._drop_since >= eng.drop_ms / 1000.0:
                self._disengage(cmds)
                return Output(IDLE, None, cmds, 0.0)
        else:
            self._drop_since = None

        self._step(t, f, reading.pose, cmds)
        gain = self._gain(t, f)
        self.pointer.update(f.palm_xy, t, gain)
        if self.state != SCROLLING:
            self._scroll_v = self._wheel = (0.0, 0.0)
        return Output(self.state, self.pointer.pos, cmds, gain, self._scroll_v, self._wheel)

    # --- state machine ------------------------------------------------------

    def _step(self, t: float, f: HandFeatures, pose: str, cmds: List[Command]) -> None:
        pin = self.s.pinch
        s = self.state
        if pose == NONE:
            return  # pose unknown (hand just re-acquired): hold the current gesture
        if s == PINCHING:
            if pose == PINCH:
                moved = self._pinch_travel(t, f)
                held = t - self._pinch_t0
                dragging = moved >= pin.drag_start
                holding = pin.hold_ms > 0 and held >= pin.hold_ms / 1000.0
                if dragging or holding:
                    x, y = self.pointer.pos
                    cmds.append(Command("down", "left", x, y, label="Drag"))
                    self.last_action = "Drag"
                    self.button_down = True
                    self._drag_moving = dragging
                    self._last_click_t = -1e9
                    self.state = DRAG
                return
            if pose == FIST:
                self.state = FROZEN  # fist cancels a pending click
                return
            self._click(t, "left", cmds)
            self._release_until = t + pin.release_lock_ms / 1000.0
            self.state = HOVER
        elif s == DRAG:
            if pose == PINCH:
                if not self._drag_moving and self._pinch_travel(t, f) >= pin.drag_start:
                    self._drag_moving = True
                return
            self._release_button(cmds)
            self.last_action = "Drop"
            self._release_until = t + pin.release_lock_ms / 1000.0
            self.state = HOVER
        elif s == RIGHT:
            if pose == PINCH_MIDDLE:
                return
            self._release_until = t + pin.release_lock_ms / 1000.0
            self.state = HOVER
        elif s == SCROLLING:
            if pose == SCROLL:
                self._scroll(t, f, cmds)
                return
            self._scroll_v = self._wheel = (0.0, 0.0)
            self._release_until = t + 0.12
            self.state = HOVER
        elif s == SWIPE:
            if pose == THREE:
                self._swipe(t, f, cmds)
                return
            self.state = HOVER
        elif s == FROZEN:
            if pose == FIST:
                return
            self.state = HOVER

        # Entering a gesture from hover.
        if pose == PINCH:
            self.state = PINCHING
            self._pinch_t0 = t
            self._set_anchor(f)
            self._pinch_ema = self._anchor.copy()
        elif pose == PINCH_MIDDLE:
            self._click(t, "right", cmds)
            self.state = RIGHT
        elif pose == SCROLL:
            self.state = SCROLLING
            self._set_anchor(f)
            self._scroll_t = self._scroll_t0 = t
            self._scroll_prev = None
            self._scroll_off = np.zeros(2)
            self._scroll_v = self._wheel = (0.0, 0.0)
        elif pose == THREE:
            self.state = SWIPE
            self._swipe_hist.clear()
            self._swipe_hist.append((t, np.array(f.palm_center_px, dtype=float)))
            self._swipe_fired = False
        elif pose == FIST:
            self.state = FROZEN
        else:
            self.state = HOVER

    def _scroll(self, t: float, f: HandFeatures, cmds: List[Command]) -> None:
        sc = self.s.scroll
        dt = min(max(t - self._scroll_t, 0.0), 0.1)
        self._scroll_t = t
        sign = -1.0 if sc.invert else 1.0
        if sc.mode == "drag":
            mx, my = self.pointer.map_zone(*f.palm_xy)
            prev, self._scroll_prev = self._scroll_prev, (mx, my)
            if prev is None:
                return
            wy = (my - prev[1]) * sc.drag_gain * sign
            wx = (mx - prev[0]) * sc.drag_gain * sign if sc.horizontal else 0.0
            if abs(wx) > abs(wy):
                wy = 0.0
            else:
                wx = 0.0
            self._scroll_v = (wx / max(dt, 1e-3), wy / max(dt, 1e-3))
        else:
            if t - self._scroll_t0 < sc.settle_ms / 1000.0:
                # Curling ring + pinky into the V shifts the palm; let the start
                # point follow until the pose has settled so that does not scroll.
                self._set_anchor(f)
                self._scroll_off = np.zeros(2)
                return
            # Smooth the offset so hand tremor neither scrolls nor jitters speed.
            tau = sc.smoothing_ms / 1000.0
            a = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
            self._scroll_off += a * (self._travel(f) - self._scroll_off)
            d = self._scroll_off
            curve = (sc.deadzone, sc.range, sc.max_speed, sc.curve, sc.min_speed)
            vy = _speed_curve(float(d[1]), *curve)
            vx = _speed_curve(float(d[0]), *curve) if sc.horizontal else 0.0
            # Keep to one axis unless the hand is clearly diagonal.
            if abs(vx) < 0.5 * abs(vy):
                vx = 0.0
            elif abs(vy) < 0.5 * abs(vx):
                vy = 0.0
            self._scroll_v = (vx, vy)
            # Hand above the anchor → scroll up (wheel +); right → reveal right (wheel −).
            self._wheel = (-vx * sign, -vy * sign)
            if vx or vy:
                self.last_action = "Scroll"
            return
        if abs(wx) + abs(wy) > 0.0:
            cmds.append(Command("scroll", dx=wx, dy=wy, label="Scroll"))
            self.last_action = "Scroll"

    def _swipe(self, t: float, f: HandFeatures, cmds: List[Command]) -> None:
        sw = self.s.swipe
        pos = np.array(f.palm_center_px, dtype=float)
        self._swipe_hist.append((t, pos))
        while self._swipe_hist and t - self._swipe_hist[0][0] > sw.window_ms / 1000.0:
            self._swipe_hist.popleft()
        if self._swipe_fired or len(self._swipe_hist) < 2:
            return
        d = (pos - self._swipe_hist[0][1]) / max(f.palm_px, 1e-6)
        dx, dy = float(d[0]), float(d[1])
        name = ""
        if abs(dx) >= sw.distance and abs(dx) > 1.5 * abs(dy):
            name = "swipe_right" if dx > 0 else "swipe_left"
        elif abs(dy) >= sw.distance * 0.85 and abs(dy) > 1.5 * abs(dx):
            name = "swipe_down" if dy > 0 else "swipe_up"
        if name:
            self._swipe_fired = True
            combo = self.s.actions.get(name, "")
            label = name.replace("_", " ").title()
            if combo:
                cmds.append(Command("key", combo=combo, label=f"{label} ({combo})"))
            self.last_action = label


__all__ = [
    "Command",
    "DRAG",
    "Engine",
    "FROZEN",
    "HOVER",
    "IDLE",
    "Output",
    "PAUSED",
    "PINCHING",
    "RIGHT",
    "SCROLLING",
    "SWIPE",
]
