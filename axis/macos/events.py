"""Quartz event output + a high-rate cursor driver thread.

``MacOutput`` posts real CGEvents:
  - moves are posted as mouse-moved / left-mouse-dragged events with delta
    fields filled in. No CGWarpMouseCursorPosition: warping suppresses real
    mouse/trackpad input for 250 ms and confuses apps that read deltas.
  - clicks carry kCGMouseEventClickState, so a second quick pinch is a
    real double-click (the click count apps check), not two single clicks.
  - scrolls are pixel-unit wheel events with a fractional residue carry.
  - keyboard shortcuts ("cmd+[", "ctrl+up") for swipe actions.

``CursorDriver`` runs at ~120 Hz and glides the cursor toward the latest
target. Camera frames arrive at 30 fps; without it the pointer visibly
steps on 60–120 Hz displays. Button, wheel and key commands go through the
same thread, so their order relative to moves is preserved.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from typing import Optional, Tuple

from axis.control.engine import Command

KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
    "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
    "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
    "delete": 51, "backspace": 51, "escape": 53, "esc": 53,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98,
    "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
    "home": 115, "pageup": 116, "forwarddelete": 117, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
}

MODIFIER_NAMES = {
    "cmd": "kCGEventFlagMaskCommand",
    "command": "kCGEventFlagMaskCommand",
    "ctrl": "kCGEventFlagMaskControl",
    "control": "kCGEventFlagMaskControl",
    "alt": "kCGEventFlagMaskAlternate",
    "opt": "kCGEventFlagMaskAlternate",
    "option": "kCGEventFlagMaskAlternate",
    "shift": "kCGEventFlagMaskShift",
    "fn": "kCGEventFlagMaskSecondaryFn",
}


def parse_combo(combo: str) -> Tuple[int, list]:
    """"cmd+shift+]" → (keycode, [modifier constant names]). Raises ValueError."""
    parts = [p.strip().lower() for p in combo.replace(" ", "").split("+") if p.strip()]
    if not parts and "+" in combo:
        parts = ["+"]
    if not parts:
        raise ValueError("empty shortcut")
    key = parts[-1]
    mods = []
    for m in parts[:-1]:
        if m not in MODIFIER_NAMES:
            raise ValueError(f"unknown modifier {m!r} in {combo!r}")
        mods.append(MODIFIER_NAMES[m])
    if key not in KEYCODES:
        raise ValueError(f"unknown key {key!r} in {combo!r}")
    return KEYCODES[key], mods


def _quartz():
    import Quartz

    return Quartz


class MacOutput:
    """Posts CGEvents. Not thread-safe: drive it from one thread."""

    def __init__(self, quartz=None):
        self.Q = quartz or _quartz()
        Q = self.Q
        self.src = Q.CGEventSourceCreate(Q.kCGEventSourceStateHIDSystemState)
        try:
            # Don't freeze the user's real mouse after each synthetic event.
            Q.CGEventSourceSetLocalEventsSuppressionInterval(self.src, 0.0)
        except Exception:
            pass
        self.pos = self.cursor_position()
        self.left_down = False
        self._res_x = 0.0
        self._res_y = 0.0

    def cursor_position(self) -> Tuple[float, float]:
        Q = self.Q
        try:
            loc = Q.CGEventGetLocation(Q.CGEventCreate(None))
            return float(loc.x), float(loc.y)
        except Exception:
            return getattr(self, "pos", (0.0, 0.0))

    def _post(self, ev) -> None:
        self.Q.CGEventPost(self.Q.kCGHIDEventTap, ev)

    def move(self, x: float, y: float) -> None:
        Q = self.Q
        kind = Q.kCGEventLeftMouseDragged if self.left_down else Q.kCGEventMouseMoved
        ev = Q.CGEventCreateMouseEvent(self.src, kind, (x, y), Q.kCGMouseButtonLeft)
        Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventDeltaX, int(round(x - self.pos[0])))
        Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventDeltaY, int(round(y - self.pos[1])))
        self._post(ev)
        self.pos = (x, y)

    def button(self, down: bool, button: str, x: float, y: float, count: int = 1) -> None:
        Q = self.Q
        if button == "right":
            kind = Q.kCGEventRightMouseDown if down else Q.kCGEventRightMouseUp
            btn = Q.kCGMouseButtonRight
        else:
            kind = Q.kCGEventLeftMouseDown if down else Q.kCGEventLeftMouseUp
            btn = Q.kCGMouseButtonLeft
            self.left_down = down
        ev = Q.CGEventCreateMouseEvent(self.src, kind, (x, y), btn)
        Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventClickState, max(int(count), 1))
        self._post(ev)
        self.pos = (x, y)

    def click(self, button: str, x: float, y: float, count: int = 1) -> None:
        self.button(True, button, x, y, count)
        self.button(False, button, x, y, count)

    def scroll(self, dx: float, dy: float) -> None:
        def carry(value: float, res: float) -> Tuple[int, float]:
            if value and res and (value > 0) != (res > 0):
                res = 0.0  # direction flip: drop the stale remainder
            total = res + value
            whole = int(total)
            return whole, total - whole

        wy, self._res_y = carry(float(dy), self._res_y)
        wx, self._res_x = carry(float(dx), self._res_x)
        if wx == 0 and wy == 0:
            return
        Q = self.Q
        ev = Q.CGEventCreateScrollWheelEvent(self.src, Q.kCGScrollEventUnitPixel, 2, wy, wx)
        self._post(ev)

    def key(self, combo: str) -> None:
        Q = self.Q
        code, mods = parse_combo(combo)
        flags = 0
        for name in mods:
            flags |= int(getattr(Q, name))
        for down in (True, False):
            ev = Q.CGEventCreateKeyboardEvent(self.src, code, down)
            Q.CGEventSetFlags(ev, flags)
            self._post(ev)

    def perform(self, cmd: Command) -> None:
        if cmd.kind in ("click", "down", "up"):
            if (cmd.x, cmd.y) != self.pos:
                self.move(cmd.x, cmd.y)
            if cmd.kind == "click":
                self.click(cmd.button, cmd.x, cmd.y, cmd.count)
            else:
                self.button(cmd.kind == "down", cmd.button, cmd.x, cmd.y, cmd.count)
        elif cmd.kind == "scroll":
            self.scroll(cmd.dx, cmd.dy)
        elif cmd.kind == "key":
            try:
                self.key(cmd.combo)
            except ValueError as e:
                print(f"[actions] {e}")


class CursorDriver:
    """Glides the cursor to the latest target at ``hz``; runs commands in order.

    It also posts the joystick scroll as a steady wheel stream: the camera
    updates the speed ~30-60 times a second, the driver eases between those
    updates and emits a small wheel event every tick, so pages glide instead
    of jumping a frame's worth at a time. A speed that is not refreshed within
    ``WHEEL_TIMEOUT_S`` stops, so a stalled camera can never leave it running.

    ``hz <= 0`` runs synchronously on the caller's thread (used by tests).
    """

    WHEEL_TIMEOUT_S = 0.25
    WHEEL_TAU_S = 0.045

    def __init__(self, out: MacOutput, hz: float = 120.0, tau_ms: float = 14.0):
        self.out = out
        self.hz = float(hz)
        self.tau = max(tau_ms, 0.0) / 1000.0
        self._lock = threading.Lock()
        self._target: Optional[Tuple[float, float]] = None
        self._cur: Optional[Tuple[float, float]] = None
        self._wheel_target = (0.0, 0.0)
        self._wheel = (0.0, 0.0)
        self._wheel_t = 0.0
        self._queue: "queue.Queue[Command]" = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.errors = 0

    # --- caller API ------------------------------------------------------

    def start(self) -> None:
        if self.hz <= 0 or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="axis-cursor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._drain()
        if self.out.left_down:
            x, y = self.out.pos
            self._safe(lambda: self.out.button(False, "left", x, y))

    def set_target(self, pos: Optional[Tuple[float, float]]) -> None:
        with self._lock:
            if pos is None:
                self._target = None
                self._cur = None
                self._wheel_target = self._wheel = (0.0, 0.0)  # hand gone: stop everything
                return
            if self._target is None:
                self._cur = self.out.cursor_position() if self.tau > 0 else pos
            self._target = (float(pos[0]), float(pos[1]))
        if self.hz <= 0:
            self._tick(1.0)

    def set_wheel(self, vx: float, vy: float) -> None:
        """Scroll continuously at (vx, vy) px/s (+x = left, +y = up)."""
        with self._lock:
            self._wheel_target = (float(vx), float(vy))
            self._wheel_t = time.perf_counter()

    def submit(self, cmd: Command) -> None:
        self._queue.put(cmd)
        if self.hz <= 0:
            self._drain()

    # --- driver thread -----------------------------------------------------

    def _safe(self, fn) -> None:
        try:
            fn()
        except Exception as e:  # never let one bad event kill the thread
            self.errors += 1
            if self.errors <= 3:
                print(f"[cursor] event failed: {e!r}")

    def _drain(self) -> None:
        while True:
            try:
                cmd = self._queue.get_nowait()
            except queue.Empty:
                return
            if cmd.kind in ("click", "down", "up"):
                with self._lock:
                    self._cur = (cmd.x, cmd.y)  # land exactly on the aim point
            self._safe(lambda c=cmd: self.out.perform(c))

    def _tick_wheel(self, dt: float) -> None:
        with self._lock:
            if time.perf_counter() - self._wheel_t > self.WHEEL_TIMEOUT_S:
                self._wheel_target = (0.0, 0.0)
            (tx, ty), (vx, vy) = self._wheel_target, self._wheel
            a = 1.0 - math.exp(-dt / self.WHEEL_TAU_S)
            vx += (tx - vx) * a
            vy += (ty - vy) * a
            if tx == 0.0 and abs(vx) < 5.0:
                vx = 0.0
            if ty == 0.0 and abs(vy) < 5.0:
                vy = 0.0
            self._wheel = (vx, vy)
        if vx or vy:
            self._safe(lambda: self.out.scroll(vx * dt, vy * dt))

    def _tick(self, dt: float) -> None:
        self._drain()
        self._tick_wheel(dt)
        with self._lock:
            target, cur = self._target, self._cur
            if target is None:
                return
            if cur is None or self.tau <= 0:
                cur = target
            else:
                a = 1.0 - math.exp(-dt / self.tau)
                cur = (cur[0] + (target[0] - cur[0]) * a, cur[1] + (target[1] - cur[1]) * a)
                if math.hypot(target[0] - cur[0], target[1] - cur[1]) < 0.3:
                    cur = target
            self._cur = cur
        px, py = self.out.pos
        if math.hypot(cur[0] - px, cur[1] - py) >= 0.35:
            self._safe(lambda: self.out.move(cur[0], cur[1]))

    def _loop(self) -> None:
        period = 1.0 / self.hz
        last = time.perf_counter()
        next_t = last
        while self._running:
            now = time.perf_counter()
            self._tick(min(now - last, 0.05))
            last = now
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()


__all__ = ["CursorDriver", "KEYCODES", "MacOutput", "parse_combo"]
