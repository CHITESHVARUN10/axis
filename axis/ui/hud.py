"""Preview window: camera feed + what the recognizer sees, at a glance.

Shows the hand skeleton (fingertips green when extended), the thumb–index
pinch distance against its click thresholds, the active zone that maps to
the screen, the scroll joystick, the current state, the last action, and
frame rate / processing time. Press H for the gesture cheat sheet.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from axis.control.engine import (
    DRAG,
    FROZEN,
    HOVER,
    IDLE,
    PAUSED,
    PINCHING,
    RIGHT,
    SCROLLING,
    SWIPE,
    Engine,
    Output,
)
from axis.gestures.features import HandFeatures
from axis.gestures.poses import PoseReading
from axis.settings import Settings

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# BGR
WHITE = (245, 245, 245)
GRAY = (150, 150, 150)
DARK = (28, 28, 28)
GREEN = (110, 210, 90)
RED = (80, 80, 235)
STATE_COLORS = {
    IDLE: (160, 160, 160),
    HOVER: (110, 210, 90),
    PINCHING: (255, 170, 60),
    DRAG: (255, 120, 40),
    RIGHT: (200, 120, 255),
    SCROLLING: (220, 110, 210),
    SWIPE: (40, 170, 255),
    FROZEN: (40, 215, 255),
    PAUSED: (80, 80, 235),
}
STATE_TEXT = {
    IDLE: "Raise your hand",
    HOVER: "Moving",
    PINCHING: "Pinch",
    DRAG: "Dragging",
    RIGHT: "Right click",
    SCROLLING: "Scrolling",
    SWIPE: "Swipe",
    FROZEN: "Frozen",
    PAUSED: "Paused  (space to resume)",
}

HELP_LINES = [
    "GESTURES",
    "Open hand ............ move the cursor",
    "Pinch thumb+index .... click  (twice = double click)",
    "Pinch + move ......... drag, release to drop",
    "Pinch thumb+middle ... right click",
    "V (index+middle) ..... scroll: move away from start point",
    "Three fingers + flick  swipe: back / forward / Mission Control",
    "Fist ................. freeze the cursor",
    "Lower your hand ...... release control (keep typing)",
    "",
    "KEYS (preview focused)",
    "space pause   m abs/rel mode   h help   q quit",
]

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, text, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


class Hud:
    def __init__(self, settings: Settings, width: int = 560, window: str = "Axis"):
        self.s = settings
        self.width = width
        self.window = window
        self.show_help = False
        self._toast = ""
        self._toast_t = 0.0
        self._opened = False

    def open(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.setWindowProperty(self.window, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        self._opened = True

    def close(self) -> None:
        if self._opened:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            self._opened = False

    def toast(self, text: str) -> None:
        if text:
            self._toast, self._toast_t = text, time.monotonic()

    # --- rendering ----------------------------------------------------------

    def render(
        self,
        frame: Optional[np.ndarray],
        f: Optional[HandFeatures],
        reading: PoseReading,
        out: Output,
        engine: Engine,
        fps: float,
        proc_ms: float,
        status: str = "",
    ) -> np.ndarray:
        if frame is None:
            h = int(self.width * 9 / 16)
            img = np.full((h, self.width, 3), 20, np.uint8)
        else:
            fh, fw = frame.shape[:2]
            h = int(round(fh * self.width / fw))
            img = cv2.resize(frame, (self.width, h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        color = STATE_COLORS.get(out.state, GRAY)

        # Active zone (absolute mode): this rectangle spans the whole screen.
        if engine.pointer.absolute:
            x0, y0, x1, y1 = self.s.pointer.zone
            cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (90, 90, 90), 1)

        if f is not None:
            self._draw_hand(img, f, reading, color)
            if out.state == SCROLLING and self.s.scroll.mode != "drag":
                self._draw_joystick(img, f, engine, color)

        self._draw_header(img, out, reading, fps, proc_ms, status, color)
        if out.state == HOVER and engine.pointer.steady:
            _text(img, "steady", (12, 58), 0.5, (200, 200, 120))
        if f is not None and float(f.hand.image[:, 1].min()) < 0.01:
            msg = "Fingers cut off at the top - move the phone up or lower your hand"
            (tw, _), _ = cv2.getTextSize(msg, FONT, 0.45, 1)
            _text(img, msg[: max(10, int(len(msg) * (w - 20) / max(tw, 1)))], (10, h - 82), 0.45, (60, 170, 255))
        if f is not None:
            self._draw_meters(img, f, reading)
        if self.show_help:
            self._draw_help(img)
        return img

    def _draw_hand(self, img, f: HandFeatures, reading: PoseReading, color) -> None:
        h, w = img.shape[:2]
        pts = (f.hand.image[:, :2] * np.array([w, h])).astype(int)
        for a, b in CONNECTIONS:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(img, tuple(p), 3, WHITE, -1, cv2.LINE_AA)
        for i, tip in enumerate((8, 12, 16, 20)):
            c = GREEN if reading.fingers[i] else GRAY
            cv2.circle(img, tuple(pts[tip]), 7, c, 2, cv2.LINE_AA)
        # Thumb–index gap, red (open) → green (clicking).
        enter = self.s.pinch.enter
        k = min(max((0.75 - f.pinch_index) / (0.75 - enter), 0.0), 1.0)
        gap_color = (int(80 + 30 * k), int(80 + 130 * k), int(235 - 145 * k))
        cv2.line(img, tuple(pts[4]), tuple(pts[8]), gap_color, 2, cv2.LINE_AA)
        c = (f.palm_xy[0] * w, f.palm_xy[1] * h)
        cv2.circle(img, (int(c[0]), int(c[1])), 5, color, -1, cv2.LINE_AA)

    def _draw_joystick(self, img, f: HandFeatures, engine: Engine, color) -> None:
        h, w = img.shape[:2]
        fw, fh = float(f.hand.frame_w or 1), float(f.hand.frame_h or 1)
        sx, sy = w / fw, h / fh
        ax, ay = engine._anchor[0] * sx, engine._anchor[1] * sy
        palm = engine._anchor_palm * sx
        dz = self.s.scroll.deadzone * palm
        cv2.circle(img, (int(ax), int(ay)), max(int(dz), 2), GRAY, 1, cv2.LINE_AA)
        cv2.circle(img, (int(ax), int(ay)), 3, GRAY, -1)
        cx, cy = f.palm_center_px[0] * sx, f.palm_center_px[1] * sy
        cv2.arrowedLine(img, (int(ax), int(ay)), (int(cx), int(cy)), color, 2, cv2.LINE_AA, tipLength=0.25)

    def _draw_header(self, img, out: Output, reading, fps, proc_ms, status, color) -> None:
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 40), DARK, -1)
        cv2.rectangle(img, (0, 38), (w, 40), color, -1)
        label = STATE_TEXT.get(out.state, out.state)
        if out.state == SCROLLING:
            vx, vy = out.scroll_velocity
            if abs(vy) >= abs(vx) and vy:
                label += f"  {'down' if vy > 0 else 'up'} {abs(vy):.0f} px/s"
            elif vx:
                label += f"  {'right' if vx > 0 else 'left'} {abs(vx):.0f} px/s"
        _text(img, label, (12, 27), 0.7, color, 2)
        right = f"{fps:4.0f} fps  {proc_ms:4.1f} ms"
        if status and status != "live":
            right = f"camera {status}  " + right
        (tw, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        _text(img, right, (w - tw - 12, 26), 0.5, GRAY)
        if self._toast and time.monotonic() - self._toast_t < 1.2:
            (tw, _), _ = cv2.getTextSize(self._toast, FONT, 0.7, 2)
            x = (w - tw) // 2
            cv2.rectangle(img, (x - 10, 52), (x + tw + 10, 84), DARK, -1)
            _text(img, self._toast, (x, 76), 0.7, WHITE, 2)

    def _bar(self, img, x, y, label, value, enter, release, lo=0.0, hi=1.0, valid=True) -> None:
        bw, bh = 150, 10
        _text(img, label, (x, y + 9), 0.42, WHITE)
        bx = x + 70
        cv2.rectangle(img, (bx, y), (bx + bw, y + bh), (60, 60, 60), -1)
        frac = min(max((value - lo) / (hi - lo), 0.0), 1.0)
        fill = GREEN if value < enter else (40, 200, 255) if value < release else RED
        if not valid:
            fill = (95, 95, 95)  # fingertips tucked into the palm: a fist, not a pinch
        cv2.rectangle(img, (bx, y), (bx + int(bw * frac), y + bh), fill, -1)
        for thr, c in ((enter, GREEN), (release, (40, 200, 255))):
            tx = bx + int(bw * (thr - lo) / (hi - lo))
            cv2.line(img, (tx, y - 3), (tx, y + bh + 3), c, 2)
        _text(img, f"{value:.2f}", (bx + bw + 8, y + 9), 0.42, GRAY)

    def _draw_meters(self, img, f: HandFeatures, reading: PoseReading) -> None:
        h, w = img.shape[:2]
        p = self.s.pinch
        y = h - 70
        cv2.rectangle(img, (0, y - 14), (300, h), DARK, -1)
        self._bar(img, 10, y, "click", f.pinch_index, p.enter, p.release, 0.0, 1.0,
                  valid=f.index_reach_sum >= p.min_reach)
        self._bar(img, 10, y + 20, "right", f.pinch_middle, p.enter, p.release, 0.0, 1.0,
                  valid=f.middle_reach_sum >= p.min_reach)
        x = 10
        _text(img, "fingers", (x, y + 49), 0.42, WHITE)
        for i, name in enumerate("IMRP"):
            c = GREEN if reading.fingers[i] else GRAY
            cx = x + 80 + i * 26
            cv2.circle(img, (cx, y + 45), 9, c, -1 if reading.fingers[i] else 2, cv2.LINE_AA)
            cv2.putText(img, name, (cx - 4, y + 49), FONT, 0.38,
                        DARK if reading.fingers[i] else WHITE, 1, cv2.LINE_AA)
        _text(img, f"pose: {reading.pose}", (x + 190, y + 49), 0.42, GRAY)

    def _draw_help(self, img) -> None:
        h, w = img.shape[:2]
        overlay = img.copy()
        cv2.rectangle(overlay, (20, 50), (w - 20, 50 + 22 * len(HELP_LINES) + 16), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, dst=img)
        for i, line in enumerate(HELP_LINES):
            bold = line.isupper()
            _text(img, line, (36, 74 + 22 * i), 0.5, GREEN if bold else WHITE, 1)

    # --- window ---------------------------------------------------------------

    def show(self, img: np.ndarray) -> int:
        if not self._opened:
            self.open()
        cv2.imshow(self.window, img)
        return cv2.waitKey(1) & 0xFF


__all__ = ["Hud"]
