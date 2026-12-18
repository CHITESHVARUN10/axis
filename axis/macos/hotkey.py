"""Optional global hotkey (Quartz event tap) to pause/resume gesture control.

Needs the hosting terminal to have Input Monitoring / Accessibility
permission. The tap is serviced by the main run loop, which OpenCV's
``waitKey`` pumps every frame.
"""

from __future__ import annotations

import sys
from typing import Callable, Optional


class HotkeyListener:
    def __init__(self, keycode: int, on_press: Optional[Callable[[], None]] = None):
        self.keycode = int(keycode)
        self.on_press = on_press
        self._tap = None
        self._source = None

    def start(self) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import Quartz
        except ImportError:
            return False

        def callback(proxy, etype, event, refcon):
            if etype in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
                if self._tap is not None:
                    Quartz.CGEventTapEnable(self._tap, True)
                return event
            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            repeat = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat)
            if code == self.keycode and not repeat and self.on_press is not None:
                self.on_press()
            return event

        try:
            self._tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown),
                callback,
                None,
            )
            if self._tap is None:
                return False
            self._callback = callback  # keep alive
            self._source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetCurrent(), self._source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(self._tap, True)
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._tap is None:
            return
        try:
            import Quartz

            Quartz.CGEventTapEnable(self._tap, False)
        except Exception:
            pass
        self._tap = None


__all__ = ["HotkeyListener"]
