"""Small macOS helpers: display bounds, double-click interval, App Nap."""

from __future__ import annotations

from typing import Any, Optional

from axis.control.pointer import Rect


def display_bounds(which: str = "main") -> Rect:
    """Display rectangle in global Quartz points (top-left origin).

    ``"all"`` returns the union of every active display (negative origins
    for displays left of / above the main one are handled).
    """
    try:
        import Quartz

        if which == "all":
            err, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
            rects = [Quartz.CGDisplayBounds(d) for d in (ids or [])[:count]]
            if rects:
                x0 = min(r.origin.x for r in rects)
                y0 = min(r.origin.y for r in rects)
                x1 = max(r.origin.x + r.size.width for r in rects)
                y1 = max(r.origin.y + r.size.height for r in rects)
                return Rect(float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        r = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        return Rect(float(r.origin.x), float(r.origin.y), float(r.size.width), float(r.size.height))
    except Exception:
        return Rect(0.0, 0.0, 1440.0, 900.0)


def double_click_interval() -> float:
    """The user's macOS double-click speed setting, in seconds."""
    try:
        from AppKit import NSEvent

        return float(NSEvent.doubleClickInterval())
    except Exception:
        return 0.5


def prevent_app_nap(reason: str = "Axis hand tracking") -> Optional[Any]:
    """Opt out of App Nap and timer coalescing while tracking.

    Without this, macOS throttles the process as soon as the preview window
    is covered or minimized: the frame rate drops and the cursor stutters.
    Keep the returned token alive for the whole session.
    """
    try:
        from Foundation import NSProcessInfo

        user_initiated_allowing_sleep = 0x00FFFFFF & ~(1 << 20)
        latency_critical = 0xFF00000000
        return NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            user_initiated_allowing_sleep | latency_critical, reason
        )
    except Exception:
        return None


__all__ = ["display_bounds", "double_click_interval", "prevent_app_nap"]
