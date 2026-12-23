"""Runtime settings: one JSON file, typed sections, user overrides.

Defaults live in ``axis/config/settings.json``. A user file at
``$AXIS_HOME/settings.json`` (default ``~/.axis/settings.json``) is deep-merged
on top, so you only write the keys you want to change. ``--config PATH`` points
at a different override file.

Every distance threshold for hand poses is *palm-normalized*: a fingertip
distance divided by the wrist→middle-knuckle length measured in MediaPipe's
3-D world landmarks. That makes thresholds independent of how far the hand is
from the camera, of the camera resolution, and (mostly) of hand rotation.
"""

from __future__ import annotations

import json
import os
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULTS_PATH = Path(__file__).resolve().parent / "config" / "settings.json"


def axis_home() -> Path:
    return Path(os.environ.get("AXIS_HOME", Path.home() / ".axis"))


@dataclass
class CameraSettings:
    device: str = "auto"      # "auto" prefers an iPhone (Continuity Camera)
    width: int = 1280
    height: int = 720
    mirror: bool = True       # flip to a selfie view before tracking


@dataclass
class TrackingSettings:
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_palm_px: float = 40.0  # ignore hands whose palm is smaller than this (px)


@dataclass
class PointerSettings:
    mode: str = "absolute"    # "absolute" (hand position) | "relative" (trackpad)
    # Active zone in the (mirrored) camera frame, normalized [x0, y0, x1, y1].
    # The palm moving across this rectangle sweeps the whole display.
    # The top is kept low enough that fingertips stay in frame when the palm
    # reaches it (otherwise tracking drops just short of the menu bar).
    zone: list = field(default_factory=lambda: [0.20, 0.26, 0.80, 0.72])
    display: str = "main"     # "main" | "all"
    # One Euro filter on the target, in screen points.
    min_cutoff: float = 0.8
    beta: float = 0.006
    d_cutoff: float = 1.0
    # High-rate driver that glides the cursor between camera frames.
    driver_hz: float = 120.0
    driver_tau_ms: float = 14.0
    # Precision: gain falls toward (1 - precision) as thumb nears index.
    precision: float = 0.85
    precision_start: float = 0.55  # pinch ratio where slowdown begins
    # Absolute mode: how quickly an offset (left by precision/locks) heals,
    # in screen points of hand travel needed to fully re-align.
    converge_px: float = 220.0
    # Hand at the zone edge: fraction of the remaining gap to the screen
    # edge closed per frame, so the menu bar and Dock are always reachable.
    edge_pull: float = 0.35
    # Steady hold: after the hand rests (slower than dwell_speed pt/s for
    # dwell_ms), wobble within dwell_radius_px moves the cursor at only
    # dwell_gain. Moving past the radius or faster than dwell_break_speed
    # releases it instantly. dwell_ms = 0 disables it.
    dwell_ms: float = 160.0
    dwell_speed: float = 110.0
    dwell_radius_px: float = 22.0
    dwell_gain: float = 0.12
    dwell_break_speed: float = 500.0
    # Relative mode gain/acceleration.
    relative_gain: float = 1.6
    relative_accel: float = 1.2


@dataclass
class PoseSettings:
    extend: float = 0.55      # finger extension above this = extended
    curl: float = 0.40        # below this = curled (hysteresis in between)
    frames: int = 3           # frames a new pose must persist
    fist_index_reach: float = 0.65
    dropout_frames: int = 3   # keep the last pose through this many missed frames
    scroll_ring_max: float = 0.70  # V/scroll while the ring finger is below this extension


@dataclass
class PinchSettings:
    enter: float = 0.30       # thumb–index distance / palm to start a pinch
    release: float = 0.44     # ... and to end it
    frames: int = 2           # frames to confirm a pinch / a release
    middle_margin: float = 0.08
    min_reach: float = 1.12   # thumb+fingertip distance from palm (rejects fists)
    drag_start: float = 0.45  # palm lengths of deliberate travel that start a drag
    drag_delay_ms: float = 150.0  # ignore movement while the pinch is closing
    travel_smoothing: float = 0.3  # EMA on palm travel while pinched (lower = steadier)
    hold_ms: float = 0.0      # >0: a still pinch held this long presses the button
    release_lock_ms: float = 140.0
    double_click_px: float = 10.0


@dataclass
class ScrollSettings:
    mode: str = "joystick"    # "joystick" (hold offset) | "drag" (content follows hand)
    deadzone: float = 0.15    # palm-sizes the hand can drift without scrolling
    range: float = 0.9        # palm-sizes beyond the deadzone to reach max speed
    min_speed: float = 120.0  # px/s just past the deadzone (slow enough to read)
    max_speed: float = 2400.0  # px/s
    curve: float = 1.6
    settle_ms: float = 150.0  # the start point follows the hand while the V forms
    smoothing_ms: float = 80.0  # time constant smoothing the hand offset
    drag_gain: float = 2.2    # drag mode: scroll px per screen-mapped px
    horizontal: bool = True
    invert: bool = False


@dataclass
class SwipeSettings:
    distance: float = 1.1     # palm-sizes
    window_ms: float = 700.0
    cooldown_ms: float = 600.0


@dataclass
class EngageSettings:
    min_upright: float = 0.25  # hand must point up-ish to take control
    frames: int = 3
    drop_upright: float = -0.1
    drop_ms: float = 350.0
    lost_ms: float = 250.0     # hand missing this long → disengage
    drag_lost_ms: float = 450.0


@dataclass
class Settings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    pointer: PointerSettings = field(default_factory=PointerSettings)
    pose: PoseSettings = field(default_factory=PoseSettings)
    pinch: PinchSettings = field(default_factory=PinchSettings)
    scroll: ScrollSettings = field(default_factory=ScrollSettings)
    swipe: SwipeSettings = field(default_factory=SwipeSettings)
    engage: EngageSettings = field(default_factory=EngageSettings)
    actions: dict = field(default_factory=lambda: {
        "swipe_left": "cmd+]",
        "swipe_right": "cmd+[",
        "swipe_up": "ctrl+up",
        "swipe_down": "ctrl+down",
    })

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        return _build(cls, data)


def _build(cls, data: Any):
    if not isinstance(data, dict):
        return cls()
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.default_factory is not MISSING:  # type: ignore[misc]
            default = f.default_factory()  # type: ignore[misc]
        else:
            default = f.default
        if is_dataclass(default):
            kwargs[f.name] = _build(type(default), value)
        elif isinstance(default, dict) and isinstance(value, dict):
            kwargs[f.name] = {**default, **value}
        elif isinstance(default, bool):
            kwargs[f.name] = bool(value)
        elif isinstance(default, int) and not isinstance(default, bool):
            kwargs[f.name] = int(value)
        elif isinstance(default, float):
            kwargs[f.name] = float(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_json(path: Path) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as e:
        print(f"[settings] ignoring {path}: {e}")
        return {}


def load_settings(override_path: Optional[Path] = None) -> Settings:
    """Defaults ← user file (``~/.axis/settings.json``) ← ``override_path``."""
    data = _read_json(DEFAULTS_PATH)
    data = deep_merge(data, _read_json(axis_home() / "settings.json"))
    if override_path is not None:
        data = deep_merge(data, _read_json(Path(override_path)))
    return Settings.from_dict(data)


__all__ = [
    "CameraSettings",
    "EngageSettings",
    "PinchSettings",
    "PointerSettings",
    "PoseSettings",
    "ScrollSettings",
    "Settings",
    "SwipeSettings",
    "TrackingSettings",
    "axis_home",
    "deep_merge",
    "load_settings",
]
