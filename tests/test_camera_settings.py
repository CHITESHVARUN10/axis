"""Camera reader (fake capture device), device picking, settings merge."""

import json
import threading
import time

import numpy as np
import pytest

from axis.camera import Camera, pick_camera
from axis.camera.devices import resolve_camera
from axis.settings import Settings, deep_merge, load_settings


class FakeCapture:
    def __init__(self, fail_after=None):
        self.n = 0
        self.fail_after = fail_after
        self.released = False

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def read(self):
        time.sleep(0.005)
        if self.fail_after is not None and self.n >= self.fail_after:
            return False, None
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 255, np.uint8)

    def release(self):
        self.released = True


def test_reader_returns_newest_frame_only():
    cam = Camera(0, capture_factory=lambda i: FakeCapture())
    cam.open()
    try:
        first = cam.read(0, timeout=1)
        time.sleep(0.1)  # many frames arrive meanwhile
        latest = cam.read(first.seq, timeout=1)
        assert latest.seq > first.seq + 3
        assert cam.read(latest.seq, timeout=0.5).seq > latest.seq
    finally:
        cam.close()


def test_reader_reopens_after_stall():
    caps = []

    def factory(i):
        caps.append(FakeCapture(fail_after=3 if not caps else None))
        return caps[-1]

    cam = Camera(0, capture_factory=factory)
    cam.STALL_S = 0.1
    cam.REOPEN_EVERY_S = 0.05
    cam.open()
    try:
        deadline = time.time() + 3
        while len(caps) < 2 and time.time() < deadline:
            time.sleep(0.02)
        assert len(caps) >= 2 and caps[0].released
        frame = cam.read(3, timeout=1)
        assert frame is not None and frame.seq > 3
    finally:
        cam.close()


def test_read_times_out_without_frames():
    cam = Camera(0, capture_factory=lambda i: FakeCapture(fail_after=0))
    cam.open()
    try:
        assert cam.read(0, timeout=0.1) is None
    finally:
        cam.close()


def test_pick_camera_prefers_iphone():
    names = ["FaceTime HD Camera", "C270 HD WEBCAM", "Chitesh’s iPhone Camera"]
    assert pick_camera("auto", names) == "Chitesh’s iPhone Camera"
    assert pick_camera("auto", ["C270 HD WEBCAM"]) == 0
    assert pick_camera("1", names) == 1
    assert pick_camera("c270", names) == "c270"
    assert resolve_camera("iphone", names) == 2


def test_settings_override_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIS_HOME", str(tmp_path))
    (tmp_path / "settings.json").write_text(json.dumps({
        "pinch": {"enter": 0.25},
        "pointer": {"mode": "relative"},
        "actions": {"swipe_up": "f3"},
        "unknown_section": {"x": 1},
    }))
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"pinch": {"release": 0.5}}))
    s = load_settings(extra)
    assert s.pinch.enter == 0.25 and s.pinch.release == 0.5
    assert s.pinch.frames == Settings().pinch.frames
    assert s.pointer.mode == "relative"
    assert s.actions["swipe_up"] == "f3" and s.actions["swipe_left"] == "cmd+]"


def test_bundled_defaults_match_dataclass():
    from axis.settings import DEFAULTS_PATH, Settings as S
    import dataclasses

    data = json.loads(DEFAULTS_PATH.read_text())
    data.pop("_about")
    assert data == dataclasses.asdict(S())


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
