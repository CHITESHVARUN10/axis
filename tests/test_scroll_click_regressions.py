"""Sequence regressions for natural hand poses, through recognition and OS routing.

No camera or real OS events: a fake cursor records the actual routed actions.
"""

from unittest import mock

import numpy as np
import pytest

from axis.cursor import ControlConfig, ControlState, CursorConfig, RelativePointer
from axis.gestures import (DifferentiatorConfig, GestureRecognizer, GestureRegistry,
                           MotionDifferentiator, MotionRecorder, MotionRegistry, MotionTemplate)
from axis.gestures.definitions import is_scroll_shape
from axis.gestures.differentiator import load_differentiator_config
from axis.landmarks import Hand
from main import _control_frame, parse_args


def hand(pose="open", x=0.0, y=0.0):
    """A normalized hand with anatomically ordered MCP/PIP/DIP/tip joints."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = (0.5, 0.8, 0)
    lm[1:5, :2] = [(0.42, 0.73), (0.34, 0.66), (0.28, 0.58), (0.23, 0.52)]
    lm[5:9, :2] = [(0.4, 0.58), (0.38, 0.43), (0.37, 0.32), (0.36, 0.22)]
    lm[9:13, :2] = [(0.5, 0.55), (0.5, 0.39), (0.5, 0.26), (0.5, 0.16)]
    lm[13:17, :2] = [(0.59, 0.58), (0.61, 0.43), (0.62, 0.31), (0.63, 0.22)]
    lm[17:21, :2] = [(0.67, 0.62), (0.71, 0.49), (0.73, 0.40), (0.75, 0.32)]
    if pose == "scroll":
        lm[14:17, :2] = [(0.62, 0.62), (0.62, 0.67), (0.61, 0.64)]
        lm[18:21, :2] = [(0.71, 0.65), (0.70, 0.69), (0.68, 0.64)]
    elif pose == "pinch":
        lm[6:9, :2] = [(0.34, 0.47), (0.28, 0.49), (0.24, 0.52)]
    elif pose == "fist":
        lm[[8, 12, 16, 20], :2] = (0.53, 0.66)
    lm[:, :2] += (x, y)
    return Hand(lm, "Right", 0.95)


class Cursor:
    def __init__(self):
        self.pos = (700.0, 500.0)
        self.events = []

    def get_position(self):
        return self.pos

    def move_to(self, x, y):
        self.pos = (x, y)
        self.events.append(("move", self.pos))

    def scroll(self, dy, dx=0.0):
        self.events.append(("scroll", dy, dx))

    def click(self, button="left"):
        self.events.append(("click", button, self.pos))

    def double_click(self, button="left"):
        self.events.append(("double_click", button, self.pos))

    def mouse_down(self):
        self.events.append(("down",))

    def mouse_up(self):
        self.events.append(("up",))

    def dragged_to(self, x, y):
        self.pos = (x, y)
        self.events.append(("drag", self.pos))


class Pipeline:
    def __init__(self):
        self.t = 1000.0
        self.recognizer = GestureRecognizer(GestureRegistry())
        self.config = CursorConfig()
        self.control = ControlState(self.config.control, clock=lambda: self.t)
        self.pointer = RelativePointer(self.config)
        self.cursor = Cursor()

    def frame(self, h):
        self.t += 1 / 30
        rec = self.recognizer.recognize([h] if h is not None else [])
        _control_frame(self.control, self.pointer, self.cursor, None,
                       rec, h, self.config)
        return rec


@pytest.mark.parametrize("direction,delta", [("down", (0, 0.005)), ("up", (0, -0.005)),
                                             ("right", (0.005, 0)), ("left", (-0.005, 0))])
def test_scroll_direction_stays_locked_through_reverse_wobble(direction, delta):
    diff = MotionDifferentiator()
    motions = MotionRegistry()
    for i in range(12):
        diff.update(hand("scroll", x=delta[0] * i, y=delta[1] * i))
        result = diff.classify(motions)
    assert result[:2] == ("scroll", direction)
    for step in (10.5, 10, 10.5, 11):
        diff.update(hand("scroll", x=delta[0] * step, y=delta[1] * step))
        assert diff.classify(motions)[:2] == ("scroll", direction)


def test_slow_scroll_arms_without_moving_pointer_and_crosses_multiple_windows():
    p = Pipeline()
    for _ in range(5):
        p.frame(hand())
    p.cursor.events.clear()
    for i in range(25):
        rec = p.frame(hand("scroll", y=0.002 * i))
    assert rec.kind == "scroll" and rec.scroll_direction == "down"
    assert p.cursor.events
    assert all(e[0] == "scroll" and e[1] < 0 for e in p.cursor.events)
    assert p.cursor.pos == (700.0, 500.0)


@pytest.mark.parametrize("direction,axis,sign", [("down", 1, 1), ("up", 1, -1),
                                               ("right", 0, 1), ("left", 0, -1)])
def test_wobble_does_not_reverse_or_ratchet_the_wheel(direction, axis, sign):
    state = ControlState()
    def update(progress):
        center = [0.5, 0.5]
        center[axis] += progress * sign
        return state.update("scroll", True, scroll_direction=direction, palm_center=center)
    update(0)
    first = update(0.02)
    assert first.action == "scroll"
    for progress in (0.019, 0.017, 0.018, 0.02):
        assert update(progress).action == "none"
    following = update(0.025)
    assert following.action == "scroll"
    assert abs(following.scroll_dy or following.scroll_dx) == pytest.approx(6)


def test_small_scroll_travel_accumulates_past_deadzone():
    state = ControlState(ControlConfig(scroll_deadzone_px=1.0))
    state.update("scroll", True, scroll_direction="down", palm_center=(0.5, 0.5))
    for y in (0.5002, 0.5004, 0.5006):
        assert state.update("scroll", True, scroll_direction="down", palm_center=(0.5, y)).action == "none"
    out = state.update("scroll", True, scroll_direction="down", palm_center=(0.5, 0.501))
    assert out.scroll_dy == pytest.approx(-1.2)


def test_scroll_pose_recovers_from_one_bad_pinky_frame():
    p = Pipeline()
    for i in range(15):
        p.frame(hand("scroll", y=0.005 * i))
    p.cursor.events.clear()
    rec = p.frame(hand("open", y=0.075))
    assert rec.kind == "scroll" and not rec.scroll_direction
    assert not p.cursor.events
    rec = p.frame(hand("scroll", y=0.08))
    assert rec.scroll_direction == "down"
    assert p.cursor.events[0][0] == "scroll"


def test_stop_rearms_scroll_for_a_new_direction():
    p = Pipeline()
    for i in range(15):
        p.frame(hand("scroll", y=0.005 * i))
    for _ in range(6):
        rec = p.frame(hand("scroll", y=0.07))
    assert rec.kind == "scroll" and not rec.scroll_direction
    for i in range(1, 15):
        rec = p.frame(hand("scroll", y=0.07 - 0.005 * i))
    assert rec.scroll_direction == "up"


def test_relaxed_pinky_scrolls_but_a_full_open_palm_does_not():
    h = hand("scroll")
    # Partly curled, farther from the palm than its MCP (old rule failed).
    h.landmarks[20, :2] = (0.70, 0.57)
    assert is_scroll_shape(h.landmarks)
    assert not is_scroll_shape(hand("open").landmarks)
    assert not is_scroll_shape(hand("fist").landmarks)


def test_thumb_index_click_through_approach_and_release_never_zooms():
    p = Pipeline()
    start, end = hand(), hand("pinch")
    results = []
    for _ in range(5):
        p.frame(start)
    for t in np.linspace(0, 1, 10):
        h = hand()
        h.landmarks[6:9] = start.landmarks[6:9] * (1-t) + end.landmarks[6:9] * t
        results.append(p.frame(h))
    for _ in range(5):
        results.append(p.frame(end))
    aimed_at = p.cursor.pos
    for t in np.linspace(1, 0, 10):
        h = hand()
        h.landmarks[6:9] = start.landmarks[6:9] * (1-t) + end.landmarks[6:9] * t
        results.append(p.frame(h))
    clicks = [e for e in p.cursor.events if e[0] == "click"]
    assert len(clicks) == 1 and clicks[0][1:] == ("left", aimed_at)
    assert "pinch" in {r.kind for r in results}
    assert "zoom" not in {r.kind for r in results}


def test_held_pinch_tolerates_gap_jitter_without_extra_clicks():
    p = Pipeline()
    for _ in range(5):
        p.frame(hand("pinch"))
    for ratio in (0.42, 0.38, 0.45, 0.39, 0.50):
        h = hand("pinch")
        h.landmarks[8, :2] = h.landmarks[4, :2] + (0.25 * ratio, 0)
        assert p.frame(h).kind == "pinch"
    for _ in range(4):
        p.frame(hand("open"))
    assert len([e for e in p.cursor.events if e[0] == "click"]) == 1


def test_fist_cancels_a_pinch_without_clicking():
    p = Pipeline()
    for _ in range(5):
        p.frame(hand("pinch"))
    for _ in range(4):
        p.frame(hand("fist"))
    assert not [e for e in p.cursor.events if e[0] == "click"]


def test_click_release_posts_before_release_frame_pointer_motion():
    p = Pipeline()
    for _ in range(5):
        p.frame(hand("pinch"))
    p.frame(hand("open"))
    with mock.patch.object(p.pointer, "update", side_effect=AssertionError("moved before click")):
        p.frame(hand("open", x=0.03))
    assert p.cursor.events[-1][0] == "click"


def test_lost_hand_releases_a_drag_through_the_frame_router():
    p = Pipeline()
    p.control.update("pinch", True, cursor_pos=(0, 0))
    p.t += 0.4
    p.control.update("pinch", True, cursor_pos=(50, 0))
    assert p.control.button_held
    p.t += 0.6
    p.frame(None)
    assert p.cursor.events == [("up",)]


def test_runtime_recognition_config_loads_and_zoom_is_opt_in(tmp_path):
    path = tmp_path / "differentiator.json"
    path.write_text('{"zoom_enabled": true, "scroll_disp_min": 0.06}')
    cfg = load_differentiator_config(path)
    assert cfg.zoom_enabled and cfg.scroll_disp_min == 0.06
    assert not load_differentiator_config(tmp_path / "missing.json").zoom_enabled
    assert parse_args(["--zoom"]).zoom


def test_formed_click_pinch_has_priority_even_with_experimental_zoom_enabled():
    rec = GestureRecognizer(GestureRegistry(),
                            differentiator_config=DifferentiatorConfig(zoom_enabled=True))
    for _ in range(4):
        rec.recognize([hand("open")])
    for _ in range(4):
        result = rec.recognize([hand("pinch")])
    assert result.kind == "pinch"


def test_horizontal_scroll_follows_the_mirrored_preview():
    p = Pipeline()
    for i in range(20):
        p.frame(hand("scroll", x=-0.005 * i))  # sensor left = visible right
    events = [e for e in p.cursor.events if e[0] == "scroll"]
    assert events and all(e[1] == 0 and e[2] > 0 for e in events)


def test_training_ignores_opposite_direction_return_strokes():
    recorder = MotionRecorder()
    recorder.start()
    for i in range(12):
        recorder.update(hand("scroll", y=0.01 * i))
    for _ in range(3):
        recorder.update(hand("scroll", y=0.11))
    for i in range(1, 12):
        recorder.update(hand("scroll", y=0.11 - 0.01 * i))
    variations = recorder.finish_variations("Scroll Down")
    assert variations and all(v.direction == "down" for v in variations)


def test_old_mislabeled_training_does_not_display_the_wrong_direction():
    motions = MotionRegistry()
    motions.add(MotionTemplate("old", "Scroll Down", "up", 0, 0.02))
    diff = MotionDifferentiator()
    for i in range(20):
        diff.update(hand("scroll", y=-0.005 * i))
        result = diff.classify(motions)
    assert result[:2] == ("scroll", "up")
    assert result[3] != "Scroll Down"


def test_horizontal_training_uses_the_direction_seen_in_the_preview():
    recorder = MotionRecorder()
    recorder.start()
    for i in range(12):
        recorder.update(hand("scroll", x=-0.01 * i))  # visible right
    for _ in range(3):
        recorder.update(hand("scroll", x=-0.11))
    for i in range(1, 12):
        recorder.update(hand("scroll", x=-0.11 + 0.01 * i))
    variations = recorder.finish_variations("Scroll Right", mirror_x=True)
    assert variations and all(v.direction == "left" for v in variations)
    motions = MotionRegistry()
    template = variations[0].to_template("Scroll Right", "right")
    template = MotionTemplate.from_dict(template.to_dict())
    assert template.mirror_x
    motions.add(template)
    diff = MotionDifferentiator()
    labels = []
    for i in range(20):
        diff.update(hand("scroll", x=-0.01 * i))
        labels.append(diff.classify(motions)[3])
    assert "Scroll Right" in labels
