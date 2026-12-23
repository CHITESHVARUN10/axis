"""Pose features and classification: real MediaPipe output + synthetic hands."""

import json
from pathlib import Path

import numpy as np
import pytest

from axis.gestures import (
    FIST,
    OPEN,
    PINCH,
    PINCH_MIDDLE,
    SCROLL,
    THREE,
    PoseClassifier,
    compute_features,
)
from axis.landmarks import Hand
from axis.settings import PinchSettings, PoseSettings
from tests.handgen import features, make_hand

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "mediapipe_hands.json").read_text())["hands"]


def settle(classifier, f, frames=5):
    reading = None
    for _ in range(frames):
        reading = classifier.update(f)
    return reading


@pytest.mark.parametrize("fx", FIXTURES, ids=lambda fx: f"{fx['source']}->{fx['expected']}")
def test_real_mediapipe_hands_classify(fx):
    hand = Hand(np.array(fx["image"]), np.array(fx["world"]), fx["handedness"], 0.9,
                fx["frame_w"], fx["frame_h"])
    assert settle(PoseClassifier(), compute_features(hand)).pose == fx["expected"]


def test_real_fist_is_not_a_pinch_even_though_thumb_touches_index():
    fx = next(f for f in FIXTURES if "fist.jpg" in f["source"])
    hand = Hand(np.array(fx["image"]), np.array(fx["world"]), fx["handedness"], 0.9,
                fx["frame_w"], fx["frame_h"])
    f = compute_features(hand)
    assert f.pinch_index < 0.30  # the old 2-D rule called this a click
    assert PoseClassifier().classify_raw(f) == FIST


@pytest.mark.parametrize("pose,expected", [
    ("open", OPEN), ("relaxed", OPEN), ("point", OPEN), ("fist", FIST),
    ("v", SCROLL), ("three", THREE), ("pinch", PINCH), ("pinch_middle", PINCH_MIDDLE),
])
def test_synthetic_poses(pose, expected):
    assert settle(PoseClassifier(), features(pose)).pose == expected


def test_features_are_scale_invariant():
    near = features("pinch", scale=1.6)
    far = features("pinch", scale=0.6)
    assert near.pinch_index == pytest.approx(far.pinch_index)
    assert near.palm_px > 2 * far.palm_px


def test_upright_sign():
    assert features("open").upright > 0.9
    assert compute_features(make_hand("open", upright=False)).upright < -0.9


def test_pinch_needs_two_frames_and_ignores_single_frame_flicker():
    c = PoseClassifier(PoseSettings(), PinchSettings(frames=2))
    settle(c, features("open"))
    assert c.update(features("pinch")).pose == OPEN
    assert c.update(features("open")).pose == OPEN  # one-frame blip: no click
    c.update(features("pinch"))
    assert c.update(features("pinch")).pose == PINCH


def test_pinch_hysteresis_holds_through_partial_opening():
    c = PoseClassifier()
    settle(c, features("pinch"))
    # 3.2 cm gap: above the 0.30 entry threshold, below the 0.44 release.
    loose = features("pinch", gap=0.032)
    assert 0.30 < loose.pinch_index < 0.44
    assert settle(c, loose).pose == PINCH
    fresh = PoseClassifier()
    settle(fresh, features("open"))
    assert settle(fresh, loose).pose == OPEN  # would not *start* a pinch


def test_release_needs_frames():
    c = PoseClassifier(PoseSettings(), PinchSettings(frames=2))
    settle(c, features("pinch"))
    assert c.update(features("open")).pose == PINCH
    assert c.update(features("open")).pose == OPEN


def test_three_finger_pinch_is_a_left_click():
    f = features("pinch", curls={"middle": 0.42})
    f.pinch_middle = f.pinch_index + 0.01  # middle also touching the thumb
    assert PoseClassifier().classify_raw(f) == PINCH


def test_finger_hysteresis_band_keeps_previous_state():
    c = PoseClassifier()
    settle(c, features("v"))
    mid = features("v")
    mid.extension = np.array([1.0, 1.0, 0.48, 0.0])  # ring in the dead band
    assert c.classify_raw(mid) == SCROLL


def test_short_tracking_dropout_keeps_the_pinch():
    c = PoseClassifier()
    settle(c, features("pinch"))
    assert c.update(None).pose == PINCH
    assert c.update(None).pose == PINCH
    assert c.update(features("pinch")).pose == PINCH


def test_long_dropout_resets():
    c = PoseClassifier()
    settle(c, features("pinch"))
    for _ in range(4):
        r = c.update(None)
    assert r.pose == "none"


def test_loose_v_with_half_curled_ring_is_scroll_not_swipe():
    """Coming from an open hand, a V whose ring finger only half curls must
    not read as three fingers (which fires a swipe shortcut)."""
    c = PoseClassifier()
    settle(c, features("open"))
    loose = features("v", curls=dict(ring=0.65))
    assert 0.40 < loose.extension[2] < 0.55  # ring in the per-finger dead band
    assert settle(c, loose).pose == SCROLL


def test_scroll_survives_the_ring_finger_creeping_up():
    c = PoseClassifier()
    settle(c, features("v"))
    creeping = features("v", curls=dict(ring=0.5))  # ring extension ≈ 0.76
    assert settle(c, creeping).pose == SCROLL
    assert settle(c, features("three")).pose == THREE  # a real third finger still swipes


def test_three_survives_the_ring_finger_drooping():
    c = PoseClassifier()
    settle(c, features("three"))
    assert settle(c, features("v", curls=dict(ring=0.6))).pose == THREE  # ring ≈ 0.61
