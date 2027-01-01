"""Tests run with no camera, no OpenCV, no MediaPipe — demo landmarks only."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from demo_data import GESTURE_NAMES, make_hand
from gesture_engine import (CursorSmoother, GestureController, classify,
                            finger_states, validate_landmarks)


@pytest.mark.parametrize("gesture", GESTURE_NAMES)
def test_every_demo_gesture_classifies_correctly(gesture):
    result = classify(make_hand(gesture))
    assert result.gesture == gesture
    assert result.action != "none"
    assert result.confidence >= 0.55


def test_gesture_actions_are_the_documented_ones():
    expected = {
        "point": "move_cursor", "pinch": "click",
        "peace": "next_slide", "three": "prev_slide",
        "open_palm": "pause", "fist": "grab_drag",
        "thumbs_up": "start", "rock": "screenshot",
    }
    for gesture, action in expected.items():
        assert classify(make_hand(gesture)).action == action


def test_classification_survives_hand_movement_and_tremor():
    for gesture in GESTURE_NAMES:
        moved = make_hand(gesture, dx=0.08, dy=-0.05, wobble=0.004, phase=1.3)
        assert classify(moved).gesture == gesture


def test_finger_states_open_palm_and_fist():
    assert all(finger_states(validate_landmarks(make_hand("open_palm"))).values())
    assert not any(finger_states(validate_landmarks(make_hand("fist"))).values())


def test_pinch_ratio_is_tiny_only_for_pinch():
    assert classify(make_hand("pinch")).pinch_ratio < 0.28
    assert classify(make_hand("point")).pinch_ratio > 0.5


def test_bad_landmarks_are_rejected():
    with pytest.raises(ValueError):
        classify([[0.5, 0.5]] * 10)          # too few points
    with pytest.raises(ValueError):
        classify(None)
    with pytest.raises(ValueError):
        make_hand("not-a-gesture")


def test_dict_landmarks_accepted():
    pts = [{"x": x, "y": y} for x, y in make_hand("peace")]
    assert classify(pts).gesture == "peace"


def test_controller_needs_held_gesture_and_fires_once():
    c = GestureController(hold_frames=3)
    fired = [c.process(make_hand("peace"))[1] for _ in range(6)]
    assert fired.count("next_slide") == 1     # held, but fires only once
    assert c.slide == 2
    for _ in range(3):
        c.process(make_hand("three"))
    assert c.slide == 1                        # previous slide works


def test_controller_click_pause_start_screenshot():
    c = GestureController(hold_frames=2)
    for gesture in ("thumbs_up", "pinch", "rock", "open_palm"):
        for _ in range(2):
            c.process(make_hand(gesture))
    state = c.state()
    assert state["started"] and state["paused"]
    assert state["clicks"] == 1 and state["screenshots"] == 1


def test_slide_bounds_are_clamped():
    c = GestureController(hold_frames=1, total_slides=2)
    for _ in range(5):
        c.process(make_hand("peace"))
        c.process(make_hand("point"))         # change gesture to re-arm
    assert c.slide == 2


def test_cursor_mapping_mirrors_and_clamps():
    s = CursorSmoother(screen_w=1000, screen_h=500, margin=0.2)
    left, _ = s.map_point(0.9, 0.5)            # hand right in selfie view
    right, _ = s.map_point(0.1, 0.5)
    assert left < right                        # ...moves cursor left
    x, y = s.map_point(0.0, 1.0)
    assert 0 <= x <= 1000 and 0 <= y <= 500


def test_cursor_smoothing_moves_gradually():
    s = CursorSmoother(screen_w=1000, screen_h=500)
    first = s.update(0.5, 0.5)
    second = s.update(0.2, 0.5)
    target = s.map_point(0.2, 0.5)
    assert first[0] < second[0] < target[0]    # eases towards target


# ------------------------------------------------------------------ Flask API
@pytest.fixture()
def client():
    from app import app
    app.config.update(TESTING=True)
    with app.test_client() as c:
        c.post("/api/reset")
        yield c


def test_api_health_and_dashboard(client):
    assert client.get("/health").get_json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200
    assert b"AI Gesture Controller" in page.data


def test_api_classify_and_demo(client):
    demo = client.get("/api/demo/peace").get_json()
    assert len(demo["landmarks"]) == 21
    assert demo["result"]["gesture"] == "peace"
    posted = client.post("/api/classify",
                         json={"landmarks": demo["landmarks"]}).get_json()
    assert posted["action"] == "next_slide"
    assert client.get("/api/demo/nope").status_code == 404
    assert client.post("/api/classify",
                       json={"landmarks": [[0, 0]]}).status_code == 400


def test_api_control_moves_slides(client):
    data = client.post("/api/control",
                       json={"gesture": "peace"}).get_json()
    assert data["fired"] == "next_slide"
    assert data["state"]["slide"] == 2
    bad = client.post("/api/control", json={"gesture": "nope"})
    assert bad.status_code == 400
