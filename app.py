"""
AI Gesture Controller — Flask dashboard + JSON API.

Run:  python app.py        then open http://127.0.0.1:5000
Works fully in demo mode (synthetic hand) — no camera required.
"""
from flask import Flask, jsonify, render_template, request

from demo_data import CONNECTIONS, GESTURE_NAMES, make_hand
from gesture_engine import GESTURE_ACTIONS, GestureController, classify

app = Flask(__name__)
controller = GestureController(total_slides=5)


@app.get("/")
def dashboard():
    gestures = [{"name": name, **GESTURE_ACTIONS[name]}
                for name in GESTURE_NAMES]
    return render_template("index.html", gestures=gestures)


@app.get("/health")
def health():
    return jsonify(status="ok", service="ai-gesture-controller",
                   mode="demo (camera optional)")


@app.get("/api/gestures")
def gestures():
    return jsonify(gestures=[
        {"name": name, **GESTURE_ACTIONS[name]} for name in GESTURE_NAMES])


@app.post("/api/classify")
def api_classify():
    """Classify raw 21-point MediaPipe landmarks sent as JSON."""
    data = request.get_json(silent=True) or {}
    try:
        result = classify(data.get("landmarks"))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(result.to_dict())


@app.get("/api/demo/<gesture>")
def api_demo(gesture):
    """Synthetic landmarks for one gesture, already classified."""
    if gesture not in GESTURE_NAMES:
        return jsonify(error=f"unknown gesture {gesture!r}",
                       choices=GESTURE_NAMES), 404
    landmarks = make_hand(gesture)
    return jsonify(gesture=gesture, landmarks=landmarks,
                   connections=CONNECTIONS,
                   result=classify(landmarks).to_dict())


@app.post("/api/control")
def api_control():
    """
    Feed a gesture (by name, demo mode) or raw landmarks into the
    presentation controller. A gesture must be held for a few frames
    before it fires — the dashboard sends those frames automatically.
    """
    data = request.get_json(silent=True) or {}
    try:
        if "landmarks" in data:
            frames = [data["landmarks"]]
        elif data.get("gesture") in GESTURE_NAMES:
            frames = [make_hand(data["gesture"], wobble=0.003, phase=i)
                      for i in range(controller.hold_frames)]
        else:
            return jsonify(error="send {'gesture': name} or "
                                 "{'landmarks': [[x, y], ...]}",
                           choices=GESTURE_NAMES), 400
        result = fired = None
        for frame in frames:
            result, fired = controller.process(frame)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(result=result.to_dict(), fired=fired,
                   state=controller.state())


@app.post("/api/reset")
def api_reset():
    return jsonify(state=controller.reset())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
