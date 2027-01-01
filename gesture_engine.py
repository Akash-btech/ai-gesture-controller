"""
AI Gesture Controller — core gesture-recognition engine.

Pure Python, no camera and no third-party libraries required.
Input  : 21 hand landmarks in MediaPipe Hands format, each (x, y)
         normalised to 0..1 (z is accepted and ignored).
Output : the recognised gesture, which fingers are up, a confidence
         heuristic, and the computer action that gesture controls.

MediaPipe hand landmark map
---------------------------
 0  wrist
 1-4    thumb   (CMC, MCP, IP, TIP)
 5-8    index   (MCP, PIP, DIP, TIP)
 9-12   middle
 13-16  ring
 17-20  pinky
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------- landmarks
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
FINGERS = {                       # name -> (mcp, pip, dip, tip)
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}
PINKY_MCP = 17
MIDDLE_MCP = 9

# A thumb/index gap smaller than this fraction of the hand size = a pinch.
PINCH_RATIO = 0.28


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def validate_landmarks(landmarks):
    """Return landmarks as a list of 21 (x, y) float tuples, or raise."""
    if landmarks is None:
        raise ValueError("landmarks are required")
    pts = []
    for p in landmarks:
        if isinstance(p, dict):                      # {"x": .., "y": ..}
            pts.append((float(p["x"]), float(p["y"])))
        else:                                        # [x, y] or [x, y, z]
            pts.append((float(p[0]), float(p[1])))
    if len(pts) != 21:
        raise ValueError(f"expected 21 hand landmarks, got {len(pts)}")
    return pts


def hand_size(pts) -> float:
    """Wrist -> middle-finger knuckle: a stable scale for the hand."""
    return max(_dist(pts[WRIST], pts[MIDDLE_MCP]), 1e-6)


def finger_states(pts) -> dict:
    """
    Which fingers are extended?

    Rotation-invariant test: an extended fingertip sits much farther
    from the wrist than its middle joint; a folded fingertip curls
    back towards the palm, so it does not.
    """
    wrist = pts[WRIST]
    states = {}
    for name, (_mcp, pip, _dip, tip) in FINGERS.items():
        states[name] = _dist(pts[tip], wrist) > _dist(pts[pip], wrist) * 1.08
    # Thumb sticks out sideways: compare its tip against the pinky base.
    states["thumb"] = (
        _dist(pts[THUMB_TIP], pts[PINKY_MCP])
        > _dist(pts[THUMB_IP], pts[PINKY_MCP]) * 1.04
    )
    return states


def pinch_ratio(pts) -> float:
    """Thumb-tip to index-tip gap, normalised by hand size."""
    return _dist(pts[THUMB_TIP], pts[FINGERS["index"][3]]) / hand_size(pts)


# ------------------------------------------------------------------- gestures
GESTURE_ACTIONS = {
    "point":      {"emoji": "☝️", "action": "move_cursor",
                   "label": "Move cursor",
                   "how": "Index finger up, others folded"},
    "pinch":      {"emoji": "🤏", "action": "click",
                   "label": "Click",
                   "how": "Touch thumb tip to index tip"},
    "peace":      {"emoji": "✌️", "action": "next_slide",
                   "label": "Next slide",
                   "how": "Index + middle up (V sign)"},
    "three":      {"emoji": "🤟", "action": "prev_slide",
                   "label": "Previous slide",
                   "how": "Index + middle + ring up"},
    "open_palm":  {"emoji": "🖐️", "action": "pause",
                   "label": "Pause / stop",
                   "how": "All five fingers open"},
    "fist":       {"emoji": "✊", "action": "grab_drag",
                   "label": "Grab & drag",
                   "how": "Closed fist"},
    "thumbs_up":  {"emoji": "👍", "action": "start",
                   "label": "Start presentation",
                   "how": "Thumb up, fingers folded"},
    "rock":       {"emoji": "🤘", "action": "screenshot",
                   "label": "Screenshot",
                   "how": "Index + pinky up"},
    "unknown":    {"emoji": "❓", "action": "none",
                   "label": "No action",
                   "how": "Gesture not recognised"},
}


@dataclass
class GestureResult:
    gesture: str
    action: str
    label: str
    emoji: str
    fingers: dict
    fingers_up: int
    pinch_ratio: float
    confidence: float
    cursor: tuple = field(default=(0.5, 0.5))   # index-tip position

    def to_dict(self):
        return {
            "gesture": self.gesture,
            "action": self.action,
            "label": self.label,
            "emoji": self.emoji,
            "fingers": self.fingers,
            "fingers_up": self.fingers_up,
            "pinch_ratio": round(self.pinch_ratio, 3),
            "confidence": round(self.confidence, 2),
            "cursor": {"x": round(self.cursor[0], 3),
                       "y": round(self.cursor[1], 3)},
        }


def classify(landmarks) -> GestureResult:
    """Classify one frame of 21 hand landmarks into a gesture + action."""
    pts = validate_landmarks(landmarks)
    fingers = finger_states(pts)
    up = [name for name, is_up in fingers.items() if is_up]
    ratio = pinch_ratio(pts)
    is_pinch = ratio < PINCH_RATIO

    # Order matters: pinch first (thumb+index touching beats finger counts),
    # then the distinctive shapes, then plain finger counts.
    if is_pinch and not (fingers["middle"] and fingers["ring"]
                         and fingers["pinky"]):
        gesture = "pinch"
    elif up == ["thumb"]:
        gesture = "thumbs_up"
    elif set(up) == {"index", "pinky"} or set(up) == {"thumb", "index", "pinky"}:
        gesture = "rock"
    elif set(up) == {"index"} or set(up) == {"thumb", "index"}:
        gesture = "point"
    elif set(up) == {"index", "middle"} or set(up) == {"thumb", "index", "middle"}:
        gesture = "peace"
    elif set(up) == {"index", "middle", "ring"}:
        gesture = "three"
    elif len(up) == 5:
        gesture = "open_palm"
    elif len(up) == 0:
        gesture = "fist"
    elif is_pinch:
        gesture = "pinch"
    else:
        gesture = "unknown"

    # Confidence heuristic: how cleanly the shape matched. A pinch far
    # below the threshold, or an exact finger pattern, scores highest.
    if gesture == "pinch":
        confidence = max(0.55, min(0.99, 1.0 - ratio))
    elif gesture == "unknown":
        confidence = 0.35
    else:
        confidence = 0.92

    info = GESTURE_ACTIONS[gesture]
    return GestureResult(
        gesture=gesture, action=info["action"], label=info["label"],
        emoji=info["emoji"], fingers=fingers, fingers_up=len(up),
        pinch_ratio=ratio, confidence=confidence,
        cursor=pts[FINGERS["index"][3]],
    )


# ------------------------------------------------------------- cursor control
class CursorSmoother:
    """
    Turns a jittery fingertip into a smooth cursor.

    - Active-zone mapping: only the central part of the camera frame is
      used, so you never have to reach the edges of the camera view.
    - Exponential smoothing removes hand tremor.
    - A small dead-zone stops the cursor drifting when you hold still.
    """

    def __init__(self, screen_w=1920, screen_h=1080, margin=0.18,
                 smoothing=0.35, dead_zone=2.0):
        self.screen_w, self.screen_h = screen_w, screen_h
        self.margin, self.smoothing = margin, smoothing
        self.dead_zone = dead_zone
        self._pos = None

    def map_point(self, x, y):
        """Camera-normalised (x, y) -> screen pixels (mirror x for selfie view)."""
        span = 1.0 - 2 * self.margin
        nx = min(max((1.0 - x - self.margin) / span, 0.0), 1.0)  # mirrored
        ny = min(max((y - self.margin) / span, 0.0), 1.0)
        return nx * self.screen_w, ny * self.screen_h

    def update(self, x, y):
        target = self.map_point(x, y)
        if self._pos is None:
            self._pos = target
            return self._pos
        px, py = self._pos
        nx = px + (target[0] - px) * self.smoothing
        ny = py + (target[1] - py) * self.smoothing
        if math.hypot(nx - px, ny - py) < self.dead_zone:
            return self._pos
        self._pos = (nx, ny)
        return self._pos


class GestureController:
    """
    Frame-by-frame controller with anti-flicker protection.

    A gesture must be held for `hold_frames` consecutive frames before it
    fires, and one-shot actions (click, next slide...) fire only once
    until the hand changes gesture — exactly like a real remote control.
    """

    ONE_SHOT = {"click", "next_slide", "prev_slide", "start", "screenshot"}

    def __init__(self, hold_frames=3, total_slides=5):
        self.hold_frames = hold_frames
        self.total_slides = total_slides
        self.slide = 1
        self.paused = False
        self.started = False
        self.clicks = 0
        self.screenshots = 0
        self._candidate = None
        self._streak = 0
        self._fired_for = None
        self.log = []

    def process(self, landmarks):
        """Feed one frame; returns (GestureResult, fired_action_or_None)."""
        result = classify(landmarks)
        if result.gesture == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = result.gesture, 1
            self._fired_for = None

        fired = None
        if self._streak >= self.hold_frames and result.action != "none":
            if result.action in self.ONE_SHOT:
                if self._fired_for != result.gesture:
                    fired = self._apply(result.action)
                    self._fired_for = result.gesture
            else:                       # continuous: move / pause / grab
                fired = self._apply(result.action)
        return result, fired

    def _apply(self, action):
        if action == "next_slide":
            self.slide = min(self.slide + 1, self.total_slides)
        elif action == "prev_slide":
            self.slide = max(self.slide - 1, 1)
        elif action == "pause":
            self.paused = True
        elif action == "start":
            self.started, self.paused = True, False
        elif action == "click":
            self.clicks += 1
        elif action == "screenshot":
            self.screenshots += 1
        self.log.append(action)
        return action

    def state(self):
        return {
            "slide": self.slide, "total_slides": self.total_slides,
            "paused": self.paused, "started": self.started,
            "clicks": self.clicks, "screenshots": self.screenshots,
            "log": self.log[-12:],
        }

    def reset(self):
        self.__init__(hold_frames=self.hold_frames,
                      total_slides=self.total_slides)
        return self.state()
