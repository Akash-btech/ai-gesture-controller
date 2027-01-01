"""
Synthetic hand landmarks for demo mode — no camera needed.

Builds a believable 21-point MediaPipe-style hand skeleton for every
gesture, so the dashboard, the API and the tests all work on any
machine, even one without a webcam, OpenCV or MediaPipe installed.
"""
from __future__ import annotations

import math

# Knuckle (MCP) positions of a relaxed right hand, wrist at bottom centre.
_MCP = {
    "index":  (0.42, 0.52),
    "middle": (0.50, 0.50),
    "ring":   (0.58, 0.52),
    "pinky":  (0.65, 0.56),
}
_FINGER_LEN = {"index": 0.30, "middle": 0.34, "ring": 0.30, "pinky": 0.22}
_SPREAD = {"index": -0.06, "middle": -0.01, "ring": 0.05, "pinky": 0.10}
_WRIST = (0.52, 0.88)


def _finger_chain(name, extended):
    """4 points (MCP, PIP, DIP, TIP) for one finger."""
    mx, my = _MCP[name]
    length = _FINGER_LEN[name]
    spread = _SPREAD[name]
    if extended:
        # Straight up, slight fan-out.
        return [(mx + spread * t, my - length * t)
                for t in (0.0, 0.38, 0.68, 1.0)]
    # Folded: rises a little, then curls back down into the palm.
    return [
        (mx, my),
        (mx + spread * 0.3, my - length * 0.34),
        (mx + spread * 0.2, my - length * 0.30),
        (mx, my - length * 0.08),
    ]


def _thumb_chain(extended, pinch=False):
    """4 points (CMC, MCP, IP, TIP) for the thumb."""
    if pinch:
        # Tip meets the index fingertip area.
        return [(0.42, 0.76), (0.38, 0.64), (0.37, 0.54), (0.375, 0.46)]
    if extended:
        # Sticking out to the left and up.
        return [(0.44, 0.78), (0.36, 0.70), (0.29, 0.62), (0.23, 0.53)]
    # Folded across the palm.
    return [(0.44, 0.78), (0.43, 0.70), (0.45, 0.65), (0.48, 0.62)]


# gesture -> (thumb_up, index, middle, ring, pinky, pinch?)
_POSES = {
    "point":     (False, True,  False, False, False, False),
    "pinch":     (False, True,  False, False, False, True),
    "peace":     (False, True,  True,  False, False, False),
    "three":     (False, True,  True,  True,  False, False),
    "open_palm": (True,  True,  True,  True,  True,  False),
    "fist":      (False, False, False, False, False, False),
    "thumbs_up": (True,  False, False, False, False, False),
    "rock":      (False, True,  False, False, True,  False),
}

GESTURE_NAMES = list(_POSES)


def make_hand(gesture, dx=0.0, dy=0.0, wobble=0.0, phase=0.0):
    """
    Return 21 landmarks for `gesture`.

    dx/dy shift the whole hand (cursor movement), wobble+phase add a
    small lifelike tremor for animation frames.
    """
    if gesture not in _POSES:
        raise ValueError(f"unknown demo gesture: {gesture!r} "
                         f"(choose from {GESTURE_NAMES})")
    thumb_up, index, middle, ring, pinky, pinch = _POSES[gesture]

    pts = [None] * 21
    pts[0] = _WRIST
    pts[1:5] = _thumb_chain(thumb_up, pinch=pinch)
    if pinch:
        # Index curls down so its tip touches the thumb tip.
        pts[5:9] = [(0.42, 0.52), (0.40, 0.42), (0.385, 0.42), (0.38, 0.455)]
    else:
        pts[5:9] = _finger_chain("index", index)
    pts[9:13] = _finger_chain("middle", middle)
    pts[13:17] = _finger_chain("ring", ring)
    pts[17:21] = _finger_chain("pinky", pinky)

    out = []
    for i, (x, y) in enumerate(pts):
        tremor = wobble * math.sin(phase + i * 0.7) if wobble else 0.0
        out.append([round(min(max(x + dx + tremor, 0.0), 1.0), 4),
                    round(min(max(y + dy + tremor * 0.6, 0.0), 1.0), 4)])
    return out


# Hand-skeleton connections for drawing (MediaPipe HAND_CONNECTIONS).
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
