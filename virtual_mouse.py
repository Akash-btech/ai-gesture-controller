"""
Real-camera mode: webcam -> MediaPipe Hands -> gesture engine -> mouse/keys.

    python virtual_mouse.py --demo     # no camera: animated synthetic hand
    python virtual_mouse.py --camera   # real webcam control (needs
                                       # requirements-camera.txt)

Camera libraries are imported lazily, so this file — and the whole
project — still runs on a machine without OpenCV / MediaPipe / a webcam.
"""
from __future__ import annotations

import argparse
import time

from demo_data import GESTURE_NAMES, make_hand
from gesture_engine import CursorSmoother, GestureController, classify

# Gesture action -> keyboard shortcut used in camera mode.
KEY_ACTIONS = {
    "next_slide": "right",
    "prev_slide": "left",
    "pause": "space",
    "start": "f5",
}


def run_demo(frames_per_gesture=6, delay=0.12):
    """Feed synthetic gestures through the real controller. No camera."""
    controller = GestureController()
    smoother = CursorSmoother()
    print("AI Gesture Controller — DEMO mode (synthetic hand, no camera)\n")
    for gesture in GESTURE_NAMES:
        for frame in range(frames_per_gesture):
            hand = make_hand(gesture, dx=0.02 * frame, wobble=0.004,
                             phase=frame * 0.9)
            result, fired = controller.process(hand)
            cursor = smoother.update(*result.cursor)
            if fired:
                print(f"  {result.emoji}  {gesture:<11} -> {fired:<12} "
                      f"cursor=({cursor[0]:.0f}, {cursor[1]:.0f})  "
                      f"slide={controller.slide}")
            time.sleep(delay)
    print("\nFinal state:", controller.state())
    return controller.state()


def run_camera(camera_index=0):  # pragma: no cover - needs real hardware
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit(
            "Camera mode needs the optional libraries:\n"
            "    pip install -r requirements-camera.txt\n"
            f"(missing: {exc.name})  —  or run with --demo instead."
        )
    try:
        import pyautogui
        pyautogui.FAILSAFE = True        # slam mouse to a corner to stop
    except ImportError:
        pyautogui = None
        print("pyautogui not installed: gestures will be printed, "
              "not sent to the OS.")

    screen_w, screen_h = (pyautogui.size() if pyautogui else (1920, 1080))
    smoother = CursorSmoother(screen_w, screen_h)
    controller = GestureController()
    hands = mp.solutions.hands.Hands(
        max_num_hands=1, min_detection_confidence=0.7,
        min_tracking_confidence=0.6)
    draw = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera_index}.")
    print("Camera mode running — show a gesture. Press Q in the window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)                    # selfie view
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            found = hands.process(rgb)
            if found.multi_hand_landmarks:
                hand = found.multi_hand_landmarks[0]
                draw.draw_landmarks(frame, hand,
                                    mp.solutions.hands.HAND_CONNECTIONS)
                landmarks = [(p.x, p.y) for p in hand.landmark]
                result, fired = controller.process(landmarks)
                x, y = smoother.update(*result.cursor)
                cv2.putText(frame, f"{result.gesture} -> {result.action}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 180), 2)
                if pyautogui:
                    if result.action == "move_cursor":
                        pyautogui.moveTo(x, y)
                    elif fired == "click":
                        pyautogui.click()
                    elif fired in KEY_ACTIONS:
                        pyautogui.press(KEY_ACTIONS[fired])
                    elif fired == "screenshot":
                        pyautogui.screenshot("gesture-screenshot.png")
            cv2.imshow("AI Gesture Controller", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Final state:", controller.state())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true",
                       help="synthetic hand, no camera (default)")
    group.add_argument("--camera", action="store_true",
                       help="real webcam control")
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()
    if args.camera:
        run_camera(args.camera_index)
    else:
        run_demo()
