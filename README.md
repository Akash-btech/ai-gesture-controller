# 🖐️ AI Gesture Controller

**Control your computer with your hand — no mouse, no remote, no touch.**

Point to move the cursor. Pinch to click. Show a ✌️ to jump to the next
slide. Your webcam watches your hand, an AI model tracks 21 points on it
in real time, and this project turns those points into real computer
actions.

![Dashboard preview](screenshots/dashboard.png)

## ✨ The gestures

| Gesture | Hand shape | Computer action |
|---|---|---|
| ☝️ Point | Index finger up | Move cursor |
| 🤏 Pinch | Thumb tip touches index tip | Click |
| ✌️ Peace | Index + middle up | Next slide |
| 🤟 Three | Index + middle + ring up | Previous slide |
| 🖐️ Open palm | All five fingers open | Pause / stop |
| ✊ Fist | Closed fist | Grab & drag |
| 👍 Thumbs up | Thumb up | Start presentation |
| 🤘 Rock | Index + pinky up | Screenshot |

## 🧠 How it works (architecture)

```
 Webcam frame
      │
      ▼
 OpenCV ──────────────► captures + mirrors the video (selfie view)
      │
      ▼
 MediaPipe Hands ─────► AI model finds the hand, returns
      │                 21 landmarks (x, y) per hand
      ▼
 gesture_engine.py ───► pure-Python brain:
      │                   • which fingers are extended?
      │                   • thumb–index pinch distance (scale-normalised)
      │                   • gesture → action mapping
      │                   • anti-flicker: gesture must be held 3 frames,
      │                     one-shot actions fire only once
      │                   • cursor smoothing: active-zone mapping,
      │                     exponential smoothing, dead-zone anti-jitter
      ▼
 Action layer ────────► PyAutoGUI moves/clicks the real mouse and
                        presses keys (→ next slide, Space pause…)
```

The dashboard path is the same brain behind a web API:

```
 Browser dashboard ──► Flask API ──► gesture_engine.py ──► slide state,
 (canvas hand skeleton,   /api/classify   /api/control      clicks, log
  cursor, slides)         /api/demo/<g>   /api/gestures
```

**Key design decision:** the recognition engine takes *landmarks*, not
images. That means it is fully testable without a camera — demo mode
feeds it a synthetic hand skeleton (`demo_data.py`), and the same code
path runs unchanged when MediaPipe supplies real landmarks.

## 🚀 Run it

### Demo mode — no camera needed (works anywhere)

```bash
pip install -r requirements.txt
python app.py                 # dashboard → http://127.0.0.1:5000
python virtual_mouse.py --demo   # terminal demo of every gesture
```

Click a gesture (or **▶ Auto demo**) and watch the hand skeleton, the
virtual cursor and the presentation react through the live Python API.

### Camera mode — control your real PC

```bash
pip install -r requirements.txt -r requirements-camera.txt
python virtual_mouse.py --camera
```

Show gestures to your webcam: point to move the mouse, pinch to click,
✌️/🤟 to flip slides. Press **Q** in the video window to quit
(PyAutoGUI failsafe: slam the mouse into a screen corner to stop).

## 🔌 API

| Endpoint | What it does |
|---|---|
| `GET /` | Dashboard |
| `GET /health` | Service status |
| `GET /api/gestures` | Gesture → action map |
| `GET /api/demo/<gesture>` | Synthetic landmarks + classification |
| `POST /api/classify` | `{"landmarks": [[x,y], …×21]}` → gesture + action |
| `POST /api/control` | Feed a gesture/landmarks into the presentation controller |
| `POST /api/reset` | Reset slide/click state |

## ✅ Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

Tests cover: all 8 gestures classifying correctly, classification under
hand movement + tremor, pinch-distance behaviour, anti-flicker hold/fire-
once logic, slide bounds, cursor mirroring/smoothing, and the Flask API —
all without a camera.

## 🛠️ Tech stack

- **Python** — core engine (zero dependencies, pure standard library)
- **MediaPipe Hands** — real-time 21-point hand-landmark AI model
- **OpenCV** — webcam capture and video processing
- **Flask** — dashboard + JSON API
- **PyAutoGUI** — real mouse/keyboard control in camera mode
- **HTML/CSS/JS + Canvas** — live hand-skeleton dashboard

## 🔮 Future ideas

- Two-hand gestures (zoom with both hands, rotate)
- Swipe detection for scroll/volume
- Sign-language alphabet mode on the same landmark engine
- Train a small ML classifier (scikit-learn) on recorded landmarks
- Voice + gesture combo control

---

Built by **Akash Ramesh** · B.Tech Artificial Intelligence & Data Science
