# Axis

An open-source gesture controller for macOS. A webcam tracks your hand and moves the system cursor, clicks, drags, and scrolls. Recognition runs on-device. This is a Python development harness with an OpenCV interface; the longer-term product requirements are in [PRD.md](PRD.md).

## Setup

Use Python 3.11 with the versions pinned in `requirements.txt`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads the MediaPipe hand landmarker model (~8 MB) into `~/.axis/models/`. Subsequent inference uses the local model. No camera frames or gesture recordings are uploaded.

Grant Camera permission to the terminal or IDE running Axis. For real cursor actions, also grant that host app Accessibility permission under System Settings → Privacy & Security, then relaunch Axis.

## Using the controller

```bash
python main.py --cursor-mode control
```

If Accessibility permission is missing, Axis falls back to a visual avatar cursor; it cannot interact with applications in that mode. Watch the startup message for the effective mode.

| Action | Gesture |
|---|---|
| Move / hover | Open palm; drift your hand |
| Left click | Bring thumb and index together, then release within about 0.6 seconds |
| Double click | Two pinch-releases within 0.5 seconds at the same spot |
| Right click | Hold the pinch still for about 0.6 seconds |
| Drag | Hold a pinch for at least 0.3 seconds and move; release to drop |
| Scroll | Extend index and middle, relax/curl the pinky, then move your hand |
| Freeze / re-center | Make a fist, or take your hand out of view |

A thumb+index+middle pinch also works, but the middle finger no longer needs to touch the thumb. A closed fist cancels a pending click. Cursor gain drops as the index approaches the thumb, and the release frame clicks at the position already aimed at, helping with small targets such as Dock icons.

### Getting a steady scroll

1. Position the cursor over the content with an open palm.
2. Extend index and middle while curling the pinky. Thumb and ring position are ignored. The label **Two fingers ready — move to scroll** means the pointer is held still and the scroll pose is armed.
3. Stroke upward or downward to scroll in that direction. Horizontal strokes work too, following the mirrored preview.
4. Pause briefly (four still frames, about 0.13 seconds at 30 fps) before reversing direction, or make a fist to reset and re-center.
5. Open the palm to return to pointer movement. A short 0.35-second settling period keeps the pointer steady on leaving scroll mode.

An open palm moves the pointer; it does not scroll. Scroll direction locks after about 0.12 palm-sizes of travel, including slow travel accumulated over multiple frames. A slightly curled pinky is accepted, and one missed pose frame pauses wheel output without switching back to pointer movement.

Wheel output follows new travel along the locked direction. Backward jitter and returning to the same point produce no extra wheel events. Small movements accumulate past a one-pixel noise threshold; per-frame output is capped. After a pause, a new stroke can lock to another direction.

Zoom recognition is **off by default** because closing/opening a click pinch also changes thumb-index spread. `--zoom` (or `zoom_enabled` in the recognition config) enables experimental zoom labels; there is currently no OS zoom action. Formed click pinches take priority. Zoom is not a training target.

### Modes and options

```bash
python main.py                       # auto: control if trusted, otherwise avatar
python main.py --cursor-mode avatar  # click-through visual arrow only
python main.py --cursor-mode real    # pointer movement; optional pinch clicks
python main.py --cursor-mode real --clicks
python main.py --no-cursor            # recognition and debug view only
python main.py --no-debug             # no preview window
python main.py --list-cameras
python main.py --camera "iphone"      # case-insensitive camera-name substring
python main.py --hands 2              # detect two hands; primary hand drives gestures
python main.py --timeout 60
python main.py --hotkey 97            # optional global keycode toggles cursor control
python main.py --config /path/to/config
```

`control` mode provides scrolling, dragging, and timed clicks. `real` mode moves the pointer and optionally clicks when a pinch first appears; it does not run the control-mode action state machine. The avatar is a separate AppKit arrow; it cannot click or scroll apps.

The camera opens when Axis starts. The inactivity timer and hotkey gate cursor control; **they do not stop the camera or inference**. Hand detection refreshes activity automatically unless the hotkey has forced the session off. Quit Axis to release the camera. Camera-off-by-default sessions remain a PRD requirement, not current behavior.

Press **q** or **Ctrl+C** to quit, **t** or **?** for the tutorial, and **ESC** to cancel a recording. Ring colors indicate tracking (green), clutch (yellow), dragging (blue), and scrolling (purple).

### Camera and performance

Camera capture requests 640×480. MediaPipe extracts 21 normalized landmarks per hand with EMA smoothing; one hand is tracked by default. The primary hand is the highest-confidence detection. RGB conversion and mirrored preview buffers are reused. A stalled camera stream triggers rate-limited reopen attempts, useful when a Continuity Camera disconnects.

For iPhone input, enable Continuity Camera on the phone, check `--list-cameras`, and select its name with `--camera`. Availability depends on the macOS Continuity Camera connection.

## Training

Scrolling works through geometric rules without training. Templates can refine a scroll label for a user's motion, but cannot change its geometric direction.

The debug navbar offers **Scroll Down**, **Scroll Up**, **Scroll Left**, **Scroll Right**, and **Custom**. Click the selector or press **1–5** / **[** / **]** to choose a target, then **TRAIN**.

- Each window records 20 seconds. Perform repeated strokes with short pauses between them.
- Recordings are split into strokes and converted into compact path embeddings with finger-pattern and speed features. Only these templates are saved to `~/.axis/motions.json`; raw recordings are not persisted.
- For a named scroll target, return strokes in the opposite direction are discarded. Inconsistent named templates from older sessions are ignored during label matching.
- Windows repeat until **STOP**. Every three windows, a background terminal prompt asks whether to continue. The camera keeps running while the prompt waits.
- Training uses the primary hand, even with `--hands 2`. `Custom` stores motion templates that can refine scroll labels; it does not create arbitrary new action handlers.

An unknown pose held for about 0.3 seconds can be named in a terminal prompt and saved as a static signature in `~/.axis/gestures.json`. Custom static signatures are loaded, but returning their labels/actions from recognition is not yet implemented.

## Runtime structure and configuration

`main.py` coordinates the live pipeline:

```text
OpenCV camera → MediaPipe landmarks → GestureRecognizer
    → MotionDifferentiator / static poses → ControlState
    → RelativePointer / Quartz events + AppKit overlay + OpenCV debug view
```

| Code | Responsibility |
|---|---|
| `axis/camera/` | Camera permissions, discovery, capture, reconnect |
| `axis/landmarks/` | Model cache, MediaPipe detection, landmark smoothing |
| `axis/gestures/` | Pose rules, scroll stroke state, optional zoom, training/templates |
| `axis/cursor/` | Interaction state, relative movement, filters, overlay |
| `axis/macos/` | Accessibility checks and actual Quartz mouse events |
| `axis/session/` | Inactivity gate and optional global hotkey |
| `axis/ui/` | Preview, training navbar, tutorial, action feedback |
| `axis/pipeline/` | Interface sketches for future modularization; no runtime implementations |

Runtime configuration defaults to `axis/config/`. `--config` selects another directory for `cursor.json` and `differentiator.json`; missing files use defaults. User data and the model cache use `~/.axis/`, overridable with `AXIS_HOME`.

- **`cursor.json`**: mode, mirroring, pointer gain/smoothing, click/drag timings, `control.scroll_gain_px`, `control.scroll_max_px`, and `control.scroll_deadzone_px`. Reduce `scroll_gain_px` if strokes scroll too far.
- **`differentiator.json`**: scroll displacement threshold, pose debounce, relaxed-pinky margin, stop threshold/frame count, template scoring, and optional zoom. These settings are loaded by the live recognizer.
- **`actions.json`**: proposed action bindings. Current control actions are implemented in Python; editing this file does not rebind them.
- **`gestures.json`**: reference built-in signatures. Runtime built-ins are constructed in `recognizer.py`; this file is not the source of runtime pose rules.

## Tests and current limitations

```bash
python -m pytest tests/ -q
```

Tests use synthetic landmark sequences and mocked camera/OS calls. They cover pose recognition, slow and jittering scroll strokes, direction locking/re-arming, pinch approach/release, click targeting, lost-hand drag release, training, filters, and configuration. Passing these tests does not replace live webcam testing across hands, lighting, and camera angles.

Recognition uses geometric thresholds and template matching, with no automatic personal calibration. Most static poses require three consecutive frames; a held pinch uses a wider release threshold and two release frames to tolerate jitter. A scroll stroke suppresses reversal until a pause or pose reset. Multi-monitor layouts with negative display coordinates are not fully supported. Window management, navigation actions, plugins, configurable action handlers, and native app packaging remain planned.

## Dependencies

Pinned in `requirements.txt`: MediaPipe, OpenCV, NumPy, and PyObjC frameworks for Quartz, AVFoundation, Cocoa, and ApplicationServices. There is no web service or cloud inference dependency.

## License

[MIT](LICENSE).
