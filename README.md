# Axis

Control your Mac with hand gestures. A camera (an iPhone via Continuity Camera works best) watches your hand; Axis moves the real macOS cursor, clicks, drags, scrolls and fires shortcuts. Everything runs on-device; no frames leave your Mac.

Website: https://chiteshvarun10.github.io/axis/

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads the MediaPipe hand model (~8 MB) to `~/.axis/models/`.

Grant your terminal (or IDE) two permissions in **System Settings → Privacy & Security**, then restart it:

- **Camera**, to see your hand
- **Accessibility**, to move the cursor and click. Without it Axis runs in dry-run mode: tracking and preview only.

### Using your iPhone as the camera

With `"device": "auto"` (the default), Axis picks a connected iPhone automatically and falls back to the first camera otherwise. `python main.py --list-cameras` shows what is available. `--camera 1` or `--camera "c270"` forces a specific device.

- Mount the phone in **landscape**, near the top or bottom of your display, facing you.
- Sit so your raised hand is roughly 40–100 cm from the phone. Even light on your hand matters more than resolution.
- If the wireless stream stutters, connect the phone with a USB cable. When the stream drops (phone locked or moved), Axis reconnects by itself.

## Gestures

Raise your hand, palm toward the camera, to take control. Lower it, or drop it out of view, to give control back, for example while typing.

| Gesture | Action |
|---|---|
| **Open hand**, move it | Move the cursor. The box in the preview spans your whole screen. |
| **Pinch** thumb + index, release | Left click. Two quick pinches = double click, three = triple. |
| **Pinch and move** a few cm in one direction | Press and drag; release to drop. A shaky hand or fingers springing open never counts as a drag. |
| **Pinch** thumb + **middle** finger | Right click. |
| **V** (index + middle up, ring + pinky down; a half-curled ring finger is fine), then move | Scroll. Works like a joystick: hold the V still for a moment (that spot becomes the start point), then the further you move from it, the faster it scrolls, from a slow reading pace to fast. Back to the start point = stop; open the hand = stop. Up/down and left/right. Scrolling glides at 120 Hz. |
| **Three fingers** up, quick flick | Swipe → right = Back (`cmd+[`), left = Forward (`cmd+]`), up = Mission Control, down = App windows. |
| **Fist** | Freeze the cursor (relative mode: clutch to re-centre your hand). |

When you pause, the cursor holds steady and ignores small wobble until you clearly move. Reaching the edge of the box always takes the cursor to the screen edge, so the menu bar and the Dock are easy to hit. The cursor also slows down as your thumb approaches a fingertip, and it is locked while you pinch, so clicks land exactly where you aimed. It stays locked for a moment after release, so springing your fingers open doesn't nudge it. A real fist is never read as a click, even though the thumb touches the index finger.

### The preview window

- **Header**: current state, the last action, camera frame rate and processing time.
- **Skeleton**: fingertip rings turn green when a finger counts as extended.
- **click / right meters**: the live thumb-to-fingertip gap. The pinch starts at the green tick and releases at the yellow tick. A grey bar means the fingertips are tucked into the palm (a fist, so it's ignored).
- While scrolling, an arrow shows your offset from the start point; the small circle is the dead zone (hand wobble inside it never scrolls). The header shows the direction and speed.

Keys (with the preview focused): **space** pause/resume, **m** absolute/relative pointer, **h** cheat sheet, **q** quit. `--hotkey 101` adds a global pause key (F9); this needs Input Monitoring permission.

## Tuning

Defaults live in [`axis/config/settings.json`](axis/config/settings.json). Put only the keys you want to change in `~/.axis/settings.json`, for example:

```json
{
  "pointer": { "zone": [0.25, 0.15, 0.75, 0.60] },
  "pinch":   { "enter": 0.34, "release": 0.48 },
  "scroll":  { "max_speed": 1600, "invert": true },
  "actions": { "swipe_left": "ctrl+right", "swipe_right": "ctrl+left" }
}
```

| Setting | What it does |
|---|---|
| `pointer.zone` | Region of the camera image `[x0, y0, x1, y1]` that maps to the full screen. Smaller = less arm movement, more sensitivity. |
| `pointer.mode` | `absolute` (cursor goes where your hand is) or `relative` (trackpad-like, with acceleration). Also `--mode`. |
| `pointer.dwell_radius_px`, `dwell_gain`, `dwell_ms` | Steady hold: once your hand rests, wobble within this radius barely moves the cursor ("steady" shows in the preview). Raise the radius if it still shakes; set `dwell_ms` to 0 to turn it off. |
| `pointer.edge_pull` | How firmly the cursor snaps to a screen edge when your hand reaches the edge of the box (menu bar, Dock). |
| `pointer.min_cutoff` / `beta` | Smoothing. Lower `min_cutoff` = steadier when still; higher `beta` = less lag when moving fast. |
| `pointer.display` | `main` or `all` (span every display). |
| `pinch.enter` / `release` | Click thresholds as a fraction of palm length; watch the **click** meter to pick values for your hand. |
| `pinch.min_reach` | Lower it if pinches show a grey meter. |
| `pinch.drag_start` | How far (palm lengths) a pinch must deliberately move to become a drag. Raise it if clicks still turn into drags. |
| `pinch.travel_smoothing`, `drag_delay_ms` | Jitter filtering on pinch movement, and how long movement is ignored while the pinch closes. |
| `pinch.hold_ms` | Set e.g. `450` to also press the button when a still pinch is held that long (off by default). |
| `scroll.mode` | `joystick` (default) or `drag` (content follows your hand). Also `--scroll`. |
| `scroll.deadzone`, `range`, `min_speed`, `max_speed`, `invert` | Scroll feel: wobble allowed before scrolling, how far to move for full speed, slowest and fastest speed (px/s), direction. |
| `scroll.settle_ms`, `smoothing_ms` | How long the start point follows the hand while the V forms; how much hand tremor is smoothed out. |
| `pose.scroll_ring_max` | How far the ring finger may stay up and still count as a V (raise it if scrolling keeps turning into a swipe). |
| `actions.swipe_*` | Any shortcut: `cmd`, `ctrl`, `alt`/`opt`, `shift`, `fn` + a key (`a`–`z`, `0`–`9`, `left`, `up`, `tab`, `space`, `f1`–`f12`, `[`, `]`, ...). |
| `engage.min_upright` | How upright your hand must be to take control. |

`--config file.json` merges one more file on top (handy for per-setup profiles).

## How it works

```text
camera thread (keeps only the newest frame)
  → mirror → MediaPipe hand landmarks (~4 ms on Apple silicon)
  → features from 3-D world landmarks, divided by palm length
  → pose classifier (per-finger hysteresis, short debounce)
  → interaction engine (state machine → cursor target + commands)
  → 120 Hz cursor thread (glides between frames, posts Quartz events)
  → preview HUD
```

| Code | Role |
|---|---|
| `axis/camera/` | Device discovery (iPhone auto-pick), threaded latest-frame capture, reconnect |
| `axis/landmarks/` | Model download, MediaPipe wrapper (image + world landmarks) |
| `axis/gestures/` | `features.py` (3-D measurements), `poses.py` (classification) |
| `axis/control/` | `pointer.py` (zone mapping, One Euro filter, precision), `engine.py` (gestures → actions) |
| `axis/macos/` | Quartz events + cursor driver, displays, App Nap opt-out, permissions, hotkey |
| `axis/ui/hud.py` | Preview window |
| `axis/settings.py` | Typed settings with user overrides |

Why it feels faster than before: frames are never queued, landmarks are smoothed once (on the cursor target only) instead of three times, the cursor is updated at 120 Hz instead of 30, and the process opts out of App Nap so macOS doesn't throttle it when the preview window is covered.

## Tests

```bash
python -m pytest -q
```

The tests cover pose classification on real MediaPipe output (from public MediaPipe test images) and on synthetic 3-D hands, plus the interaction engine, pointer mapping, Quartz event construction (with a fake Quartz), the camera reader, and settings. Live feel still depends on your camera, lighting and hand. Use the preview meters to tune.

## License

[MIT](LICENSE).
