"""Axis main loop.

    camera thread (newest frame only)
        → mirror → MediaPipe landmarks (raw, ~4 ms on Apple silicon)
        → HandFeatures (3-D, palm-normalized)
        → PoseClassifier (hysteresis + debounce)
        → Engine (state machine → cursor target + commands)
        → CursorDriver thread (120 Hz glide, Quartz events)
        → HUD preview (drawn last, never delays the cursor)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from axis import __version__
from axis.settings import axis_home, load_settings

HOTKEY_HELP = "macOS virtual keycode, e.g. 101 = F9, 109 = F10"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="axis", description="Control your Mac with hand gestures.")
    p.add_argument("--version", action="version", version=f"axis {__version__}")
    p.add_argument("--camera", help='device index or name ("auto" prefers an iPhone)')
    p.add_argument("--list-cameras", action="store_true", help="list cameras and exit")
    p.add_argument("--config", type=Path, help="extra settings JSON merged over the defaults")
    p.add_argument("--mode", choices=["absolute", "relative"], help="pointer mapping mode")
    p.add_argument("--scroll", choices=["joystick", "drag"], help="scroll style")
    p.add_argument("--no-preview", dest="preview", action="store_false", help="run without the preview window")
    p.add_argument("--preview-width", type=int, default=560)
    p.add_argument("--dry-run", action="store_true", help="track and preview only; never touch the cursor")
    p.add_argument("--hotkey", type=int, help=f"global pause/resume key ({HOTKEY_HELP})")
    return p.parse_args(argv)


def _list_cameras() -> int:
    from axis.camera import list_cameras

    try:
        names = list_cameras()
    except Exception as e:
        print(f"Could not list cameras: {e}")
        return 1
    for i, n in enumerate(names):
        print(f"{i}: {n}")
    if not names:
        print("No cameras found.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        return _list_cameras()

    from axis.camera import Camera, CameraError, ensure_permission, index_for, pick_camera
    from axis.control import Engine
    from axis.gestures import PoseClassifier, compute_features
    from axis.landmarks import HandLandmarker
    from axis.macos.accessibility import is_accessibility_trusted, print_accessibility_guidance
    from axis.macos.system import display_bounds, double_click_interval, prevent_app_nap

    settings = load_settings(args.config)
    if args.camera is not None:
        settings.camera.device = args.camera
    if args.mode:
        settings.pointer.mode = args.mode
    if args.scroll:
        settings.scroll.mode = args.scroll

    # --- camera -----------------------------------------------------------
    device = pick_camera(settings.camera.device)
    try:
        ensure_permission()
        camera = Camera(device, settings.camera.width, settings.camera.height, resolver=index_for)
        camera.open()
    except (CameraError, RuntimeError) as e:
        print(f"Error: {e}")
        return 1
    print(f"Camera: {device!r}" + ("  (iPhone found automatically)" if isinstance(device, str)
                                   and str(settings.camera.device).lower() == "auto" else ""))

    landmarker = HandLandmarker(
        num_hands=1,
        min_detection_confidence=settings.tracking.min_detection_confidence,
        min_presence_confidence=settings.tracking.min_presence_confidence,
        min_tracking_confidence=settings.tracking.min_tracking_confidence,
    )

    # --- output -------------------------------------------------------------
    dry_run = args.dry_run
    if not dry_run and not is_accessibility_trusted():
        print_accessibility_guidance()
        dry_run = True
    bounds = display_bounds(settings.pointer.display)
    driver = None
    output = None
    if not dry_run:
        from axis.macos.events import CursorDriver, MacOutput

        output = MacOutput()
        driver = CursorDriver(output, settings.pointer.driver_hz, settings.pointer.driver_tau_ms)
        driver.start()
    engine = Engine(
        settings,
        bounds,
        cursor_provider=output.cursor_position if output else None,
        double_click_s=double_click_interval(),
    )
    classifier = PoseClassifier(settings.pose, settings.pinch)

    hud = None
    if args.preview:
        from axis.ui.hud import Hud

        hud = Hud(settings, width=args.preview_width)
        hud.open()

    activity = prevent_app_nap()  # noqa: F841 — keep the token alive

    def toggle_pause() -> None:
        cmds = engine.set_paused(not engine.paused)
        if driver is not None:
            driver.set_target(None)
            for c in cmds:
                driver.submit(c)
        classifier.reset()
        print("\n[paused]" if engine.paused else "\n[resumed]")
        if hud:
            hud.toast("Paused" if engine.paused else "Resumed")

    pending: List[str] = []
    hotkey = None
    if args.hotkey is not None:
        from axis.macos.hotkey import HotkeyListener

        hotkey = HotkeyListener(args.hotkey, on_press=lambda: pending.append("pause"))
        if hotkey.start():
            print(f"Global pause key: keycode {args.hotkey}")
        else:
            print("Could not install the global hotkey (needs Input Monitoring permission).")
            hotkey = None

    print(
        f"Pointer: {settings.pointer.mode}  ·  scroll: {settings.scroll.mode}  ·  "
        f"display {bounds.w:.0f}×{bounds.h:.0f} pt"
        + ("  ·  DRY RUN (cursor untouched)" if dry_run else "")
    )
    print(f"Settings: axis/config/settings.json  +  {axis_home() / 'settings.json'} (overrides)")
    print("Raise an open hand to take control. Press h in the preview for help, q to quit.")

    last_seq = 0
    last_frame_wall = time.monotonic()
    proc_ms = 0.0
    loop_fps = 0.0
    last_loop_t = time.monotonic()
    last_img: Optional[np.ndarray] = None
    last_status_print = 0.0
    errors_reported = 0
    from axis.gestures.poses import PoseReading

    reading = PoseReading()
    try:
        while True:
            while pending:
                if pending.pop() == "pause":
                    toggle_pause()

            frame = camera.read(after_seq=last_seq, timeout=0.25)
            now = time.monotonic()
            if frame is None:
                # Camera stalled: release any held button after a while.
                if now - last_frame_wall > 1.0:
                    reading = classifier.update(None)
                    out = engine.update(now, None, reading)
                    if driver is not None:
                        driver.set_target(None)
                        for c in out.commands:
                            driver.submit(c)
                if hud is not None:
                    if last_img is not None:
                        blank = (last_img * 0.4).astype(np.uint8)
                    else:
                        blank = np.zeros((int(args.preview_width * 9 / 16), args.preview_width, 3), np.uint8)
                    cv2.putText(blank, f"Waiting for camera ({camera.status})...", (20, blank.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
                    key = hud.show(blank)
                    if key in (ord("q"), 27):
                        break
                continue
            last_seq = frame.seq
            last_frame_wall = now

            t0 = time.perf_counter()
            image = cv2.flip(frame.image, 1) if settings.camera.mirror else frame.image
            try:
                hands = landmarker.process(image, frame.t)
            except Exception as e:  # e.g. a MediaPipe timestamp hiccup: skip the frame
                if not errors_reported:
                    print(f"\n[tracking error, frame skipped: {e!r}]")
                errors_reported += 1
                hands = []
            f = None
            if hands:
                f = compute_features(hands[0])
                if f.palm_px < settings.tracking.min_palm_px:
                    f = None
            reading = classifier.update(f)
            out = engine.update(frame.t, f, reading)
            if driver is not None:
                driver.set_target(out.cursor)
                driver.set_wheel(*out.wheel)
                for c in out.commands:
                    driver.submit(c)
            elapsed = (time.perf_counter() - t0) * 1000.0
            proc_ms = elapsed if proc_ms == 0 else proc_ms * 0.9 + elapsed * 0.1
            dt = now - last_loop_t
            last_loop_t = now
            if 0 < dt < 1:
                loop_fps = 1 / dt if loop_fps == 0 else loop_fps * 0.9 + (1 / dt) * 0.1

            if hud is not None:
                for c in out.commands:
                    if c.kind != "scroll" and c.label:
                        hud.toast(c.label)
                img = hud.render(image, f, reading, out, engine, loop_fps, proc_ms, camera.status)
                last_img = img
                key = hud.show(img)
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    toggle_pause()
                elif key in (ord("h"), ord("H"), ord("?")):
                    hud.show_help = not hud.show_help
                elif key in (ord("m"), ord("M")):
                    settings.pointer.mode = "relative" if engine.pointer.absolute else "absolute"
                    for c in engine.reset():  # re-engage cleanly in the new mode
                        if driver is not None:
                            driver.submit(c)
                    hud.toast(f"Pointer: {settings.pointer.mode}")
            elif now - last_status_print > 0.5:
                last_status_print = now
                msg = f"{out.state:<12} pose={reading.pose:<13} {loop_fps:4.0f} fps {proc_ms:4.1f} ms"
                if f is not None:
                    msg += f"  click={f.pinch_index:.2f}"
                print("\r" + msg + " " * 8, end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if driver is not None:
            driver.set_target(None)
            if engine.button_down:
                from axis.control.engine import Command

                x, y = engine.pointer.pos
                driver.submit(Command("up", "left", x, y))
            driver.stop()
        if hotkey is not None:
            hotkey.stop()
        if hud is not None:
            hud.close()
        landmarker.close()
        camera.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
