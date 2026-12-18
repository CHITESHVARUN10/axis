"""Low-latency camera capture.

A background thread reads frames as fast as the device delivers them and
keeps only the newest one. The tracking loop therefore never processes a
stale, queued frame, which was the main source of cursor lag: OpenCV's
AVFoundation backend buffers frames, and any slow loop iteration used to
push every later frame further behind real time.

The device is re-resolved by name on every (re)open, so an iPhone used as a
Continuity Camera that locks, sleeps or reconnects comes back even when its
device index changes.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Union

import cv2
import numpy as np

from axis.camera.permissions import (
    CameraPermission,
    check_camera_permission,
    request_camera_permission,
)

Device = Union[int, str]


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened."""


@dataclass
class Frame:
    image: np.ndarray  # BGR
    t: float           # time.monotonic() when the frame was read
    seq: int           # increasing frame counter


def ensure_permission() -> None:
    """Raise CameraError when camera access is definitively denied.

    A bare Python process has no Info.plist, so the request is attributed to
    the terminal/IDE hosting it and may silently no-op; opening the device is
    the real test.
    """
    try:
        status = check_camera_permission()
        if status == CameraPermission.NOT_DETERMINED:
            status = request_camera_permission()
    except RuntimeError:
        return
    if status in (CameraPermission.DENIED, CameraPermission.RESTRICTED):
        raise CameraError(
            "Camera permission denied. Allow camera access for your terminal "
            "app in System Settings → Privacy & Security → Camera, then "
            "restart it."
        )


class Camera:
    """Threaded latest-frame camera reader."""

    STALL_S = 2.0          # no frame for this long → reopen
    REOPEN_EVERY_S = 3.0

    def __init__(
        self,
        device: Device = 0,
        width: int = 1280,
        height: int = 720,
        resolver: Optional[Callable[[Device], int]] = None,
        capture_factory: Callable[..., "cv2.VideoCapture"] = None,
    ):
        self.device = device
        self.width = width
        self.height = height
        self._resolver = resolver
        self._factory = capture_factory or self._default_factory
        self._cap = None
        self._lock = threading.Condition()
        self._frame: Optional[Frame] = None
        self._seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_frame_t = 0.0
        self._fps = 0.0
        self.status = "closed"

    # --- lifecycle --------------------------------------------------------

    @staticmethod
    def _default_factory(index: int):
        return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    def _resolve_index(self) -> int:
        if isinstance(self.device, int):
            return self.device
        if self._resolver is not None:
            return self._resolver(self.device)
        return int(self.device)

    def _open_capture(self) -> None:
        index = self._resolve_index()
        cap = self._factory(index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"Could not open camera {self.device!r}. Make sure no other "
                "app is using it (python main.py --list-cameras shows devices)."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def open(self) -> None:
        """Open the device and start the reader thread."""
        if self._running:
            return
        self._open_capture()
        self._running = True
        self._last_frame_t = time.monotonic()
        self.status = "live"
        self._thread = threading.Thread(target=self._run, name="axis-camera", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.status = "closed"
        with self._lock:
            self._lock.notify_all()

    # --- reader thread ----------------------------------------------------

    def _run(self) -> None:
        last_reopen = 0.0
        while self._running:
            cap = self._cap
            ok, image = (False, None)
            if cap is not None:
                try:
                    ok, image = cap.read()
                except cv2.error:
                    ok = False
            now = time.monotonic()
            if ok and image is not None:
                with self._lock:
                    self._seq += 1
                    dt = now - self._last_frame_t
                    if 0 < dt < 1.0:
                        inst = 1.0 / dt
                        self._fps = inst if self._fps == 0 else self._fps * 0.9 + inst * 0.1
                    self._last_frame_t = now
                    self._frame = Frame(image=image, t=now, seq=self._seq)
                    self.status = "live"
                    self._lock.notify_all()
                continue
            # No frame: maybe a transient hiccup, maybe the iPhone went away.
            if now - self._last_frame_t >= self.STALL_S:
                self.status = "reconnecting"
                if now - last_reopen >= self.REOPEN_EVERY_S:
                    last_reopen = now
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                    try:
                        self._open_capture()
                    except Exception:
                        pass
            time.sleep(0.01)

    # --- consumer API -----------------------------------------------------

    def read(self, after_seq: int = 0, timeout: float = 0.5) -> Optional[Frame]:
        """Return the newest frame with ``seq > after_seq``.

        Waits up to ``timeout`` seconds for one to arrive; returns None on
        timeout so the caller can keep its UI responsive.
        """
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._frame is None or self._frame.seq <= after_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    return None
                self._lock.wait(remaining)
            return self._frame

    @property
    def fps(self) -> float:
        return self._fps


__all__ = ["Camera", "CameraError", "Frame", "ensure_permission"]
