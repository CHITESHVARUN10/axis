"""Camera subsystem: permissions, device discovery, low-latency capture."""

from axis.camera.camera import Camera, CameraError, Frame, ensure_permission
from axis.camera.devices import index_for, list_cameras, pick_camera, resolve_camera
from axis.camera.permissions import CameraPermission

__all__ = [
    "Camera",
    "CameraError",
    "CameraPermission",
    "Frame",
    "ensure_permission",
    "index_for",
    "list_cameras",
    "pick_camera",
    "resolve_camera",
]
