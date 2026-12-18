"""Camera discovery via AVFoundation.

OpenCV's AVFoundation backend opens devices by index, in the same order
AVFoundation enumerates them. Names are resolved to indices here so
``--camera iphone`` keeps working when devices connect and the order shifts.
"""

from __future__ import annotations

from typing import List, Optional, Union

# Substrings that identify an iPhone/iPad used as a Continuity Camera.
PREFERRED_NAMES = ("iphone", "continuity", "ipad")


def _av_devices():
    from AVFoundation import AVCaptureDevice, AVMediaTypeVideo

    return AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo) or []


def list_cameras() -> List[str]:
    """Localized names of all video capture devices, in index order."""
    names = []
    for d in _av_devices():
        try:
            names.append(str(d.localizedName()))
        except Exception:
            names.append("?")
    return names


def resolve_camera(name: str, names: Optional[List[str]] = None) -> Optional[int]:
    """Index of the first device whose name contains ``name`` (case-insensitive)."""
    wanted = name.lower().strip()
    names = list_cameras() if names is None else names
    for i, n in enumerate(names):
        if wanted and wanted in n.lower():
            return i
    return None


def pick_camera(device: Union[str, int], names: Optional[List[str]] = None) -> Union[str, int]:
    """Turn the ``camera.device`` setting into something Camera can open.

    - an int / digit string → that index
    - "auto" → the iPhone (Continuity Camera) if one is connected, else 0
    - any other string → that name (re-resolved on every reconnect)
    """
    if isinstance(device, int):
        return device
    text = str(device).strip()
    if text.isdigit():
        return int(text)
    if text.lower() in ("", "auto"):
        try:
            names = list_cameras() if names is None else names
        except Exception:
            return 0
        for i, n in enumerate(names):
            if any(p in n.lower() for p in PREFERRED_NAMES):
                return n
        return 0
    return text


def index_for(device: Union[str, int]) -> int:
    """Resolver used by Camera on every (re)open."""
    if isinstance(device, int):
        return device
    idx = resolve_camera(device)
    if idx is None:
        raise RuntimeError(f"no camera named {device!r} is connected")
    return idx


__all__ = ["PREFERRED_NAMES", "index_for", "list_cameras", "pick_camera", "resolve_camera"]
