"""Capture interface sketch; live implementation is axis/camera/.

Proposed stage interface: start(), read() -> BGR frame | None, stop(),
on_frames(callback). main.py currently uses Camera directly.
"""
