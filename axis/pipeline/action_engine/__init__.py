"""Future Action Registry interface sketch; no runtime implementation here.

Proposed interface: resolve(gesture_id) -> Action | None.
Current actions route through axis/cursor/control.py and main.py; editing
axis/config/actions.json does not rebind those handlers.
"""
