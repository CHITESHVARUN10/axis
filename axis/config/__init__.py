"""Configuration helpers for gesture/action reference data and runtime tuning.

Config can read all JSON files from a supplied directory, defaulting to
axis/config. The live entry point loads cursor.json and differentiator.json
from --config (or that same default directory). Action bindings and gesture
signature JSON remain reference data, not runtime dispatch configuration.
User data/model storage is separate and uses AXIS_HOME, default ~/.axis.
"""

import json
from pathlib import Path

from axis.cursor.config import CursorConfig, load_cursor_config
from axis.gestures.differentiator import DifferentiatorConfig

CONFIG_DIR = Path(__file__).parent


class Config:
    def __init__(self, config_dir: Path | None = None):
        self.config_dir = Path(config_dir) if config_dir else CONFIG_DIR
        self.gestures = self._load("gestures.json")
        self.actions = self._load("actions.json")
        self.cursor = load_cursor_config(self.config_dir / "cursor.json")
        self.differentiator = DifferentiatorConfig.from_dict(
            self._load("differentiator.json")
        )

    def _load(self, name: str) -> dict:
        path = self.config_dir / name
        with open(path) as f:
            return json.load(f)


def load(config_dir: Path | None = None) -> Config:
    return Config(config_dir)
