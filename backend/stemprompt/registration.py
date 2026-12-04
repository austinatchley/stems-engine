"""Tells the plugin where this backend is installed, so nobody has to type a
Python path into the plugin.

Writes `server.json` next to the plugin's own settings file:

    Windows  %APPDATA%\\StemPrompt\\server.json
    macOS    ~/Library/Application Support/StemPrompt/server.json
    Linux    ~/.config/StemPrompt/server.json

(the same folders JUCE's PropertiesFile uses for the plugin, see
plugin/Source/AppSettings.cpp). Written by `stemprompt-server --register` and
refreshed on every server start. The last venv to register wins.

Never imports torch.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from . import __version__


def config_dir() -> Path:
    home = Path.home()
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", home / "AppData" / "Roaming")) / "StemPrompt"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "StemPrompt"
    return home / ".config" / "StemPrompt"  # matches the plugin, which ignores XDG


def registration_file() -> Path:
    return config_dir() / "server.json"


def register(quiet: bool = False) -> Path:
    path = registration_file()
    data = {
        "python": sys.executable,
        "version": __version__,
        "backend_dir": str(Path(__file__).resolve().parents[1]),
        "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)  # atomic: the plugin never reads a half-written file
    except OSError as e:
        if not quiet:
            print(f"[stemprompt] could not write {path}: {e}")
        return path
    if not quiet:
        print(f"[stemprompt] registered {sys.executable}\n[stemprompt] -> {path}")
    return path


def read() -> dict | None:
    try:
        return json.loads(registration_file().read_text())
    except (OSError, ValueError):
        return None
