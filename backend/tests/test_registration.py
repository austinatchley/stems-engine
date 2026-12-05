import json
import os
import subprocess
import sys
from pathlib import Path

from stemprompt import registration

BACKEND = Path(__file__).resolve().parents[1]


def _isolated_env(tmp_path):
    return dict(os.environ, HOME=str(tmp_path), APPDATA=str(tmp_path / "AppData"),
                PYTHONPATH=str(BACKEND))


def test_register_cli_writes_python_path(tmp_path):
    env = _isolated_env(tmp_path)
    r = subprocess.run([sys.executable, "-m", "stemprompt.server", "--register"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    f = tmp_path / ".config" / "StemPrompt" / "server.json"
    if sys.platform == "darwin":
        f = tmp_path / "Library" / "Application Support" / "StemPrompt" / "server.json"
    elif os.name == "nt":  # %APPDATA%, which _isolated_env points into tmp_path
        f = tmp_path / "AppData" / "StemPrompt" / "server.json"
    data = json.loads(f.read_text())
    assert Path(data["python"]).resolve() == Path(sys.executable).resolve()
    assert data["backend_dir"] == str(BACKEND)


def test_read_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(registration, "config_dir", lambda: tmp_path)
    assert registration.read() is None
    registration.register(quiet=True)
    assert registration.read()["python"] == sys.executable
