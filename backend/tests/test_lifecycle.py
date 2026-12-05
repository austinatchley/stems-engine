"""Real processes: --detach launch, loading -> ok, reuse, /shutdown, error state."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
# Servers register themselves on start (server.json in the user's config dir).
# Point HOME/APPDATA at a throwaway folder so tests never touch the real one.
FAKE_HOME = tempfile.mkdtemp(prefix="stemprompt-test-home-")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def run_cli(*args, timeout=90):
    env = dict(os.environ, PYTHONPATH=str(BACKEND), HOME=FAKE_HOME,
               APPDATA=str(Path(FAKE_HOME) / "AppData"), USERPROFILE=FAKE_HOME)
    return subprocess.run([sys.executable, "-m", "stemprompt.server", *args],
                          capture_output=True, text=True, timeout=timeout, env=env, cwd=BACKEND)


@pytest.fixture
def server(tmp_path):
    port = free_port()
    log = tmp_path / "server.log"
    common = ["--port", str(port), "--log-file", str(log), "--cache-dir", str(tmp_path / "c"),
              "--output-dir", str(tmp_path / "o"), "--dev-fake-separators",
              "--dev-fake-delay", "0.1"]
    yield port, log, common
    try:
        call(port, "/shutdown", {}, "POST")
    except Exception:
        pass


def wait_status(port, want, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        try:
            _, h = call(port, "/health")
            if h["status"] == want:
                return h
        except Exception:
            pass
        time.sleep(0.1)
    raise AssertionError(f"never reached {want}")


def test_detach_loading_ready_reuse_shutdown(server):
    port, log, common = server
    t = time.time()
    r = run_cli("--detach", *common)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "started" in r.stdout
    assert time.time() - t < 30

    # Port is bound before the model loads: other endpoints say "starting".
    code, h = call(port, "/health")
    if h["status"] == "loading":
        code, body = call(port, "/plan", {"prompt": "drums"}, "POST")
        assert code == 503 and "starting" in body["detail"]

    h = wait_status(port, "ok")
    assert h["profile"]["model"] == "fake"
    assert call(port, "/plan", {"prompt": "drums"}, "POST")[0] == 200

    # Second launch (e.g. another plugin instance) reuses the running server.
    r2 = run_cli("--detach", *common)
    assert r2.returncode == 0 and "already running" in r2.stdout
    assert call(port, "/health")[1]["pid"] == h["pid"]

    assert call(port, "/shutdown", {}, "POST")[0] == 202
    for _ in range(50):
        try:
            call(port, "/health")
        except Exception:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("server did not stop")
    assert "ready" in log.read_text()


def test_foreground_refuses_busy_port(server):
    port, log, common = server
    assert run_cli("--detach", *common).returncode == 0
    r = run_cli(*common, timeout=30)
    assert r.returncode != 0 and "already in use" in (r.stdout + r.stderr)


def test_load_failure_is_reported_not_fatal(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("demucs")
    port = free_port()
    args = ["--port", str(port), "--log-file", str(tmp_path / "l.log"),
            "--cache-dir", str(tmp_path / "c"), "--model", "no_such_model", "--device", "cpu"]
    assert run_cli("--detach", *args).returncode == 0
    try:
        h = wait_status(port, "error", timeout=60)
        assert "no_such_model" in h["error"]
        code, body = call(port, "/plan", {"prompt": "drums"}, "POST")
        assert code == 503 and "failed to start" in body["detail"]
    finally:
        call(port, "/shutdown", {}, "POST")



def test_launch_that_loses_the_port_race_reports_the_winner(tmp_path, monkeypatch, capsys):
    """Opening the window and dropping a clip can launch at the same moment. The
    loser's server exits (port taken) before the winner answers /health; the
    loser must report the winner's server, not a failure with a log dump."""
    from stemprompt import launcher

    answers = iter([None])  # first check: nothing running yet; after that, the winner
    monkeypatch.setattr(launcher, "health",
                        lambda port: next(answers, {"status": "loading", "pid": 42}))
    monkeypatch.setattr(launcher, "port_in_use", lambda port: False)

    class LostRace:  # our server already exited: bind failed
        pid, returncode = 1, 1

        def __init__(self, *a, **kw):
            pass

        def poll(self):
            return 1
    monkeypatch.setattr(launcher.subprocess, "Popen", LostRace)

    assert launcher.detach([], 1, tmp_path / "server.log") == 0
    assert "already running" in capsys.readouterr().out
