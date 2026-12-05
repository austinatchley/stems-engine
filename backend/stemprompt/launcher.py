"""Background start for the server (`stemprompt-server --detach`).

The plugin runs `<python> -m stemprompt.server --detach ...`. This module
re-launches the same command without `--detach` as a fully detached process:
no console window on Windows, its own session on macOS/Linux, output going to
a log file. It survives the plugin and FL closing. It then waits until the
new server is listening and exits with 0.

It never imports torch, so it returns in about a second plus the server's own
start time (the server binds its port before loading the model).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DETACH_WAIT_S = 60.0


def default_log_file() -> Path:
    home = Path.home()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", home)) / "StemPrompt"
    elif sys.platform == "darwin":
        base = home / "Library" / "Logs" / "StemPrompt"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")) / "stemprompt"
    return base / "server.log"


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def health(port: int, timeout: float = 1.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _child_argv(argv: list[str] | None) -> list[str]:
    args = list(sys.argv[1:] if argv is None else argv)
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--detach":
            continue
        if a == "--log-file":
            skip = True
            continue
        if a.startswith("--log-file="):
            continue
        out.append(a)
    return [sys.executable, "-m", "stemprompt.server", *out]


def detach(argv: list[str] | None, port: int, log_file: Path | None) -> int:
    existing = health(port)
    if existing is not None:
        print(f"[stemprompt] already running on port {port} "
              f"(status: {existing.get('status')}, pid {existing.get('pid')})")
        return 0
    if port_in_use(port):
        print(f"[stemprompt] port {port} is in use by something that isn't StemPrompt")
        return 2

    log_file = Path(log_file) if log_file else default_log_file()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = _child_argv(argv)

    kwargs: dict = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt":
        # A hidden console, not DETACHED_PROCESS: a detached server has no
        # console at all, so the first console it (or a library) needs pops up
        # a visible terminal window. Children inherit the hidden one instead.
        # Windows doesn't kill children when the launcher exits either way.
        kwargs["creationflags"] = (subprocess.CREATE_NO_WINDOW
                                   | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs["start_new_session"] = True

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_file, "ab") as log:
        log.write(f"\n===== {time.ctime()} : {' '.join(cmd)}\n".encode())
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, **kwargs)

    deadline = time.monotonic() + DETACH_WAIT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            if (h := health(port)) is not None:
                # Lost a race: another launch (e.g. a second plugin instance)
                # bound the port first. Its server is the one to use.
                print(f"[stemprompt] already running on port {port} "
                      f"(status: {h.get('status')}, pid {h.get('pid')})")
                return 0
            print(f"[stemprompt] server exited during startup (code {proc.returncode}); "
                  f"see {log_file}")
            print(_tail(log_file))
            return 1
        if (h := health(port)) is not None:
            print(f"[stemprompt] started (pid {proc.pid}, status: {h.get('status')}); "
                  f"log: {log_file}")
            return 0
        time.sleep(0.25)
    print(f"[stemprompt] server did not start listening within {DETACH_WAIT_S:.0f}s; "
          f"see {log_file}")
    return 1


def _tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""
