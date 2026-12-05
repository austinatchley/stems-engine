import json
import time

from stemprompt.launcher import port_in_use
from stemprompt.lifetime import Lifetime

from test_lifecycle import call, free_port, run_cli


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_off_by_default():
    c = Clock()
    lt = Lifetime(clock=c)
    c.t += 10**6
    assert not lt.enabled and lt.exit_reason(busy=False) is None


def test_exits_when_no_client_checks_in():
    c = Clock()
    lt = Lifetime(without_client=120, clock=c)
    c.t += 100
    lt.contact()  # a heartbeat
    c.t += 119
    assert lt.exit_reason(busy=False) is None
    c.t += 1
    assert "checked in" in lt.exit_reason(busy=False)


def test_exits_when_idle_even_with_clients():
    c = Clock()
    lt = Lifetime(without_client=120, idle=600, clock=c)
    for _ in range(20):  # heartbeats every 30 s, no jobs
        c.t += 30
        lt.contact()
    assert "idle" in lt.exit_reason(busy=False)


def test_a_running_job_keeps_it_alive_and_restarts_the_idle_clock():
    c = Clock()
    lt = Lifetime(idle=600, clock=c)
    c.t += 900  # e.g. a very long job
    assert lt.exit_reason(busy=True) is None
    c.t += 599
    assert lt.exit_reason(busy=False) is None  # idle clock started when the job ended
    c.t += 1
    assert "idle" in lt.exit_reason(busy=False)


def _wait_gone(port, timeout):
    t = time.time()
    while time.time() - t < timeout:
        if not port_in_use(port):  # no HTTP request: that would count as contact
            return time.time() - t
        time.sleep(0.1)
    raise AssertionError("server did not stop by itself")


def test_server_stops_without_heartbeats_and_stays_up_with_them(tmp_path):
    port = free_port()
    log = tmp_path / "server.log"
    args = ["--port", str(port), "--log-file", str(log), "--cache-dir", str(tmp_path / "c"),
            "--output-dir", str(tmp_path / "o"), "--dev-fake-separators",
            "--exit-without-client", "3"]
    try:
        assert run_cli("--detach", *args).returncode == 0
        for _ in range(8):  # 4 s of heartbeats: longer than the 3 s limit
            assert call(port, "/heartbeat", {}, "POST")[0] == 200
            time.sleep(0.5)
        _wait_gone(port, 15)  # then silence: it stops
    finally:
        try:
            call(port, "/shutdown", {}, "POST")
        except Exception:
            pass
    assert "stopping: no plugin has checked in" in log.read_text()
