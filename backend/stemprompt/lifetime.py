"""When a plugin-launched server stops by itself.

The plugin starts the server in the background and nobody shuts it down by
hand, so the server ends its own life on two clocks:

- **No client** (`--exit-without-client S`): every request counts as contact
  (each loaded plugin instance sends POST /heartbeat about every 30 s, even
  with its window closed). No contact for S seconds means FL is closed.
- **Idle** (`--idle-exit S`): no job queued or running for S seconds, even
  while FL is open. Frees the GPU between sessions of work; the next
  Separate or clip drop starts the server again.

A job in progress always keeps the server alive. Both clocks are off (0) by
default, so a server you start by hand in a terminal runs until you stop it.
"""

from __future__ import annotations

import threading
import time
from typing import Callable


class Lifetime:
    def __init__(self, without_client: float = 0.0, idle: float = 0.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.without_client = without_client
        self.idle = idle
        self._clock = clock
        now = clock()
        self.last_contact = now  # the launching plugin counts as the first contact
        self.last_work = now

    @property
    def enabled(self) -> bool:
        return self.without_client > 0 or self.idle > 0

    def contact(self) -> None:
        self.last_contact = self._clock()

    def exit_reason(self, busy: bool) -> str | None:
        """Why the server should stop now, or None. `busy`: a job is queued or running."""
        now = self._clock()
        if busy:
            self.last_work = now
            return None
        if self.without_client > 0 and now - self.last_contact >= self.without_client:
            return f"no plugin has checked in for {self.without_client:.0f} s"
        if self.idle > 0 and now - self.last_work >= self.idle:
            return f"idle for {self.idle / 60:.0f} min"
        return None

    def watch(self, busy: Callable[[], bool], stop: Callable[[str], None],
              interval: float | None = None) -> threading.Thread:
        """Check every `interval` seconds; call stop(reason) once and return.
        Default: 5 s, or a quarter of the shortest timeout if that's shorter."""
        if interval is None:
            limits = [s for s in (self.without_client, self.idle) if s > 0]
            interval = min([5.0] + [max(0.1, s / 4) for s in limits])

        def loop():
            while True:
                time.sleep(interval)
                reason = self.exit_reason(busy())
                if reason:
                    stop(reason)
                    return
        t = threading.Thread(target=loop, name="stemprompt-lifetime", daemon=True)
        t.start()
        return t
