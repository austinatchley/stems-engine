"""Single-worker priority job queue.

One worker because separation saturates the GPU; running two jobs at once
only makes both slower and doubles VRAM use. Two kinds of job:

- "separate": the user pressed Separate. Priority 0.
- "prepare":  a clip was dropped; pre-compute its Demucs stems. Priority 1,
  so a waiting user job always runs first. Duplicate prepares for the same
  file are merged.

If a user job arrives while a prepare for the same file is running, it simply
waits; when it runs, the stems are already cached.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .engine import Cancelled, Engine, resolve_region
from .planner import PlanError
from .separators import SeparatorUnavailable

# Failures caused by the request (bad prompt, missing model or file), logged
# without a traceback.
EXPECTED_ERRORS = (PlanError, SeparatorUnavailable, FileNotFoundError)

TERMINAL = {"done", "error", "cancelled"}
PRIORITY = {"separate": 0, "prepare": 1}


@dataclass
class Job:
    id: str
    source_path: str
    prompt: str = ""
    kind: str = "separate"  # separate | prepare
    output_dir: str | None = None
    bpm: float | None = None  # the DAW's tempo, for "at 150 bpm"
    start: float | None = None  # region of the source, in seconds; None = clip edge
    end: float | None = None
    status: str = "queued"  # queued | running | done | error | cancelled
    stage: str = "Queued"
    progress: float = 0.0
    error: str | None = None
    result_path: str | None = None
    plan_summary: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "cancel_requested"}
        if self.started and self.finished:
            d["seconds"] = round(self.finished - self.started, 2)
        return d

    def snapshot(self) -> "Job":
        return Job(**self.__dict__)


class JobManager:
    def __init__(self, engine: Engine, keep_finished: int = 100):
        self.engine = engine
        self.keep_finished = keep_finished
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._q: queue.PriorityQueue[tuple[int, int, str]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._worker = threading.Thread(target=self._loop, name="stemprompt-worker",
                                        daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ API

    def submit(self, source_path: str, prompt: str, output_dir: str | None = None,
               bpm: float | None = None, start: float | None = None,
               end: float | None = None) -> Job:
        # Validate the prompt up front so the plugin gets an immediate error.
        plan = self.engine.plan(prompt, bpm)
        if (why := self.engine.problem(plan)) is not None:
            raise PlanError(why)
        resolve_region(Path(source_path), start, end)
        job = Job(id=uuid.uuid4().hex[:12], source_path=source_path, prompt=prompt,
                  output_dir=output_dir, bpm=bpm, start=start, end=end,
                  plan_summary=plan.summary())
        return self._enqueue(job)

    def prepare(self, source_path: str, start: float | None = None,
                end: float | None = None) -> Job:
        resolve_region(Path(source_path), start, end)
        with self._lock:
            for j in self._jobs.values():
                if (j.kind == "prepare"
                        and (j.source_path, j.start, j.end) == (source_path, start, end)
                        and j.status in ("queued", "running")):
                    return j.snapshot()  # merge duplicate drops of the same clip
        job = Job(id=uuid.uuid4().hex[:12], source_path=source_path, kind="prepare",
                  start=start, end=end)
        return self._enqueue(job)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.snapshot() if j else None

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j and j.status not in TERMINAL:
                j.cancel_requested = True
                if j.status == "queued":
                    j.status, j.stage, j.finished = "cancelled", "Cancelled", time.time()
            return j.snapshot() if j else None

    def busy(self) -> bool:
        """A job is queued or running (keeps an idle-exiting server alive)."""
        with self._lock:
            return any(j.status in ("queued", "running") for j in self._jobs.values())

    def queue_depth(self) -> int:
        with self._lock:
            return sum(j.status == "queued" for j in self._jobs.values())

    # ------------------------------------------------------------------ internals

    def _enqueue(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            self._prune()
            snap = job.snapshot()
        self._q.put((PRIORITY[job.kind], next(self._seq), job.id))
        return snap

    def _update(self, job_id: str, **kw) -> None:
        with self._lock:
            j = self._jobs[job_id]
            for k, v in kw.items():
                setattr(j, k, v)

    def _prune(self) -> None:
        done = sorted((j for j in self._jobs.values() if j.status in TERMINAL),
                      key=lambda j: j.finished or 0)
        for j in done[:max(0, len(done) - self.keep_finished)]:
            del self._jobs[j.id]

    def _loop(self) -> None:
        while True:
            _, _, job_id = self._q.get()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                job.status, job.stage, job.started = "running", "Starting", time.time()

            def progress(stage, p, _id=job_id):
                self._update(_id, stage=stage, progress=p)

            try:
                if job.kind == "prepare":
                    self.engine.prepare(job.source_path, progress=progress,
                                        cancelled=lambda: job.cancel_requested,
                                        start=job.start, end=job.end)
                    self._update(job_id, status="done", stage="Stems ready", progress=1.0,
                                 finished=time.time())
                    continue
                res = self.engine.run(
                    job.source_path, job.prompt, progress=progress,
                    cancelled=lambda: job.cancel_requested,
                    output_dir=Path(job.output_dir) if job.output_dir else None,
                    bpm=job.bpm, start=job.start, end=job.end)
                self._update(job_id, status="done", stage="Done", progress=1.0,
                             result_path=str(res.output_path), finished=time.time())
            except Cancelled:
                self._update(job_id, status="cancelled", stage="Cancelled",
                             finished=time.time())
            except EXPECTED_ERRORS as e:  # the user's input, not a bug: one log line
                print(f"[stemprompt] job {job_id} failed: {e}", flush=True)
                self._update(job_id, status="error", stage="Error", error=str(e),
                             finished=time.time())
            except Exception as e:  # report every failure to the plugin
                traceback.print_exc()
                self._update(job_id, status="error", stage="Error", error=str(e),
                             finished=time.time())
