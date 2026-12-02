"""Single-worker job queue. One worker because separation saturates the GPU/CPU;
running jobs in parallel would only make each one slower."""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .engine import Cancelled, Engine

TERMINAL = {"done", "error", "cancelled"}


@dataclass
class Job:
    id: str
    source_path: str
    prompt: str
    output_dir: str | None = None
    status: str = "queued"  # queued | running | done | error | cancelled
    stage: str = "Queued"
    progress: float = 0.0
    error: str | None = None
    result_path: str | None = None
    plan_summary: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "cancel_requested"}
        return d


class JobManager:
    def __init__(self, engine: Engine, keep_finished: int = 100):
        self.engine = engine
        self.keep_finished = keep_finished
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._q: queue.Queue[str] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="stemprompt-worker",
                                        daemon=True)
        self._worker.start()

    def submit(self, source_path: str, prompt: str, output_dir: str | None = None) -> Job:
        # Validate the prompt up front so the plugin gets an immediate error.
        plan = self.engine.plan(prompt)
        job = Job(id=uuid.uuid4().hex[:12], source_path=source_path, prompt=prompt,
                  output_dir=output_dir, plan_summary=plan.summary())
        with self._lock:
            self._jobs[job.id] = job
            self._prune()
        self._q.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return Job(**j.__dict__) if j else None  # snapshot

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j and j.status not in TERMINAL:
                j.cancel_requested = True
                if j.status == "queued":
                    j.status, j.stage, j.finished = "cancelled", "Cancelled", time.time()
            return Job(**j.__dict__) if j else None

    def _update(self, job_id: str, **kw) -> None:
        with self._lock:
            j = self._jobs[job_id]
            for k, v in kw.items():
                setattr(j, k, v)

    def _prune(self) -> None:
        done = sorted((j for j in self._jobs.values() if j.status in TERMINAL),
                      key=lambda j: j.finished or 0)
        for j in done[:-self.keep_finished] if len(done) > self.keep_finished else []:
            del self._jobs[j.id]

    def _loop(self) -> None:
        while True:
            job_id = self._q.get()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                job.status, job.stage = "running", "Starting"
            try:
                res = self.engine.run(
                    job.source_path, job.prompt,
                    progress=lambda stage, p: self._update(job_id, stage=stage, progress=p),
                    cancelled=lambda: job.cancel_requested,
                    output_dir=Path(job.output_dir) if job.output_dir else None)
                self._update(job_id, status="done", stage="Done", progress=1.0,
                             result_path=str(res.output_path), finished=time.time())
            except Cancelled:
                self._update(job_id, status="cancelled", stage="Cancelled",
                             finished=time.time())
            except Exception as e:  # report every failure to the plugin
                traceback.print_exc()
                self._update(job_id, status="error", stage="Error", error=str(e),
                             finished=time.time())
