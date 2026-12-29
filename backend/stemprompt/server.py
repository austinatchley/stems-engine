"""Local HTTP API used by the plugin. Binds to 127.0.0.1 only.

    GET    /health            -> status (loading | ok | error), model and GPU info
    POST   /prepare           {"source_path"} -> 202 job (pre-separate stems on drop)
    POST   /plan              {"prompt"} -> interpretation, no audio processed
    POST   /jobs              {"source_path", "prompt", "output_dir"?} -> 202 job
    GET    /jobs/{id}         -> job status/progress/result_path
    DELETE /jobs/{id}         -> request cancellation
    POST   /heartbeat         -> "a plugin is still loaded" (see lifetime.py)
    POST   /shutdown          -> stop the server (used by the plugin's settings panel)

Startup order: the port is bound first and the model loads in a background
thread, so /health answers within a second or two with status "loading".
Everything else returns 503 until the model is ready.
"""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from . import __version__
from . import audio as A
from .engine import Engine
from .jobs import JobManager
from .lifetime import Lifetime
from .planner import PlanError
from .separators import SeparatorUnavailable

DEFAULT_PORT = 47800


class RegionRequest(BaseModel):
    """The part of the source to use, in seconds. Leave out for the whole clip."""
    start: float | None = None
    end: float | None = None


class PlanRequest(RegionRequest):
    prompt: str
    bpm: float | None = None          # the DAW's tempo, for "at 150 bpm"
    source_path: str | None = None    # lets the reply say how long the result is


class PrepareRequest(RegionRequest):
    source_path: str


class JobRequest(RegionRequest):
    source_path: str
    prompt: str
    output_dir: str | None = None
    bpm: float | None = None


def default_dirs() -> tuple[Path, Path]:
    home = Path.home()
    out = home / "Documents" / "StemPrompt"
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA", home)) / "StemPrompt" / "cache"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")) / "stemprompt"
    return out, cache


class Runtime:
    """What the API serves from. Starts empty ("loading") and becomes ready
    once the model has loaded, or "error" if loading failed."""

    def __init__(self) -> None:
        self.status = "loading"
        self.stage = "Starting"
        self.error: str | None = None
        self.engine: Engine | None = None
        self.jobs: JobManager | None = None
        self.info: dict = {}
        self.on_shutdown: Callable[[], None] | None = None
        self.lifetime = Lifetime()  # off unless main() is given the flags

    def busy(self) -> bool:
        return self.jobs is not None and self.jobs.busy()

    def ready(self, engine: Engine, info: dict | None = None) -> None:
        self.info.update(info or {})
        self.jobs = JobManager(engine)
        self.engine = engine
        self.status, self.stage = "ok", "Ready"

    def fail(self, message: str) -> None:
        self.status, self.stage, self.error = "error", "Failed to start", message


def _mmss(seconds: float) -> str:
    """'2:24', or '7.5 s' under a minute (loops are often a few seconds)."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    m, s = divmod(round(seconds), 60)
    return f"{m}:{s:02d}"


def length_note(factor: float, source_path: str | None, start: float | None = None,
                end: float | None = None) -> str | None:
    """'result 2:24, 0:12 shorter' when a tempo effect changes the length,
    read from the clip's header (no decode). None when nothing changes."""
    if abs(factor - 1) < 1e-6:
        return None
    try:
        dur = A.duration(source_path) if source_path else None
        if dur is not None:
            dur = min(dur, dur if end is None else end) - max(0.0, start or 0.0)
    except Exception:
        dur = None
    if dur is None:
        return f"result {factor:.2f}x as long"
    new = dur * factor
    return f"result {_mmss(new)}, {_mmss(abs(new - dur))} {'longer' if new > dur else 'shorter'}"


def create_app(engine: Engine | None = None, info: dict | None = None,
               runtime: Runtime | None = None) -> FastAPI:
    app = FastAPI(title="StemPrompt", version=__version__)
    rt = runtime or Runtime()
    if engine is not None:
        rt.ready(engine, info)
    app.state.runtime = rt

    @app.middleware("http")
    async def count_contact(request: Request, call_next):
        rt.lifetime.contact()  # any request means a plugin (or a person) is around
        return await call_next(request)

    def need_ready() -> tuple[Engine, JobManager]:
        if rt.status == "error":
            raise HTTPException(503, f"Server failed to start: {rt.error}")
        if rt.status != "ok":
            raise HTTPException(503, f"Server is still starting ({rt.stage}). Try again in a moment.")
        return rt.engine, rt.jobs

    @app.get("/health")
    def health():
        base = {"status": rt.status, "stage": rt.stage, "error": rt.error,
                "version": __version__, "pid": os.getpid(), **rt.info}
        if rt.status == "ok":
            eng = rt.engine
            base.update(stems=list(eng.available_stems),
                        stem_model=eng.stem_sep.name if eng.stem_sep else None,
                        text_model=eng.query_sep.name if eng.query_sep else None,
                        output_dir=str(eng.output_dir), queued=rt.jobs.queue_depth())
        return base

    @app.post("/prepare", status_code=202)
    def prepare(req: PrepareRequest):
        _, jobs = need_ready()
        if not Path(req.source_path).is_file():
            raise HTTPException(400, f"Source file not found: {req.source_path}")
        try:
            return jobs.prepare(req.source_path, req.start, req.end).to_dict()
        except PlanError as e:
            raise HTTPException(400, str(e))

    @app.post("/plan")
    def plan(req: PlanRequest):
        eng, _ = need_ready()
        try:
            plan = eng.plan(req.prompt, req.bpm or None)
        except PlanError as e:
            raise HTTPException(400, str(e))
        why = eng.problem(plan)
        d = {**plan.to_dict(), "runnable": why is None, "problem": why}
        if (note := length_note(plan.length_factor, req.source_path, req.start, req.end)):
            d["summary"] += f"; {note}"
        return d

    @app.post("/jobs", status_code=202)
    def submit(req: JobRequest):
        _, jobs = need_ready()
        if not Path(req.source_path).is_file():
            raise HTTPException(400, f"Source file not found: {req.source_path}")
        try:
            job = jobs.submit(req.source_path, req.prompt, req.output_dir, req.bpm or None,
                              req.start, req.end)
        except PlanError as e:
            raise HTTPException(400, str(e))
        return job.to_dict()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        _, jobs = need_ready()
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")
        return job.to_dict()

    @app.delete("/jobs/{job_id}")
    def cancel_job(job_id: str):
        _, jobs = need_ready()
        job = jobs.cancel(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")
        return job.to_dict()

    @app.post("/heartbeat")
    def heartbeat():
        return {"status": rt.status}  # the middleware already recorded the contact

    @app.post("/shutdown", status_code=202)
    def shutdown():
        if rt.on_shutdown is None:
            raise HTTPException(501, "Shutdown not available in this mode")
        rt.on_shutdown()
        return {"status": "stopping"}

    return app


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    out_default, cache_default = default_dirs()
    p = argparse.ArgumentParser(prog="stemprompt-server")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--quality", choices=["auto", "fast", "balanced", "best"], default="auto",
                   help="auto = balanced on GPUs with >=6 GB VRAM, fast otherwise")
    p.add_argument("--model", default=None,
                   help="Override the model: htdemucs, htdemucs_ft, htdemucs_6s, ... or "
                        "deformer_s / deformer_m (12 stems, experimental, installed "
                        "separately, non-commercial license)")
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="DeFormer only. auto = fp32 on ROCm, bf16 on NVIDIA")
    p.add_argument("--shifts", type=int, default=None, help="Override Demucs shifts")
    p.add_argument("--segment", type=float, default=None,
                   help="Demucs chunk length in seconds; lower = less VRAM")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU threads for torch (default: torch's choice, usually all physical cores)")
    p.add_argument("--text-backend", choices=["none", "audiosep"], default="none")
    p.add_argument("--audiosep-root", default=None, help="Path to AudioSep git clone")
    p.add_argument("--output-dir", type=Path, default=out_default)
    p.add_argument("--cache-dir", type=Path, default=cache_default)
    p.add_argument("--detach", action="store_true",
                   help="Start the server in the background (no console) and return once "
                        "it is listening. No-op if a server is already running on --port.")
    p.add_argument("--register", action="store_true",
                   help="Record this Python/venv so the plugin can start the server by "
                        "itself, then exit. Also done automatically on every server start.")
    p.add_argument("--exit-without-client", type=float, default=0, metavar="SECONDS",
                   help="Stop when no request (plugin heartbeat) arrives for this long. "
                        "0 = never. The plugin passes 120.")
    p.add_argument("--idle-exit", type=float, default=0, metavar="SECONDS",
                   help="Stop after this long with no job queued or running. 0 = never. "
                        "The plugin passes 600.")
    p.add_argument("--log-file", type=Path, default=None,
                   help="With --detach: where the background server writes its log")
    # Development only: stand-in separators, no torch/model needed.
    p.add_argument("--dev-fake-separators", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dev-fake-delay", type=float, default=0.0, help=argparse.SUPPRESS)
    return p


def load_engine(args, set_stage: Callable[[str], None]) -> tuple[Engine, dict]:
    if args.dev_fake_separators:
        import time
        from .testing import FakeQuerySep, FakeStemSep
        set_stage("Loading fake model")
        time.sleep(min(2.0, args.dev_fake_delay * 10))  # lets tests observe "loading"
        return (Engine(FakeStemSep(args.dev_fake_delay), FakeQuerySep(),
                       args.cache_dir, args.output_dir),
                {"device": "cpu", "backend": "cpu", "profile": {"model": "fake"}})

    from . import gpu
    from .separators.deformer_sep import DeFormerSeparator, is_deformer
    from .separators.demucs_sep import DemucsSeparator

    set_stage("Checking hardware")
    hint = gpu.cuda_install_hint()
    if hint:
        print(f"[stemprompt] WARNING: {hint}", flush=True)
    gpu.set_cpu_threads(args.threads)
    device = gpu.pick_device(args.device)
    gpu.configure_torch(device)
    dinfo = gpu.device_info(device)
    profile = gpu.auto_profile(device, dinfo.get("vram_gb"), args.quality)
    profile = gpu.Profile(args.model or profile.model,
                          args.shifts if args.shifts is not None else profile.shifts,
                          profile.overlap,
                          args.segment if args.segment is not None else profile.segment)
    print(f"[stemprompt] device: {dinfo}", flush=True)
    if is_deformer(profile.model):  # Demucs' shifts/overlap/segment don't apply
        profile = gpu.Profile(profile.model, shifts=1, overlap=0.5)
    print(f"[stemprompt] separation profile: {profile}", flush=True)

    try:
        set_stage(f"Loading {profile.model} (first run downloads it)")
        if is_deformer(profile.model):
            if device == "cpu":
                print("[stemprompt] WARNING: DeFormer on a CPU takes hours per song. "
                      "Use a GPU, or a Demucs model.", flush=True)
            stem_sep = DeFormerSeparator(profile.model, device, overlap=profile.overlap,
                                         precision=args.precision)
        else:
            stem_sep = DemucsSeparator.from_profile(profile, device)
        if device != "cpu" and not args.no_warmup:
            set_stage("Warming up GPU")
            print(f"[stemprompt] warmed up in {stem_sep.warmup():.1f}s", flush=True)
    except SeparatorUnavailable as e:
        stem_sep = None
        print(f"[stemprompt] WARNING: {e}", flush=True)
    except Exception as e:
        raise RuntimeError(
            f"Could not load model '{profile.model}': {e}. The first run downloads "
            "the weights (htdemucs ~80 MB, htdemucs_ft ~320 MB, deformer_s ~185 MB); check your connection "
            "or pass --model.") from e

    query_sep = None
    if args.text_backend == "audiosep":
        from .separators.audiosep_sep import AudioSepSeparator
        if not args.audiosep_root:
            raise RuntimeError("--text-backend audiosep requires --audiosep-root")
        set_stage("Loading AudioSep")
        query_sep = AudioSepSeparator(args.audiosep_root, device)
        print(f"[stemprompt] text queries: audiosep on {query_sep.device}", flush=True)

    engine = Engine(stem_sep, query_sep, args.cache_dir, args.output_dir)
    return engine, {**dinfo, "profile": profile.to_dict(), "gpu_hint": hint}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    from . import launcher, registration
    if args.register:
        registration.register()
        return
    registration.register(quiet=True)  # keep the plugin pointed at this install
    if args.detach:
        raise SystemExit(launcher.detach(argv, args.port, args.log_file))
    if launcher.port_in_use(args.port):
        raise SystemExit(f"[stemprompt] Port {args.port} is already in use: a server is "
                         "probably already running. Use --port to start another one.")

    import uvicorn

    rt = Runtime()
    app = create_app(runtime=rt)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                           log_level="info"))

    def request_exit():
        server.should_exit = True
    rt.on_shutdown = request_exit

    rt.lifetime = Lifetime(args.exit_without_client, args.idle_exit)
    if rt.lifetime.enabled:
        def stop(reason: str):
            print(f"[stemprompt] stopping: {reason}", flush=True)
            request_exit()
        rt.lifetime.watch(rt.busy, stop)

    def set_stage(stage: str):
        rt.stage = stage

    def load():
        try:
            engine, info = load_engine(args, set_stage)
            rt.ready(engine, info)
            print("[stemprompt] ready", flush=True)
        except Exception as e:
            rt.fail(str(e))
            print(f"[stemprompt] ERROR: {e}", flush=True)

    threading.Thread(target=load, name="stemprompt-loader", daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
