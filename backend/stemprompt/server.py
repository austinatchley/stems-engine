"""Local HTTP API used by the plugin. Binds to 127.0.0.1 only.

    GET    /health            -> server, model and GPU info
    POST   /prepare           {"source_path"} -> 202 job (pre-separate stems on drop)
    POST   /plan              {"prompt"} -> interpretation, no audio processed
    POST   /jobs              {"source_path", "prompt", "output_dir"?} -> 202 job
    GET    /jobs/{id}         -> job status/progress/result_path
    DELETE /jobs/{id}         -> request cancellation
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import __version__
from .engine import Engine
from .jobs import JobManager
from .planner import PlanError
from .separators import SeparatorUnavailable

DEFAULT_PORT = 47800


class PlanRequest(BaseModel):
    prompt: str


class PrepareRequest(BaseModel):
    source_path: str


class JobRequest(BaseModel):
    source_path: str
    prompt: str
    output_dir: str | None = None


def default_dirs() -> tuple[Path, Path]:
    home = Path.home()
    out = home / "Documents" / "StemPrompt"
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA", home)) / "StemPrompt" / "cache"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")) / "stemprompt"
    return out, cache


def create_app(engine: Engine, info: dict | None = None) -> FastAPI:
    app = FastAPI(title="StemPrompt", version=__version__)
    jobs = JobManager(engine)
    info = info or {}

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__,
                "stems": list(engine.available_stems),
                "stem_model": engine.stem_sep.name if engine.stem_sep else None,
                "text_model": engine.query_sep.name if engine.query_sep else None,
                "output_dir": str(engine.output_dir),
                "queued": jobs.queue_depth(), **info}

    @app.post("/prepare", status_code=202)
    def prepare(req: PrepareRequest):
        if not Path(req.source_path).is_file():
            raise HTTPException(400, f"Source file not found: {req.source_path}")
        return jobs.prepare(req.source_path).to_dict()

    @app.post("/plan")
    def plan(req: PlanRequest):
        try:
            return engine.plan(req.prompt).to_dict()
        except PlanError as e:
            raise HTTPException(400, str(e))

    @app.post("/jobs", status_code=202)
    def submit(req: JobRequest):
        if not Path(req.source_path).is_file():
            raise HTTPException(400, f"Source file not found: {req.source_path}")
        try:
            job = jobs.submit(req.source_path, req.prompt, req.output_dir)
        except PlanError as e:
            raise HTTPException(400, str(e))
        return job.to_dict()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")
        return job.to_dict()

    @app.delete("/jobs/{job_id}")
    def cancel_job(job_id: str):
        job = jobs.cancel(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")
        return job.to_dict()

    return app


def main(argv: list[str] | None = None) -> None:
    out_default, cache_default = default_dirs()
    p = argparse.ArgumentParser(prog="stemprompt-server")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--quality", choices=["auto", "fast", "balanced", "best"], default="auto",
                   help="auto = balanced on NVIDIA GPUs with >=6 GB VRAM, fast otherwise")
    p.add_argument("--model", default=None,
                   help="Override the Demucs model (htdemucs, htdemucs_ft, htdemucs_6s, ...)")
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
    args = p.parse_args(argv)

    from . import gpu
    from .separators.demucs_sep import DemucsSeparator

    hint = gpu.cuda_install_hint()
    if hint:
        print(f"[stemprompt] WARNING: {hint}")
    gpu.set_cpu_threads(args.threads)
    device = gpu.pick_device(args.device)
    gpu.configure_torch(device)
    dinfo = gpu.device_info(device)
    profile = gpu.auto_profile(device, dinfo.get("vram_gb"), args.quality)
    profile = gpu.Profile(args.model or profile.model,
                          args.shifts if args.shifts is not None else profile.shifts,
                          profile.overlap,
                          args.segment if args.segment is not None else profile.segment)
    print(f"[stemprompt] device: {dinfo}")
    print(f"[stemprompt] demucs profile: {profile}")

    try:
        stem_sep = DemucsSeparator.from_profile(profile, device)
        if device != "cpu" and not args.no_warmup:
            print(f"[stemprompt] warmed up in {stem_sep.warmup():.1f}s")
    except SeparatorUnavailable as e:
        stem_sep = None
        print(f"[stemprompt] WARNING: {e}")
    except Exception as e:
        # Most likely the first-run weight download (dl.fbaipublicfiles.com) failed.
        raise SystemExit(f"[stemprompt] Could not load Demucs model '{profile.model}': {e}\n"
                         "The first run downloads the weights (htdemucs ~80 MB, "
                         "htdemucs_ft ~320 MB); check your connection or pass --model.")

    query_sep = None
    if args.text_backend == "audiosep":
        from .separators.audiosep_sep import AudioSepSeparator
        if not args.audiosep_root:
            p.error("--text-backend audiosep requires --audiosep-root")
        query_sep = AudioSepSeparator(args.audiosep_root, device)
        print(f"[stemprompt] text queries: audiosep on {query_sep.device}")

    engine = Engine(stem_sep, query_sep, args.cache_dir, args.output_dir)
    import uvicorn
    info = {**dinfo, "profile": profile.to_dict(), "gpu_hint": hint}
    uvicorn.run(create_app(engine, info), host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
