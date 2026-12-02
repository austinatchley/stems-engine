"""Local HTTP API used by the plugin. Binds to 127.0.0.1 only.

    GET    /health            -> server + model info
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
                "output_dir": str(engine.output_dir), **info}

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
    p.add_argument("--model", default="htdemucs",
                   help="Demucs model: htdemucs, htdemucs_ft, htdemucs_6s, ...")
    p.add_argument("--shifts", type=int, default=1,
                   help="Demucs test-time shifts (higher = better, slower)")
    p.add_argument("--text-backend", choices=["none", "audiosep"], default="none")
    p.add_argument("--audiosep-root", default=None, help="Path to AudioSep git clone")
    p.add_argument("--output-dir", type=Path, default=out_default)
    p.add_argument("--cache-dir", type=Path, default=cache_default)
    args = p.parse_args(argv)

    from .separators.demucs_sep import DemucsSeparator

    try:
        stem_sep = DemucsSeparator(args.model, args.device, shifts=args.shifts)
        print(f"[stemprompt] {stem_sep.name} on {stem_sep.device}: {stem_sep.stems}")
    except SeparatorUnavailable as e:
        stem_sep = None
        print(f"[stemprompt] WARNING: {e}")

    query_sep = None
    if args.text_backend == "audiosep":
        from .separators.audiosep_sep import AudioSepSeparator
        if not args.audiosep_root:
            p.error("--text-backend audiosep requires --audiosep-root")
        query_sep = AudioSepSeparator(args.audiosep_root, args.device)
        print(f"[stemprompt] text queries: audiosep on {query_sep.device}")

    engine = Engine(stem_sep, query_sep, args.cache_dir, args.output_dir)
    import uvicorn
    uvicorn.run(create_app(engine), host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
