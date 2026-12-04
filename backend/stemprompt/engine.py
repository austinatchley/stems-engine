"""Executes a Plan against a source file and writes one WAV.

Pipeline:
    load source -> parse prompt -> Demucs stems (cached per file)
      -> query separations (cached per file+host+query)
      -> combine -> write float32 WAV, same length/rate/channels as source
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio as A
from .planner import DEMUCS_4, Plan, parse_prompt
from .separators import QuerySeparator, SeparatorUnavailable, StemSeparator

StageProgress = Callable[[str, float], None]  # (stage label, overall 0..1)


def _cancellable(progress: StageProgress | None, cancelled: Callable[[], bool]) -> StageProgress:
    """Every progress report doubles as a cancellation point. Separators report
    progress per chunk, so Cancelled raised here stops a running Demucs/query
    pass within one chunk (a second or two on CPU) instead of at the next stage."""
    inner = progress or (lambda stage, p: None)

    def report(stage: str, p: float) -> None:
        if cancelled():
            raise Cancelled()
        inner(stage, p)
    return report


class Cancelled(Exception):
    pass


class StemCache:
    """On-disk cache so re-prompting the same clip skips Demucs entirely."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _dir(self, model: str, digest: str) -> Path:
        return self.root / re.sub(r"[^\w.-]", "_", model) / digest

    def has_stems(self, model: str, digest: str, stems: tuple[str, ...]) -> bool:
        d = self._dir(model, digest)
        return all((d / f"{s}.npy").exists() for s in stems)

    def get_stems(self, model: str, digest: str, stems: tuple[str, ...]) -> dict | None:
        d = self._dir(model, digest)
        files = [d / f"{s}.npy" for s in stems]
        if not all(f.exists() for f in files):
            return None
        return {s: np.load(f) for s, f in zip(stems, files)}

    def put_stems(self, model: str, digest: str, stems: dict[str, np.ndarray]) -> None:
        d = self._dir(model, digest)
        d.mkdir(parents=True, exist_ok=True)
        for s, a in stems.items():
            np.save(d / f"{s}.npy", a)

    def _qfile(self, model: str, digest: str, host: str | None, query: str) -> Path:
        key = hashlib.sha1(f"{host}|{query}".encode()).hexdigest()[:16]
        return self._dir(model, digest) / f"q_{key}.npy"

    def get_query(self, model, digest, host, query) -> np.ndarray | None:
        f = self._qfile(model, digest, host, query)
        return np.load(f) if f.exists() else None

    def put_query(self, model, digest, host, query, a: np.ndarray) -> None:
        f = self._qfile(model, digest, host, query)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, a)


@dataclass
class EngineResult:
    output_path: Path
    plan: Plan
    sample_rate: int
    channels: int
    num_samples: int


def _slug(text: str, maxlen: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:maxlen].rstrip("-") or "stem"


class Engine:
    def __init__(self, stem_sep: StemSeparator | None, query_sep: QuerySeparator | None,
                 cache_dir: Path, output_dir: Path, residual_mode: bool = True):
        self.stem_sep = stem_sep
        self.query_sep = query_sep
        self.cache = StemCache(cache_dir)
        self.output_dir = Path(output_dir)
        # residual_mode: when keeping most stems, compute mix - (dropped stems)
        # instead of summing kept stems. Keeps more of the original's fidelity.
        self.residual_mode = residual_mode

    @property
    def available_stems(self) -> tuple[str, ...]:
        return self.stem_sep.stems if self.stem_sep else DEMUCS_4

    def plan(self, prompt: str) -> Plan:
        return parse_prompt(prompt, self.available_stems)

    def _stems(self, mix: np.ndarray, sr: int, digest: str,
               report: StageProgress) -> dict[str, np.ndarray]:
        """Demucs stems for this file, from cache or freshly separated."""
        if self.stem_sep is None:
            raise SeparatorUnavailable("Demucs is not loaded on the server.")
        model = self.stem_sep.name
        cached = self.cache.get_stems(model, digest, self.stem_sep.stems)
        if cached is not None:
            report("Stems (cached)", 1.0)
            return cached
        report("Separating stems", 0.0)
        if hasattr(self.stem_sep, "on_fallback"):  # surface OOM fallbacks in the plugin
            self.stem_sep.on_fallback = lambda msg: report(msg, 0.0)
        stems = self.stem_sep.separate(mix, sr, lambda p: report("Separating stems", p))
        self.cache.put_stems(model, digest, stems)
        return stems

    def has_cached_stems(self, source: str | Path) -> bool:
        if self.stem_sep is None:
            return False
        return self.cache.has_stems(self.stem_sep.name, A.file_digest(source),
                                    self.stem_sep.stems)

    def prepare(self, source: str | Path, progress: StageProgress | None = None,
                cancelled: Callable[[], bool] = lambda: False) -> None:
        """Speculatively separate a clip as soon as it is dropped, so the real
        job (submitted once the prompt is typed) only has to combine stems."""
        report = _cancellable(progress, cancelled)
        source = Path(source)
        if self.stem_sep is None or not source.is_file():
            return
        digest = A.file_digest(source)
        if self.cache.has_stems(self.stem_sep.name, digest, self.stem_sep.stems):
            report("Stems (cached)", 1.0)
            return
        if cancelled():
            raise Cancelled()
        mix, sr = A.load(source)
        self._stems(mix, sr, digest, report)

    def run(self, source: str | Path, prompt: str,
            progress: StageProgress | None = None,
            cancelled: Callable[[], bool] = lambda: False,
            output_dir: Path | None = None) -> EngineResult:
        report = _cancellable(progress, cancelled)

        def check():
            if cancelled():
                raise Cancelled()

        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        if source.suffix.lower() not in A.SUPPORTED_EXTS:
            raise ValueError(f"Unsupported file type: {source.suffix}")

        plan = self.plan(prompt)
        report("Loading audio", 0.02)
        mix, sr = A.load(source)
        ch, n = mix.shape
        check()

        if plan.needs_text_model and self.query_sep is None:
            raise SeparatorUnavailable(
                f"'{plan.summary()}' needs a text-query model, but none is loaded. "
                "Start the server with --text-backend audiosep, or rephrase using "
                f"stem names: {', '.join(self.available_stems)}.")

        digest = A.file_digest(source)
        model = self.stem_sep.name if self.stem_sep else "none"

        stems: dict[str, np.ndarray] = {}
        need_stems = (not plan.is_passthrough and
                      (set(plan.keep_stems) != set(self.available_stems)
                       or any(q.host for q in plan.add_queries + plan.remove_queries)))
        if need_stems:
            stems = self._stems(mix, sr, digest,
                                lambda label, p: report(label, 0.05 + 0.55 * p))
        check()

        # 1. Base from fixed stems
        keep = plan.keep_stems
        drop = [s for s in self.available_stems if s not in keep]
        if not drop:
            base = mix.copy()
        elif not keep:
            base = np.zeros_like(mix)
        elif self.residual_mode and len(drop) < len(keep):
            base = mix - sum(stems[s] for s in drop)
        else:
            base = sum(stems[s] for s in keep).astype(np.float32)

        # 2. Free-text queries
        queries = [(q, +1) for q in plan.add_queries] + [(q, -1) for q in plan.remove_queries]
        for i, (q, sign) in enumerate(queries):
            check()
            lo = 0.6 + 0.35 * i / len(queries)
            hi = 0.6 + 0.35 * (i + 1) / len(queries)
            label = f"{'Adding' if sign > 0 else 'Removing'} '{q.value}'"
            report(label, lo)
            # A host-less removal searches what is currently audible.
            src = stems[q.host] if q.host else (mix if sign > 0 else base)
            cache_host = q.host or ("mix" if sign > 0 else f"base:{plan.summary()}")
            est = self.cache.get_query(model, digest, cache_host, q.value)
            if est is None:
                est = self.query_sep.separate(src, sr, q.value,
                                              lambda p: report(label, lo + (hi - lo) * p))
                est = A.fit_length(A.match_channels(est, ch), n)
                self.cache.put_query(model, digest, cache_host, q.value, est)
            base = base + sign * est
        check()

        report("Writing", 0.97)
        out_dir = Path(output_dir) if output_dir else self.output_dir
        tag = hashlib.sha1(f"{digest}|{prompt}".encode()).hexdigest()[:6]
        out = out_dir / f"{_slug(source.stem, 32)}__{_slug(prompt)}__{tag}.wav"
        A.save(out, base.astype(np.float32), sr)
        report("Done", 1.0)
        return EngineResult(out, plan, sr, ch, n)
