"""Executes a Plan against a source file and writes one WAV.

Order of events in `run` (cheap checks first, audio decoded only when needed):
    validate file and region -> plan the prompt -> can this server run it? -> hash the file
      -> Demucs stems (cache, else decode + separate + make consistent + cache)
      -> group kept stems by effect chain -> hosted removals -> effects
      -> text queries (cached per file+host+query; additions get their effects)
      -> write float32 WAV, same rate/channels as the source; same length
         unless a tempo effect changes it (Plan.length_factor)

With a region (seconds in the source), only that part is decoded, separated
and written: "the source" above is then the region.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio as A
from . import fx as FX
from .planner import DEMUCS_4, Plan, PlanError, label, parse_prompt
from .separators import QuerySeparator, SeparatorUnavailable, StemSeparator

StageProgress = Callable[[str, float], None]  # (stage label, overall 0..1)

# Bump when cached stems would come out differently for the same file and
# separator settings. 2: stems are made mixture-consistent before caching.
STEM_CACHE_VERSION = 2

# Extra audio separated on each side of a region, then cut off: separators do
# worse at the edges of what they're given.
REGION_CONTEXT_S = 1.0
MIN_REGION_S = 0.1

Region = tuple[int, int]  # [start, stop) in source samples


def resolve_region(source: Path, start: float | None, end: float | None) -> Region | None:
    """Seconds -> samples, clamped to the clip. None means the whole clip."""
    if start is None and end is None:
        return None
    sr, total = A.samplerate(source), A.frames(source)
    a = 0.0 if start is None else start
    b = total / sr if end is None else end
    if not (np.isfinite(a) and np.isfinite(b)):
        raise PlanError("The selection isn't valid.")
    lo, hi = max(0, round(a * sr)), min(total, round(b * sr))
    if lo >= total:
        raise PlanError("The selection is past the end of the clip.")
    if (lo, hi) == (0, total):
        return None
    if hi - lo < MIN_REGION_S * sr:
        raise PlanError("The selection is too short.")
    return lo, hi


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


def make_consistent(mix: np.ndarray, stems: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Share whatever the separator left out (mix - sum of stems) equally across
    the stems, so they add up to the mix exactly.

    Demucs stems don't sum to the mix: htdemucs_ft runs one model per stem and
    nothing ties them together. Measured on six real songs with true stems,
    this beat both "sum of kept stems" and "mix - dropped stems" on every song
    (mean +0.1 to +5.6 dB SDR over all stem combinations). It also makes those
    two combine rules identical, so `run` needs no special case."""
    if not stems:
        return stems
    residual = (mix - sum(stems.values())) / len(stems)
    return {s: (a + residual).astype(np.float32) for s, a in stems.items()}


def _save_npy_atomic(path: Path, a: np.ndarray) -> None:
    """Write next to the target, then rename: a crash mid-write never leaves a
    truncated .npy that every later job for this clip would fail to load."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


class StemCache:
    """On-disk cache so re-prompting the same clip skips Demucs entirely."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _dir(self, key: str, digest: str) -> Path:
        return self.root / re.sub(r"[^\w.-]", "_", key) / digest

    def has_stems(self, key: str, digest: str, stems: tuple[str, ...]) -> bool:
        d = self._dir(key, digest)
        return all((d / f"{s}.npy").exists() for s in stems)

    def get_stems(self, key: str, digest: str, stems: tuple[str, ...]) -> dict | None:
        d = self._dir(key, digest)
        files = [d / f"{s}.npy" for s in stems]
        if not all(f.exists() for f in files):
            return None
        return {s: np.load(f) for s, f in zip(stems, files)}

    def put_stems(self, key: str, digest: str, stems: dict[str, np.ndarray]) -> None:
        d = self._dir(key, digest)
        d.mkdir(parents=True, exist_ok=True)
        for s, a in stems.items():
            _save_npy_atomic(d / f"{s}.npy", a)

    @staticmethod
    def region_id(digest: str, region: Region | None) -> str:
        return digest if region is None else f"{digest}_{region[0]}-{region[1]}"

    def _covering(self, key: str, digest: str, region: Region | None,
                  stems: tuple[str, ...]) -> tuple[Path, int] | None:
        """(folder, its first sample) of cached stems that contain the region:
        the region itself, the whole clip, or a larger region of it."""
        exact = self.region_id(digest, region)
        if self.has_stems(key, exact, stems):
            return self._dir(key, exact), region[0] if region else 0
        if region is None:
            return None
        if self.has_stems(key, digest, stems):
            return self._dir(key, digest), 0
        for d in self._dir(key, digest).parent.glob(f"{digest}_*-*"):
            lo, hi = map(int, d.name.rsplit("_", 1)[1].split("-"))
            if lo <= region[0] and region[1] <= hi and self.has_stems(key, d.name, stems):
                return d, lo
        return None

    def covers(self, key: str, digest: str, region: Region | None,
               stems: tuple[str, ...]) -> bool:
        return self._covering(key, digest, region, stems) is not None

    def get_region(self, key: str, digest: str, region: Region | None,
                   stems: tuple[str, ...]) -> dict | None:
        """Cached stems for the region, cut from a longer entry if needed."""
        found = self._covering(key, digest, region, stems)
        if found is None:
            return None
        d, offset = found
        if region is None:
            return self.get_stems(key, digest, stems)
        lo, hi = region[0] - offset, region[1] - offset
        # Memory-mapped, so a short region of a long song only reads that part.
        return {s: np.array(np.load(d / f"{s}.npy", mmap_mode="r")[:, lo:hi]) for s in stems}

    def _qfile(self, key: str, digest: str, host: str | None, query: str) -> Path:
        qkey = hashlib.sha1(f"{host}|{query}".encode()).hexdigest()[:16]
        return self._dir(key, digest) / f"q_{qkey}.npy"

    def get_query(self, key, digest, host, query) -> np.ndarray | None:
        f = self._qfile(key, digest, host, query)
        return np.load(f) if f.exists() else None

    def put_query(self, key, digest, host, query, a: np.ndarray) -> None:
        f = self._qfile(key, digest, host, query)
        f.parent.mkdir(parents=True, exist_ok=True)
        _save_npy_atomic(f, a)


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


class _LazyAudio:
    """Decodes the source (or its region) at most once, and only if a step
    actually needs it (a cached-stems job that only sums stems never decodes)."""

    def __init__(self, path: Path, region: Region | None = None):
        self.path, self.region = path, region
        self._audio: tuple[np.ndarray, int] | None = None

    def __call__(self) -> tuple[np.ndarray, int]:
        if self._audio is None:
            self._audio = A.load(self.path, *(self.region or ()))
        return self._audio

    def with_context(self) -> tuple[np.ndarray, int]:
        """The region with REGION_CONTEXT_S more on each side where the clip has
        it, and how many of those samples come before the region."""
        if self.region is None:
            return self()[0], 0
        lo, hi = self.region
        pad = round(REGION_CONTEXT_S * A.samplerate(self.path))
        first = max(0, lo - pad)
        return A.load(self.path, first, min(A.frames(self.path), hi + pad))[0], lo - first


class Engine:
    def __init__(self, stem_sep: StemSeparator | None, query_sep: QuerySeparator | None,
                 cache_dir: Path, output_dir: Path):
        self.stem_sep = stem_sep
        self.query_sep = query_sep
        self.cache = StemCache(cache_dir)
        self.output_dir = Path(output_dir)

    @property
    def available_stems(self) -> tuple[str, ...]:
        return self.stem_sep.stems if self.stem_sep else DEMUCS_4

    @property
    def stem_key(self) -> str:
        """Cache key for this separator *and its settings* (e.g. shifts), so
        switching quality presets on the same model doesn't reuse old stems."""
        if self.stem_sep is None:
            return "none"
        return f"{getattr(self.stem_sep, 'cache_id', self.stem_sep.name)}_v{STEM_CACHE_VERSION}"

    def plan(self, prompt: str, bpm: float | None = None) -> Plan:
        return parse_prompt(prompt, self.available_stems, bpm)

    def problem(self, plan: Plan) -> str | None:
        """Why this server can't run `plan`, written for musicians; None if it can.
        Checked when a job is submitted and reported by /plan, so the plugin can
        say so before any audio is touched."""
        if plan.needs_text_model and self.query_sep is None:
            terms = ", ".join(f"'{q.value}'" for q in plan.add_queries + plan.remove_queries)
            return (f"Free-text queries aren't set up, so {terms} can't run. Use stem names "
                    f"({', '.join(map(label, self.available_stems))}), or start the server with "
                    "--text-backend audiosep.")
        if self.stem_sep is None and plan.needs_stems:
            return "The separation model isn't loaded. See the server log."
        if plan.effects and (dep := FX.missing_dependency(plan.effects)):
            return (f"Pitch and tempo effects need the {dep} package on the server: "
                    f"pip install {dep}")
        if plan.stem_fx and any(q.host is None for q in plan.remove_queries):
            terms = ", ".join(f"'{q.value}'" for q in plan.remove_queries if q.host is None)
            return (f"Can't remove {terms} from audio with effects on it. Name the stem "
                    "it's in, or remove it without the effect.")
        return None

    def _stems(self, mix_audio: _LazyAudio, digest: str,
               report: StageProgress) -> dict[str, np.ndarray]:
        """Demucs stems for this file or region, from cache or freshly separated."""
        if self.stem_sep is None:
            raise SeparatorUnavailable("The separation model isn't loaded. See the server log.")
        region = mix_audio.region
        cached = self.cache.get_region(self.stem_key, digest, region, self.stem_sep.stems)
        if cached is not None:
            report("Stems (cached)", 1.0)
            return cached
        report("Loading audio", 0.0)
        mix, sr = mix_audio()
        wide, before = mix_audio.with_context()
        report("Separating stems", 0.0)
        if hasattr(self.stem_sep, "on_fallback"):  # surface OOM fallbacks in the plugin
            self.stem_sep.on_fallback = lambda msg: report(msg, 0.0)
        stems = self.stem_sep.separate(wide, sr, lambda p: report("Separating stems", p))
        ch, n = mix.shape
        stems = {s: A.fit_length(A.match_channels(a, ch)[:, before:], n)
                 for s, a in stems.items()}
        stems = make_consistent(mix, stems)
        self.cache.put_stems(self.stem_key, self.cache.region_id(digest, region), stems)
        return stems

    def has_cached_stems(self, source: str | Path) -> bool:
        if self.stem_sep is None:
            return False
        return self.cache.has_stems(self.stem_key, A.file_digest(source), self.stem_sep.stems)

    def prepare(self, source: str | Path, progress: StageProgress | None = None,
                cancelled: Callable[[], bool] = lambda: False,
                start: float | None = None, end: float | None = None) -> None:
        """Speculatively separate a clip as soon as it is dropped, so the real
        job (submitted once the prompt is typed) only has to combine stems."""
        report = _cancellable(progress, cancelled)
        source = Path(source)
        if self.stem_sep is None or not source.is_file():
            return
        region = resolve_region(source, start, end)
        digest = A.file_digest(source)
        if self.cache.covers(self.stem_key, digest, region, self.stem_sep.stems):
            report("Stems (cached)", 1.0)
            return
        self._stems(_LazyAudio(source, region), digest, report)

    def run(self, source: str | Path, prompt: str,
            progress: StageProgress | None = None,
            cancelled: Callable[[], bool] = lambda: False,
            output_dir: Path | None = None, bpm: float | None = None,
            start: float | None = None, end: float | None = None) -> EngineResult:
        report = _cancellable(progress, cancelled)

        def check():
            if cancelled():
                raise Cancelled()

        # 1. Cheap checks first: nothing below decodes audio.
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        if source.suffix.lower() not in A.SUPPORTED_EXTS:
            raise ValueError(f"Unsupported file type: {source.suffix}")
        region = resolve_region(source, start, end)
        plan = self.plan(prompt, bpm)
        if (why := self.problem(plan)) is not None:
            raise SeparatorUnavailable(why)

        report("Reading clip", 0.02)
        digest = A.file_digest(source)
        mix_audio = _LazyAudio(source, region)
        clip_id = self.cache.region_id(digest, region)  # query cache and file name
        sr = A.samplerate(source)

        # 2. Stems: from the cache, else decode + separate (+ consistent, cached).
        stems: dict[str, np.ndarray] = {}
        if not plan.is_passthrough and plan.needs_stems:
            stems = self._stems(mix_audio, digest,
                                lambda label, p: report(label, 0.05 + 0.55 * p))
        check()

        # 3. Combine the kept stems, one sum per effect chain. Consistent stems
        #    sum to the mix, so "sum of kept" equals "mix - dropped"; all kept
        #    with one chain is the untouched mix.
        groups = plan.fx_groups()
        if plan.keeps_all and len(groups) == 1:
            parts = [(groups[0][0], groups[0][1], mix_audio()[0].copy())]
        else:
            parts = [(chain, members, sum(stems[s] for s in members).astype(np.float32))
                     for chain, members in groups]
        if parts:
            ch, n = parts[0][2].shape
        else:
            some = next(iter(stems.values()), None)
            ch, n = some.shape if some is not None else mix_audio()[0].shape

        def query_est(q, cache_host, src_fn, label, lo, hi, length=n):
            est = self.cache.get_query(self.stem_key, clip_id, cache_host, q.value)
            if est is None:
                est = self.query_sep.separate(src_fn(), sr, q.value,
                                              lambda p: report(label, lo + (hi - lo) * p))
                est = A.fit_length(A.match_channels(est, ch), length)
                self.cache.put_query(self.stem_key, clip_id, cache_host, q.value, est)
            return A.fit_length(est, length)

        def mix_in(a: np.ndarray, b: np.ndarray, sign: int = 1) -> np.ndarray:
            """a + sign*b; tempo effects make parts differ in length, so the
            shorter one is padded with silence (all parts start at 0)."""
            m = max(a.shape[-1], b.shape[-1])
            return A.fit_length(a, m) + sign * A.fit_length(b, m)

        queries = [(q, +1) for q in plan.add_queries] + [(q, -1) for q in plan.remove_queries]
        span = 0.3 / max(len(queries), 1)
        qi = 0

        # 4. Removals inside a stem happen before effects, so "chipmunk drums
        #    without the kick" removes the kick the stem actually contains.
        if plan.stem_fx:
            for q in [q for q in plan.remove_queries if q.host]:
                check()
                lo = 0.6 + span * qi
                label = f"Removing '{q.value}'"
                report(label, lo)
                est = query_est(q, q.host, lambda: stems[q.host], label, lo, lo + span)
                parts = [(c, m, a - est if q.host in m else a) for c, m, a in parts]
                qi += 1
            queries = [(q, s) for q, s in queries if not (s < 0 and q.host)]

        # 5. Effects, once per chain. Tempo effects change a part's length.
        #    Starts empty, not clip-length, so a sped-up result has no silent tail.
        base = np.zeros((ch, 0), np.float32)
        for chain, _members, a in parts:
            check()
            if chain:
                a = FX.apply(a, sr, chain, lambda label, p: report(label, 0.6 + span * qi))
                want = round(n * FX.length_factor(chain))
                a = A.fit_length(A.match_channels(a, ch), want)
            base = mix_in(base, a)

        # 6. Free-text queries: additions, then removals from what is audible.
        for q, sign in queries:
            check()
            lo = 0.6 + span * qi
            hi = lo + span
            qi += 1
            label = f"{'Adding' if sign > 0 else 'Removing'} '{q.value}'"
            report(label, lo)
            cache_host = q.host or ("mix" if sign > 0 else f"base:{plan.summary()}")
            # A host-less removal searches what is currently audible.
            cur = base
            removing_from_result = sign < 0 and not q.host
            est = query_est(q, cache_host,
                            lambda: stems[q.host] if q.host else (
                                mix_audio()[0] if sign > 0 else cur),
                            label, lo, hi,
                            length=cur.shape[-1] if removing_from_result else n)
            if sign > 0 and q.fx:
                est = A.fit_length(A.match_channels(
                    FX.apply(est, sr, q.fx, lambda label, p: report(label, hi)), ch),
                    round(n * FX.length_factor(q.fx)))
            base = mix_in(base, est, sign)
        check()

        # 7. Write.
        report("Writing", 0.97)
        out_dir = Path(output_dir) if output_dir else self.output_dir
        # The summary covers what the prompt can't (the DAW's tempo for "at 150 bpm").
        tag = hashlib.sha1(f"{clip_id}|{prompt}|{plan.summary()}".encode()).hexdigest()[:6]
        # The start time tells the user where to place the result on the Playlist.
        at = f"__from-{region[0] / sr:.2f}s" if region else ""
        out = out_dir / f"{_slug(source.stem, 32)}__{_slug(prompt)}{at}__{tag}.wav"
        A.save(out, base.astype(np.float32), sr)
        report("Done", 1.0)
        return EngineResult(out, plan, sr, ch, base.shape[-1])
