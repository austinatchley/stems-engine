"""Score StemPrompt's output against real stems (SDR, in dB).

Input: a folder with one subfolder per song, each holding the true stems:

    songs/
      song-a/truth/{vocals,drums,bass,other}.wav
      song-b/truth/...

For each song the mix is the sum of the true stems, scaled down if it would
clip (the stems are scaled by the same factor, so they still sum to the mix).
The real Engine with a DemucsSeparator then runs every kept-stem combination
(14 for four stems: everything except "none" and "all"), and each output is
scored against the sum of the matching true stems. Combinations whose truth is
silent (e.g. "vocals" on an instrumental) are skipped, not scored.

    python scripts/eval_separation.py path/to/songs --model htdemucs_ft --device auto

A 12-stem DeFormer model (--model deformer_s) is scored on the same four stems:
"other" in a prompt means all its other stems, so the numbers compare directly.

Separation and scoring are separate functions, so scoring is unit-tested with
the fake separators (tests/test_eval_separation.py). Work files (mixes, stem
cache, outputs) go to a temporary folder that is deleted afterwards.

Never commit the songs, the stems or the printed results: the repo is public.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.planner import DEFORMER_12, DEMUCS_4

STEMS = DEMUCS_4
PEAK = 0.99             # mix peak after scaling
SILENT_DBFS = -60.0     # truth quieter than this (RMS) isn't scored
EPS = 1e-10


# ----------------------------------------------------------------- loading

def load_truth(song_dir: Path, stems: tuple[str, ...] = STEMS) -> tuple[dict[str, np.ndarray], int]:
    """True stems as (channels, samples) float32, aligned to one length and
    channel count. A missing stem file counts as a silent stem."""
    found: dict[str, np.ndarray] = {}
    rates = set()
    for s in stems:
        f = song_dir / "truth" / f"{s}.wav"
        if f.is_file():
            a, sr = A.load(f)
            found[s] = a
            rates.add(sr)
    if not found:
        raise ValueError(f"No stems in {song_dir / 'truth'}")
    if len(rates) > 1:
        raise ValueError(f"Stems in {song_dir / 'truth'} have different sample rates: {sorted(rates)}")
    ch = max(a.shape[0] for a in found.values())
    n = max(a.shape[1] for a in found.values())
    truth = {s: A.fit_length(A.match_channels(found[s], ch), n) if s in found
             else np.zeros((ch, n), np.float32) for s in stems}
    return truth, rates.pop()


def build_mix(truth: dict[str, np.ndarray], peak: float = PEAK
              ) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Mix = sum of stems, scaled so it doesn't clip. Returns the mix, the
    stems scaled by the same gain (they still sum to the mix), and the gain."""
    mix = sum(truth.values())
    top = float(np.max(np.abs(mix))) if mix.size else 0.0
    gain = peak / top if top > peak else 1.0
    scaled = {s: (a * gain).astype(np.float32) for s, a in truth.items()}
    return (mix * gain).astype(np.float32), scaled, gain


# ----------------------------------------------------------------- scoring

def combos(stems: tuple[str, ...] = STEMS) -> list[tuple[str, ...]]:
    """Every kept-stem set except none and all, in a stable order."""
    return [c for k in range(1, len(stems))
            for c in itertools.combinations(stems, k)]


def combo_name(combo: tuple[str, ...]) -> str:
    return "+".join(combo)


def is_silent(a: np.ndarray, dbfs: float = SILENT_DBFS) -> bool:
    rms = float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) if a.size else 0.0
    return rms <= 10 ** (dbfs / 20)


def sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Signal-to-distortion ratio over the whole clip, all channels:
    10 log10(|ref|^2 / |ref - est|^2). The estimate is trimmed/padded to the
    reference's length so a few samples of padding can't fail the score."""
    est = A.fit_length(A.match_channels(estimate, reference.shape[0]), reference.shape[1])
    ref = reference.astype(np.float64)
    err = ref - est.astype(np.float64)
    return float(10 * np.log10((np.sum(ref ** 2) + EPS) / (np.sum(err ** 2) + EPS)))


def score_song(truth: dict[str, np.ndarray],
               outputs: dict[tuple[str, ...], np.ndarray]) -> dict[tuple[str, ...], float | None]:
    """SDR per combination; None where the true combination is silent."""
    scores: dict[tuple[str, ...], float | None] = {}
    for combo, est in outputs.items():
        ref = sum(truth[s] for s in combo)
        scores[combo] = None if is_silent(ref) else sdr(ref, est)
    return scores


def mean_scored(scores: dict[tuple[str, ...], float | None]) -> float | None:
    vals = [v for v in scores.values() if v is not None]
    return float(np.mean(vals)) if vals else None


# ----------------------------------------------------------------- separation

def separate_song(engine: Engine, mix_path: Path, combo_list: list[tuple[str, ...]],
                  output_dir: Path) -> dict[tuple[str, ...], np.ndarray]:
    """Runs the real Engine once per combination. The first run separates and
    fills the stem cache; the rest only combine cached stems."""
    outputs = {}
    for combo in combo_list:
        res = engine.run(mix_path, ", ".join(combo), output_dir=output_dir)
        outputs[combo] = A.load(res.output_path)[0]
    return outputs


def scored_stems(engine: Engine) -> tuple[str, ...]:
    """The true stems to score against: DeFormer's 12 are folded into four."""
    stems = engine.available_stems
    return DEMUCS_4 if stems == DEFORMER_12 else stems


def find_songs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if (d / "truth").is_dir())


@dataclass
class SongResult:
    name: str
    scores: dict[tuple[str, ...], float | None]
    seconds: float


def evaluate(root: Path, engine: Engine, work: Path, log=print) -> list[SongResult]:
    results = []
    stems = scored_stems(engine)
    cl = combos(stems)
    for song in find_songs(root):
        truth, sr = load_truth(song, stems)
        mix, truth, gain = build_mix(truth)
        mix_path = work / f"{len(results):03d}_mix.wav"
        A.save(mix_path, mix, sr)
        t = time.perf_counter()
        outputs = separate_song(engine, mix_path, cl, work / "out")
        secs = time.perf_counter() - t
        scores = score_song(truth, outputs)
        results.append(SongResult(song.name, scores, secs))
        note = f" (mix scaled by {gain:.2f})" if gain < 1 else ""
        log(f"{song.name}: {secs:.1f} s{note}")
    return results


# ----------------------------------------------------------------- report

def _fmt(v: float | None) -> str:
    return "   -  " if v is None else f"{v:6.1f}"


def format_tables(results: list[SongResult], stems: tuple[str, ...] = STEMS) -> str:
    cl = combos(stems)
    lines = [f"SDR in dB ({len(cl)} kept-stem combinations; '-' = silent truth, skipped)", ""]

    name_w = max([4] + [len(r.name) for r in results])
    head = f"{'song':<{name_w}} " + " ".join(f"{s:>6}" for s in stems) + "  mean(all)  scored"
    lines += [head, "-" * len(head)]
    for r in results:
        singles = " ".join(_fmt(r.scores.get((s,))) for s in stems)
        n = sum(v is not None for v in r.scores.values())
        lines.append(f"{r.name:<{name_w}} {singles}     {_fmt(mean_scored(r.scores))}  {n:>3}/{len(cl)}")

    lines += ["", f"{'combination':<26} {'mean':>6} {'min':>6} {'max':>6}  songs"]
    lines.append("-" * 54)
    for c in cl:
        vals = [r.scores[c] for r in results if r.scores.get(c) is not None]
        if vals:
            lines.append(f"{combo_name(c):<26} {np.mean(vals):6.1f} {min(vals):6.1f} "
                         f"{max(vals):6.1f}  {len(vals):>5}")
        else:
            lines.append(f"{combo_name(c):<26} {'-':>6} {'-':>6} {'-':>6}  {0:>5}")

    song_means = [m for r in results if (m := mean_scored(r.scores)) is not None]
    if song_means:
        lines += ["", f"Mean over songs: {np.mean(song_means):.2f} dB ({len(song_means)} songs)"]
    return "\n".join(lines)


# ----------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("songs", type=Path, help="Folder of song folders, each with truth/<stem>.wav")
    p.add_argument("--model", default="htdemucs_ft", help="Demucs model, or deformer_s / deformer_m (default htdemucs_ft)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    p.add_argument("--shifts", type=int, default=1)
    p.add_argument("--overlap", type=float, default=None,
                   help="Default 0.25 (Demucs) or 0.5 (DeFormer)")
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="DeFormer only")
    p.add_argument("--segment", type=float, default=None, help="Seconds per chunk (bounds VRAM)")
    args = p.parse_args(argv)

    if not args.songs.is_dir() or not find_songs(args.songs):
        print(f"No song folders with a truth/ subfolder in {args.songs}", file=sys.stderr)
        return 2

    from stemprompt.separators.deformer_sep import DeFormerSeparator, is_deformer
    if is_deformer(args.model):
        sep = DeFormerSeparator(args.model, args.device, precision=args.precision,
                                overlap=0.5 if args.overlap is None else args.overlap)
        print(f"Model {args.model} on {sep.device}, {sep.precision}, overlap={sep.overlap}")
    else:
        from stemprompt.separators.demucs_sep import DemucsSeparator
        sep = DemucsSeparator(args.model, args.device, shifts=args.shifts, segment=args.segment,
                              overlap=0.25 if args.overlap is None else args.overlap)
        print(f"Model {args.model} on {sep.device}, shifts={args.shifts}, overlap={sep.overlap}")

    with tempfile.TemporaryDirectory(prefix="stemprompt-eval-") as tmp:
        work = Path(tmp)
        engine = Engine(sep, None, work / "cache", work / "out")
        results = evaluate(args.songs, engine, work)
    print()
    print(format_tables(results, scored_stems(engine)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
