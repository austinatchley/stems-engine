"""Compare separation models on one GPU: speed, memory, SDR, and files to listen to.

Normally run on a rented machine by scripts/compare_on_gpu.sh, but it works
anywhere the backend is installed:

    python scripts/compare_models.py songs results --models htdemucs_ft deformer_s:fp16

`songs` holds one folder per song, with either or both of:

    song-a/truth/{vocals,drums,bass,other}.wav   true stems: scored
    song-a/mix.wav                               no stems: only listened to

For each model ("name" or "name:precision", precision for DeFormer only):

- Selection: seconds for a 10 s selection, as the plugin would request it.
- Memory: peak use for that selection, and whether it still runs when limited
  to --vram-limit GB (to predict a smaller card).
- Songs: seconds per second of audio, and SDR if there are true stems.
- Files: results/listen/<song>/<stem>__<model>.flac, so the same stem from
  different models sort together. Stems that are silent are left out.

Only an excerpt of each song is used (--seconds), the same one for every model.
Each model runs in its own process, so one that fails or runs out of memory
doesn't affect the others, and results so far are always on disk.

Never commit the songs or the results: the repo is public.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_separation as ev  # noqa: E402

from stemprompt import audio as A  # noqa: E402
from stemprompt import gpu  # noqa: E402
from stemprompt.engine import Engine  # noqa: E402
from stemprompt.planner import label  # noqa: E402

DEFAULT_MODELS = ["htdemucs_ft", "deformer_s:fp16"]
SELECTION_S = 10.0
AUDIO_EXTS = (".wav", ".flac", ".aif", ".aiff", ".mp3", ".ogg")


def slug(model: str) -> str:
    return model.replace(":", "-")


# ----------------------------------------------------------------- input

def middle(n: int, want: int) -> slice:
    """The middle `want` samples of n (all of them if want is 0 or too long)."""
    if want <= 0 or want >= n:
        return slice(0, n)
    first = (n - want) // 2
    return slice(first, first + want)


def find_mix(song: Path) -> Path | None:
    return next((f for e in AUDIO_EXTS if (f := song / f"mix{e}").is_file()), None)


def find_songs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir()
                  if d.is_dir() and ((d / "truth").is_dir() or find_mix(d)))


def load_song(song: Path, seconds: float) -> tuple[np.ndarray, dict | None, int]:
    """(mix, true stems or None, sample rate), cut to the middle `seconds`."""
    if (song / "truth").is_dir():
        truth, sr = ev.load_truth(song)
        cut = middle(next(iter(truth.values())).shape[1], round(seconds * sr))
        mix, truth, _ = ev.build_mix({s: a[:, cut] for s, a in truth.items()})
        return mix, truth, sr
    mix, sr = A.load(find_mix(song))
    return mix[:, middle(mix.shape[1], round(seconds * sr))], None, sr


# ----------------------------------------------------------------- one model

def make_separator(model: str, device: str):
    name, _, precision = model.partition(":")
    if name == "fake":  # for testing this script without a model
        from stemprompt.testing import FakeStemSep
        return FakeStemSep()
    from stemprompt.separators.deformer_sep import DeFormerSeparator, is_deformer
    if is_deformer(name):
        return DeFormerSeparator(name, device, precision=precision or "auto")
    if precision:
        raise ValueError(f"'{model}': only DeFormer models take a precision")
    from stemprompt.separators.demucs_sep import DemucsSeparator
    return DemucsSeparator(name, device)


class GpuMemory:
    """Peak GPU memory held by this process. Does nothing without CUDA."""

    def __init__(self, device: str):
        torch = gpu.torch_or_none()
        self.cuda = torch.cuda if torch is not None and device.startswith("cuda") else None

    def reset(self) -> None:
        if self.cuda:
            self.cuda.synchronize()
            self.cuda.empty_cache()
            self.cuda.reset_peak_memory_stats()

    def peak_gb(self) -> float | None:
        return round(self.cuda.max_memory_reserved() / 2**30, 2) if self.cuda else None

    def limit(self, gb: float) -> bool:
        """False if there is nothing to test (no GPU, or it has no more than this)."""
        total = self.cuda.get_device_properties(0).total_memory / 2**30 if self.cuda else 0
        if total <= gb:
            return False
        self.cuda.empty_cache()
        self.cuda.set_per_process_memory_fraction(gb / total)
        return True

    def unlimit(self) -> None:
        if self.cuda:
            self.cuda.set_per_process_memory_fraction(1.0)


def fits(sep, clip: np.ndarray, sr: int, mem: GpuMemory, limit_gb: float) -> str | None:
    """'yes', 'no', or how Demucs had to adapt, when limited to limit_gb."""
    if not mem.limit(limit_gb):
        return None
    notes: list[str] = []
    if hasattr(sep, "on_fallback"):
        sep.on_fallback = notes.append
    try:
        sep.separate(clip, sr)
        return notes[-1] if notes else "yes"
    except Exception as e:
        if gpu.is_oom(e):
            return "no"
        raise
    finally:
        mem.unlimit()


def write_listening(engine: Engine, mix_path: Path, sr: int, model: str, out: Path,
                    seconds: float) -> None:
    """The four usual prompts plus every stem the model has, as short FLACs."""
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, audio: np.ndarray) -> None:
        cut = audio[:, middle(audio.shape[1], round(seconds * sr))]
        if not ev.is_silent(cut):
            sf.write(str(out / f"{name}.flac"), np.clip(cut, -1, 1).T, sr, subtype="PCM_16")

    save("_mix", A.load(mix_path)[0])
    names = dict.fromkeys((*ev.STEMS, *(label(s) for s in engine.available_stems)))
    for name in names:
        with tempfile.TemporaryDirectory(dir=engine.output_dir) as tmp:
            res = engine.run(mix_path, name, output_dir=Path(tmp))
            save(f"{name.replace(' ', '-')}__{slug(model)}", A.load(res.output_path)[0])


def run_model(model: str, songs: Path, results: Path, device: str, seconds: float,
              listen_seconds: float, vram_limit: float) -> dict:
    r: dict = {"model": model, "songs": {}}
    json_path = results / f"{slug(model)}.json"

    def store() -> None:
        json_path.write_text(json.dumps(r, indent=1))

    try:
        sep = make_separator(model, device)
        device = getattr(sep, "device", "cpu")
        r["device"] = gpu.device_info(device)
        r["precision"] = getattr(sep, "precision", None)
        if hasattr(sep, "warmup"):
            sep.warmup()
        mem = GpuMemory(device)

        with tempfile.TemporaryDirectory(prefix="stemprompt-compare-") as tmp:
            work = Path(tmp)
            (work / "out").mkdir()
            engine = Engine(sep, None, work / "cache", work / "out")
            for i, song in enumerate(find_songs(songs)):
                mix, truth, sr = load_song(song, seconds)
                mix_path = work / f"{song.name}.wav"
                A.save(mix_path, mix, sr)
                dur = mix.shape[1] / sr

                if i == 0:
                    # Its own cache entry: the whole excerpt isn't separated yet.
                    start = max(0.0, (dur - SELECTION_S) / 2)
                    mem.reset()
                    t = time.perf_counter()
                    engine.run(mix_path, "vocals", start=start, end=min(dur, start + SELECTION_S))
                    r["selection_seconds"] = round(time.perf_counter() - t, 2)
                    r["selection_length"] = round(min(dur, SELECTION_S), 2)
                    r["peak_gb"] = mem.peak_gb()
                    store()
                    clip = mix[:, middle(mix.shape[1], round((SELECTION_S + 2) * sr))]
                    r["vram_limit_gb"] = vram_limit
                    r["fits_limit"] = fits(sep, clip, sr, mem, vram_limit)
                    store()

                t = time.perf_counter()
                engine.prepare(mix_path)
                entry = {"seconds": round(time.perf_counter() - t, 2), "length": round(dur, 2)}
                r["songs"][song.name] = entry
                if truth is not None:
                    combos = ev.combos()
                    outs = ev.separate_song(engine, mix_path, combos, work / "out")
                    scores = ev.score_song(truth, outs)
                    entry["sdr"] = {ev.combo_name(c): v for c, v in scores.items()}
                    entry["sdr_mean"] = ev.mean_scored(scores)
                    del outs
                if listen_seconds > 0:
                    write_listening(engine, mix_path, sr, model,
                                    results / "listen" / song.name, listen_seconds)
                store()
                print(f"[{model}] {song.name}: {entry['seconds']} s for {dur:.0f} s of audio",
                      flush=True)
                for f in (work / "out").glob("*.wav"):
                    f.unlink()
    except Exception as e:
        traceback.print_exc()
        r["error"] = f"{type(e).__name__}: {e}"
    store()
    return r


# ----------------------------------------------------------------- report

def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def _num(v: float | None, fmt: str = ".1f", unit: str = "") -> str:
    return "-" if v is None else f"{v:{fmt}}{unit}"


def summary(runs: list[dict]) -> str:
    """Markdown. Averages use only songs every finished model scored, so one
    that stopped early isn't compared on a different set of songs."""
    lines = ["# Model comparison", ""]
    gpus = {r["device"].get("gpu") or "CPU" for r in runs if r.get("device")}
    lines += [f"Ran on: {', '.join(sorted(gpus)) or 'unknown'}", "", "## Speed and memory", ""]
    rows = []
    for r in runs:
        done = r["songs"].values()
        audio = sum(s["length"] for s in done)
        per_s = sum(s["seconds"] for s in done) / audio if audio else None
        rows.append([r["model"], _num(r.get("selection_seconds"), ".1f", " s"),
                     _num(per_s * 240 if per_s is not None else None, ".0f", " s"),
                     _num(r.get("peak_gb"), ".1f", " GB"), r.get("fits_limit") or "not tested"])
    length = next((r["selection_length"] for r in runs if "selection_length" in r), SELECTION_S)
    limit = next((r["vram_limit_gb"] for r in runs if "vram_limit_gb" in r), 0)
    lines += _table(["model", f"{length:.0f} s selection", "4-minute song (estimated)",
                     "peak GPU memory", f"runs in {limit:g} GB"], rows)

    ok = [r for r in runs if not r.get("error")]
    scored = [{n for n, s in r["songs"].items() if s.get("sdr_mean") is not None} for r in ok]
    common = sorted(set.intersection(*scored)) if scored else []
    if common:
        lines += [f"## SDR in dB, higher is better ({len(common)} songs)", ""]
        rows = []
        for r in ok:
            cells = []
            for stem in ev.STEMS:
                v = [x for n in common if (x := r["songs"][n]["sdr"].get(stem)) is not None]
                cells.append(_num(float(np.mean(v)) if v else None))
            mean = float(np.mean([r["songs"][n]["sdr_mean"] for n in common]))
            rows.append([r["model"], *cells, _num(mean, ".2f")])
        lines += _table(["model", *ev.STEMS, "all 14 combinations"], rows)
        lines += ["Per song, mean of all combinations:", ""]
        lines += _table(["song", *(r["model"] for r in ok)],
                        [[n, *(_num(r["songs"][n]["sdr_mean"]) for r in ok)] for n in common])
    errors = [f"- **{r['model']}**: {r['error']}" for r in runs if r.get("error")]
    if errors:
        lines += ["## Failed", "", *errors, ""]
    return "\n".join(lines)


# ----------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("songs", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, metavar="MODEL[:PRECISION]",
                   help=f"default: {' '.join(DEFAULT_MODELS)}")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--seconds", type=float, default=60,
                   help="Use the middle N seconds of each song (default 60, 0 = all)")
    p.add_argument("--listen-seconds", type=float, default=20,
                   help="Length of the files to listen to (default 20, 0 = none)")
    p.add_argument("--vram-limit", type=float, default=7.0,
                   help="GB to test against (default 7: an 8 GB card minus the desktop)")
    p.add_argument("--one", metavar="MODEL", help=argparse.SUPPRESS)  # child process
    args = p.parse_args(argv)
    if not args.songs.is_dir() or not find_songs(args.songs):
        print(f"No songs in {args.songs}: each needs its own folder with truth/<stem>.wav "
              "or mix.wav", file=sys.stderr)
        return 2
    args.results.mkdir(parents=True, exist_ok=True)

    if args.one:
        r = run_model(args.one, args.songs, args.results, args.device, args.seconds,
                      args.listen_seconds, args.vram_limit)
        return 1 if r.get("error") else 0

    runs = []
    for model in dict.fromkeys(args.models):
        print(f"\n=== {model}", flush=True)
        f = args.results / f"{slug(model)}.json"
        f.unlink(missing_ok=True)  # never report an earlier run's numbers
        code = subprocess.run([
            sys.executable, __file__, str(args.songs), str(args.results), "--one", model,
            "--device", args.device, "--seconds", str(args.seconds),
            "--listen-seconds", str(args.listen_seconds),
            "--vram-limit", str(args.vram_limit)]).returncode
        r = json.loads(f.read_text()) if f.is_file() else {"model": model, "songs": {}}
        if code and not r.get("error"):  # killed before it could say why
            r["error"] = f"the process died (exit code {code}), possibly out of memory"
        runs.append(r)
        (args.results / "summary.md").write_text(summary(runs))
    print("\n" + summary(runs))
    return 1 if any(r.get("error") for r in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
