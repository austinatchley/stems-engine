"""Creative effects named in the prompt ("chipmunk vocals", "lo-fi drums"),
key changes ("up a fifth") and tempo changes ("slowed", "at 150 bpm").

The planner calls `extract` to pull effect words out of each prompt term
and keeps the effect *names*. The engine calls `apply` on the summed audio of
every group of stems that share the same chain. Every effect keeps the input's
length and sample alignment, so the result still lines up with the clip in the
DAW, except the tempo effects, which change the length on purpose (the
plan's `length_factor` says by how much, and the plugin shows it). Reverb
tails stop at the end of the audio.

Pitch names: `chipmunk`/`deep` are character effects (+-12, applied to
everything they're put on); `pitch+N` is a transposition, which the planner
keeps off the drums when it comes from a group ("instrumental up 2
semitones"). Tempo names: `speed<r>` and `bpm<a>to<b>` stretch time and keep
the pitch; `slowed`/`spedup` are tape-style (pitch and speed together).

Pitch uses Signalsmith Stretch (MIT, `python-stretch`). A plain transpose
moves the formants with the pitch, which is what makes +12 sound like a
chipmunk and -12 like a demon. Everything else is scipy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

MAX_SEMITONES = 24
MIN_SPEED, MAX_SPEED = 0.25, 4.0
SLOWED, SPED_UP = 0.8, 1.25  # tape speeds for "slowed" and "sped up"


class FxUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Effect:
    name: str
    label: str            # shown in the plan summary
    stage: int            # chain order: -1 tempo, 0 pitch, 1 tone/drive, 2 space
    phrases: tuple[str, ...]


# Named effects. Order inside a chain follows `stage`, then this order, never
# the order of the words in the prompt, so "reverb chipmunk" == "chipmunk reverb".
EFFECTS: dict[str, Effect] = {e.name: e for e in (
    Effect("slowed", f"slowed, {SLOWED:g}x tape", -1,
           ("slowed", "slowed down", "slow-mo", "screwed")),
    Effect("spedup", f"sped up, {SPED_UP:g}x tape", -1,
           ("sped up", "sped-up", "speed up", "nightcore", "nightcored")),
    Effect("chipmunk", "chipmunk, +12 st", 0,
           ("chipmunk", "chipmunks", "chipmunked", "chipmunk style", "helium")),
    Effect("deep", "deep, -12 st", 0,
           ("deep", "demon", "demonic", "monster")),
    Effect("telephone", "telephone", 1,
           ("telephone", "phone", "on the phone", "over the phone")),
    Effect("radio", "radio", 1,
           ("radio", "old radio", "am radio", "walkie talkie", "megaphone", "bullhorn")),
    Effect("muffled", "muffled", 1,
           ("muffled", "underwater", "lowpassed", "low passed", "low-passed",
            "from another room", "next door", "behind a wall")),
    Effect("lofi", "lo-fi", 1,
           ("lo-fi", "lofi", "lo fi", "low fi", "low-fi", "tape")),
    Effect("bitcrush", "bitcrushed", 1,
           ("bitcrushed", "bitcrush", "bit crushed", "bit-crushed", "crushed",
            "8-bit", "8 bit", "8bit")),
    Effect("distorted", "distorted", 1,
           ("distorted", "distortion", "overdriven", "overdrive", "saturated",
            "saturation", "fuzz", "fuzzy", "dirty", "blown out")),
    Effect("reverb", "reverb", 2,
           ("reverb", "reverbed", "reverby", "verb", "wet", "roomy", "spacey",
            "spacy", "in a hall", "hall", "cathedral", "ambient")),
)}

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
        "twelve": 12}
_N = r"(?:\d+(?:\.\d+)?|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")"
# Pitch units in semitones. A bare "step"/"tone" is a whole step, as musicians say it.
_UNITS = [(r"semitones?|semis?|st|half[- ]?steps?|half[- ]?tones?", 1),
          (r"whole[- ]?steps?|whole[- ]?tones?|steps?|tones?", 2),
          (r"octaves?", 12)]
_UNIT = "|".join(u for u, _ in _UNITS)
_INTERVALS = {
    "minor second": 1, "major second": 2, "minor third": 3, "major third": 4,
    "third": 4, "perfect fourth": 5, "fourth": 5, "tritone": 6, "perfect fifth": 7,
    "fifth": 7, "minor sixth": 8, "major sixth": 9, "sixth": 9, "minor seventh": 10,
    "seventh": 10, "major seventh": 11, "octave": 12,
}
_INTV = "|".join(sorted(map(re.escape, _INTERVALS), key=len, reverse=True))
_AMT = rf"(?P<amt>{_N}\s*(?:{_UNIT})|(?:an?\s+)?(?:{_INTV}))"
_PITCHED = r"(?:(?:pitch(?:ed)?|shift(?:ed)?|transpose[d]?)\s+)?"

# Longest forms first; each gives (sign word or sign char, amount text).
_PITCH_PATTERNS = [re.compile(p) for p in (
    rf"\b{_PITCHED}(?P<dir>up|down)\s+(?:by\s+)?{_AMT}(?!\w)",
    rf"(?<![\w.+-]){_AMT}\s+(?P<dir>up|down|higher|lower)\b",
    rf"(?<![\w.])(?P<sign>[+-])?(?P<amt>{_N}\s*(?:{_UNIT}))(?!\w)",
    r"\boctave\s+(?P<dir>up|down)\b",
)]
_CHARACTER_PITCH = re.compile(r"\b(?:pitch(?:ed)?|shift(?:ed)?)\s+(?P<dir>up|down)\b")


def _amount(text: str | None) -> float:
    """Semitones in "3 semitones", "two steps", "a fifth", "an octave"."""
    if not text:
        return 12.0
    if (bare := re.sub(r"^an?\s+", "", text)) in _INTERVALS:  # "a fifth"
        return float(_INTERVALS[bare])
    if text in _INTERVALS:
        return float(_INTERVALS[text])
    m = re.fullmatch(rf"({_N})\s*({_UNIT})", text)
    for unit, size in _UNITS:
        if re.fullmatch(unit, m[2]):
            return _num(m[1]) * size
    raise ValueError(text)  # pragma: no cover - the regexes only match units above


# Tempo. "bpm" forms need the clip's tempo: from the prompt ("from 140 to 150
# bpm") or the DAW's (passed in as `bpm`).
_F = r"\d+(?:\.\d+)?"
_TEMPO_PATTERNS: list[tuple[re.Pattern, Callable]] = [
    (re.compile(rf"\b(?:from\s+)?(?P<a>{_F})\s*(?:bpm\s*)?(?:to|->)\s*(?P<b>{_F})\s*bpm\b"),
     lambda m, bpm: ("bpm", float(m["a"]), float(m["b"]))),
    (re.compile(rf"\b(?:(?:at|to|in)\s+)?(?P<b>{_F})\s*bpm\b"),
     lambda m, bpm: ("bpm", bpm, float(m["b"]))),
    (re.compile(rf"\b(?:at\s+)?(?P<p>{_F})\s*(?:%|percent)\s+(?:speed|tempo)\b"),
     lambda m, bpm: ("speed", float(m["p"]) / 100)),
    (re.compile(rf"\b(?P<p>{_F})\s*(?:%|percent)\s+(?P<d>faster|slower)\b"),
     lambda m, bpm: ("speed", 1 + (1 if m["d"] == "faster" else -1) * float(m["p"]) / 100)),
    (re.compile(rf"\b(?:at\s+)?(?P<x>{_F})\s*x\s+(?:speed|tempo)\b"),
     lambda m, bpm: ("speed", float(m["x"]))),
    (re.compile(rf"\b(?P<x>{_F})\s*x\s+(?P<d>faster|slower)\b"),
     lambda m, bpm: ("speed", float(m["x"]) if m["d"] == "faster" else 1 / float(m["x"]))),
    (re.compile(r"\b(?:at\s+)?(?:half[- ]?(?:time|speed)|halftime)\b"),
     lambda m, bpm: ("speed", 0.5)),
    (re.compile(r"\b(?:at\s+)?double[- ]?(?:time|speed)\b"),
     lambda m, bpm: ("speed", 2.0)),
]


def _num(s: str) -> float:
    return float(_NUM.get(s, s))


def _sign(word: str | None) -> int:
    return -1 if word in ("down", "lower", "-") else 1


def pitch_name(semitones: float) -> str:
    return f"pitch{semitones:+g}"


def _pitch_of(name: str) -> float | None:
    if name == "chipmunk":
        return 12.0
    if name == "deep":
        return -12.0
    if name.startswith("pitch"):
        return float(name[len("pitch"):])
    return None


def is_transpose(name: str) -> bool:
    """A key change (kept off the drums when it comes from a group)."""
    return name.startswith("pitch")


def speed_name(r: float) -> str:
    return f"speed{r:.6g}"


def bpm_name(a: float, b: float) -> str:
    return f"bpm{a:g}to{b:g}"


def speed_of(name: str) -> tuple[float, bool] | None:
    """(playback speed, tape-style?) for a tempo effect, else None."""
    if name == "slowed":
        return SLOWED, True
    if name == "spedup":
        return SPED_UP, True
    if name.startswith("speed"):
        return float(name[len("speed"):]), False
    if m := re.fullmatch(r"bpm([\d.]+)to([\d.]+)", name):
        return float(m[2]) / float(m[1]), False
    return None


def length_factor(chain) -> float:
    """Output length / input length for a chain."""
    f = 1.0
    for n in chain:
        if (sp := speed_of(n)) is not None:
            f /= sp[0]
    return f


def describe(name: str) -> str:
    if name in EFFECTS:
        return EFFECTS[name].label
    if (m := re.fullmatch(r"bpm([\d.]+)to([\d.]+)", name)):
        return f"{m[1]}->{m[2]} BPM"
    if name.startswith("speed"):
        return f"{speed_of(name)[0]:.3g}x speed"
    return f"{_pitch_of(name):+g} st"


def _stage(name: str) -> int:
    if name in EFFECTS:
        return EFFECTS[name].stage
    return -1 if speed_of(name) is not None else 0


def _order(name: str) -> int:
    return list(EFFECTS).index(name) if name in EFFECTS else -1


def normalize(names) -> tuple[str, ...]:
    """Dedupe and sort into processing order."""
    return tuple(sorted(dict.fromkeys(names), key=lambda n: (_stage(n), _order(n))))


_EFFECT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in sorted(
        (p for e in EFFECTS.values() for p in e.phrases), key=len, reverse=True)) + r")(?!\w)")
_PHRASE_TO_EFFECT = {p: e.name for e in EFFECTS.values() for p in e.phrases}

# Glue words left over once the effect words are gone ("lots of reverb on the
# vocals" -> "lots of on the vocals"). Stripped from the ends of the term only,
# so a stem name that contains one ("a cappella") survives.
_GLUE = {"with", "on", "in", "a", "an", "the", "to", "of", "effect", "effects", "fx",
         "sounding", "sound", "sounds", "like", "style", "make", "add", "apply", "put",
         "some", "lots", "lot", "more", "heavy", "heavily", "little", "bit", "slightly",
         "and", "by", "voice effect", "filter", "at", "from", "speed", "tempo"}


def extract(term: str, bpm: float | None = None) -> tuple[tuple[str, ...], str]:
    """Split a cleaned prompt term into (effect names, what remains).

    "chipmunk vocals" -> (("chipmunk",), "vocals")
    "vocals up a fifth" -> (("pitch+7",), "vocals")
    "beat at 150 bpm" -> (("bpm140to150",), "beat")   with bpm=140
    "reverb" -> (("reverb",), "")
    A term with no effect words comes back unchanged. Raises ValueError for
    amounts out of range, or a target tempo with no known source tempo.
    """
    names: list[str] = []
    rest = term

    def take_tempo(rule):
        def take(m: re.Match) -> str:
            kind, *vals = rule(m, bpm)
            if kind == "bpm":
                a, b = vals
                if not a:
                    raise ValueError(
                        f"Say the clip's tempo too, like 'from 140 to {b:g} bpm' "
                        "(the DAW's tempo isn't available).")
                r, name = b / a, bpm_name(round(a, 2), b)
            else:
                r = vals[0]
                name = speed_name(r)
            if not MIN_SPEED <= r <= MAX_SPEED:
                raise ValueError(f"Tempo changes go from {MIN_SPEED:g}x to {MAX_SPEED:g}x "
                                 f"speed, not {r:.3g}x.")
            names.append(name)
            return " "
        return take

    for pattern, rule in _TEMPO_PATTERNS:
        rest = pattern.sub(take_tempo(rule), rest)

    def take_pitch(m: re.Match) -> str:
        d = m.groupdict()
        st = _sign(d.get("dir") or d.get("sign")) * _amount(d.get("amt"))
        if not st:
            return m[0]
        if abs(st) > MAX_SEMITONES:
            raise ValueError(f"Pitch shifts go up to {MAX_SEMITONES} semitones "
                             f"either way, not {st:+g}.")
        names.append(pitch_name(st))
        return " "

    for pattern in _PITCH_PATTERNS:
        rest = pattern.sub(take_pitch, rest)
    rest = _CHARACTER_PITCH.sub(
        lambda m: names.append("chipmunk" if m["dir"] == "up" else "deep") or " ", rest)

    def take_effect(m: re.Match) -> str:
        names.append(_PHRASE_TO_EFFECT[m[0]])
        return " "
    rest = _EFFECT_RE.sub(take_effect, rest)
    if not names:
        return (), term

    words = rest.split()
    while words and words[0] in _GLUE:
        words.pop(0)
    while words and words[-1] in _GLUE:
        words.pop()
    return normalize(names), " ".join(words)


# --- processing --------------------------------------------------------------

def missing_dependency(names) -> str | None:
    """What's needed to run these effects that isn't installed, or None."""
    if any(_pitch_of(n) is not None or (speed_of(n) or (0, True))[1] is False
           for n in names):
        try:
            import python_stretch  # noqa: F401
        except ImportError:
            return "python-stretch"
    return None


def _pitch(x: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    try:
        import python_stretch as ps
    except ImportError as e:
        raise FxUnavailable("Pitch effects need python-stretch: pip install python-stretch") from e
    s = ps.Signalsmith.Stretch(0)  # fixed seed: the same prompt gives the same file
    s.preset(x.shape[0], sr)
    s.setTransposeSemitones(float(semitones))
    # Same length out, latency compensated (checked against a transient).
    return np.ascontiguousarray(s.process(np.ascontiguousarray(x, dtype=np.float32)))


def _stretch(x: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """New tempo, same pitch. Output length is len / speed."""
    try:
        import python_stretch as ps
    except ImportError as e:
        raise FxUnavailable("Tempo changes need python-stretch: pip install python-stretch") from e
    s = ps.Signalsmith.Stretch(0)
    s.preset(x.shape[0], sr)
    s.timeFactor = float(speed)
    return np.ascontiguousarray(s.process(np.ascontiguousarray(x, dtype=np.float32)))


def _tape(x: np.ndarray, speed: float) -> np.ndarray:
    """Play faster or slower like a tape: pitch and tempo move together."""
    fr = Fraction(speed).limit_denominator(1000)
    return resample_poly(x, fr.denominator, fr.numerator, axis=-1)


def _filter(x: np.ndarray, sr: int, kind: str, freq) -> np.ndarray:
    nyq = sr / 2
    if kind == "band":
        lo, hi = freq
        hi = min(hi, 0.95 * nyq)
        sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    else:
        sos = butter(4, min(freq, 0.95 * nyq), btype=kind, fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=-1)  # zero phase: no timing shift


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _match_level(y: np.ndarray, ref: np.ndarray, max_gain: float = 4.0) -> np.ndarray:
    """Tone effects throw away energy; bring the level back near the input's
    so "telephone vocals" isn't just quieter vocals."""
    r_in, r_out = _rms(ref), _rms(y)
    if r_out < 1e-9:
        return y
    return y * min(r_in / r_out, max_gain)


def _drive(x: np.ndarray, amount: float) -> np.ndarray:
    return _match_level(np.tanh(amount * x) / amount, x)


def _crush(x: np.ndarray, bits: int, hold: int) -> np.ndarray:
    levels = 2 ** (bits - 1)
    y = np.round(x * levels) / levels
    if hold > 1:
        n = y.shape[-1]
        y = np.repeat(y[..., ::hold], hold, axis=-1)[..., :n]
    return y


def _reverb(x: np.ndarray, sr: int, seconds: float = 2.2, wet: float = 0.35) -> np.ndarray:
    """Convolve with a synthetic room: decaying noise, a seed per channel for
    stereo width, darker as it decays. Deterministic."""
    n_ir = int(seconds * sr)
    t = np.arange(n_ir) / sr
    pre = int(0.02 * sr)
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        noise = np.random.default_rng(1234 + c).standard_normal(n_ir)
        ir = noise * np.exp(-6.9 * t / seconds)  # -60 dB at `seconds`
        ir = _filter(ir[None], sr, "lowpass", 6000)[0]
        ir = np.concatenate([np.zeros(pre), ir])
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-12
        tail = fftconvolve(x[c], ir)[: x.shape[-1]]
        out[c] = x[c] + wet * tail
    return out


def _apply_one(x: np.ndarray, sr: int, name: str) -> np.ndarray:
    if (sp := speed_of(name)) is not None:
        speed, tape = sp
        return _tape(x, speed) if tape else _stretch(x, sr, speed)
    if (st := _pitch_of(name)) is not None:
        return _pitch(x, sr, st)
    if name == "telephone":
        return _drive(_match_level(_filter(x, sr, "band", (300, 3400)), x), 2.0)
    if name == "radio":
        return _drive(_match_level(_filter(x, sr, "band", (500, 4500)), x), 4.0)
    if name == "muffled":
        return _match_level(_filter(x, sr, "lowpass", 700), x, max_gain=2.0)
    if name == "lofi":
        y = _filter(x, sr, "lowpass", 4000)
        y = _crush(_drive(y, 1.5), bits=10, hold=2)
        return _match_level(y, x, max_gain=2.0)
    if name == "bitcrush":
        return _crush(x, bits=6, hold=4)
    if name == "distorted":
        return _drive(x, 8.0)
    if name == "reverb":
        return _reverb(x, sr)
    raise ValueError(f"Unknown effect: {name}")


def apply(audio: np.ndarray, sr: int, chain, progress: Callable[[str, float], None] | None = None
          ) -> np.ndarray:
    """Run a chain on (channels, samples) audio. Same channels out; the same
    length unless the chain has a tempo effect (see `length_factor`)."""
    y = audio
    for i, name in enumerate(chain):
        if progress:
            progress(f"Applying {describe(name)}", i / len(chain))
        y = _apply_one(y, sr, name)
    return np.asarray(y, dtype=np.float32)
