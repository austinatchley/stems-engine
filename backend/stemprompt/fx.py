"""Creative effects named in the prompt ("chipmunk vocals", "lo-fi drums").

The planner calls `extract` to pull effect words out of each prompt term
and keeps the effect *names*. The engine calls `apply` on the summed audio of
every group of stems that share the same chain. Every effect keeps the input's
length and sample alignment, so the result still lines up with the clip in the
DAW: nothing here changes time (no "slowed"), and reverb tails stop at the end
of the clip.

Pitch uses Signalsmith Stretch (MIT, `python-stretch`). A plain transpose
moves the formants with the pitch, which is what makes +12 sound like a
chipmunk and -12 like a demon. Everything else is scipy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

MAX_SEMITONES = 24


class FxUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Effect:
    name: str
    label: str            # shown in the plan summary
    stage: int            # chain order: 0 pitch, 1 tone/drive, 2 space
    phrases: tuple[str, ...]


# Named effects. Order inside a chain follows `stage`, then this order, never
# the order of the words in the prompt, so "reverb chipmunk" == "chipmunk reverb".
EFFECTS: dict[str, Effect] = {e.name: e for e in (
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
_N = r"(\d+(?:\.\d+)?|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")"
_SEMI = r"(?:semitones?|semis?|st|half[- ]?steps?|steps?)"
_UP = r"(?:up|higher)"
_DOWN = r"(?:down|lower)"
_PITCHED = r"(?:(?:pitch(?:ed)?|shift(?:ed)?|transpose[d]?)\s+)?"

# (regex, how to read semitones from the match). Longest forms first.
_PITCH_PATTERNS: list[tuple[re.Pattern, Callable[[re.Match], float]]] = [
    (re.compile(rf"\b{_PITCHED}(up|down)\s+(?:by\s+)?{_N}\s+octaves?\b"),
     lambda m: _sign(m[1]) * 12 * _num(m[2])),
    (re.compile(rf"\b{_N}\s+octaves?\s+({_UP}|{_DOWN})\b"),
     lambda m: _sign(m[2]) * 12 * _num(m[1])),
    (re.compile(rf"\b{_PITCHED}(up|down)\s+(?:by\s+)?{_N}\s*{_SEMI}(?!\w)"),
     lambda m: _sign(m[1]) * _num(m[2])),
    (re.compile(rf"(?<![\w.])([+-]?){_N}\s*{_SEMI}(?:\s+({_UP}|{_DOWN}))?(?!\w)"),
     lambda m: (-1 if m[1] == "-" else 1) * (_sign(m[3]) if m[3] else 1) * _num(m[2])),
    (re.compile(r"\b(?:octave\s+(up|down)|(up|down)\s+(?:an\s+)?octave|"
                r"(?:pitch(?:ed)?|shift(?:ed)?)\s+(up|down))\b"),
     lambda m: _sign(m[1] or m[2] or m[3]) * 12),
]


def _num(s: str) -> float:
    return float(_NUM.get(s, s))


def _sign(word: str) -> int:
    return -1 if word in ("down", "lower") else 1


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


def is_known(name: str) -> bool:
    return name in EFFECTS or (name.startswith("pitch") and _pitch_of(name) is not None)


def describe(name: str) -> str:
    if name in EFFECTS:
        return EFFECTS[name].label
    return f"{_pitch_of(name):+g} st"


def _stage(name: str) -> int:
    return EFFECTS[name].stage if name in EFFECTS else 0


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
         "and", "by", "voice effect", "filter"}


def extract(term: str) -> tuple[tuple[str, ...], str]:
    """Split a cleaned prompt term into (effect names, what remains).

    "chipmunk vocals" -> (("chipmunk",), "vocals")
    "vocals up 3 semitones" -> (("pitch+3",), "vocals")
    "reverb" -> (("reverb",), "")
    A term with no effect words comes back unchanged.
    """
    names: list[str] = []
    rest = term
    for pattern, semis in _PITCH_PATTERNS:
        def take(m: re.Match) -> str:
            st = semis(m)
            if not st:
                return m[0]
            if abs(st) > MAX_SEMITONES:
                raise ValueError(f"Pitch shifts go up to {MAX_SEMITONES} semitones "
                                 f"either way, not {st:+g}.")
            names.append("chipmunk" if st == 12 else "deep" if st == -12 else pitch_name(st))
            return " "
        rest = pattern.sub(take, rest)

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
    if any(_pitch_of(n) is not None for n in names):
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
    """Run a chain on (channels, samples) audio. Same shape out."""
    y = audio
    for i, name in enumerate(chain):
        if progress:
            progress(f"Applying {describe(name)}", i / len(chain))
        y = _apply_one(y, sr, name)
    return np.asarray(y, dtype=np.float32)
