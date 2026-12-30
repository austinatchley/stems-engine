"""Audio I/O helpers. Internal format everywhere: float32 ndarray, shape (channels, samples)."""

from __future__ import annotations

import hashlib
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SUPPORTED_EXTS = {".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3"}


def load(path: str | Path, start: int = 0, stop: int | None = None) -> tuple[np.ndarray, int]:
    """The whole file, or only samples [start, stop)."""
    # Seeking in an MP3 gives a few frames of silence first (the decoder needs
    # the frames before), so decode from the beginning and cut.
    skip = start if Path(path).suffix.lower() == ".mp3" else 0
    data, sr = sf.read(str(path), dtype="float32", always_2d=True,  # (n, ch)
                       start=start - skip, stop=stop)
    data = data[skip:]
    return np.ascontiguousarray(data.T), sr


def samplerate(path: str | Path) -> int:
    """From the file header: no decode."""
    return sf.info(str(path)).samplerate


def frames(path: str | Path) -> int:
    """Length in samples, from the file header: no decode."""
    return sf.info(str(path)).frames


def duration(path: str | Path) -> float:
    """Seconds, from the file header: no decode."""
    return sf.info(str(path)).duration


def save(path: str | Path, audio: np.ndarray, sr: int) -> None:
    # 32-bit float WAV: no clipping when stems are summed/subtracted, and the
    # gain of the result matches the original clip exactly.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.T, sr, subtype="FLOAT")


def resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return audio
    g = gcd(sr_from, sr_to)
    return resample_poly(audio, sr_to // g, sr_from // g, axis=-1).astype(np.float32)


def match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.shape[0] == channels:
        return audio
    if channels == 1:
        return audio.mean(axis=0, keepdims=True)
    if audio.shape[0] == 1:
        return np.repeat(audio, channels, axis=0)
    return audio[:channels]


def fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    """Pad/trim so the result stays sample-aligned with the source clip."""
    if audio.shape[-1] == n:
        return audio
    if audio.shape[-1] > n:
        return audio[..., :n]
    return np.pad(audio, ((0, 0), (0, n - audio.shape[-1])))


def file_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
