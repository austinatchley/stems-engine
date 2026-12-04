"""Stand-in separators for tests and plugin development (no torch, no downloads).

Each fake stem is a distinct sine wave so results can be checked exactly.
Used by the test-suite and by `stemprompt-server --dev-fake-separators`.
"""

from __future__ import annotations

import time

import numpy as np

from .planner import DEMUCS_4

STEM_FREQS = {"drums": 100, "bass": 55, "other": 440, "vocals": 880}


def tone(freq: float, n: int, sr: int, ch: int = 2) -> np.ndarray:
    t = np.arange(n) / sr
    return np.tile(0.1 * np.sin(2 * np.pi * freq * t), (ch, 1)).astype(np.float32)


class FakeStemSep:
    name = "fake"
    stems = DEMUCS_4

    def __init__(self, chunk_delay: float = 0.0, chunks: int = 10):
        self.calls = 0
        self.chunk_delay, self.chunks = chunk_delay, chunks

    def separate(self, audio, sr, progress=None):
        self.calls += 1
        for i in range(self.chunks):
            if self.chunk_delay:
                time.sleep(self.chunk_delay)
            if progress:
                progress((i + 1) / self.chunks)
        ch, n = audio.shape
        return {s: tone(f, n, sr, ch) for s, f in STEM_FREQS.items()}


class FakeQuerySep:
    """Pretends the queried sound is exactly half of whatever it is given."""
    name = "fakeq"

    def __init__(self):
        self.calls = []

    def separate(self, audio, sr, query, progress=None):
        self.calls.append(query)
        return 0.5 * audio
