import numpy as np
import pytest

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.planner import DEMUCS_4

SR = 22050
N = SR  # 1 second


def _tone(freq, ch=2):
    t = np.arange(N) / SR
    return np.tile(0.1 * np.sin(2 * np.pi * freq * t), (ch, 1)).astype(np.float32)


# Each fake stem is a distinct sine, so results can be checked exactly.
STEM_FREQS = {"drums": 100, "bass": 55, "other": 440, "vocals": 880}


class FakeStemSep:
    name = "fake"
    stems = DEMUCS_4

    def __init__(self):
        self.calls = 0

    def separate(self, audio, sr, progress=None):
        self.calls += 1
        return {s: _tone(f, audio.shape[0]) for s, f in STEM_FREQS.items()}


class FakeQuerySep:
    """Pretends the queried sound is exactly half of whatever it is given."""
    name = "fakeq"

    def __init__(self):
        self.calls = []

    def separate(self, audio, sr, query, progress=None):
        self.calls.append(query)
        return 0.5 * audio


@pytest.fixture
def mix_file(tmp_path):
    mix = sum(_tone(f) for f in STEM_FREQS.values())
    p = tmp_path / "loop.wav"
    A.save(p, mix, SR)
    return p


@pytest.fixture
def engine(tmp_path):
    return Engine(FakeStemSep(), FakeQuerySep(), tmp_path / "cache", tmp_path / "out")


@pytest.fixture
def tone():
    return _tone
