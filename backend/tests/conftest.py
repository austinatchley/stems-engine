import numpy as np
import pytest

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.testing import STEM_FREQS, FakeQuerySep, FakeStemSep, tone as make_tone  # noqa: F401

SR = 22050
N = SR  # 1 second


def _tone(freq, ch=2):
    return make_tone(freq, N, SR, ch)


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
