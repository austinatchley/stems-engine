"""The model comparison script, with the fake separator (no torch, no GPU)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from stemprompt import audio as A
from stemprompt.testing import STEM_FREQS, tone

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_models.py"
spec = importlib.util.spec_from_file_location("compare_models", SCRIPT)
cm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cm
spec.loader.exec_module(cm)

SR = 8000


@pytest.fixture
def songs(tmp_path):
    root = tmp_path / "songs"
    for stem, f in STEM_FREQS.items():
        A.save(root / "a" / "truth" / f"{stem}.wav", tone(f, 16 * SR, SR), SR)
    A.save(root / "b" / "mix.wav", tone(300, 5 * SR, SR), SR)
    (root / "empty").mkdir()
    return root


def test_middle():
    assert cm.middle(100, 20) == slice(40, 60)
    assert cm.middle(100, 0) == cm.middle(100, 500) == slice(0, 100)


def test_the_whole_script(songs, tmp_path):
    out = tmp_path / "results"
    assert cm.main([str(songs), str(out), "--models", "fake", "--device", "cpu",
                    "--seconds", "14", "--listen-seconds", "2"]) == 0
    r = json.loads((out / "fake.json").read_text())
    assert set(r["songs"]) == {"a", "b"}
    assert r["selection_length"] == 10 and r["songs"]["a"]["length"] == 14
    assert len(r["songs"]["a"]["sdr"]) == 14 and "sdr" not in r["songs"]["b"]
    heard = {f.name for f in (out / "listen" / "a").iterdir()}
    assert heard == {"_mix.flac", *(f"{s}__fake.flac" for s in STEM_FREQS)}
    assert A.duration(out / "listen" / "a" / "_mix.flac") == 2
    assert "| fake |" in (out / "summary.md").read_text()


def test_one_failing_model_doesnt_stop_the_others(songs, tmp_path):
    out = tmp_path / "results"
    assert cm.main([str(songs), str(out), "--models", "fake:fp16x", "nope:fp16", "fake",
                    "--device", "cpu", "--listen-seconds", "0"]) == 1
    text = (out / "summary.md").read_text()
    assert "nope:fp16**: ValueError" in text and "(1 songs)" in text


def test_no_songs(tmp_path):
    assert cm.main([str(tmp_path), str(tmp_path / "r")]) == 2


def test_fits():
    class Mem:
        def __init__(self, can): self.can, self.limited = can, False
        def limit(self, gb): self.limited = self.can; return self.can
        def unlimit(self): self.limited = False

    class Sep:
        def __init__(self, error=None): self.error = error
        def separate(self, a, sr):
            if self.error:
                raise self.error

    a = np.zeros((2, 10), np.float32)
    assert cm.fits(Sep(), a, SR, Mem(False), 7) is None
    assert cm.fits(Sep(), a, SR, Mem(True), 7) == "yes"
    mem = Mem(True)
    assert cm.fits(Sep(RuntimeError("The GPU ran out of memory")), a, SR, mem, 7) == "no"
    assert not mem.limited
    with pytest.raises(KeyError):
        cm.fits(Sep(KeyError("x")), a, SR, Mem(True), 7)


def test_summary_only_averages_songs_every_model_scored():
    def run(name, means):
        return {"model": name, "songs": {
            n: {"seconds": 1, "length": 60, "sdr_mean": m, "sdr": {s: m for s in STEM_FREQS}}
            for n, m in means.items()}}
    text = cm.summary([run("x", {"a": 10.0, "b": 2.0}), run("y", {"a": 8.0})])
    assert "(1 songs)" in text and "| x | 10.0 | 10.0 | 10.0 | 10.0 | 10.00 |" in text


def test_twelve_stem_model(songs, tmp_path, monkeypatch):
    """Scored on the usual four stems; every one of its own stems can be heard."""
    from stemprompt.planner import DEFORMER_12, label

    class Twelve:
        name, stems = "twelve", DEFORMER_12

        def separate(self, audio, sr, progress=None):
            return {s: audio / 12 for s in self.stems}

    monkeypatch.setattr(cm, "make_separator", lambda *_: Twelve())
    (tmp_path / "r").mkdir()
    r = cm.run_model("deformer_s:fp16", songs, tmp_path / "r", "cpu", 60, 1, 7)
    assert "error" not in r and len(r["songs"]["a"]["sdr"]) == 14
    heard = {f.name.split("__")[0] for f in (tmp_path / "r" / "listen" / "a").glob("*__*")}
    assert heard == {"other", *(label(s).replace(" ", "-") for s in DEFORMER_12)}
