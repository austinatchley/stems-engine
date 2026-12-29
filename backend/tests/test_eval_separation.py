"""The eval script's scoring, with the fake separators (no torch, no real audio)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.testing import STEM_FREQS, FakeStemSep, tone

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_separation.py"
spec = importlib.util.spec_from_file_location("eval_separation", SCRIPT)
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev  # dataclasses look the module up here
spec.loader.exec_module(ev)

SR, N = 22050, 22050


def write_song(root: Path, name: str, stems: dict[str, np.ndarray]) -> Path:
    d = root / name / "truth"
    d.mkdir(parents=True)
    for s, a in stems.items():
        A.save(d / f"{s}.wav", a, SR)
    return d.parent


def fake_truth(gain=1.0, silent=()):
    return {s: (np.zeros((2, N), np.float32) if s in silent else gain * tone(f, N, SR))
            for s, f in STEM_FREQS.items()}


def test_fourteen_combinations():
    cl = ev.combos()
    assert len(cl) == 14 and len(set(cl)) == 14
    assert () not in cl and tuple(ev.STEMS) not in cl


def test_sdr_known_values():
    ref = tone(440, N, SR)
    assert ev.sdr(ref, ref) > 80                      # exact: capped only by EPS
    assert ev.sdr(ref, 0.9 * ref) == pytest.approx(20.0, abs=1e-3)  # error = 0.1 ref
    assert ev.sdr(ref, np.zeros_like(ref)) == pytest.approx(0.0, abs=1e-3)
    # A few samples short is padded, not an error.
    assert ev.sdr(ref, ref[:, :-10]) > 20


def test_mix_is_scaled_to_avoid_clipping_and_stems_follow():
    truth = fake_truth(gain=8.0)                     # 4 tones at 0.8 peak each
    mix, scaled, gain = ev.build_mix(truth)
    assert gain < 1 and np.max(np.abs(mix)) == pytest.approx(ev.PEAK, rel=1e-4)
    np.testing.assert_allclose(sum(scaled.values()), mix, atol=1e-5)

    quiet = fake_truth()
    _, _, g = ev.build_mix(quiet)
    assert g == 1.0


def test_silent_truth_is_skipped():
    truth = fake_truth(silent=("vocals",))
    outputs = {c: sum(truth[s] for s in c) for c in ev.combos()}
    scores = ev.score_song(truth, outputs)
    assert scores[("vocals",)] is None                # only all-silent combos are skipped
    assert scores[("drums", "vocals")] is not None
    assert sum(v is None for v in scores.values()) == 1
    assert ev.mean_scored(scores) > 80


def test_load_truth_aligns_and_fills_missing(tmp_path):
    stems = fake_truth()
    stems["bass"] = stems["bass"][:1, : N - 100]      # mono and shorter
    del stems["vocals"]                               # missing file = silent
    song = write_song(tmp_path, "s", stems)
    truth, sr = ev.load_truth(song)
    assert sr == SR
    assert all(a.shape == (2, N) for a in truth.values())
    assert not truth["vocals"].any()


def test_end_to_end_with_fake_separator(tmp_path):
    """The fake separator returns exactly the true tones, so every scored
    combination should be near-perfect, and Demucs runs once per song."""
    root = tmp_path / "songs"
    write_song(root, "a", fake_truth())
    write_song(root, "b", fake_truth(silent=("vocals",)))
    (root / "not-a-song").mkdir()                     # no truth/: ignored

    sep = FakeStemSep()
    work = tmp_path / "work"
    work.mkdir()
    engine = Engine(sep, None, work / "cache", work / "out")
    results = ev.evaluate(root, engine, work, log=lambda *_: None)

    assert [r.name for r in results] == ["a", "b"]
    assert sep.calls == 2                             # stems cached across combos
    a, b = results
    assert all(v is not None and v > 60 for v in a.scores.values())
    assert b.scores[("vocals",)] is None
    # Song b's mix has no vocals but the fake still returns an 880 Hz "vocals"
    # stem; consistency spreads that error over all stems, so scores drop.
    assert b.scores[("drums",)] < a.scores[("drums",)]

    table = ev.format_tables(results)
    assert "drums+bass" in table and "Mean over songs" in table


def test_twelve_stem_model_is_scored_on_four(tmp_path):
    """DeFormer's nine other stems are folded into "other"."""
    from stemprompt.planner import DEFORMER_12

    class Fake12(FakeStemSep):
        stems = DEFORMER_12

        def separate(self, audio, sr, progress=None):
            four = super().separate(audio, sr, progress)
            other = four.pop("other")
            return {s: four.get(s, other / 9) for s in self.stems}

    root = tmp_path / "songs"
    write_song(root, "a", fake_truth())
    engine = Engine(Fake12(), None, tmp_path / "cache", tmp_path / "out")
    (result,) = ev.evaluate(root, engine, tmp_path, log=lambda *_: None)
    assert len(result.scores) == 14
    assert all(v > 60 for v in result.scores.values())
