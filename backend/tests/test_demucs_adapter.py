"""Runs the real DemucsSeparator code path (resampling, channel handling,
normalisation, apply_model, OOM ladder) on a randomly initialised HTDemucs.
Output is noise, so only shapes/alignment/plumbing are checked. Skipped when
torch/demucs aren't installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("demucs")

from demucs.htdemucs import HTDemucs  # noqa: E402

from stemprompt.separators.demucs_sep import DemucsSeparator  # noqa: E402

STEMS = ["drums", "bass", "other", "vocals"]


@pytest.fixture(scope="module")
def sep():
    torch.manual_seed(0)
    model = HTDemucs(sources=STEMS, channels=8, t_layers=1, segment=4)
    return DemucsSeparator("random", device="cpu", _model=model)


@pytest.mark.parametrize("sr,ch", [(44100, 2), (48000, 2), (48000, 1), (22050, 1)])
def test_shapes_and_alignment(sep, sr, ch):
    n = int(sr * 1.37)  # odd length to catch off-by-one resampling
    audio = (0.1 * np.random.default_rng(0).standard_normal((ch, n))).astype(np.float32)
    stems = sep.separate(audio, sr)
    assert list(stems) == STEMS
    for s in stems.values():
        assert s.shape == (ch, n) and s.dtype == np.float32
        assert np.isfinite(s).all()


def test_oom_falls_back_and_model_returns(sep, monkeypatch):
    calls = []
    real = sep._separate_on

    def flaky(audio, sr, device, segment, progress):
        calls.append((device, segment))
        if len(calls) < 3:
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(audio, sr, "cpu", segment, progress)

    moved = []
    real_to = sep._model.to
    monkeypatch.setattr(sep._model, "to", lambda d, *a, **k: (moved.append(str(d)), real_to("cpu"))[1])
    sep.device = "cuda"  # pretend; there is no GPU in CI
    monkeypatch.setattr(sep, "_separate_on", flaky)
    try:
        out = sep.separate(np.zeros((2, 44100), np.float32), 44100)
    finally:
        sep.device = "cpu"
    assert calls == [("cuda", None), ("cuda", 3.9), ("cuda", 1.95)]
    assert out["vocals"].shape == (2, 44100)
    assert moved[-1] == "cuda"  # model moved back to the GPU for the next job


def test_progress_reports_real_chunks(sep):
    seen = []
    sep.separate(np.zeros((2, 44100 * 10), np.float32), 44100, seen.append)
    assert seen == sorted(seen), "progress must not go backwards"
    middle = [p for p in seen if 0.05 < p < 0.9]
    assert len(middle) >= 2, f"expected per-chunk updates, got {seen}"
    assert seen[-1] == 1.0
