"""The real DeFormer code on a tiny random network: shapes, plumbing, and that
limit_memory doesn't change the output. Skipped unless `deformer` is installed
(it is optional and non-commercial, see separators/deformer_sep.py)."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("deformer")

from deformer import DeFormer, DeFormerConfig  # noqa: E402

from stemprompt.planner import DEFORMER_12  # noqa: E402
from stemprompt.separators import SeparatorUnavailable  # noqa: E402
from stemprompt.separators.deformer_sep import DeFormerSeparator, limit_memory  # noqa: E402

SEG = 4096


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(segment_samples=SEG, dims=[4, 8, 16], nfft=256,
                                    hop_size=256, slot_width=16, n_demix_layers=1)).eval()
    # Residual branches start at zero; randomise them so every layer matters.
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(std=0.02)
    return model


@pytest.fixture
def sep(net):
    return DeFormerSeparator("tiny", device="cpu", _model=copy.deepcopy(net))


def test_limit_memory_gives_the_same_output(net):
    x = 0.1 * torch.randn(1, 2, SEG)
    sliced = copy.deepcopy(net)
    limit_memory(sliced, max_tokens=500)  # small enough that every layer is sliced
    with torch.inference_mode():
        a, b = net(x), sliced(x)
    assert a.abs().max() > 0
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("sr,ch", [(44100, 2), (48000, 2), (48000, 1), (22050, 1)])
def test_shapes_and_alignment(sep, sr, ch):
    n = SEG * 2 + 77
    audio = (0.1 * np.random.default_rng(0).standard_normal((ch, n))).astype(np.float32)
    seen = []
    stems = sep.separate(audio, sr, seen.append)
    assert tuple(stems) == DEFORMER_12
    for s in stems.values():
        assert s.shape == (ch, n) and s.dtype == np.float32 and np.isfinite(s).all()
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) > 2


def test_cancel_stops_between_windows(sep):
    class Stop(Exception):
        pass

    calls = []

    def progress(p):
        calls.append(p)
        raise Stop

    with pytest.raises(Stop):
        sep.separate(np.zeros((2, SEG * 8), np.float32), 44100, progress)
    assert len(calls) == 1
    sep.separate(np.zeros((2, SEG), np.float32), 44100)  # the hook is gone
    assert len(calls) == 1


def test_out_of_memory_is_a_clear_error_not_a_cpu_fallback(sep, monkeypatch):
    def boom(*a):
        raise RuntimeError("CUDA out of memory (simulated)")
    monkeypatch.setattr(sep, "_separate", boom)
    with pytest.raises(SeparatorUnavailable, match="htdemucs_ft"):
        sep.separate(np.zeros((2, SEG), np.float32), 44100)


def test_precision(net):
    x = (0.1 * np.random.default_rng(0).standard_normal((2, SEG))).astype(np.float32)
    seps = {p: DeFormerSeparator("tiny", device="cpu", precision=p, _model=copy.deepcopy(net))
            for p in ("fp32", "bf16")}
    a, b = (s.separate(x, 44100)["drums"] for s in seps.values())
    assert not np.array_equal(a, b)                    # the setting takes effect
    assert np.sum((a - b) ** 2) < 0.01 * np.sum(a ** 2)
    fp16 = DeFormerSeparator("tiny", device="cpu", precision="fp16", _model=copy.deepcopy(net))
    assert fp16.cache_id != seps["fp32"].cache_id


def test_invalid_audio_is_an_error(net):
    broken = copy.deepcopy(net)
    with torch.no_grad():
        broken.bottleneck.contract.bias.fill_(float("nan"))
    sep = DeFormerSeparator("tiny", device="cpu", _model=broken)
    with pytest.raises(SeparatorUnavailable, match="fp32"):
        sep.separate(np.zeros((2, SEG), np.float32), 44100)


def test_unknown_model():
    with pytest.raises(ValueError, match="deformer_s"):
        DeFormerSeparator("deformer_xl", device="cpu")


def test_unknown_precision(net):
    with pytest.raises(ValueError, match="int8"):
        DeFormerSeparator("tiny", device="cpu", precision="int8", _model=copy.deepcopy(net))


def test_region_through_the_engine(sep, tmp_path):
    """Only the selection (plus context) reaches the model, and the twelve stems
    line up with it: they sum to the selected part of the clip."""
    from stemprompt import audio as A
    from stemprompt.engine import Engine

    sr = 44100
    clip = np.random.default_rng(3).uniform(-0.3, 0.3, (2, 8 * sr)).astype(np.float32)
    A.save(tmp_path / "clip.wav", clip, sr)
    lengths, separate = [], sep.separate

    def spy(audio, *args):
        lengths.append(audio.shape[-1])
        return separate(audio, *args)

    sep.separate = spy
    eng = Engine(sep, None, tmp_path / "cache", tmp_path / "out")
    kept = eng.run(tmp_path / "clip.wav", "drums", start=3, end=5)
    rest = eng.run(tmp_path / "clip.wav", "everything except drums", start=3, end=5)
    total = A.load(kept.output_path)[0] + A.load(rest.output_path)[0]
    np.testing.assert_allclose(total, clip[:, 3 * sr:5 * sr], atol=1e-4)
    assert lengths == [4 * sr]
