import numpy as np
import pytest

from stemprompt import fx as FX
from stemprompt.planner import PlanError, parse_prompt

from conftest import SR


@pytest.mark.parametrize("term,names,rest", [
    ("chipmunk vocals", ("chipmunk",), "vocals"),
    ("vocals chipmunked", ("chipmunk",), "vocals"),
    ("vocals up an octave", ("chipmunk",), "vocals"),
    ("vocals pitched up", ("chipmunk",), "vocals"),
    ("vocals an octave lower", ("deep",), "vocals"),
    ("demon vocals", ("deep",), "vocals"),
    ("vocals up 3 semitones", ("pitch+3",), "vocals"),
    ("vocals down two half steps", ("pitch-2",), "vocals"),
    ("vocals -5 st", ("pitch-5",), "vocals"),
    ("7 semitones", ("pitch+7",), ""),
    ("lots of reverb on the vocals", ("reverb",), "vocals"),
    ("vocals sounding like a chipmunk", ("chipmunk",), "vocals"),
    ("reverb chipmunk drums", ("chipmunk", "reverb"), "drums"),
    ("lo-fi telephone keys", ("telephone", "lofi"), "keys"),
    ("a cappella", (), "a cappella"),
    ("kick", (), "kick"),
])
def test_extract(term, names, rest):
    assert FX.extract(term) == (names, rest)


def test_extract_rejects_huge_shift():
    with pytest.raises(ValueError):
        FX.extract("vocals up 3 octaves")


@pytest.mark.parametrize("prompt,keep,stem_fx", [
    ("chipmunk vocals", ["vocals"], {"vocals": ("chipmunk",)}),
    ("drums with reverb", ["drums"], {"drums": ("reverb",)}),
    ("drums and bass, lo-fi", ["drums", "bass"], {"bass": ("lofi",)}),
    ("reverb, vocals", ["vocals"], {"vocals": ("reverb",)}),
    ("chipmunk vocals and drums", ["drums", "vocals"], {"vocals": ("chipmunk",)}),
    ("chipmunk", ["drums", "bass", "other", "vocals"],
     {s: ("chipmunk",) for s in ("drums", "bass", "other", "vocals")}),
    ("no vocals, reverb", ["drums", "bass", "other"], {}),
    ("everything except chipmunk vocals", ["drums", "bass", "other"], {}),
    ("deep instrumental", ["drums", "bass", "other"],
     {s: ("deep",) for s in ("drums", "bass", "other")}),
])
def test_plan_effects(prompt, keep, stem_fx):
    plan = parse_prompt(prompt)
    assert plan.keep_stems == keep
    assert plan.stem_fx == stem_fx
    assert not plan.needs_text_model


def test_effect_word_inside_a_term_stays_with_it():
    plan = parse_prompt("drums and lo-fi bass")
    assert plan.stem_fx == {"bass": ("lofi",)}


def test_chipmunk_everything_needs_no_stems():
    plan = parse_prompt("chipmunk")
    assert not plan.is_passthrough and not plan.needs_stems
    assert parse_prompt("chipmunk vocals").needs_stems


def test_summary_names_effects():
    assert parse_prompt("chipmunk vocals and drums").summary() == \
        "keep: drums, vocals (chipmunk, +12 st)"
    s = parse_prompt("chipmunk vocals").summary()
    assert s == "keep: vocals (chipmunk, +12 st)"


def test_effects_on_query():
    plan = parse_prompt("vocals and the pad with reverb")
    assert plan.add_queries[0].value == "pad" and plan.add_queries[0].fx == ("reverb",)


def test_bad_shift_is_a_plan_error():
    with pytest.raises(PlanError):
        parse_prompt("vocals up 40 semitones")


def _sine(freq, n=SR, ch=2):
    t = np.arange(n) / SR
    return np.tile(0.3 * np.sin(2 * np.pi * freq * t), (ch, 1)).astype(np.float32)


def _peak_hz(x):
    f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    return f[np.abs(np.fft.rfft(x[0])).argmax()]


@pytest.mark.parametrize("name", sorted(FX.EFFECTS) + ["pitch+3"])
def test_every_effect_keeps_shape_and_is_deterministic(name):
    if FX.missing_dependency([name]):
        pytest.skip("python-stretch not installed")
    x = _sine(440)
    a, b = FX.apply(x, SR, (name,)), FX.apply(x, SR, (name,))
    assert a.shape == x.shape and a.dtype == np.float32
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)


def test_chipmunk_doubles_the_pitch():
    pytest.importorskip("python_stretch")
    y = FX.apply(_sine(220), SR, ("chipmunk",))
    assert abs(_peak_hz(y) - 440) < 5
    assert abs(_peak_hz(FX.apply(_sine(440), SR, ("deep",))) - 220) < 5


def test_telephone_keeps_level_and_removes_lows():
    x = _sine(80) + _sine(1000)
    y = FX.apply(x, SR, ("telephone",))
    spec = np.abs(np.fft.rfft(y[0]))
    assert spec[1000] > 20 * spec[80]  # 1 s at SR: bin index == Hz
    assert 0.5 < np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2)) < 2
