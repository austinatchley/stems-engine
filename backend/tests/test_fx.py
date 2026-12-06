import numpy as np
import pytest

from stemprompt import fx as FX
from stemprompt.planner import PlanError, parse_prompt

from conftest import SR


@pytest.mark.parametrize("term,names,rest", [
    ("chipmunk vocals", ("chipmunk",), "vocals"),
    ("vocals chipmunked", ("chipmunk",), "vocals"),
    ("vocals up an octave", ("pitch+12",), "vocals"),
    ("vocals up a fifth", ("pitch+7",), "vocals"),
    ("vocals a minor third higher", ("pitch+3",), "vocals"),
    ("vocals down a whole step", ("pitch-2",), "vocals"),
    ("vocals up 2 steps", ("pitch+4",), "vocals"),
    ("vocals transposed down a perfect fourth", ("pitch-5",), "vocals"),
    ("vocals octave down", ("pitch-12",), "vocals"),
    ("slowed vocals", ("slowed",), "vocals"),
    ("nightcore", ("spedup",), ""),
    ("drums at half time", ("speed0.5",), "drums"),
    ("drums double time", ("speed2",), "drums"),
    ("beat at 75% speed", ("speed0.75",), "beat"),
    ("beat 10% faster", ("speed1.1",), "beat"),
    ("beat 1.5x slower", ("speed0.666667",), "beat"),
    ("beat from 140 to 150 bpm", ("bpm140to150",), "beat"),
    ("beat 140 -> 150 bpm", ("bpm140to150",), "beat"),
    ("vocals pitched up", ("chipmunk",), "vocals"),
    ("vocals an octave lower", ("pitch-12",), "vocals"),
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


def test_target_bpm_uses_the_daws_tempo():
    assert FX.extract("beat at 150 bpm", bpm=140) == (("bpm140to150",), "beat")
    with pytest.raises(ValueError, match="Say the clip's tempo"):
        FX.extract("beat at 150 bpm")
    with pytest.raises(ValueError, match="Tempo changes"):
        FX.extract("beat at 600 bpm", bpm=100)


def test_key_change_on_a_group_skips_the_drums():
    plan = parse_prompt("instrumental up 2 semitones")
    assert plan.stem_fx == {"bass": ("pitch+2",), "other": ("pitch+2",)}
    assert plan.summary() == "keep: drums, bass + other (+2 st)"
    everything = parse_prompt("up 2 semitones")
    assert "drums" not in everything.stem_fx and everything.needs_stems
    # Named directly, the drums are pitched; character effects aren't key changes.
    assert parse_prompt("drums up 2 semitones").stem_fx == {"drums": ("pitch+2",)}
    assert parse_prompt("chipmunk beat").stem_fx == {"drums": ("chipmunk",), "bass": ("chipmunk",)}


def test_tempo_on_a_group_includes_the_drums():
    plan = parse_prompt("instrumental at 150 bpm, up 2 semitones", bpm=140)
    assert plan.stem_fx["drums"] == ("bpm140to150",)
    assert plan.stem_fx["bass"] == ("bpm140to150", "pitch+2")
    assert plan.length_factor == pytest.approx(140 / 150)


def test_length_factor_is_the_longest_part():
    assert parse_prompt("slowed vocals and drums").length_factor == pytest.approx(1 / 0.8)
    assert parse_prompt("chipmunk vocals").length_factor == 1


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


@pytest.mark.parametrize("name", sorted(FX.EFFECTS) + ["pitch+3", "speed0.75", "bpm140to150"])
def test_every_effect_has_the_planned_length_and_is_deterministic(name):
    if FX.missing_dependency([name]):
        pytest.skip("python-stretch not installed")
    x = _sine(440)
    a, b = FX.apply(x, SR, (name,)), FX.apply(x, SR, (name,))
    assert a.shape[0] == x.shape[0] and a.dtype == np.float32
    assert abs(a.shape[1] - x.shape[1] * FX.length_factor((name,))) <= 2
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)


def test_chipmunk_doubles_the_pitch():
    pytest.importorskip("python_stretch")
    y = FX.apply(_sine(220), SR, ("chipmunk",))
    assert abs(_peak_hz(y) - 440) < 5
    assert abs(_peak_hz(FX.apply(_sine(440), SR, ("deep",))) - 220) < 5


def test_stretch_keeps_pitch_and_tape_moves_it():
    pytest.importorskip("python_stretch")
    assert abs(_peak_hz(FX.apply(_sine(440), SR, ("speed0.75",))) - 440) < 5
    assert abs(_peak_hz(FX.apply(_sine(440), SR, ("slowed",))) - 440 * FX.SLOWED) < 5


def test_telephone_keeps_level_and_removes_lows():
    x = _sine(80) + _sine(1000)
    y = FX.apply(x, SR, ("telephone",))
    spec = np.abs(np.fft.rfft(y[0]))
    assert spec[1000] > 20 * spec[80]  # 1 s at SR: bin index == Hz
    assert 0.5 < np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2)) < 2
