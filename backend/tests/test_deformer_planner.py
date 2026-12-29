"""Prompts against DeFormer's 12 stems (no "other"), without the model."""

import numpy as np
import pytest

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.planner import DEFORMER_12, DEMUCS_4, DEMUCS_6, label, parse_prompt
from stemprompt.testing import tone

OTHERS = [s for s in DEFORMER_12 if s not in ("drums", "bass", "vocals")]


def keep(prompt, available=DEFORMER_12):
    plan = parse_prompt(prompt, available)
    assert not plan.needs_text_model
    return plan.keep_stems


@pytest.mark.parametrize("stem", DEFORMER_12)
def test_every_stem_can_be_named_by_its_label(stem):
    assert keep(label(stem)) == [stem]
    assert keep(stem) == [stem]


@pytest.mark.parametrize("prompt,stems", [
    ("guitar", ["ac_guitar", "e_guitar"]),
    ("other", OTHERS),
    ("synth and strings", ["keys", "strings"]),
    ("instrumental", [s for s in DEFORMER_12 if s != "vocals"]),
    ("no guitar", [s for s in DEFORMER_12 if "guitar" not in s]),
])
def test_names_and_groups(prompt, stems):
    assert keep(prompt) == stems


@pytest.mark.parametrize("prompt,host", [
    ("sax", "wind"), ("violin", "strings"), ("rhodes", "keys"),
    ("guitar solo", "e_guitar"), ("kick", "drums"),
    ("riser", None), ("guitar loop", None),  # never the missing "other"
])
def test_queries_search_the_right_stem(prompt, host):
    (q,) = parse_prompt(prompt, DEFORMER_12).add_queries
    assert q.host == host


def test_effects_reach_both_guitars_and_labels_are_shown():
    plan = parse_prompt("guitar with reverb", DEFORMER_12)
    assert plan.stem_fx == {"ac_guitar": ("reverb",), "e_guitar": ("reverb",)}
    assert "acoustic guitar + electric guitar" in plan.summary()


def test_demucs_models_are_unaffected():
    assert parse_prompt("guitar", DEMUCS_4).add_queries[0].host == "other"
    assert keep("guitar", DEMUCS_6) == ["guitar"]
    assert keep("other", DEMUCS_6) == ["other"]
    for prompt in ("strings", "synth", "sfx", "acoustic guitar"):
        assert parse_prompt(prompt, DEMUCS_4).add_queries, prompt
    assert parse_prompt("rhodes", DEMUCS_6).add_queries[0].host == "piano"


class Fake12:
    name, stems = "fake12", DEFORMER_12

    def separate(self, audio, sr, progress=None):
        ch, n = audio.shape
        return {s: tone(100 + 50 * i, n, sr, ch) for i, s in enumerate(self.stems)}


def test_engine_folds_other(tmp_path):
    sr = n = 22050
    stems = {s: tone(100 + 50 * i, n, sr) for i, s in enumerate(DEFORMER_12)}
    src = tmp_path / "mix.wav"
    A.save(src, sum(stems.values()), sr)
    eng = Engine(Fake12(), None, tmp_path / "cache", tmp_path / "out")
    out, _ = A.load(eng.run(src, "other").output_path)
    np.testing.assert_allclose(out, sum(stems[s] for s in OTHERS), atol=1e-5)
    # The error for a free-text prompt lists names the user can type.
    assert "acoustic guitar" in eng.problem(eng.plan("violin"))
