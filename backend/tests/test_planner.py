import pytest

from stemprompt.planner import DEMUCS_6, PlanError, parse_prompt


def keep(p, **kw):
    return parse_prompt(p, **kw).keep_stems


@pytest.mark.parametrize("prompt,expected", [
    ("vocals", ["vocals"]),
    ("just the vox", ["vocals"]),
    ("drums and bass", ["drums", "bass"]),
    ("drums, bass & vocals", ["drums", "bass", "vocals"]),
    ("everything except vocals", ["drums", "bass", "other"]),
    ("instrumental", ["drums", "bass", "other"]),
    ("no vocals", ["drums", "bass", "other"]),
    ("no vocals and bass", ["drums", "other"]),
    ("everything without drums plus vocals", ["bass", "other", "vocals"]),
    ("the rhythm section", ["drums", "bass"]),
    ("beat", ["drums", "bass"]),
    ("Isolate the DRUMS!", ["drums"]),
])
def test_stem_prompts(prompt, expected):
    plan = parse_prompt(prompt)
    assert plan.keep_stems == [s for s in ("drums", "bass", "other", "vocals") if s in expected]
    assert not plan.needs_text_model


def test_query_removed_from_host_stem():
    plan = parse_prompt("drums without the kick")
    assert plan.keep_stems == ["drums"]
    assert [(q.value, q.host) for q in plan.remove_queries] == [("kick", "drums")]


def test_hyphenated_words_are_not_split():
    plan = parse_prompt("drums minus the hi-hats")
    assert [(q.value, q.host) for q in plan.remove_queries] == [("hi-hats", "drums")]


def test_query_added_from_routed_host():
    plan = parse_prompt("vocals and the pluck synth")
    assert plan.keep_stems == ["vocals"]
    assert [(q.value, q.host) for q in plan.add_queries] == [("pluck synth", "other")]


def test_redundant_query_dropped():
    # snare is already inside the kept drums stem
    plan = parse_prompt("drums and snare")
    assert plan.add_queries == []


def test_removal_from_unkept_stem_dropped():
    plan = parse_prompt("vocals without the kick")
    assert plan.remove_queries == []


def test_unknown_query_uses_full_mix():
    plan = parse_prompt("crowd noise")
    assert plan.keep_stems == []
    assert plan.add_queries[0].host is None


def test_six_stem_model():
    assert keep("guitar and piano", available=DEMUCS_6) == ["guitar", "piano"]
    # same words on 4-stem model become queries inside "other"
    plan = parse_prompt("guitar")
    assert plan.add_queries[0].host == "other"


def test_passthrough():
    assert parse_prompt("everything").is_passthrough


@pytest.mark.parametrize("prompt", ["", "   ", "everything except everything"])
def test_errors(prompt):
    with pytest.raises(PlanError):
        parse_prompt(prompt)
