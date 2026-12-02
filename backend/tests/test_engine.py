import numpy as np
import pytest
from fastapi.testclient import TestClient

from stemprompt import audio as A
from stemprompt.engine import Engine
from stemprompt.separators import SeparatorUnavailable
from stemprompt.server import create_app

from conftest import SR, STEM_FREQS, FakeStemSep


def run(engine, mix_file, prompt):
    res = engine.run(mix_file, prompt)
    out, sr = A.load(res.output_path)
    return res, out, sr


def test_keeps_selected_stems(engine, mix_file, tone):
    res, out, sr = run(engine, mix_file, "drums and bass")
    assert sr == SR and out.shape == (2, SR)
    np.testing.assert_allclose(out, tone(100) + tone(55), atol=1e-5)


def test_residual_mode_matches_sum(engine, mix_file, tone):
    _, out, _ = run(engine, mix_file, "instrumental")
    np.testing.assert_allclose(out, tone(100) + tone(55) + tone(440), atol=1e-5)


def test_passthrough_skips_separation(engine, mix_file):
    run(engine, mix_file, "everything")
    assert engine.stem_sep.calls == 0


def test_stems_are_cached(engine, mix_file):
    run(engine, mix_file, "vocals")
    run(engine, mix_file, "drums")
    assert engine.stem_sep.calls == 1


def test_query_subtracted_within_host(engine, mix_file, tone):
    _, out, _ = run(engine, mix_file, "drums without the kick")
    np.testing.assert_allclose(out, 0.5 * tone(100), atol=1e-5)
    assert engine.query_sep.calls == ["kick"]


def test_query_added_from_host(engine, mix_file, tone):
    _, out, _ = run(engine, mix_file, "vocals and the pad")
    np.testing.assert_allclose(out, tone(880) + 0.5 * tone(440), atol=1e-5)


def test_needs_text_model(tmp_path, mix_file):
    eng = Engine(FakeStemSep(), None, tmp_path / "c", tmp_path / "o")
    with pytest.raises(SeparatorUnavailable):
        eng.run(mix_file, "drums without the kick")


def test_mono_source(engine, tmp_path, tone):
    p = tmp_path / "mono.wav"
    A.save(p, tone(100, ch=1), SR)
    _, out, _ = run(engine, p, "drums")
    assert out.shape == (1, SR)


def test_http_api(engine, mix_file):
    import time
    c = TestClient(create_app(engine))
    assert c.get("/health").json()["stems"] == ["drums", "bass", "other", "vocals"]
    assert c.post("/plan", json={"prompt": "no vocals"}).json()["summary"] == \
        "keep: drums, bass, other"
    assert c.post("/jobs", json={"source_path": str(mix_file), "prompt": ""}).status_code == 400
    assert c.post("/jobs", json={"source_path": "/nope.wav", "prompt": "x"}).status_code == 400

    job = c.post("/jobs", json={"source_path": str(mix_file), "prompt": "bass"}).json()
    for _ in range(100):
        j = c.get(f"/jobs/{job['id']}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.02)
    assert j["status"] == "done", j
    assert j["result_path"].endswith(".wav")
    assert c.get("/jobs/missing").status_code == 404
