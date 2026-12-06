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


def test_instrumental_drops_vocals(engine, mix_file, tone):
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


def _wait(c, job_id, timeout=5.0):
    import time
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.02)
    raise AssertionError(j)


def test_prepare_caches_stems_for_later_job(engine, mix_file):
    c = TestClient(create_app(engine))
    j = c.post("/prepare", json={"source_path": str(mix_file)}).json()
    assert j["kind"] == "prepare"
    assert _wait(c, j["id"])["status"] == "done"
    assert engine.has_cached_stems(mix_file)

    job = c.post("/jobs", json={"source_path": str(mix_file), "prompt": "drums"}).json()
    done = _wait(c, job["id"])
    assert done["status"] == "done"
    assert engine.stem_sep.calls == 1  # the user job reused the prepared stems


def test_user_jobs_jump_ahead_of_prepares(tmp_path, mix_file):
    import threading
    from stemprompt.jobs import JobManager

    order, gate = [], threading.Event()

    class Recording(FakeStemSep):
        def separate(self, audio, sr, progress=None):
            gate.wait(5)
            return super().separate(audio, sr)

    eng = Engine(Recording(), None, tmp_path / "c", tmp_path / "o")
    real_prepare, real_run = eng.prepare, eng.run
    eng.prepare = lambda src, **kw: (order.append(("prepare", str(src))), real_prepare(src, **kw))[1]
    eng.run = lambda src, prompt, **kw: (order.append(("run", prompt)), real_run(src, prompt, **kw))[1]

    others = []
    for i in range(3):
        p = tmp_path / f"clip{i}.wav"
        p.write_bytes(mix_file.read_bytes())  # same audio, separate paths
        others.append(p)

    jm = JobManager(eng)
    jm.prepare(str(others[0]))           # starts running, blocks on gate
    import time; time.sleep(0.1)
    jm.prepare(str(others[1]))           # queued, priority 1
    jm.prepare(str(others[1]))           # duplicate: merged
    user = jm.submit(str(others[2]), "bass")  # queued, priority 0
    gate.set()
    for _ in range(200):
        if jm.get(user.id).status == "done" and jm.queue_depth() == 0:
            break
        time.sleep(0.02)
    assert [k for k, _ in order] == ["prepare", "run", "prepare"]


def test_cancel_interrupts_running_separation(tmp_path, mix_file):
    """Cancellation must take effect between chunks, not only between stages."""
    from stemprompt.engine import Cancelled

    chunks_done = []

    class Chunky(FakeStemSep):
        def separate(self, audio, sr, progress=None):
            for i in range(10):
                chunks_done.append(i)
                progress and progress((i + 1) / 10)
            return super().separate(audio, sr)

    eng = Engine(Chunky(), None, tmp_path / "c", tmp_path / "o")
    with pytest.raises(Cancelled):
        eng.run(mix_file, "drums", cancelled=lambda: len(chunks_done) >= 3)
    assert len(chunks_done) == 3
    assert not eng.has_cached_stems(mix_file)  # partial work is never cached


# ---------------------------------------------------------------- consistency, order of events

class LeakyStemSep(FakeStemSep):
    """Like a real separator: its stems miss part of the mix (here 20 %)."""
    name = "leaky"

    def separate(self, audio, sr, progress=None):
        return {s: 0.8 * a for s, a in super().separate(audio, sr, progress).items()}


def test_stems_are_made_mixture_consistent(tmp_path, mix_file, tone):
    eng = Engine(LeakyStemSep(), None, tmp_path / "c", tmp_path / "o")
    mix = sum(tone(f) for f in STEM_FREQS.values())
    share = 0.2 * mix / 4  # the missing fifth, shared equally
    outs = {s: run(eng, mix_file, s)[1] for s in ("drums", "bass", "other", "vocals")}
    np.testing.assert_allclose(outs["drums"], 0.8 * tone(100) + share, atol=1e-5)
    np.testing.assert_allclose(sum(outs.values()), mix, atol=1e-5)
    # "sum of kept" and "mix - dropped" agree once the stems are consistent
    _, inst, _ = run(eng, mix_file, "instrumental")
    np.testing.assert_allclose(inst, mix - outs["vocals"], atol=1e-5)


def test_cache_key_includes_separator_settings(tmp_path, mix_file):
    a, b = FakeStemSep(), FakeStemSep()
    a.cache_id, b.cache_id = "fake_shifts1", "fake_shifts2"
    Engine(a, None, tmp_path / "c", tmp_path / "o").run(mix_file, "drums")
    Engine(b, None, tmp_path / "c", tmp_path / "o").run(mix_file, "drums")
    assert (a.calls, b.calls) == (1, 1)  # different settings: no stale reuse


def test_cache_writes_leave_no_temp_files(engine, mix_file):
    run(engine, mix_file, "drums without the kick")
    assert not list(engine.cache.root.rglob("*.tmp"))


def test_cached_job_does_not_decode_the_clip(engine, mix_file, monkeypatch):
    run(engine, mix_file, "vocals")
    calls = []
    orig = A.load
    monkeypatch.setattr(A, "load", lambda p: calls.append(p) or orig(p))
    run(engine, mix_file, "drums and bass")
    assert mix_file not in calls  # (run() itself reads the output back)


def test_unrunnable_prompt_fails_before_any_audio_work(tmp_path, mix_file, monkeypatch):
    eng = Engine(FakeStemSep(), None, tmp_path / "c", tmp_path / "o")
    monkeypatch.setattr(A, "load", lambda p: pytest.fail("decoded audio"))
    with pytest.raises(SeparatorUnavailable, match="Free-text queries"):
        eng.run(mix_file, "the cowbell")
    assert eng.stem_sep.calls == 0


def test_http_rejects_unrunnable_prompt_up_front(tmp_path, mix_file):
    c = TestClient(create_app(Engine(FakeStemSep(), None, tmp_path / "c", tmp_path / "o")))
    p = c.post("/plan", json={"prompt": "the cowbell"}).json()
    assert p["runnable"] is False and "Free-text queries" in p["problem"]
    assert c.post("/plan", json={"prompt": "drums"}).json()["runnable"] is True
    r = c.post("/jobs", json={"source_path": str(mix_file), "prompt": "the cowbell"})
    assert r.status_code == 400 and "stem names" in r.json()["detail"]


def test_effects_apply_to_their_stem_only(engine, mix_file, tone):
    from stemprompt import fx as FX
    _, out, _ = run(engine, mix_file, "drums and telephone vocals")
    want = tone(100) + FX.apply(tone(880), SR, ("telephone",))
    np.testing.assert_allclose(out, want, atol=1e-4)


def test_effects_on_everything_skip_separation(engine, mix_file):
    pytest.importorskip("python_stretch")
    res, out, _ = run(engine, mix_file, "chipmunk")
    assert engine.stem_sep.calls == 0
    assert out.shape == (2, SR)
    assert "chipmunk" in res.plan.summary()


def test_removal_inside_a_stem_happens_before_effects(engine, mix_file, tone):
    from stemprompt import fx as FX
    _, out, _ = run(engine, mix_file, "distorted drums without the kick")
    np.testing.assert_allclose(out, FX.apply(0.5 * tone(100), SR, ("distorted",)), atol=1e-4)


def test_plan_reports_missing_pitch_library(engine, monkeypatch):
    from stemprompt import fx as FX
    monkeypatch.setattr(FX, "missing_dependency", lambda names: "python-stretch")
    plan = engine.plan("chipmunk vocals")
    assert "python-stretch" in engine.problem(plan)


@pytest.mark.parametrize("prompt,factor", [
    ("slowed vocals and drums", 1 / 0.8),  # drums untouched, padded with silence
    ("sped up", 1 / 1.25),                 # shorter than the clip: no silent tail
    ("vocals double time", 0.5),
    ("sped up vocals and drums", 1.0),     # the untouched drums are the longest part
    ("sped up pad", 1 / 1.25),             # a text query on its own
])
def test_tempo_effect_changes_the_length(engine, mix_file, prompt, factor):
    pytest.importorskip("python_stretch")
    res, out, _ = run(engine, mix_file, prompt)
    assert out.shape[1] == res.num_samples == round(SR * factor)
    assert res.plan.length_factor == pytest.approx(factor)


def test_plan_reports_result_length(tmp_path, mix_file):
    c = TestClient(create_app(Engine(FakeStemSep(), None, tmp_path / "c", tmp_path / "o")))
    p = c.post("/plan", json={"prompt": "beat at 120 bpm", "bpm": 60,
                              "source_path": str(mix_file)}).json()
    assert p["length_factor"] == 0.5
    assert p["summary"].endswith("; result 0.5 s, 0.5 s shorter")
    bad = c.post("/plan", json={"prompt": "beat at 120 bpm"})
    assert bad.status_code == 400 and "tempo" in bad.json()["detail"]
