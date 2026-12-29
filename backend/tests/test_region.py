"""Processing only a selected part of the clip."""

import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from stemprompt import audio as A
from stemprompt.engine import Engine, resolve_region
from stemprompt.planner import PlanError
from stemprompt.server import create_app
from stemprompt.testing import FakeStemSep

SR = 8000


class PassSep(FakeStemSep):
    """Returns the input as "drums", so the output shows exactly which samples
    were separated. Records the length of every input."""

    def __init__(self):
        super().__init__()
        self.lengths = []

    def separate(self, audio, sr, progress=None):
        self.calls += 1
        self.lengths.append(audio.shape[-1])
        z = np.zeros_like(audio)
        return {"drums": audio.copy(), "bass": z, "other": z, "vocals": z}


@pytest.fixture
def clip(tmp_path):
    """10 s where every sample is different."""
    a = np.random.default_rng(0).uniform(-0.5, 0.5, (2, 10 * SR)).astype(np.float32)
    A.save(tmp_path / "clip.wav", a, SR)
    return tmp_path / "clip.wav", a


@pytest.fixture
def eng(tmp_path):
    return Engine(PassSep(), None, tmp_path / "cache", tmp_path / "out")


def out(res):
    return A.load(res.output_path)[0]


def test_only_the_region_is_separated_and_written(eng, clip):
    path, a = clip
    res = eng.run(path, "drums", start=4.0, end=6.0)
    np.testing.assert_allclose(out(res), a[:, 4 * SR:6 * SR], atol=1e-6)
    assert eng.stem_sep.lengths == [4 * SR]  # 2 s plus 1 s of context on each side
    assert "from-4.00s" in res.output_path.name


def test_context_stops_at_the_clip_edges(eng, clip):
    path, a = clip
    np.testing.assert_allclose(out(eng.run(path, "drums", start=0, end=2)), a[:, :2 * SR], atol=1e-6)
    np.testing.assert_allclose(out(eng.run(path, "drums", start=9.5)), a[:, -SR // 2:], atol=1e-6)
    assert eng.stem_sep.lengths == [3 * SR, 1.5 * SR]


def test_full_mix_region_needs_no_separation(eng, clip):
    path, a = clip
    np.testing.assert_allclose(out(eng.run(path, "everything", start=1, end=3)),
                               a[:, SR:3 * SR], atol=1e-6)
    assert eng.stem_sep.calls == 0


@pytest.mark.parametrize("first", [{}, {"start": 2.0, "end": 8.0}])
def test_region_is_cut_from_cached_stems(eng, clip, first):
    path, a = clip
    eng.prepare(path, **first)
    np.testing.assert_allclose(out(eng.run(path, "drums", start=3, end=5)),
                               a[:, 3 * SR:5 * SR], atol=1e-6)
    eng.prepare(path, start=3, end=5)
    assert eng.stem_sep.calls == 1


def test_region_never_stands_in_for_more_than_it_holds(eng, clip):
    path, a = clip
    eng.prepare(path, start=2, end=5)
    np.testing.assert_allclose(out(eng.run(path, "drums", start=4, end=6)),
                               a[:, 4 * SR:6 * SR], atol=1e-6)  # overlaps, not inside
    np.testing.assert_allclose(out(eng.run(path, "drums")), a, atol=1e-6)
    assert eng.stem_sep.calls == 3


def test_results_of_different_regions_dont_overwrite_each_other(eng, clip):
    names = {eng.run(clip[0], "drums", start=s, end=e).output_path
             for s, e in [(None, None), (1, 3), (1, 4), (2, 4)]}
    assert len(names) == 4


def test_queries_are_cached_per_region(engine, tmp_path):
    a = np.random.default_rng(1).uniform(-0.5, 0.5, (2, 4 * SR)).astype(np.float32)
    A.save(tmp_path / "q.wav", a, SR)
    for s in (0, 2):  # the fake query returns half of what it searches
        res = engine.run(tmp_path / "q.wav", "zither", start=s, end=s + 2)
        np.testing.assert_allclose(out(res), 0.5 * a[:, s * SR:(s + 2) * SR], atol=1e-6)


def test_tempo_effect_scales_the_region(engine, clip):
    pytest.importorskip("python_stretch")
    res = engine.run(clip[0], "drums half speed", start=2, end=4)
    assert res.num_samples == 4 * SR


def test_resolve_region(clip):
    path, _ = clip
    assert resolve_region(path, None, None) is None
    assert resolve_region(path, 0, 10) is None                 # the whole clip
    assert resolve_region(path, -1, 99) is None                # clamped
    assert resolve_region(path, 8, 99) == (8 * SR, 10 * SR)
    for bad in [(10, 12), (3, 3.01), (5, 2), (float("nan"), 2)]:
        with pytest.raises(PlanError):
            resolve_region(path, *bad)


@pytest.mark.parametrize("ext", ["flac", "ogg", "mp3"])
def test_compressed_files_seek_to_the_right_sample(tmp_path, ext):
    sr = 44100
    t = np.arange(4 * sr) / sr
    a = 0.3 * np.sin(2 * np.pi * (200 * t + 150 * t * t))  # a sweep: no two places match
    sf.write(tmp_path / f"a.{ext}", np.stack([a, a], 1), sr)
    whole, _ = A.load(tmp_path / f"a.{ext}")
    part, _ = A.load(tmp_path / f"a.{ext}", 70001, 120007)
    np.testing.assert_allclose(part, whole[:, 70001:120007], atol=2e-3)
    assert A.frames(tmp_path / f"a.{ext}") == whole.shape[1]


def test_http(eng, clip):
    path, a = clip
    c = TestClient(create_app(eng))
    region = {"source_path": str(path), "start": 4, "end": 6}

    def finish(job):
        for _ in range(200):
            job = c.get(f"/jobs/{job['id']}").json()
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.02)

    assert finish(c.post("/prepare", json=region).json())["status"] == "done"
    job = finish(c.post("/jobs", json={**region, "prompt": "drums"}).json())
    assert job["status"] == "done" and (job["start"], job["end"]) == (4, 6)
    np.testing.assert_allclose(A.load(job["result_path"])[0], a[:, 4 * SR:6 * SR], atol=1e-6)
    assert eng.stem_sep.calls == 1

    r = c.post("/jobs", json={"source_path": str(path), "prompt": "drums", "start": 50, "end": 60})
    assert r.status_code == 400 and "past the end" in r.json()["detail"]
    assert c.post("/prepare", json={"source_path": str(path), "start": 50}).status_code == 400
    plan = c.post("/plan", json={**region, "prompt": "drums half speed"}).json()
    assert "result 4.0 s" in plan["summary"]
