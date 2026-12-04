import numpy as np
import pytest

from stemprompt import gpu


class FakeOOM(RuntimeError):
    pass


FakeOOM.__name__ = "OutOfMemoryError"


def test_is_oom():
    assert gpu.is_oom(FakeOOM("boom"))
    assert gpu.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not gpu.is_oom(ValueError("bad shape"))


def test_profiles():
    assert gpu.auto_profile("cuda", 12.0).model == "htdemucs_ft"
    assert gpu.auto_profile("cuda", 4.0).model == "htdemucs"
    assert gpu.auto_profile("cuda", 3.0).segment == 4.0      # tiny GPU: smaller chunks
    assert gpu.auto_profile("cpu", None).model == "htdemucs"
    assert gpu.auto_profile("mps", None).model == "htdemucs"
    assert gpu.auto_profile("cpu", None, "best").shifts == 2


def test_oom_ladder_shrinks_then_cpu():
    seen, labels = [], []

    def fn(a):
        seen.append((a.device, a.segment))
        if a.device != "cpu":
            raise FakeOOM("CUDA out of memory")
        return "ok"

    assert gpu.run_with_oom_fallback(fn, "cuda", None, labels.append) == "ok"
    assert seen == [("cuda", None), ("cuda", 3.9), ("cuda", 1.95), ("cpu", None)]
    assert labels[-1].startswith("GPU out of memory")


def test_non_oom_errors_propagate():
    def fn(a):
        raise ValueError("real bug")
    with pytest.raises(ValueError):
        gpu.run_with_oom_fallback(fn, "cuda", None)


def test_cpu_has_no_retries():
    calls = []

    def fn(a):
        calls.append(a)
        raise FakeOOM("out of memory")
    with pytest.raises(FakeOOM):
        gpu.run_with_oom_fallback(fn, "cpu", None)
    assert len(calls) == 1


def test_device_info_cpu_has_backend():
    info = gpu.device_info("cpu")
    assert info["backend"] == "cpu"


def test_amd_hint_only_when_amd_present(monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu_vendors", lambda: {"amd"})
    torch = gpu.torch_or_none()
    if torch is not None and torch.cuda.is_available():
        pytest.skip("GPU usable here")
    assert "AMD_ROCM_WINDOWS" in gpu.amd_hint()
    monkeypatch.setattr(gpu, "detect_gpu_vendors", lambda: set())
    assert gpu.amd_hint() is None
