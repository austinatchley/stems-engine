"""GPU acceptance check for StemPrompt. Needs no model download or network.

Checks, in order, each one a known failure point on AMD/ROCm and DirectML:
  1. torch sees a GPU (and which backend: CUDA or ROCm/HIP)
  2. basic GPU math (matmul, conv1d)
  3. complex STFT/iSTFT round trip (Demucs' spectral branch needs this)
  4. multi-head attention (Demucs' transformer)
  5. the real StemPrompt Demucs code path on a randomly-initialised HTDemucs,
     on GPU and CPU, with timings

Usage:  python scripts/check_gpu.py            (from the backend/ folder)
Exit code 0 = GPU path works; 1 = something failed (details printed).
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

results: list[tuple[str, bool, str]] = []


def step(name):
    def wrap(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
            print(f"[ OK ] {name} {detail}")
        except Exception as e:  # report and keep going
            results.append((name, False, f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
        return fn
    return wrap


import torch  # noqa: E402

hip = getattr(torch.version, "hip", None)
print(f"torch {torch.__version__} | CUDA build: {torch.version.cuda} | HIP/ROCm build: {hip}")
print(f"python {sys.version.split()[0]} | platform {sys.platform}")

dev = "cuda"


@step("1. GPU visible to torch")
def _():
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False. Wrong torch build, "
                           "or the driver/runtime cannot see the GPU.")
    p = torch.cuda.get_device_properties(0)
    arch = getattr(p, "gcnArchName", "")
    return f"-> {p.name} {arch} {p.total_memory / 2**30:.1f} GB ({'ROCm' if hip else 'CUDA'})"


gpu_ok = results[-1][1]


@step("2. matmul + conv1d")
def _():
    if not gpu_ok:
        raise RuntimeError("skipped: no GPU")
    a = torch.randn(1024, 1024, device=dev)
    ref = (a.cpu() @ a.cpu())
    err = ((a @ a).cpu() - ref).abs().max().item()
    x = torch.randn(1, 2, 44100, device=dev)
    conv = torch.nn.Conv1d(2, 48, 8, 4).to(dev)
    conv(x)
    torch.cuda.synchronize()
    return f"(max matmul diff vs CPU {err:.2e})"


@step("3. complex STFT / iSTFT round trip")
def _():
    if not gpu_ok:
        raise RuntimeError("skipped: no GPU")
    x = torch.randn(2, 44100 * 2, device=dev)
    win = torch.hann_window(4096, device=dev)
    z = torch.stft(x, 4096, 1024, window=win, return_complex=True)
    y = torch.istft(z, 4096, 1024, window=win, length=x.shape[-1])
    err = (x - y).abs().max().item()
    if err > 1e-3:
        raise RuntimeError(f"round-trip error {err}")
    return f"(round-trip error {err:.2e})"


@step("4. multi-head attention")
def _():
    if not gpu_ok:
        raise RuntimeError("skipped: no GPU")
    mha = torch.nn.MultiheadAttention(384, 8, batch_first=True).to(dev).eval()
    q = torch.randn(1, 700, 384, device=dev)
    with torch.inference_mode():
        mha(q, q, q)
    torch.cuda.synchronize()


def _demucs_time(device: str) -> float:
    import numpy as np
    from demucs.htdemucs import HTDemucs
    from stemprompt.separators.demucs_sep import DemucsSeparator

    torch.manual_seed(0)
    # Full-size architecture (same compute as the real htdemucs), random weights.
    model = HTDemucs(sources=["drums", "bass", "other", "vocals"])
    sep = DemucsSeparator("random-htdemucs", device=device, _model=model)
    sr = 44100
    audio = (0.1 * np.random.default_rng(0).standard_normal((2, sr * 30))).astype(np.float32)
    sep.separate(audio[:, : sr * 3], sr)  # warm-up
    t = time.perf_counter()
    stems = sep.separate(audio, sr)
    dt = time.perf_counter() - t
    for s in stems.values():
        assert s.shape == audio.shape and np.isfinite(s).all(), "bad output"
    return dt


timings = {}


@step("5a. StemPrompt Demucs path on GPU (30 s stereo clip)")
def _():
    if not gpu_ok:
        raise RuntimeError("skipped: no GPU")
    timings["gpu"] = _demucs_time("cuda")
    return f"-> {timings['gpu']:.2f}s"


@step("5b. same on CPU, for comparison")
def _():
    timings["cpu"] = _demucs_time("cpu")
    return f"-> {timings['cpu']:.2f}s"


print("\n==== summary ====")
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
if "gpu" in timings and "cpu" in timings:
    print(f"GPU speed-up: {timings['cpu'] / timings['gpu']:.1f}x  "
          f"(3-min song with htdemucs ~ {timings['gpu'] * 6:.0f}s GPU vs {timings['cpu'] * 6:.0f}s CPU; "
          f"htdemucs_ft is ~4x that)")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
