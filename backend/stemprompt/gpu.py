"""Device selection, GPU tuning and out-of-memory handling.

Kept free of hard torch imports at module level so the planner/engine/tests
work without torch installed.
"""

from __future__ import annotations

import platform
import shutil
from dataclasses import asdict, dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


# --------------------------------------------------------------------------- device

def torch_or_none():
    try:
        import torch
        return torch
    except ImportError:
        return None


def pick_device(requested: str = "auto") -> str:
    torch = torch_or_none()
    if requested != "auto":
        if requested.startswith("cuda") and (torch is None or not torch.cuda.is_available()):
            raise RuntimeError("--device cuda requested but CUDA is unavailable. "
                               + (cuda_install_hint() or ""))
        return requested
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_rocm() -> bool:
    torch = torch_or_none()
    return bool(torch is not None and getattr(torch.version, "hip", None))


def detect_gpu_vendors() -> set[str]:
    """Best-effort, torch-free: which GPU vendors are physically present."""
    import subprocess
    import sys
    names = ""
    try:
        if sys.platform == "win32":
            names = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        elif sys.platform.startswith("linux"):
            from pathlib import Path
            ids = {p.read_text().strip() for p in Path("/sys/class/drm").glob("card*/device/vendor")}
            names = " ".join({"0x10de": "nvidia", "0x1002": "amd radeon"}.get(i, "") for i in ids)
    except Exception:
        return set()
    low = names.lower()
    return {v for v, keys in {"nvidia": ("nvidia", "geforce", "rtx"),
                              "amd": ("amd", "radeon")}.items()
            if any(k in low for k in keys)}


AMD_DOC = "docs/AMD_ROCM_WINDOWS.md"


def amd_hint() -> str | None:
    """AMD GPU present but torch can't use it -> point at the ROCm guide."""
    torch = torch_or_none()
    if torch is not None and torch.cuda.is_available():
        return None
    if "amd" not in detect_gpu_vendors():
        return None
    return (f"AMD GPU detected but this torch build can't use it, so running on CPU. "
            f"To enable it, see {AMD_DOC}.")


def set_cpu_threads(n: int | None) -> int:
    torch = torch_or_none()
    if torch is None:
        return 0
    if n:
        torch.set_num_threads(n)
    return torch.get_num_threads()


def cuda_install_hint() -> str | None:
    """Detects the most common setup mistake: an NVIDIA GPU is present but the
    installed torch is the CPU-only build (the default `pip install torch` on
    Windows). Returns a fix-it message, or None if everything looks fine."""
    torch = torch_or_none()
    has_nvidia = shutil.which("nvidia-smi") is not None
    if not has_nvidia:
        return amd_hint()
    if torch is not None and torch.cuda.is_available():
        return None
    built = getattr(getattr(torch, "version", None), "cuda", None) if torch else None
    why = ("torch is not installed" if torch is None
           else f"torch {torch.__version__} was built without CUDA" if built is None
           else f"torch was built for CUDA {built} but cannot see the GPU (driver too old?)")
    return (f"NVIDIA GPU detected but {why}. Install the CUDA build:\n"
            "  pip install --force-reinstall torch torchaudio "
            "--index-url https://download.pytorch.org/whl/cu124")


def configure_torch(device: str) -> None:
    """Safe global speed-ups. TF32 roughly doubles matmul/conv throughput on
    RTX 30xx and newer with no audible difference for separation."""
    torch = torch_or_none()
    if torch is None or not device.startswith("cuda"):
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # On ROCm, benchmark mode makes MIOpen run an exhaustive kernel search for
    # every new input shape, which can take minutes. NVIDIA only.
    torch.backends.cudnn.benchmark = not is_rocm()


def device_info(device: str) -> dict:
    torch = torch_or_none()
    info = {"device": device, "torch": getattr(torch, "__version__", None),
            "platform": platform.system()}
    if torch is not None and device.startswith("cuda"):
        idx = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(gpu=props.name, vram_gb=round(props.total_memory / 2**30, 1),
                    backend="rocm" if is_rocm() else "cuda",
                    rocm=getattr(torch.version, "hip", None), cuda=torch.version.cuda)
    elif device == "mps":
        info.update(gpu="Apple Silicon (MPS)", backend="mps")
    else:
        info.update(backend="cpu", cpu_threads=torch.get_num_threads() if torch else None)
    return info


# --------------------------------------------------------------------------- quality

@dataclass(frozen=True)
class Profile:
    """Demucs settings. `segment` (seconds) bounds VRAM use; None = model default."""
    model: str
    shifts: int
    overlap: float
    segment: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # htdemucs: one model. ~3-6 s per 3-min song on a modern NVIDIA GPU.
    "fast": Profile("htdemucs", shifts=1, overlap=0.25),
    # htdemucs_ft: 4 fine-tuned models, one per stem. Noticeably cleaner, ~4x the work.
    "balanced": Profile("htdemucs_ft", shifts=1, overlap=0.25),
    # Random time-shift averaging + more overlap: best quality, ~4x balanced.
    "best": Profile("htdemucs_ft", shifts=2, overlap=0.5),
}


def auto_profile(device: str, vram_gb: float | None, quality: str = "auto") -> Profile:
    if quality != "auto":
        p = PRESETS[quality]
    elif device.startswith("cuda") and (vram_gb or 0) >= 6:
        p = PRESETS["balanced"]
    else:
        p = PRESETS["fast"]  # CPU, MPS, small GPUs
    if device.startswith("cuda") and vram_gb is not None and vram_gb < 4:
        p = Profile(p.model, p.shifts, p.overlap, segment=4.0)
    return p


# --------------------------------------------------------------------------- OOM

def is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return name == "OutOfMemoryError" or "out of memory" in msg or "mps backend out of memory" in msg


def free_memory(device: str) -> None:
    torch = torch_or_none()
    if torch is None:
        return
    import gc
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


@dataclass
class Attempt:
    device: str
    segment: float | None
    label: str


def oom_ladder(device: str, segment: float | None) -> list[Attempt]:
    """What to try, in order, when the GPU runs out of memory. Other GPU-heavy
    plugins in the FL project can eat VRAM, so this matters in practice."""
    steps = [Attempt(device, segment, "")]
    if device != "cpu":
        base = segment or 7.8  # htdemucs training segment length
        steps += [Attempt(device, base / 2, "GPU memory low: smaller chunks"),
                  Attempt(device, base / 4, "GPU memory low: smallest chunks"),
                  Attempt("cpu", segment, "GPU out of memory: using CPU (slow)")]
    return steps


def run_with_oom_fallback(fn: Callable[[Attempt], T], device: str, segment: float | None,
                          on_fallback: Callable[[str], None] | None = None) -> T:
    ladder = oom_ladder(device, segment)
    for i, attempt in enumerate(ladder):
        try:
            if attempt.label and on_fallback:
                on_fallback(attempt.label)
            return fn(attempt)
        except Exception as e:
            if not is_oom(e) or i == len(ladder) - 1:
                raise
            free_memory(attempt.device)
    raise AssertionError("unreachable")
