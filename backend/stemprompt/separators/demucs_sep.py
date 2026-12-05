"""Demucs adapter (fixed stems). Uses the low-level API present in demucs 4.0.x.

GPU notes:
- The model is moved to the device once at load and stays resident, so jobs
  pay no transfer/initialisation cost (see `warmup`).
- `segment` bounds VRAM. On OOM we retry with smaller segments, then CPU
  (gpu.run_with_oom_fallback) instead of failing the job.
- Resampling and normalisation happen on the device too, so the only
  host<->device copies are one upload of the mix and one download of the stems.
"""

from __future__ import annotations

import inspect
import math
import time

import numpy as np

from .. import gpu
from .base import ProgressFn, SeparatorUnavailable

def _supports_callback() -> bool:
    try:
        from demucs.apply import apply_model
        return "callback" in inspect.signature(apply_model).parameters
    except Exception:
        return False


_SUPPORTS_CALLBACK = _supports_callback()

# Back-compat re-export (older imports used demucs_sep.pick_device).
pick_device = gpu.pick_device


class DemucsSeparator:
    def __init__(self, model: str = "htdemucs", device: str = "auto",
                 shifts: int = 1, overlap: float = 0.25, segment: float | None = None,
                 _model=None):
        try:
            import torch  # noqa: F401
            from demucs.pretrained import get_model
        except ImportError as e:  # pragma: no cover - depends on install
            raise SeparatorUnavailable(
                "Demucs is not installed. Run: pip install -e '.[demucs]'") from e
        self.name = f"demucs:{model}"
        self.device = gpu.pick_device(device)
        gpu.configure_torch(self.device)
        self.shifts, self.overlap, self.segment = shifts, overlap, segment
        self._model = _model if _model is not None else get_model(model)
        self._model.eval()
        self._model.to(self.device)
        self.stems: tuple[str, ...] = tuple(self._model.sources)
        self.on_fallback = None  # set by Engine to surface "using CPU" in the plugin

    @property
    def cache_id(self) -> str:
        """Stem-cache key: settings that change the output, not just the model.
        (The OOM ladder's smaller segments change it only marginally.)"""
        return f"{self.name}_shifts{self.shifts}_overlap{self.overlap}"

    @classmethod
    def from_profile(cls, profile: gpu.Profile, device: str) -> "DemucsSeparator":
        return cls(profile.model, device, shifts=profile.shifts,
                   overlap=profile.overlap, segment=profile.segment)

    def warmup(self, seconds: float = 3.0) -> float:
        """Run once on silence so CUDA kernels/cuDNN autotuning happen at server
        start instead of during the user's first job. Returns elapsed seconds."""
        t = time.perf_counter()
        sr = self._model.samplerate
        self.separate(np.zeros((2, int(seconds * sr)), np.float32), sr)
        return time.perf_counter() - t

    def separate(self, audio: np.ndarray, sr: int,
                 progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        def attempt(a: gpu.Attempt):
            return self._separate_on(audio, sr, a.device, a.segment, progress)

        return gpu.run_with_oom_fallback(attempt, self.device, self.segment,
                                         on_fallback=self.on_fallback)

    def _chunk_progress(self, length: int, segment: float | None, progress: ProgressFn):
        """Real progress from Demucs' per-chunk callback (demucs >= 4.1).
        Matters most on CPU, where a song takes about a minute."""
        subs = list(getattr(self._model, "models", [self._model]))
        seg_s = float(segment or getattr(subs[0], "segment", 7.8))
        stride = max(1, int((1 - self.overlap) * seg_s * self._model.samplerate))
        total = max(1, len(subs) * self.shifts * math.ceil(length / stride))
        done = [0]

        def cb(d: dict) -> None:
            if d.get("state") == "end":
                done[0] += 1
                progress(0.05 + 0.85 * min(1.0, done[0] / total))
        return cb

    def _separate_on(self, audio: np.ndarray, sr: int, device: str,
                     segment: float | None, progress: ProgressFn | None):
        import torch
        import julius
        from demucs.apply import apply_model

        model = self._model
        n, ch = audio.shape[-1], audio.shape[0]
        msr, mch = model.samplerate, model.audio_channels

        with torch.inference_mode():
            wav = torch.from_numpy(np.ascontiguousarray(audio)).to(device, non_blocking=True)
            if sr != msr:
                wav = julius.resample_frac(wav, sr, msr)
            if wav.shape[0] != mch:
                wav = wav.mean(0, keepdim=True) if mch == 1 else wav[:1].expand(mch, -1) \
                    if wav.shape[0] == 1 else wav[:mch]
            # Same normalisation as demucs/separate.py
            ref = wav.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            wav = (wav - mean) / std
            if progress:
                progress(0.05)

            kwargs = dict(device=device, shifts=self.shifts, split=True,
                          overlap=self.overlap, progress=False)
            if segment:
                kwargs["segment"] = segment
            if progress and _SUPPORTS_CALLBACK:
                kwargs["callback"] = self._chunk_progress(wav.shape[-1], segment, progress)
            out = apply_model(model, wav[None], **kwargs)[0]  # (stems, mch, t)
            out = out.to(device) * std + mean
            if progress:
                progress(0.9)

            if sr != msr:
                out = julius.resample_frac(out, msr, sr)
            # back to the source channel count
            if out.shape[1] != ch:
                out = out.mean(1, keepdim=True) if ch == 1 else out[:, :1].expand(-1, ch, -1)
            # exact source length (sample-aligned with the clip in FL)
            if out.shape[-1] >= n:
                out = out[..., :n]
            else:
                out = torch.nn.functional.pad(out, (0, n - out.shape[-1]))
            stems_np = out.float().cpu().numpy()

        if device != self.device:  # an OOM fallback moved it; move it back for next time
            model.to(self.device)
        if progress:
            progress(1.0)
        return {s: np.ascontiguousarray(stems_np[i]) for i, s in enumerate(model.sources)}
