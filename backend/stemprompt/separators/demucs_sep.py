"""Demucs adapter (fixed stems). Uses the low-level API present in demucs 4.0.x."""

from __future__ import annotations

import numpy as np

from .. import audio as A
from .base import ProgressFn, SeparatorUnavailable


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DemucsSeparator:
    def __init__(self, model: str = "htdemucs", device: str = "auto",
                 shifts: int = 1, overlap: float = 0.25, segment: float | None = None):
        try:
            import torch  # noqa: F401
            from demucs.pretrained import get_model
        except ImportError as e:  # pragma: no cover - depends on install
            raise SeparatorUnavailable(
                "Demucs is not installed. Run: pip install -e '.[demucs]'") from e
        self.name = f"demucs:{model}"
        self.device = pick_device(device)
        self.shifts, self.overlap, self.segment = shifts, overlap, segment
        self._model = get_model(model)
        self._model.eval()
        self.stems: tuple[str, ...] = tuple(self._model.sources)

    def separate(self, audio: np.ndarray, sr: int,
                 progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        import torch
        from demucs.apply import apply_model

        model = self._model
        n, ch = audio.shape[-1], audio.shape[0]
        x = A.match_channels(A.resample(audio, sr, model.samplerate), model.audio_channels)
        wav = torch.from_numpy(x)
        # Same normalisation as demucs/separate.py
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        wav = (wav - mean) / std
        if progress:
            progress(0.05)
        kwargs = dict(device=self.device, shifts=self.shifts, split=True,
                      overlap=self.overlap, progress=False)
        if self.segment:
            kwargs["segment"] = self.segment
        with torch.no_grad():
            out = apply_model(model, wav[None], **kwargs)[0]
        out = (out * std + mean).cpu().numpy()
        if progress:
            progress(0.95)

        result = {}
        for i, stem in enumerate(model.sources):
            s = A.resample(out[i].astype(np.float32), model.samplerate, sr)
            result[stem] = A.fit_length(A.match_channels(s, ch), n)
        if progress:
            progress(1.0)
        return result
