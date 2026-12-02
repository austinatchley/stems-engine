"""AudioSep adapter (free-text queries).

AudioSep (https://github.com/Audio-AGI/AudioSep) is not pip-installable. Clone
it, download its checkpoint, and point --audiosep-root at the clone. This
adapter mirrors the repo's `pipeline.separate_audio` but works on in-memory
arrays and processes each channel separately so stereo is preserved.

NOTE: written against the repo layout as of its 2023/2024 releases and not yet
exercised end-to-end here. If the upstream API changed, this file is the only
place that needs updating. Swap in SAM Audio by adding a sibling adapter with
the same `separate(audio, sr, query)` method.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .. import audio as A
from .base import ProgressFn, SeparatorUnavailable
from .. import gpu

MODEL_SR = 32000


class AudioSepSeparator:
    def __init__(self, root: str, device: str = "auto",
                 config: str = "config/audiosep_base.yaml",
                 checkpoint: str = "checkpoint/audiosep_base_4M_steps.ckpt",
                 chunked: bool | None = None):
        root_p = Path(root).expanduser().resolve()
        if not (root_p / "pipeline.py").exists():
            raise SeparatorUnavailable(f"AudioSep repo not found at {root_p}")
        sys.path.insert(0, str(root_p))
        try:
            import torch  # noqa: F401
            from pipeline import build_audiosep  # type: ignore
        except ImportError as e:
            raise SeparatorUnavailable(f"Could not import AudioSep: {e}") from e
        self.name = "audiosep"
        self.device = gpu.pick_device(device)
        gpu.configure_torch(self.device)
        # Unchunked is fastest but VRAM grows with clip length; chunk on CPU/MPS
        # by default and fall back to chunking on a GPU OOM.
        self.chunked = chunked if chunked is not None else not self.device.startswith("cuda")
        self.on_fallback = None
        self._model_device = self.device
        self._model = build_audiosep(config_yaml=str(root_p / config),
                                     checkpoint_path=str(root_p / checkpoint),
                                     device=self.device)

    def separate(self, audio: np.ndarray, sr: int, query: str,
                 progress: ProgressFn | None = None) -> np.ndarray:
        n = audio.shape[-1]
        x = A.resample(audio, sr, MODEL_SR)

        def attempt(a: gpu.Attempt):
            # Ladder: full clip on GPU -> chunked on GPU (x2) -> CPU.
            chunked = self.chunked or a.segment is not None or a.device == "cpu"
            return self._run(x, query, a.device, chunked, progress)

        out = gpu.run_with_oom_fallback(attempt, self.device,
                                        None if not self.chunked else 10.0,
                                        on_fallback=self.on_fallback)
        if self._model_device != self.device:
            self._model.to(self.device)
            self._model_device = self.device
        out = A.fit_length(out, x.shape[-1])
        return A.fit_length(A.resample(out, MODEL_SR, sr), n)

    def _run(self, x: np.ndarray, query: str, device: str, chunked: bool,
             progress: ProgressFn | None) -> np.ndarray:
        import torch

        if self._model_device != device:
            self._model.to(device)
            self._model_device = device
        with torch.inference_mode():
            cond = self._model.query_encoder.get_query_embed(
                modality="text", text=[query], device=device)
            if not chunked:
                # Both channels in one batched forward pass.
                mix = torch.from_numpy(np.ascontiguousarray(x))[:, None, :].to(device)
                inp = {"mixture": mix, "condition": cond.expand(mix.shape[0], -1)}
                y = self._model.ss_model(inp)["waveform"][:, 0].float().cpu().numpy()
                if progress:
                    progress(1.0)
                return y.astype(np.float32)
            chans = []
            for c in range(x.shape[0]):
                inp = {"mixture": torch.from_numpy(x[c])[None, None, :].to(device),
                       "condition": cond}
                y = np.asarray(self._model.ss_model.chunk_inference(inp)).squeeze()
                chans.append(A.fit_length(y.astype(np.float32)[None], x.shape[-1])[0])
                if progress:
                    progress((c + 1) / x.shape[0])
            return np.stack(chans)
