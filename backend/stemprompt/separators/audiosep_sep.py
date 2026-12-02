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
from .demucs_sep import pick_device

MODEL_SR = 32000


class AudioSepSeparator:
    def __init__(self, root: str, device: str = "auto",
                 config: str = "config/audiosep_base.yaml",
                 checkpoint: str = "checkpoint/audiosep_base_4M_steps.ckpt",
                 chunked: bool = True):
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
        self.device = pick_device(device)
        self.chunked = chunked
        self._model = build_audiosep(config_yaml=str(root_p / config),
                                     checkpoint_path=str(root_p / checkpoint),
                                     device=self.device)

    def separate(self, audio: np.ndarray, sr: int, query: str,
                 progress: ProgressFn | None = None) -> np.ndarray:
        import torch

        n = audio.shape[-1]
        x = A.resample(audio, sr, MODEL_SR)
        with torch.no_grad():
            cond = self._model.query_encoder.get_query_embed(
                modality="text", text=[query], device=self.device)
            chans = []
            for c in range(x.shape[0]):
                inp = {"mixture": torch.from_numpy(x[c])[None, None, :].to(self.device),
                       "condition": cond}
                if self.chunked:
                    y = self._model.ss_model.chunk_inference(inp)
                    y = np.asarray(y).squeeze()
                else:
                    y = self._model.ss_model(inp)["waveform"].squeeze().cpu().numpy()
                chans.append(y.astype(np.float32))
                if progress:
                    progress((c + 1) / x.shape[0])
        out = A.fit_length(np.stack(chans), x.shape[-1])
        return A.fit_length(A.resample(out, MODEL_SR, sr), n)
