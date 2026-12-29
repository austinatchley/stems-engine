"""DeFormer adapter: 12 fixed stems (https://github.com/facebookresearch/DeFormer).

LICENSE: DeFormer's code and weights are CC-BY-NC 4.0 (non-commercial). They
are not part of this repo or its default install; the user installs the
package, and the weights download on first use. See docs/DESIGN.md §4.3.

Three things differ from Demucs:

- There is no "other" stem. The planner maps "other" to the nine stems that
  aren't drums, bass or vocals (planner.STEM_GROUPS).
- Cost. It is far heavier than Demucs: the paper reports 4.6x real time on an
  H100, and a CPU needs minutes per 4 s window. Use a GPU.
- Memory. The released model pushes all 12 stems through the decoder as one
  batch, which needs more than 15 GB even for the smallest checkpoint.
  `limit_memory` runs the same layers in slices, with the same result.
"""

from __future__ import annotations

import contextlib
import math
import warnings

import numpy as np

from .. import gpu
from ..planner import DEFORMER_12
from .base import ProgressFn, SeparatorUnavailable

# Pinned so an upstream re-upload can't change results under the same cache key.
WEIGHTS_REVISION = "5e8783ca563f997dc697bc10c0241a1e42d63ee7"
WEIGHTS_URL = "https://huggingface.co/facebook/DeFormer/resolve/{rev}/{name}.pt"
MODELS = ("deformer_s", "deformer_m", "deformer_paper", "deformer_paper_adv")
PRECISIONS = ("auto", "bf16", "fp16", "fp32")
INSTALL_HINT = ("pip install --no-deps "
                "git+https://github.com/facebookresearch/DeFormer@"
                "479901744958475bca09d0c1e52ae088752fb056")


def is_deformer(model: str | None) -> bool:
    return bool(model) and model.startswith("deformer")


def _in_slices(fn, x, size: int):
    """fn over x in slices of `size` along dim 0, into one preallocated output."""
    if x.shape[0] <= size:
        return fn(x)
    out = None
    for i in range(0, x.shape[0], size):
        y = fn(x[i:i + size])
        if out is None:
            out = y.new_empty((x.shape[0], *y.shape[1:]))
        out[i:i + size] = y
    return out


def limit_memory(model, max_tokens: int = 1 << 16) -> None:
    """Make the big layers of a DeFormer work on at most ~`max_tokens` tokens at
    a time. Attention treats dim 0 as a batch and the MLPs are per-token, so
    slicing changes the memory peak, not the result."""
    from deformer.model.blocks import JointFusionLayer
    from deformer.model.layers import ResidualAttention, ResidualMLP

    def slice_attention(m):
        full = m.forward
        m.forward = lambda x: _in_slices(full, x, max(1, max_tokens // x.shape[1]))

    def slice_mlp(m):
        full = m.forward
        m.forward = lambda x: _in_slices(
            full, x.reshape(-1, x.shape[-1]), max_tokens).view(x.shape)

    def slice_fusion(m):  # one stem at a time: this layer doubles its input
        full = m._fuse

        def fuse(x, skip):
            out = None
            for i in range(x.shape[0]):
                y = full(x[i:i + 1], skip[i:i + 1])
                if out is None:
                    out = y.new_empty((x.shape[0], *y.shape[1:]))
                out[i:i + 1] = y
            return out
        m._fuse = fuse

    for m in model.modules():
        if isinstance(m, ResidualAttention):
            slice_attention(m)
        elif isinstance(m, ResidualMLP):
            slice_mlp(m)
        elif isinstance(m, JointFusionLayer):
            slice_fusion(m)


class DeFormerSeparator:
    def __init__(self, model: str = "deformer_s", device: str = "auto",
                 overlap: float = 0.5, precision: str = "auto", _model=None):
        try:
            from deformer import load_model
        except ImportError as e:
            raise SeparatorUnavailable(
                f"DeFormer is not installed (non-commercial license). Run: {INSTALL_HINT}") from e
        if _model is None and model not in MODELS:
            raise ValueError(f"Unknown DeFormer model '{model}'. Use one of: {', '.join(MODELS)}")
        self.name = f"deformer:{model}"
        self.device = gpu.pick_device(device)
        gpu.configure_torch(self.device)
        self.overlap = overlap
        self._model = _model if _model is not None else load_model(
            WEIGHTS_URL.format(rev=WEIGHTS_REVISION, name=model))
        self._model.eval().to(self.device)
        self.stems: tuple[str, ...] = tuple(self._model.cfg.sources)
        if self.stems != DEFORMER_12:
            raise ValueError(f"Unexpected DeFormer stems: {self.stems}")
        limit_memory(self._model)

        # Upstream always uses bf16 on a GPU. NVIDIA (RTX 30xx+) has it in
        # hardware; RDNA2 cards don't, so ROCm defaults to fp32. They do have
        # fast fp16, which also halves the temporary memory, but it can
        # overflow, so it is opt-in.
        if precision == "auto":
            precision = "fp32" if gpu.is_rocm() or self.device == "cpu" else "bf16"
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not '{precision}'")
        self.precision = precision
        import torch
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]
        self._model._body_autocast = lambda x: (
            torch.autocast(x.device.type, dtype=dtype) if dtype else contextlib.nullcontext())

    @property
    def cache_id(self) -> str:
        # fp16 is the one precision that could change the result audibly.
        fp16 = "_fp16" if self.precision == "fp16" else ""
        return f"{self.name}_overlap{self.overlap}{fp16}"

    def warmup(self) -> float:
        import time
        t = time.perf_counter()
        cfg = self._model.cfg
        self.separate(np.zeros((2, cfg.segment_samples), np.float32), cfg.sample_rate)
        return time.perf_counter() - t

    def separate(self, audio: np.ndarray, sr: int,
                 progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        # No fallback ladder like Demucs has: the window length is baked into the
        # network, and a CPU takes minutes per 4 s window, so falling back to it
        # would look like a hang.
        try:
            return self._separate(audio, sr, progress)
        except Exception as e:
            if not gpu.is_oom(e):
                raise
        gpu.free_memory(self.device)
        raise SeparatorUnavailable(
            "The GPU ran out of memory running DeFormer. Close other GPU-heavy plugins, "
            "or start the server with a Demucs model (--model htdemucs_ft).")

    def _separate(self, audio: np.ndarray, sr: int, progress: ProgressFn | None):
        import torch
        from deformer import Separator

        ch = audio.shape[0]
        wav = torch.from_numpy(np.ascontiguousarray(audio))
        wav = wav[:1].expand(2, -1) if ch == 1 else wav[:2]
        sep = Separator(self._model, overlap=self.overlap, batch_size=1)

        # One forward pass per window: count them for progress. Cancelling
        # raises from `progress`, which stops the song within one window.
        cfg = self._model.cfg
        n = math.ceil(wav.shape[-1] * cfg.sample_rate / sr)
        hop = max(1, round(cfg.segment_samples * (1 - self.overlap)))
        total = 1 + max(0, math.ceil((n - cfg.segment_samples) / hop))
        done = 0

        def count(*_):
            nonlocal done
            done += 1
            if progress:
                progress(min(0.95, 0.95 * done / total))

        hook = self._model.register_forward_hook(count)
        try:
            with torch.inference_mode(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = sep.separate(wav, sr)
        finally:
            hook.remove()
        result = {}
        for s in self.stems:
            a = out.pop(s)
            if ch == 1:
                a = a.mean(0, keepdim=True)
            elif ch > 2:  # surround isn't supported by the model; keep the shape
                a = torch.nn.functional.pad(a, (0, 0, 0, ch - 2))
            result[s] = np.ascontiguousarray(a.numpy())
        if not all(np.isfinite(a).all() for a in result.values()):  # don't cache it
            raise SeparatorUnavailable(
                f"DeFormer produced invalid audio in {self.precision}. "
                "Start the server with --precision fp32.")
        if progress:
            progress(1.0)
        return result
