"""Separator interfaces. Engines are swappable; the engine only sees these protocols."""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

ProgressFn = Callable[[float], None]  # 0..1 within the current stage


class StemSeparator(Protocol):
    """Fixed-vocabulary separator (Demucs). Must return stems that sum ~= input."""

    name: str
    stems: tuple[str, ...]

    def separate(self, audio: np.ndarray, sr: int,
                 progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        """audio (ch, n) at sr -> {stem: (ch, n) at sr}."""
        ...


class QuerySeparator(Protocol):
    """Free-text separator (AudioSep, SAM Audio, ...)."""

    name: str

    def separate(self, audio: np.ndarray, sr: int, query: str,
                 progress: ProgressFn | None = None) -> np.ndarray:
        """audio (ch, n) at sr -> estimate of `query` as (ch, n) at sr."""
        ...


class SeparatorUnavailable(RuntimeError):
    pass
