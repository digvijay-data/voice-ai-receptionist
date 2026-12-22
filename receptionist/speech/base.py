"""What a speech engine must offer. All audio crossing these interfaces is 8 kHz int16, as on the phone."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Protocol

import numpy as np

from ..audio import to_float


class VoiceActivity(Protocol):
    lag_ms: int  # how long after the voice really stops the detector says so

    def __call__(self, pcm: np.ndarray) -> bool: ...


class Listener(Protocol):
    """Speech to text for one caller."""

    def begin(self) -> None: ...
    def feed(self, pcm: np.ndarray) -> None: ...
    async def result(self, certainty: Callable[[str], float], lang: str) -> str:
        """Transcript of everything fed since begin(). May be called again after more audio.

        `certainty` tells an engine with a fast and an accurate model whether the fast draft is good enough (1.0).
        `lang` is the language of the call so far.
        """
        ...

    async def close(self) -> None: ...


class Speaker(Protocol):
    def speak(self, text: str, lang: str) -> AsyncIterator[np.ndarray]: ...
    async def close(self) -> None: ...


class Engine(Protocol):
    name: str

    def voice_activity(self) -> VoiceActivity: ...
    def listener(self) -> Listener: ...
    def speaker(self) -> Speaker: ...


class EnergyVoiceActivity:
    """Level-based detector that follows the background noise. Used in tests and when no VAD model is present."""

    lag_ms = 100

    def __init__(self, ratio: float = 3.5):
        self.noise, self.ratio, self.hang = 0.004, ratio, 0.0

    def __call__(self, pcm: np.ndarray) -> bool:
        level = float(np.sqrt(np.mean(to_float(pcm) ** 2)))
        loud = level > max(self.noise * self.ratio, 0.012)
        if loud:
            self.hang = self.lag_ms
        else:
            self.noise += 0.05 * (level - self.noise)
            self.hang -= len(pcm) / 8
        return self.hang > 0
