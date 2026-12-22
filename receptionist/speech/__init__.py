"""Speech engines. Each one provides `voice_activity()`, `listener()` and `speaker()` for a call."""

from __future__ import annotations

from ..config import Settings
from .base import Engine


def load_engine(settings: Settings) -> Engine:
    if settings.speech == "sarvam":
        from .sarvam import SarvamEngine

        return SarvamEngine(settings)
    from .local import LocalEngine

    return LocalEngine(settings.models_dir)
