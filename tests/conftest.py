"""A speech engine without speech: the test decides what was "heard", and every sentence is spoken as a quiet tone."""

import asyncio
from datetime import datetime, timedelta

import numpy as np
import pytest

from receptionist.audio import RATE
from receptionist.brain import RulesBrain
from receptionist.config import load_clinic
from receptionist.speech.base import EnergyVoiceActivity
from receptionist.store import Store

NOW = datetime(2026, 12, 22, 10, 0)
PHONE = "9811100001"


class ScriptedEngine:
    """`hears` holds what is understood at each pause of the caller, in order."""

    name = "scripted"

    def __init__(self, hears=(), seconds_per_sentence: float = 0.3):
        self.hears, self.seconds, self.spoken = list(hears), seconds_per_sentence, []

    def voice_activity(self):
        return EnergyVoiceActivity()

    def listener(self):
        return ScriptedListener(self)

    def speaker(self):
        return ScriptedSpeaker(self)


class ScriptedListener:
    def __init__(self, engine):
        self.engine = engine

    def begin(self):
        pass

    def feed(self, pcm):
        pass

    async def result(self, certainty=None, lang=None):
        text = self.engine.hears.pop(0) if self.engine.hears else ""
        if isinstance(text, Exception):
            raise text
        return text

    async def close(self):
        pass


class ScriptedSpeaker:
    def __init__(self, engine):
        self.engine = engine

    async def speak(self, text, lang):
        self.engine.spoken.append((lang, text))
        await asyncio.sleep(0)
        yield tone(self.engine.seconds, 0.05)

    async def close(self):
        pass


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return (np.sin(2 * np.pi * 220 * t) * level * 32767).astype(np.int16)


@pytest.fixture
def clinic():
    return load_clinic()


@pytest.fixture
def store(clinic):
    return Store("sqlite://", clinic)


@pytest.fixture
def clock(clinic):
    class Clock:
        now = NOW.replace(tzinfo=clinic.tz)

        def __call__(self):
            return self.now

        def forward(self, **kw):
            self.now += timedelta(**kw)

    return Clock()


@pytest.fixture
def brain(clinic, store, clock):
    b = RulesBrain(clinic, store, "call-1", PHONE, clock)
    b.greeting()
    return b
