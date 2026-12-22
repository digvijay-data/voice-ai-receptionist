import numpy as np
import pytest

from receptionist.audio import Upsampler, mulaw_decode, mulaw_encode, resample, to_float
from receptionist.nlu import understand
from receptionist.turns import NORMAL_MS, PATIENT_MS, PAUSE_MS, QUICK_MS, Turn, silence_needed

from .conftest import NOW, tone


def test_mulaw_known_values_and_round_trip():
    assert mulaw_encode(np.array([0, 32767, -32768], np.int16)) == b"\xff\x80\x00"
    assert list(mulaw_decode(b"\xff\x80\x00")) == [0, 32124, -32124]
    codes = bytes(c for c in range(256) if c != 0x7F)  # 0x7f is "negative zero"
    assert mulaw_encode(mulaw_decode(codes)) == codes


def test_streaming_upsampler_equals_one_pass():
    pcm = tone(0.5)
    whole, up = Upsampler()(pcm), Upsampler()
    parts = np.concatenate([up(pcm[i : i + 160]) for i in range(0, len(pcm), 160)])
    assert np.allclose(whole, parts, atol=1e-6)
    assert abs(np.sqrt(np.mean(whole**2)) - np.sqrt(np.mean(to_float(pcm) ** 2))) < 0.02


def test_resample_length():
    assert len(resample(np.zeros(22050, np.float32), 22050, 8000)) == 8000


def test_turn_reports_start_pause_and_resume():
    turn = Turn(lag_ms=100)
    voiced = [True] * 20 + [False] * 10 + [True] * 5 + [False] * 10
    events = [e for v in voiced if (e := turn.frame(v, 20))]
    assert events == ["start", "pause", "resume", "pause"]
    assert turn.silence_ms == 100 + 200 >= PAUSE_MS
    assert turn.voice_ms == pytest.approx(45 * 20 - 300, abs=1)


def test_a_repaired_mumble_is_not_certain(brain):
    assert brain.certainty("कैंसिल") == 1.0
    assert brain.certainty("ताहै,") < 1


@pytest.mark.parametrize(("words", "expect", "wait"), [
    ("haan ji", "confirm", QUICK_MS), ("mera naam", "name", PATIENT_MS), ("kal shaam ko", None, PATIENT_MS),
    ("Rahul", "name", NORMAL_MS), ("Rahul Verma", "name", QUICK_MS), ("mujhe daant mein dard hai", None, NORMAL_MS),
    ("", None, PATIENT_MS),
])  # fmt: skip
def test_the_words_decide_how_long_to_wait(clinic, words, expect, wait):
    u = understand(words, clinic, NOW.replace(tzinfo=clinic.tz), expect, "hi")
    assert silence_needed(u, expect) == wait
