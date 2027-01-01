"""Services we talk to, replaced by small local servers that follow their documented protocols."""

import base64
import json
from datetime import timedelta
from urllib.parse import parse_qs

import httpx
import numpy as np
import pytest
import websockets

from receptionist.config import Settings
from receptionist.messages import MAX_ATTEMPTS, deliver, queue_reminders
from receptionist.speech.sarvam import SarvamEngine, SpeechError
from receptionist.store import Appointment, Call, Callback, Message

from .conftest import NOW, tone


@pytest.fixture
async def sarvam():
    """A stand-in for wss://api.sarvam.ai, written from its public API reference."""
    log = []

    async def handler(ws):
        log.append(("open", ws.request.path, ws.request.headers["Api-Subscription-Key"]))
        async for text in ws:
            m = json.loads(text)
            log.append(m)
            if "speech-to-text" in ws.request.path:
                if m.get("type") == "flush":
                    size = sum(len(base64.b64decode(x["audio"]["data"])) for x in log if isinstance(x, dict) and "audio" in x)
                    await ws.send(json.dumps({"type": "data", "data": {"transcript": f"{size // 2} samples"}}))
            elif m["type"] == "flush":
                said = [x["data"]["text"] for x in log if isinstance(x, dict) and x.get("type") == "text"][-1]
                if said == "bad":
                    await ws.send(json.dumps({"type": "error", "data": {"message": "no", "code": 400}}))
                    continue
                audio = tone(0.1).tobytes()
                for part in (audio[:501], audio[501:]):  # packets may split a sample in half
                    await ws.send(json.dumps({"type": "audio", "data": {"audio": base64.b64encode(part).decode()}}))
                await ws.send(json.dumps({"type": "event", "data": {"event_type": "final"}}))

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield SarvamEngine(Settings(sarvam_api_key="k"), host=f"ws://127.0.0.1:{port}"), log


async def test_sarvam_listening(sarvam):
    engine, log = sarvam
    listener = engine.listener()
    listener.begin()
    for _ in range(25):
        listener.feed(tone(0.02))
    assert await listener.result() == "4000 samples"
    assert log[0][2] == "k" and "mode=codemix" in log[0][1]
    await listener.close()


async def test_sarvam_speaking(sarvam):
    engine, log = sarvam
    speaker = engine.speaker()
    for lang in ("hi", "hi", "en"):
        pcm = np.concatenate([p async for p in speaker.speak("नमस्ते", lang)])
        assert np.array_equal(pcm, tone(0.1))
    configs = [m["data"]["language_code"] for m in log if isinstance(m, dict) and m.get("type") == "config"]
    assert configs == ["hi-IN", "en-IN"]
    with pytest.raises(SpeechError):
        [p async for p in speaker.speak("bad", "hi")]
    assert [p async for p in speaker.speak("फिर से", "hi")]  # recovers on a new connection
    await speaker.close()


async def test_sms_outbox_sends_retries_and_gives_up(store):
    settings = Settings(twilio_account_sid="AC1", twilio_auth_token="t", twilio_from="+15550100")
    store.add(Message(phone="9811100001", body="booked", created_at=NOW))
    seen, broken = [], True

    def twilio(request):
        seen.append(parse_qs(request.content.decode()))
        return httpx.Response(500 if broken else 201)

    async with httpx.AsyncClient(transport=httpx.MockTransport(twilio)) as client:
        assert await deliver(store, settings, client) == 0
        broken = False
        assert await deliver(store, settings, client) == 1
        assert await deliver(store, settings, client) == 0
        assert seen[1]["To"] == ["+919811100001"]
        broken = True
        store.add(Message(phone="9", body="x", created_at=NOW))
        for _ in range(MAX_ATTEMPTS + 2):
            await deliver(store, settings, client)
    assert [m.status for m in store.all(Message, Message.id)] == ["sent", "failed"]
    assert len(seen) == 2 + MAX_ATTEMPTS


def test_reminders_go_out_once_by_day_and_not_right_after_booking(store, clock):
    def book(start, made, phone="9811100001"):
        return store.add(
            Appointment(doctor_id="sharma", start=start, status="booked", patient="Rahul Verma", phone=phone, created_at=made)
        )

    tomorrow = NOW + timedelta(hours=23)
    book(tomorrow, NOW - timedelta(days=3))
    book(tomorrow + timedelta(minutes=30), NOW - timedelta(minutes=5))  # has just had the confirmation SMS
    book(NOW + timedelta(days=5), NOW - timedelta(days=3))
    book(tomorrow - timedelta(minutes=30), NOW - timedelta(days=3), phone="")
    clock.now -= timedelta(hours=9)  # one in the morning
    assert queue_reminders(store, clock()) == 0
    clock.now += timedelta(hours=9)
    assert [queue_reminders(store, clock()) for _ in range(3)] == [1, 0, 0]
    (message,) = store.all(Message, Message.id)
    assert "reminder for Rahul Verma, Dr. Neha Sharma, Wed 23 Dec, 9:00 AM" in message.body


def test_old_calls_lose_their_words_and_numbers_but_still_count(store):
    for i, days in (("old", 100), ("new", 5)):
        at = NOW - timedelta(days=days)
        store.save_call(
            id=i, phone="9811100001", channel="twilio", started_at=at, outcome="booked", turns=[{"text": "x"}], metrics={}
        )
        store.add(Callback(call_id=i, phone="9811100001", reason="x", created_at=at, done=1))
        store.add(Appointment(doctor_id="rao", start=at, status="booked", patient="A", phone="9811100001", created_at=at))
    assert store.forget(NOW - timedelta(days=90)) == 1
    old, new = store.all(Call, Call.started_at)
    assert (old.phone, old.turns, old.outcome) == ("", [], "booked") and new.phone and new.turns
    assert len(store.all(Callback, Callback.id)) == len(store.all(Appointment, Appointment.id)) == 1
