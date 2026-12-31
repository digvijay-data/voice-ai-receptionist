"""Whole calls through the real server and protocols, with scripted hearing instead of speech models."""

import base64
import hashlib
import hmac
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from receptionist.api import create_app
from receptionist.audio import mulaw_encode
from receptionist.config import Settings
from receptionist.store import Appointment, Call, Callback

from .conftest import NOW, ScriptedEngine, tone

FRAME = 160
SECRETS = {"public_url": "https://clinic.example", "twilio_auth_token": "secret", "admin_token": "admin"}


def make(clinic, hears=(), seconds=0.3, **settings):
    engine = ScriptedEngine(hears, seconds)
    options = {"public_url": "", "twilio_auth_token": "", "admin_token": "", "stream_token": "", "brain": "rules", **settings}
    app = create_app(Settings(database_url="sqlite://", **options), engine, lambda: NOW.replace(tzinfo=clinic.tz))
    return app, engine


class Phone:
    """Sends 20 ms packets in real time and collects what comes back."""

    def __init__(self, ws, encode=mulaw_encode, sid="streamSid"):
        self.ws, self.encode, self.sid, self.events = ws, encode, sid, []

    def start(self, call_id="CA1", token="", phone="+919811100001"):
        self.ws.send_json({"event": "connected"})
        if self.sid == "streamSid":
            start = {"streamSid": "MZ1", "callSid": call_id, "customParameters": {"from": phone, "token": token}}
            self.ws.send_json({"event": "start", "start": start})
        else:
            self.ws.send_json({"event": "start", "stream_sid": "MZ1", "start": {"call_sid": call_id, "from": phone}})

    def send(self, pcm):
        for i in range(0, len(pcm) - FRAME + 1, FRAME):
            payload = base64.b64encode(self.encode(pcm[i : i + FRAME])).decode()
            self.ws.send_json({"event": "media", "media": {"payload": payload}})
            time.sleep(0.02)

    def talk(self, seconds=1.3):
        self.send(tone(seconds))

    def quiet(self, seconds):
        self.send(np.zeros(int(8000 * seconds), np.int16))

    def until(self, event):
        while True:
            message = self.ws.receive_json()
            self.events.append(message["event"])
            if message["event"] == event:
                return message


def one(store, model):
    rows = store.all(model, model.id)
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("line", ["twilio", "exotel"])
def test_a_whole_booking_over_the_phone_protocol(clinic, line):
    app, engine = make(clinic, ["daant mein dard hai, kal shaam 5:30 baje", "Rahul Verma", "haan ji", "nahi, dhanyavaad"])
    with TestClient(app) as client, client.websocket_connect(f"/{line}/stream") as ws:
        phone = Phone(ws) if line == "twilio" else Phone(ws, lambda p: p.astype("<i2").tobytes(), "stream_sid")
        phone.start()
        phone.quiet(1.2)
        for _ in range(4):
            phone.talk()
            phone.quiet(2.2)
        assert phone.until("mark")[phone.sid] == "MZ1"
        ws.send_json({"event": "mark", "mark": {"name": "last-word"}})
        with pytest.raises(WebSocketDisconnect):
            while True:
                ws.receive_json()
        appointment, call = one(app.state.store, Appointment), one(app.state.store, Call)
    assert (appointment.doctor_id, appointment.patient, appointment.phone) == ("sharma", "Rahul Verma", "9811100001")
    assert f"{appointment.start:%d %H:%M}" == "23 17:30"
    assert call.outcome == "booked" and call.channel == line
    assert [t["who"] for t in call.turns] == ["agent", "caller"] * 4 + ["agent"]
    assert call.metrics["latency_p50_ms"] > 0
    assert engine.spoken[-1][1].endswith("नमस्ते।")


def test_a_long_interruption_stops_the_agent_and_a_nod_does_not(clinic):
    app, _ = make(clinic, ["हाँ हाँ", "daant mein dard hai"], seconds=2.5)
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(0.6)
        phone.talk(0.25)  # nod
        phone.quiet(0.8)
        session = app.state.calls["CA1"]
        assert session.counts == {"interruptions": 0, "backchannels": 1, "discarded_guesses": 0, "speech_errors": 0}
        assert session.voice.playing
        phone.talk(0.9)
        assert session.counts["interruptions"] == 1 and not session.voice.playing
        phone.until("clear")
        phone.quiet(1.0)
        assert session.turns[-1]["who"] == "agent" and "दाँतों" in session.turns[-1]["text"]


def test_a_sentence_invented_from_a_short_sound_is_ignored(clinic):
    app, _ = make(clinic, ["ताकि उन्हें अपने आसपास देखा जा सके।"])
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(1.2)
        phone.talk(0.25)
        phone.quiet(1.8)
        assert [t["who"] for t in app.state.calls["CA1"].turns] == ["agent"]


def test_a_pause_inside_a_sentence_does_not_end_the_turn(clinic):
    app, _ = make(clinic, ["mujhe", "mujhe daant mein dard hai"])
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(1.2)
        phone.talk(0.4)
        phone.quiet(0.4)
        phone.talk(0.4)
        phone.quiet(1.2)
        session = app.state.calls["CA1"]
        assert session.counts["discarded_guesses"] == 1
        assert [t["who"] for t in session.turns] == ["agent", "caller", "agent"]


def test_if_the_voice_fails_the_caller_is_passed_to_a_person(clinic):
    app, engine = make(clinic, ["daant mein dard hai"])

    async def broken(text, lang):
        raise ConnectionError
        yield

    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(1.0)
        app.state.calls["CA1"].speaker.speak = broken
        phone.talk()
        phone.quiet(1.0)
        phone.until("mark")  # the stream is still open, and the answer must already be known
        after = client.post("/twilio/after", data={"CallSid": "CA1"}).text
    assert f"<Dial>{clinic.handoff_number}</Dial>" in after


def test_broken_recognition_does_not_kill_the_call(clinic):
    app, _ = make(clinic, [RuntimeError("model crashed"), "daant mein dard hai"])
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(1.2)
        phone.talk()
        phone.quiet(1.6)
        phone.talk()
        phone.quiet(1.0)
        assert app.state.calls["CA1"].counts["speech_errors"] == 1
        assert "किस दिन" in app.state.calls["CA1"].turns[-1]["text"]


def sign(path, form):
    payload = SECRETS["public_url"] + path + "".join(k + form[k] for k in sorted(form))
    return base64.b64encode(hmac.new(b"secret", payload.encode(), hashlib.sha1).digest()).decode()


def test_twilio_webhook_needs_a_valid_signature_and_the_stream_a_valid_token(clinic):
    app, _ = make(clinic, **SECRETS)
    form = {"CallSid": "CA9", "From": "+919811100001"}
    with TestClient(app) as client:
        assert client.post("/twilio/voice", data=form).status_code == 403
        assert client.post("/twilio/voice", data=form, headers={"X-Twilio-Signature": "x"}).status_code == 403
        good = client.post("/twilio/voice", data=form, headers={"X-Twilio-Signature": sign("/twilio/voice", form)})
        assert good.status_code == 200 and "wss://clinic.example/twilio/stream" in good.text
        token = good.text.split('name="token" value="')[1].split('"')[0]
        with client.websocket_connect("/twilio/stream") as ws:
            Phone(ws).start("CA9", "wrong")
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
        with client.websocket_connect("/twilio/stream") as ws:
            phone = Phone(ws)
            phone.start("CA9", token)
            assert phone.until("media")


def test_exotel_stream_needs_its_password(clinic):
    app, _ = make(clinic, public_url="https://clinic.example", stream_token="s3", admin_token="admin")
    app.state.store.save_call(id="E1", channel="exotel", started_at=NOW, outcome="emergency", turns=[], metrics={})
    app.state.store.save_call(id="E2", channel="exotel", started_at=NOW, outcome="booked", turns=[], metrics={})
    with TestClient(app, follow_redirects=False) as client:
        codes = [client.get("/exotel/after", params=q).status_code for q in (
            {"CallSid": "E1", "token": "s3"}, {"CallSid": "E2", "token": "s3"}, {"CallSid": "E1"})]  # fmt: skip
        assert codes == [200, 302, 403]
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/exotel/stream"):
            pass
        good = base64.b64encode(b"exotel:s3").decode()
        with client.websocket_connect("/exotel/stream", headers={"Authorization": f"Basic {good}"}):
            pass
        with client.websocket_connect("/twilio/stream") as ws:  # Twilio is not configured, so its door is shut
            Phone(ws).start()
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


def test_a_public_server_refuses_to_start_without_passwords(clinic):
    with pytest.raises(ValueError, match="ADMIN_TOKEN"):
        make(clinic, public_url="https://clinic.example", twilio_auth_token="x")


def test_dashboard_needs_the_admin_token_and_masks_phones(clinic):
    app, _ = make(clinic, admin_token="admin")
    app.state.store.save_call(
        id="1", phone="9811100001", channel="twilio", started_at=NOW, outcome="booked", turns=[], metrics={}
    )
    app.state.store.add(Callback(call_id="1", phone="9811100001", reason="x", created_at=NOW))
    head = {"Authorization": "Bearer admin"}
    with TestClient(app) as client:
        for path in ("overview", "calls", "schedule", "callbacks"):
            assert client.get(f"/api/{path}").status_code == 401
            assert client.get(f"/api/{path}", headers=head).status_code == 200
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/live"):
            pass
        assert client.get("/api/calls", headers=head).json()[0]["phone"] == "98••••0001"
        assert client.get("/api/overview", headers=head).json()["outcomes"] == {"booked": 1}
        assert client.post("/api/callbacks/1", json={"done": True}, headers=head).json() == {"ok": True}
        assert client.get("/api/callbacks", headers=head).json()[0]["done"] is True


def test_browser_call_sends_audio_and_events(clinic):
    app, _ = make(clinic, ["daant mein dard hai"])
    with TestClient(app) as client, client.websocket_connect("/ws/call?phone=9811100001") as ws:
        pcm = np.concatenate([np.zeros(8000, np.int16), tone(0.5), np.zeros(9600, np.int16)])
        for i in range(0, len(pcm), FRAME):
            ws.send_bytes(pcm[i : i + FRAME].tobytes())
            time.sleep(0.02)
        kinds, audio = [], 0
        while "latency" not in kinds:
            message = ws.receive()
            if message.get("bytes"):
                audio += 1
            else:
                kinds.append(json.loads(message["text"])["type"])
        assert audio and kinds[:2] == ["call", "agent"] and "caller" in kinds


def test_when_all_lines_are_busy_the_reception_is_rung(clinic):
    app, _ = make(clinic, max_calls=1)
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as first:
        phone = Phone(first)
        phone.start("CA1")
        assert phone.until("media")
        with client.websocket_connect("/twilio/stream") as second:
            Phone(second).start("CA2")
            with pytest.raises(WebSocketDisconnect):
                second.receive_json()
        assert f"<Dial>{clinic.handoff_number}</Dial>" in client.post("/twilio/after", data={"CallSid": "CA2"}).text
        assert "Hangup" in client.post("/twilio/after", data={"CallSid": "CA1"}).text
    assert one(app.state.store, Callback).reason == "all lines were busy"


def test_a_call_cannot_go_on_for_ever(clinic):
    app, engine = make(clinic, max_call_minutes=0.02)
    with TestClient(app) as client, client.websocket_connect("/twilio/stream") as ws:
        phone = Phone(ws)
        phone.start()
        phone.quiet(2.5)
        assert phone.until("mark")
    assert one(app.state.store, Call).outcome == "handoff"
    assert "रिसेप्शन" in engine.spoken[-2][1]
