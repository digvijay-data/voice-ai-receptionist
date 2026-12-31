"""Web server: phone webhooks, call WebSockets, the dashboard and its API."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import quoteattr

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .brain import RulesBrain
from .call import CallSession, mask
from .config import Clinic, Settings, load_clinic
from .lines import BrowserLine, ExotelLine, TwilioLine
from .messages import deliver_forever, keep_house
from .speech import load_engine
from .speech.base import Engine
from .store import Appointment, Call, Callback, Store

WEB = Path(__file__).parent / "web"


class Done(BaseModel):
    done: bool


class Hub:
    """Sends live call events to every open dashboard."""

    def __init__(self):
        self.watchers: set[asyncio.Queue] = set()

    async def publish(self, event: dict) -> None:
        for queue in self.watchers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)


def create_app(
    settings: Settings | None = None, engine: Engine | None = None, clock=None, clinic: Clinic | None = None
) -> FastAPI:
    settings = settings or Settings()
    if settings.public_url and not (settings.admin_token and (settings.twilio_auth_token or settings.stream_token)):
        raise ValueError("PUBLIC_URL puts patient data on the internet: set ADMIN_TOKEN and TWILIO_AUTH_TOKEN or STREAM_TOKEN")
    clinic = clinic or load_clinic(settings.clinic_file)
    clock = clock or (lambda: datetime.now(clinic.tz))
    store = Store(settings.database_url, clinic)
    hub = Hub()
    calls: dict[str, CallSession] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or await asyncio.to_thread(load_engine, settings)
        jobs = [
            asyncio.create_task(deliver_forever(store, settings)),
            asyncio.create_task(keep_house(store, settings, clock)),
        ]
        yield
        for job in jobs:
            job.cancel()

    app = FastAPI(title="Voice AI Receptionist", lifespan=lifespan)
    app.state.store, app.state.calls, app.state.clinic = store, calls, clinic

    def new_session(line, channel: str, call_id: str, phone: str, extra=None) -> CallSession:
        brain = RulesBrain(clinic, store, call_id, phone, clock)
        if settings.brain == "claude":
            from .claude_brain import ClaudeBrain

            brain = ClaudeBrain(settings, brain)

        async def on_event(event: dict) -> None:
            await hub.publish({**event, "call_id": call_id})
            if extra:
                await extra(event)

        session = CallSession(call_id=call_id, phone=phone, channel=channel, line=line, brain=brain,
                              engine=app.state.engine, store=store, clock=clock, on_event=on_event,
                              max_seconds=settings.max_call_minutes * 60)  # fmt: skip
        calls[call_id] = session
        return session

    def full() -> bool:
        return len(calls) >= settings.call_limit

    def turned_away(channel: str, call_id: str, phone: str) -> None:
        """No capacity: note the caller, so the reception is rung now or calls back later."""
        now = clock().replace(tzinfo=None)
        store.save_call(id=call_id, phone=phone, channel=channel, started_at=now, outcome="handoff", turns=[], metrics={})
        store.add(Callback(call_id=call_id, phone=phone, reason="all lines were busy", created_at=now))

    # ---------------------------------------------------------- browser calls

    @app.websocket("/ws/call")
    async def browser_call(ws: WebSocket):
        await ws.accept()
        if full():
            await ws.close(1013, "all lines are busy, please try again in a few minutes")
            return

        async def tell(event: dict) -> None:
            try:
                await ws.send_json(event)
            except (RuntimeError, WebSocketDisconnect):
                pass

        # A browser has no caller id, so each visitor gets a stable demo number from their own page.
        phone = "".join(c for c in ws.query_params.get("phone", "") if c.isdigit())[:10]
        session = new_session(BrowserLine(ws), "browser", f"web-{uuid.uuid4().hex[:12]}", phone, tell)
        await session.start()
        try:
            while not session.done.is_set():
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                pcm = BrowserLine.decode(message)
                if pcm is not None and len(pcm):
                    await session.hear(pcm)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await session.close()
            calls.pop(session.call_id, None)

    # ---------------------------------------------------------- phone calls

    async def phone_call(ws: WebSocket, line_type, channel: str) -> None:
        await ws.accept()
        session = line = None
        try:
            async for text in ws.iter_text():
                message = json.loads(text)
                match message["event"]:
                    case "start":
                        stream_id, call_id, params = line_type.details(message)
                        if channel == "twilio" and not valid_token(params.get("token", ""), call_id):
                            await ws.close(1008)
                            return
                        caller = normal_phone(params.get("from", ""))
                        if full():
                            turned_away(channel, call_id, caller)
                            await ws.close(1013)
                            return
                        line = line_type(ws, stream_id)
                        session = new_session(line, channel, call_id, caller)
                        await session.start()
                    case "media" if session:
                        await session.hear(line_type.decode(message["media"]["payload"]))
                    case "mark" if line and message["mark"]["name"] == "last-word":
                        line.played.set()
                    case "stop":
                        break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if session:
                await session.close()
                calls.pop(session.call_id, None)

    def valid_token(token: str, call_id: str) -> bool:
        if not settings.twilio_auth_token:
            return not settings.public_url  # open only on a developer's own machine
        return hmac.compare_digest(token, stream_token(call_id))

    def stream_token(call_id: str) -> str:
        return hmac.new(settings.twilio_auth_token.encode(), call_id.encode(), hashlib.sha256).hexdigest()

    async def from_twilio(request: Request) -> dict:
        """Twilio signs every webhook. Without this check anyone could start calls in the clinic's name."""
        form = dict(await request.form())
        if settings.public_url and not settings.twilio_auth_token:
            raise HTTPException(403, "TWILIO_AUTH_TOKEN is not set")
        if settings.twilio_auth_token:
            url = f"{settings.public_url}{request.url.path}"
            payload = url + "".join(k + form[k] for k in sorted(form))
            digest = hmac.new(settings.twilio_auth_token.encode(), payload.encode(), hashlib.sha1).digest()
            given = request.headers.get("X-Twilio-Signature", "")
            if not hmac.compare_digest(base64.b64encode(digest).decode(), given):
                raise HTTPException(403, "bad signature")
        return form

    @app.post("/twilio/voice")
    async def twilio_voice(form: dict = Depends(from_twilio)):
        """An incoming call: connect its audio to us, then ask us again what to do when the stream ends."""
        call_id = form["CallSid"]
        host = settings.public_url.replace("http", "ws", 1)
        token = stream_token(call_id) if settings.twilio_auth_token else ""
        return xml(
            f"<Connect><Stream url={quoteattr(host + '/twilio/stream')}>"
            f'<Parameter name="from" value={quoteattr(form.get("From", ""))}/>'
            f'<Parameter name="token" value={quoteattr(token)}/></Stream></Connect>'
            f"<Redirect>{settings.public_url}/twilio/after</Redirect>"
        )

    @app.post("/twilio/after")
    async def twilio_after(form: dict = Depends(from_twilio)):
        with store.session() as s:
            call = s.get(Call, form["CallSid"])
        if call and call.outcome in {"handoff", "emergency"}:
            return xml(f"<Dial>{clinic.handoff_number}</Dial>")
        return xml("<Hangup/>")

    @app.websocket("/twilio/stream")
    async def twilio_stream(ws: WebSocket):
        await phone_call(ws, TwilioLine, "twilio")

    @app.websocket("/exotel/stream")
    async def exotel_stream(ws: WebSocket):
        # Exotel sends the user and password from wss://user:password@host as Basic auth.
        given = ws.headers.get("authorization", "").removeprefix("Basic ")
        expected = base64.b64encode(f"exotel:{settings.stream_token}".encode()).decode()
        allowed = hmac.compare_digest(given, expected) if settings.stream_token else not settings.public_url
        if not allowed:
            await ws.close(1008)
            return
        await phone_call(ws, ExotelLine, "exotel")

    @app.get("/exotel/after")
    def exotel_after(CallSid: str, token: str = ""):  # noqa: N803 (Exotel's spelling)
        """For Exotel's Passthru applet, which takes one branch on 200 and the other on 302."""
        if not hmac.compare_digest(token, settings.stream_token):
            raise HTTPException(403)
        with store.session() as s:
            call = s.get(Call, CallSid)
        return Response(status_code=200 if call and call.outcome in {"handoff", "emergency"} else 302)

    # ---------------------------------------------------------- dashboard

    def staff(authorization: str = Header("")) -> None:
        if settings.admin_token and not secrets.compare_digest(authorization, f"Bearer {settings.admin_token}"):
            raise HTTPException(401, "admin token required")

    @app.websocket("/ws/live")
    async def live(ws: WebSocket):
        if settings.admin_token and not secrets.compare_digest(ws.query_params.get("token", ""), settings.admin_token):
            await ws.close(1008)
            return
        await ws.accept()
        queue: asyncio.Queue = asyncio.Queue(200)
        hub.watchers.add(queue)
        try:
            while True:
                await ws.send_json(await queue.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.watchers.discard(queue)

    @app.get("/api/overview", dependencies=[Depends(staff)])
    def overview(days: int = 14) -> dict:
        now = clock().replace(tzinfo=None)
        since = datetime.combine(now.date() - timedelta(days=days - 1), datetime.min.time())
        rows = [c for c in store.all(Call, Call.started_at.desc(), 5000) if c.started_at >= since and c.outcome != "in_progress"]
        outcomes = Counter(c.outcome for c in rows)
        open_at, close_at = clinic.reception_hours
        closed = [c for c in rows if not clinic.is_open(c.started_at.date()) or not open_at <= c.started_at.time() < close_at]
        latencies = [c.metrics["latency_p50_ms"] for c in rows if c.metrics.get("latency_p50_ms")]
        by_day: dict[str, Counter] = {str((since + timedelta(days=i)).date()): Counter() for i in range(days)}
        for c in rows:
            by_day[str(c.started_at.date())][c.outcome] += 1
        people = outcomes["handoff"] + outcomes["callback"] + outcomes["emergency"]
        return {
            "calls": len(rows),
            "outcomes": outcomes,
            "handled_alone": round(1 - people / len(rows), 3) if rows else None,
            "after_hours": len(closed),
            "after_hours_booked": sum(c.outcome == "booked" for c in closed),
            "minutes": round(sum(c.seconds for c in rows) / 60),
            "latency_ms": round(sorted(latencies)[len(latencies) // 2]) if latencies else None,
            "by_day": by_day,
            "reception_hours": [f"{open_at:%H:%M}", f"{close_at:%H:%M}"],
            "by_hour": Counter(c.started_at.hour for c in rows),
            "languages": Counter(c.lang for c in rows),
        }

    @app.get("/api/calls", dependencies=[Depends(staff)])
    def list_calls(limit: int = 50) -> list[dict]:
        return [
            {"id": c.id, "phone": mask(c.phone), "channel": c.channel, "started_at": c.started_at, "seconds": c.seconds,
             "lang": c.lang, "outcome": c.outcome, "turns": c.turns, "metrics": c.metrics}
            for c in store.all(Call, Call.started_at.desc(), min(limit, 200))
        ]  # fmt: skip

    @app.get("/api/schedule", dependencies=[Depends(staff)])
    def schedule(day: str | None = None) -> dict:
        date = datetime.fromisoformat(day).date() if day else clock().date()
        rows = [a for a in store.all(Appointment, Appointment.start, 5000) if a.start.date() == date and a.status != "cancelled"]
        return {
            "day": str(date),
            "open": clinic.is_open(date),
            "doctors": [
                {
                    "id": d.id, "name": d.name["en"].replace("Doctor", "Dr."), "specialty": d.specialty["en"],
                    "slot_minutes": d.slot_minutes,
                    "sessions": [[f"{a:%H:%M}", f"{b:%H:%M}"] for a, b in d.sessions_on(date)] if clinic.is_open(date) else [],
                    "appointments": [
                        {"id": a.id, "start": f"{a.start:%H:%M}", "patient": a.patient, "phone": mask(a.phone),
                         "status": a.status, "source": a.source}
                        for a in rows if a.doctor_id == d.id
                    ],
                }
                for d in clinic.doctors
            ],
        }  # fmt: skip

    @app.get("/api/callbacks", dependencies=[Depends(staff)])
    def callbacks() -> list[dict]:
        return [
            {"id": c.id, "phone": c.phone, "reason": c.reason, "created_at": c.created_at, "done": bool(c.done)}
            for c in store.all(Callback, Callback.created_at.desc(), 100)
        ]

    @app.post("/api/callbacks/{callback_id}", dependencies=[Depends(staff)])
    def finish_callback(callback_id: int, body: Done) -> dict:
        with store.session() as s:
            row = s.get(Callback, callback_id)
            if row is None:
                raise HTTPException(404)
            row.done = int(body.done)
            s.commit()
        return {"ok": True}

    @app.get("/api/config")
    def config() -> dict:
        simulated = any(c.channel == "simulated" for c in store.all(Call, Call.started_at, 1))
        return {
            "note": "The older calls and patients shown here are simulated." if simulated else "",
            "clinic": clinic.name["en"], "assistant": clinic.assistant["en"], "city": clinic.city,
            "speech": settings.speech, "brain": settings.brain, "live": True, "today": str(clock().date()),
        }  # fmt: skip

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "live_calls": len(calls), "call_limit": settings.call_limit}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app


def xml(body: str) -> Response:
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><Response>{body}</Response>', media_type="application/xml")


def normal_phone(raw: str) -> str:
    """+91 98111 00001, 098111 00001 and 9811100001 are the same patient."""
    digits = "".join(c for c in raw if c.isdigit())
    return digits[-10:] if len(digits) >= 10 else ""
