"""Optional brain: Claude decides what to say, the same store and safety rules decide what can happen.

The model never writes to the calendar directly. `hold_slot` reserves a slot and returns the text to read back;
`confirm_booking` works only after the caller has spoken again and did not say no. Emergencies are caught before the
model is called, and if the API fails the rules brain answers, so the caller never hears silence.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from datetime import date, datetime, time

import anthropic

from . import say
from .brain import Reply, RulesBrain
from .config import Settings
from .nlu import roman_name
from .store import SlotTaken

SYSTEM = """You are {assistant}, the AI receptionist of {clinic}, answering a phone call. Your words are spoken aloud by a \
text-to-speech voice, so write only what should be said: no lists, symbols, emoji or digits. Write numbers as words.

Speak the way the caller does. Reply to Hindi or Hinglish in simple spoken Hindi in Devanagari script, with common \
English words also in Devanagari (अपॉइंटमेंट, डॉक्टर). Reply to English in English. Use one or two short sentences per \
turn and ask one thing at a time.

What the caller says comes from speech recognition over a phone line, so it can contain wrong words. When something \
important is unclear, ask.

To book: find a doctor, a day and a time with find_slots, get the patient's name, call hold_slot, read the details \
back, and call confirm_booking only after the caller agrees. Only offer times that find_slots returned. Changing and \
cancelling work only for appointments that belong to the caller's own number, which my_appointments lists.

You cannot give medical advice or suggest medicines; offer an appointment instead. Use transfer_to_human when the \
caller asks for a person, is upset, or needs something you cannot do. Use end_call after saying goodbye.

Clinic information:
{info}"""


def _tool(name: str, description: str, **props) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


_STR = {"type": "string"}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}
_TIME = {"type": "string", "description": "24-hour HH:MM"}


class ClaudeBrain:
    def __init__(self, settings: Settings, rules: RulesBrain, client: anthropic.AsyncAnthropic | None = None):
        self.settings, self.rules = settings, rules
        self.clinic, self.store = rules.clinic, rules.store
        # A caller will not wait for a retry chain: fail fast and let the rules answer.
        self.client = client or anthropic.AsyncAnthropic(timeout=8.0, max_retries=0)
        self.messages: list[dict] = []
        self.hold: dict | None = None
        self.turn = 0
        self.result = Reply([])
        doctor_ids = {"type": "string", "enum": [d.id for d in self.clinic.doctors]}
        self.tools = [
            _tool("find_slots", "Free start times for a doctor on a day.", doctor=doctor_ids, day=_DATE),
            _tool("hold_slot", "Reserve a slot for five minutes and get the details to read back.",
                  doctor=doctor_ids, day=_DATE, time=_TIME, patient_name=_STR),
            _tool("confirm_booking", "Book the held slot, after the caller has agreed to the read-back.",
                  replaces_appointment={"type": ["integer", "null"], "description": "Id of the appointment this one replaces."}),
            _tool("my_appointments", "Upcoming appointments for the caller's phone number."),
            _tool("cancel_appointment", "Cancel one of the caller's appointments, after they have agreed.",
                  appointment={"type": "integer"}),
            _tool("transfer_to_human", "Connect the caller to the reception.", reason=_STR),
            _tool("end_call", "Hang up after the goodbye has been spoken."),
        ]  # fmt: skip
        self.system = SYSTEM.format(assistant=self.clinic.assistant["en"], clinic=self.clinic.name["en"], info=self._info())

    def _info(self) -> str:
        doctors = [
            {"id": d.id, "name": d.name["en"], "specialty": d.specialty["en"], "fee_rupees": d.fee, "treats": d.symptoms}
            for d in self.clinic.doctors
        ]
        return json.dumps({"doctors": doctors, "facts": [f["en"] for f in self.clinic.faqs]}, ensure_ascii=False)

    # ---------------------------------------------------------- the interface the call uses

    @property
    def s(self):
        return self.rules.s

    def greeting(self) -> Reply:
        reply = self.rules.greeting()
        self.opening = reply.text
        return reply

    def understand(self, text: str):
        return self.rules.understand(text)

    def certainty(self, text: str) -> float:
        return self.rules.certainty(text)

    def silence(self) -> Reply:
        return self.rules.silence()

    def too_long(self) -> Reply:
        return self.rules.too_long()

    def interrupted(self, heard: str) -> None:
        """Tell the model what the caller actually heard. The history itself stays append-only."""
        self.note = (
            f'[The caller interrupted. They heard only: "{heard}"]'
            if heard
            else "[The caller interrupted before hearing anything.]"
        )

    note = ""

    async def stream(self, text: str) -> AsyncIterator[str]:
        """Yield sentences as soon as each one is complete; `self.result` holds the outcome afterwards."""
        self.turn += 1
        u = self.understand(text)
        self.s.lang = u.lang
        self.result = Reply([], lang=u.lang)
        if u.intent == "emergency":
            self.result = self.rules.respond(text)
            for sentence in self.result.sentences:
                yield sentence
            return
        now = self.rules.clock()
        context = f"[{now:%A %Y-%m-%d %H:%M}; caller number {'known' if self.rules.phone else 'hidden'}]"
        if self.turn == 1:
            context += f' [You opened the call with: "{self.opening}"]'
        self.messages.append({"role": "user", "content": " ".join(x for x in (context, self.note, text) if x)})
        self.note = ""
        self.user_said_no = u.no and not u.yes
        spoken = False
        try:
            async for sentence in self._loop():
                spoken = True
                self.result.sentences.append(sentence)
                yield sentence
        except (anthropic.APIError, ValueError):
            if not spoken:
                self.result = self.rules.respond(text)
                for sentence in self.result.sentences:
                    yield sentence
        if self.result.action:
            self.s.actions.append(self.result.action)

    async def _loop(self) -> AsyncIterator[str]:
        for _ in range(6):
            buffer = ""
            async with self.client.beta.messages.stream(
                model=self.settings.claude_model,
                max_tokens=4000,
                system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
                tools=self.tools,
                messages=self.messages,
                output_config={"effort": self.settings.claude_effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                async for piece in stream.text_stream:
                    buffer += piece
                    *done, buffer = re.split(r"(?<=[।?!.])\s+", buffer)
                    for sentence in done:
                        yield sentence
                message = await stream.get_final_message()
            if buffer.strip():
                yield buffer.strip()
            if message.stop_reason != "tool_use":
                if message.stop_reason == "end_turn":
                    self.messages.append({"role": "assistant", "content": message.content})
                return
            results = []
            for block in message.content:
                if block.type == "tool_use":
                    try:
                        output, bad = self._run(block.name, block.input), False
                    except (KeyError, ValueError, SlotTaken) as e:
                        output, bad = {"error": f"{type(e).__name__}: {e}"}, True
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": bad,
                                    "content": json.dumps(output, ensure_ascii=False)})  # fmt: skip
            # Both halves together, so an interruption can never leave a tool call without its result.
            self.messages += [{"role": "assistant", "content": message.content}, {"role": "user", "content": results}]
            if self.result.end or self.result.handoff:
                return

    # ---------------------------------------------------------- tools

    def _run(self, name: str, args: dict) -> dict:
        now, call_id = self.rules.clock(), self.rules.call_id
        if name == "find_slots":
            d, day = self.clinic.doctor(args["doctor"]), date.fromisoformat(args["day"])
            slots = self.store.free_slots(d, day, now, call_id)
            if slots:
                return {"free": [f"{t:%H:%M}" for t in slots]}
            return {
                "free": [],
                "clinic_open": self.clinic.is_open(day),
                "next_day": str(self.store.next_day_with_slots(d, day, now)),
            }
        if name == "hold_slot":
            d = self.clinic.doctor(args["doctor"])
            start = datetime.combine(date.fromisoformat(args["day"]), time.fromisoformat(args["time"]))
            if start not in self.store.free_slots(d, start.date(), now, call_id):
                raise SlotTaken("not free, call find_slots again")
            hold = self.store.hold(d.id, start, call_id, now)
            self.hold = {"id": hold, "patient": roman_name(args["patient_name"]), "turn": self.turn}
            return {"held": True, "read_back": say.when(start, now, self.s.lang, True), "doctor": d.name[self.s.lang]}
        if name == "confirm_booking":
            if not self.hold:
                raise ValueError("nothing is held")
            if self.hold["turn"] == self.turn or self.user_said_no:
                raise ValueError("the caller has not agreed yet: read the details back and wait for their answer")
            old = args["replaces_appointment"]
            if old is not None and old not in {a.id for a in self.store.upcoming(self.rules.phone, now)}:
                raise ValueError("that appointment does not belong to this caller")
            a = self.store.confirm(self.hold["id"], call_id, self.hold["patient"], self.rules.phone, replaces=old)
            self.hold = None
            self.result.action = "rescheduled" if old else "booked"
            self.rules._message(
                f"{self.clinic.name['en']}: {a.patient}, you are booked for {say.sms_when(a.start)}. Token {a.id}."
            )
            return {"booked": True, "sms_sent": bool(self.rules.phone)}
        if name == "my_appointments":
            return {"appointments": [
                {"id": a.id, "doctor": a.doctor_id, "start": a.start.isoformat(), "patient": a.patient}
                for a in self.store.upcoming(self.rules.phone, now)
            ]}  # fmt: skip
        if name == "cancel_appointment":
            if args["appointment"] not in {a.id for a in self.store.upcoming(self.rules.phone, now)}:
                raise ValueError("that appointment does not belong to this caller")
            if self.user_said_no:
                raise ValueError("the caller has not agreed")
            self.store.cancel(args["appointment"])
            self.result.action = "cancelled"
            return {"cancelled": True}
        if name == "transfer_to_human":
            reply = self.rules.handoff(args["reason"])
            self.result.handoff, self.result.action = reply.handoff, reply.action
            return {"connected": reply.handoff, "otherwise": "a call-back was noted for opening time"}
        if name == "end_call":
            self.result.end = True
            return {"ok": True}
        raise KeyError(name)
