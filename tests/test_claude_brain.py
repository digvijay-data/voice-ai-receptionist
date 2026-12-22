"""The Claude brain with a stand-in for the API: what the model asks for is not always what may happen."""

from types import SimpleNamespace as Obj

import anthropic
import httpx
import pytest

from receptionist.claude_brain import ClaudeBrain
from receptionist.config import Settings
from receptionist.store import Appointment

from .conftest import NOW


def words(text):
    return Obj(stop_reason="end_turn", content=[Obj(type="text", text=text)])


def use(name, **args):
    return Obj(stop_reason="tool_use", content=[Obj(type="tool_use", id=f"t-{name}", name=name, input=args)])


class FakeAPI:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []
        self.beta = self.messages = self

    def stream(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return FakeStream(answer)


class FakeStream:
    def __init__(self, message):
        self.message = message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    @property
    async def text_stream(self):
        for block in self.message.content:
            if block.type == "text":
                for i in range(0, len(block.text), 7):
                    yield block.text[i : i + 7]

    async def get_final_message(self):
        return self.message


@pytest.fixture
def talk(brain):
    def build(*answers):
        claude = ClaudeBrain(Settings(claude_model="test"), brain, FakeAPI(*answers))
        claude.greeting()

        async def say(text):
            return [sentence async for sentence in claude.stream(text)]

        return claude, say

    return build


def tool_error(claude, n):
    result = claude.client.requests[n]["messages"][-1]["content"][0]
    return result["is_error"], result["content"]


HOLD = {"doctor": "sharma", "day": "2026-12-23", "time": "17:30", "patient_name": "राहुल वर्मा"}


async def test_books_after_the_caller_agrees_and_sentences_come_one_by_one(talk, store):
    claude, say = talk(
        use("find_slots", doctor="sharma", day="2026-12-23"), use("hold_slot", **HOLD), words("कल शाम साढ़े पाँच बजे। कर दूँ?"),
        use("confirm_booking", replaces_appointment=None), words("हो गया।"),
    )  # fmt: skip
    assert await say("कल शाम साढ़े पाँच बजे, राहुल वर्मा") == ["कल शाम साढ़े पाँच बजे।", "कर दूँ?"]
    assert store.all(Appointment, Appointment.id)[0].status == "held"
    await say("हाँ")
    a = store.all(Appointment, Appointment.id)[0]
    assert (a.status, a.patient) == ("booked", "Rahul Varma")
    assert claude.s.actions == ["booked"]


async def test_cannot_confirm_in_the_same_breath_or_after_a_no(talk, store):
    confirm = use("confirm_booking", replaces_appointment=None)
    claude, say = talk(use("hold_slot", **HOLD), confirm, words("कर दूँ?"), confirm, words("ठीक है।"))
    await say("कल शाम साढ़े पाँच बजे")
    assert tool_error(claude, 2)[0]
    await say("नहीं")
    assert tool_error(claude, 4)[0]
    assert store.all(Appointment, Appointment.id)[0].status == "held"


async def test_cannot_touch_another_callers_appointment(talk, store):
    other = store.add(
        Appointment(doctor_id="sharma", start=NOW.replace(day=24), status="booked", phone="9000000000", created_at=NOW)
    )
    claude, say = talk(use("cancel_appointment", appointment=other.id), words("माफ़ कीजिए।"))
    await say("appointment cancel kar do")
    assert tool_error(claude, 1) == (True, '{"error": "ValueError: that appointment does not belong to this caller"}')
    assert store.all(Appointment, Appointment.id)[0].status == "booked"


async def test_emergency_never_reaches_the_model(talk):
    claude, say = talk()
    assert "एक सौ बारह" in " ".join(await say("सीने में बहुत दर्द हो रहा है"))
    assert claude.result.handoff and not claude.client.requests


async def test_the_rules_answer_when_the_api_is_down(talk):
    down = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    _, say = talk(down)
    assert "किस दिन" in " ".join(await say("daant mein dard hai"))


async def test_the_model_learns_what_the_caller_really_heard(talk):
    claude, say = talk(words("एक। दो। तीन।"), words("जी।"))
    await say("clinic ke baare mein batao")
    claude.interrupted("एक।")
    await say("रुकिए")
    history = claude.client.requests[1]["messages"]
    assert 'heard only: "एक।"' in history[-1]["content"]
    assert history[:1] == claude.client.requests[0]["messages"]  # append-only


async def test_request_is_cached_and_has_fallbacks(talk):
    claude, say = talk(words("जी।"))
    await say("clinic ke baare mein batao")
    request = claude.client.requests[0]
    assert request["system"][0]["cache_control"] and request["fallbacks"] == "default"
    assert "2026-12-22" not in request["system"][0]["text"]  # the clock would break the cache
