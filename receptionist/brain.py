"""The receptionist's head: takes what the caller said, returns what to say next.

A frame-based dialogue manager. It never invents availability (slots come from the database), always reads a booking
back before confirming, answers questions in the middle of a booking and returns to where it was, and gives up early
in favour of a person when it does not understand.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from . import say
from .config import Clinic
from .nlu import PARTS, Understanding, certainty, roman_name, understand
from .store import Callback, Message, SlotTaken, Store


@dataclass
class Reply:
    sentences: list[str]
    expect: str | None = None
    end: bool = False
    handoff: bool = False
    lang: str = "hi"
    action: str | None = None  # booked | cancelled | rescheduled | emergency | callback

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class State:
    flow: str | None = None  # book | reschedule | cancel
    lang: str = "hi"
    lang_locked: bool = False
    expect: str | None = None
    doctor: str | None = None
    day: date | None = None
    part: str | None = None
    after: time | None = None
    before: time | None = None
    at: time | None = None
    earliest: bool = False
    name: str | None = None  # Roman, for the records
    said_name: str | None = None  # as the caller said it, for the voice
    offered: list[datetime] = field(default_factory=list)
    hold: int | None = None
    held_start: datetime | None = None
    target: int | None = None  # appointment being moved or cancelled
    old_day: date | None = None
    misses: int = 0
    silences: int = 0
    last: Reply | None = None
    actions: list[str] = field(default_factory=list)


class RulesBrain:
    def __init__(self, clinic: Clinic, store: Store, call_id: str, phone: str, clock):
        self.clinic, self.store, self.call_id, self.phone, self.clock = clinic, store, call_id, phone, clock
        self.s = State()
        self.result = Reply([])

    async def stream(self, text: str) -> AsyncIterator[str]:
        """Same interface as the Claude brain: sentences first, then the outcome in `self.result`."""
        self.result = self.respond(text)
        for sentence in self.result.sentences:
            yield sentence

    def interrupted(self, heard: str) -> None:
        """Nothing to do: the frame already holds everything that was agreed."""

    # ---------------------------------------------------------- entry points

    def greeting(self) -> Reply:
        # Says it is an AI in the first breath: honest, and callers then speak in shorter sentences.
        return self._remember(
            Reply(
                [
                    f"नमस्ते, {self.clinic.name['hi']}।",
                    f"मैं {self.clinic.assistant['hi']}, यहाँ की ए आई असिस्टेंट।",
                    "बताइए, क्या मदद करूँ?",
                ]
            )
        )

    def understand(self, text: str) -> Understanding:
        return understand(text, self.clinic, self.clock(), self.s.expect, self.s.lang)

    def certainty(self, text: str) -> float:
        return certainty(self.understand(text), self.clinic, self.s.expect)

    def respond(self, text: str) -> Reply:
        u = self.understand(text)
        if not self.s.lang_locked:
            self.s.lang = u.lang
        self.s.silences = 0
        reply = self._route(u)
        return self._remember(reply)

    def silence(self) -> Reply:
        """The caller has said nothing for a while."""
        self.s.silences += 1
        if self.s.silences >= 3:
            return self._remember(self._r(["लगता है आवाज़ नहीं आ रही। आप दोबारा कॉल कर लीजिए, नमस्ते।"],
                                          ["I can't hear you. Please call us again. Goodbye."], end=True))  # fmt: skip
        pending = self.s.last.sentences[-1] if self.s.last else ""
        r = self._r(["हेलो, क्या आप लाइन पर हैं?", pending], ["Hello, are you still there?", pending], self.s.expect)
        return r  # not remembered, so "repeat" still repeats the real question

    def too_long(self) -> Reply:
        """The call has reached its time limit."""
        reply = self.handoff("the call took too long")
        if reply.handoff:
            return self._remember(reply)
        return self._remember(self._r(["रिसेप्शन से आपको कॉल आ जाएगी।", "धन्यवाद, नमस्ते।"],
                                      ["The reception will call you back.", "Thank you, goodbye."], end=True,
                                      action="callback"))  # fmt: skip

    # ---------------------------------------------------------- helpers

    def _r(self, hi: list[str], en: list[str], expect: str | None = None, **kw) -> Reply:
        lang = self.s.lang
        return Reply([x for x in (hi if lang == "hi" else en) if x], expect, lang=lang, **kw)

    def _remember(self, reply: Reply) -> Reply:
        self.s.expect = reply.expect
        self.s.last = reply
        if reply.action:
            self.s.actions.append(reply.action)
        return reply

    def _now(self) -> datetime:
        return self.clock()

    def _reset(self) -> None:
        keep = State(
            lang=self.s.lang, lang_locked=self.s.lang_locked, name=self.s.name, said_name=self.s.said_name, actions=self.s.actions
        )
        self.store.release(self.call_id)
        self.s = keep

    def _anything_else(self, hi: str, en: str, **kw) -> Reply:
        return self._r([hi, "और कोई मदद चाहिए?"], [en, "Is there anything else?"], "more", **kw)

    # ---------------------------------------------------------- routing

    def _route(self, u: Understanding) -> Reply:
        s = self.s
        match u.intent:
            case "emergency":
                return self._emergency()
            case "severe_pain":
                # On a bad line "seene mein dard" can arrive as nonsense plus "bahut dard". Asking costs five seconds.
                s.doctor = u.doctor
                return self._r(["दर्द कहाँ हो रहा है?", "अगर सीने में दर्द है या साँस लेने में तकलीफ़ है, तो हाँ कहिए।"],
                               ["Where is the pain?", "If it is in the chest, or there is trouble breathing, please say yes."],
                               "pain_place")  # fmt: skip
            case "human":
                return self.handoff("caller asked for a person")
            case "wait":
                return self._r(["जी, मैं लाइन पर हूँ। बताइए।"], ["Sure, take your time."], s.expect)
            case "repeat":
                return Reply(list(s.last.sentences), s.expect, lang=s.last.lang) if s.last else self.greeting()
            case "speak_english" | "speak_hindi":
                s.lang, s.lang_locked = ("en" if u.intent == "speak_english" else "hi"), True
                follow = self._resume() if s.flow else None
                head = self._r(["जी, हिंदी में बात करते हैं।"], ["Sure, let's talk in English."])
                tail = follow or self._r(["बताइए, क्या मदद करूँ?"], ["How can I help you?"])
                return Reply(head.sentences + tail.sentences, tail.expect, lang=s.lang)
            case "medical_advice":
                s.doctor = s.doctor or u.doctor
                return self._aside(
                    "दवाई के बारे में मैं सलाह नहीं दे सकती, यह डॉक्टर ही बता पाएँगे।",
                    "I can't advise on medicines, only the doctor can.",
                    "क्या मैं डॉक्टर से अपॉइंटमेंट बुक कर दूँ?",
                    "Shall I book an appointment with the doctor?",
                    "offer_booking",
                )
            case "faq":
                return self._faq(u)
            case "doctor_hours":
                return self._doctor_hours(u.doctor)
            case "lookup":
                return self._lookup()

        if u.intent == "bye" and s.expect != "confirm":
            return self._goodbye()
        if u.intent == "cancel" and s.expect == "confirm_cancel" and not u.no:
            u.yes, u.intent = True, None  # "haan, cancel kar do"
        if u.intent in {"cancel", "reschedule"} and not (s.flow == "book" and s.expect == "confirm"):
            return self._start_change(u.intent, u)
        if u.intent == "cancel":  # "cancel" while confirming a new booking just drops it
            u.no, u.yes = True, False

        if s.expect == "more":
            if u.no and not u.has_when and not u.doctor:
                return self._goodbye()
            if u.yes and not u.intent and not u.has_when:
                return self._r(["जी, बताइए।"], ["Sure, go ahead."])
        if s.expect == "offer_booking":
            if u.no:
                self._reset()
                return self._anything_else("ठीक है।", "Alright.")
            if u.yes:
                s.flow = "book"
                return self._advance(u)

        if s.expect == "pain_place" and s.doctor:
            s.flow = "book"
            return self._advance(u)

        if s.flow == "cancel":
            return self._cancel_step(u)
        if s.flow in {"book", "reschedule"}:
            return self._booking_step(u)
        if u.intent == "book" or u.doctor or u.has_when:
            s.flow = "book"
            return self._booking_step(u)
        if u.intent == "greet":
            return self._r(["नमस्ते जी, बताइए, क्या मदद करूँ?"], ["Hello, how can I help you?"])
        return self._not_understood()

    def _not_understood(self) -> Reply:
        self.s.misses += 1
        if self.s.misses >= 3:
            return self.handoff("did not understand the caller")
        if self.s.flow:
            again = self._resume()
            return Reply([*self._r(["माफ़ कीजिए, ठीक से सुनाई नहीं दिया।"], ["Sorry, I didn't catch that."]).sentences, *again.sentences],
                         again.expect, lang=self.s.lang)  # fmt: skip
        return self._r(
            ["माफ़ कीजिए, मैं समझ नहीं पाई।", "आप अपॉइंटमेंट बुक करना, बदलना या कैंसिल करना चाहते हैं, या कुछ पूछना है?"],
            ["Sorry, I didn't get that.", "Would you like to book, change or cancel an appointment, or ask something?"],
        )

    def _resume(self) -> Reply:
        """Ask the pending question again, without redoing any work."""
        last = self.s.last
        if last and last.lang == self.s.lang and last.sentences:
            # A choice or a read-back is useless without its content, so repeat that sentence too.
            keep = 2 if self.s.expect in {"slot", "confirm", "confirm_cancel"} else 1
            return Reply(last.sentences[-keep:], self.s.expect, lang=self.s.lang)
        if self.s.flow in {"book", "reschedule"} and not self.s.hold:
            return self._next_question()
        if self.s.hold:
            return self._read_back()
        return self._r(["बताइए, क्या मदद करूँ?"], ["How can I help you?"], self.s.expect)

    def _aside(self, hi: str, en: str, ask_hi: str = "", ask_en: str = "", expect: str | None = None) -> Reply:
        """Answer a side question, then return to what we were doing."""
        head = hi if self.s.lang == "hi" else en
        if self.s.flow:
            back = self._resume()
            return Reply([head, *back.sentences], back.expect, lang=self.s.lang)
        if ask_hi:
            return self._r([hi, ask_hi], [en, ask_en], expect)
        return self._anything_else(hi, en)

    # ---------------------------------------------------------- information

    def _faq(self, u: Understanding) -> Reply:
        if u.faq == "fees":
            doctors = [self.clinic.doctor(u.doctor or self.s.doctor)] if (u.doctor or self.s.doctor) else self.clinic.doctors
            hi = ", ".join(f"{d.name['hi']} की फीस {say.rupees(d.fee, 'hi')}" for d in doctors) + " है।"
            en = ", ".join(f"{d.name['en']} charges {say.rupees(d.fee, 'en')}" for d in doctors) + "."
            return self._aside(hi, en)
        item = next(f for f in self.clinic.faqs if f["id"] == u.faq)
        if u.faq == "address" and self.phone and self.clinic.address_sms:
            self._message(f"{self.clinic.name['en']}: {self.clinic.address_sms}")
        return self._aside(item["hi"], item["en"])

    def _doctor_hours(self, doctor_id: str) -> Reply:
        d = self.clinic.doctor(doctor_id)
        spans = d.sessions_on(date(2026, 1, 7))  # any Wednesday: the default sessions
        hi = " और ".join(f"{say.clock(a, 'hi')} से {say.clock(b, 'hi', False)}" for a, b in spans)
        en = " and ".join(f"{say.clock(a, 'en', False)} to {say.clock(b, 'en')}" for a, b in spans)
        if not self.s.flow:
            self.s.doctor = doctor_id
        return self._aside(
            f"{d.name['hi']} आम तौर पर {hi} तक {'बैठते' if d.gender == 'm' else 'बैठती'} हैं।",
            f"{d.name['en']} is usually available from {en}.",
            "क्या मैं अपॉइंटमेंट बुक कर दूँ?",
            "Shall I book an appointment?",
            "offer_booking",
        )

    def _lookup(self) -> Reply:
        found = self.store.upcoming(self.phone, self._now())
        if not found:
            return self._anything_else("इस नंबर से मुझे कोई आने वाला अपॉइंटमेंट नहीं मिला।",
                                       "I can't find an upcoming appointment for this number.")  # fmt: skip
        a, d = found[0], self.clinic.doctor(found[0].doctor_id)
        return self._anything_else(
            f"आपका अपॉइंटमेंट {say.when(a.start, self._now(), 'hi', True)}, {d.name['hi']} के साथ है।",
            f"Your appointment is {say.when(a.start, self._now(), 'en', True)}, with {d.name['en']}.",
        )

    # ---------------------------------------------------------- hand-off and endings

    def _emergency(self) -> Reply:
        self.store.add(Callback(call_id=self.call_id, phone=self.phone, reason="EMERGENCY", created_at=self._naive()))
        return self._r(
            ["यह इमरजेंसी हो सकती है।", "कृपया तुरंत एक सौ बारह पर कॉल कीजिए या नज़दीकी अस्पताल जाइए।", "मैं आपको अभी स्टाफ से जोड़ रही हूँ।"],
            ["This could be an emergency.", "Please call one one two right now, or go to the nearest hospital.",
             "I am connecting you to our staff."],
            handoff=True,
            action="emergency",
        )  # fmt: skip

    def handoff(self, reason: str) -> Reply:
        if self.clinic.reception_staffed(self._now()):
            return self._r(["जी, मैं आपको अभी रिसेप्शन से जोड़ रही हूँ।", "कृपया लाइन पर रहिए।"],
                           ["Sure, I am connecting you to the reception.", "Please stay on the line."],
                           handoff=True, action="handoff")  # fmt: skip
        self.store.add(Callback(call_id=self.call_id, phone=self.phone, reason=reason, created_at=self._naive()))
        return self._anything_else(
            "अभी रिसेप्शन पर कोई नहीं है। मैंने आपका नंबर नोट कर लिया है, क्लिनिक खुलते ही आपको कॉल आ जाएगी।",
            "The reception is closed right now. I have noted your number and someone will call you when we open.",
            action="callback",
        )

    def _goodbye(self) -> Reply:
        self.store.release(self.call_id)
        return self._r(["धन्यवाद, अपना ध्यान रखिए। नमस्ते।"], ["Thank you, take care. Goodbye."], end=True)

    def _naive(self) -> datetime:
        return self._now().replace(tzinfo=None)

    def _message(self, body: str) -> None:
        if self.phone:
            self.store.add(Message(phone=self.phone, body=body, created_at=self._naive()))

    # ---------------------------------------------------------- change or cancel an appointment

    def _start_change(self, flow: str, u: Understanding) -> Reply:
        # A lookup needs the caller's own number: nobody can cancel for someone else by saying a name.
        found = self.store.upcoming(self.phone, self._now())
        if u.doctor:
            found = [a for a in found if a.doctor_id == u.doctor] or found
        if not found:
            return self._r(
                ["इस नंबर से कोई अपॉइंटमेंट नहीं मिला।", "क्या मैं आपको रिसेप्शन से जोड़ दूँ, या नया अपॉइंटमेंट बुक करूँ?"],
                ["I can't find an appointment for this number.", "Shall I connect you to the reception, or book a new one?"],
                "offer_booking",
            )
        self._reset()
        s, a = self.s, found[0]
        d = self.clinic.doctor(a.doctor_id)
        s.flow, s.target, s.doctor, s.name, s.old_day = flow, a.id, a.doctor_id, a.patient, a.start.date()
        if flow == "cancel":
            return self._r(
                [f"{say.when(a.start, self._now(), 'hi', True)}, {d.name['hi']} का अपॉइंटमेंट है।", "क्या इसे कैंसिल कर दूँ?"],
                [f"You have {d.name['en']}, {say.when(a.start, self._now(), 'en', True)}.", "Shall I cancel it?"],
                "confirm_cancel",
            )
        u.doctor = None
        # "kal ka appointment parso kar do": the old day is not the new day
        if u.day == a.start.date():
            u.day = None
        if u.has_when:
            return self._booking_step(u)
        return self._r(
            [f"आपका अपॉइंटमेंट {say.when(a.start, self._now(), 'hi')} का है।", "इसे किस दिन और किस समय कर दूँ?"],
            [f"Your appointment is {say.when(a.start, self._now(), 'en')}.", "What day and time would you like instead?"],
            "day",
        )

    def _cancel_step(self, u: Understanding) -> Reply:
        if u.yes:
            self.store.cancel(self.s.target)
            self._message(f"{self.clinic.name['en']}: your appointment has been cancelled. Call us any time to rebook.")
            self._reset()
            return self._anything_else("ठीक है, अपॉइंटमेंट कैंसिल हो गया।", "Done, your appointment is cancelled.",
                                       action="cancelled")  # fmt: skip
        if u.has_when:
            self.s.flow = "reschedule"
            return self._booking_step(u)
        if u.no:
            self._reset()
            return self._anything_else("ठीक है, अपॉइंटमेंट वैसे ही रहेगा।", "Alright, I have kept your appointment.")
        return self._not_understood()

    # ---------------------------------------------------------- booking

    def _booking_step(self, u: Understanding) -> Reply:
        s = self.s
        if u.lost_hour and (s.day or u.day) and (s.doctor or u.doctor):
            # Ask, never guess: "shaam ko ... baje" must not turn into the first free evening slot.
            self.store.release(self.call_id)
            s.hold = s.held_start = s.at = None
            s.doctor, s.day, s.part, s.offered = u.doctor or s.doctor, u.day or s.day, u.part or s.part, []
            s.misses += 1
            if s.misses >= 3:
                return self.handoff("could not understand the time")
            if s.misses == 2:
                return self._next_question()  # offers two free times: "the first one" is easier to hear than a number
            return self._r(["माफ़ कीजिए, समय ठीक से सुनाई नहीं दिया।", "कितने बजे आना चाहेंगे?"],
                           ["Sorry, I didn't catch the time.", "What time would you like?"], "time")  # fmt: skip
        if s.expect == "confirm" and s.hold:
            changed = u.has_when or (u.doctor and u.doctor != s.doctor) or (u.name and u.name != s.name)
            if u.yes and not changed:
                return self._confirm()
            if u.no and not changed:
                self.store.release(self.call_id)
                s.hold = s.held_start = s.at = None
                return self._r(["ठीक है, नहीं किया।", "क्या बदलना है, दिन, समय या डॉक्टर?"],
                               ["Okay, I have not booked it.", "What should I change, the day, the time or the doctor?"],
                               "change")  # fmt: skip
        if s.expect == "slot" and s.offered:
            pick = self._picked(u)
            if pick:
                s.day, s.at = pick.date(), pick.time()
                return self._advance(u, taken=True)
        if s.expect in {"slot", "day", "time"} and u.yes and not u.has_when and not u.doctor and s.offered:
            # "Haan theek hai" to two choices: take the first. The read-back still lets the caller correct it.
            s.day, s.at = s.offered[0].date(), s.offered[0].time()
            return self._advance(u, taken=True)
        if s.expect == "slot" and u.no and not u.has_when and not u.doctor:
            s.day = s.at = s.part = s.after = s.before = None
            s.offered = []
            return self._r(["कोई बात नहीं।", "आपको कौन सा दिन और समय ठीक रहेगा?"],
                           ["No problem.", "Which day and time would suit you?"], "day")  # fmt: skip
        if s.expect == "change" and not (u.has_when or u.doctor or u.name):
            if "tareekh" in u.tokens or "दिन" in u.tokens or "din" in u.tokens or "day" in u.tokens:
                s.day = None
            elif "doctor" in u.tokens:
                s.doctor = None
            elif not ({"समय", "samay", "टाइम", "time"} & set(u.tokens)):
                return self._not_understood()
            return self._next_question()
        useful = u.has_when or u.doctor or u.name or u.intent in {"book", "reschedule"}
        if not useful:
            return self._not_understood()
        return self._advance(u)

    def _picked(self, u: Understanding) -> datetime | None:
        offered = self.s.offered
        if u.choice is not None and u.choice < len(offered) and not u.at:
            return offered[u.choice]
        if u.day and u.day not in {o.date() for o in offered}:
            return None
        pool = [o for o in offered if not u.day or o.date() == u.day]
        if u.at:
            # "saat baje" answers "11 or 7?" whichever half of the day it was resolved to
            same = [o for o in pool if o.time() == u.at or (o.hour % 12, o.minute) == (u.at.hour % 12, u.at.minute)]
            return same[0] if same else None
        if u.part:
            start, end = PARTS[u.part]
            fits = [o for o in pool if start <= o.time() < end]
            return fits[0] if fits else None
        if u.earliest and pool:
            return pool[0]
        return None

    def _advance(self, u: Understanding, taken: bool = False) -> Reply:
        """Merge what was just said into the frame, then ask for the first missing piece."""
        s = self.s
        s.doctor = u.doctor or s.doctor
        if s.doctor:
            s.misses = 0
        if not taken:
            if u.rejected_day and u.rejected_day == s.day:
                s.day = None
            if u.day:
                s.day = u.day  # the time stays: "nahi, parso" keeps "shaam 5 baje"
            if u.at or u.part or u.after or u.before:
                s.at, s.part, s.after, s.before = u.at, u.part, u.after, u.before
            s.earliest = u.earliest or s.earliest and not u.has_when
        if u.name:
            s.name, s.said_name = roman_name(u.name), u.name
        if s.hold and s.held_start and (s.day, s.at) != (s.held_start.date(), s.held_start.time()) or u.doctor:
            self.store.release(self.call_id)
            s.hold = s.held_start = None
        return self._next_question()

    def _next_question(self) -> Reply:
        s = self.s
        if not s.doctor and s.expect == "doctor":
            s.misses += 1
            if s.misses >= 3:
                return self.handoff("could not tell which doctor")
            hi = ", ".join(d.specialty["hi"] for d in self.clinic.doctors)
            en = ", ".join(f"a {d.specialty['en']}" for d in self.clinic.doctors)
            return self._r([f"हमारे यहाँ {hi} हैं।", "इनमें से किसे दिखाना है?"], [f"We have {en}.", "Which one do you need?"], "doctor")
        if not s.doctor:
            return self._r(["ज़रूर।", "आपको किस तकलीफ के लिए दिखाना है, या किस डॉक्टर से मिलना है?"],
                           ["Sure.", "What is the problem, or which doctor would you like to see?"], "doctor")  # fmt: skip
        d = self.clinic.doctor(s.doctor)
        now = self._now()
        if s.old_day and not s.day and (s.at or s.part or s.after or s.before):
            s.day = s.old_day  # moving an appointment to "6 baje" means the same day
        if not s.day and not s.earliest:
            if s.at or s.part or s.after or s.before:
                hi, en = "किस दिन आना चाहेंगे?", "Which day would you like?"
            else:
                hi, en = "किस दिन और किस समय आना चाहेंगे?", "Which day and time would you like?"
            # Introduce the doctor once, not every time the question comes back.
            known = s.expect == "day"
            return self._r(
                ["जी।" if known else f"जी, {d.name['hi']}, {d.specialty['hi']}।", hi],
                ["Sure." if known else f"Sure, {d.name['en']}, our {d.specialty['en']}.", en],
                "day",
            )

        if s.day and (problem := self._bad_day(d, s.day, now)):
            return problem
        if not s.day:
            today = now.date()
            s.day = today if self.store.free_slots(d, today, now, self.call_id) else self.store.next_day_with_slots(d, today, now)
            if s.day is None:
                return self.handoff("no free slot")
        slots = self.store.free_slots(d, s.day, now, self.call_id)
        if s.at:
            start = datetime.combine(s.day, s.at)
            if start in slots:
                if not s.name:
                    s.held_start = start
                    # Hold it already, so the slot cannot go while the caller spells a name.
                    return self._hold(d, start) or self._ask_name(start)
                return self._hold(d, start) or self._read_back()
            nearest = sorted(sorted(slots, key=lambda t: abs(t - start))[:2])
            return self._offer(d, nearest, "यह समय खाली नहीं है।", "That time is not free.")
        fits = self._filter(slots)
        if not fits:
            return self._offer(d, _spread(slots), "उस समय कोई स्लॉट खाली नहीं है।", "Nothing is free at that time.")
        return self._offer(d, fits[:1] if s.earliest else _spread(fits))

    def _filter(self, slots: list[datetime]) -> list[datetime]:
        s = self.s
        out = slots
        if s.part:
            start, end = PARTS[s.part]
            out = [t for t in out if start <= t.time() < end]
        if s.after:
            out = [t for t in out if t.time() >= s.after]
        if s.before:
            out = [t for t in out if t.time() < s.before]
        return out

    def _bad_day(self, d, day: date, now: datetime) -> Reply | None:
        if day > self.store.last_day(now):
            self.s.day, days = None, self.clinic.booking_window_days
            hindi = say.HINDI_NUMBERS[days] if days < len(say.HINDI_NUMBERS) else days
            return self._r([f"अभी सिर्फ अगले {hindi} दिन तक की बुकिंग हो सकती है।", "इसमें से कौन सा दिन ठीक रहेगा?"],
                           [f"I can only book for the next {say.english_number(days)} days.", "Which day in that period works for you?"], "day")  # fmt: skip
        if self.store.free_slots(d, day, now, self.call_id):
            return None
        closed = not self.clinic.is_open(day)
        other = self.store.next_day_with_slots(d, day, now)
        if other is None:
            return self.handoff("no free slot")
        slots = self._filter(self.store.free_slots(d, other, now, self.call_id)) or self.store.free_slots(
            d, other, now, self.call_id
        )
        name_hi, name_en = say.day_name(day, now.date(), "hi"), say.day_name(day, now.date(), "en")
        self.s.day, self.s.at = other, None
        return self._offer(
            d,
            _spread(slots),
            f"{name_hi} को क्लिनिक बंद है।" if closed else f"{name_hi} को कोई स्लॉट खाली नहीं है।",
            f"The clinic is closed {name_en}." if closed else f"There is nothing free {name_en}.",
        )

    def _offer(self, d, slots: list[datetime], hi: str = "", en: str = "") -> Reply:
        s, now = self.s, self._now()
        s.offered, s.at = slots, None
        day_hi, day_en = say.day_name(slots[0].date(), now.date(), "hi"), say.day_name(slots[0].date(), now.date(), "en")
        times_hi = " या ".join(say.clock(t, "hi") for t in slots)
        times_en = " or ".join(say.clock(t, "en") for t in slots)
        ask_hi = "यह ठीक रहेगा?" if len(slots) == 1 else "कौन सा ठीक रहेगा?"
        ask_en = "Does that work?" if len(slots) == 1 else "Which one works?"
        return self._r(
            [hi, f"{d.name['hi']} के पास {day_hi} {times_hi} खाली है।", ask_hi],
            [en, f"{d.name['en']} is free {day_en} at {times_en}.", ask_en],
            "slot",
        )

    def _hold(self, d, start: datetime) -> Reply | None:
        try:
            self.s.hold, self.s.held_start = self.store.hold(d.id, start, self.call_id, self._now()), start
            return None
        except SlotTaken:
            slots = self.store.free_slots(d, start.date(), self._now(), self.call_id)
            return self._offer(d, _spread(slots), "अभी अभी यह स्लॉट भर गया।", "That slot was just taken.")

    def _ask_name(self, start: datetime) -> Reply:
        return self._r([f"{say.when(start, self._now(), 'hi')} का स्लॉट खाली है।", "मरीज़ का नाम बता दीजिए।"],
                       [f"{say.when(start, self._now(), 'en').capitalize()} is available.", "May I have the patient's name?"],
                       "name")  # fmt: skip

    def _read_back(self) -> Reply:
        s = self.s
        d = self.clinic.doctor(s.doctor)
        return self._r(
            [
                f"तो {s.said_name or s.name} जी, {say.when(s.held_start, self._now(), 'hi', True)}, {d.name['hi']} के साथ।",
                "कन्फर्म कर दूँ?",
            ],
            [f"So, {s.name}, {say.when(s.held_start, self._now(), 'en', True)}, with {d.name['en']}.", "Shall I confirm it?"],
            "confirm",
        )

    def _confirm(self) -> Reply:
        s = self.s
        try:
            a = self.store.confirm(
                s.hold, self.call_id, s.name, self.phone, replaces=s.target if s.flow == "reschedule" else None
            )
        except SlotTaken:
            s.hold = None
            return self._next_question()
        d = self.clinic.doctor(a.doctor_id)
        action = "rescheduled" if s.flow == "reschedule" else "booked"
        self._message(
            f"{self.clinic.name['en']}: {a.patient}, your appointment with {d.name['en'].replace('Doctor', 'Dr.')} is "
            f"{'moved to' if action == 'rescheduled' else 'booked for'} {say.sms_when(a.start)}. Fee Rs {d.fee}. "
            f"Token {a.id}. To change it, call us from this number."
        )
        self._reset()
        return self._anything_else(
            "हो गया! अपॉइंटमेंट कन्फर्म है, डिटेल मैंने मैसेज पर भेज दी है।",
            "Done! Your appointment is confirmed, and I have sent you the details by message.",
            action=action,
        )


def _spread(slots: list[datetime]) -> list[datetime]:
    """Two clearly different choices: the first slot, and the first one in another session or two hours later."""
    if len(slots) < 2:
        return slots
    later = next((t for t in slots if t - slots[0] >= timedelta(hours=2)), slots[1])
    return [slots[0], later]
