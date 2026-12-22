"""Two simulated weeks of calls, so the dashboard has something to show: python -m receptionist.demo

Every call runs through the real dialogue engine and calendar; only the callers are invented. Durations are
estimated from the length of the words, and no latency is recorded because nothing was spoken.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from .brain import RulesBrain
from .config import Clinic, Settings, load_clinic
from .store import Appointment, Call, Store

NAMES = (
    "Rahul Verma,Priya Singh,Imran Khan,Sunita Yadav,Anil Kumar,Ayesha Siddiqui,Deepak Joshi,Meena Gupta,Vikas Dubey,Pooja Mishra,"
    "Farhan Ali,Kavya Nair,Suresh Pal,Neha Tiwari,Harpreet Kaur,Mohan Lal,Shalini Rastogi,Arif Ansari,Ritu Saxena,Gaurav Bisht,"
    "David Fernandes,Lata Chauhan,Om Prakash,Tanvi Agarwal,Yusuf Qureshi,Kiran Rawat,Rohit Shukla,Nisha Pandey,Manoj Tripathi,Zoya Rizvi"
).split(",")
PROBLEMS = [
    ("daant mein dard hai", "I have a toothache"), ("scaling karwani hai", "I need a dental cleaning"),
    ("doctor sharma se milna hai", "I want to see Doctor Sharma"), ("chehre par pimple ho gaye hain", "I have acne on my skin"),
    ("doctor mehta ko dikhana hai", "I need an appointment with Doctor Mehta"), ("bukhar hai do din se", "I have fever"),
    ("khansi aur jukam hai", "I have a cough and cold"), ("sugar check karwana hai", "I want a sugar checkup"),
    ("pet mein dard hai", "I have stomach pain"),
]  # fmt: skip
DAYS = [
    ("kal", "tomorrow"),
    ("parso", "day after tomorrow"),
    ("aaj", "today"),
    ("shanivaar ko", "Saturday"),
    ("somvaar ko", "Monday"),
]
PARTS = [("subah", "morning"), ("shaam ko", "evening"), ("", "")]
QUESTIONS = [
    ("fees kitni hai", "how much is the fee"), ("clinic kahan hai", "where is the clinic"), ("parking hai kya", "is there parking"),
    ("kitne baje tak khula hai", "when are you open"), ("card chalega kya", "can I pay by card"),
]  # fmt: skip
# Share of calls per hour. Phones ring before opening, at lunch and after closing too.
HOURS = {8: 4, 9: 9, 10: 13, 11: 12, 12: 8, 13: 5, 14: 4, 15: 5, 16: 7, 17: 10, 18: 11, 19: 8, 20: 6, 21: 5, 22: 2}


def script(rng: random.Random, name: str, has_appointment: bool) -> list[str]:
    lang = rng.random() < 0.18
    pick = lambda options: rng.choice(options)[lang]  # noqa: E731
    yes, bye = ("yes please", "no, thank you") if lang else ("haan ji", "nahi, dhanyavaad")
    roll = rng.random()
    if roll < 0.012:
        return ["seene mein bahut dard ho raha hai"]
    if roll < 0.06:
        return ["I want to talk to someone please" if lang else "kisi insaan se baat karao", bye]
    if roll < 0.17:
        return [pick(QUESTIONS), pick(QUESTIONS), bye]
    if has_appointment and roll < 0.75:
        if roll < 0.35:
            return ["cancel my appointment" if lang else "appointment cancel karna hai", yes, bye]
        if roll < 0.5:
            return ["when is my appointment" if lang else "mera appointment kab hai", bye]
        when = f"{pick(DAYS)} {pick(PARTS)}"
        return [
            "I need to change my appointment" if lang else "appointment badalna hai",
            when,
            "the first one" if lang else "pehla wala",
            yes,
            bye,
        ]
    lines = [pick(PROBLEMS), f"{pick(DAYS)} {pick(PARTS)}".strip()]
    if rng.random() < 0.25:
        lines.append(pick(QUESTIONS))
    if roll > 0.95:  # hangs up half way
        return lines
    lines.append(rng.choice(["the first one", "the second one"] if lang else ["pehla wala", "doosra wala"]))
    lines.append(f"my name is {name}" if lang else f"mera naam {name} hai")
    if rng.random() < 0.12:
        lines.append("no, the day after tomorrow" if lang else "nahi, parso kar do")
        lines.append("the first one" if lang else "pehla wala")
    return [*lines, yes, bye]


def simulate(store: Store, clinic: Clinic, now: datetime, days: int = 14, seed: int = 7) -> int:
    rng, made = random.Random(seed), 0
    people = {name: f"9{rng.randrange(10**8, 10**9)}" for name in NAMES}
    for back in range(days - 1, -1, -1):
        day = now - timedelta(days=back)
        count = rng.randint(9, 14) if clinic.is_open(day.date()) else rng.randint(3, 6)
        times = sorted((rng.choices(list(HOURS), HOURS.values())[0], rng.randrange(60), rng.randrange(60)) for _ in range(count))
        for h, m, s in times:
            at = day.replace(hour=h, minute=m, second=s, microsecond=0)
            if at >= now:
                break
            name = rng.choice(NAMES)
            made += 1
            _call(store, clinic, rng, f"sim-{made:04}", name, people[name], at)
    _front_desk(store, clinic, rng, now, people)
    return made


def _front_desk(store: Store, clinic: Clinic, rng: random.Random, now: datetime, people: dict[str, str]) -> None:
    """Appointments the staff entered themselves: the voice agent shares the calendar with people."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for ahead in range(6):
        for doctor in clinic.doctors:
            for start in store.free_slots(doctor, now.date() + timedelta(days=ahead), midnight):
                if rng.random() < 0.35 - 0.05 * ahead:
                    name = rng.choice(NAMES)
                    store.add(Appointment(doctor_id=doctor.id, start=start, status="booked", patient=name, phone=people[name],
                                          source="desk", created_at=midnight.replace(tzinfo=None)))  # fmt: skip


def _call(store: Store, clinic: Clinic, rng: random.Random, call_id: str, name: str, phone: str, at: datetime) -> None:
    seconds = 0.0
    brain = RulesBrain(clinic, store, call_id, phone, lambda: at + timedelta(seconds=seconds))
    reply = brain.greeting()
    turns = [{"who": "agent", "text": reply.text, "at": 0}]
    seconds += len(reply.text) / 13
    for line in script(rng, name, bool(store.upcoming(phone, at))):
        seconds += 1 + len(line) / 13
        turns.append({"who": "caller", "text": line, "at": round(seconds)})
        reply = brain.respond(line)
        turns.append({"who": "agent", "text": reply.text, "at": round(seconds + 1)})
        seconds += 1 + len(reply.text) / 13
        if reply.end or reply.handoff:
            break
    store.release(call_id)
    actions = brain.s.actions
    outcome = next((a for a in ("emergency", "handoff") if a in actions), actions[-1] if actions else None)
    if outcome is None:
        outcome = "answered" if reply.end else "abandoned"
    store.save_call(id=call_id, phone=phone, channel="simulated", started_at=at.replace(tzinfo=None), seconds=round(seconds),
                    lang=brain.s.lang, outcome=outcome, turns=turns, metrics={})  # fmt: skip


if __name__ == "__main__":
    settings = Settings()
    clinic = load_clinic(settings.clinic_file)
    store = Store(settings.database_url, clinic)
    if store.all(Call, Call.started_at, 1) or store.all(Appointment, Appointment.start, 1):
        raise SystemExit("The database already has calls. Use an empty DATABASE_URL for the demo.")
    print(simulate(store, clinic, datetime.now(clinic.tz)), "simulated calls written to", settings.database_url)
