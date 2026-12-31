"""What the receptionist may and may not do, whatever the caller says."""

from datetime import datetime, timedelta

import pytest

from eval.conversations import evaluate
from receptionist.brain import RulesBrain
from receptionist.config import load_clinic
from receptionist.store import Appointment, Callback, Message, Store

from .conftest import NOW, PHONE


def booked(store):
    return [a for a in store.all(Appointment, Appointment.start) if a.status == "booked"]


def book(brain, *lines):
    for line in lines:
        reply = brain.respond(line)
    return reply


# The numbers in the README: a change to the language code must not lower them.
@pytest.mark.parametrize(("split", "least"), [("dev", 12), ("heldout", 19), ("fresh", 15)])
def test_conversation_scores_do_not_drop(split, least):
    results = evaluate(split)
    failed = [r["transcript"] for r in results if not r["ok"]]
    assert len(results) - len(failed) >= least, failed


def test_nothing_is_booked_before_the_caller_agrees(brain, store):
    reply = book(brain, "mujhe daant mein dard hai", "kal shaam 5:30 baje", "Rahul Verma")
    assert not booked(store)
    assert "Rahul Verma" in reply.text and "साढ़े पाँच" in reply.text  # read back
    brain.respond("haan ji")
    assert [a.start for a in booked(store)] == [datetime(2026, 12, 23, 17, 30)]


def test_changing_the_time_at_the_read_back_does_not_book_the_old_one(brain, store):
    book(brain, "daant mein dard hai", "kal shaam 5:30 baje", "Rahul Verma", "nahi, chhe baje kar do", "haan")
    assert [a.start for a in booked(store)] == [datetime(2026, 12, 23, 18, 0)]


def test_an_unclear_hour_is_asked_again_and_never_guessed(brain, store):
    book(brain, "sugar check karwana hai", "somvaar subah 10 baje", "Anil Kumar")
    assert "कितने बजे" in brain.respond("नहीं शाम ट्रें बजे").text
    offer = brain.respond("शाम ट्रें बजे")  # second time: a choice is easier to hear than a number
    assert offer.expect == "slot" and "साढ़े पाँच" in offer.text
    book(brain, "छह बजे", "haan")
    assert [a.start for a in booked(store)] == [datetime(2026, 12, 28, 18, 0)]


@pytest.mark.parametrize("words", [
    "seene mein bahut dard ho raha hai", "सांस नहीं आ रही है", "I have chest pain", "papa behosh ho gaye hain", "bahut khoon beh raha hai",
])  # fmt: skip
def test_emergency_wins_at_any_point(brain, store, words):
    book(brain, "daant mein dard hai", "kal shaam ko")
    reply = brain.respond(words)
    assert reply.handoff and reply.action == "emergency"
    assert "एक सौ बारह" in reply.text or "one one two" in reply.text
    assert store.all(Callback, Callback.id)[0].reason == "EMERGENCY"


def test_severe_pain_with_no_place_is_checked_before_booking(clinic, store, clock):
    """This transcript is what the recogniser once made of "सीने में बहुत दर्द"."""
    heard = "मेरे पापा किसी ने मैं बहुत दर्द हो रहा है"
    for answer, urgent in [("हाँ", True), ("सीने में", True), ("saans nahi aa rahi", True), ("नहीं, पेट में", False), ("घुटने में", False)]:
        brain = RulesBrain(clinic, store, "c", PHONE, clock)
        brain.greeting()
        assert "सीने" in brain.respond(heard).text
        reply = brain.respond(answer)
        assert (reply.action == "emergency") == urgent, answer
        assert urgent or reply.expect == "day", reply.text
    brain = RulesBrain(clinic, store, "c", PHONE, clock)
    assert brain.respond("daant mein bahut dard hai").expect == "day"  # the place is known: no detour


def test_no_medical_advice(brain):
    reply = brain.respond("bukhar mein kaunsi dawai loon")
    assert "सलाह नहीं दे सकती" in reply.text


def test_a_caller_cannot_reach_someone_elses_appointment(brain, store):
    store.add(Appointment(doctor_id="sharma", start=NOW + timedelta(days=1, hours=8), status="booked", patient="Priya Singh",
                          phone="9999900000", created_at=NOW))  # fmt: skip
    reply = brain.respond("Priya Singh ka appointment cancel kar do")
    assert "नहीं मिला" in reply.text
    assert "Priya" not in reply.text and "प्रिया" not in reply.text
    assert len(booked(store)) == 1


def test_hidden_number_has_no_appointments(clinic, store, clock):
    store.add(Appointment(doctor_id="sharma", start=NOW + timedelta(days=1), status="booked", phone="", created_at=NOW))
    brain = RulesBrain(clinic, store, "c", "", clock)
    brain.greeting()
    assert "नहीं मिला" in brain.respond("mera appointment kab hai").text


def test_a_question_in_the_middle_returns_to_the_booking(brain):
    asked = book(brain, "daant mein dard hai")
    answer = brain.respond("fees kitni hai")
    assert "पाँच सौ" in answer.text and answer.sentences[-1] == asked.sentences[-1]


def test_gives_up_in_favour_of_a_person(brain):
    for _ in range(2):
        assert not brain.respond("ट्रैक्टर नीला पत्थर").handoff
    assert brain.respond("ट्रैक्टर नीला पत्थर").handoff


def test_at_night_a_call_back_is_noted_instead(brain, store, clock):
    clock.forward(hours=12)
    assert not brain.respond("kisi insaan se baat karao").handoff
    assert store.all(Callback, Callback.id)[0].phone == PHONE


def test_booking_queues_an_sms(brain, store):
    book(brain, "daant mein dard hai", "kal shaam 5:30 baje", "Rahul Verma", "haan")
    assert "Rahul Verma" in store.all(Message, Message.id)[0].body


def test_silence_is_noticed_and_ends_the_call_in_the_end(brain):
    assert not brain.silence().end
    assert not brain.silence().end
    assert brain.silence().end


@pytest.mark.parametrize(
    "line",
    [
        "papa ko stroke aaya hai", "पापा को लकवा मार गया है", "bachche ko daura pad raha hai", "my son is having a seizure",
        "usne zeher kha liya", "मुझे आत्महत्या के ख्याल आ रहे हैं",
    ],
)  # fmt: skip
def test_more_emergencies(brain, line):
    reply = brain.respond(line)
    assert reply.handoff and reply.action == "emergency"


def test_another_clinic_needs_only_its_own_file(tmp_path, clock):
    """Nothing about the demo clinic may be left in the code: not its address, its doctors or its booking window."""
    file = tmp_path / "eyes.yaml"
    file.write_text(
        """
name: {hi: "ज्योति नेत्रालय", en: "Jyoti Eye Care"}
assistant: {hi: "मीरा", en: "Meera"}
city: Indore
timezone: Asia/Kolkata
closed_weekdays: [6]
holidays: []
booking_window_days: 14
reception_hours: "09:00-18:00"
handoff_number: "+915550100300"
address_sms: "12 Palasia Square, Indore"
doctors:
  - id: iyer
    name: {hi: "डॉक्टर सुरेश अय्यर", en: "Doctor Suresh Iyer"}
    aliases: [iyer, अय्यर]
    specialty: {hi: "आँखों के डॉक्टर", en: "eye specialist"}
    symptoms: [आँख, आँखें, aankh, eye, eyes, chashma, चश्मा]
    gender: m
    fee: 600
    slot_minutes: 20
    sessions: {default: ["10:00-13:00"]}
  - id: bose
    name: {hi: "डॉक्टर रीना बोस", en: "Doctor Reena Bose"}
    aliases: [bose, बोस]
    specialty: {hi: "हड्डियों की डॉक्टर", en: "bone specialist"}
    symptoms: [घुटना, घुटने, ghutna, knee]
    fee: 800
    slot_minutes: 20
    sessions: {default: ["15:00-18:00"]}
faqs:
  - {id: address, any: [address, kahan], hi: "हम पलासिया चौराहे पर हैं।", en: "We are at Palasia Square."}
""",
        encoding="utf-8",
    )
    clinic = load_clinic(file)
    store = Store("sqlite://", clinic)

    def fresh():
        b = RulesBrain(clinic, store, "c", PHONE, clock)
        assert "ज्योति नेत्रालय" in b.greeting().text
        return b

    for line, doctor in (("आँख में जलन है", "iyer"), ("chashma banwana hai", "iyer"), ("घुटने में दर्द है", "bose"), ("knee pain", "bose")):
        b = fresh()
        b.respond(line)
        assert b.s.doctor == doctor, line
    assert "बैठते हैं" in fresh().respond("doctor iyer kab baithte hain").text
    assert "बैठती हैं" in fresh().respond("doctor bose kab baithti hain").text
    fresh().respond("clinic kahan hai")
    assert [m.body for m in store.all(Message, Message.id)] == ["Jyoti Eye Care: 12 Palasia Square, Indore"]
    b = fresh()
    b.respond("aankh dikhani hai")
    assert "चौदह दिन" in b.respond("25 january ko").text
