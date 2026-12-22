"""Does the receptionist finish the job? Text conversations scored on the final state of the database."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import yaml

from receptionist.brain import RulesBrain
from receptionist.config import load_clinic
from receptionist.store import Appointment, Store

NOW = datetime(2026, 12, 22, 10, 0)
PHONE = "9811100001"


def parse(text: str) -> tuple[str, datetime, str]:
    doctor, day, clock, patient = text.split(" ", 3)
    return doctor, datetime.fromisoformat(f"{day} {clock}"), patient


def run(case: dict) -> dict:
    clinic = load_clinic()
    store = Store("sqlite://", clinic)
    now = NOW.replace(tzinfo=clinic.tz)
    if case.get("existing"):
        doctor, start, patient = parse(case["existing"])
        store.add(Appointment(doctor_id=doctor, start=start, status="booked", patient=patient, phone=PHONE,
                              created_at=NOW - timedelta(days=2)))  # fmt: skip
    brain = RulesBrain(clinic, store, "eval", PHONE, lambda: now)
    transcript = [("agent", brain.greeting().text)]
    for line in case["say"]:
        reply = brain.respond(line)
        transcript += [("caller", line), ("agent", reply.text)]
        if reply.end or reply.handoff:
            break
    booked = [
        f"{a.doctor_id} {a.start:%Y-%m-%d %H:%M} {a.patient}"
        for a in store.all(Appointment, Appointment.start)
        if a.status == "booked"
    ]
    outcome = brain.s.actions[-1] if brain.s.actions else "none"
    ok = booked == case["want"]["booked"] and outcome == case["want"]["outcome"]
    return {"ok": ok, "booked": booked, "outcome": outcome, "want": case["want"], "transcript": transcript}


def evaluate(split: str) -> list[dict]:
    cases = yaml.safe_load((Path(__file__).parent / "conversations.yaml").read_text(encoding="utf-8"))[split]
    return [run(c) for c in cases]


if __name__ == "__main__":
    for split in ("dev", "heldout", "fresh"):
        results = evaluate(split)
        print(f"{split}: {sum(r['ok'] for r in results)}/{len(results)} tasks completed correctly")
        for r in results:
            if not r["ok"]:
                print("  FAILED: want", r["want"], "got", r["booked"], r["outcome"])
                for who, text in r["transcript"]:
                    print(f"    {who:6} {text}")
