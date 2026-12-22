"""Whole calls, spoken, in real time, through the real server: python -m eval.calls [ids...]

Reports what a caller would notice: was the job done, how long until the answer started, how fast the agent stopped
when interrupted, and whether it wrongly stopped for a nod.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import uvicorn
import yaml

from receptionist.api import create_app
from receptionist.audio import to_float
from receptionist.config import Settings, load_clinic
from receptionist.speech.local import LocalEngine, load_voice, synthesize
from receptionist.store import Appointment, Call

from .caller import Caller, save_stereo, telephone, trim

RESULTS = Path(__file__).parent / "results"
SORRY = ("ठीक से सुनाई नहीं दिया", "समझ नहीं पाई", "didn't")
NOW = datetime(2026, 12, 22, 10, 0)
PHONE = "+919811100001"


async def run_call(case: dict, engine: LocalEngine, voices: dict, snr_db: float, audio: Path | None, seed: int) -> dict:
    clinic, began = load_clinic(), time.monotonic()
    clock = lambda: NOW.replace(tzinfo=clinic.tz) + timedelta(seconds=time.monotonic() - began)  # noqa: E731
    app = create_app(Settings(database_url="sqlite://"), engine=engine, clock=clock)
    store = app.state.store
    if case.get("existing"):
        doctor, day, at, patient = case["existing"].split(" ", 3)
        store.add(Appointment(doctor_id=doctor, start=datetime.fromisoformat(f"{day} {at}"), status="booked",
                              patient=patient, phone=PHONE[-10:], created_at=NOW))  # fmt: skip
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)

    voice = voices[case["voice"]]
    speech = [telephone(trim(synthesize(voice, next(iter(s.values()))))) for s in case["steps"]]
    level = float(np.mean([20 * np.log10(np.sqrt(np.mean(to_float(p) ** 2))) for p in speech]))
    async with Caller(f"ws://127.0.0.1:{port}/twilio/stream", case["id"], PHONE, level - snr_db, seed) as caller:
        for n, (step, pcm) in enumerate(zip(case["steps"], speech, strict=True)):
            if caller.closed.is_set():
                break
            following = case["steps"][n + 1] if n + 1 < len(case["steps"]) else {}
            if "nod" in step:
                await caller.nod(pcm, step["after"])
            elif "interrupt" in step:
                await caller.interrupt(pcm, step["after"])
            else:
                await caller.listen()
                await caller.say(pcm)
            # A person who is told "sorry, I didn't catch that", or is asked again for something already said, says it
            # again. Without this, one lost word would fail a call that any real caller would rescue.
            for _ in range(0 if "nod" in following or "interrupt" in following else 2):
                await caller.listen()
                session = app.state.calls.get(case["id"])
                last = session.turns[-1]["text"] if session else ""
                lost = next((i for i, s in enumerate(case["steps"][: n + 1]) if s.get("answers", "-") in last), None)
                if lost is None and not any(x in last for x in SORRY):
                    break
                caller.heard.repeats += 1
                await caller.say(speech[n if lost is None else lost])
        try:
            await asyncio.wait_for(caller.closed.wait(), 14)
            caller.heard.closed_by_agent = True
        except TimeoutError:
            pass
    await asyncio.sleep(0.2)
    call = store.all(Call, Call.started_at)[0]
    booked = [
        f"{a.doctor_id} {a.start:%Y-%m-%d %H:%M}" for a in store.all(Appointment, Appointment.start) if a.status == "booked"
    ]
    names = [a.patient for a in store.all(Appointment, Appointment.start) if a.status == "booked"]
    server.should_exit = True
    await serving
    h = caller.heard
    if audio:
        audio.mkdir(parents=True, exist_ok=True)
        save_stereo(audio / f"{case['id']}.wav", h)
    return {
        "id": case["id"], "title": case["title"], "ok": booked == case["want"]["booked"] and call.outcome == case["want"]["outcome"],
        "booked": booked, "names": names, "outcome": call.outcome, "want": case["want"], "seconds": call.seconds,
        "latencies_ms": [round(x) for x in h.latencies], "stop_ms": [round(x) for x in h.stop_times], "nods": h.nods,
        "nods_that_stopped_agent": h.nods_that_stopped_agent, "unanswered": h.unanswered, "repeats": h.repeats, "turns": call.turns,
        "server_metrics": call.metrics,
    }  # fmt: skip


def summarise(results: list[dict], snr_db: float) -> dict:
    latencies = [x for r in results for x in r["latencies_ms"]]
    stops = [x for r in results for x in r["stop_ms"]]
    return {
        "calls": len(results), "snr_db": snr_db, "tasks_completed": sum(r["ok"] for r in results), "answers": len(latencies),
        "latency_p50_ms": round(float(np.percentile(latencies, 50))), "latency_p95_ms": round(float(np.percentile(latencies, 95))),
        "interruptions": len(stops), "stop_median_ms": round(float(np.median(stops))) if stops else None,
        "nods": sum(r["nods"] for r in results), "nods_that_stopped_agent": sum(r["nods_that_stopped_agent"] for r in results),
        "repeats": sum(r["repeats"] for r in results),
        "unanswered": sum(r["unanswered"] for r in results),
    }  # fmt: skip


async def main(ids: list[str], snr_db: float = 20) -> None:
    cases = yaml.safe_load((Path(__file__).parent / "calls.yaml").read_text(encoding="utf-8"))
    cases = [c for c in cases if not ids or c["id"] in ids]
    models = Settings().models_dir
    engine = LocalEngine(models)
    voices = {name: load_voice(models, name) for name in {c["voice"] for c in cases}}
    results = []
    for i, case in enumerate(cases):
        r = await asyncio.wait_for(run_call(case, engine, voices, snr_db, RESULTS / "audio", seed=i), 150)
        results.append(r)
        print("OK  " if r["ok"] else "FAIL", r["id"], r["outcome"], r["booked"], r["names"], "latency", r["latencies_ms"],
              "stop", r["stop_ms"], "nods", f"{r['nods_that_stopped_agent']}/{r['nods']}", flush=True)  # fmt: skip
        if not r["ok"]:
            for t in r["turns"]:
                print(f"     {t['at']:5} {t['who']:6} {t['text']}")
    summary = summarise(results, snr_db)
    print(json.dumps(summary, indent=1))
    if not ids:
        (RESULTS / "calls.json").write_text(json.dumps({"summary": summary, "calls": results}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
