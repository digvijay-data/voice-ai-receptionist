"""Does it understand what it hears? Each sentence is spoken by two voices, sent through 8 kHz mu-law with noise, and
scored on meaning: a transcript with a wrong letter is fine, a wrong day is not.

Compares three recognisers: the fast draft alone, the accurate model alone, and the cascade the receptionist uses.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import yaml

from receptionist.audio import RATE, resample, to_float
from receptionist.config import Settings, load_clinic
from receptionist.nlu import certainty, understand
from receptionist.speech.local import LocalEngine, load_voice, synthesize

from .caller import street_noise, telephone, trim

VOICES = ["vits-piper-hi_IN-pratham-medium", "vits-piper-hi_IN-rohan-medium"]
NOW = datetime(2026, 12, 22, 10, 0)


def noisy(pcm: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    level = 20 * np.log10(np.sqrt(np.mean(to_float(pcm) ** 2)) + 1e-9) - snr_db
    pad = np.zeros(RATE // 5, np.int16)
    pcm = np.concatenate([pad, pcm, pad])
    mixed = pcm + street_noise(len(pcm), level, seed) * 32767
    return telephone(np.clip(mixed, -32768, 32767).astype(np.int16))


def correct(u, want: dict) -> bool:
    for key, value in want.items():
        got = getattr(u, key)
        if key == "at" and got:
            got = f"{got:%H:%M}"
        if key == "day" and isinstance(value, str):
            value = date.fromisoformat(value)
        if got != value:
            return False
    return True


def evaluate(snr_db: float = 15) -> dict:
    clinic, engine = load_clinic(), LocalEngine(Settings().models_dir)
    cases = yaml.safe_load((Path(__file__).parent / "utterances.yaml").read_text(encoding="utf-8"))
    rows = []
    for v, name in enumerate(VOICES):
        voice = load_voice(Settings().models_dir, name)
        for i, case in enumerate(cases):
            pcm = noisy(trim(synthesize(voice, case["say"])), snr_db, seed=i + 100 * v)
            audio, expect = resample(to_float(pcm), RATE, 16000), case.get("expect")
            t0 = time.perf_counter()
            draft = engine.draft(audio)
            t1 = time.perf_counter()
            full = engine.recognise(audio)
            t2 = time.perf_counter()
            u_draft, u_full = (understand(t, clinic, NOW, expect) for t in (draft, full))
            sure, second = certainty(u_draft, clinic, expect), certainty(u_full, clinic, expect)
            clear = sure >= 1
            rows.append({
                "say": case["say"], "voice": name.split("-")[3], "draft": draft, "accurate": full, "draft_used": clear,
                "draft_ok": correct(u_draft, case["want"]), "accurate_ok": correct(u_full, case["want"]),
                "cascade_ok": correct(u_draft if clear or sure > second else u_full, case["want"]),
                "draft_ms": (t1 - t0) * 1000, "accurate_ms": (t2 - t1) * 1000,
                "cascade_ms": (t1 - t0) * 1000 + (0 if clear else (t2 - t1) * 1000),
            })  # fmt: skip
    summary = {"snr_db": snr_db, "n": len(rows), "drafts_used": round(np.mean([r["draft_used"] for r in rows]), 3)}
    for kind in ("draft", "accurate", "cascade"):
        ms = [r[f"{kind}_ms"] for r in rows]
        summary[kind] = {
            "understood": round(float(np.mean([r[f"{kind}_ok"] for r in rows])), 3),
            "p50_ms": round(float(np.percentile(ms, 50))),
            "p95_ms": round(float(np.percentile(ms, 95))),
        }
    summary["wrong_but_sure"] = sum(r["draft_used"] and not r["draft_ok"] for r in rows)
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    import sys

    result = evaluate(float(sys.argv[1]) if len(sys.argv) > 1 else 15)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"speech_{result['summary']['snr_db']:.0f}db.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result["summary"], indent=1))
    for r in result["rows"]:
        if not r["cascade_ok"]:
            print(
                "MISSED",
                r["say"],
                "|",
                r["voice"],
                "| draft:",
                r["draft"],
                "| accurate:",
                r["accurate"],
                "| used draft:",
                r["draft_used"],
            )
