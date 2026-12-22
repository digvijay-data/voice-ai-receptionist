"""Files for the static live demo (GitHub Pages): a dashboard snapshot and the recorded calls.

Run `python -m eval.calls` first, then `python scripts/export_demo.py`. Needs ffmpeg.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from receptionist.api import create_app  # noqa: E402
from receptionist.config import Settings, load_clinic  # noqa: E402
from receptionist.demo import simulate  # noqa: E402

OUT = ROOT / "docs/demo"
NOW = datetime(2026, 12, 22, 14, 30)
TICKS = 20  # level readings per second


def snapshot() -> None:
    clinic = load_clinic()
    now = NOW.replace(tzinfo=clinic.tz)
    app = create_app(Settings(database_url="sqlite://", speech="local", brain="rules"), engine=object(), clock=lambda: now)
    simulate(app.state.store, clinic, now)
    client = TestClient(app)
    for name in ("config", "overview", "calls", "callbacks"):
        (OUT / f"{name}.json").write_text(json.dumps(client.get(f"/api/{name}").json(), ensure_ascii=False))
    days = [str((now + timedelta(days=i)).date()) for i in range(-3, 7)]
    schedules = {d: client.get(f"/api/schedule?day={d}").json() for d in days}
    (OUT / "schedules.json").write_text(json.dumps(schedules, ensure_ascii=False))


def levels(pcm: np.ndarray, rate: int) -> list[int]:
    size = rate // TICKS
    blocks = pcm[: len(pcm) // size * size].reshape(-1, size).astype(np.float64) / 32768
    return np.minimum(100, np.sqrt(np.mean(blocks**2, axis=1)) * 320).astype(int).tolist()


def recordings() -> None:
    results = json.loads((ROOT / "eval/results/calls.json").read_text())["calls"]
    entries = []
    for call in results:
        if not call["ok"]:
            continue
        source = ROOT / f"eval/results/audio/{call['id']}.wav"
        with wave.open(str(source)) as f:
            rate, stereo = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16).reshape(-1, 2)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", source, "-b:a", "40k", OUT / f"{call['id']}.mp3"], check=True)
        entries.append({
            "title": call["title"], "seconds": round(len(stereo) / rate, 1), "audio": f"{call['id']}.mp3", "outcome": call["outcome"],
            "metrics": call["server_metrics"], "turns": call["turns"],
            "levels": {"caller": levels(stereo[:, 0], rate), "agent": levels(stereo[:, 1], rate)},
        })  # fmt: skip
    (OUT / "recordings.json").write_text(json.dumps(entries, ensure_ascii=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot()
    recordings()
    print(f"{sum(f.stat().st_size for f in OUT.iterdir()) / 1e6:.1f} MB in {OUT}")
