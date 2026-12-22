"""A simulated caller on a simulated phone line.

It speaks the Twilio Media Streams protocol to the real server over a real WebSocket, in real time, at 8 kHz mu-law
with background noise. Everything is measured here, on the caller's side of the line, because that is what a person
experiences; the server's own numbers are always a little kinder.
"""

from __future__ import annotations

import asyncio
import base64
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import websockets

from receptionist.audio import RATE, mulaw_decode, mulaw_encode, resample, to_float, to_int16

FRAME = RATE // 50  # 20 ms, as on a phone line


def telephone(pcm: np.ndarray) -> np.ndarray:
    """Remove what a phone line removes: a pass through mu-law and back."""
    return mulaw_decode(mulaw_encode(pcm))


def street_noise(n: int, level_db: float, seed: int) -> np.ndarray:
    """Pink-ish noise with slow swells, at a level relative to full scale."""
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum /= np.sqrt(np.arange(1, len(spectrum) + 1))
    noise = np.fft.irfft(spectrum, n)
    noise *= 1 + 0.4 * np.sin(2 * np.pi * np.arange(n) / RATE / 3.7)
    noise /= np.sqrt(np.mean(noise**2))
    return noise * 10 ** (level_db / 20)


@dataclass
class Heard:
    """What the caller experienced."""

    latencies: list[float] = field(default_factory=list)  # end of my words -> first sound of the answer
    stop_times: list[float] = field(default_factory=list)  # start of my interruption -> silence
    nods: int = 0
    nods_that_stopped_agent: int = 0
    unanswered: int = 0
    repeats: int = 0
    closed_by_agent: bool = False
    mine: np.ndarray | None = None
    theirs: np.ndarray | None = None


class Caller:
    def __init__(self, url: str, call_id: str, phone: str, noise_db: float = -45, seed: int = 0):
        self.url, self.call_id, self.phone = url, call_id, phone
        self.noise_db, self.seed = noise_db, seed
        self.out: list[np.ndarray] = []  # queued words
        self.playing_until = 0.0  # when the agent's audio received so far will have been played
        self.agent_started = asyncio.Event()
        self.closed = asyncio.Event()
        self.marks: list[tuple[float, str]] = []
        self.heard = Heard()
        self.first_audio_at: float | None = None
        self.cleared_at: float | None = None
        self.agent_track: list[tuple[float, np.ndarray]] = []
        self.my_track: list[np.ndarray] = []

    async def __aenter__(self):
        self.loop = asyncio.get_running_loop()
        self.ws = await websockets.connect(self.url)
        self.t0 = self.loop.time()
        await self._send("connected", protocol="Call", version="1.0.0")
        await self._send("start", start={"streamSid": "MZ1", "callSid": self.call_id, "customParameters": {"from": self.phone}})
        self.tasks = [asyncio.create_task(self._microphone()), asyncio.create_task(self._earpiece())]
        return self

    async def __aexit__(self, *_):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.ws.close()
        self._mix()

    async def _send(self, event: str, **body) -> None:
        await self.ws.send(json.dumps({"event": event, "streamSid": "MZ1", **body}))

    async def _microphone(self) -> None:
        """Never stops sending, like a real phone: words when there are some, background noise always."""
        noise = street_noise(RATE * 20, self.noise_db, self.seed) * 32767
        n = 0
        try:
            while True:
                words = np.zeros(FRAME)
                if self.out:
                    head = self.out[0]
                    words[: len(head[:FRAME])] = head[:FRAME]
                    self.out[0] = head[FRAME:]
                    if not len(self.out[0]):
                        self.out.pop(0)
                at = n * FRAME % (len(noise) - FRAME)
                frame = np.clip(words + noise[at : at + FRAME], -32768, 32767).astype(np.int16)
                self.my_track.append(frame)
                await self._send("media", media={"payload": base64.b64encode(mulaw_encode(frame)).decode()})
                now = self.loop.time()
                while self.marks and self.marks[0][0] <= now:
                    await self._send("mark", mark={"name": self.marks.pop(0)[1]})
                n += 1
                await asyncio.sleep(max(0, self.t0 + n * 0.02 - self.loop.time()))
        except websockets.ConnectionClosed:
            self.closed.set()

    async def _earpiece(self) -> None:
        try:
            async for text in self.ws:
                message, now = json.loads(text), self.loop.time()
                if message["event"] == "media":
                    pcm = mulaw_decode(base64.b64decode(message["media"]["payload"]))
                    start = max(now, self.playing_until)
                    self.playing_until = start + len(pcm) / RATE
                    self.agent_track.append((start - self.t0, pcm))
                    if self.first_audio_at is None:
                        self.first_audio_at = now
                    self.agent_started.set()
                elif message["event"] == "clear":
                    self.playing_until, self.cleared_at = now, now
                    self.agent_started.clear()  # what comes next is the answer
                    self.first_audio_at = None
                    self.agent_track = [(t, p[: max(0, int((now - self.t0 - t) * RATE))]) for t, p in self.agent_track]
                elif message["event"] == "mark":
                    self.marks.append((self.playing_until, message["mark"]["name"]))
        except websockets.ConnectionClosed:
            pass
        self.closed.set()

    # ---------------------------------------------------------- what a caller does

    @property
    def agent_talking(self) -> bool:
        return self.loop.time() < self.playing_until

    async def listen(self, quiet: float = 0.6, timeout: float = 25) -> bool:
        """Wait until the agent has spoken and then stayed quiet for a moment. False if nothing came."""
        try:
            await asyncio.wait_for(self.agent_started.wait(), timeout)
        except TimeoutError:
            return False
        while self.loop.time() < self.playing_until + quiet and not self.closed.is_set():
            await asyncio.sleep(0.02)
        return True

    async def say(self, pcm: np.ndarray) -> None:
        """Speak, wait for the answer to start, and note how long that took."""
        self.cleared_at = None
        self.agent_started.clear()
        self.first_audio_at = None
        self.out.append(pcm.astype(np.float64))
        while self.out and not self.closed.is_set():
            await asyncio.sleep(0.005)
        stopped = self.loop.time()
        if self.agent_talking and self.cleared_at is None:
            self.agent_started.clear()  # still the old answer: talked over, not yet stopped
            self.first_audio_at = None
        # The answer may only be counted if it began after the last word.
        if self.first_audio_at is None:
            try:
                await asyncio.wait_for(self.agent_started.wait(), 12)
            except TimeoutError:
                self.heard.unanswered += 1
                return
        self.heard.latencies.append((self.first_audio_at - stopped) * 1000)

    async def interrupt(self, pcm: np.ndarray, after: float) -> None:
        """Start talking `after` seconds into the agent's answer."""
        await asyncio.wait_for(self.agent_started.wait(), 12)
        await asyncio.sleep(after)
        if not self.agent_talking:
            await self.say(pcm)
            return
        began = self.loop.time()
        await self.say(pcm)
        if self.cleared_at:
            self.heard.stop_times.append((self.cleared_at - began) * 1000)

    async def nod(self, pcm: np.ndarray, after: float) -> None:
        """'Haan haan' while the agent is talking. A good receptionist keeps going."""
        await asyncio.wait_for(self.agent_started.wait(), 12)
        await asyncio.sleep(after)
        if not self.agent_talking:
            return
        self.cleared_at = None
        self.out.append(pcm.astype(np.float64))
        self.heard.nods += 1
        await self.listen()
        self.heard.nods_that_stopped_agent += self.cleared_at is not None

    def _mix(self) -> None:
        n = sum(map(len, self.my_track))
        mine = np.concatenate(self.my_track) if self.my_track else np.zeros(0, np.int16)
        theirs = np.zeros(n + RATE * 5, np.int32)
        for t, pcm in self.agent_track:
            at = int(t * RATE)
            end = min(len(theirs), at + len(pcm))
            theirs[at:end] = pcm[: end - at]
        self.heard.mine, self.heard.theirs = mine, theirs[:n].astype(np.int16)


def trim(pcm: np.ndarray, threshold: float = 0.015) -> np.ndarray:
    """Cut silence at both ends, so "end of my words" is really the end of my words."""
    loud = np.flatnonzero(np.abs(to_float(pcm)) > threshold)
    return pcm[loud[0] : loud[-1] + 1] if len(loud) else pcm


def save_stereo(path: Path, heard: Heard, rate: int = RATE) -> None:
    """Caller on the left, receptionist on the right."""
    left, right = (to_int16(resample(to_float(x), RATE, rate)) for x in (heard.mine, heard.theirs))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.stack([left, right], 1).tobytes())
