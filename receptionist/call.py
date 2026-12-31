"""One phone call: audio in, audio out, and everything that happens between."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Protocol

import numpy as np

from .audio import RATE
from .speech.base import Engine
from .store import Store
from .turns import INTERRUPT_MS, SILENCE_MS, Turn, silence_needed

log = logging.getLogger(__name__)
CHUNK = RATE // 10  # 100 ms
AHEAD = 0.2  # never more than this many seconds of audio at the phone company, so stopping is instant
PREROLL = 25  # packets (500 ms) kept from before the detector fired, so the first syllable is not lost


class Line(Protocol):
    """The caller's end: Twilio, Exotel or a browser."""

    async def play(self, pcm: np.ndarray) -> None: ...
    async def clear(self) -> None: ...
    async def finish(self, transfer: bool) -> None: ...


class Voice:
    """Plays sentences at the speed of speech and knows how much of them the caller has heard."""

    def __init__(self, line: Line, speaker, on_first: Callable[[], None], on_sentence: Callable[[str], Awaitable[None]]):
        self.line, self.speaker = line, speaker
        self.on_first, self.on_sentence = on_first, on_sentence
        self.clock = asyncio.get_running_loop().time
        self.ends_at = 0.0
        self.sentence = ""
        self.heard: list[str] = []
        self.busy = False

    @property
    def playing(self) -> bool:
        return self.busy or self.clock() < self.ends_at

    async def say(self, sentences, lang: str) -> None:
        """Synthesise the next sentence while the current one plays."""
        self.busy, self.heard, self.sentence = True, [], ""
        queue: asyncio.Queue = asyncio.Queue(maxsize=4)

        async def synthesise() -> None:
            try:
                async for text in sentences:
                    await queue.put(text)
                    async for pcm in self.speaker.speak(text, lang() if callable(lang) else lang):
                        await queue.put(pcm)
                await queue.put(None)
            except Exception as e:  # handed to the playing side, which owns the error
                await queue.put(e)

        maker = asyncio.create_task(synthesise())
        first = True
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, str):
                    if self.sentence:
                        self.heard.append(self.sentence)
                    self.sentence = item
                    await self.on_sentence(item)
                    continue
                for i in range(0, len(item), CHUNK):
                    await asyncio.sleep(max(0.0, self.ends_at - self.clock() - AHEAD))
                    chunk = item[i : i + CHUNK]
                    if len(chunk) < CHUNK:
                        chunk = np.pad(chunk, (0, CHUNK - len(chunk)))
                    self.ends_at = max(self.ends_at, self.clock()) + len(chunk) / RATE
                    await self.line.play(chunk)
                    if first:
                        self.on_first()
                        first = False
            await asyncio.sleep(max(0.0, self.ends_at - self.clock()))
            self.heard.append(self.sentence)
        finally:
            maker.cancel()
            self.busy = False

    async def stop(self) -> None:
        self.ends_at = 0.0
        await self.line.clear()


class CallSession:
    def __init__(self, *, call_id: str, phone: str, channel: str, line: Line, brain, engine: Engine, store: Store,
                 clock: Callable[[], datetime], on_event: Callable[[dict], Awaitable[None]] | None = None,
                 max_seconds: float = 600):  # fmt: skip
        self.call_id, self.phone, self.channel = call_id, phone, channel
        self.line, self.brain, self.store, self.clock = line, brain, store, clock
        self.emit = on_event or _nothing
        self.vad = engine.voice_activity()
        self.listener, self.speaker = engine.listener(), engine.speaker()
        self.turn = Turn(self.vad.lag_ms)
        self.loop = asyncio.get_running_loop()
        self.voice = Voice(line, self.speaker, self._first_audio, self._on_sentence)
        self.preroll: deque[np.ndarray] = deque(maxlen=PREROLL)
        self.guess: asyncio.Task | None = None  # speculative transcription of the current turn
        self.reply_task: asyncio.Task | None = None
        self.turns: list[dict] = []
        self.counts = {"interruptions": 0, "backchannels": 0, "discarded_guesses": 0, "speech_errors": 0}
        self.latency: list[float] = []
        self.caller_stopped = 0.0
        self.idle_ms = 0.0
        self.started = clock()
        self.t0 = self.loop.time()
        self._ending = False
        self.waiting = False  # a caller's turn is unanswered: the next audio out stops the latency clock
        self.over = False
        self.max_seconds = max_seconds
        self.outcome = "abandoned"
        self.done = asyncio.Event()

    # ---------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self._save("in_progress")
        await self.emit({"type": "call", "id": self.call_id, "phone": mask(self.phone), "channel": self.channel})
        self._reply_with(self.brain.greeting())

    async def close(self) -> None:
        """The line is gone, whoever hung up."""
        if self.done.is_set():
            return
        self.over = True
        self.done.set()
        for task in (self.guess, self.reply_task):
            if task and task is not asyncio.current_task():
                task.cancel()
        self.store.release(self.call_id)
        await asyncio.gather(self.listener.close(), self.speaker.close(), return_exceptions=True)
        self._settle()
        await self.emit({"type": "ended", "outcome": self.outcome, "metrics": self.metrics()})

    def _settle(self) -> None:
        actions = self.brain.s.actions
        if actions:
            self.outcome = next((a for a in ("emergency", "handoff") if a in actions), actions[-1])
        elif len(self.turns) > 2:
            self.outcome = "answered"
        self._save(self.outcome)

    def _save(self, outcome: str) -> None:
        self.store.save_call(
            id=self.call_id, phone=self.phone, channel=self.channel, started_at=self.started.replace(tzinfo=None),
            seconds=round(self.loop.time() - self.t0, 1), lang=self.brain.s.lang, outcome=outcome, turns=self.turns,
            metrics=self.metrics(),
        )  # fmt: skip

    def metrics(self) -> dict:
        ordered = sorted(self.latency)
        pick = lambda q: round(ordered[min(len(ordered) - 1, int(q * len(ordered)))]) if ordered else None  # noqa: E731
        return {"latency_p50_ms": pick(0.5), "latency_p95_ms": pick(0.95), **self.counts}

    # ---------------------------------------------------------- audio in

    async def hear(self, pcm: np.ndarray) -> None:
        """Called for every packet from the line (20 ms on a phone)."""
        if self.over:
            return
        if self.loop.time() - self.t0 > self.max_seconds and not self._ending and not self._thinking():
            self._ending = True  # someone who needs this long needs a person, and a forgotten line must not stay open
            self._reply_with(self.brain.too_long())
        if self._ending:
            return
        ms = len(pcm) / RATE * 1000
        event = self.turn.frame(self.vad(pcm), ms)
        if event == "start":
            self.listener.begin()
            for old in self.preroll:
                self.listener.feed(old)
        self.preroll.append(pcm)
        if self.turn.active:
            self.listener.feed(pcm)
            self.idle_ms = 0
        if event == "resume" and self.guess:
            self.guess.cancel()
            self.guess = None
            self.counts["discarded_guesses"] += 1
        if event == "pause":
            self.caller_stopped = self.loop.time() - self.turn.silence_ms / 1000
            self.guess = asyncio.create_task(self._transcribe())

        if self.voice.playing:
            self.idle_ms = 0
            if self.turn.voice_ms >= INTERRUPT_MS and self.turn.speaking:
                await self._interrupt()
        elif not self.turn.active and not self._thinking():
            self.idle_ms += ms
            if self.idle_ms >= SILENCE_MS:
                self.idle_ms = 0
                self._reply_with(self.brain.silence())
        if self.guess and self.guess.done():
            await self._consider()

    def _thinking(self) -> bool:
        return bool(self.reply_task and not self.reply_task.done())

    async def _transcribe(self) -> str:
        try:
            return await self.listener.result(self.brain.certainty, self.brain.s.lang)
        except Exception:
            log.exception("speech recognition failed")
            self.counts["speech_errors"] += 1
            return ""

    async def _consider(self) -> None:
        """A transcript is ready. Take the turn now, wait for more, or let the agent carry on?"""
        text = self.guess.result()
        if len(text) > 15 + 25 * self.turn.voice_ms / 1000:
            text = ""  # nobody speaks that fast: recognisers invent whole sentences for a short "hmm"
        u = self.brain.understand(text)
        if not u.tokens:  # a cough, a door, a car horn
            if self.turn.silence_ms >= silence_needed(u, None):
                self._end_turn()
            return
        talking = self.voice.playing
        # Something short said over the agent is a nod, unless it clearly means something ("nahi, chhe baje").
        murmur = self.turn.voice_ms < INTERRUPT_MS and self.brain.certainty(text) < 1
        if talking and (u.is_backchannel or murmur) and not self._question_is_out():
            self.counts["backchannels"] += 1
            self._end_turn()
            await self.emit({"type": "backchannel", "text": text})
            return
        if self.turn.silence_ms < silence_needed(u, self.brain.s.expect):
            return
        self._end_turn()
        if talking:
            await self._interrupt()
        self.turns.append({"who": "caller", "text": text, "at": self._at()})
        await self.emit({"type": "caller", "text": text})
        if self._thinking():
            self.reply_task.cancel()
        self.reply_task = asyncio.create_task(self._respond(text))

    def _end_turn(self) -> None:
        self.guess = None
        self.turn.reset()

    def _question_is_out(self) -> bool:
        """Once the closing question has started, "haan" is an answer to it and not a nod."""
        last = self.brain.s.last
        return bool(self.brain.s.expect and last and last.sentences and self.voice.sentence == last.sentences[-1])

    async def _interrupt(self) -> None:
        if not self.voice.playing:
            return
        self.counts["interruptions"] += 1
        heard = " ".join(self.voice.heard)
        if self.reply_task:
            self.reply_task.cancel()
        await self.voice.stop()
        self.voice.busy = False
        self.brain.interrupted(heard)
        await self.emit({"type": "interrupted"})

    # ---------------------------------------------------------- audio out

    def _reply_with(self, reply) -> None:
        async def fixed():
            for sentence in reply.sentences:
                yield sentence

        async def run():
            await self.voice.say(fixed(), reply.lang)
            await self._after(reply)

        self.waiting = False
        self.reply_task = asyncio.create_task(self._guard(run()))

    async def _respond(self, text: str) -> None:
        self.waiting = True
        await self._guard(self._speak_answer(text))

    async def _speak_answer(self, text: str) -> None:
        await self.voice.say(self.brain.stream(text), lambda: self.brain.result.lang)
        await self._after(self.brain.result)

    async def _guard(self, work) -> None:
        try:
            await work
        except asyncio.CancelledError:
            raise
        except Exception:
            # The voice itself failed. A person is better than a silent line.
            log.exception("reply failed")
            self.counts["speech_errors"] += 1
            self.brain.s.actions.append("handoff")
            await self._finish(transfer=True)

    async def _after(self, reply) -> None:
        if reply.end or reply.handoff:
            await self._finish(transfer=reply.handoff)

    async def _finish(self, transfer: bool) -> None:
        self.over = True
        self._settle()  # before the line closes: the phone company asks at once whether to ring the reception
        await self.line.finish(transfer)
        await self.close()

    def _first_audio(self) -> None:
        if self.waiting:
            self.waiting = False
            ms = (self.loop.time() - self.caller_stopped) * 1000
            self.latency.append(ms)
            asyncio.ensure_future(self.emit({"type": "latency", "ms": round(ms)}))

    async def _on_sentence(self, text: str) -> None:
        if self.turns and self.turns[-1]["who"] == "agent":
            self.turns[-1]["text"] += " " + text
        else:
            self.turns.append({"who": "agent", "text": text, "at": self._at()})
        await self.emit({"type": "agent", "text": text})

    def _at(self) -> float:
        return round(self.loop.time() - self.t0, 1)


def mask(phone: str) -> str:
    return f"{phone[:2]}••••{phone[-4:]}" if len(phone) >= 8 else "hidden"


async def _nothing(_: dict) -> None:
    pass
