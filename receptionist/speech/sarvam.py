"""Hosted Indian-language speech from Sarvam AI over WebSockets (Saaras v4 to listen, Bulbul v3 to speak).

Protocol: https://docs.sarvam.ai/api-reference/speech-to-text/transcribe/ws and .../text-to-speech/stream
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import websockets

from ..audio import RATE
from ..config import Settings
from .base import EnergyVoiceActivity

HOST = "wss://api.sarvam.ai"
STT = "/speech-to-text/ws?model=saaras:v4&mode=codemix&language-code=unknown&sample_rate=8000&input_audio_codec=pcm_s16le&flush_signal=true"
TTS = "/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"


class SpeechError(RuntimeError):
    pass


class _Socket:
    """One lazy connection that is reopened when the server closes it for being idle."""

    def __init__(self, url: str, key: str):
        self.url, self.key, self.ws = url, key, None

    async def get(self):
        if self.ws is None or self.ws.state is not websockets.State.OPEN:
            self.ws = await websockets.connect(self.url, additional_headers={"Api-Subscription-Key": self.key})
            self.fresh = True
        return self.ws

    async def close(self) -> None:
        if self.ws:
            await self.ws.close()


class SarvamListener:
    """Streams audio while the caller talks, so at the pause only the last bit is left to transcribe."""

    def __init__(self, host: str, key: str):
        self.socket = _Socket(host + STT, key)
        self.begin()

    def begin(self) -> None:
        self.parts: list[str] = []
        self.pending: list[np.ndarray] = []
        self.sender: asyncio.Task | None = None

    def feed(self, pcm: np.ndarray) -> None:
        self.pending.append(pcm)
        if sum(map(len, self.pending)) >= RATE // 5 and (self.sender is None or self.sender.done()):
            self.sender = asyncio.create_task(self._send())

    async def _send(self) -> None:
        ws = await self.socket.get()
        while self.pending:
            audio, self.pending = np.concatenate(self.pending), []
            data = base64.b64encode(audio.tobytes()).decode()
            await ws.send(json.dumps({"audio": {"data": data, "sample_rate": str(RATE), "encoding": "audio/wav"}}))

    async def result(self, certainty=None, lang=None) -> str:
        if self.sender:
            await self.sender
        await self._send()
        ws = await self.socket.get()
        await ws.send(json.dumps({"type": "flush"}))
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), 5))
            if message["type"] == "error":
                raise SpeechError(message["data"])
            if message["type"] == "data":
                self.parts.append(message["data"]["transcript"])
                return " ".join(p for p in self.parts if p).strip()

    async def close(self) -> None:
        await self.socket.close()


class SarvamSpeaker:
    def __init__(self, host: str, key: str, voices: dict[str, str]):
        self.socket, self.voices, self.lang = _Socket(host + TTS, key), voices, None
        self.lock = asyncio.Lock()

    async def speak(self, text: str, lang: str) -> AsyncIterator[np.ndarray]:
        async with self.lock:
            ws = await self.socket.get()
            finished = False
            try:
                if self.socket.fresh or lang != self.lang:
                    config = {"language_code": f"{lang}-IN", "speaker": self.voices[lang], "speech_sample_rate": RATE,
                              "output_audio_codec": "linear16", "min_buffer_size": 30}  # fmt: skip
                    await ws.send(json.dumps({"type": "config", "data": config}))
                    self.socket.fresh, self.lang = False, lang
                await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
                await ws.send(json.dumps({"type": "flush"}))
                odd = b""
                while True:
                    message = json.loads(await asyncio.wait_for(ws.recv(), 8))
                    if message["type"] == "error":
                        raise SpeechError(message["data"])
                    if message["type"] == "event" and message["data"]["event_type"] == "final":
                        finished = True
                        return
                    if message["type"] == "audio":
                        data = odd + base64.b64decode(message["data"]["audio"])
                        cut = len(data) - len(data) % 2
                        odd = data[cut:]
                        if cut:
                            yield np.frombuffer(data[:cut], np.int16)
            finally:
                if not finished:  # interrupted: the rest of this audio must not leak into the next sentence
                    await ws.close()

    async def close(self) -> None:
        await self.socket.close()


class SarvamEngine:
    name = "sarvam"

    def __init__(self, settings: Settings, host: str = HOST):
        if not settings.sarvam_api_key:
            raise ValueError("SPEECH=sarvam needs SARVAM_API_KEY")
        self.key, self.host = settings.sarvam_api_key, host
        self.vad_model: Path = settings.models_dir / "silero_vad.onnx"

    def voice_activity(self):
        if self.vad_model.exists():
            from .local import SileroVoiceActivity

            return SileroVoiceActivity(self.vad_model)
        return EnergyVoiceActivity()

    def listener(self) -> SarvamListener:
        return SarvamListener(self.host, self.key)

    def speaker(self) -> SarvamSpeaker:
        return SarvamSpeaker(self.host, self.key, {"hi": "priya", "en": "priya"})
