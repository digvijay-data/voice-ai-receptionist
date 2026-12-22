"""The three ways a caller can reach the receptionist. All of them end up as `hear(pcm)` and `play(pcm)`."""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np
from fastapi import WebSocket

from .audio import mulaw_decode, mulaw_encode


class BrowserLine:
    """Raw 16-bit PCM at 8 kHz in both directions, plus JSON events for the page."""

    def __init__(self, ws: WebSocket):
        self.ws = ws

    async def play(self, pcm: np.ndarray) -> None:
        await self.ws.send_bytes(pcm.tobytes())

    async def clear(self) -> None:
        await self.ws.send_json({"type": "clear"})

    async def finish(self, transfer: bool) -> None:
        await self.ws.send_json({"type": "transfer" if transfer else "hangup"})

    @staticmethod
    def decode(message: dict) -> np.ndarray | None:
        data = message.get("bytes")
        return np.frombuffer(data[: len(data) - len(data) % 2], np.int16) if data else None


class PhoneLine:
    """Shared by Twilio Media Streams and Exotel AgentStream: same events, different spelling and codec."""

    def __init__(self, ws: WebSocket, stream_id: str):
        self.ws, self.stream_id = ws, stream_id
        self.played = asyncio.Event()

    sid_key = ""

    def encode(self, pcm: np.ndarray) -> bytes: ...

    async def _send(self, event: str, **body) -> None:
        await self.ws.send_text(json.dumps({"event": event, self.sid_key: self.stream_id, **body}))

    async def play(self, pcm: np.ndarray) -> None:
        await self._send("media", media={"payload": base64.b64encode(self.encode(pcm)).decode()})

    async def clear(self) -> None:
        await self._send("clear")

    async def finish(self, transfer: bool) -> None:
        # The mark comes back when the last word has really been played; only then may the stream close.
        await self._send("mark", mark={"name": "last-word"})
        try:
            await asyncio.wait_for(self.played.wait(), 3)
        except TimeoutError:
            pass
        await self.ws.close()


class TwilioLine(PhoneLine):
    """https://www.twilio.com/docs/voice/media-streams/websocket-messages"""

    sid_key = "streamSid"

    def encode(self, pcm: np.ndarray) -> bytes:
        return mulaw_encode(pcm)

    @staticmethod
    def decode(payload: str) -> np.ndarray:
        return mulaw_decode(base64.b64decode(payload))

    @staticmethod
    def details(message: dict) -> tuple[str, str, dict]:
        start = message["start"]
        return start["streamSid"], start["callSid"], start.get("customParameters", {})


class ExotelLine(PhoneLine):
    """https://developer.exotel.com/docs/agentstream/stream-voicebot-applet"""

    sid_key = "stream_sid"

    def encode(self, pcm: np.ndarray) -> bytes:
        return pcm.astype("<i2").tobytes()

    @staticmethod
    def decode(payload: str) -> np.ndarray:
        return np.frombuffer(base64.b64decode(payload), "<i2")

    @staticmethod
    def details(message: dict) -> tuple[str, str, dict]:
        start = message["start"]
        return message["stream_sid"], start["call_sid"], {"from": start.get("from", "")}
