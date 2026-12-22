"""Sends queued SMS messages with Twilio. Without Twilio keys they stay in the outbox, visible but unsent."""

from __future__ import annotations

import asyncio
import logging

import httpx
from sqlalchemy import select

from .config import Settings
from .store import Message, Store

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 4


async def deliver(store: Store, settings: Settings, client: httpx.AsyncClient) -> int:
    sent = 0
    with store.session() as s:
        for m in s.scalars(select(Message).where(Message.status == "queued").limit(20)).all():
            m.attempts += 1
            try:
                response = await client.post(
                    f"https://api.twilio.com/2010-04-01/Accounts/{settings.twilio_account_sid}/Messages.json",
                    auth=(settings.twilio_account_sid, settings.twilio_auth_token),
                    data={"To": f"+91{m.phone}", "From": settings.twilio_from, "Body": m.body},
                )
                response.raise_for_status()
                m.status = "sent"
                sent += 1
            except httpx.HTTPError as e:
                log.warning("sms %s failed: %s", m.id, type(e).__name__)
                m.status = "failed" if m.attempts >= MAX_ATTEMPTS else "queued"
            s.commit()
    return sent


async def deliver_forever(store: Store, settings: Settings) -> None:
    if not (settings.twilio_account_sid and settings.twilio_from):
        return
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            await deliver(store, settings, client)
            await asyncio.sleep(5)
