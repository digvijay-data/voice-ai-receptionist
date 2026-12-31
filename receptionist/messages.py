"""Sends queued SMS messages with Twilio, queues reminders and deletes old calls.

Without Twilio keys the messages stay in the outbox, visible but unsent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta

import httpx
from sqlalchemy import select

from . import say
from .config import Settings
from .store import Message, Store

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 4
QUIET_BEFORE, QUIET_FROM = 9, 20  # reminders go out between 9 am and 8 pm


def queue_reminders(store: Store, now: datetime) -> int:
    """A reminder the day before is the cheapest cure for no-shows."""
    clinic = store.clinic
    if not clinic.reminder_hours or not QUIET_BEFORE <= now.hour < QUIET_FROM:
        return 0
    sent = 0
    for a in store.due_reminders(now, clinic.reminder_hours):
        doctor = next((d for d in clinic.doctors if d.id == a.doctor_id), None)
        if doctor is None:  # left the clinic since
            continue
        body = (
            f"{clinic.name['en']}: reminder for {a.patient}, {doctor.name['en'].replace('Doctor', 'Dr.')}, "
            f"{say.sms_when(a.start)}. To move or cancel it, call us from this number."
        )
        sent += store.remind(a, body, now)
    return sent


async def keep_house(store: Store, settings: Settings, clock: Callable[[], datetime], every: float = 60) -> None:
    while True:
        try:
            now = clock()
            await asyncio.to_thread(queue_reminders, store, now)
            if settings.retention_days:
                await asyncio.to_thread(store.forget, now - timedelta(days=settings.retention_days))
        except Exception:  # a database hiccup must not end reminders for good
            log.exception("housekeeping failed")
        await asyncio.sleep(every)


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
