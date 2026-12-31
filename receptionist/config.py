"""Settings from the environment, and the clinic profile from YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

PACKAGE = Path(__file__).parent


def _span(text: str) -> tuple[time, time]:
    a, b = text.split("-")
    return time.fromisoformat(a), time.fromisoformat(b)


@dataclass(frozen=True)
class Doctor:
    id: str
    name: dict[str, str]
    aliases: list[str]
    specialty: dict[str, str]
    symptoms: list[str]
    fee: int
    slot_minutes: int
    sessions: dict
    gender: str = "f"  # Hindi verbs need it: "baithti hain" or "baithte hain"

    def sessions_on(self, day: date) -> list[tuple[time, time]]:
        spans = self.sessions.get(day.weekday(), self.sessions["default"])
        return [_span(s) for s in spans]


@dataclass(frozen=True)
class Clinic:
    name: dict[str, str]
    assistant: dict[str, str]
    city: str
    tz: ZoneInfo
    closed_weekdays: list[int]
    holidays: set[date]
    booking_window_days: int
    reception_hours: tuple[time, time]
    handoff_number: str
    doctors: list[Doctor]
    faqs: list[dict]
    address_sms: str = ""
    reminder_hours: int = 0  # 0: no reminders

    def doctor(self, doctor_id: str) -> Doctor:
        return next(d for d in self.doctors if d.id == doctor_id)

    def is_open(self, day: date) -> bool:
        return day.weekday() not in self.closed_weekdays and day not in self.holidays

    def reception_staffed(self, now: datetime) -> bool:
        start, end = self.reception_hours
        return self.is_open(now.date()) and start <= now.time() < end


def load_clinic(path: str | Path | None = None) -> Clinic:
    raw = yaml.safe_load(Path(path or PACKAGE / "data/clinic.yaml").read_text(encoding="utf-8"))
    return Clinic(
        name=raw["name"],
        assistant=raw["assistant"],
        city=raw["city"],
        tz=ZoneInfo(raw["timezone"]),
        closed_weekdays=raw["closed_weekdays"],
        holidays={date.fromisoformat(d) for d in raw["holidays"]},
        booking_window_days=raw["booking_window_days"],
        reception_hours=_span(raw["reception_hours"]),
        handoff_number=raw["handoff_number"],
        doctors=[Doctor(**d) for d in raw["doctors"]],
        faqs=raw["faqs"],
        address_sms=raw.get("address_sms", ""),
        reminder_hours=raw.get("reminder_hours", 0),
    )


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///receptionist.db"))
    clinic_file: str | None = field(default_factory=lambda: os.getenv("CLINIC_FILE") or None)
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("MODELS_DIR", "models")))
    speech: str = field(default_factory=lambda: os.getenv("SPEECH", "local"))  # local | sarvam
    brain: str = field(default_factory=lambda: os.getenv("BRAIN", "rules"))  # rules | claude
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-opus-5-6"))
    claude_effort: str = field(default_factory=lambda: os.getenv("CLAUDE_EFFORT", "low"))
    sarvam_api_key: str = field(default_factory=lambda: os.getenv("SARVAM_API_KEY", ""))
    public_url: str = field(default_factory=lambda: os.getenv("PUBLIC_URL", "").rstrip("/"))
    twilio_account_sid: str = field(default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    twilio_auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    twilio_from: str = field(default_factory=lambda: os.getenv("TWILIO_FROM", ""))
    stream_token: str = field(default_factory=lambda: os.getenv("STREAM_TOKEN", ""))
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", ""))
    max_calls: int = field(default_factory=lambda: int(os.getenv("MAX_CALLS") or 0))  # 0: from the machine
    max_call_minutes: float = field(default_factory=lambda: float(os.getenv("MAX_CALL_MINUTES") or 10))
    retention_days: int = field(default_factory=lambda: int(os.getenv("RETENTION_DAYS") or 90))  # 0: keep everything

    @property
    def call_limit(self) -> int:
        """Local speech needs about four cores per call. One caller too many would make every call stutter."""
        return self.max_calls or (max(1, (os.cpu_count() or 4) // 4) if self.speech == "local" else 20)


@lru_cache
def clinic() -> Clinic:
    return load_clinic(Settings().clinic_file)
