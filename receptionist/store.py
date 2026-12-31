"""Appointments, calls, call-back requests and outgoing messages (SQLite by default, Postgres in production)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, create_engine, delete, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import Clinic, Doctor

HOLD_FOR = timedelta(minutes=5)
LEAD_TIME = timedelta(minutes=20)


class Base(DeclarativeBase):
    pass


class Appointment(Base):
    """Times are stored as naive clinic-local time: a slot is "5 pm in Lucknow", whatever the server's zone is."""

    __tablename__ = "appointments"
    id: Mapped[int] = mapped_column(primary_key=True)
    doctor_id: Mapped[str] = mapped_column(String(40))
    start: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(12))  # held | booked | cancelled
    patient: Mapped[str] = mapped_column(String(80), default="")
    phone: Mapped[str] = mapped_column(String(20), default="", index=True)
    source: Mapped[str] = mapped_column(String(12), default="voice")
    call_id: Mapped[str | None] = mapped_column(String(64))
    held_until: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    # The database, not the code, guarantees that two callers can never get the same slot.
    __table_args__ = (
        Index(
            "one_active_per_slot",
            "doctor_id",
            "start",
            unique=True,
            sqlite_where=text("status != 'cancelled'"),
            postgresql_where=text("status != 'cancelled'"),
        ),
    )


class Call(Base):
    __tablename__ = "calls"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    phone: Mapped[str] = mapped_column(String(20), default="")
    channel: Mapped[str] = mapped_column(String(12))
    started_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    seconds: Mapped[float] = mapped_column(Float, default=0)
    lang: Mapped[str] = mapped_column(String(4), default="hi")
    outcome: Mapped[str] = mapped_column(String(20), default="in_progress")
    turns: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)


class Callback(Base):
    __tablename__ = "callbacks"
    id: Mapped[int] = mapped_column(primary_key=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"))
    phone: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    done: Mapped[int] = mapped_column(Integer, default=0)


class Message(Base):
    """Outbox: a slow SMS gateway must never delay the voice."""

    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    phone: Mapped[str] = mapped_column(String(20))
    body: Mapped[str] = mapped_column(String(600))
    status: Mapped[str] = mapped_column(String(12), default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime)


class Reminder(Base):
    """One row per appointment that has been reminded, so a restart never sends a second SMS."""

    __tablename__ = "reminders"
    appointment_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    created_at: Mapped[datetime] = mapped_column(DateTime)


class SlotTaken(Exception):
    pass


class Store:
    def __init__(self, url: str, clinic: Clinic):
        options: dict = {}
        if url.startswith("sqlite"):
            options["connect_args"] = {"check_same_thread": False, "timeout": 10}
            if ":memory:" in url or url == "sqlite://":
                options["poolclass"] = StaticPool
        self.engine = create_engine(url, **options)
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        self.clinic = clinic

    # ---------------------------------------------------------- slots

    def free_slots(self, doctor: Doctor, day: date, now: datetime, call_id: str | None = None) -> list[datetime]:
        """Free start times for one doctor and day. A slot held by another live call is not free."""
        now = now.replace(tzinfo=None)
        if not self.clinic.is_open(day) or not now.date() <= day <= self.last_day(now):
            return []
        with self.session() as s:
            rows = s.scalars(
                select(Appointment).where(
                    Appointment.doctor_id == doctor.id,
                    Appointment.status != "cancelled",
                    Appointment.start >= datetime.combine(day, time()),
                    Appointment.start < datetime.combine(day + timedelta(days=1), time()),
                )
            ).all()
        busy = {a.start for a in rows if a.status == "booked" or (a.held_until and a.held_until > now and a.call_id != call_id)}
        slots = []
        for start, end in doctor.sessions_on(day):
            at = datetime.combine(day, start)
            while at + timedelta(minutes=doctor.slot_minutes) <= datetime.combine(day, end):
                if at not in busy and at >= now + LEAD_TIME:
                    slots.append(at)
                at += timedelta(minutes=doctor.slot_minutes)
        return slots

    def last_day(self, now: datetime) -> date:
        return now.date() + timedelta(days=self.clinic.booking_window_days)

    def next_day_with_slots(self, doctor: Doctor, after: date, now: datetime) -> date | None:
        day = after + timedelta(days=1)
        while day <= self.last_day(now):
            if self.free_slots(doctor, day, now):
                return day
            day += timedelta(days=1)
        return None

    # ---------------------------------------------------------- bookings

    def hold(self, doctor_id: str, start: datetime, call_id: str, now: datetime) -> int:
        """Reserve the slot while the caller confirms it. Raises SlotTaken if someone else has it."""
        now = now.replace(tzinfo=None)
        with self.session() as s:
            s.execute(
                delete(Appointment).where(
                    Appointment.status == "held", (Appointment.held_until <= now) | (Appointment.call_id == call_id)
                )
            )
            a = Appointment(
                doctor_id=doctor_id, start=start, status="held", call_id=call_id, held_until=now + HOLD_FOR, created_at=now
            )
            s.add(a)
            try:
                s.commit()
            except IntegrityError as e:
                raise SlotTaken from e
            return a.id

    def confirm(self, hold_id: int, call_id: str, patient: str, phone: str, replaces: int | None = None) -> Appointment:
        """Turn this call's own hold into a booking. A reschedule frees the old slot in the same transaction."""
        with self.session() as s:
            a = s.get(Appointment, hold_id)
            if a is None or a.status != "held" or a.call_id != call_id:  # ids can be reused after a hold expires
                raise SlotTaken
            a.status, a.patient, a.phone, a.held_until = "booked", patient, phone, None
            if replaces:
                s.get(Appointment, replaces).status = "cancelled"
            s.commit()
            return a

    def release(self, call_id: str) -> None:
        with self.session() as s:
            s.execute(delete(Appointment).where(Appointment.status == "held", Appointment.call_id == call_id))
            s.commit()

    def cancel(self, appointment_id: int) -> None:
        with self.session() as s:
            s.get(Appointment, appointment_id).status = "cancelled"
            s.commit()

    def upcoming(self, phone: str, now: datetime) -> list[Appointment]:
        if not phone:
            return []
        with self.session() as s:
            return list(
                s.scalars(
                    select(Appointment)
                    .where(
                        Appointment.phone == phone,
                        Appointment.status == "booked",
                        Appointment.start >= now.replace(tzinfo=None),
                    )
                    .order_by(Appointment.start)
                )
            )

    # ---------------------------------------------------------- housekeeping

    def due_reminders(self, now: datetime, hours: int) -> list[Appointment]:
        """Booked appointments inside the window that nobody was reminded of yet. A visit booked inside the window
        is left out: that patient has just had the confirmation."""
        now = now.replace(tzinfo=None)
        window = timedelta(hours=hours)
        with self.session() as s:
            rows = s.scalars(
                select(Appointment).where(
                    Appointment.status == "booked",
                    Appointment.phone != "",
                    Appointment.start > now + timedelta(hours=1),
                    Appointment.start <= now + window,
                    Appointment.id.not_in(select(Reminder.appointment_id)),
                )
            )
            return [a for a in rows if a.created_at < a.start - window]

    def remind(self, appointment: Appointment, body: str, now: datetime) -> bool:
        """Queue the SMS and note it in one transaction. False if another process was faster."""
        now = now.replace(tzinfo=None)
        with self.session() as s:
            s.add(Reminder(appointment_id=appointment.id, created_at=now))
            s.add(Message(phone=appointment.phone, body=body, created_at=now))
            try:
                s.commit()
            except IntegrityError:
                return False
            return True

    def forget(self, before: datetime) -> int:
        """Remove what callers said and who they are from old calls. The numbers in the reports stay."""
        before = before.replace(tzinfo=None)
        with self.session() as s:
            done = s.execute(update(Call).where(Call.started_at < before, Call.phone != "").values(phone="", turns=[]))
            s.execute(update(Call).where(Call.started_at < before).values(turns=[]))
            s.execute(delete(Message).where(Message.created_at < before))
            s.execute(delete(Callback).where(Callback.created_at < before, Callback.done == 1))
            old = select(Appointment.id).where(Appointment.start < before)
            s.execute(delete(Reminder).where(Reminder.appointment_id.in_(old)))
            s.execute(delete(Appointment).where(Appointment.start < before))
            s.commit()
            return done.rowcount

    # ---------------------------------------------------------- the rest

    def add(self, row: Base) -> Base:
        with self.session() as s:
            s.add(row)
            s.commit()
            return row

    def save_call(self, **fields) -> None:
        with self.session() as s:
            s.merge(Call(**fields))
            s.commit()

    def all(self, model: type[Base], order, limit: int = 200) -> list:
        with self.session() as s:
            return list(s.scalars(select(model).order_by(order).limit(limit)))
