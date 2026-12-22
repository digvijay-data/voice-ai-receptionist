"""Two callers, one slot."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from receptionist.store import Appointment, SlotTaken, Store

from .conftest import NOW

SLOT = datetime(2026, 12, 23, 17, 30)


def test_only_one_of_many_simultaneous_callers_gets_the_slot(tmp_path, clinic, database_url):
    store = Store(database_url or f"sqlite:///{tmp_path}/race.db", clinic)

    def attempt(n):
        try:
            return store.hold("sharma", SLOT, f"call-{n}", NOW)
        except SlotTaken:
            return None

    with ThreadPoolExecutor(12) as pool:
        won = [r for r in pool.map(attempt, range(12)) if r]
    assert len(won) == 1
    holder = store.all(Appointment, Appointment.id)[0].call_id
    assert store.confirm(won[0], holder, "A", "9").status == "booked"


@pytest.fixture
def database_url():
    """CI also runs this against Postgres."""
    import os

    from receptionist.store import Base, create_engine

    url = os.getenv("TEST_DATABASE_URL")
    if url:
        Base.metadata.drop_all(create_engine(url))
    return url


def test_hold_hides_the_slot_from_others_and_expires(store, clinic):
    sharma = clinic.doctor("sharma")
    store.hold("sharma", SLOT, "a", NOW)
    assert SLOT not in store.free_slots(sharma, SLOT.date(), NOW, "b")
    assert SLOT in store.free_slots(sharma, SLOT.date(), NOW, "a")
    later = NOW + timedelta(minutes=6)
    assert SLOT in store.free_slots(sharma, SLOT.date(), later, "b")
    store.hold("sharma", SLOT, "b", later)


def test_an_expired_hold_that_was_taken_over_cannot_be_confirmed(store):
    mine = store.hold("sharma", SLOT, "a", NOW)
    store.hold("sharma", SLOT, "b", NOW + timedelta(minutes=6))
    with pytest.raises(SlotTaken):
        store.confirm(mine, "a", "A", "9")


def test_moving_frees_the_old_slot_in_one_step(store, clinic):
    old = store.add(Appointment(doctor_id="sharma", start=SLOT, status="booked", phone="9", created_at=NOW))
    new = store.hold("sharma", SLOT + timedelta(days=1), "a", NOW)
    store.confirm(new, "a", "A", "9", replaces=old.id)
    assert SLOT in store.free_slots(clinic.doctor("sharma"), SLOT.date(), NOW)
    assert [a.id for a in store.upcoming("9", NOW)] == [new]


def test_closed_days_past_times_and_far_dates_have_no_slots(store, clinic):
    rao = clinic.doctor("rao")
    assert not store.free_slots(rao, datetime(2026, 12, 27).date(), NOW)  # Sunday
    assert not store.free_slots(rao, NOW.date() - timedelta(days=1), NOW)
    assert not store.free_slots(rao, NOW.date() + timedelta(days=200), NOW)
    assert min(store.free_slots(rao, NOW.date(), NOW)) >= NOW + timedelta(minutes=20)
