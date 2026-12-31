"""Dates, times and money the way a person says them on the phone, in Hindi and English."""

from __future__ import annotations

from datetime import date, datetime, time

from .lexicon import HINDI_NUMBERS

_DAYS_HI = "सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार".split()
_DAYS_EN = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_MONTHS_HI = "जनवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
_ORDINAL = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth", 20: "twentieth",
            30: "thirtieth"}  # fmt: skip
_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
       "eighteen nineteen").split()  # fmt: skip
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def english_number(n: int) -> str:
    if n < 20:
        return _EN[n]
    if n < 100:
        return _TENS.get(n // 10, str(n // 10 * 10)) + (f" {_EN[n % 10]}" if n % 10 else "")
    return f"{_EN[n // 100]} hundred" + (f" {english_number(n % 100)}" if n % 100 else "")


def ordinal(n: int) -> str:
    if n in _ORDINAL:
        return _ORDINAL[n]
    if n > 20:
        return f"{_TENS[n // 10]} {ordinal(n % 10)}"
    return english_number(n) + "th"


def rupees(n: int, lang: str) -> str:
    if lang == "en":
        return f"{english_number(n)} rupees"
    hundreds, rest = divmod(n, 100)
    return f"{HINDI_NUMBERS[hundreds]} सौ {HINDI_NUMBERS[rest] + ' ' if rest else ''}रुपये"


def day_name(day: date, today: date, lang: str, full: bool = False) -> str:
    offset = (day - today).days
    if lang == "en":
        long = f"{_DAYS_EN[day.weekday()]} the {ordinal(day.day)}"
        near = {0: "today", 1: "tomorrow"}.get(offset)
        return f"{near}, {long}" if near and full else near or long
    long = f"{_DAYS_HI[day.weekday()]} {HINDI_NUMBERS[day.day]} {_MONTHS_HI[day.month - 1]}"
    near = {0: "आज", 1: "कल", 2: "परसों"}.get(offset)
    return f"{near} यानी {long}" if near and full else near or long


def _part(at: time, lang: str) -> str:
    if at.hour < 12:
        return "सुबह" if lang == "hi" else "in the morning"
    if at.hour < 16:
        return "दोपहर" if lang == "hi" else "in the afternoon"
    return "शाम" if lang == "hi" else "in the evening"


def clock(at: time | datetime, lang: str, part: bool = True) -> str:
    at = at.time() if isinstance(at, datetime) else at
    hour = (at.hour - 1) % 12 + 1
    if lang == "en":
        words = english_number(hour) + (f" {english_number(at.minute)}" if at.minute else " o'clock" if not part else "")
        return f"{words} {_part(at, lang)}" if part else words
    n = HINDI_NUMBERS
    if at.minute == 0:
        words = f"{n[hour]} बजे"
    elif at.minute == 15:
        words = f"सवा {n[hour]} बजे"
    elif at.minute == 30:
        words = {1: "डेढ़ बजे", 2: "ढाई बजे"}.get(hour, f"साढ़े {n[hour]} बजे")
    elif at.minute == 45:
        words = f"पौने {n[hour % 12 + 1]} बजे"
    else:
        words = f"{n[hour]} बजकर {n[at.minute]} मिनट"
    return f"{_part(at, lang)} {words}" if part else words


def when(start: datetime, now: datetime, lang: str, full: bool = False) -> str:
    joiner = " at " if lang == "en" else " "
    return f"{day_name(start.date(), now.date(), lang, full)}{joiner}{clock(start, lang)}"


def sms_when(start: datetime) -> str:
    hour = (start.hour - 1) % 12 + 1
    return f"{start:%a %d %b}, {hour}:{start:%M} {'AM' if start.hour < 12 else 'PM'}"
