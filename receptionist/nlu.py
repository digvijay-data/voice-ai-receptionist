"""Understanding: intents, dates, times, doctors, names and yes/no from one spoken sentence.

Rules, not a model, because a receptionist's language is narrow, every decision must be explainable, and this step
has to cost about a millisecond of the latency budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache

from rapidfuzz import fuzz, process

from .config import Clinic
from .lexicon import WORDS, detect_language, repair, romanize, tokens

WEEKDAYS = ["somvaar", "mangalvaar", "budhvaar", "guruvaar", "shukravaar", "shanivaar", "ravivaar"]
MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]  # fmt: skip
PARTS = {
    "subah": (time(6), time(12)),
    "dopahar": (time(12), time(16)),
    "shaam": (time(16), time(21)),
    "raat": (time(18), time(22)),
}
SMALL_TALK = {"ji", "achha", "haan", "theek", "bas", "namaste"}
NUMBER_LIKE = {"saadhe", "sava", "paune", "half", "quarter"}


@dataclass
class Understanding:
    text: str
    tokens: list[str]
    lang: str
    intent: str | None = None
    doctor: str | None = None
    day: date | None = None
    rejected_day: date | None = None
    at: time | None = None
    part: str | None = None
    after: time | None = None
    before: time | None = None
    earliest: bool = False
    choice: int | None = None
    name: str | None = None
    phone: str | None = None
    yes: bool = False
    no: bool = False
    faq: str | None = None

    @property
    def has_when(self) -> bool:
        return bool(self.day or self.at or self.part or self.after or self.before or self.earliest)

    @property
    def lost_hour(self) -> bool:
        """ "shaam ... baje" with noise where the number was."""
        return "baje" in self.tokens and not (self.at or self.after or self.before) and not {"kitni", "kab"} & set(self.tokens)

    @property
    def is_backchannel(self) -> bool:
        """'haan', 'hmm', 'achha ji': the caller is listening, not taking the turn."""
        return bool(self.tokens) and len(self.tokens) <= 4 and set(self.tokens) <= {"ji", "achha", "haan", "theek"}


def understand(text: str, clinic: Clinic, now: datetime, expect: str | None = None, lang: str = "hi") -> Understanding:
    toks = tokens(text, fix=True, keep=_keep(clinic))
    u = Understanding(text=text.strip(), tokens=toks, lang=detect_language(text, lang))
    has = set(toks).__contains__

    _dates(u, now.date(), expect)
    _times(u, clinic, expect)
    u.doctor = _doctor(toks, clinic, expect)
    u.phone = _phone(text, toks)
    if has("jaldi") or (expect in {"slot", "day"} and not u.day and (has("koibhi") or has("kab"))):
        u.earliest = True
    u.choice = _choice(toks, expect)
    _yes_no(u)
    u.name = _name(u, expect)
    u.intent = _intent(u, clinic, expect)
    return u


# Words that carry no meaning here but prove that the recogniser produced real Hindi or English.
FILLER = set(
    "से को का की के है हैं हूँ हूं हो में मैं मुझे मुझको पास पर और या तो भी ही क्या कोई बहुत थोड़ा वाला वाली वाले समय टाइम दिन आप आपका "
    "क्लिनिक क्लीनिक बीमारी समस्या किसी कसी करणा आहे हे बाला रहने गए गयए आरही  सब बार "
    "मैडम सर रहा रही रहे था थी रखो रखिए लो लीजिए करना करनी है। गया गई सकता सकते सकती हमें यह ये वो वह इस उस तक जो कि "
    "i a an the to for at on in is am are my me please can you with and or it of time day will be would like have "
    "se ko ka ki ke hai hain hoon me mein main mujhe par aur ya to bhi hi kya koi bahut wala wali madam sir raha rahi".split()
)
FILLER = frozenset(t for word in FILLER for t in tokens(word))


@lru_cache
def _doctor_names(aliases: tuple[str, ...]) -> frozenset[str]:
    return frozenset(t for a in aliases for t in tokens(a))


@lru_cache
def _symptoms(words: tuple[str, ...]) -> frozenset[str]:
    """A clinic may list any word in either script. Words the lexicon knows match in all their spellings."""
    return frozenset(words) | frozenset(t for w in words for t in tokens(w))


def _keep(clinic: Clinic) -> frozenset[str]:
    """Words that must not be "repaired" into something else."""
    names = _doctor_names(tuple(a for d in clinic.doctors for a in d.aliases))
    return FILLER | names | _symptoms(tuple(s for d in clinic.doctors for s in d.symptoms))


def certainty(u: Understanding, clinic: Clinic, expect: str | None) -> float:
    """How far can this transcript be trusted? 1.0: act on it without asking a slower, better recogniser.

    0 if it means nothing at this point of the call, otherwise the share of words we know. Names never reach 1.0:
    a misheard name looks exactly like a real one.
    """
    if not u.tokens:
        return 0.0
    answer = {
        "name": u.name,
        "day": u.has_when,
        "slot": u.at or u.choice is not None or u.part,
        "doctor": u.doctor,
    }.get(expect or "", u.yes or u.no)
    if not (u.intent or answer):
        return 0.0
    if len(u.tokens) <= 2 and tokens(u.text) != u.tokens:
        return 0.9  # a word or two that only make sense after repair: could have been a cough
    known = _keep(clinic)
    strange = sum(not (t.isdigit() or t in WORDS or t in known or t == "do") for t in u.tokens)
    # One odd word in a longer sentence is harmless, except where it could have been part of a day or a time.
    allowed = len(u.tokens) >= 4 and expect not in {"day", "slot"} and not u.has_when
    if strange <= allowed and expect != "name" and not u.name and u.intent != "severe_pain" and not u.lost_hour:
        return 1.0
    return min(0.95, 1 - strange / len(u.tokens))


# ---------------------------------------------------------------- dates


def _dates(u: Understanding, today: date, expect: str | None) -> None:
    toks = u.tokens
    found: list[tuple[int, int, date]] = []  # start, end, value
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        prev = toks[i - 1] if i else ""
        if tok == "aaj":
            found.append((i, i, today))
        elif tok == "kal":
            found.append((i, i, today + timedelta(days=1)))
        elif tok == "parso":
            found.append((i, i, today + timedelta(days=2)))
        elif tok in WEEKDAYS:
            ahead = (WEEKDAYS.index(tok) - today.weekday()) % 7 or 7
            if prev == "agle" and nxt == "hafte":
                ahead += 7
            found.append((i, i, today + timedelta(days=ahead)))
        elif tok.isdigit() and 1 <= int(tok) <= 31:
            day = int(tok)
            joined = toks[i + 1 : i + 3]
            month = next((m for m in joined if m in MONTHS), None) or (prev if prev in MONTHS else None)
            if month:
                value = _on(today, day, MONTHS.index(month) + 1)
                end = i + (joined.index(month) + 1 if month in joined else 0)
            elif nxt == "tareekh" or nxt in {"th", "st", "nd", "rd"}:
                value, end = _on(today, day, None), i + 1
            elif expect == "day" and "baje" not in toks and len(toks) <= 3:
                value, end = _on(today, day, None), i
            else:
                continue
            if value:
                found.append((i, end, value))
    if not found and "hafte" in toks and "agle" in toks:
        found.append((toks.index("hafte"), toks.index("hafte"), today + timedelta(days=7 - today.weekday())))

    kept, rejected = _drop_negated(toks, found)
    if kept:
        u.day = kept[-1]
    if rejected and rejected[-1] != u.day:
        u.rejected_day = rejected[-1]


def _on(today: date, day: int, month: int | None) -> date | None:
    for offset in range(13):
        m = (today.month - 1 + offset) % 12 + 1
        year = today.year + (today.month - 1 + offset) // 12
        if month and m != month:
            continue
        try:
            value = date(year, m, day)
        except ValueError:
            continue
        if value >= today:
            return value
    return None


def _drop_negated(toks: list[str], found: list[tuple]) -> tuple[list, list]:
    """'kal nahi, parso' keeps parso. 'nahi nahi, kal' keeps kal. The last thing said wins."""
    kept, rejected = [], []
    for _start, end, value in found:
        tail = toks[end + 1 : end + 3]
        negated = "nahi" in tail[:1] or (tail[:1] and tail[0] in {"को", "ko", "baje", "ka", "का"} and tail[1:] == ["nahi"])
        (rejected if negated else kept).append(value)
    return kept, rejected


# ---------------------------------------------------------------- times


def _times(u: Understanding, clinic: Clinic, expect: str | None) -> None:
    toks = u.tokens
    parts = [t for i, t in enumerate(toks) if t in PARTS and toks[i + 1 : i + 2] != ["nahi"]]
    u.part = parts[-1] if parts else None
    found: list[tuple[int, int, time]] = []
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        prev = toks[i - 1] if i else ""
        minutes = None
        if re.fullmatch(r"\d{1,2}[:.]\d{2}", tok):
            h, m = map(int, re.split(r"[:.]", tok))
            minutes = h * 60 + m if h < 24 and m < 60 else None
        elif tok in {"dedh", "dhai"} and (nxt == "baje" or expect in {"time", "slot"}):
            minutes = 90 if tok == "dedh" else 150
        elif tok.isdigit() or tok == "do":
            hour = 2 if tok == "do" else int(tok)
            if not 1 <= hour <= 12 or prev in {"pehla", "doosra"}:  # "the second one" is not one o'clock
                continue
            if nxt == "tareekh" or nxt in MONTHS or (prev in MONTHS):
                continue
            minute = 0
            fraction = {"saadhe": 30, "sava": 15, "paune": -15}.get(prev)
            if prev == "past" and i >= 2:
                fraction = {"half": 30, "quarter": 15}.get(toks[i - 2])
            if prev == "to" and i >= 2 and toks[i - 2] == "quarter":
                fraction = -15
            spoken_minutes = nxt.isdigit() and int(nxt) in {15, 20, 30, 40, 45, 50, 10}
            clear = nxt == "baje" or fraction is not None or nxt in PARTS or prev == "at" or spoken_minutes
            # A bare number is a time only when a time was asked for, or a day part stands before it.
            bare = tok != "do" and (expect in {"time", "slot"} and len(toks) <= 6 or prev in PARTS)
            if not (clear or bare) or (tok == "do" and nxt != "baje"):
                continue
            if spoken_minutes:
                minute = int(nxt)
            minutes = hour * 60 + minute + (fraction or 0)
        if minutes is None:
            continue
        end = i + 1 if nxt == "baje" else i
        found.append((i, end, _resolve(minutes, _part_near(toks, i), clinic)))

    kept, _ = _drop_negated(toks, found)
    if not kept:
        return
    if "baad" in toks and u.tokens.index("baad") > found[0][0] or "after" in u.text.lower():
        u.after = kept[-1]
    elif "pehle" in toks and u.tokens.index("pehle") > found[0][0] or "before" in u.text.lower():
        u.before = kept[-1]
    else:
        u.at = kept[-1]


def _part_near(toks: list[str], i: int) -> str | None:
    """The day part that belongs to this number: just before it, else just after it."""
    for j in list(range(i - 1, max(-1, i - 4), -1)) + list(range(i + 1, min(len(toks), i + 4))):
        if toks[j] in PARTS:
            return toks[j]
    return None


def _resolve(minutes: int, part: str | None, clinic: Clinic) -> time:
    """Pick morning or evening. Without a day part, choose the reading that falls in clinic hours."""
    minutes %= 24 * 60
    if minutes >= 13 * 60:
        return time(minutes // 60, minutes % 60)
    options = [minutes % 720, minutes % 720 + 720]
    if part:
        start, end = PARTS[part]
        fits = [o for o in options if start.hour * 60 <= o < end.hour * 60]
        if fits:
            minutes = fits[0]
    else:
        opens = min(s[0] for d in clinic.doctors for spans in d.sessions.values() for s in [_start(spans[0])])
        fits = [o for o in options if opens <= o < 21 * 60]
        minutes = fits[0] if fits else options[1]
    return time(minutes // 60, minutes % 60)


def _start(span: str) -> tuple[int]:
    t = time.fromisoformat(span.split("-")[0])
    return (t.hour * 60 + t.minute,)


# ---------------------------------------------------------------- people


def _doctor(toks: list[str], clinic: Clinic, expect: str | None) -> str | None:
    alias = {}
    for d in clinic.doctors:
        for a in d.aliases:
            for t in tokens(a):
                alias[t] = d.id
    alias.pop("ji", None)
    for i, tok in enumerate(toks):
        # "mera naam Neha hai" and "Sharma ji bol raha hoon" are callers, not doctors.
        if "naam" in toks[max(0, i - 2) : i] or "bol" in toks[i : i + 4]:
            continue
        # Asked for the patient's name, "Neha Tiwari" is a patient; only "doctor Neha" is the doctor.
        if expect == "name" and "doctor" not in toks:
            break
        if tok in alias:
            return alias[tok]
        if len(tok) >= 4 and i and toks[i - 1] == "doctor" and tok not in WORDS:
            match = process.extractOne(tok, list(alias), scorer=fuzz.ratio, score_cutoff=70)
            if match:
                return alias[match[0]]
    for d in clinic.doctors:
        if _symptoms(tuple(d.symptoms)) & set(toks):
            return d.id
    return None


NAME_STOP = {
    "है", "हैं", "hai", "hain", "हूँ", "हूं", "hoon", "hun", "और", "aur", "बोल", "bol", "से", "se", "मैं", "main", "तो", "to",
    "रहा", "रही", "raha", "rahi", "में", "यह", "ये", "this", "is", "and", "for", "मुझे", "mujhe", "का", "ka", "के", "ke", "की", "ki",
    "it's", "its", "it", "s", "the", "i", "am", "i'm", "रख", "लिखिए", "लिख", "लिखो", "likhiye", "likh", "patient", "पेशेंट", "मरीज",
    "को", "ko", "लो", "लीजिए", "speaking", "here", "calling", "sir", "madam", "मैम", "मैडम", "सर", "m",
}  # fmt: skip


def _name(u: Understanding, expect: str | None) -> str | None:
    raw = re.findall(r"[^\s|.,!?।]+|\|", re.sub(r"[।.,!?]", " | ", u.text))
    canon = [(tokens(w) or [""])[0] if w != "|" else "|" for w in raw]
    start = None
    for i, c in enumerate(canon):
        if c == "naam" and not (i and canon[i - 1] == "doctor"):
            start = i + 1
    lowered = [w.lower() for w in raw]
    if start is None:
        for i, w in enumerate(lowered):
            intro = (
                w in {"मैं", "main", "mai", "i'm"}
                or (w == "am" and i and lowered[i - 1] == "i")
                or (w == "is" and i and lowered[i - 1] == "this")
            )
            if intro and ("bol" in canon[i + 1 : i + 5] or w in {"am", "is", "i'm"}):
                start = i + 1
                break
    correcting = expect == "confirm" and "galat" in canon and not u.doctor  # "galat hai, Jai Prakash"
    if start is None and (expect == "name" or correcting):
        start = 0
    if start is None:
        return None
    if start >= len(raw) or all(w.lower() in NAME_STOP or w == "|" for w in raw[start:]):
        start = 0  # "Vikas Dubey naam hai"
    words = []
    for w, c, low in zip(raw[start:], canon[start:], lowered[start:], strict=True):
        unnamed = correcting and repair(c)
        if c == "|" or low in NAME_STOP or c.isdigit() or c in WORDS or c in FILLER or c == "do" or unnamed:
            if words:
                break
            continue
        words.append(w)
        if len(words) == 3:
            break
    if not words:
        return None
    name = " ".join(words)
    return name if re.search(r"[\u0900-\u097f]", name) else name.title()


def roman_name(name: str) -> str:
    return romanize(name) if re.search(r"[\u0900-\u097f]", name) else name


def _phone(text: str, toks: list[str]) -> str | None:
    digits = re.sub(r"[\s-]", "", text)
    m = re.search(r"(?:\+?91)?([6-9]\d{9})(?!\d)", digits)
    if m:
        return m.group(1)
    run, best, repeat = "", "", 1
    for tok in [*toks, ""]:
        if tok in {"double", "डबल", "triple", "ट्रिपल"}:
            repeat = 2 if tok in {"double", "डबल"} else 3
        elif tok == "do" or (tok.isdigit() and len(tok) <= 2):
            run += ("2" if tok == "do" else tok) * repeat
            repeat = 1
        else:
            best, run = max(best, run, key=len), ""
    return best if re.fullmatch(r"[6-9]\d{9}", best) else None


# ---------------------------------------------------------------- answers and intents


def _choice(toks: list[str], expect: str | None) -> int | None:
    if expect != "slot":
        return None
    if "pehla" in toks or ("pehle" in toks and "wala" in " ".join(toks)):
        return 0
    if "doosra" in toks:
        return 1
    return None


def _yes_no(u: Understanding) -> None:
    toks = u.tokens
    yes = {"haan", "theek", "bilkul", "confirm", "kardo"} & set(toks)
    no = "nahi" in toks or "galat" in toks
    if "ji" in toks and len(toks) <= 3 and not no:
        yes = {"ji"}
    if "do" in toks and toks[-1] == "do" and len(toks) <= 4 and not no:
        yes = {"do"}
    if yes and no:
        # "haan theek hai, koi problem nahi" is yes. "nahi, theek nahi hai" is no: the first word decides.
        first = next(t for t in toks if t in {"haan", "nahi", "theek", "bilkul", "confirm", "kardo", "galat"})
        u.no = first in {"nahi", "galat"} or toks[toks.index(first) + 1 : toks.index(first) + 2] == ["nahi"]
        u.yes = not u.no
    else:
        u.yes, u.no = bool(yes), no


def _faq(toks: list[str], clinic: Clinic) -> str | None:
    if "fees" in toks or ("kitni" in toks and "doctor" in toks):
        return "fees"
    for item in clinic.faqs:
        if any(k in toks for k in item["any"]):
            return item["id"]
    return None


SEVERE = {"बहुत", "bahut", "तेज", "तेज़", "tez", "severe", "terrible", "very", "bad", "ज्यादा", "ज़्यादा", "zyada"}
BODY = set(
    "कमर kamar back पीठ peeth घुटने घुटना ghutne knee गला गले gala gale throat कान kaan ear आँख आंख aankh eye पैर पाँव pair leg foot "
    "हाथ haath hand कंधे कंधा kandhe shoulder गर्दन gardan neck जोड़ों jodon joints".split()
)


def _pain_place(toks: list[str], clinic: Clinic) -> bool:
    named = BODY | _symptoms(tuple(s for d in clinic.doctors for s in d.symptoms)) - {"dard"}
    return bool(named & set(toks))


def _intent(u: Understanding, clinic: Clinic, expect: str | None) -> str | None:
    toks = u.tokens
    has = set(toks).__contains__
    text = " ".join(toks)

    # Safety first: these win over everything else the caller says.
    if (
        has("emergency")
        or has("behosh")
        or has("accident")
        or has("seizure")
        or has("stroke")
        or has("poison")
        or has("suicide")
        or (has("seena") and (has("dard") or "tight" in toks or "भारी" in toks))
        or (has("saans") and (has("nahi") or "तकलीफ" in text or "taklif" in text or "takleef" in text or "दिक्कत" in text
            or "dikkat" in text or "फूल" in text or "phool" in text or "trouble" in toks or "not" in u.text.lower()
            or "difficulty" in toks or "can't" in u.text.lower()))
        or (has("khoon") and (has("nahi") or "बहुत" in toks or "bahut" in toks or "heavy" in toks or "lot" in toks))
        or ("heart" in toks and has("attack"))
        or has("हार्ट") and has("attack")
    ):  # fmt: skip
        return "emergency"
    if expect == "pain_place":  # we asked whether it is the chest or the breath
        if has("seena") or has("saans") or (u.yes and not _pain_place(toks, clinic)):
            return "emergency"
    elif has("dard") and SEVERE & set(toks) and not _pain_place(toks, clinic):
        return "severe_pain"
    if has("insaan") and (has("baat") or has("karao") or has("chahiye") or has("do") or len(toks) <= 4):
        return "human"
    if has("baat") and (has("karao") or "करनी" in toks or "karni" in toks) and u.doctor:
        return "human"
    if has("ruko") and len(toks) <= 3:
        return "wait"
    if has("phirse") or (has("phir") and has("bol")) or "क्या कहा" in u.text or "kya kaha" in u.text.lower():
        return "repeat"
    if (has("english") or (has("hindi") and not u.has_when)) and len(toks) <= 7:
        return "speak_english" if has("english") else "speak_hindi"

    if has("badalna"):
        return "reschedule"
    if has("cancel"):
        return "cancel"
    if has("meri") and has("appointment") and (has("kab") or has("check") or has("baje") and "कितने" in u.text):
        return "lookup"

    # Medicine advice is never given, only a doctor's appointment.
    if has("dawai") and not (has("lana") or has("report")):
        return "medical_advice"

    u.faq = _faq(toks, clinic)
    if u.faq and not (has("appointment") and u.has_when):
        return "faq"
    asks_presence = "baithte" in text or "बैठते" in text or "बैठती" in text or "available" in toks or "उपलब्ध" in toks
    if u.doctor and (asks_presence or has("kab")) and not u.day:
        return "doctor_hours"
    if has("appointment") or has("book") or has("dikhana") or (has("doctor") and has("chahiye")):
        return "book"
    if u.doctor and expect is None:
        return "book"
    if has("bye") or (has("dhanyavaad") and not u.has_when) or (has("bas") and expect == "more"):
        return "bye"
    if toks and set(toks) <= {"namaste", "ji", "haan"} and has("namaste"):
        return "greet"
    return None
