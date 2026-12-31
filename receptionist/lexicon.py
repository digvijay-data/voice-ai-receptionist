"""One vocabulary for three ways of writing the same speech.

Speech recognisers return "कल शाम पाँच बजे", "kal shaam 5 baje" or "tomorrow evening at five" for the same
request. Every token is mapped to one canonical word, so the understanding rules are written once.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from rapidfuzz import fuzz, process

# canonical -> spellings (Devanagari, Roman Hindi, English)
WORDS: dict[str, str] = {
    # answers
    "haan": "हाँ हां हा हादी हाडी हार्डी हाँदी haan han haa ha yes yeah yep yup हाँजी हांजी हाजी",
    "ji": "जी जि ji jee",
    "nahi": "नहीं नही ना नहि नई nahi nahin nahee na no nope not नो मत mat",
    "theek": "ठीक ठिक theek thik ok okay ओके ओक fine sahi सही alright",
    "bilkul": "बिल्कुल बिलकुल bilkul sure श्योर absolutely definitely",
    "confirm": "कन्फर्म कंफर्म कनफर्म कन्फ़र्म कनफ़र्म फर्म confirm confirmed pakka पक्का",
    "achha": "अच्छा अच्छ accha acha achha hmm हम्म हम हूँ हूं hm mm uhhuh right",
    "galat": "गलत ग़लत galat wrong incorrect",
    # verbs that matter
    "kardo": "करदो करदीजिए kardo kardijiye",
    "kar": "कर करो kar karo",
    "do": "दो do dedo",
    "dijiye": "दीजिए दीजिये दिजिए dijiye dijie",
    "chahiye": "चाहिए चाहिये chahiye chaiye chahie want need",
    "book": "बुक बुकिंग book booking",
    "appointment": "अपॉइंटमेंट अपोइंटमेंट अपोइंटमेट अपॉइन्टमेंट अपाइंटमेंट अप्वाइंटमेंट अपॉइंटमैंट अपॉइंमेंट पॉइंटमेंट appointment appointments"
    " apointment appoinment slot स्लॉट स्लोट स्लौठ number नंबर नम्बर",
    "dikhana": "दिखाना दिखवाना दिखाने दिखवाने dikhana dikhwana see consult visit मिलना milna",
    "cancel": "कैंसिल कैंसल केंसिल कैन्सल कैंसेल cancel रद्द radd",
    "badalna": "बदल बदलना बदलनी बदलवाना बदलवानी badal badalna badalni reschedule रीशेड्यूल रिशेड्यूल रेशेड्यूल change चेंज shift शिफ्ट postpone"
    " पोस्टपोन prepone move",
    "check": "चेक check पता pata",
    "kab": "कब kab when",
    "meri": "मेरी मेरा मेरे meri mera mere my",
    "naam": "नाम naam nam name",
    "bol": "बोल बोलरहा bol speaking",
    "baat": "बात baat talk speak",
    "karao": "कराइए कराईये कराई कराइये कराईए कराओ करवाइए करा करवा करवाओ karao karaiye karwa connect कनेक्ट transfer ट्रांसफर",
    "insaan": "इंसान इनसान इन्सान insaan insan human person आदमी aadmi staff स्टाफ receptionist रिसेप्शनिस्ट रिसेप्शन"
    " reception agent एजेंट operator ऑपरेटर manager मैनेजर",
    "ruko": "रुको रुकिए रुकिये रुक ruko rukiye wait stop सुनो सुनिए suno suniye listen",
    "phirse": "दोबारा दुबारा dobara dubara repeat रिपीट pardon",
    "phir": "फिर phir fir again",
    "bye": "बाय बाई bye goodbye अलविदा रखता रखती rakhta",
    "dhanyavaad": "धन्यवाद शुक्रिया थैंक्यू थैंक थैंक्स dhanyavaad dhanyawad shukriya thanks thank thankyou",
    "namaste": "नमस्ते नमस्कार namaste namaskar hello हेलो हैलो hi hey",
    "bas": "बस bas nothing कुछनहीं",
    "english": "इंग्लिश अंग्रेजी अंग्रेज़ी english angrezi",
    "hindi": "हिंदी हिन्दी hindi",
    # time
    "aaj": "आज aaj today",
    "kal": "कल kal tomorrow",
    "parso": "परसों परसो परसु parso parson",
    "somvaar": "सोमवार मंडे somvar somvaar monday",
    "mangalvaar": "मंगलवार मंगल ट्यूज़डे ट्यूसडे mangalvar mangalwar mangal tuesday",
    "budhvaar": "बुधवार बुध वेडनेसडे वेंसडे budhvar budhwar budh wednesday",
    "guruvaar": "गुरुवार गुरूवार बृहस्पतिवार वीरवार थर्सडे guruvar guruwar veervar thursday",
    "shukravaar": "शुक्रवार फ्राइडे shukravar shukrawar friday",
    "shanivaar": "शनिवार सैटरडे shanivar shaniwar saturday",
    "ravivaar": "रविवार इतवार संडे ravivar itvar sunday",
    "subah": "सुबह सुबाह सुभ सुभा सवेरे subah subha savere morning",
    "dopahar": "दोपहर दुपहर dopahar dopeher afternoon noon",
    "shaam": "शाम साम shaam sham evening",
    "raat": "रात raat night",
    "baje": "बजे बाजे बचे बजकर baje bajay बजेका oclock",
    "saadhe": "साढ़े साढे साड़े सारे तारे sadhe saadhe sade saade sarhe",
    "sava": "सवा सवाई sava sawa",
    "paune": "पौने paune pone",
    "dedh": "डेढ़ डेढ dedh",
    "dhai": "ढाई ढाइ dhai dhaai",
    "half": "half",
    "quarter": "quarter",
    "tareekh": "तारीख तारिख tareekh tarikh date डेट",
    "agle": "अगले अगला agle agla next नेक्स्ट",
    "hafte": "हफ्ते हफ़्ते हफ्ता hafte hafta week",
    "baad": "बाद baad after",
    "pehle": "पहले pehle pahle before",
    "pehla": "पहला पहली पहलेवाला pehla pehli pahla first",
    "doosra": "दूसरा दूसरी doosra dusra doosri dusri second",
    "jaldi": "जल्दी जल्द jaldi earliest soonest urgent अर्जेंट asap",
    "koibhi": "anytime any कोईभी",
    "january": "जनवरी january jan",
    "february": "फरवरी फ़रवरी february feb",
    "march": "मार्च march",
    "april": "अप्रैल april",
    "may": "मई may",
    "june": "जून june",
    "july": "जुलाई july",
    "august": "अगस्त august",
    "september": "सितंबर सितम्बर september",
    "october": "अक्टूबर october",
    "november": "नवंबर नवम्बर november",
    "december": "दिसंबर दिसम्बर december dec",
    # symptoms and services
    "doctor": "डॉक्टर डॉ डाक्टर डॉर doctor dr",
    "dant": "दाँत दांत डांत डाँत दान्त दाँतों दांतों डेंटल डेंटिस्ट dant daant dentist dental tooth teeth toothache",
    "cavity": "कैविटी cavity कीड़ा filling फिलिंग",
    "rootcanal": "rootcanal rct",
    "braces": "ब्रेसेस ब्रेसिज़ braces aligners",
    "masude": "मसूड़े मसूड़ों मसूढ़े masude masoode gums gum",
    "scaling": "स्केलिंग scaling cleaning क्लीनिंग",
    "skin": "स्किन त्वचा चमड़ी skin derma dermatologist chehre चेहरे",
    "pimple": "पिंपल पिंपल्स पिम्पल पिम्पल्स मुहांसे मुहाँसे मुँहासे pimple pimples acne muhase",
    "hairfall": "hairfall बाल baal bal hair",
    "khujli": "खुजली khujli itching rash रैश रैशेज",
    "daag": "दाग दाद daag",
    "allergy": "एलर्जी allergy",
    "bukhar": "बुखार बुख़ार फीवर bukhar bukhaar fever",
    "khansi": "खांसी खाँसी khansi khaansi cough",
    "jukam": "जुकाम ज़ुकाम सर्दी jukam zukam sardi cold",
    "petdard": "पेट pet stomach",
    "sardard": "सिर सिरदर्द sirdard sardard headache",
    "sugar": "शुगर sugar diabetes",
    "bp": "बीपी bp",
    "checkup": "चेकअप checkup",
    "kamzori": "कमज़ोरी कमजोरी kamzori weakness",
    "ulti": "उल्टी ulti vomiting",
    "dard": "दर्द dard pain",
    # questions about the clinic
    "fees": "फीस फ़ीस फीज fees fee charge charges चार्ज पैसे paise kharcha खर्चा price cost",
    "kitni": "कितनी कितना कितने kitni kitna kitne much",
    "timing": "टाइमिंग timing timings",
    "khula": "खुला खुलता खुला-है khula khulta open ओपन",
    "band": "बंद band closed close",
    "address": "एड्रेस पता-है address",
    "kahan": "कहाँ कहां किधर kahan kaha where",
    "location": "लोकेशन location",
    "parking": "पार्किंग parking",
    "gaadi": "गाड़ी gaadi gadi",
    "upi": "यूपीआई upi gpay paytm पेटीएम",
    "card": "कार्ड card",
    "cash": "कैश cash",
    "payment": "पेमेंट payment pay",
    "insurance": "इंश्योरेंस इन्शुरन्स बीमा insurance bima",
    "cashless": "कैशलेस cashless mediclaim मेडिक्लेम",
    "ayushman": "आयुष्मान ayushman",
    "report": "रिपोर्ट रिपोर्ट्स report reports",
    "lana": "लाना lana bring",
    "dawai": "दवाई दवा गोली dawai dawa medicine tablet goli टेबलेट dose डोज़ antibiotic",
    # emergencies
    "seena": "सीने सीना छाती seene seena chhati chest",
    "saans": "साँस सांस सास saans breath breathing",
    "behosh": "बेहोश behosh unconscious fainted",
    "khoon": "खून ख़ून khoon blood bleeding ब्लीडिंग",
    "ruknahi": "रुक-नहीं",
    "accident": "एक्सीडेंट accident",
    "emergency": "इमरजेंसी इमर्जेंसी emergency ambulance एम्बुलेंस एंबुलेंस",
    "attack": "अटैक attack",
    "stroke": "स्ट्रोक stroke लकवा lakwa lakva paralysis",
    "seizure": "दौरा दौरे daura daure seizure seizures convulsions मिर्गी mirgi",
    "poison": "ज़हर जहर zeher zehar poison poisoned",
    "suicide": "आत्महत्या खुदकुशी ख़ुदकुशी khudkushi aatmahatya suicide",
}

HINDI_NUMBERS = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस "
    "पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस "
    "बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन "
    "अट्ठावन उनसठ"
).split()
ENGLISH_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty"
).split()
_NUMBER_VARIANTS = {
    0: "शुन्य शुने ज़ीरो जीरो shunya oh",
    1: "ek वन",
    2: "टू",
    3: "teen थ्री",
    4: "char chaar फोर",
    5: "पांच पाच paanch panch फाइव",
    6: "छे छै छैः छः छ chhe chhah che छहे सिक्स",
    7: "saat sat साथ सेवन",
    8: "aath ath एट",
    9: "nau नव नाइन",
    10: "das dus टेन",
    11: "gyarah gyara ग्यारा ज्ञारह इलेवन",
    12: "barah bara बारा ट्वेल्व",
    13: "terah",
    14: "chaudah",
    15: "pandrah पन्द्रह",
    16: "solah",
    17: "satrah",
    18: "atharah अट्ठारह",
    19: "unnis",
    20: "bees",
    21: "ikkis twentyone",
    22: "bais twentytwo",
    23: "teis twentythree",
    24: "chaubis twentyfour",
    25: "pachchis twentyfive पचीस",
    26: "chhabbis twentysix",
    27: "sattais twentyseven",
    28: "atthais twentyeight",
    29: "untis twentynine",
    30: "tees thirty तीस थर्टी",
    31: "ikattis thirtyone",
    45: "forty-five paintalis",
}
# Multi-word phrases joined before tokens are looked up.
PHRASES = [
    (r"\broot canal\b|रूट कैनाल|रूट केनाल", "rootcanal"),
    (r"\bhair ?fall\b|\bhair loss\b", "hairfall"),
    (r"\bday after tomorrow\b", "parso"),
    (r"\b(talk|speak) (to|with) (someone|somebody)\b", "baat insaan"),
    (r"\bas soon as possible\b|\bfirst available\b|जितनी जल्दी हो|\bjitni jaldi ho\b", "jaldi"),
    (r"आगे बढ़ा\S*|\baa?ge badh?a\S*|पीछे करना|\bpeeche karna\b", "badalna"),
    (r"\bsame day\b|उसी दिन|\busi din\b", "sameday"),
    (r"\bo'? ?clock\b", "baje"),
    (r"(?<=\d)\s*a\.?\s?m\b\.?|\b(?<=[a-z] )a\.m\b\.?|(?<=[enrtx] )am\b(?=$|[ ,.?]*(?:$|with|for|on|please))", " subah"),
    (r"\bp\.?\s?m\b\.?|(?<=\d)\s*p\.?\s?m\b\.?", " shaam"),
    (r"कर दो\b|\bkar do\b", "kardo"),
    (r"कर दीजि[एय]े?|\bkar dijiye\b|कर दें", "kardo"),
    # what recognisers make of "कर दीजिए" and "साढ़े" on a bad line
    (r"कर ?द[ेीिa] ?[जछचए][^ ]*(?: [एये]+\b)?", "kardo"),
    (r"सा[डढर][़]? ?[हढ]े(?= )", "saadhe"),
    (r"पर ?स[ोु]ं?(?= |$|[,.।])", "परसों"),
    (r"कुछ(?:े| है| हे) बजे", "को छह बजे"),
    (r"दो पहर", "दोपहर"),
    (r"(सोम|मंगल|बुध|गुरु|शुक्र|शनि|रवि)[, ]+वार", r"\1वार"),
    (r"धन्य वाद|धम्य बाद", "धन्यवाद"),
    (r"कोई भी|\bkoi bhi\b", "koibhi"),
    (r"फिर से|\bphir se\b|\bsay that again\b|\bonce more\b", "phirse"),
    (r"चेक अप|\bcheck up\b", "checkup"),
    (r"का?न ?फ[़]?[र]्?म", "confirm"),
    (r"\bg pay\b|गूगल पे|फोन पे|\bgoogle pay\b|\bphone ?pe\b", "upi"),
    (r"यू ?पी ?आई", "upi"),
    (r"बी ?पी\b", "bp"),
    (r"\btwenty (one|two|three|four|five|six|seven|eight|nine)\b", r"twenty\1"),
    (r"\bthirty one\b", "thirtyone"),
    (r"एक्स ?रे|\bx-?ray\b", "report"),
]

_LOOKUP: dict[str, str] = {}
NUMBERS: dict[str, int] = {}


def _clean(token: str) -> str:
    """Remove nukta and unify chandrabindu/anusvara so spelling variants collide."""
    token = unicodedata.normalize("NFD", token.lower()).replace("\u093c", "")
    return unicodedata.normalize("NFC", token).replace("ँ", "ं").replace("\u200d", "").replace("\u200c", "")


for canonical, spellings in WORDS.items():
    _LOOKUP[canonical] = canonical
    for spelling in spellings.split():
        _LOOKUP.setdefault(_clean(spelling), canonical)
for value, word in enumerate(HINDI_NUMBERS):
    NUMBERS[_clean(word)] = value
for value, word in enumerate(ENGLISH_NUMBERS):
    NUMBERS[word] = value
for value, words in _NUMBER_VARIANTS.items():
    for word in words.split():
        NUMBERS.setdefault(_clean(word), value)

_TOKEN = re.compile(r"\d{1,2}[:.]\d{2}|\d+|[^\W\d_]+(?:[\u0900-\u097f\u200c\u200d]*[^\W\d_]*)*", re.UNICODE)
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_HINDI_FUNCTION_WORDS = set(
    "hai hain ho hoon hun ka ki ke ko se me mein main mai aur ya kya kaise kab kahan par pe tha thi raha rahi rahe wala wali"
    " bhi toh to ji haan nahi mera meri mujhe aap apna baje kal aaj parso subah shaam chahiye dijiye karo kar".split()
)
_ENGLISH_FUNCTION_WORDS = set(
    "i the a an is are am my me you your to for at on of with and or can could would please what when where how it this"
    " that do does want need have".split()
)


def _sound(word: str) -> str:
    """Collapse sounds that a phone line and a recogniser mix up (श/स, ब/व, aspirated/plain, long/short vowels)."""
    return word.translate(_SOUNDS)


_SOUNDS = str.maketrans("शषभवखघछझठढथधफणङञईऊऐऔीूैौॉऑड", "ससबबकगचजटडतदपननयइउएओिुेोोओद", "ंँ्ः")
_KNOWN = {w: _LOOKUP[w] for w in _LOOKUP if len(w) >= 4 and _DEVANAGARI.match(w)}
_KNOWN |= {w: str(n) for w, n in NUMBERS.items() if len(w) >= 4 and _DEVANAGARI.match(w)}
_BY_SOUND = {_sound(w): meaning for w, meaning in _KNOWN.items()}


@lru_cache(4096)
def repair(token: str) -> str | None:
    """The known word that sounds like this one: "ग्ञारह" -> 11, "धमयबाद" -> dhanyavaad. None if nothing is close."""
    if len(token) < 4 or not _DEVANAGARI.match(token):
        return None
    match = process.extractOne(_sound(token), list(_BY_SOUND), scorer=fuzz.ratio, score_cutoff=78)
    return _BY_SOUND[match[0]] if match else None


def _known(word: str) -> str | None:
    return str(NUMBERS[word]) if word in NUMBERS else _LOOKUP.get(word)


@lru_cache(4096)
def unglue(token: str) -> tuple[str, str] | None:
    """ "सुबहदस" -> (subah, 10): on fast speech recognisers often drop the space between two words."""
    if len(token) < 5 or not _DEVANAGARI.match(token):
        return None
    for cut in range(len(token) - 2, 1, -1):
        head, tail = _known(token[:cut]), _known(token[cut:])
        if head and tail and (cut > 2 or head.isdigit()) and token[cut] not in _MATRAS and token[cut] not in "ंँ्":
            return head, tail
    return None


_HOURS = {_sound(_clean(HINDI_NUMBERS[n])): str(n) for n in range(1, 13)}
_MEANINGS = set(_LOOKUP.values())


def _hour(token: str) -> str | None:
    """Before "baje" only twelve words make sense, so a weaker likeness is enough: "छ्ह बजे" is six."""
    match = process.extractOne(_sound(token), list(_HOURS), scorer=fuzz.ratio, score_cutoff=60)
    return _HOURS[match[0]] if match else None


def tokens(text: str, fix: bool = False, keep: frozenset[str] = frozenset()) -> list[str]:
    """Split text into canonical tokens. Numbers become digits; unknown words are kept as they are.

    With `fix`, unknown words are replaced by the known word they sound like, except those in `keep`.
    """
    text = text.lower().replace("’", "'")
    for pattern, replacement in PHRASES:
        text = re.sub(pattern, replacement, text)
    out = []
    for raw in _TOKEN.findall(text):
        token = _clean(raw)
        if token == "दो" or token == "do":
            out.append("do")  # "two" or "give": decided by context in nlu
        elif token in NUMBERS:
            out.append(str(NUMBERS[token]))
        elif fix and token not in _LOOKUP and token not in keep and (pair := unglue(token)):
            out.extend(pair)
        else:
            plain = token.replace("ं", "")  # recognisers add nasal dots: "आँज" is "आज"
            out.append(_LOOKUP.get(token) or (fix and token not in keep and (_LOOKUP.get(plain) or repair(token))) or token)
    if fix:
        for i in range(len(out) - 1):
            if out[i + 1] == "baje" and out[i] not in _MEANINGS and out[i] not in keep and _DEVANAGARI.match(out[i]):
                out[i] = _hour(out[i]) or out[i]
    return out


def detect_language(text: str, current: str = "hi") -> str:
    """Hindi/Hinglish gets Hindi replies, English gets English. One-word answers keep the current language."""
    if _DEVANAGARI.search(text):
        return "hi"
    words = re.findall(r"[a-z']+", text.lower())
    hindi = sum(w in _HINDI_FUNCTION_WORDS for w in words)
    english = sum(w in _ENGLISH_FUNCTION_WORDS for w in words)
    if hindi == english or len(words) < 3:
        return current
    return "hi" if hindi > english else "en"


_ENGLISH_BY_EAR = {
    _clean(w)
    for w in "आई वांट वॉन्ट वान्ट टू विद एन माई माय यू द दी इज इज़ फॉर फ़ॉर प्लीज प्लीज़ नेम हैव कैन वुड लाइक टुमॉरो टुमारो मॉर्निंग "
    "ईवनिंग यस थैंक ऐट एट इन एंड वाट व्हाट हाउ नीड".split()
}


def sounds_english(text: str) -> bool:
    """True for "आई वांट टू बुक": English speech written down by a recogniser that was told to expect Hindi."""
    words = [_clean(w) for w in _TOKEN.findall(text)]
    hits = sum(w in _ENGLISH_BY_EAR for w in words)
    return hits >= 2 and hits >= 0.3 * len(words)


_CONSONANTS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
        "k kh g gh n ch chh j jh n t th d dh n t th d dh n p f b bh m y r l v sh sh s h".split(),
        strict=True,
    )
)
_VOWELS = dict(zip("अआइईउऊऋएऐओऔऑ", "a a i i u u ri e ai o au o".split(), strict=True))
_MATRAS = dict(zip("ािीुूृेैोौॉ", "a i i u u ri e ai o au o".split(), strict=True))


def romanize(text: str) -> str:
    """Readable Roman form of a Devanagari name ("राहुल वर्मा" -> "Rahul Varma") for records and SMS."""
    words = []
    for word in unicodedata.normalize("NFD", text).replace("\u093c", "").split():
        out = ""
        for i, ch in enumerate(word):
            following = word[i + 1] if i + 1 < len(word) else ""
            if ch in _CONSONANTS:
                out += _CONSONANTS[ch]
                if following and following not in _MATRAS and following != "्":
                    rest_has_vowel = any(c in _MATRAS or c in _VOWELS for c in word[i + 1 :])
                    second_last = i > 0 and i + 2 < len(word) and word[i + 2] in _MATRAS and word[i - 1] != "्"
                    if not (second_last and rest_has_vowel):
                        out += "a"
            elif ch in _VOWELS:
                out += _VOWELS[ch]
            elif ch in _MATRAS:
                out += _MATRAS[ch]
            elif ch in "ंँ":
                out += "ng" if following == "ह" else "n"
            elif ch.isascii():
                out += ch
        words.append(out.capitalize())
    return " ".join(words)
