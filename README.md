# 📞 Voice AI Receptionist for Indian clinics (Hindi, Hinglish, English)

[![CI](https://github.com/digvijay-data/voice-ai-receptionist/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/voice-ai-receptionist/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688)
![Phone](https://img.shields.io/badge/phone-Twilio%20%7C%20Exotel-F22F46)
![Speech](https://img.shields.io/badge/speech-runs%20locally%20on%20CPU-1f7a63)
![Claude](https://img.shields.io/badge/LLM-Claude%20(optional)-D97757)
[![Live demo](https://img.shields.io/badge/live%20demo-listen%20to%20calls-f2b544)](https://digvijay-data.github.io/voice-ai-receptionist/)
![License](https://img.shields.io/badge/license-MIT-green)

**Asha answers the clinic's phone.** She understands *"mujhe daant mein dard hai, kal shaam ko dikhana hai"*, finds a
free slot, reads it back, books it, and sends an SMS. You can interrupt her in the middle of a sentence. She knows
that *"haan haan"* is only a nod. In an emergency she stops everything, tells the caller to dial 112, and connects
the staff.

It runs **without any API key**: speech recognition, dialogue and voice all run on a normal CPU. Add Twilio or Exotel
and it answers a real number.

![A call, with the calendar updating](docs/screenshots/demo.gif)

🔊 **[Listen to the recorded calls](https://digvijay-data.github.io/voice-ai-receptionist/)** (the GIF is a live browser call at double speed, without sound)

---

## The business problem

A small clinic has one person at the desk. While they talk to a patient, the phone rings out. It also rings at 8 in
the morning and at 9 at night, and the caller books with the next clinic on Google. Most callers want one of five
simple things: book, move, cancel, fees, timings.

Ordinary phone bots do not solve this in India. "Press 1 for appointments" loses people, English-first voice bots do
not follow Hinglish, and most of them wait too long after you speak and stop talking whenever you say "haan".

## How this project solves it

| Need | What Asha does |
|---|---|
| Speaks like the caller | Hindi, Hinglish and English, and she switches in the middle of a call. Understands *saadhe paanch*, *parso*, *agle somvaar*, *pehla wala* |
| Feels like a conversation | Starts working on the answer during your first short pause. Waits longer after *"mera naam…"* than after *"haan ji"* |
| Can be interrupted | *"Nahi nahi, chhe baje"* stops her mid-sentence. *"Haan haan"* and *"achha"* do not |
| Never books wrongly | Slots come only from the database. Every booking is read back and needs a yes. A database index makes double booking impossible |
| Safe for a clinic | Chest pain, breathing trouble, stroke, seizures, poisoning and similar go to 112 and staff before anything else. If the caller has severe pain and the place was not clear, she asks. Never suggests a medicine |
| Fewer no-shows | An SMS reminder goes out the day before, once, and never at night |
| Never a dead line | When all lines are busy the call rings the reception, and the caller is noted for a call-back. Calls have a time limit |
| Private | Only the caller's own number can see, move or cancel an appointment. Transcripts, names and numbers are deleted after 90 days (you choose). Dashboard masks numbers in the call list |
| A person when it matters | Transfers during reception hours, and notes a call-back at night |
| Honest | Says that she is an AI in her first sentence |

### Final output

- A **phone agent** for Twilio Media Streams and Exotel AgentStream, and a **browser call** to try it with your microphone.
- A **front-desk dashboard**: live transcript, schedule that fills as calls happen, call-back list, call outcomes.
- An **evaluation kit** that phones the agent with a synthetic caller and measures what the caller experiences.

---

## Architecture

![Architecture](docs/architecture.png)

| Layer | Default, no keys | Live options |
|---|---|---|
| Phone | Browser microphone | Twilio or Exotel, both as 8 kHz WebSocket audio |
| Voice activity | Silero VAD | Same |
| Speech to text | Omnilingual 300M for a fast draft, Qwen3-ASR 0.6B when the draft is unclear (ONNX, CPU) | Sarvam Saaras v4 |
| Dialogue | Own Hinglish understanding and a frame-based dialogue manager | Claude with strict tools. The same checks decide what may happen |
| Text to speech | Piper voices | Sarvam Bulbul v3 |
| Data | SQLite | Postgres |

Three ideas do most of the work:

1. **Two recognisers.** The fast model answers in about 0.2 s but makes mistakes. Its draft is used only if every
   important word in it makes sense at this point of the call. Otherwise the accurate model listens to the same audio.
2. **The words decide whose turn it is.** A fixed silence timeout is either rude or slow. Here *"mera naam"* gets
   1.3 s of patience and a clear *"haan ji"* gets 0.35 s.
3. **The LLM is not in charge.** With Claude switched on, a booking still needs a held slot and a new caller turn
   after the read-back. Emergencies never reach the model. If the API fails, the built-in rules answer.

---

## Screenshots

| Dashboard and recorded calls | During a call |
|---|---|
| ![](docs/screenshots/dashboard.png) | ![](docs/screenshots/call.png) |

---

## Results

### Complete spoken calls

`python -m eval.calls`: a simulated caller **speaks** to the real server over the Twilio protocol, in real time, through an
8 kHz line with street noise. It nods, interrupts, changes its mind, and repeats itself when it is not understood. Every
number is measured **on the caller's side**, on a 4-core CPU without a GPU. Two complete runs of 10 calls:

| What the caller notices | Result |
|---|---|
| Calls where the right thing was in the calendar at the end | **18 of 20** |
| From my last word to her first word | **1.0 s** median, 2.3 s at the 95th percentile (86 answers) |
| From my interruption to silence | 0.74 s median (6 interruptions) |
| "Haan haan" that made her stop | 0 of 6 |

For comparison, a [2026 study](https://arxiv.org/abs/2611.19118) that also measured on the listener's side reports medians of
2.4 to 3.1 s for popular voice agent stacks. The test conditions differ, so read that as context and not as a race.

What went wrong in the two failed calls: *"chhe baje"* was heard as *"kuchh hai baje"* and she booked the first evening
slot. She now asks for the hour again instead of guessing. In the other, *"gyarah"* was heard as *"nau"*, and the call
ended without a change to the calendar. Earlier runs, before fixes, were worse (8 of 10).
The fixes that came after these runs, and the later additions (more emergencies, reminders, the limit on parallel calls), were
checked with single calls and the tests, not with a third full run.
Results: [run 1](eval/results/calls.json), which has the recordings, and [run 2](eval/results/calls_2.json).

### Understanding through phone noise

`python -m eval.speech`: 32 sentences, two voices, 15 dB signal to noise. Scored on meaning (day, time, doctor, intent).

| Recogniser | Understood | Median time | 95th percentile |
|---|---|---|---|
| Fast draft only | 82.8% | 0.23 s | 0.30 s |
| Accurate model only | 89.1% | 1.24 s | 1.81 s |
| **Both, as used here** | **93.8%** | **0.25 s** | 1.59 s |

The vocabulary was improved while looking at these sentences, so expect lower numbers on new ones.

### Conversations in text

`python -m eval.conversations`: scored on the final state of the database, checked in CI on every push.

| Set | First run, before looking | Now |
|---|---|---|
| Development (12) | | 12 |
| Held-out (20) | **13** | 19 |
| Fresh, written after those fixes (15) | **12** | 15 |

The first-run column is the honest estimate for new callers. The "now" column shows that the mistakes were fixed. One
label in the held-out set was wrong and was corrected.

---

## Run it

Needs Python 3.12 or 3.13, about 1.5 GB of disk for the speech models and 4 GB of free memory.

```bash
git clone https://github.com/digvijay-data/voice-ai-receptionist.git
cd voice-ai-receptionist
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m receptionist.models               # downloads the speech models, once
python -m receptionist.demo                 # optional: two simulated weeks for the dashboard
uvicorn --factory receptionist.api:create_app
```

Open http://localhost:8000, press **Start a call** and say *"mujhe daant mein dard hai"*. Headphones work best.

With Docker and Postgres: `docker compose up --build`.

**Your own clinic:** edit [`clinic.yaml`](receptionist/data/clinic.yaml) (doctors, slots, fees, holidays, answers).
**A real phone number:** follow [docs/SETUP.md](docs/SETUP.md). It also covers privacy.
**Claude for the dialogue:** set `BRAIN=claude` and `ANTHROPIC_API_KEY`. All settings are in [`.env.example`](.env.example).

### Test it

```bash
pytest                                      # no models needed, about a minute
python -m eval.conversations                # text conversations, scored on the database
python -m receptionist.models --eval        # voices for the simulated callers
python -m eval.speech                       # understanding through phone noise
python -m eval.calls                        # ten complete spoken calls in real time, about 10 minutes
```

## Project layout

```
receptionist/
  call.py  turns.py        one live call: turn-taking, interruptions, playback
  nlu.py  lexicon.py       Hinglish understanding, and repair of misheard words
  brain.py  claude_brain.py   dialogue: built-in rules, or Claude with guarded tools
  store.py                 calendar, holds, call log, SMS outbox
  speech/                  local models and Sarvam AI
  lines.py  api.py         Twilio, Exotel, browser, dashboard API
  web/                     dashboard, plain HTML and JavaScript
eval/                      simulated caller, test sets, results
tests/
```

## Limits

- **All callers in the tests are synthetic voices.** Real accents, bad networks and crying children are harder.
  Run it on after-hours calls first and read the transcripts.
- **Names are the weakest part.** In run 1 all four new Hindi names were right, in run 2 all four were
  misspelt (*Rahul Verma* became *Rafal Barma*). The read-back and the SMS catch some of it, and the caller's number is
  stored correctly in any case.
- Twilio and Exotel are tested against their documented protocol, not on a live number. Sarvam AI and Claude are
  tested with stand-in servers, because no keys were available. The tables above therefore cover only the local setup.
- One local call uses most of a 4-core machine. For several calls at once, use hosted speech or a GPU.
- **The default local voices are licensed for non-commercial use only** (Piper, CC BY-NC-SA 4.0). For a paying clinic,
  use Sarvam's voices or put another voice in [`speech/local.py`](receptionist/speech/local.py).
- This is a front desk, not a medical device. The emergency phrases need review by a clinician before real use.

## Credits and licence

The code is under the [MIT licence](LICENSE). The clinic, doctors and patients are fictional. Models are downloaded, not
included: Omnilingual ASR (Meta, Apache 2.0), Qwen3-ASR (Alibaba), Silero VAD and
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). The recorded calls use the [Piper](https://github.com/OHF-Voice/piper1-gpl) voices
Priyamvada, Pratham, Rohan, HFC Female and Ryan, so those recordings may be shared for non-commercial use only. The font is
[Mukta](receptionist/web/fonts) (OFL).
