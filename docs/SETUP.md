# Connecting a real phone number

You need a server with a public HTTPS address. Real-time speech on the CPU needs about 4 modern cores per
simultaneous call; with `SPEECH=sarvam` the server only moves audio and one small machine can carry many calls.

Set these in `.env` first (the server refuses to start in public without them):

```bash
PUBLIC_URL=https://reception.your-clinic.in
ADMIN_TOKEN=...            # open the dashboard with https://.../?token=...
```

## Your clinic

Copy `receptionist/data/clinic.yaml`, change the doctors, fees, slots, holidays, answers and the **hand-off number**,
and point `CLINIC_FILE` at it. No code changes are needed.

- `symptoms` decide which doctor a caller gets. List any word people use, in either script: `[आँख, aankh, eye]`.
- `gender: m` makes the Hindi verbs right for a male doctor.
- `address_sms` is sent to callers who ask where you are. `reminder_hours: 24` sends a reminder the day before.

## Twilio

1. Set `TWILIO_ACCOUNT_SID` and `TWILIO_AUTH_TOKEN`. Every webhook is checked against Twilio's signature.
2. On the number's page, set "A call comes in" to `https://reception.your-clinic.in/twilio/voice` (HTTP POST).
3. For confirmation SMS, set `TWILIO_FROM`. SMS to Indian numbers may need a registered DLT template: ask your provider.

When the conversation ends, Twilio asks `/twilio/after` what to do: dial the reception (hand-off, emergency) or hang up.

## Exotel (Indian numbers)

1. Set `STREAM_TOKEN` to a long random string.
2. In App Bazaar, add a **Voicebot** applet with the URL `wss://exotel:STREAM_TOKEN@reception.your-clinic.in/exotel/stream`.
3. After it, add a **Passthru** applet with `https://reception.your-clinic.in/exotel/after?token=STREAM_TOKEN`. It
   answers 200 when the caller needs a person (put a **Connect** applet that rings the reception on this branch) and
   302 otherwise (put a **Hangup** applet there).

## Before real patients call

- The local Piper voices are for non-commercial use only. For a paying clinic use `SPEECH=sarvam` or a voice you may use.
- Test in shadow first: forward only after-hours calls for a week and read the transcripts daily.
- Tell callers that it is an AI (the greeting does) and that the conversation is transcribed.
- Names, phone numbers and complaints are personal data under India's DPDP Act. Transcripts are stored in your database;
  audio is never stored. `RETENTION_DAYS` (default 90) deletes transcripts, names, numbers, sent messages and past
  appointments after that time. Only the call counts for the reports stay. Copy visits you must keep to your records first.
- Hosted options send data out: `SPEECH=sarvam` sends the caller's audio to Sarvam AI, `BRAIN=claude` sends the
  transcript to Anthropic. The default Claude model (`claude-opus-5-6`) requires 30-day data retention; set
  `CLAUDE_MODEL` to another model if your agreement needs zero retention.
- Have someone medically responsible review the emergency wording and the list of emergency phrases.
