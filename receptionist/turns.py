"""Turn-taking: when has the caller finished, and is this an interruption or just "haan haan"?

A fixed silence timeout is either rude (cuts off "mera naam... Rahul Verma") or slow. Here the transcription starts
at the first short pause, and the words decide how much more silence is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .nlu import Understanding

PAUSE_MS = 220  # silence that starts a speculative transcription
INTERRUPT_MS = 600  # speech this long over the agent is an interruption, whatever the words are
SILENCE_MS = 7000  # the caller said nothing after a question

QUICK_MS, NORMAL_MS, PATIENT_MS = 350, 600, 1300
# Endings after which a sentence is not finished: "mera naam...", "kal shaam ko...", "aur..."
OPEN_ENDINGS = {
    "naam", "और", "aur", "and", "मैं", "main", "से", "to", "for", "with", "at", "is", "को", "ko", "का", "ka", "की", "ki", "के", "ke",
    "लेकिन", "but", "lekin", "मुझे", "mujhe", "my", "meri", "the", "a", "या", "ya", "or", "तो", "um", "uh", "doctor", "saadhe", "sava",
    "paune", "i", "मतलब", "matlab",
}  # fmt: skip


def silence_needed(u: Understanding, expect: str | None) -> int:
    """How long to wait after these words before taking the turn, in ms."""
    if not u.tokens:
        return PATIENT_MS
    if u.tokens[-1] in OPEN_ENDINGS:
        return PATIENT_MS
    if expect == "phone" and not u.phone:
        return PATIENT_MS
    answered = {
        "confirm": u.yes or u.no,
        "confirm_cancel": u.yes or u.no,
        "offer_booking": u.yes or u.no,
        "more": u.yes or u.no,
        "pain_place": u.yes or u.no,
        "slot": bool(u.at or u.choice is not None),
        "time": bool(u.at),
        "day": bool(u.day and u.at),
        "name": bool(u.name and len(u.name.split()) >= 2),
    }.get(expect or "", False)
    if answered or u.intent in {"emergency", "human", "bye", "wait"}:
        return QUICK_MS
    return NORMAL_MS


@dataclass
class Turn:
    """Frame-by-frame bookkeeping of one stretch of caller speech. Times are in ms of audio, not wall clock."""

    lag_ms: int
    speaking: bool = False
    speech_ms: float = 0  # length of the current stretch, pauses included
    silence_ms: float = 0
    active: bool = False

    def frame(self, voiced: bool, ms: float) -> str | None:
        """Returns 'start', 'resume' or 'pause' at the moments that matter."""
        event = None
        if voiced:
            if not self.active:
                self.active, self.speech_ms, event = True, 0, "start"
            elif not self.speaking and self.silence_ms >= PAUSE_MS:
                event = "resume"
            self.speaking, self.silence_ms = True, 0
            self.speech_ms += ms
        elif self.active:
            before = self.silence_ms
            # The detector reports silence late, so part of the silence has already passed.
            self.silence_ms = self.lag_ms + ms if self.speaking else before + ms
            self.speaking = False
            self.speech_ms += ms
            if before < PAUSE_MS <= self.silence_ms:
                event = "pause"
        return event

    @property
    def voice_ms(self) -> float:
        return max(0.0, self.speech_ms - self.silence_ms)

    def reset(self) -> None:
        self.active = self.speaking = False
        self.speech_ms = self.silence_ms = 0
