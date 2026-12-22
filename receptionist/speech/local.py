"""Speech on your own CPU with sherpa-onnx: no key, no cost per minute, and no patient's voice leaves the building.

VAD: Silero. Speech to text: a cascade. Omnilingual 300M (CTC) drafts a transcript in 0.1 to 0.3 s; if every word of the
draft makes sense at this point of the call it is used, otherwise Qwen3-ASR 0.6B listens again, slower and better.
Text to speech: Piper, a Hindi and an English voice.
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np

from ..audio import RATE, Upsampler, resample, to_float, to_int16
from ..lexicon import sounds_english

ASR = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
DRAFT = "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12"
VOICES = {"hi": "vits-piper-hi_IN-priyamvada-medium", "en": "vits-piper-en_US-hfc_female-medium"}

SPEED = {"hi": 1.15, "en": 1.0}


def load_voice(models: Path, name: str, threads: int = 2):
    import sherpa_onnx as so

    folder = models / name
    vits = so.OfflineTtsVitsModelConfig(
        model=str(next(folder.glob("*.onnx"))),
        tokens=str(folder / "tokens.txt"),
        data_dir=str(folder / "espeak-ng-data"),
    )
    return so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(vits=vits, num_threads=threads)))


def synthesize(voice, text: str, speed: float = 1.0) -> np.ndarray:
    audio = voice.generate(text, speed=speed)
    samples = resample(np.asarray(audio.samples, np.float32), audio.sample_rate, RATE)
    peak = float(np.abs(samples).max()) if len(samples) else 0
    return to_int16(samples * (0.7 / peak) if peak else samples)


class DraftRecogniser:
    """A 0.15 s first opinion: Omnilingual CTC, run directly so that its alphabet can be restricted.

    The model knows 1600 languages and likes to write phone-quality Hindi in Urdu, Gujarati or even Chinese script.
    The sounds are usually right, so wherever it picks a foreign letter, the best Devanagari letter is taken instead.
    """

    def __init__(self, folder: Path, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / "model.int8.onnx"), options)
        self.letters: dict[int, str] = {}
        for line in (folder / "tokens.txt").read_text(encoding="utf-8").split("\n"):
            letter, _, index = line.rpartition(" ")
            if index:
                self.letters[int(index)] = letter
        size = max(self.letters) + 1
        self.special = np.array([self.letters[i].startswith("<") for i in range(size)])
        self.hindi = np.array([bool(self.letters[i]) and all("\u0900" <= c <= "\u0963" for c in self.letters[i])
                               or self.letters[i].strip() == "" for i in range(size)])  # fmt: skip

    def __call__(self, audio: np.ndarray) -> str:
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-5)
        scores = self.session.run(None, {"x": audio[None].astype(np.float32)})[0][0]
        best = scores.argmax(-1)
        allowed = np.where(self.hindi, scores, -np.inf).argmax(-1)
        path = np.where((self.hindi | self.special)[best], best, allowed)
        out = [self.letters[i] or " " for k, i in enumerate(path) if not self.special[i] and (k == 0 or path[k - 1] != i)]
        return " ".join("".join(out).split())


class SileroVoiceActivity:
    lag_ms = 100

    def __init__(self, model: Path):
        import sherpa_onnx as so

        config = so.VadModelConfig()
        config.silero_vad.model = str(model)
        config.silero_vad.threshold = 0.5
        config.silero_vad.min_silence_duration = self.lag_ms / 1000
        config.silero_vad.min_speech_duration = 0.09
        config.sample_rate = 16000
        self.vad = so.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        self.upsample = Upsampler()

    def __call__(self, pcm: np.ndarray) -> bool:
        self.vad.accept_waveform(self.upsample(pcm))
        speaking = self.vad.is_speech_detected()
        while not self.vad.empty():
            self.vad.pop()
        return speaking


class LocalListener:
    def __init__(self, engine: LocalEngine):
        self.engine, self.chunks = engine, []

    def begin(self) -> None:
        self.chunks = []

    def feed(self, pcm: np.ndarray) -> None:
        self.chunks.append(pcm)

    async def result(self, certainty, lang) -> str:
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(RATE // 10, np.int16)
        return await asyncio.to_thread(self.engine.transcribe, audio, certainty, lang)

    async def close(self) -> None:
        self.chunks = []


class LocalSpeaker:
    def __init__(self, engine: LocalEngine):
        self.engine = engine

    async def speak(self, text: str, lang: str) -> AsyncIterator[np.ndarray]:
        yield await asyncio.to_thread(self.engine.say, text, lang)

    async def close(self) -> None:
        pass


class LocalEngine:
    name = "local"

    def __init__(self, models: Path):
        import sherpa_onnx as so

        missing = [n for n in [ASR, DRAFT, *VOICES.values(), "silero_vad.onnx"] if not (models / n).exists()]
        if missing:
            raise FileNotFoundError(f"Speech models missing in {models}: {missing}. Run: python -m receptionist.models")
        self.models = models
        folder, threads = models / ASR, min(4, os.cpu_count() or 2)
        self.asr = so.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(folder / "conv_frontend.onnx"),
            encoder=str(folder / "encoder.int8.onnx"),
            decoder=str(folder / "decoder.int8.onnx"),
            tokenizer=str(folder / "tokenizer"),
            num_threads=threads,
            max_new_tokens=96,
        )
        self.draft = DraftRecogniser(models / DRAFT, threads)
        self.drafts_used = self.drafts_rejected = 0
        self.voices = {lang: load_voice(models, name) for lang, name in VOICES.items()}
        self.cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self.transcribe(np.zeros(RATE, np.int16))  # the first run of a model is slow; do it before the first call

    def transcribe(self, pcm: np.ndarray, certainty=lambda text: 0.0, lang: str = "hi") -> str:
        audio = resample(to_float(pcm), RATE, 16000)
        if lang == "en":  # the draft model is limited to Devanagari, so it cannot help here
            english = self.recognise(audio, "English")
            if certainty(english) >= 1:
                return english
            return max(english, self.recognise(audio), key=certainty)
        draft = self.draft(audio)
        if certainty(draft) >= 1:
            self.drafts_used += 1
            return draft
        self.drafts_rejected += 1
        accurate = self.recognise(audio)
        if sounds_english(accurate):
            return self.recognise(audio, "English")
        return draft if certainty(draft) > certainty(accurate) else accurate

    def recognise(self, audio: np.ndarray, language: str = "Hindi") -> str:
        """The accurate model. Without a language hint, short Hindi clips sometimes come back in another script."""
        stream = self.asr.create_stream()
        stream.set_option("language", language)
        stream.accept_waveform(16000, audio)
        self.asr.decode_stream(stream)
        return stream.result.text.strip()

    def say(self, text: str, lang: str) -> np.ndarray:
        """Synthesis with a cache: most of what a receptionist says, it says all day."""
        key = (text, lang)
        if key not in self.cache:
            self.cache[key] = synthesize(self.voices[lang], text, SPEED[lang])
            if len(self.cache) > 500:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def voice_activity(self) -> SileroVoiceActivity:
        return SileroVoiceActivity(self.models / "silero_vad.onnx")

    def listener(self) -> LocalListener:
        return LocalListener(self)

    def speaker(self) -> LocalSpeaker:
        return LocalSpeaker(self)
