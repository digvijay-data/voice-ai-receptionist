"""Download the local speech models (about 1.5 GB, once): python -m receptionist.models"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

from .config import Settings
from .speech.local import ASR, DRAFT, VOICES

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
CALLERS = ["vits-piper-hi_IN-pratham-medium", "vits-piper-hi_IN-rohan-medium", "vits-piper-en_US-ryan-medium"]


def fetch(models: Path, evaluation: bool = False) -> None:
    models.mkdir(parents=True, exist_ok=True)
    vad = models / "silero_vad.onnx"
    if not vad.exists():
        urllib.request.urlretrieve(f"{BASE}/asr-models/silero_vad.onnx", vad)
    names = [("asr-models", ASR), ("asr-models", DRAFT), *(("tts-models", v) for v in VOICES.values())]
    if evaluation:  # the simulated callers need voices of their own
        names += [("tts-models", v) for v in CALLERS]
    for kind, name in names:
        if (models / name).exists():
            continue
        print("downloading", name, flush=True)
        with urllib.request.urlopen(f"{BASE}/{kind}/{name}.tar.bz2") as response:
            with tarfile.open(fileobj=response, mode="r|bz2") as archive:
                archive.extractall(models, filter="data")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", action="store_true", help="also download the simulated callers' voices")
    fetch(Settings().models_dir, parser.parse_args().eval)
