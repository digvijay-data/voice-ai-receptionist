"""Phone audio: 8 kHz mono, G.711 mu-law or 16-bit PCM. (The standard library's audioop was removed in Python 3.13.)"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter, resample_poly

RATE = 8000
_BIAS, _CLIP = 0x84, 32635


def _decode_table() -> np.ndarray:
    code = ~np.arange(256, dtype=np.uint8)
    exponent, mantissa = (code >> 4) & 7, code & 15
    value = (((mantissa.astype(np.int32) << 3) + _BIAS) << exponent) - _BIAS
    return np.where(code & 0x80, -value, value).astype(np.int16)


def _encode_table() -> np.ndarray:
    pcm = np.arange(-32768, 32768, dtype=np.int32)
    value = np.minimum(np.abs(pcm), _CLIP) + _BIAS
    exponent = np.floor(np.log2(value)).astype(np.int32) - 7
    mantissa = (value >> (exponent + 3)) & 15
    return (~(np.where(pcm < 0, 0x80, 0) | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


_DECODE, _ENCODE = _decode_table(), _encode_table()


def mulaw_decode(data: bytes) -> np.ndarray:
    return _DECODE[np.frombuffer(data, np.uint8)]


def mulaw_encode(pcm: np.ndarray) -> bytes:
    return _ENCODE[pcm.astype(np.int32) + 32768].tobytes()


def to_int16(samples: np.ndarray) -> np.ndarray:
    return (np.clip(samples, -1, 1) * 32767).astype(np.int16)


def to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768


def resample(samples: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target:
        return samples
    g = np.gcd(source, target)
    return resample_poly(samples, target // g, source // g).astype(np.float32)


class Upsampler:
    """8 -> 16 kHz for a live stream. Keeps filter state, so there are no clicks at packet borders."""

    def __init__(self):
        self.taps = firwin(31, 0.48) * 2
        self.state = np.zeros(30)

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        up = np.zeros(len(pcm) * 2, np.float32)
        up[::2] = to_float(pcm)
        out, self.state = lfilter(self.taps, 1.0, up, zi=self.state)
        return out.astype(np.float32)
