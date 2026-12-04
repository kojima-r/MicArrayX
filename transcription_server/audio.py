"""Validate PCM24k and resample it causally to Whisper's 16 kHz input."""

import base64
import binascii
import math

import numpy as np
from scipy.signal import firwin, upfirdn

INPUT_RATE = 24000
OUTPUT_RATE = 16000


def decode_audio(encoded, *, max_samples=INPUT_RATE * 2):
    if not isinstance(encoded, str) or len(encoded) > math.ceil(max_samples * 2 / 3) * 4:
        raise ValueError("audio must be Base64 PCM16 containing at most two seconds")
    try:
        pcm = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("audio must be valid Base64") from exc
    if not pcm or len(pcm) % 2 or len(pcm) // 2 > max_samples:
        raise ValueError("audio must contain complete nonempty mono PCM16 samples")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


class AudioResampler:
    """Fixed 2/3 rational FIR with a global output clock and bounded history."""

    def __init__(self):
        self.taps = firwin(61, 1 / 3).astype(np.float32) * 2
        self.history = np.empty(0, dtype=np.float32)
        self.total = self.outputs = 0

    def process(self, samples):
        if not len(samples):
            return np.empty(0, dtype=np.float32)
        origin = self.total - len(self.history)
        block = np.concatenate((self.history, samples))
        self.total += len(samples)
        count = (self.total * 2 + 2) // 3
        filtered = upfirdn(self.taps, block, up=2, down=3)
        first = self.outputs - origin * 2 // 3
        output = filtered[first:first + count - self.outputs].copy()
        self.outputs = count
        keep = max(0, (self.total - 30) // 3 * 3)
        self.history = block[keep - origin:].copy()
        return output
