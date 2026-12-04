import base64

import numpy as np
import pytest
from scipy.signal import upfirdn

from transcription_server.audio import AudioResampler, decode_audio
from transcription_server.recognizer import StablePrefix


def test_pcm_format_and_stateful_resampling_match_a_continuous_stream():
    rng = np.random.default_rng(2)
    pcm = rng.integers(-16000, 16000, 24000, dtype="<i2")
    audio = decode_audio(base64.b64encode(pcm.tobytes()).decode())
    assert audio.dtype == np.float32
    assert np.array_equal(audio, pcm.astype(np.float32) / 32768)
    resampler = AudioResampler()
    actual = np.concatenate([resampler.process(audio[i:i + 137]) for i in range(0, len(audio), 137)])
    reference = upfirdn(resampler.taps, audio, up=2, down=3)[:16000]
    assert np.array_equal(actual, reference)
    assert len(actual) == 16000
    assert len(resampler.history) <= 33


@pytest.mark.parametrize("encoded", [None, 1, "", "%%%%", "あ", "YQ==", "AA==\n", "AAA="])
def test_rejects_incomplete_or_invalid_pcm(encoded):
    # AAA= is one complete sample and is valid; malformed cases remain rejected.
    if encoded == "AAA=":
        assert decode_audio(encoded).tolist() == [0.]
    else:
        with pytest.raises(ValueError):
            decode_audio(encoded)


def test_oversized_pcm_is_rejected_before_decoding():
    with pytest.raises(ValueError):
        decode_audio(base64.b64encode(bytes(96002)).decode())


def test_append_only_agreement_handles_japanese_duplicates_and_revisions():
    agreement = StablePrefix()
    assert agreement.update("こんにちは世界") == ""
    assert agreement.update("こんにちは世界です") == "こんにちは世界"
    assert agreement.update("こんにちは世界です。") == "です"
    assert agreement.update("こんにちは世界です。") == "。"
    assert agreement.update("こんにちは世界です。") == ""
    assert agreement.update("こんばんは世界です。") == ""
    assert agreement.sent == "こんにちは世界です。"
