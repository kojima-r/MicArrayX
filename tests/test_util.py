import math
import wave

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import micarrayx as mx


@pytest.mark.parametrize("length", [0, 1, 17, 64, 65, 151])
@pytest.mark.parametrize("fft_len", [63, 64])
def test_stft_round_trip(rng, length, fft_len):
    signal = rng.normal(size=(2, length))
    window = np.hamming(fft_len)
    spectrum = mx.stft_mch(signal, window, 16)
    assert spectrum.shape[2] == fft_len // 2 + 1
    reconstructed = mx.istft_mch(spectrum, window, 16)
    assert reconstructed.shape[1] >= length
    assert_allclose(reconstructed[:, :length], signal, atol=2e-6)
    assert_allclose(reconstructed[:, length:], 0, atol=2e-6)


def test_stft_matches_numpy_fft(rng):
    signal = rng.normal(size=91)
    window = np.hamming(32)
    frames = mx.apply_window(signal, window, 8)
    assert_allclose(mx.stft(signal, window, 8), np.fft.fft(frames), atol=1e-6)


@pytest.mark.parametrize("step", [0, -1, 1.5, 33])
def test_invalid_hop_raises(step):
    with pytest.raises(ValueError, match="step"):
        mx.stft(np.ones(64), np.ones(32), step)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_round_trip(tmp_path, width):
    limit = 2 ** (width * 8 - 1)
    signal = np.array([[-limit, -1, 0, 1, limit - 1], [1, 2, 3, 4, 5]])
    path = tmp_path / "audio.wav"
    mx.save_mch_wave(signal, path, sample_width=width, framerate=22050)
    result = mx.read_mch_wave(path)
    assert result["sample_width"] == width
    assert result["framerate"] == 22050
    assert result["nchannels"] == 2
    assert result["nframes"] == 5
    assert result["duration"] == 5 / 22050
    assert_array_equal(result["wav"], signal)


def test_pcm_clips_instead_of_wrapping(tmp_path):
    path = tmp_path / "clipped.wav"
    mx.save_mch_wave(np.array([-40000, 40000]), path)
    assert_array_equal(mx.read_mch_wave(path)["wav"], [[-32768, 32767]])


def test_wave_params_preserve_format(tmp_path):
    path = tmp_path / "params.wav"
    params = wave._wave_params(1, 3, 44100, 2, "NONE", "not compressed")
    mx.save_mch_wave(np.array([[2, 3], [4, 5]]), path, params=params)
    data = mx.read_mch_wave(path)
    assert data["nchannels"] == 2
    assert data["sample_width"] == 3
    assert data["framerate"] == 44100
    assert_array_equal(data["wav"], [[2, 3], [4, 5]])


@pytest.mark.parametrize("turns", [-10, -2, 0, 3, 10])
def test_direction_wraps_any_number_of_turns(turns):
    assert mx.diff_direction(2 * math.pi * turns + 0.25, 0) == pytest.approx(0.25)


def test_nearest_direction_at_antipode():
    config = {"tf": {5: {"position": [1, 0, 0]}}}
    assert mx.nearest_direction_index(config, math.pi) == 5


def test_position_and_direction_lookup(tf_config):
    assert mx.nearest_position_index(tf_config, [0, 2, 0]) == 9
    assert mx.range_direction_index(tf_config, 0, 0.1) == [3]


def test_conj_window_follows_hark_definition():
    from micarrayx import make_window
    window = make_window("conj", 512)
    k = np.arange(128)
    assert window[0] == 0 and window[256] == pytest.approx(1)
    assert window[128] == pytest.approx(2 ** -.5, abs=1e-3)  # C = arccos(1 - sqrt(2)), rounded
    assert np.abs(np.diff(window)).max() < .01  # Continuous across the four pieces.
    assert np.allclose(window[k] ** 2 + window[256 - k] ** 2, 1)
    assert np.allclose(window[1:], window[:0:-1], atol=1e-3)
    assert np.allclose(make_window("hamming", 32), np.hamming(32))
    assert np.allclose(make_window("HANNING", 32), np.hanning(32))
    assert np.allclose(make_window("rectangle", 8), 1)


@pytest.mark.parametrize("window_type,length", [("blackman", 16), ("conj", 30), ("conj", 0), ("hamming", 1.5)])
def test_make_window_rejects_invalid_settings(window_type, length):
    from micarrayx import make_window
    with pytest.raises(ValueError):
        make_window(window_type, length)
