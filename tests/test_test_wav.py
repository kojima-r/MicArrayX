"""A generated test WAV must produce the requested localization, without ALSA."""

import numpy as np
import pytest
from hark_tf.read_mat import read_hark_tf

from micarrayx import read_mch_wave, stft_mch
from micarrayx.online import OnlineMUSIC
from virtual_mic.make_test_wav import make_test_wav


@pytest.mark.parametrize("direction,direction_id", [(0, 3), (90, 9)])
def test_generated_wav_localizes_to_requested_direction(tf_archive, tmp_path, direction, direction_id):
    path = tmp_path / "probe.wav"
    metadata = make_test_wav(tf_archive, path, direction=direction, duration=1)
    recording = read_mch_wave(path)
    assert recording["nchannels"] == 2
    assert recording["framerate"] == 22050
    assert recording["nframes"] == 22050
    assert recording["sample_width"] == 2
    assert metadata["direction_id"] == direction_id
    assert metadata["azimuth_deg"] == direction
    assert np.max(np.abs(recording["wav"])) <= 16384
    results = OnlineMUSIC(read_hark_tf(tf_archive), threshold=33).process(recording["wav"] / 32768)
    assert len(results) == 3
    assert all(result.sources[0]["direction_id"] == direction_id for result in results)
    assert all(result.sources[0]["power_db"] > 33 for result in results)


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf"), .0001])
def test_test_wav_rejects_invalid_duration(tf_archive, tmp_path, duration):
    with pytest.raises(ValueError):
        make_test_wav(tf_archive, tmp_path / "probe.wav", duration=duration)


@pytest.fixture
def two_source_config():
    """Six microphones and 72 azimuths with sparse direction IDs."""
    mic_angles = np.arange(6) * 2 * np.pi / 6
    microphones = .04 * np.stack([np.cos(mic_angles), np.sin(mic_angles)], axis=1)
    frequencies = np.fft.rfftfreq(512, 1 / 16000)
    config = {"samplingRate": "16000", "nfft": "512", "tf": {}}
    for index in range(72):
        angle = np.deg2rad(index * 5)
        position = [np.cos(angle), np.sin(angle), 0]
        delays = microphones @ np.array(position[:2]) / 343
        config["tf"][100 + index * 3] = {
            "position": position,
            "mat": np.exp(-2j * np.pi * delays[:, None] * frequencies),
        }
    return config


@pytest.mark.parametrize("directions", [(0, 90), (90, 0), (-90, 0)])
def test_mixed_wav_contains_two_independent_localizable_sources(monkeypatch, tmp_path, two_source_config, directions):
    import importlib
    generator = importlib.import_module("virtual_mic.make_test_wav")
    monkeypatch.setattr(generator, "read_hark_tf", lambda path: two_source_config)
    output = tmp_path / "two.wav"
    metadata = make_test_wav("test.zip", output, directions=directions, duration=1)
    data = read_mch_wave(output)
    waveform = data["wav"] / 32768
    assert data["nchannels"] == 6
    assert data["nframes"] == 16000
    assert metadata["source_count"] == 2
    assert len(metadata["sources"]) == 2
    assert np.max(np.abs(waveform)) <= .5
    # Shared frequency bins must have two independent spatial components.
    first_bin = round(metadata["frequencies_hz"][0] * 512 / 16000)
    spectra = stft_mch(waveform, np.hamming(512), 128)[:, :50, first_bin]
    eigenvalues = np.linalg.eigvalsh(spectra @ spectra.conj().T)
    assert eigenvalues[-2] > eigenvalues[-1] * .01
    # The default HARK-style eigenvalue weighting raises the whole spectrum with the
    # signal level, so its threshold differs from the unweighted average's.
    for weight, threshold in (("unnormalized", 50), ("none", 33)):
        results = OnlineMUSIC(two_source_config, src_num=2, threshold=threshold,
                              eigenvalue_weight=weight).process(waveform)
        assert len(results) == 2
        for result in results:
            assert len(result.sources) == 2
            assert {round(source["azimuth_deg"]) for source in result.sources} == set(directions)


@pytest.mark.parametrize("directions", [[], [float("nan")], [0, 0], [0, 360]])
def test_mixed_wav_rejects_invalid_or_duplicate_directions(tf_archive, tmp_path, directions):
    with pytest.raises(ValueError):
        make_test_wav(tf_archive, tmp_path / "two.wav", directions=directions)


def test_two_sources_require_more_than_two_microphones(tf_archive, tmp_path):
    with pytest.raises(ValueError, match="fewer sources"):
        make_test_wav(tf_archive, tmp_path / "two.wav", directions=[0, 90])


def test_tone_probe_keeps_transfer_function_channel_gains(monkeypatch, tmp_path):
    import importlib
    gains = np.array([2., 1., .5])
    config = {"samplingRate": "16000", "nfft": "512", "tf": {
        3: {"position": [0, 1, 0], "mat": np.tile(gains[:, None], (1, 257)).astype(complex)},
    }}
    generator = importlib.import_module("virtual_mic.make_test_wav")
    monkeypatch.setattr(generator, "read_hark_tf", lambda path: config)
    output = tmp_path / "gain.wav"
    make_test_wav("test.zip", output, direction=90, duration=1)
    samples = read_mch_wave(output)["wav"][:, 1000:-1000].astype(float)
    rms = np.sqrt(np.mean(samples ** 2, axis=1))
    np.testing.assert_allclose(rms / rms[1], gains / gains[1], rtol=.02)
