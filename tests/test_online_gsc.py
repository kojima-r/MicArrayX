"""Core GSC equations, streaming framing and ALSA CLI lifecycle without hardware."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import micarrayx as mx
from micarrayx.filter.gsc import GSCFilter
from micarrayx.online import OnlineGSC


@pytest.mark.parametrize("mode", ["ds", "mv"])
@pytest.mark.parametrize("theta,sign", [(0, 1), (90, -1)])
def test_gsc_core_preserves_target_and_blocks_it_from_noise_reference(tf_config, rng, mode, theta, sign):
    signal = rng.normal(size=(20, 257)) + 1j * rng.normal(size=(20, 257))
    spectrum = np.stack([signal, sign * signal])
    core = GSCFilter(tf_config, theta=theta, mode=mode)
    assert_allclose(core.blocked_spectrum(spectrum), 0, atol=1e-12)
    core.fit(spectrum)
    assert core.fitted
    assert_allclose(core.apply(spectrum), signal[None], atol=1e-10)
    core.reset()
    assert not core.fitted
    assert_allclose(core.apply(spectrum), signal[None], atol=1e-10)


@pytest.mark.parametrize("mode", ["ds", "mv"])
def test_effective_gsc_weights_match_fixed_minus_cancelled(tf_config, rng, mode):
    spectrum = rng.normal(size=(2, 20, 257)) + 1j * rng.normal(size=(2, 20, 257))
    core = GSCFilter(tf_config, theta=90, mode=mode).fit(spectrum)
    parts = core.components(spectrum)
    assert_allclose(core.apply(spectrum), parts["output"], atol=1e-10)
    assert_allclose(parts["output"], parts["fixed"] - parts["cancelled"], atol=1e-10)


@pytest.mark.parametrize("mode", ["ds", "mv"])
def test_gsc_learns_to_remove_noise_remaining_in_fixed_ds_beam(tf_config, rng, mode):
    source = rng.normal(size=(80, 257)) + 1j * rng.normal(size=(80, 257))
    noise = rng.normal(size=(80, 257)) + 1j * rng.normal(size=(80, 257))
    source -= source.mean(axis=0)
    noise -= noise.mean(axis=0)
    # Exactly orthogonal training components give a known Wiener optimum.
    source -= noise * np.sum(noise.conj() * source, axis=0) / np.sum(np.abs(noise) ** 2, axis=0)
    observed = np.stack([source + 3 * noise, source + 3j * noise])
    core = GSCFilter(tf_config, mode=mode).fit(observed)
    assert_allclose(core.apply(observed), source[None], atol=1e-10)
    if mode == "ds":
        assert np.linalg.norm(core.canceller_weights) > 1
        assert np.mean(np.abs(core.components(observed)["fixed"] - source[None]) ** 2) > 1


def test_mv_silence_fallback_preserves_response_without_changing_batch_default(tf_config):
    silence = np.zeros((2, 10, 257), complex)
    target = np.ones((2, 1, 257), complex)
    core = GSCFilter(tf_config, mode="mv", mv_fallback=True).fit(silence)
    assert_allclose(core.apply(target), 1, atol=1e-12)
    legacy = GSCFilter(tf_config, mode="mv").fit(silence)
    assert_allclose(legacy.apply(target), 0, atol=1e-12)


@pytest.fixture
def small_tf(tf_config):
    config = deepcopy(tf_config)
    config.update(nfft="32", samplingRate="16000")
    for entry in config["tf"].values():
        entry["mat"] = entry["mat"][:, :17]
    return config


def offline_schedule(signal, config, mode, interval):
    """Use existing whole-array STFT/ISTFT as a separate overlap-add reference."""
    spec = mx.stft_mch(signal, np.hamming(32), 8)
    core = GSCFilter(config, theta=90, mode=mode)
    output = []
    for index in range(spec.shape[1]):
        if index + 1 >= 5 and (index + 1 - 5) % interval == 0:
            core.fit(spec[:, index + 1 - 5:index + 1])
        output.append(core.apply(spec[:, index:index + 1]))
    return mx.istft_mch(np.concatenate(output, axis=1), np.hamming(32), 8)[:, :signal.shape[1]]


@pytest.mark.parametrize("mode", ["ds", "mv"])
@pytest.mark.parametrize("interval", [2, 7])
@pytest.mark.parametrize("chunk", [1, 37, 1024])
def test_online_gsc_matches_offline_schedule_for_arbitrary_chunks(small_tf, rng, mode, interval, chunk):
    signal = rng.normal(0, .1, size=(2, 391))
    online = OnlineGSC(small_tf, theta=90, mode=mode, stft_step=8, filter_win_size=5, filter_step=interval)
    blocks = [online.process(signal[:, start:start + chunk]) for start in range(0, 391, chunk)]
    blocks.append(online.flush())
    actual = np.concatenate(blocks, axis=1)
    assert actual.shape == (1, 391)
    assert_allclose(actual, offline_schedule(signal, small_tf, mode, interval), atol=1e-9)
    assert online.input_samples == online.output_samples == 391
    assert online.updates > 0
    assert len(online._spectra) <= 5
    assert online._samples.shape[1] < 32
    assert online.flush().shape == (1, 0)


def test_online_mv_does_not_mute_onset_after_silence(small_tf, rng):
    source = np.concatenate([np.zeros(128), rng.normal(0, .1, size=64)])
    online = OnlineGSC(small_tf, mode="mv", theta=90, stft_step=8,
                       filter_win_size=5, filter_step=100)
    result = np.concatenate([online.process(np.stack([source, -source])), online.flush()], axis=1)
    assert online.updates == 1  # The only fitted window contained silence.
    assert_allclose(result[0], source, atol=1e-12)


@pytest.mark.parametrize("fft_len", [31, 32])
@pytest.mark.parametrize("length", [0, 1, 7, 8, 31, 32, 33, 127, 128, 129])
def test_flush_preserves_short_and_partial_tail_samples(small_tf, rng, fft_len, length):
    small_tf["nfft"] = str(fft_len)
    for entry in small_tf["tf"].values():
        entry["mat"] = entry["mat"][:, :fft_len // 2 + 1]
    source = rng.normal(0, .1, size=length)
    online = OnlineGSC(small_tf, theta=90, stft_step=8)
    actual = np.concatenate([online.process(np.stack([source, -source])), online.flush()], axis=1)
    assert actual.shape == (1, length)
    assert_allclose(actual[0], source, atol=1e-12)
    with pytest.raises(RuntimeError, match="reset"):
        online.process(np.zeros((2, 0)))
    online.reset()
    assert online.input_samples == online.output_samples == 0


@pytest.mark.parametrize("kwargs", [{"filter_win_size": 1}, {"filter_step": 0},
                                    {"stft_step": 33}, {"sample_rate": 22050},
                                    {"fft_len": 64}, {"mode": "invalid"}])
def test_online_gsc_rejects_invalid_settings(small_tf, kwargs):
    with pytest.raises(ValueError):
        OnlineGSC(small_tf, **{"stft_step": 8, **kwargs})


def test_online_gsc_command_writes_exact_duration_and_finishes_tail(monkeypatch, tmp_path, tf_archive, rng):
    from micarrayx.online import filter_gsc
    source = rng.normal(0, .1, size=2400)
    ready = tmp_path / "ready"
    closed = []

    class Capture:
        def __init__(self, device, **options):
            assert options["channels"] == 2
            assert options["sample_rate"] == 22050
        def __enter__(self):
            return self
        def __exit__(self, *args):
            closed.append(True)
        def __iter__(self):
            assert ready.exists()
            for start in range(0, 2400, 400):
                yield np.stack([source[start:start + 400], -source[start:start + 400]])

    monkeypatch.setattr(filter_gsc, "PyAudioCapture", Capture)
    output = tmp_path / "gsc.wav"
    filter_gsc.main([str(tf_archive), "--theta", "90", "--duration", str(1800 / 22050),
                     "--filter-win-size", "3", "--filter-step", "2", "--ready-file", str(ready),
                     "--output", str(output)])
    actual = mx.read_mch_wave(output)
    assert actual["nchannels"] == 1 and actual["sample_width"] == 2
    assert actual["framerate"] == 22050 and actual["nframes"] == 1800
    assert_allclose(actual["wav"][0], source[:1800] * 32768, atol=1)
    assert closed == [True]
    assert not ready.exists()


def test_online_gsc_command_stop_file_drains_received_blocks(monkeypatch, tmp_path, tf_archive):
    from micarrayx.online import filter_gsc
    marker = tmp_path / "done"

    class Capture:
        stopped = False
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def stop(self):
            self.stopped = True
        def __iter__(self):
            marker.touch()
            yield np.full((2, 512), .1)
            assert self.stopped
            yield np.full((2, 512), .1)

    monkeypatch.setattr(filter_gsc, "PyAudioCapture", Capture)
    output = tmp_path / "gsc.wav"
    filter_gsc.main([str(tf_archive), "--stop-file", str(marker), "--output", str(output)])
    actual = mx.read_mch_wave(output)
    assert actual["nframes"] == 1024
    assert_allclose(actual["wav"], .1 * 32768, atol=1)
