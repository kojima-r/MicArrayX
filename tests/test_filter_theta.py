"""Direction controls must change audio output while preserving the zero default."""

import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import micarrayx as mx
from micarrayx.filter import gsc, wiener


@pytest.mark.parametrize("outputs", [1, 3])
def test_wiener_steering_selects_complex_target_phase(tf_config, outputs):
    tf_config["tf"][9]["mat"][1] = 1j
    weights = np.ones((5, 2, outputs), complex) / 2
    if outputs == 1:
        weights = weights[..., 0]
    steered = wiener.steer_wiener_filter(weights, tf_config, 90)
    target = np.ones((2, 6, 5), complex)
    target[1] = 1j
    rejected = target.copy()
    rejected[1] *= -1
    assert_allclose(wiener.apply_filter_freq(target, steered), 1, atol=1e-12)
    assert_allclose(wiener.apply_filter_freq(rejected, steered), 0, atol=1e-12)
    assert_array_equal(wiener.steer_wiener_filter(weights, tf_config, 0), weights)


def test_noise_wiener_steering_rotates_both_matrix_axes(tf_config):
    tf_config["tf"][9]["mat"][1] = 1j
    weights = np.full((1, 5, 2, 2), .5, dtype=complex)
    steered = wiener.steer_wiener_filter(weights, tf_config, 90, eigen=True)
    target = np.ones((2, 6, 5), complex)
    target[1] = 1j
    rejected = target.copy()
    rejected[1] *= -1
    assert_allclose(wiener.apply_filter_eigen(target, steered), target, atol=1e-12)
    assert_allclose(wiener.apply_filter_eigen(rejected, steered), 0, atol=1e-12)
    assert_array_equal(wiener.steer_wiener_filter(weights, tf_config, 360, eigen=True), weights)


def test_zero_transfer_bins_keep_existing_wiener_coefficients(tf_config):
    tf_config["tf"][9]["mat"][:, 0] = 0
    weights = np.full((5, 2), .5, dtype=complex)
    assert_array_equal(wiener.steer_wiener_filter(weights, tf_config, 90)[0], weights[0])


@pytest.mark.parametrize("mode", ["gsc", "wiener", "wiener_noise"])
def test_filter_commands_emphasize_selected_direction_and_keep_zero_default(
    monkeypatch, tmp_path, tf_archive, rng, mode
):
    # Sparse HARK IDs 3/9 model orthogonal 0/90-degree steering vectors.
    rate, count = 22050, 8192
    spectra = np.fft.rfft(rng.normal(size=(2, count)), axis=1)
    frequencies = np.fft.rfftfreq(count, 1 / rate)
    spectra[:, (frequencies < 300) | (frequencies > 4000)] = 0
    sources = np.fft.irfft(spectra, n=count, axis=1) * 1000
    mixture = np.stack([sources[0] + sources[1], sources[0] - sources[1]])
    observed = tmp_path / "observed.wav"
    reference = tmp_path / "reference.wav"
    mx.save_mch_wave(mixture, observed, framerate=rate)
    if mode == "wiener_noise":
        mx.save_mch_wave(np.stack([sources[1], -sources[1]]), reference, framerate=rate)
    else:
        mx.save_mch_wave(sources[:1], reference, framerate=rate)
    module = gsc if mode == "gsc" else wiener
    monkeypatch.setattr(module, "save_sidelobe", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    baseline = None
    for theta in (None, 0, 90, -270):
        if mode == "gsc":
            arguments = [tf_archive, observed]
            output = "gsc_ds.wav"
        else:
            arguments = [observed, reference, "--tf", tf_archive]
            output = "recons_wiener.wav"
            if mode == "wiener_noise":
                arguments += ["--noise", "enabled"]
                output = "recons_eigen.wav"
        if theta is not None:
            arguments += ["--theta", theta]
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, arguments)])
        module.main()
        recording = mx.read_mch_wave(output)
        assert recording["framerate"] == rate
        if theta is None:
            baseline = recording["wav"].copy()
        if theta == 0:
            assert_array_equal(recording["wav"], baseline)
        audio = recording["wav"][0, :count]
        expected = 0 if theta in (None, 0) else 1
        correlations = [np.corrcoef(audio, source)[0, 1] for source in sources]
        assert correlations[expected] > .9
        assert abs(correlations[1 - expected]) < .2


@pytest.mark.parametrize("module", [gsc, wiener])
@pytest.mark.parametrize("theta", ["nan", "inf"])
def test_filter_commands_reject_nonfinite_angles(monkeypatch, module, theta):
    monkeypatch.setattr(sys, "argv", [module.__name__, "unused1", "unused2", "--theta", theta])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2


def test_nonzero_wiener_theta_requires_transfer_functions(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["wiener", "observed.wav", "reference.wav", "--theta", "90"])
    with pytest.raises(SystemExit) as exc:
        wiener.main()
    assert exc.value.code == 2
