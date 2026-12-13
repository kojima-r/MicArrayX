import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from micarrayx.filter.filter_aux import estimate_correlation, get_all_sidelobe
from micarrayx.filter.gsc import beamforming_ds, get_blocking_mat
from micarrayx.filter.wiener import apply_filter_freq, wiener_filter_freq
from micarrayx.localization.localize import detect_island, detect_peak
from micarrayx.localization.music import (
    compute_music_spec, estimate_spatial_correlation, estimate_spatial_correlation2,
    slice_window,
)
from micarrayx.simulator.sim_tf import apply_tf


def test_identity_transfer_preserves_audio(rng, tf_config):
    signal = rng.normal(size=700)
    result = apply_tf(signal, 512, 128, tf_config, 3)
    assert_allclose(result[:, :700], np.tile(signal, (2, 1)), atol=3e-6)


def test_spatial_correlation_matches_outer_products(rng):
    spec = rng.normal(size=(3, 11, 4)) + 1j * rng.normal(size=(3, 11, 4))
    actual = estimate_spatial_correlation(spec, 4, 3)
    expected = []
    for start in [0, 3, 6]:
        block = spec[:, start:start + 4]
        expected.append(np.einsum("ctf,dtf->fcd", block, block.conj()) / 4)
    assert_allclose(actual, expected)
    assert_allclose(estimate_spatial_correlation2(spec, 4, 3), expected)


def test_short_correlation_keeps_output_axes():
    assert slice_window(np.zeros((2, 4)), 3, 1).shape == (0, 3, 4)
    assert estimate_spatial_correlation(np.zeros((2, 2, 5)), 3, 1).shape == (0, 5, 2, 2)


def test_music_finds_simulated_direction_with_sparse_ids(rng, tf_config):
    source = rng.normal(size=(20, 5)) + 1j * rng.normal(size=(20, 5))
    spec = np.stack([source, -source])
    power = compute_music_spec(spec, 1, tf_config, 100, win_size=10, step=10)
    assert power.shape == (2, 5, 2)
    assert np.isfinite(power).all()
    assert_array_equal(np.argmax(power.real.sum(axis=1), axis=1), [1, 1])


def test_music_silence_and_zero_transfer_are_finite(tf_config):
    tf_config["tf"][3]["mat"][:, 0] = 0
    power = compute_music_spec(np.zeros((2, 10, 5)), 1, tf_config, 100, win_size=5, step=5)
    assert np.isfinite(power).all()
    assert_allclose(power, 0)


def test_music_amplitude_steering_uses_channel_level_differences(rng):
    # Two directions differ only in channel gains (e.g. body shadowing), not in phase.
    tf_config = {"tf": {
        0: {"position": (1, 0, 0), "mat": np.ones((2, 5), complex)},
        1: {"position": (0, 1, 0), "mat": np.tile([[2.], [.5]], (1, 5)).astype(complex)},
    }}
    source = rng.normal(size=(20, 5)) + 1j * rng.normal(size=(20, 5))
    noise = 1e-3 * (rng.normal(size=(2, 20, 5)) + 1j * rng.normal(size=(2, 20, 5)))
    spec = np.stack([2 * source, .5 * source]) + noise
    default = compute_music_spec(spec, 1, tf_config, 100, win_size=20, step=20).real.sum(axis=1)[0]
    phase = compute_music_spec(spec, 1, tf_config, 100, win_size=20, step=20,
                               steering="phase").real.sum(axis=1)[0]
    assert np.argmax(default) == 1 and default[1] > 100 * default[0]
    assert_allclose(phase[0], phase[1])  # Phase-only vectors cannot tell them apart.
    assert_allclose(default, compute_music_spec(spec, 1, tf_config, 100, win_size=20, step=20,
                                                steering="amplitude").real.sum(axis=1)[0])


@pytest.mark.parametrize("weight", ["none", "normalized", "unnormalized"])
def test_music_eigenvalue_weight_and_level_dependence(rng, tf_config, weight):
    source = rng.normal(size=(20, 5)) + 1j * rng.normal(size=(20, 5))
    spec = np.stack([source, -source]) + 1e-3 * (rng.normal(size=(2, 20, 5)) + 1j * rng.normal(size=(2, 20, 5)))
    quiet = compute_music_spec(spec, 1, tf_config, 100, win_size=20, step=20, eigenvalue_weight=weight)
    loud = compute_music_spec(10 * spec, 1, tf_config, 100, win_size=20, step=20, eigenvalue_weight=weight)
    unweighted = compute_music_spec(spec, 1, tf_config, 100, win_size=20, step=20, eigenvalue_weight="none")
    corr = estimate_spatial_correlation(spec, 20, 20)[0]
    sqrt_lambda = np.sqrt(np.linalg.eigvalsh(corr)[:, -1])
    if weight == "unnormalized":  # HARK eq. (16): W_omega = 1, times sqrt(lambda_1).
        assert_allclose(quiet, unweighted * 5 * sqrt_lambda[None, :, None])
        assert_allclose(loud, 10 * quiet)  # Power follows the input amplitude.
    elif weight == "normalized":
        assert_allclose(quiet, unweighted * (sqrt_lambda / sqrt_lambda.mean())[None, :, None])
        assert_allclose(loud, quiet)
    else:
        assert_allclose(loud, quiet)
    assert_array_equal(np.argmax(quiet.real.sum(axis=1), axis=1), [1])


def test_music_rejects_unknown_eigenvalue_weight(tf_config):
    with pytest.raises(ValueError, match="eigenvalue_weight"):
        compute_music_spec(np.ones((2, 10, 5)), 1, tf_config, 100, win_size=5, eigenvalue_weight="sqrt")


def test_music_rejects_unknown_steering(tf_config):
    with pytest.raises(ValueError, match="steering"):
        compute_music_spec(np.ones((2, 10, 5)), 1, tf_config, 100, win_size=5, steering="raw")


def test_music_requires_noise_subspace(tf_config):
    with pytest.raises(ValueError, match="src_num"):
        compute_music_spec(np.ones((2, 10, 5)), 2, tf_config, 100, win_size=5)


@pytest.mark.parametrize("vec,expected", [
    ([], []), ([0, -1, 0], []), ([1, 2, 3], [2]),
    ([3, 1, 0, 1, 4], [4]), ([0, 3, 3, 0, 1, 0], [2, 4]),
])
def test_circular_peak_detection(vec, expected):
    assert detect_peak(vec) == expected


def test_islands_join_across_zero_degrees():
    assert detect_island([1, 0, 0, 2]) == [[(3, 2), (0, 1)]]


@pytest.mark.parametrize("channels,bins", [(1, 1), (1, 4), (2, 1), (2, 4)])
@pytest.mark.parametrize("outputs", [1, 3])
def test_wiener_recovers_known_linear_target(rng, channels, bins, outputs):
    spec = rng.normal(size=(channels, 100, bins)) + 1j * rng.normal(size=(channels, 100, bins))
    weights = rng.normal(size=(bins, channels, outputs)) + 1j * rng.normal(size=(bins, channels, outputs))
    target = np.einsum("fco,ctf->otf", weights.conj(), spec)
    actual, _, _ = wiener_filter_freq(spec, target)
    assert_allclose(apply_filter_freq(spec, actual), target, atol=1e-10)


def test_wiener_singular_silent_input_is_finite():
    spec = np.zeros((2, 10, 3), complex)
    weights, _, _ = wiener_filter_freq(spec, spec[:1])
    assert_allclose(apply_filter_freq(spec, weights), 0)


def test_covariance_preserves_channel_amplitudes():
    spec = np.array([[[-2], [-1], [1], [2]], [[-6], [-3], [3], [6]]], complex)
    expected = np.cov(spec[:, :, 0])
    assert_allclose(estimate_correlation(spec, spec, 4, 1)[0, 0], expected)


def test_blocking_matrix_removes_common_signal():
    assert_allclose(get_blocking_mat(4) @ np.ones(4), 0)


def test_beamformer_and_sidelobes_support_sparse_ids(tf_config):
    spec = np.ones((2, 3, 257), complex)
    beams = beamforming_ds(tf_config, spec, n_theta=4)
    assert_allclose(beams[0], 1)
    assert_allclose(beams[1], 0)
    assert len(get_all_sidelobe(tf_config, np.ones((257, 2)))) == 2


def test_eigen_filter_uses_each_frame():
    from micarrayx.filter.wiener import apply_filter_eigen
    spec = np.ones((1, 2, 3), complex)
    weights = np.array([np.full((3, 1, 1), 2), np.full((3, 1, 1), 3)])
    assert_allclose(apply_filter_eigen(spec, weights), [[[2, 2, 2], [3, 3, 3]]])


def test_music_weight_changes_frequency_contributions(tf_config, rng):
    signal = rng.normal(size=(2, 10, 5)) + 1j * rng.normal(size=(2, 10, 5))
    uniform = compute_music_spec(signal, 1, tf_config, 100, min_freq_bin=3, win_size=5, step=5)
    weighted = compute_music_spec(signal, 1, tf_config, 100, min_freq_bin=3, win_size=5, step=5, weight_type="A")
    assert not np.allclose(uniform, weighted)


@pytest.mark.parametrize("fft_len", [31, 32])
def test_noise_has_real_inverse_fft(fft_len):
    from micarrayx.tool.make_noise import make_white_noise_freq
    spectrum = make_white_noise_freq(2, 4, fft_len, 8)
    assert spectrum.shape == (2, 4, fft_len)
    assert_allclose(np.fft.ifft(spectrum).imag, 0, atol=1e-15)


def test_peak_tracking_uses_nearest_distance_and_wraps():
    from micarrayx.localization.localize import track_peaks
    tracks = track_peaks([[35, 10], [1, 11], [0, 12, 25]], 36)
    assert [event[3] for event in tracks[0]] == [0, 1]
    assert [event[3] for event in tracks[1]] == [0, 1]
    assert [event[3] for event in tracks[2]] == [0, 1, 2]
    # A closer candidate at direction 2 must beat direction 4.
    assert track_peaks([[3], [2, 4, 3]], 36)[0][0][2][1] == 3


def test_peak_tracking_does_not_merge_two_sources():
    from micarrayx.localization.localize import track_peaks
    tracks = track_peaks([[1, 3], [2]], 36)
    assert sum(event[2] is not None for event in tracks[0]) == 1


@pytest.mark.parametrize("channels", [1, 2])
def test_noise_wiener_has_known_gain(rng, channels):
    from micarrayx.filter.wiener import wiener_filter_eigen, apply_filter_eigen
    spec = rng.normal(size=(channels, 100, 3)) + 1j * rng.normal(size=(channels, 100, 3))
    weights = wiener_filter_eigen(spec, spec * 0.5)
    assert_allclose(apply_filter_eigen(spec, weights), spec * 0.75, atol=1e-10)
    silent = np.zeros_like(spec)
    assert_allclose(apply_filter_eigen(silent, wiener_filter_eigen(silent, silent)), 0)
