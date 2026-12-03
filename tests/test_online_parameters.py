"""Change localization/tracking settings without losing the capture timeline."""

import numpy as np
import pytest

from micarrayx.online import LocalizationResult, OnlineMUSIC, SourceTracker


def test_frequency_updates_reuse_full_stft_window_and_emit_on_the_next_frame(tf_config, rng):
    localizer = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=50)
    signal = rng.normal(0, .1, 2048)
    initial = localizer.process(np.stack([signal[:1024], -signal[:1024]]))
    assert len(initial) == 1 and initial[0].sample_end == 768
    window, samples, count = list(localizer._spectra), localizer._samples, localizer._frame_count
    assert window[0].shape == (2, 257)
    localizer.configure(min_freq=2000, max_freq=6000, src_num=1, threshold=40)
    assert all(a is b for a, b in zip(window, localizer._spectra))
    assert localizer._samples is samples and localizer._frame_count == count
    next_result = localizer.process(np.stack([signal[1024:1152], -signal[1024:1152]]))
    assert len(next_result) == 1 and next_result[0].sample_end == 1152
    assert next_result[0].sources[0]["direction_id"] == 9
    assert localizer.min_bin == int(np.ceil(2000 / localizer.df))
    # Recompute the same retained window independently under the new settings.
    reference = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=1,
                             min_freq=2000, max_freq=6000, threshold=40)
    expected = reference.process(np.stack([signal[:1152], -signal[:1152]]))[-1]
    np.testing.assert_allclose(next_result[0].power_db, expected.power_db)


def test_tracker_gate_updates_preserve_existing_id_and_expire_at_the_new_limit():
    tracker = SourceTracker(max_diff=10, min_interval=1)
    source = {"direction_id": 3, "azimuth_deg": 0., "elevation_deg": 0., "position": [1, 0, 0]}
    result = LocalizationResult(0, 100, 1000, (3,), np.array([50.]), [source])
    tracker.process(result)
    tracks = tracker._tracks
    tracker.configure(max_diff=5, min_interval=.1)
    assert tracker._tracks is tracks and tracker._next_id == 1
    missing = tracker.process(LocalizationResult(100, 201, 1000, (3,), np.array([0.]), []))
    assert missing.expired_source_ids == [0]


@pytest.mark.parametrize("patch", [{"min_freq": 6000, "max_freq": 5000},
                                  {"min_freq": 2000, "max_freq": 2001},
                                  {"src_num": 2}, {"src_num": 1.0}, {"threshold": float("nan")}])
def test_bad_music_settings_do_not_mutate_state(tf_config, patch):
    localizer = OnlineMUSIC(tf_config, sample_rate=22050)
    before = localizer.min_freq, localizer.max_freq, localizer.src_num, localizer.threshold
    parameters = dict(min_freq=300, max_freq=8000, src_num=1, threshold=33)
    with pytest.raises(ValueError):
        localizer.configure(**{**parameters, **patch})
    assert (localizer.min_freq, localizer.max_freq, localizer.src_num, localizer.threshold) == before
