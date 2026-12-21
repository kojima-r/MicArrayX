"""Directional lifetimes, exact input timelines, and actual transported PCM."""

import base64
import copy

import numpy as np
import pytest

from micarrayx.filter.gsc import GSCFilter
from micarrayx.online.enhancement import DirectionalGSCBank, audio_payload
from micarrayx.online.gsc import OnlineGSC
from micarrayx.online import TrackerResult


def target(key):
    return {"source_id": key, "direction_id": key, "azimuth_deg": 0 if key == 3 else 90,
            "elevation_deg": 0, "position": [1, 0, 0] if key == 3 else [0, 1, 0]}


def tracked(enhancer, sources, *, retained=None):
    return TrackerResult(0, enhancer.input_samples, enhancer.sample_rate, (), np.empty(0),
                         sources, sources if retained is None else retained)


def decode(packet):
    pcm = np.frombuffer(base64.b64decode(packet["pcm_base64"]), dtype="<i2")
    assert len(pcm) == packet["sample_count"] == packet["sample_end"] - packet["sample_start"]
    return pcm.astype(float) / 32768


def bank(tf_config, **kwargs):
    return DirectionalGSCBank(tf_config, max_sources=2, sample_rate=22050, **kwargs)


def test_audio_pcm_clipping_and_envelope_represent_the_same_signal():
    packet = audio_payload(np.array([[-2, -.5, 0, .25, 1.5]]), bins=2)
    pcm = np.frombuffer(base64.b64decode(packet["pcm_base64"]), dtype="<i2")
    np.testing.assert_array_equal(pcm, [-32768, -16384, 0, 8192, 32767])
    assert packet["encoding"] == "pcm_s16le"
    assert packet["waveform"] == {"min": [-1, 0], "max": [-.5, 32767 / 32768]}
    assert packet["clipping"] is True
    assert packet["rms_dbfs"] == pytest.approx(20 * np.log10(np.sqrt(np.mean((pcm / 32768.) ** 2))))
    assert audio_payload(np.zeros(20))["rms_dbfs"] == -120
    assert audio_payload(np.empty(0))["waveform"] == {"min": [], "max": []}


@pytest.mark.parametrize("mode", ["ds", "mv"])
def test_direction_id_preserves_elevation_and_uses_exact_transfer_function(tf_config, mode):
    config = copy.deepcopy(tf_config)
    config["tf"][9]["position"] = (1, 0, 1)  # Same azimuth as ID 3.
    processor = OnlineGSC(config, direction_id=9, sample_rate=22050, mode=mode)
    assert processor.filter.src_index == 9
    np.testing.assert_array_equal(processor.filter.phase[:, 1], -1)
    with pytest.raises(ValueError, match="direction_id"):
        GSCFilter(config, direction_id=999)


@pytest.mark.parametrize("mode", ["ds", "mv"])
def test_two_directions_have_distinct_continuous_mono_audio(tf_config, rng, mode):
    first, second = rng.normal(0, .08, (2, 15000))
    samples = np.stack([first + second, first - second])
    enhancer = bank(tf_config, mode=mode, filter_win_size=30)
    enhancer.set_targets(tracked(enhancer, [target(3), target(9)]))
    packets = []
    for offset in range(0, samples.shape[1], 337):
        packets.extend(enhancer.feed(samples[:, offset:offset + 337]))
    packets.extend(enhancer.flush())
    for key, expected in [(3, first), (9, second)]:
        selected = [packet for packet in packets if packet["direction_id"] == key]
        assert selected[0]["sample_start"] == 0
        assert selected[-1]["sample_end"] == len(first)
        assert selected[-1]["ended"] is True
        assert len({packet["audio_stream_id"] for packet in selected}) == 1
        assert all(a["sample_end"] == b["sample_start"] for a, b in zip(selected, selected[1:]))
        assert [p["sequence"] for p in selected] == list(range(1, len(selected) + 1))
        audio = np.concatenate([decode(packet) for packet in selected])
        assert np.corrcoef(audio, expected)[0, 1] > .97
        assert abs(np.corrcoef(audio, second if key == 3 else first)[0, 1]) < .05
        assert selected[-1]["filter_updates"] > 0


def test_pre_roll_is_bounded_and_unchanged_targets_keep_learned_state(tf_config, rng):
    enhancer = bank(tf_config, filter_win_size=4)
    samples = rng.normal(0, .1, (2, 5000))
    assert enhancer.feed(samples) == []
    assert enhancer._history.shape[1] == enhancer.history_samples == 896
    _, initial = enhancer.set_targets(tracked(enhancer, [target(9)]))
    assert initial[0]["sample_start"] == 5000 - 896
    assert initial[0]["filter_updates"] == 1
    epoch = initial[0]["audio_stream_id"]
    assert enhancer.set_targets(tracked(enhancer, [target(9)])) == ([], [])
    continued = enhancer.feed(samples[:, :301])
    assert continued[0]["sample_start"] == initial[0]["sample_end"]
    assert continued[0]["audio_stream_id"] == epoch
    ended, started = enhancer.set_targets(tracked(enhancer, []))
    assert not started and ended[0]["ended"]
    assert ended[0]["sample_end"] == 5301
    assert enhancer.targets == []
    _, restarted = enhancer.set_targets(tracked(enhancer, [target(9)]))
    assert restarted[0]["audio_stream_id"] != epoch
    assert restarted[0]["sequence"] == 1


def test_invalid_targets_do_not_remove_existing_streams(tf_config):
    enhancer = bank(tf_config)
    enhancer.set_targets(tracked(enhancer, [target(3)]))
    for targets in ([target(3), target(3)], [target(99)], [target(3), target(9), target(99)]):
        with pytest.raises(ValueError):
            enhancer.set_targets(tracked(enhancer, targets))
        assert enhancer.targets[0]["direction_id"] == 3


@pytest.mark.parametrize("mode", ["ds", "mv"])
def test_same_source_id_follows_direction_and_silence_without_reset(tf_config, rng, mode):
    enhancer = bank(tf_config, filter_win_size=4, mode=mode)
    enhancer.feed(rng.normal(0, .1, (2, 5000)))
    source = {**target(3), "source_id": 42, "detected": True}
    _, initial = enhancer.set_targets(tracked(enhancer, [source]))
    processor = enhancer._streams[42]["processor"]
    core = processor.filter
    frame_count, updates = processor.frame_count, processor.updates
    history = list(processor._spectra)
    ola = processor._ola.copy()
    moved = {**target(9), "source_id": 42, "detected": True}
    assert enhancer.set_targets(tracked(enhancer, [moved])) == ([], [])
    assert enhancer._streams[42]["processor"] is processor
    assert processor.filter is core
    assert core.src_index == 9 and core.fitted
    assert processor.frame_count == frame_count and processor.updates == updates + 1
    assert all(a is b for a, b in zip(history, processor._spectra))
    np.testing.assert_array_equal(processor._ola, ola)
    reference = GSCFilter(tf_config, direction_id=9, mode=mode, mv_fallback=True).fit(np.stack(history, axis=1))
    np.testing.assert_allclose(core.weights, reference.weights)
    missing = {**moved, "detected": False}
    assert enhancer.set_targets(tracked(enhancer, [], retained=[missing])) == ([], [])
    packet = enhancer.feed(rng.normal(0, .1, (2, 1024)))[0]
    assert packet["source_id"] == 42 and packet["detected"] is False
    assert packet["audio_stream_id"] == initial[0]["audio_stream_id"]
    assert packet["sample_start"] == initial[0]["sample_end"]
    assert enhancer.set_targets(tracked(enhancer, [moved])) == ([], [])
    assert enhancer._streams[42]["processor"] is processor
    ended, _ = enhancer.set_targets(tracked(enhancer, []))
    assert ended[0]["source_id"] == 42 and ended[0]["ended"]


def test_different_source_ids_at_same_direction_have_independent_gsc(tf_config):
    enhancer = bank(tf_config)
    first, second = {**target(3), "source_id": 0}, {**target(3), "source_id": 1}
    enhancer.set_targets(tracked(enhancer, [first], retained=[first, second]))
    assert enhancer._streams[0]["processor"] is not enhancer._streams[1]["processor"]
    assert enhancer.targets[0]["audio_stream_id"] != enhancer.targets[1]["audio_stream_id"]


def test_gsc_requires_a_tracker_result_with_the_current_audio_clock(tf_config):
    enhancer = bank(tf_config)
    with pytest.raises(TypeError, match="TrackerResult"):
        enhancer.set_targets([target(3)])
    result = tracked(enhancer, [target(3)])
    result.sample_end = 100
    with pytest.raises(ValueError, match="sample_end"):
        enhancer.set_targets(result)


def test_invalid_retarget_does_not_discard_audio_or_learned_state(tf_config, rng):
    processor = OnlineGSC(tf_config, sample_rate=22050, filter_win_size=3)
    processor.process(rng.normal(0, .1, (2, 2000)))
    weights = processor.filter.weights.copy()
    before = processor.input_samples, processor.output_samples, processor.updates
    with pytest.raises(ValueError, match="direction_id"):
        processor.retarget(None)
    assert (processor.input_samples, processor.output_samples, processor.updates) == before
    np.testing.assert_array_equal(processor.filter.weights, weights)


def test_ds_output_packets_carry_the_fixed_beam_and_its_levels(tf_config, rng):
    import base64
    from micarrayx.online import OnlineGSC
    from micarrayx.online.enhancement import DirectionalGSCBank
    from micarrayx.online.music import OnlineMUSIC
    from micarrayx.online.tracker import SourceTracker
    with pytest.raises(ValueError):
        DirectionalGSCBank(tf_config, max_sources=1, output="raw", sample_rate=22050)
    signal = rng.normal(0, .1, 1800)
    block = np.stack([signal, -signal])
    packets = {}
    for output in ["gsc", "ds"]:
        localizer = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2)
        tracker, bank = SourceTracker(), DirectionalGSCBank(tf_config, max_sources=2, output=output, sample_rate=22050,
                                                            fft_len=localizer.fft_len, stft_step=localizer.stft_step)
        out, offset = [], 0
        for result in localizer.process(block):
            out += bank.feed(block[:, offset:result.sample_end])
            offset = result.sample_end
            ended, started = bank.set_targets(tracker.process(result))
            out += ended + started
        out += bank.feed(block[:, offset:]) + bank.flush()
        packets[output] = out
    assert len(packets["ds"]) > 2
    assert [p["sample_end"] for p in packets["ds"]] == [p["sample_end"] for p in packets["gsc"]]
    assert all(p["output"] == "ds" for p in packets["ds"])
    for p in packets["ds"]:
        pcm = np.frombuffer(base64.b64decode(p["pcm_base64"]), "<i2")
        assert pcm.size == p["sample_count"] == p["sample_end"] - p["sample_start"]
        rms = np.sqrt(np.mean((pcm / 32768.) ** 2)) if pcm.size else 0
        assert p["rms_dbfs"] == pytest.approx(20 * np.log10(max(rms, 1e-6)), abs=1e-6)


def test_target_absent_seeds_a_new_stream_from_audio_away_from_its_direction(tf_config, rng):
    enhancer = bank(tf_config, adapt="target_absent")
    segments = [rng.normal(0, .1, size=(2, enhancer.history_samples)) for _ in range(5)]
    for segment in segments[:-1]:
        enhancer.feed(segment)
        enhancer.set_targets(tracked(enhancer, [target(3)]))            # a talker at 0 deg
    enhancer.feed(segments[-1])
    enhancer.set_targets(tracked(enhancer, [target(3), target(9)]))     # a new one at 90 deg
    new, old = enhancer._streams[9]["processor"], enhancer._streams[3]["processor"]
    assert new.filter.fitted and not old.filter.fitted   # 3 was present in all of its own audio
    # Only segments whose own and following results saw nothing near 90 deg: the
    # newest two (the detection and the one before it) are never used.
    usable = [frame for segment in segments[:-2] for frame in new.noise_frames(segment)]
    np.testing.assert_allclose(np.stack(new._noise), np.stack(usable[-new.filter_win_size:]))


def test_target_absent_does_not_seed_from_audio_near_its_direction(tf_config, rng):
    enhancer = bank(tf_config, adapt="target_absent", seed_exclude_deg=100)
    for _ in range(4):
        enhancer.feed(rng.normal(0, .1, size=(2, enhancer.history_samples)))
        enhancer.set_targets(tracked(enhancer, [target(3)]))
    enhancer.feed(rng.normal(0, .1, size=(2, 1000)))
    enhancer.set_targets(tracked(enhancer, [target(3), target(9)]))     # 90 deg is within 100 of 0
    assert not enhancer._streams[9]["processor"].filter.fitted
    assert len(enhancer._streams[9]["processor"]._noise) == 0


def test_a_stream_is_present_while_anything_is_detected_near_it(tf_config, rng):
    enhancer = bank(tf_config, adapt="target_absent", seed_exclude_deg=100)
    enhancer.feed(rng.normal(0, .1, size=(2, 1000)))
    enhancer.set_targets(tracked(enhancer, [target(9)]))
    for _ in range(4):   # 9 undetected, but another ID keeps being detected near it
        enhancer.feed(rng.normal(0, .1, size=(2, enhancer.history_samples)))
        enhancer.set_targets(tracked(enhancer, [target(3)], retained=[target(3), {**target(9), "detected": False}]))
    assert enhancer._streams[9]["processor"].updates == 0


@pytest.mark.parametrize("value", [-1, 181, float("nan")])
def test_bank_rejects_invalid_seed_exclusion(tf_config, value):
    with pytest.raises(ValueError):
        bank(tf_config, seed_exclude_deg=value)
