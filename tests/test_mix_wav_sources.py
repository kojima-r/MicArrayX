"""Actual WAV mixtures: independent content, channel steering and script defaults."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from micarrayx import read_mch_wave
from micarrayx.online import OnlineMUSIC
from virtual_mic.mix_wav_sources import direction_weights, mix_wav_sources, motion_segments

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mix_config(monkeypatch):
    config = {"samplingRate": "16000", "nfft": "512", "tf": {
        3: {"position": [1, 0, 0], "mat": np.ones((4, 257), complex)},
        # Off-source candidates separate the two above-threshold islands.
        6: {"position": [.7, .7, 0], "mat": np.tile([[1], [1], [-1], [-1]], (1, 257)).astype(complex)},
        9: {"position": [0, 1, 0], "mat": np.tile([[1], [-1], [1], [-1]], (1, 257)).astype(complex)},
        12: {"position": [-1, 0, 0], "mat": np.tile([[1], [-1], [-1], [1]], (1, 257)).astype(complex)},
    }}
    monkeypatch.setattr(importlib.import_module("virtual_mic.mix_wav_sources"), "read_hark_tf", lambda _: config)
    return config


def write_source(path, values, rate=16000, width=2):
    values = np.atleast_2d(values)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(values.shape[0]); wav.setsampwidth(width); wav.setframerate(rate)
        scale = 2 ** (width * 8 - 1)
        pcm = np.rint(values.T * scale)
        if width == 1:
            raw = (pcm + 128).astype(np.uint8).tobytes()
        elif width == 3:
            words = pcm.astype(np.int32).reshape(-1)
            raw = np.stack([words & 255, (words >> 8) & 255, (words >> 16) & 255], axis=1).astype(np.uint8).tobytes()
        else:
            raw = pcm.astype(f"<i{width}").tobytes()
        wav.writeframes(raw)


def unmix(path):
    recording = read_mch_wave(path)
    samples = recording["wav"] / 32768
    return recording, (samples[0] + samples[1]) / 2, (samples[0] - samples[1]) / 2


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wavs_are_independently_steered_and_resampled_with_selected_channels(mix_config, tmp_path, width):
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    a = .3 * np.sin(2 * np.pi * 440 * np.arange(4000) / 8000)
    b = .1 * np.sin(2 * np.pi * 880 * np.arange(11025) / 22050)
    write_source(first, a, 8000, width)
    write_source(second, np.stack([np.zeros_like(b), b]), 22050, width)
    output = tmp_path / "mixed.wav"
    metadata = mix_wav_sources("test.zip", output, [first, second], duration=1, source_channels=[0, 1])
    recording, left, right = unmix(output)
    assert recording["nframes"] == 16000
    assert recording["nchannels"] == 4
    assert recording["sample_width"] == 2
    assert max(np.max(np.abs(left)), np.max(np.abs(right))) <= .5
    for signal, frequency in [(left, 440), (right, 880)]:
        bins = np.fft.rfftfreq(len(signal), 1 / 16000)
        assert bins[np.argmax(np.abs(np.fft.rfft(signal)))] == frequency
    assert abs(np.corrcoef(left, right)[0, 1]) < .01
    assert np.std(left) == pytest.approx(np.std(right), rel=.03)
    assert [source["input_channel"] for source in metadata["sources"]] == [0, 1]
    assert [source["input_sample_rate"] for source in metadata["sources"]] == [8000, 22050]
    # Direction order must also determine which recording is spatialized there.
    mix_wav_sources("test.zip", output, [first, second], directions=[90, 0], duration=1, source_channels=[0, 1])
    _, new_right, new_left = unmix(output)
    np.testing.assert_allclose(new_left, left, atol=1 / 32768)
    np.testing.assert_allclose(new_right, right, atol=1 / 32768)


def test_default_speech_assets_have_different_content_and_localize_together(mix_config, tmp_path):
    paths = [ROOT / "virtual_mic/samples" / name for name in ("speaker1.wav", "speaker2.wav")]
    assert paths[0].read_bytes() != paths[1].read_bytes()
    output = tmp_path / "speech.wav"
    metadata = mix_wav_sources("test.zip", output, paths, duration=1.5)
    recording, first, second = unmix(output)
    assert abs(np.corrcoef(first, second)[0, 1]) < .1
    results = OnlineMUSIC(mix_config, src_num=2, threshold=33).process(recording["wav"] / 32768)
    assert results
    assert all({source["direction_id"] for source in result.sources} == {3, 9} for result in results)
    assert metadata["spatialization"] == "transfer_function_fir"


def test_mixture_keeps_transfer_function_channel_gains(monkeypatch, tmp_path):
    gains = np.array([2., 1., .5, .25])
    config = {"samplingRate": "16000", "nfft": "512", "tf": {
        3: {"position": [1, 0, 0], "mat": np.tile(gains[:, None], (1, 257)).astype(complex)},
        9: {"position": [0, 1, 0], "mat": np.ones((4, 257), complex)},
    }}
    monkeypatch.setattr(importlib.import_module("virtual_mic.mix_wav_sources"), "read_hark_tf", lambda _: config)
    source = tmp_path / "noise.wav"
    write_source(source, .2 * np.random.default_rng(5).standard_normal(16000))
    output = tmp_path / "gain.wav"
    mix_wav_sources("test.zip", output, [source], directions=[0], duration=1)
    samples = read_mch_wave(output)["wav"][:, 1000:-1000].astype(float)
    rms = np.sqrt(np.mean(samples ** 2, axis=1))
    np.testing.assert_allclose(rms / rms[1], gains / gains[1], rtol=.01)


@pytest.mark.parametrize("kwargs", [
    {"duration": 0}, {"duration": float("nan")}, {"duration": .001},
    {"directions": [0]}, {"directions": [0, 0]}, {"directions": [0, float("nan")]},
    {"source_channels": [0]}, {"source_channels": [0, -1]},
])
def test_invalid_settings_are_rejected(mix_config, tmp_path, kwargs):
    source = tmp_path / "source.wav"
    write_source(source, np.sin(np.arange(1000)) * .1)
    with pytest.raises(ValueError):
        mix_wav_sources("test.zip", tmp_path / "out.wav", [source, source], **kwargs)


@pytest.mark.parametrize("count", [0, 1000])
def test_empty_or_silent_sources_are_rejected(mix_config, tmp_path, count):
    source = tmp_path / "silence.wav"
    write_source(source, np.zeros(count))
    with pytest.raises(ValueError, match="empty|audible"):
        mix_wav_sources("test.zip", tmp_path / "out.wav", [source, source])


def test_output_cannot_overwrite_an_input(mix_config, tmp_path):
    source = tmp_path / "source.wav"
    write_source(source, np.sin(np.arange(1000)) * .1)
    original = source.read_bytes()
    with pytest.raises(ValueError, match="differ"):
        mix_wav_sources("test.zip", source, [source, source])
    assert source.read_bytes() == original


def test_script_defaults_and_custom_wav_paths_are_forwarded_without_shell_expansion(tmp_path):
    # Exercise the real POSIX wrapper and preserve paths/flags, without ALSA.
    python = tmp_path / "python"
    log = tmp_path / "calls.jsonl"
    python.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                      "with open(os.environ['CALL_LOG'], 'a') as output:\n"
                      "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    python.chmod(0o755)
    import os
    env = {**os.environ, "PYTHON": str(python), "CALL_LOG": str(log), "ALSA_CONFIG_PATH": "/unused"}
    for key in ("TEST_WAV1", "TEST_WAV2", "TEST_DIRECTIONS", "TEST_DURATION", "TEST_CHANNELS", "TF_FILE"):
        env.pop(key, None)
    subprocess.run(["sh", str(ROOT / "07play_wav2.sh"), "--once"], cwd=tmp_path, env=env, check=True, capture_output=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][0] == "virtual_mic/mix_wav_sources.py"
    assert calls[0][3:5] == ["./virtual_mic/samples/speaker1.wav", "./virtual_mic/samples/speaker2.wav"]
    assert calls[0][5:] == ["--directions=0,90", "--duration", "8", "--channels=0,0"]
    assert calls[-1] == ["virtual_mic/play_wav.py", "./temp/online_test2.wav"]
    log.unlink()
    names = ["first voice $(never-run).wav", "second voice `never-run`.wav"]
    subprocess.run(["sh", str(ROOT / "07play_wav2.sh"), *names, "--chunk-size", "2048"],
                   cwd=tmp_path, env=env, check=True, capture_output=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][3:5] == names
    assert calls[-1][-3:] == ["--loop", "--chunk-size", "2048"]
    missing = subprocess.run(["sh", str(ROOT / "07play_wav2.sh"), "one.wav"], env=env, capture_output=True, text=True)
    assert missing.returncode == 2
    assert "both WAV1 and WAV2" in missing.stderr


def circular_config():
    return {"tf": {100 + 3 * index: {"position": [np.cos(np.deg2rad(index * 5)),
                                                   np.sin(np.deg2rad(index * 5)), 0]}
                    for index in range(72)}}


@pytest.mark.parametrize("start,excursion", [(0, 30), (90, 30), (170, 30), (-170, -30)])
def test_motion_is_a_slow_closed_path_on_the_tf_grid(start, excursion):
    segments = motion_segments(circular_config(), start, excursion, 24000, 1000, 8)
    assert segments[0]["sample_start"] == 0 and segments[-1]["sample_end"] == 24000
    assert segments[0]["direction_id"] == segments[-1]["direction_id"]
    assert len({segment["direction_id"] for segment in segments}) == 7
    assert all(a["sample_end"] == b["sample_start"] for a, b in zip(segments, segments[1:]))
    angles = np.rad2deg(np.unwrap(np.deg2rad([segment["azimuth_deg"] for segment in segments])))
    assert np.max(np.abs(np.diff(angles))) <= 5.01
    assert max(abs(angles - angles[0])) == pytest.approx(abs(excursion))
    assert min(segment["time_end"] - segment["time_start"] for segment in segments) > 1


@pytest.mark.parametrize("fade", [0, 80, 100000])
def test_direction_crossfades_preserve_gain_and_never_overlap_unboundedly(fade):
    segments = motion_segments(circular_config(), 0, 30, 24000, 1000, 8)
    keys = list(dict.fromkeys(segment["direction_id"] for segment in segments))
    weights = np.stack([direction_weights(segments, key, 24000, fade) for key in keys])
    np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-15)
    assert np.all((0 <= weights) & (weights <= 1))
    assert np.max(np.count_nonzero(weights, axis=0)) <= 2
    if fade:
        assert np.any((weights > 0) & (weights < 1))
        assert np.max(np.abs(np.diff(weights, axis=1))) < .02


def test_zero_motion_is_identical_to_the_fixed_direction_mix(mix_config, tmp_path):
    inputs = [ROOT / "virtual_mic/samples" / name for name in ("speaker1.wav", "speaker2.wav")]
    fixed, moving = tmp_path / "fixed.wav", tmp_path / "moving.wav"
    mix_wav_sources("test.zip", fixed, inputs, duration=1)
    metadata = mix_wav_sources("test.zip", moving, inputs, duration=1, motion_ranges=[0, 0])
    np.testing.assert_array_equal(read_mch_wave(fixed)["wav"], read_mch_wave(moving)["wav"])
    assert all(len(source["trajectory"]) == 1 for source in metadata["sources"])


def test_moving_mix_preserves_continuous_input_and_renders_the_actual_direction(mix_config, tmp_path, rng):
    # Routing matrices are orthogonal Hadamard columns, so undoing the array
    # mixture gives an independent check of both speech continuity and position.
    sources = []
    for index in range(2):
        path = tmp_path / f"source{index}.wav"
        write_source(path, rng.normal(0, .05, 16000))
        sources.append(path)
    moving, fixed = tmp_path / "moving.wav", tmp_path / "fixed.wav"
    metadata = mix_wav_sources("test.zip", moving, sources, duration=1, motion_ranges=[90, 90])
    mix_wav_sources("test.zip", fixed, sources, duration=1)
    data = read_mch_wave(moving)["wav"] / 32768
    static = read_mch_wave(fixed)["wav"] / 32768
    second_voice = (static[0] - static[1]) / 2
    # At half a cycle speaker 2 is at 180° (ID 12), separated from speaker 1 at 90°.
    steering = np.array([1, -1, -1, 1])
    selected = steering @ data / 4
    middle = slice(6800, 9200)
    assert np.corrcoef(selected[middle], second_voice[middle])[0, 1] > .999
    assert data.shape == (4, 16000)
    assert np.max(np.abs(data)) <= .5
    assert metadata["motion"]["period_seconds"] == 1
    assert metadata["sources"][1]["trajectory"][0]["direction_id"] == 9
    assert any(segment["direction_id"] == 12 for segment in metadata["sources"][1]["trajectory"])


@pytest.mark.parametrize("kwargs", [
    {"motion_ranges": [30]}, {"motion_ranges": [float("nan"), 30]},
    {"motion_ranges": [30, 30]},  # Too small for the coarse test TF grid at source 2.
    {"motion_ranges": [90, 90], "transition_seconds": -1},
    {"motion_ranges": [90, 90], "transition_seconds": float("nan")},
    {"motion_ranges": [90, 90], "transition_seconds": 1},
])
def test_invalid_motion_is_rejected(mix_config, tmp_path, kwargs):
    paths = [ROOT / "virtual_mic/samples" / name for name in ("speaker1.wav", "speaker2.wav")]
    with pytest.raises(ValueError):
        mix_wav_sources("test.zip", tmp_path / "out.wav", paths, duration=1, **kwargs)


def test_motion_cli_saves_exact_sample_positions_as_json(mix_config, tmp_path, capsys):
    from virtual_mic.mix_wav_sources import main
    paths = [str(ROOT / "virtual_mic/samples" / name) for name in ("speaker1.wav", "speaker2.wav")]
    output, metadata_file = tmp_path / "motion.wav", tmp_path / "motion.json"
    main(["test.zip", str(output), *paths, "--duration", "1", "--motion-ranges=90,90", "--metadata", str(metadata_file)])
    metadata = json.loads(metadata_file.read_text())
    assert json.loads(capsys.readouterr().out) == metadata
    assert metadata["frames"] == 16000
    assert metadata["motion"]["profile"] == "cosine_round_trip"
    original = Path(paths[0]).read_bytes()
    with pytest.raises(SystemExit):
        main(["test.zip", str(output), *paths, "--metadata", paths[0]])
    assert Path(paths[0]).read_bytes() == original


def test_moving_script_default_paths_motion_and_custom_sources_are_forwarded(tmp_path):
    import os
    python = tmp_path / "python"
    log = tmp_path / "calls.jsonl"
    python.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                      "with open(os.environ['CALL_LOG'], 'a') as output:\n"
                      "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    python.chmod(0o755)
    env = {**os.environ, "PYTHON": str(python), "CALL_LOG": str(log), "ALSA_CONFIG_PATH": "/unused"}
    for key in ("TEST_WAV1", "TEST_WAV2", "TEST_DIRECTIONS", "TEST_DURATION", "TEST_CHANNELS", "TF_FILE",
                "MOVE_RANGES", "MOVE_TRANSITION"):
        env.pop(key, None)
    script = ROOT / "07play_wav2_move.sh"
    subprocess.run(["sh", str(script), "--once"], cwd=tmp_path, env=env, check=True, capture_output=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][3:5] == ["./virtual_mic/samples/speaker1.wav", "./virtual_mic/samples/speaker2.wav"]
    assert calls[0][5:] == ["--directions=0,90", "--duration", "24", "--channels=0,0",
                            "--motion-ranges=30,30", "--transition-seconds", "0.08",
                            "--metadata", "./temp/online_test2_move.json"]
    assert calls[-1] == ["virtual_mic/play_wav.py", "./temp/online_test2_move.wav"]
    log.unlink()
    names = ["one voice $(never-run).wav", "another `never-run`.wav"]
    env.update(TEST_DIRECTIONS="-45,45", TEST_DURATION="20", MOVE_RANGES="10,-10", MOVE_TRANSITION="0.1")
    subprocess.run(["sh", str(script), *names, "--chunk-size", "2048"], cwd=tmp_path, env=env,
                   check=True, capture_output=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][3:5] == names
    assert "--directions=-45,45" in calls[0] and "--motion-ranges=10,-10" in calls[0]
    assert calls[-1][-3:] == ["--loop", "--chunk-size", "2048"]
    missing = subprocess.run(["sh", str(script), "one.wav"], env=env, capture_output=True, text=True)
    assert missing.returncode == 2
