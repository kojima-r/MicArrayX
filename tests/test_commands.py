import importlib
from importlib.metadata import distribution
import json
import pkgutil
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import micarrayx as mx
from micarrayx.simulator import sim_tf, sim_td
from micarrayx.tool import add_noise, make_noise, mix, normalize


def run_main(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
    module.main()


def test_all_modules_import():
    for module in pkgutil.walk_packages(mx.__path__, mx.__name__ + "."):
        importlib.import_module(module.name)


def test_all_installed_commands_resolve():
    for entry in distribution("PyMicArrayX").entry_points:
        if entry.group == "console_scripts":
            assert callable(entry.load())


@pytest.mark.parametrize("module", [normalize, mix])
@pytest.mark.parametrize("silent", [False, True])
def test_volume_commands_preserve_sample_rate(monkeypatch, tmp_path, module, silent):
    path, out = tmp_path / "in.wav", tmp_path / "out.wav"
    signal = np.zeros((1, 800)) if silent else np.tile([-32768, 16384], (1, 400))
    mx.save_mch_wave(signal, path, framerate=22050)
    run_main(monkeypatch, module, path, "-o", out, "-V", 0.5)
    result = mx.read_mch_wave(out)
    assert result["framerate"] == 22050
    expected = signal if silent else signal * (32767 * 0.5 / 32768)
    assert_allclose(result["wav"], expected, atol=1)


@pytest.mark.parametrize("samples", [20, 512, 999])
def test_noise_template_preserves_exact_length_and_rate(monkeypatch, tmp_path, samples):
    path, out = tmp_path / "in.wav", tmp_path / "noise.wav"
    mx.save_mch_wave(np.zeros((2, samples)), path, framerate=22050)
    run_main(monkeypatch, make_noise, out, "--template", path)
    result = mx.read_mch_wave(out)
    assert result["wav"].shape == (2, samples)
    assert result["framerate"] == 22050
    assert np.any(result["wav"])


def test_add_zero_noise_preserves_short_audio(monkeypatch, tmp_path):
    path, out = tmp_path / "in.wav", tmp_path / "out.wav"
    signal = np.arange(37)[None, :]
    mx.save_mch_wave(signal, path, framerate=22050)
    run_main(monkeypatch, add_noise, path, out, "-N", 0)
    result = mx.read_mch_wave(out)
    assert_array_equal(result["wav"], signal)
    assert result["framerate"] == 22050


def test_transfer_simulator_uses_requested_channel(monkeypatch, tmp_path, tf_archive):
    path, out = tmp_path / "stereo.wav", tmp_path / "sim.wav"
    signal = np.stack([np.zeros(900), np.tile([-1000, 1000], 450)])
    mx.save_mch_wave(signal, path, framerate=22050)
    run_main(monkeypatch, sim_tf, tf_archive, path, 1, 0, 0.5, out)
    result = mx.read_mch_wave(out)
    assert result["framerate"] == 22050
    assert result["nchannels"] == 2
    assert_allclose(np.max(np.abs(result["wav"])), 16383, atol=1)


@pytest.mark.parametrize("width", [2, 3])
def test_time_delay_simulator_honors_explicit_geometry(monkeypatch, tmp_path, tf_archive, width):
    path, out = tmp_path / "impulse.wav", tmp_path / "delayed.wav"
    signal = np.zeros((1, 50))
    signal[0, 0] = 10000 if width == 2 else 100000
    mx.save_mch_wave(signal, path, sample_width=width, framerate=22050)
    # Positional arguments follow the documented order: distance, azimuth in degrees.
    run_main(monkeypatch, sim_td, tf_archive, path, out, 1, 0)
    result = mx.read_mch_wave(out)
    speed = 20.055 * np.sqrt(273.15)
    assert np.argmax(result["wav"][0]) == int(22050 / speed)
    assert np.argmax(result["wav"][1]) == int(0.95 * 22050 / speed)
    assert result["sample_width"] == width
    assert result["wav"][0].max() == pytest.approx(signal[0, 0] * 0.9, abs=1)


def test_music_cli_writes_outputs(monkeypatch, tmp_path, tf_archive):
    from micarrayx.localization import music
    path = tmp_path / "recording.wav"
    mx.save_mch_wave(np.tile(np.sin(np.arange(1800) * 0.3) * 1000, (2, 1)), path, framerate=22050)
    power, settings = tmp_path / "power.npy", tmp_path / "settings.json"
    run_main(monkeypatch, music, tf_archive, path, "--music_src_num", 1,
             "--music_win_size", 3, "--music_step", 2, "--music_weight_type", "A",
             "--out_npy", power, "--out_setting", settings)
    assert np.isfinite(np.load(power)).all()
    assert json.loads(settings.read_text())["framerate"] == 22050


def test_sim_command_preserves_channel_layout(monkeypatch, tmp_path, tf_archive):
    from micarrayx.simulator import sim
    path, out = tmp_path / "mono.wav", tmp_path / "sim.wav"
    signal = np.tile([-500, 1000], 400)[None, :]
    mx.save_mch_wave(signal, path, framerate=22050)
    run_main(monkeypatch, sim, "--tf", tf_archive, "-d", 0, "-c", 0, path, out)
    result = mx.read_mch_wave(out)
    assert result["nchannels"] == 2
    assert result["framerate"] == 22050
    assert_allclose(result["wav"][:, :800], np.tile(signal, (2, 1)), atol=1)


def test_channel_selector_preserves_format(monkeypatch, tmp_path):
    from micarrayx.tool import selector
    path, out = tmp_path / "in.wav", tmp_path / "selected.wav"
    signal = np.arange(30).reshape(3, 10)
    mx.save_mch_wave(signal, path, sample_width=3, framerate=44100)
    run_main(monkeypatch, selector, path, out, "-c", "2,0")
    result = mx.read_mch_wave(out)
    assert_array_equal(result["wav"], signal[[2, 0]])
    assert result["sample_width"] == 3
    assert result["framerate"] == 44100


def test_segmentation_keeps_event_at_end_of_file(monkeypatch, tmp_path):
    from micarrayx.tool import sep
    path = tmp_path / "in.wav"
    signal = np.full((1, 900), 1000)
    mx.save_mch_wave(signal, path, framerate=22050)
    run_main(monkeypatch, sep, path, "-A", 500, "-o", tmp_path / "segment_%d.wav")
    result = mx.read_mch_wave(tmp_path / "segment_0.wav")
    assert_array_equal(result["wav"], signal)
    assert result["framerate"] == 22050


@pytest.mark.parametrize("module_name", ["wiener", "wiener_eigen", "gsc"])
@pytest.mark.parametrize("silent", [False, True])
def test_filter_commands_keep_sample_rate(monkeypatch, tmp_path, rng, tf_archive, module_name, silent):
    module = importlib.import_module("micarrayx.filter." + module_name.split("_")[0])
    path, target = tmp_path / "in.wav", tmp_path / "desired.wav"
    signal = rng.normal(0, 500, size=(2, 2300))
    if silent:
        signal[:] = 0
    mx.save_mch_wave(signal, path, framerate=22050)
    reference = signal if module_name == "wiener_eigen" else signal[:1]
    mx.save_mch_wave(reference * 0.5, target, framerate=22050)
    monkeypatch.chdir(tmp_path)
    if module_name == "wiener":
        run_main(monkeypatch, module, path, target)
        output = tmp_path / "recons_wiener.wav"
    elif module_name == "wiener_eigen":
        run_main(monkeypatch, module, path, target, "--noise", "enabled")
        output = tmp_path / "recons_eigen.wav"
    else:
        run_main(monkeypatch, module, tf_archive, path)
        output = tmp_path / "gsc_ds.wav"
    assert mx.read_mch_wave(output)["framerate"] == 22050


def test_simulate_localize_and_separate_pipeline(monkeypatch, tmp_path, rng, tf_archive):
    from micarrayx.localization import localize
    from micarrayx.tool import separation
    source, recording = tmp_path / "source.wav", tmp_path / "recording.wav"
    mx.save_mch_wave(rng.normal(0, 500, size=(1, 2500)), source, framerate=22050)
    run_main(monkeypatch, sim_tf, tf_archive, source, 0, 90, 0.2, recording)
    timeline = tmp_path / "timeline.json"
    run_main(monkeypatch, localize, tf_archive, recording, "--music_src_num", 1,
             "--music_win_size", 3, "--music_step", 2,
             "--event_min_size", 1, "--out_localization", timeline)
    events = json.loads(timeline.read_text())["tl"]
    assert all(len(frame) == 1 for frame in events)
    assert all(frame[0]["x"] == [0, 1, 0] for frame in events)
    assert {frame[0]["id"] for frame in events} == {0}
    run_main(monkeypatch, separation, tf_archive, recording, "--timeline", timeline,
             "--out", tmp_path / "separated")
    result = mx.read_mch_wave(tmp_path / "separated.0.wav")
    assert result["framerate"] == 22050
    assert result["nframes"] == mx.read_mch_wave(recording)["nframes"]


def test_mix_rejects_mismatched_sample_rates(monkeypatch, tmp_path):
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"
    mx.save_mch_wave(np.ones(10), first, framerate=16000)
    mx.save_mch_wave(np.ones(10), second, framerate=22050)
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, mix, first, second, "-o", tmp_path / "out.wav")
    assert exc.value.code == 2
