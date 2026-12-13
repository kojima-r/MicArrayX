"""Streaming correctness and audio lifecycle tests without a sound card."""

import json
from types import SimpleNamespace
import wave

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import micarrayx as mx
from micarrayx.localization.music import compute_music_spec
from micarrayx.online import OnlineMUSIC, PyAudioCapture
from micarrayx.online import audio
from micarrayx.online.localize import main as online_main
from virtual_mic.create_virtual_mic import create_config


@pytest.mark.parametrize("music_step", [1, 3, 7])
@pytest.mark.parametrize("chunk_size", [1, 173, 1024, 3000])
@pytest.mark.parametrize("weight_type,steering,window,eigenvalue_weight", [
    ("uniform", "amplitude", None, None), ("A", "amplitude", None, "normalized"),
    ("uniform", "phase", "hamming", "none")])
def test_online_matches_offline_for_arbitrary_chunks(tf_config, rng, music_step, chunk_size,
                                                     weight_type, steering, window, eigenvalue_weight):
    signal = rng.normal(size=(2, 3000))
    for entry in tf_config["tf"].values():
        entry["mat"] = entry["mat"] * np.array([[1.], [.5]])  # Steering modes differ.
    online = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=4,
                         music_step=music_step, weight_type=weight_type, steering=steering,
                         **({} if window is None else {"window": window}),
                         **({} if eigenvalue_weight is None else {"eigenvalue_weight": eigenvalue_weight}))
    assert online.eigenvalue_weight == (eigenvalue_weight or "unnormalized")
    assert online.window == (window or "conj")
    results = []
    for start in range(0, signal.shape[1], chunk_size):
        results.extend(online.process(signal[:, start:start + chunk_size]))
    # Compare only full STFT windows; the offline convenience function pads its final window.
    full_count = 1 + (signal.shape[1] - 512) // 128
    spec = mx.stft_mch(signal, mx.make_window(online.window, 512), 128)[:, :full_count, online.min_bin:online.max_bin]
    expected = compute_music_spec(spec, 1, tf_config, online.df, online.min_bin,
                                  win_size=4, step=music_step, weight_type=weight_type,
                                  steering=steering,
                                  eigenvalue_weight=online.eigenvalue_weight).real.sum(axis=1)
    assert_allclose([result.power_db for result in results], 10 * np.log10(expected + 1), atol=1e-9)
    for i, result in enumerate(results):
        assert result.sample_start == i * music_step * 128
        assert result.sample_end == result.sample_start + 512 + 3 * 128
        assert result.direction_ids == (3, 9)
    assert online._samples.shape[1] < 512
    assert len(online._spectra) <= 4


def test_online_startup_silence_direction_and_reset(tf_config, rng):
    online = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2)
    assert online.process(np.zeros((2, 767))) == []
    silent = online.process(np.zeros((2, 1)))[0]
    assert_array_equal(silent.power_db, 0)
    assert silent.sources == []
    online.reset()
    source = rng.normal(size=1100)
    results = online.process(np.stack([source, -source]))
    assert [item.sample_start for item in results] == [0, 256]
    assert all(item.sources[0]["direction_id"] == 9 for item in results)
    assert results[0].sources[0]["azimuth_deg"] == pytest.approx(90)
    record = results[0].to_dict(include_spectrum=True)
    assert record["direction_ids"] == [3, 9]
    assert record["time_end"] == 768 / 22050
    assert json.loads(json.dumps(record, allow_nan=False))["sources"][0]["position"] == [0, 1, 0]
    assert "power_db" not in results[0].to_dict()


def test_online_uses_archive_settings(tf_config):
    tf_config.update(samplingRate="22050", nfft="512")
    online = OnlineMUSIC(tf_config)
    assert (online.channels, online.sample_rate, online.fft_len) == (2, 22050, 512)
    with pytest.raises(ValueError, match="samplingRate"):
        OnlineMUSIC(tf_config, sample_rate=16000)
    with pytest.raises(ValueError, match="nfft"):
        OnlineMUSIC(tf_config, fft_len=256)


@pytest.mark.parametrize("kwargs,match", [
    ({"src_num": 2}, "src_num"), ({"music_step": 0}, "music_step"),
    ({"stft_step": 513}, "stft_step"), ({"max_freq": 12000}, "max_freq"),
    ({"min_freq": 301, "max_freq": 302}, "empty"),
    ({"weight_type": "other"}, "weight_type"), ({"steering": "raw"}, "steering"),
    ({"window": "blackman"}, "window"), ({"eigenvalue_weight": "sqrt"}, "eigenvalue_weight"),
    ({"weight_type": "A", "min_freq": 0}, "A weighting"),
])
def test_online_rejects_invalid_settings(tf_config, kwargs, match):
    with pytest.raises(ValueError, match=match):
        OnlineMUSIC(tf_config, sample_rate=22050, **kwargs)


@pytest.mark.parametrize("samples", [np.zeros((1, 512)), np.zeros(512),
                                     np.full((2, 10), np.nan), np.ones((2, 10), complex)])
def test_online_rejects_invalid_blocks(tf_config, samples):
    online = OnlineMUSIC(tf_config, sample_rate=22050)
    with pytest.raises(ValueError):
        online.process(samples)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_decoding_preserves_channels_and_full_scale(tmp_path, width):
    scale = 1 << (8 * width - 1)
    samples = np.array([[-scale, 0, scale - 1], [scale - 1, -scale, 0]], dtype=np.int64)
    path = tmp_path / "pcm.wav"
    mx.save_mch_wave(samples, path, sample_width=width)
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    assert_allclose(audio.pcm_to_float(raw, 2, width, byteorder="<"), samples / scale)
    if width > 1:
        big_endian = np.frombuffer(raw, np.uint8).reshape(-1, width)[:, ::-1].tobytes()
        assert_allclose(audio.pcm_to_float(big_endian, 2, width, byteorder=">"), samples / scale)
    with pytest.raises(ValueError, match="complete"):
        audio.pcm_to_float(raw[:-1], 2, width)


class FakeStream:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.writes = []
        self.stopped = self.closed = False

    def write(self, data, **kwargs):
        self.writes.append(data)

    def start_stream(self):
        pass

    def stop_stream(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def is_active(self):
        return not self.stopped

    def get_write_available(self):
        return 12


@pytest.fixture
def fake_pa(monkeypatch):
    class FakePA:
        devices = [
            {"name": "micarrayx_playback", "maxInputChannels": 8, "maxOutputChannels": 8, "hostApi": 0},
            {"name": "micarrayx_capture", "maxInputChannels": 8, "maxOutputChannels": 8, "hostApi": 0},
            {"name": "Loopback device 0", "maxInputChannels": 8, "maxOutputChannels": 8, "hostApi": 0},
            {"name": "Loopback device 1", "maxInputChannels": 8, "maxOutputChannels": 8, "hostApi": 0},
            {"name": "micarrayx_capture", "maxInputChannels": 8, "maxOutputChannels": 8, "hostApi": 1},
        ]

        def __init__(self):
            self.terminated = False
            self.stream = None

        def get_device_count(self):
            return len(self.devices)

        def get_device_info_by_index(self, index):
            return dict(defaultSampleRate=16000.0, **self.devices[index])

        def get_host_api_info_by_index(self, index):
            return {"name": "ALSA" if index == 0 else "JACK"}

        def get_format_from_width(self, width, unsigned):
            assert unsigned is True
            return width

        def open(self, **kwargs):
            self.stream = FakeStream(kwargs)
            return self.stream

        def terminate(self):
            self.terminated = True

    instance = FakePA()
    module = SimpleNamespace(PyAudio=lambda: instance, paAbort=2, paContinue=0)
    monkeypatch.setattr(audio, "_pyaudio", lambda: module)
    return instance


def test_device_selection_is_alsa_specific_and_unambiguous(fake_pa):
    assert audio.resolve_device(fake_pa, "micarrayx_capture", "input") == 1
    assert audio.resolve_device(fake_pa, "3", "output") == 3
    with pytest.raises(ValueError, match="Ambiguous"):
        audio.resolve_device(fake_pa, "Loopback", "input")
    with pytest.raises(ValueError, match="not found"):
        audio.resolve_device(fake_pa, 4, "input")
    with pytest.raises(ValueError, match="not found"):
        audio.resolve_device(fake_pa, "missing", "output")


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_playback_writes_exact_pcm_including_short_last_chunk(fake_pa, tmp_path, width):
    path = tmp_path / "input.wav"
    mx.save_mch_wave(np.arange(14).reshape(2, 7), path, sample_width=width, framerate=22050)
    assert audio.play_wav(path, chunk_size=3) == 7
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(7)
    written = b"".join(fake_pa.stream.writes)
    assert written[:len(raw)] == raw
    # Trailing audio must be genuine silence, including unsigned 8-bit PCM.
    assert written[len(raw):] == bytes([128 if width == 1 else 0]) * 15 * 2 * width
    assert fake_pa.stream.kwargs["channels"] == 2
    assert fake_pa.stream.kwargs["rate"] == 22050
    assert fake_pa.stream.kwargs["output_device_index"] == 0
    assert fake_pa.stream.kwargs["format"] == width
    assert fake_pa.stream.closed and fake_pa.stream.stopped and fake_pa.terminated


@pytest.mark.parametrize("length", [7, 100])
def test_playback_delivers_tail_when_device_discards_pending_buffer(fake_pa, tmp_path, length):
    """Model ALSA's stop behavior rather than assuming stop_stream drains it."""
    class DroppingStream(FakeStream):
        def __init__(self, kwargs):
            super().__init__(kwargs)
            self.pending = bytearray()
            self.delivered = bytearray()
            self.frame_bytes = kwargs["channels"] * kwargs["format"]

        def write(self, data, **kwargs):
            self.pending.extend(data)
            count = max(0, len(self.pending) - self.get_write_available() * self.frame_bytes)
            self.delivered.extend(self.pending[:count])
            del self.pending[:count]

        def stop_stream(self):
            self.pending.clear()
            super().stop_stream()

    def open_stream(**kwargs):
        fake_pa.stream = DroppingStream(kwargs)
        return fake_pa.stream

    fake_pa.open = open_stream
    path = tmp_path / "input.wav"
    mx.save_mch_wave(np.arange(length * 2).reshape(2, length), path)
    assert audio.play_wav(path, chunk_size=3) == length
    with wave.open(str(path), "rb") as wav:
        expected = wav.readframes(length)
    assert fake_pa.stream.delivered[:len(expected)] == expected


def test_looped_playback_rewinds_without_reopening_stream(fake_pa, monkeypatch, tmp_path):
    path = tmp_path / "input.wav"
    mx.save_mch_wave(np.arange(10).reshape(2, 5), path)
    original = FakeStream.write

    def interrupt_after_two_loops(self, data, **kwargs):
        if len(self.writes) == 4:
            raise KeyboardInterrupt
        original(self, data, **kwargs)

    monkeypatch.setattr(FakeStream, "write", interrupt_after_two_loops)
    with pytest.raises(KeyboardInterrupt):
        audio.play_wav(path, chunk_size=3, loop=True)
    writes = fake_pa.stream.writes
    assert writes[:2] == writes[2:]
    assert fake_pa.stream.closed and fake_pa.terminated


def test_capture_queues_multichannel_data_and_closes_on_interrupt(fake_pa):
    capture = PyAudioCapture(channels=2, sample_rate=16000, queue_size=2)
    with pytest.raises(KeyboardInterrupt):
        with capture:
            raw = np.array([[1000, -1000], [2000, -2000]], dtype=np.int16).T.tobytes()
            assert fake_pa.stream.kwargs["stream_callback"](raw, 2, {}, 0) == (None, 0)
            assert_allclose(next(iter(capture)), [[1000 / 32768, -1000 / 32768],
                                                 [2000 / 32768, -2000 / 32768]])
            raise KeyboardInterrupt
    assert fake_pa.stream.closed and fake_pa.stream.stopped and fake_pa.terminated


@pytest.mark.parametrize("status,blocks,match", [(2, 1, "discontinuity"), (0, 2, "queue is full")])
def test_capture_fails_explicitly_on_audio_loss(fake_pa, status, blocks, match):
    with PyAudioCapture(channels=2, sample_rate=16000, queue_size=1) as capture:
        for _ in range(blocks):
            result = capture._callback(b"\0" * 8, 2, {}, status)
        assert result == (None, 2)
        with pytest.raises(RuntimeError, match=match):
            next(iter(capture))
    assert fake_pa.terminated


def test_capture_releases_portaudio_after_open_failure(fake_pa, monkeypatch):
    def fail(**kwargs):
        raise OSError("busy")
    monkeypatch.setattr(fake_pa, "open", fail)
    with pytest.raises(OSError, match="busy"):
        with PyAudioCapture(channels=2, sample_rate=16000):
            pass
    assert fake_pa.terminated


def test_capture_stop_preserves_all_queued_audio(fake_pa):
    with PyAudioCapture(channels=2, sample_rate=16000) as capture:
        first = np.full((2, 2), 1000, dtype=np.int16).tobytes()
        second = np.full((2, 2), -2000, dtype=np.int16).tobytes()
        capture._callback(first, 2, {}, 0)
        capture._callback(second, 2, {}, 0)
        capture.stop()
        assert fake_pa.stream.stopped
        actual = list(capture)
        assert len(actual) == 2
        assert_allclose(actual[0], 1000 / 32768)
        assert_allclose(actual[1], -2000 / 32768)
    assert fake_pa.stream.closed and fake_pa.terminated


def test_create_virtual_mic_config_pairs_explicit_subdevices(tmp_path):
    base = tmp_path / "alsa.conf"
    base.write_text("# base\n")
    path = create_config(tmp_path / "generated.conf", card="Loopback", subdevice=2, alsa_base=base)
    config = path.read_text()
    assert f"<{base}>" in config
    assert 'pcm.micarrayx_playback {\n    type hw\n    card "Loopback"\n    device 0\n    subdevice 2' in config
    assert 'pcm.micarrayx_capture {\n    type hw\n    card "Loopback"\n    device 1\n    subdevice 2' in config
    with pytest.raises(ValueError):
        create_config(tmp_path / "bad.conf", card='Loopback"\n}', alsa_base=base)
    with pytest.raises(ValueError):
        create_config(base, alsa_base=base)


def test_online_command_streams_jsonl_and_limits_duration(monkeypatch, tf_archive, tmp_path, rng):
    from micarrayx.online import localize
    source = rng.normal(size=2400)
    signal = np.stack([source, -source])
    ready = tmp_path / "ready"

    class Capture:
        def __init__(self, device, **kwargs):
            assert kwargs["channels"] == 2
            assert kwargs["sample_rate"] == 22050

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def __iter__(self):
            assert ready.is_file()
            for start in range(0, 2400, 400):
                yield signal[:, start:start + 400]

    monkeypatch.setattr(localize, "PyAudioCapture", Capture)
    output = tmp_path / "results.jsonl"
    online_main([str(tf_archive), "--music-win-size", "3", "--music-step", "2",
                 "--duration", str(1800 / 22050), "--output", str(output),
                 "--ready-file", str(ready), "--spectrum"])
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 5
    assert all(record["sources"][0]["direction_id"] == 9 for record in records)
    assert records[-1]["sample_end"] == 1792
    assert not ready.exists()


def test_online_command_stop_file_finishes_queued_blocks(monkeypatch, tf_archive, tmp_path):
    from micarrayx.online import localize
    stop_file = tmp_path / "done"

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
            stop_file.touch()
            yield np.zeros((2, 512))
            assert self.stopped
            # Samples received before stop() remain available for localization.
            yield np.zeros((2, 512))

    monkeypatch.setattr(localize, "PyAudioCapture", Capture)
    output = tmp_path / "results.jsonl"
    online_main([str(tf_archive), "--music-win-size", "3", "--music-step", "2",
                 "--stop-file", str(stop_file), "--output", str(output)])
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["sample_end"] for record in records] == [768, 1024]


def _ring_config(count=8):
    """Eight microphones on a ring, one TF every 360/count degrees."""
    mics = .05 * np.exp(1j * np.arange(8) * np.pi / 4)
    frequencies = np.fft.rfftfreq(512, 1 / 16000)
    config = {"samplingRate": "16000", "nfft": "512", "tf": {}}
    for index in range(count):
        angle = -np.pi + 2 * np.pi * index / count
        delays = (mics.real * np.cos(angle) + mics.imag * np.sin(angle)) / 343
        config["tf"][index] = {"position": [np.cos(angle), np.sin(angle), 0],
                               "mat": np.exp(2j * np.pi * delays[:, None] * frequencies)}
    return config


def _source(config, direction_id, rng, frames=16000):
    tf = config["tf"][direction_id]["mat"]
    spec = rng.normal(size=(257, frames // 128)) + 1j * rng.normal(size=(257, frames // 128))
    out = np.zeros((8, frames + 512))
    for frame in range(spec.shape[1]):
        out[:, frame * 128:frame * 128 + 512] += np.fft.irfft(tf * spec[:, frame], 512, axis=1)
    return out[:, :frames] + 1e-4 * rng.normal(size=(8, frames))


def test_azimuth_range_uses_only_selected_transfer_functions(rng):
    config = _ring_config(36)
    signal = _source(config, 27, rng)  # +90 degrees
    full = OnlineMUSIC(config, src_num=1, threshold=-100).process(signal)[0]
    limited_online = OnlineMUSIC(config, src_num=1, threshold=-100, min_deg=-90, max_deg=0)
    assert limited_online.active_direction_ids == tuple(range(9, 19))
    limited = limited_online.process(signal)[0]
    assert full.sources[0]["azimuth_deg"] == pytest.approx(90)
    # The true direction is excluded, so it cannot be reported or computed.
    assert all(-90 <= source["azimuth_deg"] <= 0 for source in limited.sources)
    assert np.isnan(limited.power_db[:9]).all() and np.isnan(limited.power_db[19:]).all()
    payload = limited.to_dict(include_spectrum=True)
    assert payload["power_db"][0] is None and payload["power_db"][9] is not None
    json.dumps(payload, allow_nan=False)
    # Inside the range, the subset spectrum equals the full one (same TFs, same window).
    assert_allclose(limited.power_db[9:19], full.power_db[9:19])


def test_partial_azimuth_range_does_not_join_its_ends(rng):
    config = _ring_config(36)
    # Sources at both ends of a partial range must remain two separate peaks.
    signal = _source(config, 9, rng) + _source(config, 18, rng)   # -90 and 0 degrees
    # Between the ~40 dB valley and ~65 dB peaks: two islands at the two ends,
    # which a circular search would merge into one.
    online = OnlineMUSIC(config, src_num=2, threshold=55, min_deg=-90, max_deg=0)
    found = {round(source["azimuth_deg"]) for source in online.process(signal)[0].sources}
    assert found == {-90, 0}


def test_azimuth_range_includes_both_names_of_180_degrees():
    config = _ring_config(36)
    assert OnlineMUSIC(config, min_deg=170, max_deg=180).active_direction_ids == (0, 35)
    assert OnlineMUSIC(config, min_deg=-180, max_deg=-170).active_direction_ids == (0, 1)


@pytest.mark.parametrize("kwargs", [{"min_deg": 10, "max_deg": 10}, {"min_deg": 20, "max_deg": 10},
                                    {"min_deg": -200}, {"max_deg": 200}, {"min_deg": 1, "max_deg": 2},
                                    {"min_deg": float("nan")}])
def test_invalid_azimuth_range_is_rejected(kwargs):
    with pytest.raises(ValueError):
        OnlineMUSIC(_ring_config(36), **kwargs)


def test_live_azimuth_range_change_keeps_stream(rng):
    config = _ring_config(36)
    online = OnlineMUSIC(config, src_num=1, threshold=-100, music_win_size=10, music_step=10)
    online.process(_source(config, 27, rng, 4000))
    online.configure(min_freq=500, max_freq=2800, src_num=1, threshold=-100, min_deg=-90, max_deg=0)
    assert online.min_deg == -90 and online.max_deg == 0
    result = online.process(_source(config, 27, rng, 2000))[0]
    assert np.isnan(result.power_db[27])
