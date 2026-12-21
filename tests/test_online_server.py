"""Real HTTP/SSE protocol tests with deterministic audio instead of a device."""

from contextlib import contextmanager
import json
from queue import Empty
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from micarrayx.online import OnlineMUSIC
from micarrayx.online.server import (MusicHTTPServer, OnlineMusicService, apply_input_gain,
                                     channel_levels)


def make_service(tf_config, **kwargs):
    localizer = OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2)
    return OnlineMusicService(localizer, **kwargs)


def test_channel_levels_are_finite_and_identify_clipping():
    levels = channel_levels(np.array([[0., 0.], [.5, -.5], [1., -1.]]))
    assert levels[0]["rms_dbfs"] == -120
    assert levels[1]["rms_dbfs"] == pytest.approx(-6.0206, abs=1e-4)
    assert levels[1]["clipping"] is False
    assert levels[2]["peak_dbfs"] == 0
    assert levels[2]["clipping"] is True


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_channel_levels_identify_positive_pcm_limit(width):
    full_scale = 1 - 2 ** -(width * 8 - 1)
    assert channel_levels(np.array([[full_scale]]), sample_width=width)[0]["clipping"] is True


def test_service_spectra_metadata_and_initial_snapshot(tf_config, rng):
    source = rng.normal(0, .1, size=1800)

    class Capture:
        def __init__(self, **options):
            assert options["channels"] == 2
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            for offset in range(0, 1800, 300):
                yield np.stack([source[offset:offset + 300], -source[offset:offset + 300]])

    service = make_service(tf_config, capture_factory=Capture)
    service._run()
    queue, initial = service.subscribe()
    try:
        snapshot = dict(initial)
        config, status, frame = [snapshot[key] for key in ("config", "status", "frame")]
        assert [direction["id"] for direction in config["directions"]] == [3, 9]
        assert status["state"] == "stopped"
        assert status["sequence"] == 5
        assert frame["stream_id"] == config["stream_id"]
        assert frame["result"]["direction_ids"] == [3, 9]
        assert len(frame["result"]["power_db"]) == 2
        assert frame["result"]["sources"][0]["azimuth_deg"] == 90
        assert frame["processing_ms"] >= 0
        assert len(frame["levels"]) == 2
        assert config["gsc"]["enabled"] is True
        assert config["protocol_version"] == 3
        assert config["steering"] == "amplitude"
        assert config["window"] == "conj"
        assert config["eigenvalue_weight"] == "unnormalized"
        assert frame["result"]["sources"][0]["source_id"] == 0
        assert frame["result"]["tracks"][0]["source_id"] == 0
        assert snapshot["audio"]["source_id"] == 0
        assert frame["enhanced_sources"][0]["direction_id"] == 9
        assert snapshot["audio"]["audio_stream_id"] == frame["enhanced_sources"][0]["audio_stream_id"]
        assert snapshot["audio"]["sample_end"] == 1800
        json.dumps(frame, allow_nan=False)
    finally:
        service.unsubscribe(queue)
    assert service.status()["clients"] == 0


def test_slow_client_queue_keeps_latest_without_blocking_other_clients(tf_config):
    service = make_service(tf_config, client_queue_size=1)
    slow, _ = service.subscribe()
    fast, _ = service.subscribe()
    for sequence in range(100):
        service._publish("frame", {"sequence": sequence})
        assert json.loads(fast.get_nowait()[1])["sequence"] == sequence
    assert slow.qsize() == 1
    assert json.loads(slow.get_nowait()[1])["sequence"] == 99
    with pytest.raises(Empty):
        slow.get_nowait()
    service.unsubscribe(slow)
    service.unsubscribe(fast)


@contextmanager
def serve(service):
    server = MusicHTTPServer(("127.0.0.1", 0), service, heartbeat_seconds=.1)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        service.stop()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def read_event(response, expected):
    name = None
    for _ in range(100):
        line = response.readline().decode().rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        if line.startswith("data: ") and name == expected:
            return json.loads(line[6:])
    raise AssertionError(f"No {expected} event received")


def test_multiple_sse_clients_share_one_capture_and_http_stays_responsive(tf_config):
    closed = threading.Event()
    opened = []

    class Capture:
        def __init__(self, **options):
            opened.append(options)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            closed.set()
        def __iter__(self):
            rng = np.random.default_rng(4)
            while True:
                source = rng.normal(0, .1, size=512)
                yield np.stack([source, -source])
                time.sleep(.01)

    service = make_service(tf_config, capture_factory=Capture)
    service.start()
    with serve(service) as url:
        with urlopen(url + "/api/events", timeout=3) as first, urlopen(url + "/api/events", timeout=3) as second:
            assert first.headers["Content-Type"].startswith("text/event-stream")
            assert first.headers["Access-Control-Allow-Origin"] == "*"
            config = read_event(first, "config")
            assert read_event(second, "config")["stream_id"] == config["stream_id"]
            for response in (first, second):
                frame = read_event(response, "frame")
                assert frame["result"]["sources"][0]["direction_id"] == 9
                assert frame["result"]["power_db"][1] > frame["result"]["power_db"][0]
                audio = read_event(response, "audio")
                assert audio["direction_id"] == 9
                assert audio["encoding"] == "pcm_s16le"
                assert audio["sample_count"] > 0
                assert audio["stream_id"] == config["stream_id"]
            with urlopen(url + "/health", timeout=1) as response:
                assert json.load(response)["state"] == "running"
            with urlopen(url + "/api/config", timeout=1) as response:
                assert json.load(response)["channels"] == 2
    assert len(opened) == 1
    assert closed.is_set()
    assert not service._thread.is_alive()


def test_audio_error_is_visible_over_http_and_sse(tf_config):
    def unavailable(**options):
        raise OSError("Loopback device is busy")

    service = make_service(tf_config, capture_factory=unavailable)
    service._run()
    with serve(service) as url:
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/health", timeout=1)
        assert error.value.code == 503
        assert json.load(error.value)["error"] == "Loopback device is busy"
        with urlopen(url + "/api/events", timeout=1) as response:
            state = read_event(response, "status")
            assert state["state"] == "error"
            assert state["error"] == "Loopback device is busy"
        with pytest.raises(HTTPError) as missing:
            urlopen(url + "/missing", timeout=1)
        assert missing.value.code == 404


def test_service_cannot_start_duplicate_capture(tf_config):
    service = make_service(tf_config, capture_factory=lambda **kwargs: None)
    service.start()
    with pytest.raises(RuntimeError, match="only be started once"):
        service.start()
    service.stop()


def test_targets_change_at_each_music_window_inside_one_capture_block(tf_config, rng):
    from micarrayx.online.music import LocalizationResult

    block = rng.normal(0, .08, (2, 1800))

    class Capture:
        def __init__(self, **options): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self): return iter([block])

    service = make_service(tf_config, capture_factory=Capture, gsc_win_size=3, client_queue_size=100,
                           tracker_min_interval=0.)
    sources = [{"direction_id": key, "position": [1, 0, 0], "azimuth_deg": 0 if key == 3 else 90, "elevation_deg": 0}
               for key in (3, 9)]
    service.localizer.process = lambda block: [
        LocalizationResult(0, 768, 22050, [3, 9], np.array([60., 10.]), sources[:1]),
        LocalizationResult(256, 1024, 22050, [3, 9], np.array([10., 60.]), sources[1:]),
        LocalizationResult(512, 1280, 22050, [3, 9], np.array([0., 0.]), [])]
    queue, _ = service.subscribe()
    service._run()
    events = []
    while not queue.empty():
        name, payload = queue.get_nowait()
        events.append((name, json.loads(payload)))
    ended = [payload for name, payload in events if name == "audio" and payload["ended"]]
    assert [(packet["direction_id"], packet["sample_end"]) for packet in ended] == [(3, 1024), (9, 1280)]
    assert service.enhancer.input_samples == 1800
    assert service._latest["enhanced_sources"] == []
    assert service._latest_audio == {}
    service.unsubscribe(queue)


def test_gsc_can_be_disabled_without_changing_localization(tf_config):
    service = make_service(tf_config, gsc_enabled=False)
    assert service.enhancer is None
    assert service.config["gsc"]["enabled"] is False


def test_server_routes_tracker_ids_through_motion_silence_and_expiry(tf_config, rng):
    from micarrayx.online import LocalizationResult

    block = rng.normal(0, .08, (2, 2048))

    class Capture:
        def __init__(self, **options): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self): return iter([block])

    service = make_service(tf_config, capture_factory=Capture, gsc_win_size=3,
                           tracker_max_diff=10, tracker_min_interval=.015, client_queue_size=100)
    observations = [[(3, 0)], [(9, 5)], [], [(9, 5)], [], []]
    results = [LocalizationResult(end - 768, end, 22050, (3, 9), np.array([60., 60.]),
                                  [{"direction_id": key, "azimuth_deg": angle, "elevation_deg": 0,
                                    "position": [1, 0, 0]} for key, angle in sources])
               for end, sources in zip(range(768, 2049, 256), observations)]
    service.localizer.process = lambda block: results
    queue, _ = service.subscribe()
    service._run()
    assert service.status()["state"] == "stopped"
    events = []
    while not queue.empty():
        event, payload = queue.get_nowait()
        events.append((event, json.loads(payload)))
    frames = [payload for event, payload in events if event == "frame"]
    assert [[source["source_id"] for source in frame["result"]["sources"]] for frame in frames] == [[0], [0], [], [0], [], []]
    assert frames[2]["result"]["tracks"][0]["detected"] is False
    assert frames[2]["enhanced_sources"][0]["source_id"] == 0
    assert frames[-1]["result"]["expired_source_ids"] == [0]
    assert frames[-1]["enhanced_sources"] == []
    audio = [payload for event, payload in events if event == "audio"]
    assert {packet["source_id"] for packet in audio} == {0}
    assert {packet["direction_id"] for packet in audio} == {3, 9}
    assert len({packet["audio_stream_id"] for packet in audio}) == 1
    assert [packet["sequence"] for packet in audio] == list(range(1, len(audio) + 1))
    assert all(a["sample_end"] == b["sample_start"] for a, b in zip(audio, audio[1:]))
    assert audio[-1]["sample_end"] == 2048 and audio[-1]["ended"]
    history = service.source_history_snapshot()
    assert history["revision"] == frames[-1]["source_history_revision"] == 1
    summary = history["sources"][0]
    assert summary["source_id"] == 0 and summary["observation_count"] == 3
    assert summary["start_direction"]["azimuth_deg"] == 0
    assert summary["end_direction"]["azimuth_deg"] == 5
    assert summary["audio_stream_id"] == audio[0]["audio_stream_id"]
    assert summary["reason"] == "expired"
    service.unsubscribe(queue)


def test_completed_source_statistics_are_available_over_http_and_initial_sse_without_asr(tf_config, rng):
    from micarrayx.online import LocalizationResult

    block = rng.normal(0, .08, (2, 1024))
    class Capture:
        def __init__(self, **options): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self): yield block

    service = make_service(tf_config, capture_factory=Capture, gsc_enabled=False,
                           tracker_max_diff=10, tracker_min_interval=0)
    samples = [(0, 512, 175, 40), (256, 768, -175, 60), (512, 1024, None, None)]
    results = [LocalizationResult(start, end, 22050, (3, 9), np.array([40., 60.]),
                [{"direction_id": 3, "azimuth_deg": angle, "elevation_deg": 0, "power_db": power}]
                if angle is not None else []) for start, end, angle, power in samples]
    service.localizer.process = lambda block: results
    service._run()
    with serve(service) as url:
        with urlopen(url + "/api/source-history") as response:
            history = json.load(response)
            assert response.headers["Access-Control-Allow-Origin"] == "*"
        summary = history["sources"][0]
        assert summary["mean_power_db"] == pytest.approx(57.0329137812)
        assert abs(summary["mean_direction"]["azimuth_deg"]) == pytest.approx(180)
        assert summary["start_direction"]["azimuth_deg"] == 175
        assert summary["end_direction"]["azimuth_deg"] == -175
        assert summary["audio_stream_id"] is None
        assert service.transcriber.snapshot()["sessions"] == []
        with urlopen(url + "/api/events", timeout=2) as response:
            assert read_event(response, "source_history") == history
    assert service.source_history_snapshot() == history


def patch_config(url, changes):
    request = Request(url + "/api/config", data=json.dumps(changes).encode(),
                      headers={"Content-Type": "application/json"}, method="PATCH")
    with urlopen(request, timeout=3) as response:
        return json.load(response)


@pytest.mark.parametrize("changes", [
    {}, [], {"min_freq": -1}, {"min_freq": 8000}, {"max_freq": 0}, {"max_freq": 12000},
    {"min_freq": 2000, "max_freq": 2001}, {"music_src_num": 0}, {"music_src_num": 2},
    {"music_src_num": 1.0}, {"music_src_num": True}, {"thresh": float("nan")},
    {"thresh": float("inf")}, {"thresh": "33"}, {"max_diff_deg": 181},
    {"min_interval_seconds": -1}, {"unknown": 1}, {"min_freq": 500, "max_diff_deg": -1},
    {"min_freq": 300, "min-freq": 400}, {"thresh": 10 ** 500},
    {"input_gain_db": 40.5}, {"input_gain_db": -41}, {"input_gain_db": True},
    {"input_gain_db": "6"}, {"input_gain_db": 6, "thresh": float("nan")},
    {"min_deg": 10, "max_deg": 10}, {"min_deg": 30, "max_deg": 20}, {"min_deg": -181},
    {"max_deg": 181}, {"min_deg": 10, "max_deg": 20}, {"max_deg": float("nan")},
])
def test_invalid_remote_parameter_patch_is_atomic(tf_config, changes):
    service = make_service(tf_config)
    original = service.configuration()
    with serve(service) as url:
        with pytest.raises(HTTPError) as error:
            patch_config(url, changes)
        assert error.value.code == 400
        assert json.load(error.value)["error"]
        with urlopen(url + "/api/config") as response:
            assert json.load(response) == original
    assert service.localizer.min_freq == original["parameters"]["min_freq"]
    assert service.tracker.max_diff == original["parameters"]["max_diff_deg"]
    assert service.input_gain_db == original["parameters"]["input_gain_db"] == 0


def test_live_azimuth_range_limits_directions_and_nulls_other_powers(tf_config):
    service = make_service(tf_config)
    assert service.configuration()["active_direction_ids"] == [3, 9]
    with serve(service) as url:
        updated = patch_config(url, {"min_deg": 45, "max_deg": 180})
        assert updated["parameters"]["min_deg"] == 45 and updated["parameters"]["max_deg"] == 180
        assert updated["active_direction_ids"] == [9]
        assert service.localizer.active_direction_ids == (9,)


def test_input_gain_scales_and_saturates_like_an_adc():
    block = np.array([[.1, -.2], [.6, -.6]])
    assert apply_input_gain(block, 0) is block
    gained = apply_input_gain(block, 20 * np.log10(2))
    np.testing.assert_allclose(gained, [[.2, -.4], [1., -1.]])
    np.testing.assert_allclose(apply_input_gain(block, -20), block / 10)


@pytest.mark.parametrize("gain", [-40.5, 41, float("nan")])
def test_invalid_initial_input_gain_is_rejected(tf_config, gain):
    with pytest.raises(ValueError, match="input_gain_db"):
        make_service(tf_config, input_gain_db=gain)


def test_live_input_gain_changes_levels_of_following_blocks(tf_config):
    blocks = []

    class Capture:
        def __init__(self, **options): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self):
            for index in range(6):
                if index == 3:
                    service.update_parameters({"input_gain_db": 20})
                yield np.full((2, 300), .01)

    service = make_service(tf_config, capture_factory=Capture, gsc_enabled=False,
                           client_queue_size=100, input_gain_db=-6)
    assert service.configuration()["parameters"]["input_gain_db"] == -6
    assert service.configuration()["input_gain"]["max_db"] == 40
    queue, _ = service.subscribe()
    service._run()
    while True:
        try:
            event, payload = queue.get_nowait()
        except Empty:
            break
        if event == "frame":
            blocks.append((json.loads(payload)["config_revision"], json.loads(payload)["levels"][0]["rms_dbfs"]))
    assert {revision for revision, _ in blocks} == {0, 1}
    for revision, level in blocks:
        assert level == pytest.approx(-40 + (20 if revision else -6), abs=1e-6)
    assert service.configuration()["parameters"]["input_gain_db"] == 20.


def test_live_patch_broadcasts_to_clients_without_reopening_capture_or_gsc(tf_config):
    from copy import deepcopy
    config = deepcopy(tf_config)
    for entry in config["tf"].values():
        entry["mat"] = np.vstack([entry["mat"], entry["mat"]])
    opened = []

    class Capture:
        def __init__(self, **options): opened.append(options)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self):
            rng = np.random.default_rng(19)
            while True:
                source = rng.normal(0, .1, 512)
                yield np.stack([source, -source, source, -source]) + rng.normal(0, 1e-5, (4, 512))
                time.sleep(.02)

    service = make_service(config, capture_factory=Capture)
    localizer, tracker, enhancer = service.localizer, service.tracker, service.enhancer
    service.start()
    with serve(service) as url:
        with urlopen(url + "/api/events", timeout=3) as first, urlopen(url + "/api/events", timeout=3) as second:
            initial = read_event(first, "config")
            read_event(second, "config")
            frame = read_event(first, "frame")
            audio = read_event(first, "audio")
            processor = enhancer._streams[audio["source_id"]]["processor"]
            updated = patch_config(url, {"min-freq": 500, "max-freq": 6000, "music-src-num": 2,
                                         "thresh": 34, "max_diff_deg": 5, "min_interval_seconds": .2})
            assert updated["stream_id"] == initial["stream_id"]
            assert updated["config_revision"] == 1
            assert updated["parameters"] == dict(input_gain_db=0., min_deg=-180., max_deg=180., min_freq=500., max_freq=6000., music_src_num=2,
                                                  thresh=34., max_diff_deg=5., min_interval_seconds=.2)
            for response in (first, second):
                assert read_event(response, "config")["config_revision"] == 1
                current = read_event(response, "frame")
                assert current["config_revision"] == 1
                assert current["result"]["sample_end"] > frame["result"]["sample_end"]
            next_audio = read_event(first, "audio")
            assert next_audio["audio_stream_id"] == audio["audio_stream_id"]
            assert next_audio["source_id"] == audio["source_id"]
            assert enhancer._streams[audio["source_id"]]["processor"] is processor
            assert service.localizer is localizer and service.tracker is tracker and service.enhancer is enhancer
            assert enhancer.max_sources == 2 and len(opened) == 1
            assert patch_config(url, {"thresh": 34})["config_revision"] == 1


def test_concurrent_partial_updates_merge_and_cors_allows_patch(tf_config):
    from concurrent.futures import ThreadPoolExecutor
    service = make_service(tf_config)
    with serve(service) as url:
        with ThreadPoolExecutor(2) as executor:
            results = list(executor.map(lambda patch: patch_config(url, patch),
                                        [{"thresh": 40}, {"max_diff_deg": 20}]))
        assert sorted(result["config_revision"] for result in results) == [1, 2]
        assert service.configuration()["parameters"]["thresh"] == 40
        assert service.configuration()["parameters"]["max_diff_deg"] == 20
        with urlopen(Request(url + "/api/config", method="OPTIONS")) as response:
            assert response.status == 204
            assert "PATCH" in response.headers["Access-Control-Allow-Methods"]
            assert "Content-Type" in response.headers["Access-Control-Allow-Headers"]


def test_patch_rejects_malformed_json_and_wrong_content_type(tf_config):
    service = make_service(tf_config)
    with serve(service) as url:
        for content_type, raw, status in [("application/json", b"{broken", 400),
                                          ("text/plain", b"{}", 415),
                                          ("application/json", b"x" * 16385, 413)]:
            request = Request(url + "/api/config", data=raw, headers={"Content-Type": content_type}, method="PATCH")
            with pytest.raises(HTTPError) as error:
                urlopen(request, timeout=3)
            assert error.value.code == status


@pytest.mark.parametrize("adapt", ["target_absent", "always"])
def test_service_reports_and_applies_gsc_adaptation(tf_config, rng, adapt):
    service = make_service(tf_config, audio_output="gsc", gsc_adapt=adapt)
    assert service.configuration()["gsc"]["adapt"] == adapt
    assert service.enhancer.adapt == adapt
    service._set_state("running")
    signal = rng.normal(0, .1, 1800)
    service._process_block(np.stack([signal, -signal]))
    assert service.enhancer.targets
    assert all(target["adapt"] == adapt for target in service.enhancer.targets)
    service.stop()


def test_service_defaults_to_target_absent_adaptation(tf_config):
    service = make_service(tf_config)
    assert service.configuration()["gsc"]["adapt"] == "target_absent"
    assert service.configuration()["gsc"]["output"] == "gsc"
    assert service.enhancer.output == "gsc"
    with pytest.raises(ValueError):
        make_service(tf_config, gsc_adapt="sometimes")
