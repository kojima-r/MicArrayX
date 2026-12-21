"""Transcription protocol tests against a local WebSocket, with no API charges."""

import asyncio
import base64
from contextlib import contextmanager
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from scipy.signal import upfirdn

from micarrayx.online.transcription import (AudioTurns, SourceTranscriber, StreamingResampler, TranscriptionWorker,
                                           apply_pcm_gain)
from micarrayx.online.server import MusicHTTPServer, OnlineMusicService
from micarrayx.online.music import OnlineMUSIC


def wait_for(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    assert predicate()


def target(source_id=0):
    return {"source_id": source_id, "audio_stream_id": f"audio-{source_id}", "sample_rate": 16000}


def packet(start=0, count=3200, source_id=0, amplitude=.15, ended=False):
    data = np.rint(amplitude * 32768 * np.sin(np.arange(start, start + count) * .13)).astype("<i2")
    return {**target(source_id), "sample_start": start, "sample_end": start + count,
            "sample_count": count, "pcm_base64": base64.b64encode(data.tobytes()).decode(), "ended": ended}


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 24000, 44100, 48000])
def test_resampling_preserves_global_phase_and_matches_whole_stream(rate):
    rng = np.random.default_rng(10)
    data = rng.integers(-12000, 12000, rate // 2, dtype="<i2")
    whole = StreamingResampler(rate)
    expected = whole.process(data.tobytes())
    stream = StreamingResampler(rate)
    actual = b"".join(stream.process(data[i:i + 137].tobytes()) for i in range(0, len(data), 137))
    assert actual == expected
    assert len(actual) // 2 == 12000
    if whole.taps is not None:
        reference = upfirdn(whole.taps, data.astype(float) / 32768, up=whole.up, down=whole.down)[:12000]
        assert np.max(np.abs(np.frombuffer(actual, "<i2") / 32768 - reference)) < 1 / 32768


def test_energy_gate_has_preroll_manual_commits_and_no_silence_uploads():
    turns = AudioTurns(silence_seconds=.1, max_seconds=1)
    quiet = bytes(480 * 2)
    speech = np.full(480, 4000, dtype="<i2").tobytes()
    assert turns.process(quiet * 20) == []
    events = turns.process(speech * 3 + quiet * 10 + speech * 3 + quiet * 10)
    assert [kind for kind, _ in events].count("commit") == 2
    # The second turn survives a boundary inside the same incoming packet.
    uploaded = b"".join(pcm for kind, pcm in events if kind == "append")
    assert np.count_nonzero(np.frombuffer(uploaded, "<i2")) == 480 * 6
    assert events[0] == ("append", quiet * 10)
    assert turns.finish() == []


def test_long_speech_is_bounded_and_short_final_turn_is_padded():
    turns = AudioTurns(max_seconds=1)
    speech = np.full(480, 3000, "<i2").tobytes()
    events = turns.process(speech * 101)
    assert [kind for kind, _ in events].count("commit") == 2
    tail = turns.finish()
    assert tail[-1][0] == "commit"
    assert len(tail[0][1]) == 4 * 480 * 2


@contextmanager
def provider(*, fail=False):
    pytest.importorskip("websockets")
    from websockets.sync.server import serve
    received, connections = [], []

    def handler(socket):
        number = len(connections)
        connections.append(socket)
        assert socket.request.headers["Authorization"] == "Bearer local-test-key"
        config = json.loads(socket.recv())
        received.append(config)
        assert config["session"]["audio"]["input"]["transcription"]["model"] == "gpt-live-transcribe"
        assert config["session"]["audio"]["input"]["format"]["rate"] == 24000
        assert config["session"]["audio"]["input"]["turn_detection"] is None
        socket.send(json.dumps({"type": "session.updated"}))
        turn, first = 0, True
        for raw in socket:
            event = json.loads(raw)
            received.append(event)
            item_id = f"connection-{number}-turn-{turn}"
            if event["type"].endswith(".append"):
                assert len(base64.b64decode(event["audio"])) % 2 == 0
                if fail:
                    socket.send(json.dumps({"type": "error", "error": {"code": "invalid_api_key", "message": "NEVER DISPLAY local-test-key"}}))
                    return
                if first:
                    socket.send(json.dumps({"type": "conversation.item.input_audio_transcription.delta",
                                            "item_id": item_id, "delta": f"partial source {number}"}))
                    first = False
            elif event["type"].endswith(".commit"):
                socket.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item_id}))
                socket.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                        "item_id": item_id, "transcript": f"final source {number}, turn {turn}"}))
                turn += 1
                first = True

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}", received, connections
    finally:
        for socket in connections:
            socket.close()
        server.shutdown()
        thread.join(2)


def manager(url, **kwargs):
    events = []
    result = SourceTranscriber("stream", lambda name, state: events.append((name, state)),
                               threading.RLock(), api_key="local-test-key", url=url, **kwargs)
    return result, events


def test_opt_in_two_independent_live_sessions_partial_final_and_disable():
    with provider() as (url, received, connections):
        transcriber, events = manager(url, max_seconds=1)
        transcriber.feed(packet())
        assert connections == []  # No connection or audio upload before opt-in.
        for source_id in [0, 1]:
            transcriber.select(f"audio-{source_id}", True, target(source_id))
            transcriber.feed(packet(source_id=source_id))
        wait_for(lambda: all(state["utterances"] for state in transcriber.snapshot()["sessions"]))
        assert len(connections) == 2
        assert all(not state["utterances"][0]["final"] for state in transcriber.snapshot()["sessions"])
        for source_id in [0, 1]:
            transcriber.select(f"audio-{source_id}", False)
        wait_for(lambda: all(worker.finished.is_set() for worker in transcriber.workers.values()))
        states = transcriber.snapshot()["sessions"]
        assert {state["source_id"] for state in states} == {0, 1}
        assert len({state["utterances"][0]["text"] for state in states}) == 2
        assert all(state["state"] == "stopped" and not state["enabled"] for state in states)
        assert all(state["utterances"][0]["final"] for state in states)
        before = len(received)
        transcriber.feed(packet(start=3200))
        time.sleep(.05)
        assert len(received) == before
        assert "local-test-key" not in json.dumps(events)


def test_same_audio_stream_keeps_session_while_direction_moves_and_new_source_stays_off():
    with provider() as (url, _, connections):
        transcriber, _ = manager(url, max_seconds=1)
        transcriber.select("audio-0", True, target())
        worker = transcriber.workers["audio-0"]
        transcriber.feed({**packet(), "direction_id": 1})
        transcriber.feed({**packet(start=3200, count=12800), "direction_id": 2})
        transcriber.feed(packet(source_id=1))
        wait_for(lambda: transcriber.snapshot()["sessions"][0]["utterances"] and
                 transcriber.snapshot()["sessions"][0]["utterances"][0]["final"])
        assert transcriber.workers["audio-0"] is worker
        assert len(connections) == 1
        transcriber.feed(packet(start=16000, count=0, ended=True))
        wait_for(worker.finished.is_set)
        assert transcriber.snapshot()["sessions"][0]["state"] == "stopped"


def test_provider_error_is_sanitized_and_sending_stops():
    with provider(fail=True) as (url, _, _):
        transcriber, events = manager(url)
        transcriber.select("audio-0", True, target())
        transcriber.feed(packet())
        wait_for(transcriber.workers["audio-0"].finished.is_set)
        state = transcriber.snapshot()["sessions"][0]
        assert state["state"] == "error" and state["enabled"] is False
        assert "invalid_api_key" in state["error"]
        assert "local-test-key" not in json.dumps(events)
        assert "NEVER DISPLAY" not in json.dumps(events)


def test_worker_orders_finals_by_commit_and_ignores_late_deltas():
    worker = TranscriptionWorker(target(), lambda *_: None, api_key="test")
    prefix = "conversation.item.input_audio_transcription."
    worker._event({"type": prefix + "delta", "item_id": "b", "delta": "second"})
    for item in ["a", "b"]:
        worker._event({"type": "input_audio_buffer.committed", "item_id": item})
    for item, text in [("b", "second final"), ("a", "first final")]:
        worker._event({"type": prefix + "completed", "item_id": item, "transcript": text})
    worker._event({"type": prefix + "delta", "item_id": "a", "delta": "stale"})
    assert worker.items["a"]["order"] == 0
    assert worker.items["b"]["order"] == 1
    assert worker.items["a"]["text"] == "first final"


def test_queue_is_bounded_and_audio_discontinuity_is_reported():
    worker = TranscriptionWorker(target(), lambda *_: None, api_key="test")
    worker.enqueue(packet(count=80001))
    assert worker.abort.is_set() and worker.queue.empty()
    with provider() as (url, _, _):
        transcriber, _ = manager(url)
        transcriber.select("audio-0", True, target())
        transcriber.feed(packet())
        transcriber.feed(packet(start=3201))
        wait_for(transcriber.workers["audio-0"].finished.is_set)
        assert "discontinuous" in transcriber.snapshot()["sessions"][0]["error"]


def test_no_key_and_disabled_gsc_are_actionable_without_network():
    for options, expected in [({"api_key": ""}, "OPENAI_API_KEY"),
                              ({"api_key": "test", "enabled": False}, "GSC")]:
        transcriber = SourceTranscriber("stream", lambda *_: None, threading.RLock(), **options)
        assert transcriber.capability()["available"] is False
        with pytest.raises(ValueError, match=expected):
            transcriber.select("audio-0", True, target())


def test_http_transcription_requires_live_source_and_preserves_capture(tf_config, rng):
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": ""})
    service._set_state("running")
    signal = rng.normal(0, .1, 1800)
    service._process_block(np.stack([signal, -signal]))
    active = service.enhancer.targets[0]
    server = MusicHTTPServer(("127.0.0.1", 0), service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/transcription"
    try:
        with urlopen(url) as response:
            assert json.load(response)["sessions"] == []
        valid = {"stream_id": service.stream_id, "audio_stream_id": active["audio_stream_id"], "enabled": True}
        for patch in [valid, {**valid, "stream_id": "stale"}, {**valid, "audio_stream_id": "missing"},
                      {**valid, "enabled": 1}, {"enabled": True}]:
            with pytest.raises(HTTPError) as error:
                urlopen(Request(url, json.dumps(patch).encode(), {"Content-Type": "application/json"}, method="PATCH"))
            assert error.value.code == 400
        assert service.status()["state"] == "running"
        assert service._sequence == 5
        with urlopen(Request(url, json.dumps({**valid, "enabled": False}).encode(),
                             {"Content-Type": "application/json"}, method="PATCH")) as response:
            assert json.load(response)["sessions"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        service.stop()


class FakeWorker:
    """Records what transcribe-all starts and stops, without any network."""

    def __init__(self, target, callback, **options):
        self.target = dict(target)
        self.options = options
        self.session_id = f"session-{target['audio_stream_id']}-{id(self)}"
        self.finished = threading.Event()
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def enqueue(self, packet):
        pass


def auto_manager():
    return SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="test",
                             worker_factory=FakeWorker)


def test_transcribe_all_starts_each_new_source_once_and_stops_only_its_own():
    transcriber = auto_manager()
    transcriber.select("audio-9", True, target(9))  # enabled by hand beforehand
    transcriber.auto_select([target(0)])
    assert "audio-0" not in transcriber.workers  # off: nothing automatic
    snapshot = transcriber.set_auto_all(True, [target(0), target(9)])
    assert snapshot["auto_all"] is True
    assert transcriber.workers["audio-0"].started and transcriber.auto_ids == {"audio-0"}
    # A source appearing later is started; a viewer's opt-out is not overridden.
    transcriber.auto_select([target(0), target(9), target(1)])
    assert transcriber.workers["audio-1"].started
    transcriber.select("audio-1", False)
    first = transcriber.workers["audio-1"]
    transcriber.auto_select([target(0), target(9), target(1)])
    assert transcriber.workers["audio-1"] is first
    snapshot = transcriber.set_auto_all(False, [target(0), target(9)])
    assert snapshot["auto_all"] is False
    assert transcriber.workers["audio-0"].stopped
    assert not transcriber.workers["audio-9"].stopped  # the manual one keeps running
    assert transcriber.auto_ids == set()


def test_transcribe_all_needs_an_available_transcriber_and_logs_the_cap(caplog):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="").set_auto_all(True, [])
    transcriber = auto_manager()
    transcriber.set_auto_all(True, [target(i) for i in range(9)])
    assert len(transcriber.workers) == 8
    assert "audio-8" not in transcriber.workers
    assert "not started" in caplog.text and "8" in caplog.text


def test_http_transcribe_all_enables_live_sources(tf_config, rng):
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": "test", "worker_factory": FakeWorker})
    service._set_state("running")
    signal = rng.normal(0, .1, 1800)
    service._process_block(np.stack([signal, -signal]))
    active = service.enhancer.targets[0]["audio_stream_id"]
    for bad in [{"stream_id": "stale", "auto_all": True}, {"stream_id": service.stream_id, "auto_all": 1}]:
        with pytest.raises(ValueError):
            service.update_transcription(bad)
    snapshot = service.update_transcription({"stream_id": service.stream_id, "auto_all": True})
    assert snapshot["auto_all"] is True
    assert [session["audio_stream_id"] for session in snapshot["sessions"]] == [active]
    assert service.transcriber.workers[active].target["sample_rate"] == 22050
    service.update_transcription({"stream_id": service.stream_id, "auto_all": False})
    assert service.transcriber.workers[active].stopped
    service.stop()


def test_transcribe_all_catches_a_source_localized_later(tf_config, rng):
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": "test", "worker_factory": FakeWorker})
    service._set_state("running")
    service.update_transcription({"stream_id": service.stream_id, "auto_all": True})
    assert service.transcriber.workers == {}
    signal = rng.normal(0, .1, 1800)
    service._process_block(np.stack([signal, -signal]))
    active = {target["audio_stream_id"] for target in service.enhancer.targets}
    assert active and set(service.transcriber.workers) == active
    service.stop()


def test_pcm_gain_scales_and_saturates():
    pcm = np.array([0, 100, -100, 20000, -20000], dtype="<i2").tobytes()
    assert apply_pcm_gain(pcm, 1) == pcm
    out = np.frombuffer(apply_pcm_gain(pcm, 10 ** (20 / 20)), "<i2")
    assert out.tolist() == [0, 1000, -1000, 32767, -32768]


def test_quiet_source_is_gated_out_unless_boosted_and_language_is_sent(caplog):
    caplog.set_level("INFO")
    quiet = .15 * 10 ** (-40 / 20)  # about -60 dBFS: like the measured TAMAGO GSC output
    for gain_db, sent in [(0, False), (30, True)]:
        with provider() as (url, received, _):
            transcriber, _ = manager(url, gain_db=gain_db, language="ja", silence_seconds=.1)
            transcriber.select("audio-0", True, target())
            transcriber.feed(packet(amplitude=quiet))
            transcriber.feed(packet(start=3200, amplitude=0))
            worker = transcriber.workers["audio-0"]
            wait_for(lambda: worker.last_sample == 6400)  # both packets taken (disabling drops queued audio)
            time.sleep(.1)
            transcriber.select("audio-0", False)
            wait_for(transcriber.workers["audio-0"].finished.is_set)
            assert received[0]["session"]["audio"]["input"]["transcription"]["language"] == "ja"
            assert any(event["type"].endswith(".append") for event in received[1:]) is sent
    assert "transcription turn source=0 sent" in caplog.text
    assert transcriber.capability()["language"] == "ja" and transcriber.capability()["gain_db"] == 30


def test_auto_language_sends_no_language_and_options_are_validated():
    with provider() as (url, received, _):
        transcriber, _ = manager(url)
        transcriber.select("audio-0", True, target())
        wait_for(lambda: received)
        assert "language" not in received[0]["session"]["audio"]["input"]["transcription"]
        transcriber.select("audio-0", False)
        wait_for(transcriber.workers["audio-0"].finished.is_set)
    for bad in [{"gain_db": 61}, {"gain_db": float("nan")}, {"language": "日本語"}]:
        with pytest.raises(ValueError):
            SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="x", **bad)


def test_hysteresis_keeps_a_quieter_sentence_end_in_the_same_turn():
    def level(dbfs, frames):
        return np.full(480 * frames, round(32768 * 10 ** (dbfs / 20)), dtype="<i2").tobytes()
    # 「今日は」 at -40 dBFS, 「いい天気ですね」 at -50 dBFS (below the -45 gate), then silence.
    audio = level(-40, 30) + level(-50, 60) + bytes(480 * 2 * 40)
    plain = AudioTurns(threshold_db=-45, silence_seconds=.6)
    events = plain.process(audio)
    assert [kind for kind, _ in events].count("commit") == 1
    assert plain.turn_info[0]["voiced_seconds"] == .6  # the quiet half counted as silence...
    first_commit = [kind for kind, _ in events].index("commit")
    sent = sum(len(pcm) for kind, pcm in events[:first_commit] if kind == "append") // 2
    assert sent < 480 * (30 + 60)  # ...and the turn was committed before it ended
    held = AudioTurns(threshold_db=-45, silence_seconds=.6, hysteresis_db=10)
    events = held.process(audio)
    assert [kind for kind, _ in events].count("commit") == 1
    assert held.turn_info[0] == {"reason": "silence", "voiced_seconds": 1.8, "peak_dbfs": pytest.approx(-40, abs=.01)}
    first_commit = [kind for kind, _ in events].index("commit")
    assert sum(len(pcm) for kind, pcm in events[:first_commit] if kind == "append") // 2 >= 480 * (30 + 60)


def test_dump_dir_saves_exactly_the_sent_audio_per_turn(tmp_path, caplog):
    import wave
    caplog.set_level("INFO")
    with provider() as (url, received, _):
        transcriber, _ = manager(url, gain_db=6, silence_seconds=.1, dump_dir=str(tmp_path))
        transcriber.select("audio-0", True, target())
        transcriber.feed(packet())
        transcriber.feed(packet(start=3200, amplitude=0))
        transcriber.feed(packet(start=6400))
        transcriber.feed(packet(start=9600, amplitude=0))
        worker = transcriber.workers["audio-0"]
        wait_for(lambda: worker.last_sample == 12800 and len(list(tmp_path.glob("*.wav"))) == 2)
        transcriber.select("audio-0", False)
        wait_for(worker.finished.is_set)
    files = sorted(tmp_path.glob("*.wav"), key=lambda path: path.name)
    assert [path.name.rsplit("_", 1)[1] for path in files] == ["turn0.wav", "turn1.wav"]
    assert all("_src0_" in path.name for path in files)
    sent, turn = [], bytearray()
    for event in received[1:]:
        if event["type"].endswith(".append"):
            turn.extend(base64.b64decode(event["audio"]))
        elif event["type"].endswith(".commit"):
            sent.append(bytes(turn))
            turn.clear()
    for path, expected in zip(files, sent):
        with wave.open(str(path)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
            assert wav.readframes(wav.getnframes()) == expected
    assert "transcription dump source=0 order=0" in caplog.text


def test_dump_failure_is_logged_and_transcription_continues(tmp_path, caplog):
    with provider() as (url, _, _):
        transcriber, _ = manager(url, silence_seconds=.1, dump_dir=str(tmp_path / "missing"))
        transcriber.select("audio-0", True, target())
        transcriber.feed(packet())
        transcriber.feed(packet(start=3200, amplitude=0))
        wait_for(lambda: any(state["utterances"] and state["utterances"][0]["final"]
                             for state in transcriber.snapshot()["sessions"]))
        transcriber.select("audio-0", False)
        wait_for(transcriber.workers["audio-0"].finished.is_set)
    assert "transcription dump failed" in caplog.text
    assert transcriber.snapshot()["sessions"][0]["error"] is None


@pytest.mark.parametrize("output", ["ds", "gsc"])
def test_viewers_and_transcriber_receive_the_same_selected_signal(tf_config, rng, output):
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": "test"}, audio_output=output)
    published, fed = [], []
    service._publish = lambda event, payload: published.append((event, payload))
    service.transcriber.feed = fed.append
    service._set_state("running")
    signal = rng.normal(0, .1, 1800)
    service._process_block(np.stack([signal, -signal]))
    audio = [payload for event, payload in published if event == "audio"]
    assert audio and audio == fed  # one signal: what is shown and played is what is transcribed
    assert all(payload["output"] == output for payload in audio)
    assert service.configuration()["gsc"]["output"] == output
    with pytest.raises(ValueError):
        OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050), audio_output="raw")
    service.stop()


def test_language_changes_on_live_sessions_without_reconnecting(caplog):
    caplog.set_level("INFO")
    with provider() as (url, received, connections):
        transcriber, events = manager(url, language="ja", silence_seconds=.1)
        transcriber.select("audio-0", True, target())
        wait_for(lambda: transcriber.snapshot()["sessions"][0]["state"] == "streaming")
        snapshot = transcriber.set_language("en")
        assert snapshot["language"] == "en" and transcriber.options["language"] == "en"
        updates = lambda: [event for event in received if event["type"] == "session.update"]
        wait_for(lambda: len(updates()) == 2)
        assert updates()[1]["session"]["audio"]["input"]["transcription"]["language"] == "en"
        assert updates()[1]["session"]["audio"]["input"]["turn_detection"] is None
        transcriber.feed(packet())                         # audio still flows on the same connection
        transcriber.feed(packet(start=3200, amplitude=0))
        wait_for(lambda: transcriber.snapshot()["sessions"][0]["utterances"])
        revision = transcriber.revision
        transcriber.set_language("en")                     # unchanged: no update, no event
        assert transcriber.revision == revision
        transcriber.set_language("auto")
        wait_for(lambda: len(updates()) == 3)
        assert "language" not in updates()[2]["session"]["audio"]["input"]["transcription"]
        assert transcriber.snapshot()["language"] is None
        assert len(connections) == 1
        transcriber.select("audio-0", False)
        wait_for(transcriber.workers["audio-0"].finished.is_set)
    assert "transcription language source=0 -> en" in caplog.text
    with pytest.raises(ValueError):
        transcriber.set_language("English")


def test_a_session_started_after_a_language_change_uses_it():
    with provider() as (url, received, _):
        transcriber, _ = manager(url, language="ja")
        transcriber.set_language("en")
        transcriber.select("audio-0", True, target())
        wait_for(lambda: received)
        assert received[0]["session"]["audio"]["input"]["transcription"]["language"] == "en"
        transcriber.select("audio-0", False)
        wait_for(transcriber.workers["audio-0"].finished.is_set)


def test_http_language_patch_updates_sessions_and_config(tf_config):
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": "", "language": "ja"})
    server = MusicHTTPServer(("127.0.0.1", 0), service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    patch = lambda body: urlopen(Request(f"{base}/api/transcription", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"}, method="PATCH"))
    try:
        with patch({"stream_id": service.stream_id, "language": "en"}) as response:
            assert json.load(response)["language"] == "en"
        with urlopen(f"{base}/api/config") as response:
            assert json.load(response)["transcription"]["language"] == "en"
        with patch({"stream_id": service.stream_id, "language": None}) as response:
            assert json.load(response)["language"] is None
        for bad in [{"stream_id": "stale", "language": "en"}, {"stream_id": service.stream_id, "language": "英語"},
                    {"stream_id": service.stream_id, "language": 1}]:
            with pytest.raises(HTTPError) as error:
                patch(bad)
            assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        service.stop()


def test_each_utterance_carries_the_length_of_its_sent_turn():
    with provider() as (url, _, _):
        transcriber, _ = manager(url, max_seconds=1)
        transcriber.select("audio-0", True, target())
        # 0.4 s of speech, then silence long enough to close the turn.
        transcriber.feed(packet(0, 6400))
        transcriber.feed(packet(6400, 16000, amplitude=0))
        wait_for(lambda: any(u["final"] for s in transcriber.snapshot()["sessions"] for u in s["utterances"]))
        utterance = transcriber.snapshot()["sessions"][0]["utterances"][0]
        assert utterance["order"] == 0
        # voiced: frames above the gate (~the 0.4 s of speech); duration: everything sent
        # for the turn, including pre-roll and the closing silence.
        assert .3 <= utterance["voiced_seconds"] <= .5
        assert utterance["duration_seconds"] >= utterance["voiced_seconds"]
        transcriber.select("audio-0", False)
        wait_for(transcriber.workers["audio-0"].finished.is_set)
