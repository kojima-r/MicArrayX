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

from micarrayx.online.transcription import AudioTurns, SourceTranscriber, StreamingResampler, TranscriptionWorker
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
