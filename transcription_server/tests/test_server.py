import asyncio
import base64
from contextlib import asynccontextmanager, contextmanager
import json
import logging
import threading
import time
from urllib.request import urlopen

import numpy as np
import pytest

pytest.importorskip("websockets")

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from transcription_server.recognizer import InferenceScheduler
from transcription_server.server import LocalTranscriptionServer

PREFIX = "conversation.item.input_audio_transcription."
CONFIG = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
    "format": {"type": "audio/pcm", "rate": 24000},
    "transcription": {"model": "gpt-live-transcribe", "delay": "low"}, "turn_detection": None}}}}


class Recognizer:
    name = "test-recognizer"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio):
        self.calls.append(audio.copy())
        return "Apples and oranges." if np.sqrt(np.mean(audio * audio)) < .15 else "The train will arrive."


def pcm_event(amplitude=.1, seconds=.2):
    data = np.rint(amplitude * 32768 * np.sin(np.arange(int(seconds * 24000)) * .13)).astype("<i2")
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(data.tobytes()).decode()}


async def send(socket, event):
    await socket.send(json.dumps(event))


async def receive(socket, kind):
    async def until():
        while True:
            event = json.loads(await socket.recv())
            if event["type"] == kind:
                return event
    return await asyncio.wait_for(until(), 3)


async def configure(socket):
    await send(socket, CONFIG)
    event = await receive(socket, "session.updated")
    assert event["session"]["audio"]["input"]["format"]["rate"] == 24000


@asynccontextmanager
async def server(recognizer=None, **options):
    service = LocalTranscriptionServer(recognizer or Recognizer(), port=0,
                                       partial_interval=.1, min_partial_seconds=.1, **options)
    await service.start()
    try:
        yield service, f"ws://127.0.0.1:{service.port}/v1/realtime?intent=transcription"
    finally:
        await service.close()


def test_partial_and_final_share_item_id_and_next_commit_keeps_order():
    async def run():
        async with server() as (service, url), connect(url) as socket:
            await configure(socket)
            await send(socket, pcm_event())
            await asyncio.sleep(.15)
            await send(socket, pcm_event())
            partial = await receive(socket, PREFIX + "delta")
            assert partial["delta"] == "Apples and oranges."
            await send(socket, {"type": "input_audio_buffer.commit"})
            ack = await receive(socket, "input_audio_buffer.committed")
            assert ack["item_id"] == partial["item_id"] and ack["previous_item_id"] is None
            await send(socket, pcm_event(.4))
            await send(socket, {"type": "input_audio_buffer.commit"})
            final, second_ack, second_final = None, None, None
            while second_final is None:
                event = json.loads(await asyncio.wait_for(socket.recv(), 3))
                if event["type"] == "input_audio_buffer.committed":
                    second_ack = event
                if event["type"] == PREFIX + "completed":
                    if event["item_id"] == ack["item_id"]:
                        final = event
                    else:
                        second_final = event
            assert final["transcript"] == "Apples and oranges."
            assert second_final["transcript"] == "The train will arrive."
            assert second_ack["previous_item_id"] == ack["item_id"]
            assert second_ack["item_id"] == second_final["item_id"]
            assert len(service.scheduler.recognizer.calls) >= 4
    asyncio.run(run())


@pytest.mark.parametrize("level, expected", [(logging.DEBUG, True), (logging.INFO, False)])
def test_transcript_logging_is_enabled_only_at_verbose_level(caplog, level, expected):
    caplog.set_level(level, logger="transcription_server.session")
    async def run():
        async with server() as (_, url), connect(url, additional_headers={"Authorization": "Bearer never-log-this-key"}) as socket:
            await configure(socket)
            await send(socket, pcm_event())
            await asyncio.sleep(.15)
            await send(socket, pcm_event())
            partial = await receive(socket, PREFIX + "delta")
            await send(socket, {"type": "input_audio_buffer.commit"})
            await receive(socket, "input_audio_buffer.committed")
            await receive(socket, PREFIX + "completed")
            return partial["item_id"]
    item_id = asyncio.run(run())
    messages = "\n".join(record.getMessage() for record in caplog.records
                         if record.name == "transcription_server.session")
    assert ("ASR partial transcript:" in messages) is expected
    assert ("ASR final transcript:" in messages) is expected
    assert ("Apples and oranges." in messages) is expected
    if expected:
        assert item_id in messages and "session=sess_" in messages
    assert "never-log-this-key" not in messages


@pytest.mark.parametrize("event, configured, code", [
    ([], False, "invalid_event"), (None, False, "invalid_event"), ({}, False, "invalid_event"),
    ({"type": []}, False, "invalid_event"), ({"type": "response.create"}, False, "unsupported_event"),
    (pcm_event(), False, "session_not_configured"),
    ({"type": "session.update", "session": {}}, False, "invalid_session"),
    ({**CONFIG, "session": {**CONFIG["session"], "audio": {"input": {
        **CONFIG["session"]["audio"]["input"], "noise_reduction": {"type": "near_field"}}}}},
     True, "session_already_configured"),
    ({"type": "input_audio_buffer.append", "audio": "!!!!"}, True, "invalid_audio"),
    ({"type": "input_audio_buffer.commit"}, True, "input_audio_buffer_commit_empty"),
])
def test_invalid_requests_have_client_compatible_errors(event, configured, code):
    async def run():
        async with server() as (_, url), connect(url) as socket:
            if configured:
                await configure(socket)
            await send(socket, event)
            error = await receive(socket, "error")
            assert error["error"]["code"] == code
    asyncio.run(run())


@pytest.mark.parametrize("field,value", [("rate", 16000), ("model", "another-model"),
                                         ("delay", "minimal"), ("turn_detection", {"type": "server_vad"})])
def test_session_rejects_unsupported_audio_models_and_vad(field, value):
    event = json.loads(json.dumps(CONFIG))
    audio = event["session"]["audio"]["input"]
    if field == "rate":
        audio["format"][field] = value
    elif field == "turn_detection":
        audio[field] = value
    else:
        audio["transcription"][field] = value
    async def run():
        async with server() as (_, url), connect(url) as socket:
            await send(socket, event)
            assert (await receive(socket, "error"))["error"]["code"] == "invalid_session"
    asyncio.run(run())


def with_language(language):
    event = json.loads(json.dumps(CONFIG))
    event["session"]["audio"]["input"]["transcription"]["language"] = language
    return event


class LanguageRecognizer(Recognizer):
    name = "language-recognizer"

    def __init__(self):
        super().__init__()
        self.languages = []

    @staticmethod
    def normalize_language(language):
        if language not in {"ja", "en"}:
            raise ValueError(f"Unsupported language: {language}")
        return language.upper()

    def transcribe(self, audio, language=None):
        self.languages.append(language)
        return "text"


def test_language_is_per_session_and_can_change_on_an_open_connection():
    recognizer = LanguageRecognizer()
    async def turn(socket):
        for _ in range(3):
            await send(socket, pcm_event())
        await send(socket, {"type": "input_audio_buffer.commit"})
        await receive(socket, PREFIX + "completed")
    async def run():
        async with server(recognizer) as (_, url), connect(url) as socket:
            await send(socket, with_language("ja"))
            await receive(socket, "session.updated")
            await turn(socket)
            # Same settings with another language: accepted without reconnecting.
            await send(socket, with_language("en"))
            await receive(socket, "session.updated")
            await turn(socket)
            # Omitting it falls back to the server's --language (None here).
            await send(socket, CONFIG)
            await receive(socket, "session.updated")
            await turn(socket)
    asyncio.run(run())
    # Partials may run too; each turn's requests all carry that turn's language.
    collapsed = [value for i, value in enumerate(recognizer.languages)
                 if i == 0 or value != recognizer.languages[i - 1]]
    assert collapsed == ["JA", "EN", None]


def test_unsupported_session_language_is_rejected():
    async def run():
        async with server(LanguageRecognizer()) as (_, url), connect(url) as socket:
            await send(socket, with_language("xx"))
            assert (await receive(socket, "error"))["error"]["code"] == "invalid_language"
    asyncio.run(run())


@pytest.mark.parametrize("raw", ["{", b"binary PCM is not the protocol"])
def test_invalid_json_and_binary_frames_are_rejected(raw):
    async def run():
        async with server() as (_, url), connect(url) as socket:
            await socket.send(raw)
            error = await receive(socket, "error")
            assert error["error"]["code"] in {"invalid_json", "invalid_event"}
    asyncio.run(run())


def test_empty_transcript_still_completes_the_committed_turn():
    class QuietRecognizer(Recognizer):
        def transcribe(self, audio): return ""
    async def run():
        async with server(QuietRecognizer()) as (_, url), connect(url) as socket:
            await configure(socket)
            await send(socket, pcm_event(0))
            await send(socket, {"type": "input_audio_buffer.commit"})
            ack = await receive(socket, "input_audio_buffer.committed")
            final = await receive(socket, PREFIX + "completed")
            assert final["item_id"] == ack["item_id"] and final["transcript"] == ""
    asyncio.run(run())


def test_inference_failure_is_associated_with_the_committed_item():
    class FailingRecognizer(Recognizer):
        def transcribe(self, audio): raise ValueError("private backend diagnostic")
    async def run():
        async with server(FailingRecognizer()) as (_, url), connect(url) as socket:
            await configure(socket)
            await send(socket, pcm_event())
            await send(socket, {"type": "input_audio_buffer.commit"})
            ack = await receive(socket, "input_audio_buffer.committed")
            failed = await receive(socket, PREFIX + "failed")
            assert failed["item_id"] == ack["item_id"]
            assert failed["error"]["code"] == "asr_error"
            assert "private" not in json.dumps(failed)
    asyncio.run(run())


def test_bounded_audio_connections_and_dummy_authentication():
    async def run():
        async with server(max_connections=1, max_buffer_seconds=.1) as (service, url):
            async with connect(url, additional_headers={"Authorization": "Bearer local"}) as first:
                await configure(first)
                async with connect(url) as second:
                    assert (await receive(second, "error"))["error"]["code"] == "server_busy"
                await send(first, pcm_event(seconds=.2))
                assert (await receive(first, "error"))["error"]["code"] == "audio_buffer_full"
            assert service.health()["backend"] == "test-recognizer"
    asyncio.run(run())


def test_optional_auth_and_http_paths():
    async def run():
        async with server(api_key="local-secret") as (service, url):
            with pytest.raises(InvalidStatus) as error:
                async with connect(url): pass
            assert error.value.response.status_code == 401
            with pytest.raises(InvalidStatus) as error:
                async with connect(url.replace("/v1/realtime", "/missing")): pass
            assert error.value.response.status_code == 404
            with pytest.raises(InvalidStatus) as error:
                async with connect(url.replace("intent=transcription", "intent=other")): pass
            assert error.value.response.status_code == 400
            async with connect(url, additional_headers={"Authorization": "Bearer local-secret"}) as socket:
                await configure(socket)
            def health():
                with urlopen(f"http://127.0.0.1:{service.port}/health") as response:
                    assert response.headers.get_all("Content-Type") == ["application/json"]
                    return json.load(response)
            assert (await asyncio.to_thread(health))["state"] == "ready"
    asyncio.run(run())


def test_scheduler_prioritizes_finals_and_canceled_partials_do_not_run():
    started, release = threading.Event(), threading.Event()
    calls = []
    class OrderedRecognizer(Recognizer):
        def transcribe(self, audio):
            number = int(audio[0])
            calls.append(number)
            if number == 1:
                started.set()
                release.wait(2)
            return str(number)
    async def run():
        scheduler = InferenceScheduler(OrderedRecognizer())
        scheduler.start()
        try:
            first = scheduler.submit(None, np.array([1]), final=False)
            while not started.is_set(): await asyncio.sleep(.01)
            second = scheduler.submit(None, np.array([2]), final=False)
            final = scheduler.submit(None, np.array([3]), final=True)
            canceled = scheduler.submit(None, np.array([4]), final=False)
            canceled.cancel()
            release.set()
            assert await first == "1"
            assert await final == "3"
            assert await second == "2"
            assert calls == [1, 3, 2]
        finally:
            release.set()
            await scheduler.close()
    asyncio.run(run())


def test_slow_inference_does_not_block_other_connections_or_commit_acknowledgments():
    started, release = threading.Event(), threading.Event()
    class SlowRecognizer(Recognizer):
        def transcribe(self, audio):
            started.set()
            release.wait(3)
            return "done"
    async def run():
        try:
            async with server(SlowRecognizer(), max_pending_turns=1) as (_, url):
                async with connect(url) as first, connect(url) as second:
                    await configure(first)
                    await send(first, pcm_event())
                    await send(first, {"type": "input_audio_buffer.commit"})
                    await receive(first, "input_audio_buffer.committed")
                    while not started.is_set(): await asyncio.sleep(.01)
                    before = time.monotonic()
                    await configure(second)
                    await send(second, pcm_event())
                    await send(second, {"type": "input_audio_buffer.commit"})
                    await receive(second, "input_audio_buffer.committed")
                    assert time.monotonic() - before < .5
                    await send(first, pcm_event())
                    await send(first, {"type": "input_audio_buffer.commit"})
                    assert (await receive(first, "error"))["error"]["code"] == "server_busy"
                    release.set()
                    assert (await receive(second, PREFIX + "completed"))["transcript"] == "done"
        finally:
            release.set()
    asyncio.run(run())


def test_scheduler_capacity_and_disconnection_release_queued_snapshots():
    from transcription_server.recognizer import ServerBusy
    async def run():
        scheduler = InferenceScheduler(Recognizer(), max_queue=1)
        owner = object()
        old = scheduler.submit(owner, np.zeros(1600), final=False)
        with pytest.raises(ServerBusy):
            scheduler.submit(None, np.zeros(1600), final=True)
        scheduler.discard(owner)
        assert old.cancelled() and not scheduler.partials
        final = scheduler.submit(None, np.zeros(1600), final=True)
        scheduler.start()
        assert await final == "Apples and oranges."
        await scheduler.close()
    asyncio.run(run())


@contextmanager
def threaded_server():
    started, stopped = threading.Event(), threading.Event()
    state = {}
    async def run():
        async with server() as (_, url):
            state["url"] = url
            started.set()
            while not stopped.is_set(): await asyncio.sleep(.01)
    thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    assert started.wait(3)
    try:
        yield state["url"]
    finally:
        stopped.set()
        thread.join(3)
        assert not thread.is_alive()


def test_existing_micarrayx_workers_transcribe_two_sources_without_client_changes():
    pytest.importorskip("hark_tf")
    from micarrayx.online.transcription import TranscriptionWorker
    snapshots = {0: [], 1: []}
    with threaded_server() as url:
        workers = []
        try:
            for source_id in [0, 1]:
                target = {"source_id": source_id, "audio_stream_id": f"source-{source_id}", "sample_rate": 16000}
                worker = TranscriptionWorker(target, lambda worker, value: snapshots[worker.target["source_id"]].append(value),
                                             api_key="local", url=url)
                worker.start()
                workers.append(worker)
            for part in range(3):
                for source_id, worker in enumerate(workers):
                    data = np.rint((.1 if source_id == 0 else .4) * 32768 * np.sin(np.arange(3200) * .13)).astype("<i2")
                    worker.enqueue({"sample_start": part * 3200, "sample_end": (part + 1) * 3200,
                                    "sample_count": 3200, "pcm_base64": base64.b64encode(data.tobytes()).decode()})
                time.sleep(.15)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not all(any(state["utterances"] for state in snapshots[id]) for id in [0, 1]):
                time.sleep(.01)
            for worker in workers: worker.stop()
            for worker in workers: assert worker.finished.wait(3)
            for source_id, expected in [(0, "Apples and oranges."), (1, "The train will arrive.")]:
                assert any(state["utterances"] and not state["utterances"][0]["final"] for state in snapshots[source_id])
                last = snapshots[source_id][-1]
                assert last["state"] == "stopped" and last["error"] is None
                assert last["utterances"][0]["text"] == expected
                assert last["utterances"][0]["final"]
        finally:
            for worker in workers:
                worker.stop()
                worker.finished.wait(3)
