"""Opt-in transcription of enhanced source streams using OpenAI Realtime.

No network work runs on the capture thread. Each selected audio_stream_id owns
one bounded queue, resampler, local energy detector and WebSocket session.
Provider transcripts are associated by item_id, never by completion order.
"""

import asyncio
import base64
from collections import deque
import importlib.util
import json
import math
import os
from queue import Empty, Full, Queue
import re
import threading
import time
import uuid

import numpy as np
from scipy.signal import firwin, upfirdn

#REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
REALTIME_URL = "ws://127.0.0.1:8765/v1/realtime?intent=transcription"
MODEL = "gpt-live-transcribe"
RATE = 24000


class TranscriptionError(RuntimeError):
    """A diagnostic safe to show to a browser (no provider bodies/headers)."""


class StreamingResampler:
    """Causal rational FIR resampling, with phase/filter state across packets.

    The short FIR delay is retained in the stream; chunk boundaries do not
    introduce zero padding, duplicate samples or clock drift.
    """

    def __init__(self, sample_rate):
        if not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 192000:
            raise ValueError("Transcription input sample rate must be 8000..192000 Hz")
        divisor = math.gcd(sample_rate, RATE)
        self.up, self.down = RATE // divisor, sample_rate // divisor
        self.total = self.outputs = 0
        self.history = np.empty(0)
        factor = max(self.up, self.down)
        self.taps = firwin(20 * factor + 1, 1 / factor) * self.up if factor > 1 else None

    def process(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(float) / 32768
        if self.taps is not None and samples.size:
            origin = self.total - self.history.size
            block = np.concatenate((self.history, samples))
            self.total += samples.size
            count = (self.total * self.up + self.down - 1) // self.down
            filtered = upfirdn(self.taps, block, up=self.up, down=self.down)
            first = self.outputs - origin * self.up // self.down
            samples = filtered[first:first + count - self.outputs]
            self.outputs = count
            # Align retained input to the global decimation grid.
            support = math.ceil((len(self.taps) - 1) / self.up)
            keep = max(0, (self.total - support) // self.down * self.down)
            self.history = block[keep - origin:].copy()
        return np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()


class AudioTurns:
    """20 ms energy gate, 200 ms pre-roll and manual turn boundaries.

    gpt-live-transcribe does not support server_vad. All appended audio here
    belongs to a speech turn, including its leading/trailing context. Sustained
    speech is committed every max_seconds to bound latency and provider buffers.
    """

    frame_bytes = RATE // 50 * 2

    def __init__(self, threshold_db=-45., silence_seconds=.6, max_seconds=12.):
        self.threshold = 10 ** (threshold_db / 20)
        self.silence_frames = max(1, math.ceil(silence_seconds * 50))
        self.max_frames = max(5, math.ceil(max_seconds * 50))
        self.buffer = bytearray()
        self.leading = deque(maxlen=10)
        self.active_frames = self.quiet_frames = 0

    def process(self, pcm):
        self.buffer.extend(pcm)
        events = []
        while len(self.buffer) >= self.frame_bytes:
            frame = bytes(self.buffer[:self.frame_bytes])
            del self.buffer[:self.frame_bytes]
            data = np.frombuffer(frame, dtype="<i2").astype(float) / 32768
            speech = np.sqrt(np.mean(data * data)) >= self.threshold
            if not self.active_frames:
                if not speech:
                    self.leading.append(frame)
                    continue
                events.append(("append", b"".join(self.leading)))
                self.active_frames = len(self.leading)
                self.leading.clear()
            events.append(("append", frame))
            self.active_frames += 1
            self.quiet_frames = 0 if speech else self.quiet_frames + 1
            if self.quiet_frames >= self.silence_frames or self.active_frames >= self.max_frames:
                events.extend(self._commit())
        return events

    def finish(self):
        if not self.active_frames:
            self.buffer.clear()
            self.leading.clear()
            return []
        events = self._commit(bytes(self.buffer))
        self.buffer.clear()
        return events

    def _commit(self, tail=b""):
        events = []
        # The API requires at least 100 ms for a committed PCM buffer.
        padding = max(0, 5 - self.active_frames) * self.frame_bytes
        if tail or padding:
            events.append(("append", tail + bytes(padding)))
        events.append(("commit", b""))
        self.active_frames = self.quiet_frames = 0
        self.leading.clear()
        return events


class TranscriptionWorker:
    """A single source's connection. Errors stop sending until an explicit retry."""

    def __init__(self, target, callback, *, api_key, url=REALTIME_URL,
                 threshold_db=-45., silence_seconds=.6, max_seconds=12., connect=None):
        self.target = dict(target)
        self.callback = callback
        self.api_key, self.url, self.connect = api_key, url, connect
        self.resampler = StreamingResampler(int(target["sample_rate"]))
        self.turns = AudioTurns(threshold_db, silence_seconds, max_seconds)
        self.queue = Queue(maxsize=256)
        self.queue_lock = threading.Lock()
        self.queued_samples = 0
        self.queue_limit = int(target["sample_rate"] * 5)
        self.stopping = threading.Event()
        self.abort = threading.Event()
        self.finished = threading.Event()
        self.session_id = str(uuid.uuid4())
        self.items = {}
        self.commits = self.acks = self.completed = 0
        self.last_sample = None
        self.thread = threading.Thread(target=self._run, name=f"transcribe-{target['source_id']}", daemon=True)

    def start(self):
        self.thread.start()

    def enqueue(self, packet):
        with self.queue_lock:
            if self.stopping.is_set() or self.finished.is_set() or self.abort.is_set():
                return
            count = packet["sample_count"]
            if self.queued_samples + count > self.queue_limit:
                self.abort.set()
                return
            try:
                self.queue.put_nowait(packet)
                self.queued_samples += count
            except Full:
                self.abort.set()

    def stop(self):
        # Discard unsent queued audio as soon as the user disables sending.
        with self.queue_lock:
            self.stopping.set()
            while True:
                try:
                    self.queue.get_nowait()
                except Empty:
                    break
            self.queued_samples = 0

    def _notify(self, state, error=None):
        ordered = sorted(self.items.values(), key=lambda item: (
            item["order"] is None, item["order"] if item["order"] is not None else item["arrival"]))
        self.callback(self, {"state": state, "error": error,
                             "utterances": [{key: value for key, value in item.items() if key != "arrival"}
                                            for item in ordered[-20:]]})

    def _event(self, event):
        kind = event.get("type", "")
        if kind == "error" or kind == "conversation.item.input_audio_transcription.failed":
            code = str(event.get("error", {}).get("code", "api_error"))
            code = code if re.fullmatch(r"[a-zA-Z0-9_]{1,64}", code) else "api_error"
            # Never expose provider message/headers: they may echo credentials.
            raise TranscriptionError(f"OpenAI transcription error: {code}")
        if kind not in {"input_audio_buffer.committed", "conversation.item.input_audio_transcription.delta",
                        "conversation.item.input_audio_transcription.completed"}:
            return
        item_id = event.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise TranscriptionError("Transcription event has no item_id")
        item = self.items.setdefault(item_id, {"item_id": item_id, "text": "", "final": False,
                                              "order": None, "arrival": time.monotonic()})
        if kind == "input_audio_buffer.committed":
            if item["order"] is None:
                item["order"] = self.acks
                self.acks += 1
        elif kind.endswith(".completed"):
            if not item["final"]:
                self.completed += 1
            item.update(text=str(event.get("transcript", ""))[:8000], final=True)
        elif not item["final"]:
            item["text"] = (item["text"] + str(event.get("delta", "")))[:8000]
        # Keep unresolved items, plus only a bounded final history.
        finals = sorted((item for item in self.items.values() if item["final"]),
                        key=lambda item: item["arrival"])
        for old in finals[:-20]:
            self.items.pop(old["item_id"], None)
        if len(self.items) > 32:
            raise TranscriptionError("Too many unresolved transcription turns")
        self._notify("finishing" if self.stopping.is_set() else "streaming")

    async def _receive(self, socket):
        async for message in socket:
            self._event(json.loads(message))
        raise TranscriptionError("Transcription connection closed unexpectedly")

    async def _send_events(self, socket, events):
        for kind, pcm in events:
            if kind == "append":
                if not pcm:
                    continue
                event = {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")}
            else:
                if self.commits - self.completed >= 8:
                    raise TranscriptionError("Transcription responses are too slow; sending stopped")
                self.commits += 1
                event = {"type": "input_audio_buffer.commit"}
            await asyncio.wait_for(socket.send(json.dumps(event)), timeout=5)

    async def _send(self, socket):
        while not self.stopping.is_set():
            if self.abort.is_set():
                raise TranscriptionError("Transcription queue overflow; sending stopped without dropping audio")
            try:
                with self.queue_lock:
                    packet = self.queue.get_nowait()
                    self.queued_samples -= packet["sample_count"]
            except Empty:
                await asyncio.sleep(.02)
                continue
            if self.last_sample is not None and packet["sample_start"] != self.last_sample:
                raise TranscriptionError("Enhanced audio is discontinuous; transcription stopped")
            self.last_sample = packet["sample_end"]
            pcm = base64.b64decode(packet["pcm_base64"], validate=True)
            await self._send_events(socket, self.turns.process(self.resampler.process(pcm)))
            if packet.get("ended"):
                self.stopping.set()
        await self._send_events(socket, self.turns.finish())
        # Allow committed turns to finish, with a bounded wait on disable/expiry.
        deadline = time.monotonic() + 8
        while self.completed < self.commits:
            if time.monotonic() >= deadline:
                raise TranscriptionError("Timed out waiting for final transcription")
            await asyncio.sleep(.02)

    async def _session(self):
        connect = self.connect
        if connect is None:
            from websockets.asyncio.client import connect
        async with connect(self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"},
                           open_timeout=10, close_timeout=1, ping_interval=20, ping_timeout=10,
                           max_size=1024 * 1024, max_queue=32) as socket:
            await asyncio.wait_for(socket.send(json.dumps({
                "type": "session.update", "session": {"type": "transcription", "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": RATE},
                    "transcription": {"model": MODEL, "delay": "low"}, "turn_detection": None}}}})), 5)
            # No audio leaves until the provider accepts the transcription configuration.
            async def configured():
                while True:
                    event = json.loads(await socket.recv())
                    self._event(event)
                    if event.get("type") == "session.updated":
                        return
            await asyncio.wait_for(configured(), 10)
            self._notify("streaming")
            sender = asyncio.create_task(self._send(socket))
            receiver = asyncio.create_task(self._receive(socket))
            try:
                done, _ = await asyncio.wait([sender, receiver], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)

    def _run(self):
        try:
            asyncio.run(self._session())
        except Exception as exc:
            message = str(exc) if isinstance(exc, TranscriptionError) else f"OpenAI connection failed ({type(exc).__name__})"
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(status, int):
                message = f"OpenAI connection failed (HTTP {status})"
                if status == 401:
                    message += "; check the server's OPENAI_API_KEY"
            self._notify("error", message)
        else:
            self._notify("stopped")
        finally:
            self.finished.set()
            self.stop()


class SourceTranscriber:
    """Coordinate per-source opt-ins and reconnectable bounded snapshots.

    The supplied lock is also the server publication lock: snapshots and SSE
    subscriptions are atomic, with no reverse lock ordering across threads.
    """

    def __init__(self, stream_id, publish, lock, *, api_key=None, enabled=True,
                 threshold_db=-45., silence_seconds=.6, max_seconds=12.,
                 worker_factory=TranscriptionWorker, url=REALTIME_URL):
        for value, low, high, name in [(threshold_db, -120, 0, "threshold_db"),
                                       (silence_seconds, .1, 5, "silence_seconds"),
                                       (max_seconds, 1, 60, "max_seconds")]:
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Transcription {name} must be between {low} and {high}")
        self.stream_id, self.publish, self.lock = stream_id, publish, lock
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.available = enabled and bool(self.api_key.strip()) and importlib.util.find_spec("websockets") is not None
        self.reason = ("GSC音声配信が無効です。" if not enabled else
                       "サーバーの OPENAI_API_KEY を設定して再起動してください。" if not self.api_key.strip() else
                       "サーバーに pip install '.[transcription]' を実行してください。" if not self.available else None)
        self.options = dict(api_key=self.api_key, url=url, threshold_db=threshold_db,
                            silence_seconds=silence_seconds, max_seconds=max_seconds)
        self.worker_factory = worker_factory
        self.workers = {}
        self.sessions = {}
        self.revision = 0

    def capability(self):
        return {"available": self.available, "reason": self.reason, "model": MODEL,
                "sample_rate": RATE, "max_sessions": 8, "scope": "shared_server"}

    def snapshot(self):
        with self.lock:
            return {"stream_id": self.stream_id, "revision": self.revision,
                    "sessions": list(self.sessions.values())}

    def _emit(self):
        self.revision += 1
        self.publish("transcription", self.snapshot())

    def _updated(self, worker, changes):
        with self.lock:
            current = self.workers.get(worker.target["audio_stream_id"])
            if current is not worker:
                return
            previous = self.sessions[worker.session_id]
            state = {**previous, **changes}
            if state["state"] in {"error", "stopped"}:
                state["enabled"] = False
            if not previous["enabled"] and state["state"] == "streaming":
                state["state"] = "finishing"
            self.sessions[worker.session_id] = state
            self._emit()

    def select(self, audio_stream_id, enabled, target=None):
        with self.lock:
            old = self.workers.get(audio_stream_id)
            if not enabled:
                if old and not old.finished.is_set():
                    old.stop()
                    state = self.sessions[old.session_id]
                    self.sessions[old.session_id] = {**state, "enabled": False, "state": "finishing"}
                    self._emit()
                return self.snapshot()
            if not self.available:
                raise ValueError(self.reason)
            if old and not old.finished.is_set():
                if not self.sessions[old.session_id]["enabled"]:
                    raise ValueError("前の書き起こしを確定中です。完了後に再度有効にしてください。")
                return self.snapshot()
            if target is None:
                raise ValueError("この音源は既に終了しています。")
            active = [worker for worker in self.workers.values() if not worker.finished.is_set()]
            if len(active) >= 8:
                raise ValueError("同時に書き起こしできる音源は8個までです。")
            worker = self.worker_factory(target, self._updated, **self.options)
            self.workers[audio_stream_id] = worker
            self.sessions[worker.session_id] = {
                "session_id": worker.session_id, "audio_stream_id": audio_stream_id,
                "source_id": target["source_id"], "enabled": True, "state": "connecting",
                "error": None, "utterances": [], "started_at": time.time()}
            # Bound retired histories and worker references, retaining active sessions.
            for session_id, state in list(self.sessions.items()):
                if len(self.sessions) <= 20:
                    break
                if state["state"] in {"stopped", "error"}:
                    del self.sessions[session_id]
            for key, other in list(self.workers.items()):
                if other.finished.is_set() and other.session_id not in self.sessions:
                    del self.workers[key]
            self._emit()
            worker.start()
            return self.snapshot()

    def feed(self, packet):
        with self.lock:
            worker = self.workers.get(packet["audio_stream_id"])
            if worker:
                worker.enqueue(packet)
                if packet.get("ended") and not worker.finished.is_set():
                    state = self.sessions[worker.session_id]
                    self.sessions[worker.session_id] = {**state, "enabled": False, "state": "finishing"}
                    self._emit()

    def finish(self):
        with self.lock:
            for key in list(self.workers):
                self.select(key, False)
