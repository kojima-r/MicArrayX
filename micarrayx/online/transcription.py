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
import logging
import math
import os
from queue import Empty, Full, Queue
import re
import threading
import time
import uuid
import wave

import numpy as np
from scipy.signal import firwin, upfirdn

# OpenAI Realtime. The local server (transcription_server/, "local" engine) speaks the
# same protocol; which one is used is switchable at runtime (SourceTranscriber.set_engine,
# PATCH /api/transcription {engine, local_backend}), so this constant no longer needs editing.
REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
ENGINES = ("openai", "local")
MODEL = "gpt-live-transcribe"
RATE = 24000
LOGGER = logging.getLogger(__name__)


def apply_pcm_gain(pcm, gain):
    """Scale 16-bit PCM by a linear gain, saturating at full scale."""
    if gain == 1 or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(float) * gain
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


def pcm_dbfs(sum_squares, count):
    return 20 * math.log10(max(math.sqrt(sum_squares / count), 1e-6)) if count else -120.


def check_language(language):
    """None (or "auto") lets the model detect the language; otherwise an ISO-639-1 code."""
    if language in (None, "", "auto"):
        return None
    if not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z]{2,4})?", language):
        raise ValueError("Transcription language must be an ISO-639-1 code such as ja or en, or auto")
    return language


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

    def __init__(self, threshold_db=-45., silence_seconds=.6, max_seconds=12., hysteresis_db=0.):
        self.threshold = 10 ** (threshold_db / 20)
        # Hysteresis: a turn starts at threshold_db but continues while frames stay
        # above threshold_db - hysteresis_db, so the quieter end of a sentence
        # (measured: 「今日は」|「いい天気ですね」 split, second half empty) is not
        # mistaken for silence and committed on its own.
        self.continue_threshold = self.threshold * 10 ** (-hysteresis_db / 20)
        self.silence_frames = max(1, math.ceil(silence_seconds * 50))
        self.max_frames = max(5, math.ceil(max_seconds * 50))
        self.buffer = bytearray()
        self.leading = deque(maxlen=10)
        self.active_frames = self.quiet_frames = 0
        # Per committed turn, for the log: why it ended, voiced frames, loudest frame.
        self.turn_info = deque()
        self.voiced_frames, self.peak_rms = 0, 0.

    def process(self, pcm):
        self.buffer.extend(pcm)
        events = []
        while len(self.buffer) >= self.frame_bytes:
            frame = bytes(self.buffer[:self.frame_bytes])
            del self.buffer[:self.frame_bytes]
            data = np.frombuffer(frame, dtype="<i2").astype(float) / 32768
            rms = np.sqrt(np.mean(data * data))
            speech = rms >= (self.continue_threshold if self.active_frames else self.threshold)
            if not self.active_frames:
                if not speech:
                    self.leading.append(frame)
                    continue
                events.append(("append", b"".join(self.leading)))
                self.active_frames = len(self.leading)
                self.leading.clear()
            events.append(("append", frame))
            self.active_frames += 1
            self.voiced_frames += bool(speech)
            self.peak_rms = max(self.peak_rms, rms)
            self.quiet_frames = 0 if speech else self.quiet_frames + 1
            if self.quiet_frames >= self.silence_frames or self.active_frames >= self.max_frames:
                events.extend(self._commit("silence" if self.quiet_frames >= self.silence_frames else "max_length"))
        return events

    def finish(self):
        if not self.active_frames:
            self.buffer.clear()
            self.leading.clear()
            return []
        events = self._commit("end", bytes(self.buffer))
        self.buffer.clear()
        return events

    def _commit(self, reason, tail=b""):
        events = []
        # The API requires at least 100 ms for a committed PCM buffer.
        padding = max(0, 5 - self.active_frames) * self.frame_bytes
        if tail or padding:
            events.append(("append", tail + bytes(padding)))
        events.append(("commit", b""))
        self.turn_info.append({"reason": reason, "voiced_seconds": self.voiced_frames / 50,
                               "peak_dbfs": 20 * math.log10(max(self.peak_rms, 1e-6))})
        self.voiced_frames, self.peak_rms = 0, 0.
        self.active_frames = self.quiet_frames = 0
        self.leading.clear()
        return events


class TranscriptionWorker:
    """A single source's connection. Errors stop sending until an explicit retry."""

    def __init__(self, target, callback, *, api_key, url=REALTIME_URL,
                 threshold_db=-45., silence_seconds=.6, max_seconds=12., connect=None,
                 gain_db=0., language=None, hysteresis_db=0., dump_dir=None):
        self.target = dict(target)
        # Optional WAV of exactly what each committed turn sent (after resampling and
        # gain): 24 kHz mono PCM16, named so it matches the "transcript ... order=N" log.
        self.dump_dir = dump_dir
        self.turn_pcm = bytearray()
        # Gain applies to the transcription copy only (after resampling, before the
        # energy gate), so MUSIC, GSC and the visualized levels are unchanged.
        self.gain = 10 ** (gain_db / 20)
        self.language = language
        # Set by set_language(); the sender resends the session configuration on
        # the open connection, so a language change needs no reconnect.
        self.language_changed = threading.Event()
        self.turn_samples = 0
        self.turn_sum_squares = 0.
        self.callback = callback
        self.api_key, self.url, self.connect = api_key, url, connect
        self.closed = False
        self.provider = "OpenAI" if "api.openai.com" in url else "Local ASR"
        self.resampler = StreamingResampler(int(target["sample_rate"]))
        self.turns = AudioTurns(threshold_db, silence_seconds, max_seconds, hysteresis_db)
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
        self.sent_turns = {}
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

    def set_language(self, language):
        """Use this language (None = auto) for audio committed from now on."""
        self.language = language
        self.language_changed.set()

    def _session_update(self):
        return json.dumps({
            "type": "session.update", "session": {"type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": RATE},
                "transcription": {"model": MODEL, "delay": "low",
                                  **({"language": self.language} if self.language else {})},
                "turn_detection": None}}}})

    def close(self):
        """Drop this session at once (engine switch): no further sending, no error report."""
        self.closed = True
        self.stop()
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
            raise TranscriptionError(f"{self.provider} transcription error: {code}")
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
                # The sent audio's length (incl. pre-roll and the closing silence) and the
                # part above the energy gate, i.e. how long the person actually spoke.
                item.update(self.sent_turns.pop(self.acks, {}))
                self.acks += 1
        elif kind.endswith(".completed"):
            first = not item["final"]
            if first:
                self.completed += 1
            item.update(text=str(event.get("transcript", ""))[:8000], final=True)
            if first:
                self._log_final(item)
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

    def _dump_turn(self, order):
        """Write the turn just committed; a failed write never stops transcription."""
        pcm, self.turn_pcm = bytes(self.turn_pcm), bytearray()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = (f"{stamp}_src{self.target.get('source_id')}_"
                f"{self.session_id[:8]}_turn{order}.wav")
        path = os.path.join(self.dump_dir, name)
        try:
            with wave.open(path, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(pcm)
        except OSError as exc:
            LOGGER.warning("transcription dump failed (%s): %s", path, exc)
        else:
            LOGGER.info("transcription dump source=%s order=%s -> %s", self.target.get("source_id"), order, path)

    def _log_final(self, item):
        """Log one completed transcript with the source it came from."""
        target = self.target
        where = []
        for key, label, unit in (("azimuth_deg", "az", "°"), ("elevation_deg", "el", "°"),
                                 ("power_db", "power", " dB")):
            value = target.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                where.append(f"{label}={value:.1f}{unit}")
        LOGGER.info("transcript source=%s audio_stream=%s item=%s order=%s %s: %s",
                    target.get("source_id"), target.get("audio_stream_id"), item["item_id"],
                    item["order"], " ".join(where) or "-", item["text"] or "(empty)")

    async def _receive(self, socket):
        async for message in socket:
            self._event(json.loads(message))
        raise TranscriptionError("Transcription connection closed unexpectedly")

    async def _send_events(self, socket, events):
        for kind, pcm in events:
            if kind == "append":
                if not pcm:
                    continue
                data = np.frombuffer(pcm, dtype="<i2").astype(float) / 32768
                self.turn_samples += data.size
                self.turn_sum_squares += float(np.dot(data, data))
                if self.dump_dir:
                    self.turn_pcm.extend(pcm)
                event = {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")}
            else:
                if self.commits - self.completed >= 8:
                    raise TranscriptionError("Transcription responses are too slow; sending stopped")
                self.commits += 1
                # One line per sent turn: its length and level after the gain, for
                # tuning --transcription-gain-db / --transcription-threshold-db.
                info = self.turns.turn_info.popleft() if self.turns.turn_info else {}
                # Attached to the utterance when the provider acknowledges this commit:
                # commits and acknowledgements arrive in the same order (see _event).
                self.sent_turns[self.commits - 1] = {
                    "duration_seconds": round(self.turn_samples / RATE, 3),
                    "voiced_seconds": round(info.get("voiced_seconds", 0.), 3)}
                LOGGER.info("transcription turn source=%s sent %.2fs (voiced %.2fs) rms=%.1fdBFS peak=%.1fdBFS end=%s",
                            self.target.get("source_id"), self.turn_samples / RATE,
                            info.get("voiced_seconds", 0.), pcm_dbfs(self.turn_sum_squares, self.turn_samples),
                            info.get("peak_dbfs", -120.), info.get("reason", "?"))
                self.turn_samples, self.turn_sum_squares = 0, 0.
                if self.dump_dir:
                    self._dump_turn(self.commits - 1)
                event = {"type": "input_audio_buffer.commit"}
            await asyncio.wait_for(socket.send(json.dumps(event)), timeout=5)

    async def _send(self, socket):
        while not self.stopping.is_set():
            if self.language_changed.is_set():
                self.language_changed.clear()
                await asyncio.wait_for(socket.send(self._session_update()), timeout=5)
                LOGGER.info("transcription language source=%s -> %s",
                            self.target.get("source_id"), self.language or "auto")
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
            await self._send_events(socket, self.turns.process(apply_pcm_gain(self.resampler.process(pcm), self.gain)))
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
        # The local server needs no key unless TRANSCRIPTION_SERVER_API_KEY is set.
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with connect(self.url, additional_headers=headers,
                           open_timeout=10, close_timeout=1, ping_interval=20, ping_timeout=10,
                           max_size=1024 * 1024, max_queue=32) as socket:
            self.language_changed.clear()  # the first configuration carries it
            await asyncio.wait_for(socket.send(self._session_update()), 5)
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
            if self.closed:
                return  # replaced by a session on another engine; nobody reads this one
            message = (str(exc) if isinstance(exc, TranscriptionError)
                       else f"{self.provider} connection failed ({type(exc).__name__})")
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(status, int):
                message = f"{self.provider} connection failed (HTTP {status})"
                if status == 401:
                    message += ("; check the server's OPENAI_API_KEY" if self.provider == "OpenAI"
                                else "; check TRANSCRIPTION_SERVER_API_KEY")
            # ブラウザ向けの message は詳細を伏せているので、サーバーのログには接続先と
            # OSError の中身（[Errno 111] Connect call failed (...) など）も添える。
            # 認証情報を含みうる provider の本文やヘッダーは出さない。
            detail = f" [{exc}]" if isinstance(exc, OSError) and str(exc) else ""
            url = self.url.split("?", 1)[0]
            LOGGER.error("transcription error source=%s audio_stream=%s url=%s: %s%s",
                         self.target.get("source_id"), self.target.get("audio_stream_id"),
                         url, message, detail)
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
                 worker_factory=TranscriptionWorker, url=REALTIME_URL, gain_db=0., language=None,
                 hysteresis_db=0., dump_dir=None, engine="openai", local=None,
                 local_backend="faster-whisper"):
        for value, low, high, name in [(threshold_db, -120, 0, "threshold_db"),
                                       (silence_seconds, .1, 5, "silence_seconds"),
                                       (max_seconds, 1, 60, "max_seconds"),
                                       (gain_db, -20, 60, "gain_db"),
                                       (hysteresis_db, 0, 40, "hysteresis_db")]:
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Transcription {name} must be between {low} and {high}")
        language = check_language(language)
        self.language, self.gain_db = language, float(gain_db)
        self.stream_id, self.publish, self.lock = stream_id, publish, lock
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.local_api_key = os.environ.get("TRANSCRIPTION_SERVER_API_KEY", "")
        self.enabled = enabled
        self.has_websockets = importlib.util.find_spec("websockets") is not None
        # engine "openai" sends to openai_url; "local" to the local ASR server that
        # `local` (a LocalASRProcess) runs with local_backend.
        if engine not in ENGINES:
            raise ValueError(f"Transcription engine must be one of {', '.join(ENGINES)}")
        if engine == "local" and local is None:
            raise ValueError("The local transcription engine needs a local ASR server")
        self.engine, self.local, self.local_backend = engine, local, local_backend
        self.openai_url = url
        self.local_status = local.status() if local else None
        # Sessions to start again (audio_stream_id -> target) once the new engine is ready.
        self.pending_resume = {}
        self.options = dict(api_key=self.api_key, url=url, threshold_db=threshold_db,
                            silence_seconds=silence_seconds, max_seconds=max_seconds,
                            gain_db=gain_db, language=language, hysteresis_db=hysteresis_db,
                            dump_dir=dump_dir)
        self.worker_factory = worker_factory
        self.workers = {}
        self.sessions = {}
        self.revision = 0
        # "Transcribe every localized source": shared by all viewers like a parameter.
        # auto_ids are the sessions this mode started (turning it off stops only
        # those, never a source a viewer enabled by hand); auto_attempted makes each
        # audio_stream_id one attempt, so a manual opt-out or a failure is not retried.
        self.auto_all = False
        self.auto_ids = set()
        self.auto_attempted = set()
        self._refresh()

    def _refresh(self):
        """Derive availability and the worker URL/key from the engine (call under the lock)."""
        local = self.engine == "local"
        state = (self.local_status or {}).get("state")
        self.options["url"] = self.local.url if local else self.openai_url
        self.options["api_key"] = self.local_api_key if local else self.api_key
        self.reason = ("GSC音声配信が無効です。" if not self.enabled else
                       "サーバーに pip install '.[transcription]' を実行してください。" if not self.has_websockets else
                       ("サーバーの OPENAI_API_KEY を設定して再起動してください。"
                        if not self.api_key.strip() else None) if not local else
                       None if state == "ready" else
                       f"ローカル ASR（{self.local_backend}）を起動中です。" if state == "starting" else
                       f"ローカル ASR が使えません: {(self.local_status or {}).get('error') or state}")
        self.available = self.reason is None

    def engine_info(self):
        local = self.local_status or {}
        return {"engine": self.engine, "engines": list(ENGINES),
                "local_backend": self.local_backend,
                "local_backends": ["faster-whisper", "qwen3-asr"],
                "url": self.options["url"].split("?", 1)[0],
                "local": local if self.local else None,
                "model": local.get("model") if self.engine == "local" else MODEL}

    def capability(self):
        return {"available": self.available, "reason": self.reason, "model": MODEL,
                "language": self.language, "gain_db": self.gain_db,
                "sample_rate": RATE, "max_sessions": 8, "scope": "shared_server",
                **self.engine_info()}

    def snapshot(self):
        with self.lock:
            return {"stream_id": self.stream_id, "revision": self.revision, "auto_all": self.auto_all,
                    "language": self.language, "available": self.available, "reason": self.reason,
                    **self.engine_info(), "sessions": list(self.sessions.values())}

    def set_engine(self, engine=None, local_backend=None, *, restart=False, targets=(),
                   local_host=None, local_port=None):
        """Switch between OpenAI and the local ASR server (and the local backend).

        Running sessions are closed and started again on the new engine for the
        sources that are still live, once it is ready (the local server may take
        minutes to load a model). restart=True reconnects even without a change,
        restarting the local server process too. local_host/local_port move the local
        server (one on this machine is started there; elsewhere it must be running).
        Shared by all clients."""
        with self.lock:
            engine = self.engine if engine is None else engine
            backend = self.local_backend if local_backend is None else local_backend
            if engine not in ENGINES:
                raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
            if backend not in ("faster-whisper", "qwen3-asr"):
                raise ValueError("local_backend must be faster-whisper or qwen3-asr")
            if (engine == "local" or local_host is not None or local_port is not None) and self.local is None:
                raise ValueError("This server has no local ASR server configured")
            moved = False
            if local_host is not None or local_port is not None:
                from .local_asr import check_address
                address = check_address(self.local.host if local_host is None else local_host,
                                        self.local.port if local_port is None else local_port)
                moved = address != (self.local.host, self.local.port)
            changed = (engine != self.engine
                       or (engine == "local" and (backend != self.local_backend or moved)))
            self.local_backend = backend
            reconnect = changed or restart
            if not reconnect and not moved:
                return self.snapshot()
            # Close the running sessions; remember which sources to start again.
            # (A new address while OpenAI is in use is only remembered, below.)
            for key, worker in list(self.workers.items()) if reconnect else ():
                if worker.finished.is_set():
                    continue
                state = self.sessions.get(worker.session_id, {})
                if state.get("enabled"):
                    self.pending_resume[key] = worker.target
                worker.close()
                del self.workers[key]
                self.sessions[worker.session_id] = {**state, "enabled": False, "state": "stopped",
                                                    "error": None}
            previous, self.engine = self.engine, engine
            if reconnect:
                LOGGER.info("transcription engine -> %s%s", engine,
                            f" ({backend})" if engine == "local" else "")
            self._refresh()
            self._emit()
        # Outside the lock: the local process reports back through local_changed(), and
        # stopping a process started at the old address can take seconds.
        if moved:
            self.local.set_address(*address)
            with self.lock:
                self._refresh()  # the worker URL follows the new address
                self._emit()
            if not reconnect:
                return self.snapshot()
        if self.local is not None:
            if engine == "local":
                self.local.ensure(backend, restart=restart)
            elif previous == "local" or restart:
                self.local.stop()
        if engine == "openai" or (self.local_status or {}).get("state") == "ready":
            self.resume(targets)
        return self.snapshot()

    def local_changed(self, status, targets=()):
        """Called with the local server's status whenever it changes."""
        with self.lock:
            self.local_status = status
            self._refresh()
            self._emit()
        if self.engine == "local" and status.get("state") == "ready":
            self.resume(targets)

    def resume(self, targets):
        """Start again the sessions closed by an engine switch, for sources still live."""
        with self.lock:
            if not self.available:
                return
            live = {target["audio_stream_id"]: target for target in targets}
            pending, self.pending_resume = self.pending_resume, {}
            for key, target in pending.items():
                if key in live:
                    try:
                        self.select(key, True, {**target, **live[key]})
                    except ValueError as exc:
                        LOGGER.warning("transcription: source=%s not restarted: %s", target.get("source_id"), exc)
            if self.auto_all:
                # Transcribe-all picks every live source again on the new engine.
                self.auto_attempted.clear()
                self.auto_select(targets)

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

    def set_language(self, language):
        """Change the language of every running session and of those started later.

        Shared by all clients like the other controls; None (or "auto") detects it."""
        language = check_language(language)
        with self.lock:
            if language != self.language:
                self.language = self.options["language"] = language
                for worker in self.workers.values():
                    if not worker.finished.is_set():
                        worker.set_language(language)
                LOGGER.info("transcription language -> %s", language or "auto")
                self._emit()
            return self.snapshot()

    def set_auto_all(self, enabled, targets):
        """Turn transcribe-all on (enabling every live target) or off (stopping its own)."""
        with self.lock:
            if enabled and not self.available:
                raise ValueError(self.reason)
            if enabled == self.auto_all:
                return self.snapshot()
            self.auto_all = enabled
            if enabled:
                self.auto_attempted.clear()
                self._emit()
                self.auto_select(targets)
            else:
                for key in sorted(self.auto_ids):
                    worker = self.workers.get(key)
                    if worker and not worker.finished.is_set() and self.sessions[worker.session_id]["enabled"]:
                        self.select(key, False)
                self.auto_ids.clear()
                self._emit()
            LOGGER.info("transcribe-all %s", "enabled" if enabled else "disabled")
            return self.snapshot()

    def auto_select(self, targets):
        """Enable each newly localized target once while transcribe-all is on.

        Call before the target's first audio packets are fed, so the pre-roll
        that GSC replays for a new direction reaches the transcriber too.
        """
        with self.lock:
            live = {target["audio_stream_id"] for target in targets}
            # audio_stream_ids are never reused; forget the ones that have ended.
            self.auto_attempted &= live
            self.auto_ids &= live | {key for key, worker in self.workers.items() if not worker.finished.is_set()}
            if not self.auto_all:
                return
            for target in targets:
                key = target["audio_stream_id"]
                if key in self.auto_attempted:
                    continue
                self.auto_attempted.add(key)
                old = self.workers.get(key)
                if old and not old.finished.is_set():
                    continue  # already on (enabled by hand, or still finishing)
                try:
                    self.select(key, True, target)
                except ValueError as exc:
                    LOGGER.warning("transcribe-all: source=%s audio_stream=%s not started: %s",
                                   target.get("source_id"), key, exc)
                else:
                    self.auto_ids.add(key)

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
